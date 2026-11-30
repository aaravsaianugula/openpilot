"""
Long Assist (Elantra overlay): helps the car execute the longitudinal plan the model already shows.

Brake requests can only lower the model (e2e) candidate, and a stop held below V_HOLD only adds shouldStop;
lift can only raise it. The planner still
takes min() with the lead MPC and cruise candidates, so a lift can never out-accelerate them and any
brake from them, the model or this module wins. Mode is the LongAssistMode param (0 off, 1 shadow,
2 brake, 3 full); shadow computes and logs longitudinalPlanSP.longAssist without touching the output.
Constants are first-principles starting points; tune them on shadow logs with .elantra/long_assist_scan.py.
"""
from collections import deque
from enum import IntEnum
from types import SimpleNamespace

import numpy as np

from openpilot.cereal import custom, log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.long_assist_map import EMPTY as MAP_EMPTY, Cert, Kind, MapAhead

State = custom.LongitudinalPlanSP.LongAssist.State
LaneChangeState = log.LaneChangeState


class Mode(IntEnum):
  off = 0
  shadow = 1  # compute and log only
  brake = 2   # brake requests applied
  full = 3    # brake + lift applied


A_MIN = -3.5             # ACCEL_MIN, panda clamp
TAU = 0.7                # s, actuator 0.5 + model/CAN latency 0.2, brakes already on
# s from coasting to decel past the powertrain once the engaging request (BRAKE_ENGAGE_V) is asked: 217 onsets in 15 drives
# 2026-11-09..29 (G0/G1/G2), median 0.6-0.8 s at 12-22 m/s, 0.8-1.0 at 9-12 and 22+. The 1.9 s once measured at 14-20 m/s
# was a -1.5 engaging request sitting below this car's level there (~1.8) until ENGAGE_WAIT's escalation reached it
TAU_ONSET = 0.9

# Brake actuation (19 routes 2026-11-07..09). The SCC only uses the friction brakes once asked for more than
# BRAKE_ENGAGE_V; below that the powertrain alone slows us, however long it is asked. Steady requests at 9-20 m/s:
# -0.3 -> -0.24..-0.33, -0.5 -> -0.30..-0.41, -0.8 -> -0.42..-0.57, -1.1 -> -0.49..-0.81, -1.55 -> -1.55. Once on, the
# brakes track 1:1 (-0.54 -> -0.58, -0.84 -> -0.90, -1.25 -> -1.35) until released. 248 t=1101: a lead braking to a
# stop, LA asked -0.4 building to -1.7 over 5 s and got -0.35..-0.5, then the brakes came in and peaked at -3.9; that
# is the late-hard-then-crawl stop. Requests below (and the planner's target, see LongAssist.actuate) are physical
# decelerations: a need past the powertrain asks firmly enough to bring the brakes in, then follows the need.
A_COAST = 0.3            # m/s^2 the powertrain delivers without the brakes
# the request that brings the friction brakes in. 2026-11-09..29 onsets (onsets.py): delay after the command first reached
# -1.5 / -1.8 / -2.0 was 2.4 / 0.6 / 0.6 s at 12-15 m/s, 2.0 / 0.7 / 0.8 at 15-18, 2.4 / 0.8 / 0.7 at 18-22, 1.8 / 1.0 / 0.8 at
# 22+, 2.2 / 1.0 / - at 9-12, and -1.5 held 3-8 s never brought them in 40+ times at 9-35 m/s (2bf t=1240: -1.1..-2.1 for
# 3 s got -0.3..-0.8, -2.5 got -1.8 in 0.5 s). Below 9 m/s (few onsets) as measured 2026-11-09: -0.8 at 3, -1.2 at 8
BRAKE_ENGAGE_BP = [3., 8., 11., 22.]
BRAKE_ENGAGE_V = [0.8, 1.2, 1.8, 2.0]
A_ENGAGE = 0.6           # need of our own brake (stop, lead, curve) that brings the brakes in
A_ENGAGE_CURVE = 0.9     # a curve's need (an early, gentle decel) stays on the powertrain (p90 0.66-0.71, max 0.87) until it passes this;
                         # at A_ENGAGE the engaging request bit at -1.8..-2.0 for a need of 0.7
A_ENGAGE_ANY = 1.0       # any planner need: below it the MPC's following stays on the powertrain. Closed loop on the
                         # measured plant, bringing them in at 0.6 for the MPC turned steady following into a +-1.4 cycle
ENGAGE_SEEN = 0.9        # m/s^2 of decel that only the brakes give: powertrain alone (asked -0.5..-1.5) reached p90 0.66-0.71, max 0.87
ENGAGE_WAIT = 1.0        # s at the engage request without them coming in before asking a little more
J_ENGAGE = 3.0           # m/s^3 ramp of the extra request; the car's own response lags ~1 s
J_ENGAGE_OFF = 2.0
CRAWL_DELIVERY_BP = [1., 3.]
CRAWL_DELIVERY_V = [0.6, 1.0]  # below 2 m/s ~0.6x and idle creep (2026-11-06)

# wet roads: the "standard" distance setting. Same following distance as aggressive; launches and lift gentler,
# brakes brought in earlier and smaller, stops planned with more latency margin
WET_ACCEL = 0.8
WET_JERK = 0.7
A_ENGAGE_WET = 0.45
WET_TAU_MARGIN = 0.3

# following distance (MPC t_follow, aggressive and wet). Steady following in 26 drives 2026-11-14..18 (driver vs LA,
# median gap): 4-11 mph 8.0 vs 10.9 m, 11-18 mph 12.0 vs 14.4 m, 25-38 mph 19-21 vs 19-24 m, 56-72 mph 30.6 vs 42.4 m;
# 39 of 72 engaged gas presses were following a lead at its speed with the MPC holding back (gaps 1.1-1.9 s)
T_FOLLOW_BP = [0., 9., 13.4, 17.9, 27.]
T_FOLLOW_V = [0.6, 0.85, 1.0, 1.1, 1.0]

# model stop point
V_STOP = 0.5             # m/s, plan speed treated as stopped
STOP_BUF = 1.0           # m short of the model's own stop point
STOP_ONSET = 0.3         # m/s^2, below this coasting/drag covers it (lead following)
STOP_HIST = 10           # frames of world-frame stop observations
STOP_MIN_OBS = 4         # observations in STOP_HIST needed to latch
STOP_MEDIAN_N = 5
STOP_MISS_MAX = 2        # frames the plan may drop the stop before the latch (and its hold time) resets
# m/s a latched stop may move away while the model still brakes hard for it: Fairy Tale v1.1 moves its stop for a red ~35%
# past the line from ~60 to ~22 m out (2bf t=1241); taken at once, unmapped, the brake eased -1.9 -> -1.3, then needed -3.2
# (-2.5 at 2.0 m/s, -2.0 at 0.5 = mapped). Open loop over 15 drives it acted 38 times, 34 before a stop; the other 4
# (0.2-0.6 s, 3-8 m) held a stop already latched for a phantom (28f t=1384, 26f t=1881, 27c t=439)
STOP_RECEDE_V = 0.5
# Replay (2026-11-03, 8 drives): plans that flicker to a stop for a few frames, and far stops the model
# drops a second later, were most brake episodes. So nothing until the stop has held CORROBORATE_FRAMES.
CORROBORATE_FRAMES = 10
DILEMMA_ACCEL = 3.0      # a fresh stop needing more than this is likely a yellow light: leave it to the model
DILEMMA_FRAMES = 10

# stop profile (model stop point or a stopped lead), shaped on 44 manual stops behind a stopped lead (2026-11-06):
# the driver holds speed, then brakes at a constant-equivalent 1.1 m/s^2 (-1.0 building to -1.25, peak -2) to a
# firm stop a median 5.0 m behind (3.4-6.3). Brake mode (2026-11-05) instead braked as soon as anything was
# needed, often ending 7-11 m short, then let the car creep: below ~2 m/s this car delivers ~0.6x a small decel
# and its idle creep beats -0.1..-0.6, so it rolled 7.5 -> 3.2 m and 5.8 -> 3.8 m (driver braked) behind
# stopped cars while longcontrol bounced between stopping and pid at 0.3 m/s.
STOP_GAP = 5.0           # m behind a stopped lead
A_STOP_ON_BP = [2., 8.]
# required decel that starts the profile. Road test 2026-11-09: holding speed until 1.2 then braking (made harder by
# the brakes coming in late, see A_COAST) felt late and hard; now it coasts from A_STOP_COAST and brakes from here
A_STOP_ON_V = [0.5, 0.7]
A_STOP_ON_V_WET = [0.4, 0.5]
A_STOP_COAST = 0.2       # need that lifts off: the powertrain's A_COAST, no brakes, no latch
A_STOP_EMERG = 2.5       # a need this big is braked at once, no onset ramp
J_STOP_ON = 1.5          # m/s^3 onset ramp
STOP_RAMP_T = 0.8        # s, a bigger need found late ramps in this fast, up to J_STOP_ON_MAX: at J_STOP_ON a stopped car
J_STOP_ON_MAX = 2.5      # found at 78 m from 14.6 m/s (1.7 needed) escalated to -3.1 on the measured plant
V_STOP_FIN = 2.0         # m/s, below this, near the target, the profile never asks less than A_STOP_FIN
A_STOP_FIN = 1.0          # the driver finishes at -1.0..-1.25 (44 manual stops above)
S_STOP_FIN = 3.0         # m short of the target where the firm finish and hold start; farther back the stock
                         # planner's creep closes in first (238 t=1165: a stop 11 m back made the driver gas up)
V_HOLD = 0.5             # m/s, a latched stop asserts shouldStop below this and holds it at standstill
V_LEAD_STOPPED = 0.5     # m/s, a lead predicted to end below this is a stop target
V_LEAD_CRAWL = 1.5       # m/s, a braking lead predicted to end below this is too (lead_decel's constant decel to a crawling
                         # lead asked -2.0 at 5 m/s in stop-and-go where the stop profile asks -1.6)
STOP_LOW_V = 3.0         # m/s, below this a stop is ended at most this hard (creeping up to a car)
A_STOP_LOW_V = 1.5

# leads
LEAD_PROB = 0.5
LEAD_S0 = 4.0
LEAD_BRAKE_T = 5.0       # s a lead keeps braking; replay of 74 takeovers: 3 s braked before the driver 15x, 5 s 22x, 8 s 27x, phantoms 2/6/14
LEAD_T = np.arange(0.25, 15.01, 0.25)
LEAD_LOW_V = 3.0         # m/s, creeping up behind a car is ended gently, not at A_MIN
LEAD_LOW_V_MAX = 1.5
TTC_SAFETY = 2.0         # s, the only brake kept during a turn
TTC_EMERG = 5.0          # s, a lead this close in time asking A_STOP_EMERG+ is braked at once
CUTOUT_BLOCK_FRAMES = int(1.5 / DT_MDL)
LEAD_MIN_FRAMES = 3      # replay: 1-2 frame lead-accel spikes became 0.2-0.5 s brake taps
LEAD_JUMP = 15.          # m, a lead stop this much nearer than the recent median (a cut-in) is taken at once

# lead prediction. 2026-11-14..18 (26 drives, 141 engaged overrides): when a lead slowed (to turn, or braking then going
# on) LA held our speed 3-5 s while the lead closed from 85-45 m (only a 4 m buffer behind its path counted), then asked
# -1.5 and the brakes came in 1.5-2 s later: -2.6..-2.9 clamps and the driver braked (27c t=590, 26b t=1785, 26f
# t=893, 273 t=1068). The driver lifts off as soon as a lead slows (36 of 36 at once) and brakes from ~2 s in at
# -1.25 (lead slowing), -1.7 (lead turning off or going on), -2.2 (lead stopping).
A_LEAD_TAU = 0.4         # s, filter of the lead's accel (camera radar aLeadK, else the model's)
J_LEAD_TAU = 0.5         # s, filter of its jerk
J_EASE = 0.3             # m/s^3, a braking lead easing off this fast stops braking at -a/j, not LEAD_BRAKE_T
LEAD_BRAKE_T_MIN = 1.0
A_LEAD_SLOWING = -0.3    # m/s^2 filtered: the lead is slowing, keep our following gap behind where it is going
A_LEAD_SLOWING_OFF = -0.1
COAST_ON = 0.1           # m/s^2 need that lifts off (powertrain only)
COAST_T = 4.5            # s, a slowing lead this close in time is coasted for whatever the need
COAST_DV = 2.0           # m/s, ... and heading this far below our speed (a lead easing off at our speed is the MPC's to match:
                         # coasting it 7-10 s drifted the gap 9 m long, then the lift jumped to +1.0, 26c t=651-675)
A_LEAD_BRAKE_ON = 0.5    # need past the powertrain: the brakes come in now, while it is still small
A_LEAD_CMF_MAX = 1.2     # the following gap is kept at most this hard; more is lead_decel's (LEAD_S0) call
LEAD_CMF_EST_T = 2.0     # s a lead slows before its following gap is braked for (lifted for until then), as the driver
                         # does: braking it at once, a lead easing -0.5 for 2 s got -1.1..-1.4 for 1.5 s (26c t=357)
A_LEAD_HARD = -1.0       # m/s^2 filtered: a lead braking this hard is braked for at once
A_LEAD_GO = 0.2          # m/s^2 filtered: the lead is speeding up
J_BRAKE_RELEASE_GO = 4.0  # brake release once the lead speeds up or leaves
LEAVE_DY = 1.6           # m from our path at the lead: out of our lane
LEAVE_DY_MOVING = 0.9    # m, and moving out at LEAVE_RATE
LEAVE_RATE = 0.35        # m/s
# the lead MPC keeps STOP_DISTANCE 6 m at rest and paced 17 engaged launches at 0-0.25 m/s^2 while the lead pulled away
# from 4-5 m (the driver went at once): pulling away at low speed it sees the lead PULL_SHIFT further on
# 28f t=554.6 (real lead MPC on the measured plant, launch_sim.py): from rest behind a car pulling away at 4-5 m the MPC
# ramped 0.14 -> 0.83 over 1.3 s and paced the launch (we rolled 1.4 s after the lead passed 1 m/s; the driver: 0.4-1.05 s).
# Handing it the lead's accel (TAU_LEAD_LAUNCH) reached 0.5 ~0.2 s sooner; a 3-4 m shift added ~0.05 s but made stop-and-go
# crawls close in and brake to a near stop (D7)
PULL_SHIFT = 2.0
PULL_SHIFT_BP = [4., 8.]
PULL_SHIFT_RATE = 2.0    # m/s
PULL_SHIFT_DECAY = 0.5   # m/s, handed back slowly: the MPC sees the lead come no closer than it really does
TAU_LEAD_GO = 0.3        # aLeadTau handed to the MPC for a lead that keeps speeding up (radard: 1.5 below 0.5 m/s^2)
TAU_LEAD_LAUNCH = 0.05   # ... and for one pulling away while we launch behind it (its accel read > 0)

# curves
# Lateral accel the driver takes at the apex, 591 curve/turn/roundabout events in 81 drives (manual, v_apex m/s, p50 / p90, rain
# 2026-11; dry alike): roundabouts 3-8 2.9 / 3.5, 8-12 3.5 / 4.3 (no blinker, so LA sees them as curves); curves 8-12 1.5 / 2.2,
# 12-16 1.4 / 2.0, 16-20 1.5 / 2.2 (max 3.1), 20-25 1.6 / 3.7, 25-40 1.3 / 2.3. Under 12 m/s the table sits at the roundabouts'
# p50-p75, above that near the curves' p95 (3.5-4.0 was taken at 17-18 m/s on one road where 2.5 braked to 14 m/s)
A_LAT_BP = [0., 6., 10., 14., 18., 25., 35.]
A_LAT_V = [3.0, 3.2, 3.4, 2.9, 2.6, 2.4, 2.4]
CURVE_ONSET = 0.3        # the powertrain's own slowing (A_COAST) already delivers this: lift off early, gently
A_CURVE_MAX_BP = [20., 30.]
A_CURVE_MAX_V = [1.4, 0.9]           # driver's peak decel into a curve: p50 0.6-1.2, p90 1.4-2.7; the plan's curvature is noisy
A_CURVE_DECEL = 0.9      # backward pass of the speed allowed ahead (the driver's mean decel into curves is 0.3-0.7)
CURVE_V_MIN = 3.0        # plan points slower than this give unreliable curvature
CURVE_RANGE = 260.       # plan runs ~10 s (2bf t=886: an R=85 bend showed 140-190 m out, beyond the old 120 m)
# the plan under-predicts distant curvature (|yaw rate*v| at tau vs driven tau later, where driven > 1.0: Fairy Tale 0.95 / 0.87 /
# 0.71 at 3 / 4 / 6 s, small model 0.87 / 0.79 / 0.53) and its far false alarms grow (pred > 1.5 but driven < 1.0: 11 / 16 / 24 %),
# so far points are scaled up and the decel they may ask is small
CURVE_FAR_BP = [0., 3., 4., 6.]
CURVE_FAR_K = [1.0, 1.05, 1.15, 1.4]
A_CURVE_FAR_BP = [4., 6.]            # s of plan time: full decel up to 4 s, A_CURVE_FAR from 6 s
A_CURVE_FAR = 0.9
# straight-road curve requests (next 10 s never over 1.0 m/s^2 driven): 0.13 s per 100 min before, 0.64 with the far scaling and the
# 0.3 onset, mostly the plan dipping to 3-6 m/s for a junction while its yaw rate reads a tight turn and the blinker is on: at that
# planned speed the model is slowing for it itself, so those points ask nothing. (Without the blinker condition roundabouts lost
# their early request. A 0.3 s persistence also cut the false alarms but delayed the gentle request enough for the need to grow
# into the engaging request on the closed-loop bends.)
PLAN_SLOW = 0.75
PLAN_AY_MIN = 1.3        # ... or the bend is gentle at the speed it is planned at (|yaw rate * v|): the plan slows for a stop or turn

# map: mapd curve targets only reach past the plan's own range (inside it the plan decides) and cap gently. 2bf: 6 of 8 map-only
# curve brakes were on straight roads (map 5-15 m/s where the plan allowed 30-110, ay < 0.3 driven), 9 more on the small model
A_MAP_CURVE_MAX = 0.4   # about the powertrain's own slowing: a false target costs ~3 m/s, released when the plan's range reaches it
MAP_PLAN_T = 6.   # s of plan time taken as its reliable range
MAP_MARGIN = 20.  # m past it before a map point counts
HAZARD_MATCH = 25.       # m, a model stop this close to a mapped stop line is that line: trusted at once
PRIME_V = 5.             # m/s, above this no lift toward a mapped stop/signal
PRIME_RANGE = 150.       # m, priming only this close (the map reports stops from HAZARD_RANGE for an early decel)
A_LIFT_PRIMED = 1.0      # launch cap while still inside a mapped intersection

# mapped stop signs and signals on our approach (long_assist_map). Replay of 218 mapped-signal approaches in 40 drives
# (2026-10..11): at the 11 red lights met first in line the model braked from ~180 m but gently (-0.3..-1 until ~100 m,
# where this car's brakes stay off) and its plan showed the stop ~110 m out or never; LA waited for that plan stop, and
# the driver took over 14-98 m out braking to -2.6..-4.8. The plan stopping at the mapped line, or (no moving car before
# the line) its end decel extrapolating to a stop within SIGNAL_EXTRAP of the line while the model brakes, caught 7 of
# them at a median 155 m; it fired at 8 of 129 greens, 5 of them with the plan itself stopping at the line (lights that
# changed as we came up): the model's go releases those. A mapped stop sign on our approach is a full stop at the line
# whether or not the model sees it, then a hold until gas or resume.
MAP_LINE_BUF = 1.        # m short of a mapped line
# required decel that starts the brakes for a mapped line (A_STOP_ON_V for others). Drivers first in line at red lights
# braked from a need of ~1.0-1.6 (8 manual stops); at the lead profile's 0.7 a stop sign from 35 mph took 26 s at -0.64
A_MAP_STOP_ON_V = [0.6, 1.0]
A_MAP_STOP_ON_V_WET = [0.45, 0.75]
MAP_ON_FRAMES = 3        # a stop sign's approach matched this long before it is committed to
MAP_LOST_FRAMES = int(1. / DT_MDL)
MAP_LINE_N = 9           # world-frame median of the line (GPS)
A_MAP_STOP_MAX = 2.5     # a mapped line the model does not see is never braked harder: a map error must not slam
SIGNAL_EXTRAP = 40.      # m
SIGNAL_DA = -0.5
SIGNAL_DA_FRAMES = 3
SIGNAL_GO_FRAMES = int(0.5 / DT_MDL)
# a signal stop needing more than this when the model first shows it: a late yellow, the model's call (D1's 3.0). At 2.5
# with the old 2.2 s onset, reds the model showed 100-108 m out at 17.7-20 m/s read as yellows (2bf t=1302, 1786: needs 2.3 /
# 2.0 with the measured onset; the driver then braked -3.2..-4.1)
DILEMMA_MAP = 3.0
S_SERVED = 6.            # m, at rest this close to a stop sign's line: the stop is made
S_HOLD = 5.              # m, a stop target farther than this does not hold us (a lead moved on short of a stop line)
PATH_TOL = 8.            # m, the model's path passes this far from a mapped line (we turn off before it): not ours
RESUME_BUTTONS = ('accelCruise', 'resumeCruise')

# turns
TURN_KAPPA = 0.02        # 1/m, R < 50 m within TURN_LOOKAHEAD_T with a blinker on
TURN_KAPPA_EXIT = 0.015
TURN_LOOKAHEAD_T = 1.0
TURN_EXIT_FRAMES = int(1.0 / DT_MDL)

# lift. 230 engaged gas presses (2026-10..11): 181 while following at a 1.63 s gap (driver alone: 1.6 s city,
# 1.1-1.4 s highway), 23 at launch (driver: 0-8 m/s at 1.3 m/s^2, up to ~1.9 in the first 2 s). Faster lift response
# and the aggressive gap covered 39 of them in shadow vs 26; following tighter is the MPC personality's job.
# Road test 2026-11-09: in motion it sped up in bursts and slowly. Replay of 5 drives: the lift dropped to 0 at once
# 21x/min when a gate flickered (plan confidence 19% of frames, model intent 12%, mapped signal 6%, cut-out 5%) and
# came back over 0.5 s; a 2.5 s approach was slow near the target. Now soft gates ramp it down, hard ones cut it.
# 2026-11-14..18: engaged free speed-ups averaged 0.50 m/s^2 (driver 0.79, peak 1.53), and at 30-33 m/s the lift
# aimed at the speed limit (vT 30) under a 33 m/s set speed, so the model's +0.1..0.2 paced us (9 gas presses)
LIFT_TAU = 1.0
LIFT_LEAD_T = 0.5         # s, actuator delay
A_LIFT_BP = [0., 5., 8., 20., 30.]
A_LIFT_V = [1.8, 1.6, 1.3, 1.0, 0.7]
J_LIFT = 2.0
J_LIFT_DOWN = 2.0
GAP_GAIN = 0.15
# the lift only catches up a gap the MPC would also close: aimed 1 m outside the MPC's 6 m + t_follow * v. Aimed 2 m
# inside it (LEAD_S0), it spent every bit of accel the MPC allowed and steady following cycled +-0.9 on the plant
LIFT_GAP_S0 = 7.
# Following a lead the MPC paces, the model's mild braking is mostly it keeping its own ~1.6-1.9 s gap (engaged gaps
# matched it), which held us back whenever the lead pulled away: there only its hard braking cuts the lift
FOLLOW_RANGE = 60.
FOLLOW_CLOSING = 1.0     # m/s, closing faster than this is not steady following
INTENT_T = 2.0
INTENT_DECEL_DV = -0.5
E2E_BRAKING = -0.3
INTENT_HARD_DV = -1.5    # the plan slows this much by INTENT_T, or the model brakes this hard: lift cut at once
E2E_BRAKING_HARD = -0.8
LAUNCH_PLAN_V = 1.0
CLEAR_STOP_ACCEL = 0.3
J_BRAKE_RELEASE = 2.0

# launch: from rest until V_LAUNCH_END. Road test 2026-11-07/08: launches too slow with and without a lead. Replay of
# 114 recorded launches: the lift took ~1 s to build and was then capped at 1.0 at mapped signals, cut above 5 m/s with
# a signal within 150 m, blocked for 1.5 s by every flicker of a weak model lead, and behind a lead the gap law asked
# ~0.3; the model's own speed reads < V_STOP for ~0.5 s after we pass it, which looked like a stop at 0 m (blocked lift,
# sometimes latched a -1.9 brake). Driver: 0-8 m/s in 6.2 s, mean 1.28, first-2 s peak 1.88.
# 2026-11-19 (280/281, "standard" = wet): no-lead launches sat 1.1 s from the model's go to moving, the lift ramping
# 0 -> 1.28 (wet 0.8x, jerk 0.7x) while the brake hold soaked it up, then 1.2-1.3 m/s^2; the driver gassed 3 of 4 at
# 0.8-1.4 s and took 2-3 m/s^2. At rest the lift now starts at A_LAUNCH_START (wet too: no dead time in the rain
# either), then builds to 2.0 (wet 1.6)
A_LAUNCH_BP = [0., 5., 8.]
A_LAUNCH_V = [2.0, 2.0, 1.4]
A_LAUNCH_START = 1.0          # m/s^2, the lift's first frame at rest: the car moved ~0.4 s after it saw ~1.0
J_LAUNCH = 2.5                # m/s^3, also the ramp-down of a launch's lift for soft reasons; the car's SCC allows 3 in pid
V_LAUNCH_END = 8.
LAUNCH_GO_T = 5.              # s, a plan back above LAUNCH_PLAN_V by then is a launch, not a stop
LAUNCH_STOP_NEAR = 1.         # m, only a stop this close can be the model's lagging speed estimate

# confidence
C_ON = 0.7
C_OFF = 0.5
C_PLAN_ALPHA = DT_MDL / 0.5
T_CMP = np.arange(0., 4.01, 0.5)


def plan_stop_distance(t: np.ndarray, x: np.ndarray, v: np.ndarray) -> float | None:
  below = np.flatnonzero(v < V_STOP)
  if below.size:
    k = below[0]
    if k == 0:
      return 0.
    # where it stops, not where it slows through V_STOP (V_STOP^2/2a short: 0.6 m on a gentle 0.2 stop, which pulled a
    # slow stop-sign target in as the speed fell): on from the first point below at the decel that got there, at least
    # 0.2 so a plan hovering at V_STOP adds <= 0.6 m
    a = max((v[k - 1] - v[k]) / (t[k] - t[k - 1]), 0.2)
    return float(x[k] + v[k] ** 2 / (2 * a))
  # plan still tapering at the horizon: extrapolate at its end decel
  if v[-1] < 2.0:
    a_end = (v[-1] - v[-4]) / (t[-1] - t[-4])
    if a_end < -0.1:
      return float(x[-1] + v[-1] ** 2 / (2 * -a_end))
  return None


def lead_decel(d: float, v_ego: float, v_l: float, a_l: float, tau: float = TAU, t_brake: float = LEAD_BRAKE_T) -> float:
  """Least constant deceleration, starting after TAU, that keeps LEAD_S0 behind the lead's predicted path.

  The lead keeps its braking for up to t_brake (stopping if it reaches zero), then holds its speed.
  Replay of 10 drives (2026-11-04): the bare relative formula a_l - dv^2/2d extrapolates every brake through
  zero speed (-3.5 asked for a stop needing -2.2), and gating it on closing rate missed a stopped car found
  at 79 m until 0.1 s before the driver braked.
  """
  if v_ego < 0.1:
    return 0.
  v_l, a_l = max(v_l, 0.), min(a_l, 0.)
  tb = min(t_brake, v_l / -a_l) if a_l < 0. else 0.
  tt = np.minimum(LEAD_T, tb)
  v_f = v_l + a_l * tb
  x = d - LEAD_S0 + v_l * tt + a_l * tt ** 2 / 2 + v_f * (LEAD_T - tt)
  overrun = v_ego * LEAD_T - x            # how far past the buffer holding our speed would take us
  u = LEAD_T - tau
  room = x - v_ego * tau
  with np.errstate(divide='ignore', invalid='ignore'):
    a_moving = 2 * overrun / u ** 2         # still rolling at that time
    a_stopped = np.where(room > 0., v_ego ** 2 / (2 * room), np.inf)  # stopped before it
    a = np.where(u > 0., np.where(a_moving * u <= v_ego, a_moving, a_stopped), np.inf)
  req = float(np.max(np.where(overrun > 0., a, 0.)))
  if v_f < 0.1:  # a stopped lead binds where it stopped, even past the time grid
    req = max(req, v_ego ** 2 / (2 * room[-1]) if room[-1] > 0. else np.inf)
  return min(req, LEAD_LOW_V_MAX) if v_ego < LEAD_LOW_V else min(req, 50.)


def lead_stop_point(d: float, v_l: float, a_l: float, at_rest: bool = False, t_brake: float = LEAD_BRAKE_T) -> float | None:
  """Where the lead comes to rest if it keeps braking for up to t_brake, None if it keeps moving.

  At rest only a lead that is stopped now counts: a car pulling away reads a noisy -0.1..-0.4 a_l at walking pace,
  which extrapolated to a stop a metre or two on and held us at the line.
  """
  v_l, a_l = max(v_l, 0.), min(a_l, 0.)
  if v_l < V_LEAD_STOPPED:
    return d
  if a_l < 0. and v_l + a_l * t_brake < V_LEAD_CRAWL and not at_rest:  # down to a crawl: the stop profile, not lead_decel
    return d + v_l ** 2 / (2 * -a_l)
  return None


def stop_decel(s: float, v_ego: float, a_ego: float, tau: float = TAU) -> float:
  """Constant decel, from the end of the latency, that stops in s. The car keeps its current decel through tau."""
  a0 = max(-a_ego, 0.)
  t0 = min(tau, v_ego / a0) if a0 > 0. else tau
  v_tau = max(v_ego - a0 * t0, 0.)
  room = s - (v_ego + v_tau) / 2 * t0
  if v_tau < 0.1:
    return max(v_ego ** 2 / (2 * s), 0.) if s > 0.1 else np.inf
  return v_tau ** 2 / (2 * room) if room > 0.1 else np.inf


class LongAssist:
  def __init__(self):
    self.mode = Mode.off
    self.wet = False  # the planner sets it from the distance setting each frame
    # a stop sign we have stopped at: kept through the reset a gas press causes, so it is not stopped for again
    self.map_served = -1
    self.map_served_lost = 0
    self.reset()

  def reset(self) -> None:
    self.odom = 0.
    self.stop_hist: deque = deque(maxlen=STOP_HIST)
    self.stop_frames = 0
    self.stop_miss = 0
    self.stop_x: float | None = None
    self.prev_plan: tuple[np.ndarray, np.ndarray] | None = None
    self.c_plan = 1.
    self.conf_ok = False
    self.turning = False
    self.turn_exit = 0
    self.had_lead = False
    self.lead_frames = 0
    self.lead_stop_frames = 0
    self.cutout_block = 0
    self.stop_latched = False
    self.stop_target_miss = 0
    self.hold = False
    self.launching = False
    self.lead_stop_hist: deque = deque(maxlen=STOP_MEDIAN_N)
    self.brakes_on = False
    self.engage_t = 0.
    self.a_extra = 0.
    self.lp_d: float | None = None  # lead prediction: range, filtered accel and jerk, offset from our path and its rate
    self.lp_a = 0.
    self.lp_j = 0.
    self.lp_dy: float | None = None
    self.lp_dy_rate = 0.
    self.lead_t_brake = LEAD_BRAKE_T
    self.lead_leaving = False
    self.lead_slowing = False
    self.lead_slowing_t = 0.
    self.pull_shift = 0.
    self.follow_hold = False
    self.map_clear()

    self.state = State.off
    self.confidence = 0.
    self.c_lead = 1.
    self.stop_dist = -1.
    self.a_brake: float | None = None
    self.a_lift = 0.
    self.clear_stop = False
    self.v_curve = 0.
    self.v_target = 0.
    self.hazard_dist = -1.
    self.hazard_kind = Kind.none
    self.hazard_cert = Cert.ambiguous

  def map_clear(self) -> None:
    self.map_id = -1
    self.map_kind = Kind.none
    self.map_cert = Cert.ambiguous
    self.map_lines: deque = deque(maxlen=MAP_LINE_N)
    self.map_on = 0
    self.map_lost = 0
    self.map_commit = False
    self.map_go = False
    self.map_go_frames = 0
    self.sig_da_frames = 0
    self.map_d_line: float | None = None
    self.map_only = False

  def map_stop(self, m: MapAhead, v_ego: float, a_ego: float, tau: float, t, x, v, y, d_model: float | None, leads,
               da: float, CS) -> float | None:
    """Stop target (m) for the mapped stop sign or red light on our approach, None when there is none to stop for."""
    hid = m.hazard_id if m.hazard_dist >= 0. and m.hazard_kind != Kind.none else -1
    if self.map_served >= 0:
      self.map_served_lost = 0 if hid == self.map_served else self.map_served_lost + 1
      if self.map_served_lost > MAP_LOST_FRAMES:
        self.map_served = -1
    if hid >= 0 and hid != self.map_id:
      self.map_clear()
      self.map_id = hid
    if hid >= 0:
      self.map_lost = 0
      self.map_on += 1
      self.map_kind, self.map_cert = m.hazard_kind, m.hazard_cert
      self.map_lines.append(self.odom + m.hazard_dist)
    else:
      self.map_lost += 1
      if self.map_lost > MAP_LOST_FRAMES or self.map_id < 0:  # passed it or turned off; a short GPS gap keeps the line
        self.map_clear()
        return None
    d_line = float(np.median(self.map_lines)) - self.odom
    self.map_d_line = d_line
    agree = d_model is not None and abs(d_model - d_line) < HAZARD_MATCH
    if not self.map_commit and hid >= 0 and len(y) == len(x) and 0. < d_line < x[-1] and \
       abs(float(np.interp(d_line, x, y)) - m.hazard_y) > max(PATH_TOL, 0.15 * d_line):
      return None  # the model's path leaves this road before the line
    need = stop_decel(d_line - MAP_LINE_BUF, v_ego, a_ego, tau) if d_line > MAP_LINE_BUF else np.inf

    if self.map_kind == Kind.stop and self.map_cert >= Cert.likely:
      resume = any(be.pressed and str(be.type) in RESUME_BUTTONS for be in getattr(CS, 'buttonEvents', ()))
      if self.map_id == self.map_served and (not self.map_commit or resume):
        self.map_commit = False
        return None
      if not self.map_commit and not self.hold and v_ego < V_HOLD and d_line < S_SERVED:
        self.map_served = self.map_id  # already at the line (the driver stopped, then engaged)
        return None
      self.map_commit = self.map_commit or self.map_on >= MAP_ON_FRAMES
      if self.map_commit and v_ego < V_HOLD and d_line < S_SERVED:
        self.map_served = self.map_id
    elif self.map_kind == Kind.signal:
      # where the plan stops: its own stop point, else its end decel carried on (its 10 s often ends before the line)
      a_end = (v[-1] - v[-4]) / (t[-1] - t[-4])
      ext = d_model if d_model is not None else float(x[-1] + v[-1] ** 2 / (2 * -a_end)) if a_end < -0.3 else np.inf
      self.sig_da_frames = self.sig_da_frames + 1 if da < SIGNAL_DA else 0
      lead_moving = any(d_l < d_line + 5. and v_l > 3. for d_l, v_l, _ in leads)
      stopping = agree or (not lead_moving and v_ego > 3. and abs(ext - d_line) < SIGNAL_EXTRAP and self.sig_da_frames >= SIGNAL_DA_FRAMES)
      if v_ego > V_STOP:
        going = ext > d_line + 2 * SIGNAL_EXTRAP and da > E2E_BRAKING
      else:
        going = float(np.interp(LAUNCH_GO_T, t, v)) > LAUNCH_PLAN_V
      if self.map_commit:
        self.map_go_frames = self.map_go_frames + 1 if going else 0
        self.map_commit = self.map_go_frames < SIGNAL_GO_FRAMES  # the light turned green
      elif stopping and not self.map_go:
        self.map_go = need > DILEMMA_MAP  # a late yellow: go, as the model decides
        self.map_commit = not self.map_go
        self.map_go_frames = 0
    if not self.map_commit or d_line < -MAP_LINE_BUF:
      return None
    self.map_only = not agree
    # the nearer of the two: Fairy Tale v1.1 plans reds up to ~35% beyond the line (2bf t=1241: 131 m for a line at 95 m)
    return min(d_model - STOP_BUF, d_line - MAP_LINE_BUF) if agree else d_line - MAP_LINE_BUF

  def lead_predict(self, lead_one, model, x: np.ndarray, y: np.ndarray) -> None:
    """Track the lead (camera radar point, else the model's): filtered accel and jerk, how long its braking lasts, and
    whether it is leaving our lane (its offset from our planned path)."""
    ml = model.leadsV3[0] if len(model.leadsV3) else None
    if lead_one.present:
      d, a_raw = lead_one.dRel, lead_one.aLeadK
    elif ml is not None and ml.prob > LEAD_PROB:
      d, a_raw = ml.x[0], ml.a[0]
    else:
      self.lp_d, self.lp_dy, self.lead_leaving, self.lead_t_brake = None, None, False, LEAD_BRAKE_T
      return
    if self.lp_d is None or abs(d - self.lp_d) > 5. + 0.1 * d:  # a new lead (a radar/vision swap stays inside this)
      self.lp_a, self.lp_j, self.lp_dy, self.lp_dy_rate = a_raw, 0., None, 0.
    else:
      a_prev = self.lp_a
      self.lp_a += (a_raw - self.lp_a) * DT_MDL / A_LEAD_TAU
      self.lp_j += ((self.lp_a - a_prev) / DT_MDL - self.lp_j) * DT_MDL / J_LEAD_TAU
    self.lp_d = d
    ml_y = list(getattr(ml, 'y', [])) if ml is not None else []
    if ml_y and ml.prob > 0.3 and abs(ml.x[0] - d) < 5. + 0.15 * d and len(y) == len(x):
      dy = ml_y[0] - float(np.interp(ml.x[0], x, y))
      if self.lp_dy is not None:
        self.lp_dy_rate += ((dy - self.lp_dy) / DT_MDL - self.lp_dy_rate) * DT_MDL / J_LEAD_TAU
      self.lp_dy = dy
    dy, rate = self.lp_dy, self.lp_dy_rate
    self.lead_leaving = dy is not None and (abs(dy) > LEAVE_DY or (abs(dy) > LEAVE_DY_MOVING and dy * rate > 0. and abs(rate) > LEAVE_RATE))
    easing = self.lp_a < -0.3 and self.lp_j > J_EASE
    self.lead_t_brake = float(np.clip(-self.lp_a / self.lp_j, LEAD_BRAKE_T_MIN, LEAD_BRAKE_T)) if easing else LEAD_BRAKE_T
    # where its braking ends: half this physics, half the model's own lead forecast (lowest speed over its 10 s). On
    # 714 frames of slowing leads (2026-11-14..18) physics alone came out > 3 m/s too slow 18% of the time (the
    # brake-then-go leads we clamped for), the model alone > 3 m/s too fast 20%; the blend 4% / 13%
    ml_v = list(ml.v) if ml is not None and ml.prob > LEAD_PROB and abs(ml.x[0] - d) < 5. + 0.15 * d else []
    if self.lp_a < -0.3 and ml_v:
      v_l = lead_one.vLead if lead_one.present else ml_v[0]
      v_end = 0.5 * max(v_l + self.lp_a * self.lead_t_brake, 0.) + 0.5 * max(min(ml_v) + v_l - ml_v[0], 0.)
      self.lead_t_brake = float(np.clip((v_l - v_end) / -self.lp_a, LEAD_BRAKE_T_MIN, LEAD_BRAKE_T))

  def mpc_lead(self, radarstate, v_ego: float):
    """radarState for the lead MPC with this module's lead prediction: a lead that keeps speeding up is extrapolated
    that way (aLeadTau), braking that eases fades sooner, and a lead pulling away at low speed is seen PULL_SHIFT on."""
    lead = radarstate.leadOne
    if self.mode < Mode.full or self.state == State.off or not lead.present or self.lp_d is None:
      return radarstate
    tau = lead.aLeadTau
    if self.pull_shift > 0. and lead.aLeadK > 0.:
      tau = min(tau, TAU_LEAD_LAUNCH)
    elif self.lp_a > A_LEAD_GO and lead.aLeadK > 0.:
      tau = min(tau, TAU_LEAD_GO)
    elif self.lead_t_brake < LEAD_BRAKE_T and lead.aLeadK < 0.:
      tau = max(tau, 2. / self.lead_t_brake ** 2)
    if tau == lead.aLeadTau and self.pull_shift == 0.:
      return radarstate
    one = SimpleNamespace(present=True, dRel=lead.dRel + self.pull_shift, vLead=lead.vLead, aLeadK=lead.aLeadK, aLeadTau=tau,
                          modelProb=lead.modelProb, radar=lead.radar)
    return SimpleNamespace(leadOne=one, leadTwo=radarstate.leadTwo)

  def apply(self, a_e2e: float, should_stop_e2e: bool) -> tuple[float, bool]:
    if self.mode >= Mode.full and self.follow_hold:
      a_e2e = max(a_e2e, 0.)
    if self.mode >= Mode.full and self.a_lift > max(a_e2e, 0.):
      a_e2e = self.a_lift
      should_stop_e2e = should_stop_e2e and not self.clear_stop
    if self.mode >= Mode.brake and self.a_brake is not None:
      a_e2e = min(a_e2e, self.a_brake)
    if self.mode >= Mode.brake and self.hold:
      should_stop_e2e = True  # stopping state at crawl: this car creeps through small decels in pid
    return a_e2e, should_stop_e2e

  def mpc_t_follow(self, v_ego: float, personality) -> float | None:
    """The lead MPC's time gap for aggressive and wet (standard); None keeps the stock personality gap."""
    if self.mode < Mode.full or personality == log.LongitudinalPersonality.relaxed:
      return None
    return float(np.interp(v_ego, T_FOLLOW_BP, T_FOLLOW_V))

  def actuate(self, a_target: float, v_ego: float, a_ego: float) -> float:
    """The command that makes this car deliver the planner's final target (see A_COAST). Never less braking than
    planned: a need past the powertrain adds an engaging request until the brakes are on, then follows the need."""
    if self.mode < Mode.brake or self.state == State.off:
      return a_target
    need = -a_target
    extra = 0.
    if need <= A_COAST - 0.1:
      self.brakes_on = False
      self.engage_t = 0.
    elif v_ego < BRAKE_ENGAGE_BP[0]:
      self.brakes_on = True  # slow, the brakes answer at once (2-5 m/s: -1.12 -> -1.06); below 2 m/s ~0.6x
      extra = need - need / float(np.interp(v_ego, CRAWL_DELIVERY_BP, CRAWL_DELIVERY_V))
    elif not self.brakes_on and (need > A_ENGAGE_ANY or (self.a_brake is not None and a_target >= self.a_brake - 1e-3 and
                                                          need > (A_ENGAGE_WET if self.wet else A_ENGAGE) and
                                                          (self.state != State.curve or need > A_ENGAGE_CURVE * (0.8 if self.wet else 1.)))):
      self.engage_t += DT_MDL
      level = float(np.interp(v_ego, BRAKE_ENGAGE_BP, BRAKE_ENGAGE_V)) + min(0.4 * max(self.engage_t - ENGAGE_WAIT, 0.), 0.5)
      extra = min(need - level, 0.)
    self.brakes_on = self.brakes_on or (need > A_COAST and a_ego < -ENGAGE_SEEN)
    if extra < self.a_extra:
      self.a_extra = max(extra, self.a_extra - J_ENGAGE * DT_MDL)
    else:
      self.a_extra = min(extra, self.a_extra + J_ENGAGE_OFF * DT_MDL) if need > A_COAST - 0.1 else 0.
    return float(max(a_target + self.a_extra, A_MIN))

  def update(self, model, lead_one, CS, enabled: bool, v_cruise: float, v_limit: float, healthy: bool,
             map_ahead: MapAhead = MAP_EMPTY) -> None:
    if self.mode == Mode.off or not enabled:
      self.reset()
      return

    v_ego = CS.vEgo
    self.odom += v_ego * DT_MDL
    # from rest until V_LAUNCH_END; a brake while rolling makes it ordinary driving again
    self.launching = ((self.launching or v_ego < V_STOP) and v_ego < V_LAUNCH_END and
                      not (self.a_brake is not None and v_ego > V_STOP))
    self.hazard_dist, self.hazard_kind, self.hazard_cert = map_ahead.hazard_dist, map_ahead.hazard_kind, map_ahead.hazard_cert
    primed = 0. <= self.hazard_dist < PRIME_RANGE

    x = np.array(model.position.x)
    v = np.maximum(np.array(model.velocity.x), 0.)
    t = np.array(model.position.t) if len(model.position.t) == len(x) else np.array(ModelConstants.T_IDXS[:len(x)])
    yaw_rate = np.array(model.orientationRate.z)
    if len(x) < 4 or len(v) != len(x) or len(yaw_rate) != len(x):
      self.reset()
      self.state = State.standby
      return

    # --- leads: radard lead (camera SCC11 point or vision) and the model's own lead
    leads = []
    if lead_one.present:
      leads.append((lead_one.dRel, lead_one.vLead, lead_one.aLeadK))
    model_lead = len(model.leadsV3) > 0 and model.leadsV3[0].prob > LEAD_PROB
    if model_lead:
      ml = model.leadsV3[0]
      leads.append((ml.x[0], ml.v[0], ml.a[0]))
    lead = min(leads, key=lambda ld: ld[0]) if leads else None
    was_leaving, was_going = self.lead_leaving, self.lp_a > A_LEAD_GO
    self.lead_predict(lead_one, model, x, np.array(model.position.y))

    # a lead that turned off or sped away reveals nothing to wait for
    if self.had_lead and lead is None and not (was_leaving or was_going):
      self.cutout_block = CUTOUT_BLOCK_FRAMES
    self.had_lead = lead is not None
    self.cutout_block = max(self.cutout_block - 1, 0)

    ttc = np.inf
    if lead is not None:
      d, v_l, a_l = lead
      if v_ego > v_l:
        ttc = d / (v_ego - v_l)
    # from coasting the brakes come in TAU_ONSET after they are first asked for: time already spent asking counts (a
    # constant TAU_ONSET kept the need escalating while they engaged, then they came in at that need)
    onset = max(TAU_ONSET - self.engage_t, TAU)
    tau = (TAU if self.brakes_on or CS.aEgo < -ENGAGE_SEEN else onset) + (WET_TAU_MARGIN if self.wet else 0.)
    # every lead hypothesis (camera radar point, model lead) is a possible obstacle: the most demanding one
    # brakes. Closest-wins picked a vision lead at 58 m doing 13 m/s over a stopped radar car at 79 m.
    # A lead coming to rest is a stop target (the stop profile below); a moving one is followed with lead_decel,
    # which aims LEAD_S0 behind its predicted path (normal following needs far less, the MPC keeps a time gap).
    # A slowing lead is also followed at our following gap behind where it is going: lift off at once, bring the brakes
    # in while little is needed. A lead leaving our lane is neither, unless about to be hit.
    a_lead = None
    a_req = 0.
    a_cmf = 0.
    lead_stops = []
    t_brake = self.lead_t_brake
    # hysteresis: the camera radar's aLeadK wanders +-0.3 behind a steady lead, which toggled the coast on and off
    self.lead_slowing = self.lp_d is not None and self.lp_a < (A_LEAD_SLOWING_OFF if self.lead_slowing else A_LEAD_SLOWING)
    self.lead_slowing_t = self.lead_slowing_t + DT_MDL if self.lead_slowing else 0.
    for ld in leads:
      if self.lead_leaving and ttc > TTC_SAFETY:
        continue
      x_l = lead_stop_point(*ld, at_rest=v_ego < 0.1, t_brake=t_brake)
      if x_l is None:
        a_req = max(a_req, lead_decel(ld[0], v_ego, ld[1], ld[2], tau, t_brake))
        if self.lead_slowing:
          v_f = max(ld[1] + self.lp_a * t_brake, 0.)
          s_des = 6. + float(np.interp(v_f, T_FOLLOW_BP, T_FOLLOW_V)) * v_f
          a_cmf = max(a_cmf, lead_decel(ld[0] - (s_des - LEAD_S0), v_ego, ld[1], self.lp_a, tau, t_brake))
          if ld[1] < v_ego + 0.5 and ld[0] < COAST_T * v_ego and v_f < v_ego - COAST_DV:
            a_cmf = max(a_cmf, A_COAST)  # the driver lifts off as soon as a lead up to ~4 s ahead slows
      else:
        lead_stops.append(x_l)
    if a_req > STOP_ONSET:
      a_lead = max(-a_req, A_MIN)
    if a_cmf > COAST_ON:
      established = self.lead_slowing_t >= LEAD_CMF_EST_T or self.lp_a < A_LEAD_HARD
      a_cmf = -min(a_cmf, A_LEAD_CMF_MAX) if a_cmf > A_LEAD_BRAKE_ON and established else -min(a_cmf, A_COAST)
      a_lead = a_cmf if a_lead is None else min(a_lead, a_cmf)
    self.lead_frames = self.lead_frames + 1 if a_lead is not None else 0
    if self.lead_frames < LEAD_MIN_FRAMES:
      a_lead = None
    self.lead_stop_frames = self.lead_stop_frames + 1 if lead_stops else 0
    if self.lead_stop_frames < LEAD_MIN_FRAMES:
      lead_stops = []
    # world-frame median: a vision lead's range jumps 5-10 m frame to frame (24d t=655: 59 -> 49 m asked -3.4)
    self.lead_stop_hist.append(self.odom + min(lead_stops) if lead_stops else None)
    recent = [s for s in self.lead_stop_hist if s is not None]
    if lead_stops and len(recent) >= 3:
      x_med = float(np.median(recent)) - self.odom
      lead_stops = [min(lead_stops) if min(lead_stops) < x_med - LEAD_JUMP else x_med]

    # --- confidence
    cur = np.interp(T_CMP, t, v)
    if self.prev_plan is not None:
      prev = np.interp(T_CMP + DT_MDL, *self.prev_plan)
      rms = float(np.sqrt(np.mean((cur - prev) ** 2)))
      self.c_plan += (1. - min(rms, 1.) - self.c_plan) * C_PLAN_ALPHA
    self.prev_plan = (t, v)

    radar_lead = lead_one.present and lead_one.radar
    if radar_lead and model_lead:
      ml = model.leadsV3[0]
      dd = (lead_one.dRel - ml.x[0]) / max(5., 0.1 * lead_one.dRel)
      dvl = (lead_one.vLead - ml.v[0]) / 1.5
      self.c_lead = float(np.exp(-dd ** 2 - dvl ** 2))
    elif radar_lead or model_lead:
      self.c_lead = 0.5  # single source
    else:
      self.c_lead = 1.

    # --- model stop point, latched in world frame so a late brake cannot make it chase away
    going = float(np.interp(LAUNCH_GO_T, t, v)) > LAUNCH_PLAN_V
    if v_ego > V_STOP:
      d_obs = plan_stop_distance(t, x, v)
    elif self.stop_latched and not going and self.stop_hist and self.stop_hist[-1] is not None:
      # the plan's stop is not looked for below V_STOP, so a latched stop dropped at rest (249 t=587: only the model's
      # own shouldStop held the car): it now holds until the model goes
      d_obs = self.stop_hist[-1] - self.odom
    else:
      d_obs = None
    if self.launching and d_obs is not None and d_obs < LAUNCH_STOP_NEAR and going:
      d_obs = None  # the plan's own speed still reads < V_STOP just after we pass it, while the plan accelerates
    self.stop_hist.append(None if d_obs is None else self.odom + d_obs)
    obs = [s for s in self.stop_hist if s is not None]
    s_model = None
    d_model = None
    stop_spread = 0.
    self.stop_miss = 0 if d_obs is not None else self.stop_miss + 1
    if len(obs) >= STOP_MIN_OBS and self.stop_miss <= STOP_MISS_MAX:
      recent = obs[-STOP_MEDIAN_N:]
      self.stop_frames += 1
      stop_spread = float(np.std(recent))
      x_stop = float(np.median(recent))
      # not behind a moving lead: a queue driving off moves the plan's stop with it while the model still brakes (2bf t=1591)
      if self.stop_latched and self.stop_x is not None and model.action.desiredAcceleration < E2E_BRAKING_HARD and (lead is None or lead[1] < V_LEAD_STOPPED):
        x_stop = min(x_stop, self.stop_x + STOP_RECEDE_V * DT_MDL)
      self.stop_x = x_stop
      d_model = x_stop - self.odom
    else:
      self.stop_frames = 0
      self.stop_x = None

    # --- the mapped stop sign or signal on our approach
    s_map = self.map_stop(map_ahead, v_ego, CS.aEgo, tau, t, x, v, np.array(model.position.y), d_model, leads,
                          model.action.desiredAcceleration, CS)

    if d_model is not None:
      d = d_model
      behind_lead = lead is not None and d > lead[0] - 12.
      at_hazard = self.hazard_dist >= 0. and abs(d - self.hazard_dist) < HAZARD_MATCH
      a_req = stop_decel(d - STOP_BUF, v_ego, CS.aEgo)
      # a stop sign, give-way or crossing has no yellow phase, so a late stop there is still braked for
      dilemma_possible = not (behind_lead or at_hazard) or self.hazard_kind == Kind.signal
      # a mapped stop, or a stopped lead the camera radar also sees, needs no waiting
      corroborated = at_hazard or (behind_lead and lead_one.present and lead_one.radar)
      held = self.stop_frames - (0 if corroborated else CORROBORATE_FRAMES)
      # a late yellow at a mapped signal stays the model's call: not braked for once DILEMMA_FRAMES pass either
      late_yellow = self.map_go and self.map_d_line is not None and abs(d - self.map_d_line) < HAZARD_MATCH
      # the plan stopping behind a lead that is still moving and not predicted to stop is it following that lead
      # (the MPC's and lead_decel's job); latching a stop there braked to rest behind leads that went on
      lead_moving = behind_lead and not lead_stops and lead[1] > V_LEAD_STOPPED and not at_hazard
      if not (lead_moving or late_yellow or (dilemma_possible and a_req > DILEMMA_ACCEL and self.stop_frames <= DILEMMA_FRAMES) or held < 0):
        # behind a lead the model plans its stop 8-10 m back at a queue (2026-11-05: stopped 11 m short, the
        # driver gassed up); the lead only moves on, so STOP_GAP behind where it is now is always safe
        s_model = max(d - STOP_BUF, lead[0] - STOP_GAP) if behind_lead else d - STOP_BUF

    c_plan = self.c_plan * float(np.exp(-(stop_spread / 1.5) ** 2))
    self.confidence = c_plan ** 0.4 * self.c_lead ** 0.3 * (1. if healthy else 0.)
    self.conf_ok = self.confidence >= (C_OFF if self.conf_ok else C_ON)

    # --- curves from the plan path: v_c = sqrt(a_lat / |kappa|)
    kappa = np.abs(yaw_rate) / np.maximum(v, CURVE_V_MIN)
    valid = (v > CURVE_V_MIN) & (x < CURVE_RANGE)
    a_curve = None
    self.v_curve = float(v_cruise)
    if valid.any():
      a_lat = np.interp(v[valid], A_LAT_BP, A_LAT_V)
      v_c = np.sqrt(a_lat / np.maximum(kappa[valid] * np.interp(t[valid], CURVE_FAR_BP, CURVE_FAR_K), 1e-4))
      reach = np.maximum(x[valid] - v_ego * TAU, 0.)
      self.v_curve = float(min(self.v_curve, np.min(np.sqrt(v_c ** 2 + 2 * A_CURVE_DECEL * reach))))
      # at least 1 s to shed speed, so being slightly fast mid-curve is not a hard brake; far points ask little
      a_pt = (v_ego ** 2 - np.minimum(v_c, v_ego) ** 2) / (2 * np.maximum(reach + v_ego, 0.1))
      blinker = CS.leftBlinker or CS.rightBlinker
      a_pt = np.where((v[valid] <= v_c) & (v[valid] < PLAN_SLOW * v_ego) & (blinker | (np.abs(yaw_rate[valid]) * v[valid] < PLAN_AY_MIN)),
                      0., a_pt)
      a_max = float(np.interp(v_ego, A_CURVE_MAX_BP, A_CURVE_MAX_V))
      a_req = float(np.max(np.minimum(a_pt, np.interp(t[valid], A_CURVE_FAR_BP, [a_max, min(a_max, A_CURVE_FAR)]))))
      if a_req > CURVE_ONSET:
        a_curve = -a_req
    plan_reach = float(np.interp(MAP_PLAN_T, t, x)) + MAP_MARGIN
    beyond = map_ahead.curve_dist > plan_reach
    if beyond.any():
      reach = np.maximum(map_ahead.curve_dist[beyond] - v_ego * TAU, 0.)
      v_m = map_ahead.curve_v[beyond]
      self.v_curve = float(min(self.v_curve, np.min(np.sqrt(v_m ** 2 + 2 * A_CURVE_DECEL * reach))))
      a_req = float(np.max((v_ego ** 2 - np.minimum(v_m, v_ego) ** 2) / (2 * (reach + v_ego))))
      if a_req > CURVE_ONSET:
        a_curve = min(a_curve if a_curve is not None else 0., -min(a_req, A_MAP_CURVE_MAX))
    lane_change = model.meta.laneChangeState != LaneChangeState.off
    if lane_change:
      a_curve = None  # the plan's yaw rate during a lane change is the lane change, not the road

    # --- turn hand-off: once the path bends into the turn, the model owns it
    k_near = float(np.max(kappa[t <= TURN_LOOKAHEAD_T]))
    if (CS.leftBlinker or CS.rightBlinker) and k_near > TURN_KAPPA:
      self.turning = True
      self.turn_exit = TURN_EXIT_FRAMES
    elif self.turning:
      self.turn_exit = self.turn_exit - 1 if k_near < TURN_KAPPA_EXIT else TURN_EXIT_FRAMES
      self.turning = self.turn_exit > 0

    # --- stop profile toward the nearest stop target: lift off once a little is needed, brake from the onset (ramp
    # in, track the constant decel that stops there), never fade into a creep, hold at standstill
    targets = [x_l - STOP_GAP for x_l in lead_stops] + [s for s in (s_model, s_map) if s is not None]
    s_stop = min(targets) if targets else None
    map_target = s_map is not None and s_stop == s_map
    self.stop_dist = -1. if s_stop is None else s_stop
    self.stop_target_miss = 0 if s_stop is not None else self.stop_target_miss + 1
    a_stop = None
    stop_emerg = False
    if s_stop is not None:
      # the wet margin brakes earlier; once braking it is not added again (it made a late stop end at -3.0 vs dry -2.4)
      a_req = stop_decel(s_stop, v_ego, CS.aEgo, tau - WET_TAU_MARGIN if self.wet and self.stop_latched else tau)
      # nor is it braked at once for: only for what the car needs (8 m/s wet stepped to -3.3 at a need of 2.5, 2.14 dry)
      stop_emerg = (stop_decel(s_stop, v_ego, CS.aEgo, tau - WET_TAU_MARGIN) if self.wet else a_req) >= A_STOP_EMERG
      if v_ego < STOP_LOW_V:
        a_req = min(a_req, A_STOP_LOW_V)
      if map_target and self.map_only:
        # a red committed with the model (whose later plan may only slow, not stop inside 10 s: 2bf t=1240) is braked
        # as hard as committing allowed
        a_req = min(a_req, A_MAP_STOP_MAX if self.map_kind == Kind.stop else DILEMMA_MAP)
      # the firm finish starts where it stops at the target; S_STOP_FIN short of there stopped a slow (8 m/s) stop
      # sign 4.3 m back and a wet one latched at its lower onset 1 m back
      near = v_ego < V_STOP_FIN and s_stop < v_ego ** 2 / (2 * A_STOP_FIN) + v_ego * (TAU if self.brakes_on else TAU_ONSET)
      on_v = (A_MAP_STOP_ON_V_WET if self.wet else A_MAP_STOP_ON_V) if map_target else (A_STOP_ON_V_WET if self.wet else A_STOP_ON_V)
      onset = a_req >= np.interp(v_ego, A_STOP_ON_BP, on_v) or near
      self.stop_latched = self.stop_latched or (onset and v_ego > V_STOP)
      if self.stop_latched:
        a_stop = -max(a_req, A_STOP_FIN) if near else -a_req
      elif a_req >= A_STOP_COAST and v_ego > V_STOP:
        a_stop = -min(a_req, A_COAST)
    elif self.stop_target_miss > STOP_MISS_MAX:
      self.stop_latched = False
    hold = self.stop_latched and (s_stop is None or s_stop < S_HOLD) and \
      (self.hold or (v_ego < V_HOLD and s_stop is not None and s_stop < S_STOP_FIN))
    released_at_rest = self.hold and not hold
    self.hold = hold
    stop_state = State.lead if lead_stops and s_stop == min(lead_stops) - STOP_GAP else State.stop

    # --- brake: lowest request wins; onset ramps at J_STOP_ON from the current decel (2026-11-05: 1.2-1.6 m/s^2
    # steps when a lead was found), except a need of A_STOP_EMERG or more for a stop or a lead under TTC_EMERG away (a
    # braking lead farther off is a prediction: 293 t=340 stepped -1.2 -> -3.5 in 0.2 s); release is rate limited
    requests = {State.lead: a_lead, State.curve: a_curve} if not self.turning else {State.lead: a_lead} if ttc < TTC_SAFETY else {}
    # a mapped line still ahead on the approach we are on is stopped at even when the path bends into a turn there
    if a_stop is not None and (not self.turning or ttc < TTC_SAFETY or map_target):
      requests[stop_state] = min(a_stop, requests.get(stop_state) or 0.)
    requests = {k: a for k, a in requests.items() if a is not None}
    brake_state = min(requests, key=requests.get) if requests else None
    a_brake = max(requests[brake_state], A_MIN) if requests else None
    emergency = a_brake is not None and -requests[brake_state] >= A_STOP_EMERG and (ttc < TTC_EMERG or (brake_state == State.stop and stop_emerg))
    if a_brake is not None and not emergency:
      prev = self.a_brake if self.a_brake is not None else min(CS.aEgo, 0.)
      # wet softens the gentle onsets only: a big need found late ramping in 30% slower ended harder (8 m/s: -2.65 vs -2.52)
      j_on = float(np.clip(-a_brake / STOP_RAMP_T, J_STOP_ON * (WET_JERK if self.wet else 1.), J_STOP_ON_MAX))
      a_brake = max(a_brake, prev - j_on * DT_MDL)
    if self.a_brake is not None and not released_at_rest:
      going = lead is None or self.lead_leaving or self.lp_a > A_LEAD_GO or self.lead_t_brake < LEAD_BRAKE_T
      released = self.a_brake + (J_BRAKE_RELEASE_GO if going and brake_state != State.stop else J_BRAKE_RELEASE) * DT_MDL
      if a_brake is None:
        a_brake = released if released < 0. else None
      else:
        a_brake = min(a_brake, released)
    self.a_brake = a_brake

    # --- the lead pulling away at low speed: the MPC sees it PULL_SHIFT further on (see mpc_lead)
    # only launching from rest: a shift that came and went while crawling made the MPC close in, then back off (ping-pong)
    pulling = self.launching and lead_one.present and lead_one.vLead > max(v_ego + 0.3, V_LEAD_STOPPED) and       self.lp_a > -0.2 and not self.lead_leaving
    shift = PULL_SHIFT * float(np.interp(v_ego, PULL_SHIFT_BP, [1., 0.])) if pulling else 0.
    self.pull_shift = float(np.clip(shift, self.pull_shift - PULL_SHIFT_DECAY * DT_MDL, self.pull_shift + PULL_SHIFT_RATE * DT_MDL))

    # --- lift toward min(cruise, curve speed, lead gap). The cruise target already holds the speed limit when speed limit
    # assist is on; otherwise the set speed is the driver's own choice
    v_t = min(v_cruise, self.v_curve)
    # launching behind leads that all pull away, the lead MPC (min() in the planner) paces us: the gap law follows the
    # lead's current speed and asked ~0.3 m/s^2 for the first 2 s of 80 recorded launches behind a lead
    pulling_away = self.launching and all(v_l > max(v_ego, V_LEAD_STOPPED) for _, v_l, _ in leads)
    if lead is not None and not pulling_away:
      d, v_l, a_l = lead
      gap = LIFT_GAP_S0 + float(np.interp(v_ego, T_FOLLOW_BP, T_FOLLOW_V)) * v_ego
      v_t = min(v_t, v_l + GAP_GAIN * (d - gap)) if a_l > -0.2 else min(v_t, v_ego)
    self.v_target = float(v_t)

    v_plan = float(np.interp(INTENT_T, t, v))
    da = model.action.desiredAcceleration
    intent_decel = v_plan - v_ego < INTENT_DECEL_DV or da < E2E_BRAKING
    intent_hard = v_plan - v_ego < INTENT_HARD_DV or da < E2E_BRAKING_HARD
    # hard gates cut the lift at once: the driver, a brake or stop of ours, a turn, the model braking hard, rest
    hard_ok = (not (CS.gasPressed or CS.brakePressed) and not self.turning and not intent_hard and
               self.stop_frames == 0 and self.a_brake is None and (v_ego > V_STOP or v_plan > LAUNCH_PLAN_V))
    # soft gates ramp it down: plan confidence, a lane change, mild model intent, a cut-out, a mapped stop/signal at
    # speed (a launch is the model's own go at that signal: no mapped-signal cap or block until V_LAUNCH_END)
    # closing that the gap law above asks for still counts: cutting the lift for it, then lifting again once slower, cycled
    # on->off 14.8/min while following (2026-11-14..18 logs; the model asks < -0.3 in 55% of frames closing > 1 m/s)
    following = lead is not None and lead[0] < FOLLOW_RANGE and \
      lead[1] > v_ego - FOLLOW_CLOSING - GAP_GAIN * max(lead[0] - LIFT_GAP_S0 - float(np.interp(v_ego, T_FOLLOW_BP, T_FOLLOW_V)) * v_ego, 0.)
    soft_ok = (self.conf_ok and not lane_change and not (intent_decel and not following) and
               (self.cutout_block == 0 or self.launching) and not (primed and v_ego > PRIME_V and not self.launching))
    if self.launching:
      a_lift_max, j_up, j_down = float(np.interp(v_ego, A_LAUNCH_BP, A_LAUNCH_V)), J_LAUNCH, J_LAUNCH
    else:
      a_lift_max, j_up, j_down = min(np.interp(v_ego, A_LIFT_BP, A_LIFT_V), A_LIFT_PRIMED if primed else np.inf), J_LIFT, J_LIFT_DOWN
    if self.wet:
      a_lift_max, j_up = a_lift_max * WET_ACCEL, j_up * WET_JERK
    # aimed at where the accel already on its way takes us: with the 0.5 s delay and lag a 2.0 launch overshot set speed
    target = float(np.clip((v_t - v_ego - LIFT_LEAD_T * max(CS.aEgo, 0.)) / LIFT_TAU, 0., a_lift_max)) if soft_ok else 0.
    a_lift = float(np.clip(target, self.a_lift - j_down * DT_MDL, self.a_lift + j_up * DT_MDL)) if hard_ok else 0.
    if hard_ok and self.launching and v_ego < V_STOP:  # a ramp at rest only adds dead time under the brake hold
      a_lift = max(a_lift, min(target, A_LAUNCH_START))
    self.a_lift = a_lift
    self.clear_stop = self.a_lift > CLEAR_STOP_ACCEL
    # following a steady lead the lead MPC (our T_FOLLOW) owns the gap: the model's mild decel wants a longer one, and
    # handing back to it each time the lift reached its target was the gas/brake ping-pong (old LA 14.8 cuts/min)
    self.follow_hold = following and hard_ok and soft_ok and not self.lead_slowing and not self.lead_leaving

    if CS.gasPressed:
      self.state = State.override
    elif brake_state is not None:
      self.state = brake_state
    elif self.turning:
      self.state = State.turn
    elif self.a_lift > 0.:
      self.state = State.launch if v_ego < 5. else State.cruise
    else:
      self.state = State.primed if primed else State.standby
