from collections import deque
from types import SimpleNamespace

import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.long_assist import (
  LongAssist, Mode, State, lead_decel, plan_stop_distance, stop_decel, A_MIN, A_MAP_CURVE_MAX, A_STOP_EMERG,
  A_LAUNCH_BP, A_LAUNCH_START, A_LAUNCH_V, CORROBORATE_FRAMES, DILEMMA_FRAMES, J_STOP_ON, STOP_GAP, STOP_ONSET, TAU, TAU_ONSET, TAU_LEAD_LAUNCH,
  A_LAT_BP, A_LAT_V, BRAKE_ENGAGE_BP, BRAKE_ENGAGE_V, J_ENGAGE, J_LIFT_DOWN, J_STOP_ON_MAX, LIFT_GAP_S0, T_FOLLOW_BP, T_FOLLOW_V, WET_ACCEL,
  MAP_ON_FRAMES, SIGNAL_GO_FRAMES,
)
from openpilot.sunnypilot.selfdrive.controls.lib.long_assist_map import EMPTY, Cert, Kind, MapAhead

T = np.array(ModelConstants.T_IDXS)


def make_model(v0, stop_at=None, accel=0., kappa=None, lead=None, desired_accel=0., lane_change=False, path_y=None):
  if stop_at is not None:
    a = v0 ** 2 / (2 * max(stop_at, 0.1))
    ts = v0 / a if a > 0 else 0.
    tc = np.minimum(T, ts)
    v = np.maximum(v0 - a * T, 0.)
    x = v0 * tc - a * tc ** 2 / 2
  else:
    v = np.maximum(v0 + accel * T, 0.)
    x = v0 * T + accel * T ** 2 / 2
  m = log.ModelDataV2.new_message()
  m.position.x = x.tolist()
  m.position.t = T.tolist()
  m.velocity.x = v.tolist()
  k = np.zeros_like(T) if kappa is None else kappa(x)
  m.orientationRate.z = (k * v).tolist()
  if path_y is not None:
    m.position.y = path_y(x).tolist()
  if lead is not None:
    ld = m.init('leadsV3', 1)[0]
    ld.prob = 0.9
    ld.x, ld.v, ld.a = [lead[0]] * 6, [lead[1]] * 6, [lead[2]] * 6
  m.action.desiredAcceleration = desired_accel
  m.meta.laneChangeState = 'laneChangeStarting' if lane_change else 'off'
  return m


def make_lead(present=False, d=0., v=0., a=0., radar=True):
  return log.RadarState.LeadData.new_message(present=present, dRel=d, vLead=v, aLeadK=a, radar=radar)


def make_cs(v, gas=False, blinker=False, a=0., buttons=()):
  return SimpleNamespace(vEgo=v, aEgo=a, gasPressed=gas, brakePressed=False, leftBlinker=blinker, rightBlinker=False,
                         buttonEvents=[SimpleNamespace(type=b, pressed=True) for b in buttons])


def run(la, frames, model, lead=None, cs=None, v_cruise=30., v_limit=0., map_ahead=EMPTY):
  for _ in range(frames):
    la.update(model, lead or make_lead(), cs, True, v_cruise, v_limit, True, map_ahead)


def hazard(dist, kind):
  return MapAhead(np.zeros(0), np.zeros(0), dist, kind)


class TestPlanStopDistance:
  def test_stop_found(self):
    m = make_model(15., stop_at=60.)
    d = plan_stop_distance(T, np.array(m.position.x), np.array(m.velocity.x))
    assert d is not None and abs(d - 60.) < 2.

  def test_no_stop_when_cruising(self):
    m = make_model(15.)
    assert plan_stop_distance(T, np.array(m.position.x), np.array(m.velocity.x)) is None


class TestLongAssist:
  def setup_method(self):
    self.la = LongAssist()
    self.la.mode = Mode.full

  def test_off_and_shadow_never_change_output(self):
    for mode in (Mode.off, Mode.shadow):
      la = LongAssist()
      la.mode = mode
      run(la, 20, make_model(15., stop_at=30.), cs=make_cs(15.))
      assert la.apply(0.5, True) == (0.5, True)
    assert la.a_brake is not None  # shadow still computes

  def test_dilemma_then_fast_ramp(self):
    # stop needing > 3 m/s^2 that just appeared: not amplified while fresh, then opens fast
    m = make_model(20., stop_at=40.)
    run(self.la, 5, m, cs=make_cs(20.))
    assert self.la.a_brake is None
    run(self.la, DILEMMA_FRAMES + 8, m, cs=make_cs(20.))
    assert self.la.a_brake is not None and self.la.a_brake <= -3.0

  def test_radar_confirmed_lead_stop_needs_no_wait(self):
    m = make_model(15., stop_at=50.)
    run(self.la, 5, m, lead=make_lead(True, 55., 0., 0.), cs=make_cs(15.))
    assert self.la.a_brake is not None and self.la.a_brake <= -A_STOP_EMERG

  def test_stop_waits_for_corroboration_then_ramps(self):
    m = make_model(15., stop_at=80.)
    run(self.la, 4 + CORROBORATE_FRAMES - 2, m, cs=make_cs(15.))
    assert self.la.a_brake is None  # a flicker of a few frames never brakes
    run(self.la, 2, m, cs=make_cs(15.))
    assert -0.3 < self.la.a_brake < 0.  # the stop profile ramps in
    run(self.la, 10, m, cs=make_cs(15.))
    assert -J_STOP_ON_MAX * 12 * DT_MDL - 1e-6 <= self.la.a_brake <= -J_STOP_ON * 12 * DT_MDL + 1e-6
    assert self.la.state == State.stop

  def test_flicker_never_brakes(self):
    for _ in range(5):
      run(self.la, 6, make_model(15., stop_at=60.), cs=make_cs(15.))
      run(self.la, 6, make_model(15.), cs=make_cs(15.))
      assert self.la.a_brake is None

  def test_lead_braking_without_plan_stop(self):
    run(self.la, 3, make_model(20.), lead=make_lead(True, 40., 10., -2.), cs=make_cs(20.))
    assert self.la.state == State.lead
    assert A_MIN <= self.la.a_brake < -3.0

  def test_stopped_lead_found_far_ramps_to_its_stop(self):
    # 2026-11-04 commute: stopped car first seen at 79 m from 14.6 m/s, closing rate 0.12/s
    onset = TAU_ONSET
    assert 1.3 < stop_decel(79. - STOP_GAP, 14.6, 0., TAU) < stop_decel(79. - STOP_GAP, 14.6, 0., onset) < 1.9
    d = 79.
    for n in range(1, 21):
      d -= 14.6 * DT_MDL
      self.la.update(make_model(14.6), make_lead(True, d, 0., 0.), make_cs(14.6), True, 30., 0., True)
      if n == 3:
        assert self.la.state == State.lead and self.la.a_brake < 0.
    need = stop_decel(d - STOP_GAP, 14.6, 0., onset)  # the car never slows here: the need keeps growing
    assert -need - 1e-6 <= self.la.a_brake <= -J_STOP_ON * 18 * DT_MDL + 1e-6  # ramping in since frame 3

  def test_curve_ahead(self):
    m = make_model(20., kappa=lambda x: np.where(x > 100., 0.015, 0.))
    run(self.la, 20, m, cs=make_cs(20.))
    assert self.la.state == State.curve
    assert -1.5 <= self.la.a_brake < -0.4
    assert self.la.v_curve < 20.
    run(self.la, 3, make_model(20., kappa=lambda x: np.where(x > 100., 0.01, 0.), lane_change=True), cs=make_cs(20.))
    assert self.la.state != State.curve

  def test_turn_hands_off(self):
    m = make_model(8., stop_at=25., kappa=lambda x: np.full_like(x, 0.05))
    run(self.la, 15, m, cs=make_cs(8., blinker=True))
    assert self.la.turning and self.la.state == State.turn
    assert self.la.a_brake is None and self.la.a_lift == 0.

  def test_lift_to_set_speed(self):
    # the set speed, not the mapped speed limit (33 m/s set, 30 m/s limit: the model's +0.1 paced us, 2026-11-14..18)
    m = make_model(10., accel=0.3)
    run(self.la, 40, m, cs=make_cs(10.), v_cruise=10.8, v_limit=10.2)
    assert abs(self.la.a_lift - 0.8) < 0.05 and self.la.v_target == 10.8  # (10.8 - 10) / LIFT_TAU
    run(self.la, 40, m, cs=make_cs(10.), v_cruise=20., v_limit=12.)
    assert self.la.state == State.cruise
    assert abs(self.la.a_lift - 1.25) < 0.05  # capped at 1.25 at 10 m/s
    a, _ = self.la.apply(0.1, False)
    assert a == self.la.a_lift
    # lift never lowers a stronger model accel
    assert self.la.apply(1.5, False)[0] == 1.5

  def test_lift_blocked(self):
    m = make_model(10., accel=0.3)
    for kwargs in ({'cs': make_cs(10., gas=True), 'model': m},
                   {'cs': make_cs(10.), 'model': make_model(10., accel=0.3, desired_accel=-0.5)},
                   {'cs': make_cs(10.), 'model': make_model(10., accel=0.3, lane_change=True)}):
      la = LongAssist()
      la.mode = Mode.full
      run(la, 40, kwargs['model'], cs=kwargs['cs'], v_cruise=20.)
      assert la.a_lift == 0.

  def test_launch_and_stopped_lead(self):
    m = make_model(0., accel=1.0)
    run(self.la, 40, m, cs=make_cs(0.), v_cruise=20.)
    assert self.la.state == State.launch and self.la.clear_stop
    assert self.la.apply(0.0, True) == (self.la.a_lift, False)

    la = LongAssist()
    la.mode = Mode.full
    run(la, 40, m, lead=make_lead(True, 6., 0., 0.), cs=make_cs(0.), v_cruise=20.)
    assert not la.clear_stop and la.a_lift < 0.2

  def test_closed_loop_stop_with_stuck_model(self):
    # The model plans a stop at X_STOP but its own action only asks for -0.3 m/s^2; the car is Car below
    X_STOP = 90.
    car = Car(15.)
    a_min = 0.
    for _ in range(int(30 / DT_MDL)):
      m = make_model(car.v, stop_at=X_STOP - car.x, desired_accel=-0.3)
      self.la.update(m, make_lead(), make_cs(car.v, a=car.a), True, 30., 0., True)
      a_t, ss = self.la.apply(-0.3, False)
      car.step(self.la.actuate(a_t, car.v, car.a), ss)
      a_min = min(a_min, car.a)
      if car.v == 0.:
        break
    assert car.v == 0.
    assert X_STOP - 4. < car.x <= X_STOP
    assert a_min >= -2.4  # the brakes come in ~1.4 s after asked at 15 m/s (Car.ASK_V); before that LA's need escalated to -2.5

  def test_zero_lift_never_cancels_model_brake(self):
    assert self.la.a_lift == 0.
    assert self.la.apply(-0.3, True) == (-0.3, True)

  def test_map_curve_brakes_gently(self):
    curve = MapAhead(np.array([150., 200.]), np.array([8., 8.]), -1., Kind.none)
    run(self.la, 20, make_model(25.), cs=make_cs(25.), map_ahead=curve)
    assert self.la.state == State.curve
    assert self.la.a_brake == -A_MAP_CURVE_MAX
    assert self.la.v_curve < 25.

  def test_stop_sign_trusted_at_once_even_when_late(self):
    m = make_model(20., stop_at=40.)
    run(self.la, 4, m, cs=make_cs(20.), map_ahead=hazard(42., Kind.stop))
    assert self.la.a_brake is not None  # no corroboration wait, no yellow-light skip
    run(self.la, 6, m, cs=make_cs(20.), map_ahead=hazard(42., Kind.stop))
    assert self.la.a_brake < -3.0

  def test_signal_keeps_dilemma_rule(self):
    run(self.la, 5, make_model(20., stop_at=40.), cs=make_cs(20.), map_ahead=hazard(42., Kind.signal))
    assert self.la.a_brake is None

  def test_primed_blocks_lift_at_speed_not_launch(self):
    run(self.la, 40, make_model(10., accel=0.3), cs=make_cs(10.), v_cruise=20., map_ahead=hazard(100., Kind.signal))
    assert self.la.a_lift == 0. and self.la.state == State.primed

    # a launch is the model's own go at that signal: not capped (2026-11-07/08 road test)
    la = LongAssist()
    la.mode = Mode.full
    run(la, 60, make_model(0., accel=1.0), cs=make_cs(0.), v_cruise=20., map_ahead=hazard(15., Kind.signal))
    assert la.a_lift == A_LAUNCH_V[0]


class TestLeadDecel:
  def test_stopped_lead_is_its_stop_point(self):
    # 13 m/s, stopped car at 52 m: needed ~2.2 m/s^2; the old relative formula asked 3.5 with a noisy a_lead
    assert abs(lead_decel(52.4, 13., 0., -1.5) - 13. ** 2 / (2 * (48.4 - 13. * 0.7))) < 1e-6

  def test_slower_lead_at_constant_speed(self):
    # 20 m/s on a 10 m/s lead 60 m ahead: close 7 m during the latency, then dv^2 / 2 gap
    assert abs(lead_decel(60., 20., 10., 0.) - 100. / (2 * (56. - 7.))) < 0.1

  def test_brake_tap_is_not_a_full_stop(self):
    full_stop = 20. ** 2 / (2 * (36. + 20. ** 2 / 4. - 20. * 0.7))
    assert 0.3 < lead_decel(40., 20., 20., -2.) < 0.8 * full_stop

  def test_following_with_alead_noise_asks_nothing(self):
    assert lead_decel(30., 15., 15., -0.5) < STOP_ONSET  # below the brake onset
    assert lead_decel(30., 15., 16., 0.3) == 0.

  def test_standstill_and_creep(self):
    assert lead_decel(3., 0., 0.5, 0.) == 0.          # launch behind a close lead is never braked
    assert lead_decel(3.5, 1., 0., 0.) <= 1.5          # creeping up behind a stopped car ends gently


class Car:
  """This Elantra in closed loop: 0.5 s actuator delay, then a 0.3 s lag. Brakes as logged 2026-11-07..09 (19 routes):
  the SCC slows us with the powertrain alone (<= 0.35 m/s^2) until asked past ENGAGE_V for ASK_V, then the friction
  brakes track 1:1 until the request is above -0.25; slower than 3 m/s they answer at once, ~0.6x below 2 m/s, where
  idle creep beats small decels; longcontrol's stopping state (v < 0.3 with a target < 0.1, or any shouldStop) ramps to
  stopAccel -2 at 1 m/s^3."""
  N_DELAY = int(0.5 / DT_MDL)
  # a little under what LA asks (BRAKE_ENGAGE_V). 217 onsets from coasting 2026-11-09..29: -1.5 held 3-8 s never brought
  # them in 40+ times at 9-35 m/s; past -1.8 at 12-22 m/s they came in a median 0.6-0.8 s later, 0.8-1.0 s at 9-12 and 22+
  ENGAGE_BP, ENGAGE_V = [3., 8., 11., 22.], [0.75, 1.15, 1.75, 1.95]
  # how long it must be asked past ENGAGE_V: the onset is 0.5 s delay + 0.3 s lag + this
  ASK_BP, ASK_V = [10., 15.], [0.3, 0.1]
  POWERTRAIN = 0.35

  def __init__(self, v):
    self.v, self.a, self.x = v, 0., 0.
    self.delay = deque([0.] * self.N_DELAY, maxlen=self.N_DELAY)
    self.stopping = False
    self.out = 0.
    self.brakes = False
    self.ask = 0.

  def step(self, a_target, should_stop):
    should_stop = should_stop or (self.v < 0.3 and a_target < 0.1)
    self.stopping = should_stop
    self.out = max(min(self.out, 0.) - 1.0 * DT_MDL, -2.0) if self.stopping else a_target
    cmd = self.delay[0]
    self.delay.append(self.out)
    self.ask = self.ask + DT_MDL if -cmd >= np.interp(self.v, self.ENGAGE_BP, self.ENGAGE_V) else 0.
    if cmd > -0.25:
      self.brakes = False
    elif self.v < 3. or self.ask >= np.interp(self.v, self.ASK_BP, self.ASK_V):
      self.brakes = True
    if cmd < 0.:
      a_cmd = np.interp(self.v, [1., 3.], [0.6, 1.0]) * cmd if self.brakes else max(cmd, -self.POWERTRAIN)
    else:
      a_cmd = cmd
    creep = 0. if self.stopping and self.v == 0. else 0.4 * max(0., 1. - self.v / 2.)  # 238 t=569: crept at -2 + StopReq
    # a positive request is tracked on the total: idle creep only shows below it (238 t=752: 0.2-0.3 asked, 0.5 got)
    a_new = a_cmd + creep if cmd < 0. else max(cmd, creep)
    self.a += (a_new - self.a) * DT_MDL / 0.3
    self.v = max(self.v + self.a * DT_MDL, 0.)
    if self.v == 0.:
      self.a = max(self.a, 0.) if a_new >= 0. else 0.
    self.x += self.v * DT_MDL


def drive_to_lead(la, v0, lead_x, lead_v, lead_a, base, model_stop_short=8., seconds=40.):
  """Close the loop on a lead that brakes to a stop. base(v, gap) is the stock planner (model/MPC) without LA;
  the model plans its own stop model_stop_short behind the lead once the lead has stopped, as it did on 2026-11-05."""
  car = Car(v0)
  log = []
  for _ in range(int(seconds / DT_MDL)):
    lead_v = max(lead_v + lead_a * DT_MDL, 0.)
    lead_a = lead_a if lead_v > 0. else 0.
    lead_x += lead_v * DT_MDL
    gap = lead_x - car.x
    a_base = base(car.v, gap)
    stop_at = gap - model_stop_short if lead_v == 0. and car.v > 1. else None
    m = make_model(car.v, stop_at=max(stop_at, 0.5) if stop_at is not None else None, accel=a_base, desired_accel=a_base)
    la.update(m, make_lead(True, float(gap), float(lead_v), float(lead_a)), make_cs(car.v, a=car.a), True, 30., 0., True)
    a_t, ss = la.apply(a_base, False)
    car.step(la.actuate(min(a_t, a_base), car.v, car.a), ss)
    log.append((car.v, gap, car.a, a_t, getattr(la, 'hold', False)))
  return np.array(log)


def creeping_base(v, gap):
  # stock e2e approaching a stopped car on 2026-11-05: -0.3..-0.5 down to ~1.5 m/s, then ~-0.1 at a crawl
  return -0.08 if v < 1.5 else (-0.4 if gap < 40. else 0.)


class TestClosedLoopStops:
  def setup_method(self):
    self.la = LongAssist()
    self.la.mode = Mode.brake

  def check_stop(self, log, gap_lo=4.0, gap_hi=6.5, a_min=-2.6):
    v, gap, a = log[:, 0], log[:, 1], log[:, 2]
    stop = np.flatnonzero(v < 0.05)
    assert stop.size, "never stopped"
    k = stop[0]
    assert gap_lo <= gap[k] <= gap_hi, f"stopped {gap[k]:.1f} m behind"
    assert v[k:].max() < 0.05 and gap[k:].min() > gap[k] - 0.2, "rolled after the stop"
    assert a.min() >= a_min
    crawl = np.sum((v > 0.05) & (v < 1.5)) * DT_MDL
    assert crawl < 2.5, f"crawled {crawl:.1f} s"
    return k

  def test_creep_to_stopped_lead(self):
    # 0000023b t=86-104: 10.6 m/s, lead 33.5 m ahead at 7.4 m/s braking to a stop. Stock + old LA stopped 5.8 m
    # behind, crept at 0.3-0.6 m/s while longcontrol bounced at 0.3 m/s, and the driver braked at 3.8 m.
    log = drive_to_lead(self.la, 10.6, 33.5, 7.4, -0.9, creeping_base)
    self.check_stop(log)
    assert self.la.hold and self.la.apply(0., False)[1]

  def test_creep_after_short_stop(self):
    # 00000238 t=558-581: 5.3 m/s, lead 18 m ahead at 5.6 m/s braking to a stop: old LA let the car crawl
    # 7.5 -> 3.2 m over 14 s and only braked at 4.1 m
    self.check_stop(drive_to_lead(self.la, 5.3, 18., 5.6, -1.4, creeping_base))

  def test_queue_stop_not_short(self):
    # 00000238 t=1148-1170: 18.8 m/s, a queue at a light; the model planned its stop ~10 m behind the minivan and LA
    # followed it to 11 m, the driver gassed up. Now the stop target is STOP_GAP behind the lead.
    # a lead braking at -4: deployed LA peaked -3.3 on this plant (the brakes came in late)
    log = drive_to_lead(self.la, 18.8, 68., 16.8, -4.0, lambda v, gap: -0.3, model_stop_short=10.)
    self.check_stop(log, a_min=-2.9)  # 2026-11-09 LA peaks -3.15 on this plant (brakes in ~1.4 s after asked)

  def test_far_stopped_lead_coasts_then_one_decel(self):
    # 238 t=128: stopped queue ~110 m ahead from 15.4 m/s, stock planner not braking yet. Road test 2026-11-09 asked
    # for the decel to start sooner and smaller: it lifts off at once, brings the brakes in once, one smooth decel.
    # Deployed LA on the old plant: braked from 97 m, peak -1.7, crawl 2.2 s. The measured plant only brings the brakes in
    # once asked ~1.8 at 15 m/s, so the peak is that engaging bite
    log = drive_to_lead(self.la, 15.4, 130., 0., 0., lambda v, gap: 0.)
    gap, a, a_t = log[:, 1], log[:, 2], log[:, 3]
    k = self.check_stop(log)
    assert gap[np.flatnonzero(a < -0.2)[0]] > 105.  # off the gas as soon as the queue is seen
    assert np.all(np.abs(np.diff(a_t[:k])) / DT_MDL < 3.0)  # requests jerk-limited (the brakes' own bite is the car's)
    assert -float(np.interp(15.4, BRAKE_ENGAGE_BP, BRAKE_ENGAGE_V)) <= a[:k].min() <= -0.9
    assert np.sum((log[:k, 0] > 0.05) & (log[:k, 0] < 1.5)) * DT_MDL < 2.0

  def test_late_stopped_lead_brakes_at_once(self):
    # a stopped car found at 35 m from 15 m/s needs ~5 m/s^2: never ramped, same as before
    run(self.la, 3, make_model(15.), lead=make_lead(True, 35., 0., 0.), cs=make_cs(15.))
    assert self.la.a_brake == A_MIN

  def test_hold_releases_when_lead_leaves(self):
    log = drive_to_lead(self.la, 5.3, 18., 5.6, -1.4, creeping_base, seconds=20.)
    assert self.la.hold
    gap = log[-1, 1]
    for _ in range(10):  # the lead pulls away and the plan launches
      gap += 0.1
      self.la.update(make_model(0., accel=1.0), make_lead(True, float(gap), 2.0, 1.0), make_cs(0.), True, 30., 0., True)
    assert not self.la.hold and self.la.a_brake is None
    assert self.la.apply(1.0, False) == (1.0, False)


def mpc_like(v, gap, v_l, a_l):
  """Stand-in for the lead MPC (aggressive): pulls toward its 6 m + 1.25 s comfort distance and the lead's speed. Fit to
  its logged launches behind a car pulling away (238 t=752, 22a t=770): 0.15-0.2 at first, 0.5-0.75 after 2 s."""
  desired = 6. + 1.25 * v + (v ** 2 - v_l ** 2) / (2 * 2.5)
  return float(np.clip(0.1 * (gap - desired) + 0.2 * (v_l - v) + 0.25 * max(a_l, 0.), -3.5, 2.0))


def model_launch_da(t_go):
  # the model's own launch on 2026-11 drives: ~0.3-0.9 m/s^2 over the first 2 s
  return float(np.clip(0.4 * t_go, 0., 0.8))


def launch(la, lead=None, seconds=12., v_cruise=15., green=1.0, map_ahead=EMPTY, lag_v0=0.15, a_noise=0.):
  """Closed loop from rest. lead=(gap, accel, t_move): a stopped lead that pulls away at t_move. The planner is
  min(MPC stand-in, cruise, LA-applied e2e) with shouldStop = any; the model's plan lags our speed by lag_v0.
  a_noise: the radar's aLeadK reads this for the lead's first 1 s of motion (logged: -0.1..-0.4 at walking pace)."""
  car = Car(0.)
  car.stopping = True
  a_cruise, lead_x, lead_v, lead_a = 2., 1e3, 30., 0.  # engaged at rest, the planner's a_cruise has long reached 2
  ml_v = 0.
  if lead is not None:
    lead_x, lead_a_go, t_move = lead
    lead_v = 0.
  log = []
  for k in range(int(seconds / DT_MDL)):
    t = k * DT_MDL
    if lead is not None:
      lead_a = lead_a_go if t >= t_move else 0.
      lead_v += lead_a * DT_MDL
      lead_x += lead_v * DT_MDL
      ml_v += (lead_v - ml_v) * DT_MDL / 0.2  # logged launches: the model's lead speed trails the radar's 0.1-0.2 s
    gap = lead_x - car.x
    t_go = t - green if lead is None else t - t_move - 0.3
    go = t_go > 0.
    da = min(model_launch_da(t_go), max(v_cruise - car.v, 0.)) if go else -0.05  # the model does not pass set speed
    v0 = max(car.v - lag_v0, 0.)
    m = make_model(v0, accel=1.0 if go else 0., desired_accel=da,
                   lead=(float(gap), float(ml_v), float(lead_a)) if lead is not None else None)
    a_read = a_noise if a_noise and lead is not None and 0. < t - t_move < 1.0 else lead_a
    radar = make_lead(lead is not None, float(gap), float(lead_v), float(a_read))
    la.update(m, radar, make_cs(car.v, a=car.a), True, v_cruise, 0., True, map_ahead)
    a_e2e, ss_e2e = la.apply(da, car.v < 0.3 and da < 0.1)
    a_mpc = mpc_like(car.v, gap, lead_v, lead_a) if lead is not None else 2.0
    a_cruise = float(np.clip(np.clip(v_cruise - car.v, -0.5, 2.0), a_cruise - 1.6 * DT_MDL, a_cruise + 1.6 * DT_MDL))
    a_t = min(a_mpc, a_cruise, a_e2e)
    ss = ss_e2e or any(car.v < 0.3 and a < 0.1 for a in (a_mpc, a_cruise))
    car.step(la.actuate(a_t, car.v, car.a), ss)
    log.append((t, car.v, car.a, a_t, a_mpc, a_e2e, gap, la.hold))
  return np.array(log)


def launch_stats(log, t0):
  t, v, a = log[:, 0], log[:, 1], log[:, 2]
  move = t[np.flatnonzero((t >= t0) & (v >= 0.3))[0]]
  t8 = t[np.flatnonzero(v >= 8.)[0]] - move
  a2 = a[(t >= move) & (t <= move + 2.)].max()
  return move - t0, t8, a2


class TestClosedLoopLaunch:
  def setup_method(self):
    self.la = LongAssist()
    self.la.mode = Mode.full

  def check_smooth(self, log):
    moving = (log[:-1, 1] > 0.05) & (log[1:, 1] > 0.05)  # at rest the plant's accel is not physical
    jerk = np.abs(np.diff(log[:, 2]))[moving] / DT_MDL
    assert jerk.max() <= 3.0, f"jerk {jerk.max():.1f}"

  def test_no_lead_green_light(self):
    # driver: 0-8 m/s in 6.2 s, first-2 s peak 1.88; before this fix lift built over ~1 s and the model paced the rest
    log = self.run_check(launch(self.la, green=1.0, seconds=16.), 1.0)
    # the stand-in model and cruise taper at tau 1 s with no delay compensation, so the plant's 0.8 s delay + lag carries
    # it ~0.2 m/s past set speed whoever leads; old LA reached 15.3 too, which a 12 s run used to end before
    assert log[:, 1].max() <= 15.25

  def test_no_lead_launch_starts_firm_wet_too(self):
    # 280/281 2026-11-19 ("standard" = wet): the lift ramped from 0 at rest (0.7x jerk) to 1.28 and the driver gassed.
    # Both start firm at rest; wet then builds gentler (0.8x) for the rain
    for wet, t8_max, a2_min in ((False, 4.5, 1.9), (True, 5.5, 1.55)):
      la = LongAssist()
      la.mode = Mode.full
      la.wet = wet
      log = launch(la, green=1.0)
      t, a_e2e = log[:, 0], log[:, 5]
      go = t[np.flatnonzero(a_e2e >= A_LAUNCH_START)[0]] - 1.0
      assert go <= 2 * DT_MDL, f"wet={wet}: lift reached {A_LAUNCH_START} {go:.2f} s after the plan went"
      delay, t8, a2 = launch_stats(log, 1.0)
      assert delay < 1.0 and t8 < t8_max and a2 >= a2_min, f"wet={wet}: moved {delay:.2f} s, 0-8 m/s {t8:.1f} s, peak {a2:.2f}"

  def test_no_lead_at_mapped_signal(self):
    # most launches are at mapped signals: lift was capped at 1.0 there and cut to 0 above 5 m/s
    self.run_check(launch(self.la, green=1.0, map_ahead=hazard(8., Kind.signal)), 1.0)

  def run_check(self, log, t0):
    delay, t8, a2 = launch_stats(log, t0)
    assert delay < 1.25, f"moved {delay:.2f} s after the plan went"  # 0.5 s delay + 0.3 s lag + jerk ramp to 0.3 m/s
    assert t8 < 5.5, f"0-8 m/s in {t8:.1f} s"
    assert 1.6 <= a2 <= 2.1, f"first-2 s peak {a2:.2f}"
    self.check_smooth(log)
    return log

  def test_lead_pulls_away_noisy_alead(self):
    # a car pulling away reads a noisy negative aLeadK at walking pace: that was a stop point a metre on, and LA held
    # us at the line until it read >= 0
    self.test_lead_pulls_away(a_noise=-0.4)

  def test_lead_pulls_away(self, a_noise=0.):
    # LA's own stop behind a lead, then the car pulls away at 1.5 m/s^2: the hold lets go as soon as it moves, LA never
    # paces the launch (the MPC does) and never asks more than it
    stop = drive_to_lead(self.la, 5.3, 18., 5.6, -1.4, creeping_base, seconds=20.)
    assert self.la.hold
    log = launch(self.la, lead=(float(stop[-1, 1]), 1.5, 1.0), a_noise=a_noise)
    t, v, a_t, a_mpc, a_e2e, gap, hold = log[:, 0], log[:, 1], log[:, 3], log[:, 4], log[:, 5], log[:, 6], log[:, 7]
    assert np.all(a_t <= a_mpc + 1e-9)
    assert v[t < 1.0].max() < 0.05 and hold[t < 1.0].all()  # held until the lead moves
    released = t[np.flatnonzero(hold == 0)[0]]
    assert released < 1.0 + 0.6  # the lead reads > 0.5 m/s after 0.35 s, then the 3-frame miss
    # from release on, LA (and the slower model under it) never paces below min(MPC, launch profile)
    paced = (t > released + 0.6) & (v < 8.)
    assert np.all(a_e2e[paced] >= np.minimum(a_mpc[paced], np.interp(v[paced], A_LAUNCH_BP, A_LAUNCH_V)) - 1e-6)
    assert gap.min() >= 4.0
    self.check_smooth(log)

  def test_lead_launch_then_stop_again(self):
    # stop-and-go: after the launch the lead brakes to a stop again; LA still stops behind it as before
    la = self.la
    log = launch(la, lead=(5., 1.5, 1.0), seconds=9.)
    car_v, gap = log[-1, 1], log[-1, 6]
    lead_v = 1.5 * 8.
    assert car_v > 5.
    TestClosedLoopStops.check_stop(None, drive_to_lead(la, car_v, gap, lead_v, -2.0, creeping_base, seconds=25.))

  def test_spurious_stop_at_launch_ignored(self):
    # the model's own speed reads < V_STOP for ~0.5 s after we pass it while its plan accelerates: not a stop
    for v in np.arange(0., 1.5, 0.05):
      self.la.update(make_model(max(v - 0.2, 0.), accel=1.0, desired_accel=0.5), make_lead(), make_cs(v), True, 15., 0., True)
      assert self.la.stop_frames == 0 and self.la.a_brake is None


class TestActuate:
  """The planner's final target -> what this car's brakes need (see long_assist A_COAST)."""
  def setup_method(self):
    self.la = LongAssist()
    self.la.mode = Mode.full
    run(self.la, 3, make_model(15.), cs=make_cs(15.))

  def test_passes_through_off_shadow_and_powertrain_range(self):
    for a in (1.0, 0., -0.2, -0.5):
      assert self.la.actuate(a, 15., 0.) == a
    la = LongAssist()
    la.mode = Mode.shadow
    run(la, 3, make_model(15.), cs=make_cs(15.))
    assert la.actuate(-1.2, 15., 0.) == -1.2

  def test_own_brake_brings_the_brakes_in_then_follows_the_need(self):
    self.la.a_brake = -0.8
    level = float(np.interp(15., BRAKE_ENGAGE_BP, BRAKE_ENGAGE_V))
    cmds = [self.la.actuate(-0.8, 15., 0.) for _ in range(20)]
    assert np.all(np.diff(cmds) >= -J_ENGAGE * DT_MDL - 1e-9)  # the extra request ramps in
    assert abs(cmds[-1] + level) < 1e-6
    for _ in range(20):  # the brakes are on (decel past what the powertrain alone gives, ENGAGE_SEEN)
      cmd = self.la.actuate(-0.8, 15., -1.0)
    assert abs(cmd + 0.8) < 1e-6

  def test_mpc_following_stays_on_the_powertrain(self):
    # a mild MPC brake is not ours: no engaging request (closed loop that made steady following cycle)
    assert self.la.a_brake is None
    assert all(self.la.actuate(-0.8, 15., 0.) == -0.8 for _ in range(20))
    assert min(self.la.actuate(-1.2, 15., 0.) for _ in range(20)) < -1.2  # a real need is

  def test_never_less_braking_than_planned(self):
    rng = np.random.default_rng(0)
    self.la.a_brake = -1.
    for a, v, ae in zip(rng.uniform(-3.5, 1., 500), rng.uniform(0., 30., 500), rng.uniform(-3., 1., 500), strict=True):
      assert self.la.actuate(float(a), float(v), float(ae)) <= a + 1e-9

  def test_crawl_compensated(self):
    cmd = [self.la.actuate(-0.6, 1., 0.) for _ in range(10)][-1]
    assert abs(cmd + 1.) < 1e-6  # ~0.6x below 2 m/s


class TestLiftGates:
  def setup_method(self):
    self.la = LongAssist()
    self.la.mode = Mode.full

  def test_soft_gate_ramps_down_hard_gate_cuts(self):
    run(self.la, 40, make_model(10., accel=0.3), cs=make_cs(10.), v_cruise=20.)
    lift = self.la.a_lift
    assert lift > 0.8
    run(self.la, 1, make_model(10., accel=0.3, desired_accel=-0.4), cs=make_cs(10.), v_cruise=20.)  # mild intent
    assert abs(self.la.a_lift - (lift - J_LIFT_DOWN * DT_MDL)) < 1e-6
    run(self.la, 3, make_model(10., accel=0.3), cs=make_cs(10.), v_cruise=20.)
    assert self.la.a_lift > lift - J_LIFT_DOWN * DT_MDL  # back up without a 0.5 s fade
    run(self.la, 1, make_model(10., accel=0.3, desired_accel=-1.0), cs=make_cs(10.), v_cruise=20.)  # hard braking
    assert self.la.a_lift == 0.

  def test_following_mild_model_brake_does_not_hold_us_back(self):
    # a lead pulling away 30 m ahead: the model's own -0.4 keeps its longer gap; the lift catches up (MPC still caps)
    m = make_model(10., accel=0.3, desired_accel=-0.4)
    run(self.la, 40, m, lead=make_lead(True, 30., 12., 0.5), cs=make_cs(10.), v_cruise=20.)
    assert self.la.a_lift > 0.8
    la = LongAssist()
    la.mode = Mode.full
    run(la, 40, m, cs=make_cs(10.), v_cruise=20.)  # no lead: mild intent still holds it
    assert la.a_lift == 0.

  def test_lift_gap_outside_the_mpc(self):
    # at the MPC's own gap (6 m + t_follow * v) the lift asks nothing: it never pushes in further than the MPC
    v = 13.4
    gap = 6. + float(np.interp(v, T_FOLLOW_BP, T_FOLLOW_V)) * v
    run(self.la, 40, make_model(v), lead=make_lead(True, gap, v, 0.), cs=make_cs(v), v_cruise=30.)
    assert self.la.a_lift == 0. and self.la.v_target < v
    run(self.la, 40, make_model(v), lead=make_lead(True, gap + (LIFT_GAP_S0 - 6.) + 6., v, 0.), cs=make_cs(v), v_cruise=30.)
    assert self.la.a_lift > 0.3


class TestWet:
  def test_mpc_gap(self):
    la = LongAssist()
    P = log.LongitudinalPersonality
    assert la.mpc_t_follow(10., P.aggressive) is None  # mode off: stock
    la.mode = Mode.full
    t = la.mpc_t_follow(10., P.aggressive)
    assert t == la.mpc_t_follow(10., P.standard) and 0.85 <= t < 1.0  # wet keeps aggressive's distance
    assert la.mpc_t_follow(28., P.aggressive) == 1.0  # driver's highway gap ~30 m at 28 m/s; stock 1.25 s was 42 m
    assert la.mpc_t_follow(10., P.relaxed) is None

  def test_wet_launch_gentler(self):
    dry, wet = LongAssist(), LongAssist()
    for la in (dry, wet):
      la.mode = Mode.full
    wet.wet = True
    for la in (dry, wet):
      run(la, 60, make_model(0., accel=1.0), cs=make_cs(0.), v_cruise=20.)
    assert dry.a_lift == A_LAUNCH_V[0] and abs(wet.a_lift - A_LAUNCH_V[0] * WET_ACCEL) < 1e-6

  def test_wet_brakes_earlier(self):
    # a stopped car found far enough that dry still only coasts: wet brakes from farther and no harder
    out = {}
    for w in (False, True):
      la = LongAssist()
      la.mode = Mode.brake
      la.wet = w
      log_ = drive_to_lead(la, 13., 150., 0., 0., lambda v, gap: 0.)
      a = log_[:, 2]
      out[w] = (log_[np.flatnonzero(a < -0.4)[0], 1], a.min())
      TestClosedLoopStops.check_stop(None, log_)
    # with the brakes' dead time at speed (Car.ASK_V) both start within ~1 m of each other; wet never brakes harder
    assert out[True][0] >= out[False][0] - 2. and out[True][1] >= out[False][1] - 0.05


class TestClosedLoopFollow:
  def test_lead_braking_to_a_stop_from_speed(self):
    # 248 t=1096: lead 78.7 m ahead at 19 m/s braking at ~-0.8 to a stop, from 20.7. Deployed LA asked -0.4 building to
    # -1.7 over 5 s, got only the powertrain, then the brakes came in and peaked at -3.9
    la = LongAssist()
    la.mode = Mode.brake
    log_ = drive_to_lead(la, 20.7, 78.7, 19.0, -0.8, lambda v, gap: -0.3, seconds=45.)
    TestClosedLoopStops.check_stop(None, log_, a_min=-2.4)

  def test_lead_brakes_to_turn_then_leaves(self):
    # 27c t=581-597: 19.7 m/s, lead 85 m ahead at 18.5 slowing (-0.4 building to -1.8) to 9 m/s, then it turns off. Deployed
    # LA held speed for 5 s, asked -1.5 at 70 m, the brakes came in 2 s later and it peaked -2.7 (driver braked).
    # Driver, lead turning off: lifts at once, brakes from ~2 s in, peak -1.7; then gone at 1.4-2.0 m/s^2.
    def lead(t, s):
      a = 0. if t < 2. else -0.4 if t < 4. else -1.8 if s.v > 9. else 0.
      y = 0. if t < 11. else min(0.9 * (t - 11.), 4.)  # turns off to the right
      return a, y, y < 2.5
    log_ = follow(full(), 19.7, 85., 18.5, lead, 30., v_cruise=20.)
    t, v, a, gap = log_[:, 0], log_[:, 1], log_[:, 2], log_[:, 3]
    assert t[np.flatnonzero(a < -0.2)[0]] < 4.5  # off the gas within 2.5 s of the lead slowing
    assert a.min() > -1.9 and np.isfinite(gap[t < 13.]).all() and gap[t < 13.].min() > 15.
    gone = t[np.flatnonzero(~np.isfinite(gap))[0]]
    assert t[np.flatnonzero((t > gone) & (a > 0.5))[0]] - gone < 2.5  # back on the gas once it left
    assert v[-1] > 19.

  def test_lead_slows_hard_then_speeds_up(self):
    # 273 t=1055-1075 / 26b t=1779-1790: a lead at 25-40 m brakes at -2.5 for 2 s, then goes on. No stop latch, no clamp,
    # follow it back up without lagging behind
    def lead(t, s):
      return (-2.5 if 3. < t < 5. else 1.5 if 6. < t and s.v < 15. else 0.), 0., True
    log_ = follow(full(), 14., 25., 14., lead, 35.)
    t, v, a, gap = log_[:, 0], log_[:, 1], log_[:, 2], log_[:, 3]
    # no stop latched behind it: never more than 2 m/s under its lowest speed (9.1). The peak is the brakes' ~1.4 s dead
    # time at 14 m/s (Car.ASK_V): 2026-11-09 LA peaked -3.3 on this plant
    assert v.min() > 7. and gap.min() > 8. and a.min() > -3.4
    assert t[np.flatnonzero((t > 6.) & (a > 0.3))[0]] < 8.  # speeding up within 2 s of the lead (0.8 s is the plant's)
    assert gap[-1] < 6. + 1.1 * v[-1] + 6.  # caught up with it, not drifting back

  def test_lead_braking_ahead_braked_like_the_driver(self):
    # 293 t=340 (rain, 16 m/s, 23 m behind a lead braking -1.4 to 10 m/s toward a queue) and 28f t=235 (12 m/s, 17 m):
    # with the old 2.2 s brake onset in lead_decel LA stepped -1.2 -> -3.5 and the driver took over; he brakes such
    # slowing leads at -1.4..-2.2 (2026-11-29 manual reactions)
    for v0, gap0 in ((16.1, 23.), (11.8, 17.3)):
      for wet in (False, True):
        log_ = follow(full(wet), v0, gap0, v0, lambda t, s: ((-1.4 if 1. < t < 5. else 0.), 0., True), 14.)
        a, gap, a_t = log_[:, 2], log_[:, 3], log_[:, 5]
        assert a_t.min() >= -2.3 and a.min() >= -2.3, (v0, wet, a_t.min())
        assert gap.min() > 10.

  def test_lead_easing_off_is_the_mpcs(self):
    # 26c t=357: a lead easing -0.5 for 2 s, 17 m ahead at 12 m/s (inside the following gap, closing 0.8 m/s). LA's own
    # brake lifts only (the comfort gap is braked for once the slowdown lasts LEAD_CMF_EST_T); it asked -1.1..-1.4 for
    # 1.5 s there while the MPC asked -0.4..-0.6
    for v0, gap0, v_l0 in ((12., 17., 11.2), (16., 23., 15.2)):
      for wet in (False, True):
        la = full(wet)
        brk = []
        apply = la.apply
        def rec(a, ss, la=la, brk=brk, apply=apply):
          brk.append(la.a_brake if la.a_brake is not None else 0.)
          return apply(a, ss)
        la.apply = rec
        follow(la, v0, gap0, v_l0, lambda t, s: ((-0.5 if 1. < t < 3. else 0.), 0., True), 10.)
        assert min(brk) >= -0.6, (v0, wet, min(brk))

  def test_stopped_lead_pulls_away_we_go(self):
    # 28f t=554.6 / 629.8: stopped 4-7 m behind a car that pulls away. No brake held once it moves, rolling within the
    # plant's 0.8 s + the stand-in model's own go, never closing in; the MPC sees the lead pulled further on with its
    # accel kept (the real MPC paced such launches 0.14 -> 0.83 over 1.3 s)
    for wet in (False, True):
      for gap0, acc in ((5., 1.5), (5., 0.8), (7., 1.0)):
        log_ = follow(full(wet), 0., gap0, 0., lambda t, s, acc=acc: ((acc if t > 1. else 0.), 0., True), 10.)
        t, v, gap, a_t = log_[:, 0], log_[:, 1], log_[:, 3], log_[:, 5]
        assert a_t[t > 1.5].min() > -0.05, (wet, gap0, acc)
        assert t[np.flatnonzero(v > 0.3)[0]] - 1. < 2.5 and gap.min() >= gap0 - 0.2 and v[t >= 6.][0] > 2.5
    la = full()
    run(la, 20, make_model(0.), lead=make_lead(True, 5., 0., 0.), cs=make_cs(0.))
    run(la, 15, make_model(0., accel=0.5), lead=make_lead(True, 5.5, 1.0, 0.8), cs=make_cs(0.))
    one = la.mpc_lead(SimpleNamespace(leadOne=make_lead(True, 5.5, 1.0, 0.8), leadTwo=make_lead()), 0.).leadOne
    assert one.dRel > 6.5 and one.aLeadTau <= TAU_LEAD_LAUNCH

  def test_lead_crawls_then_clears_our_path(self):
    # creeping behind a car at ~1 m/s that turns off (out 3.5 m over 2 s, then gone): no brake for it while it leaves,
    # and we go on once it is clear instead of sitting behind nothing
    def crawl(t, s):
      if t < 6.:
        return (0. if s.v >= 1. else 0.5), 0., True
      return 0., min((t - 6.) * 1.75, 3.5), t < 8.
    for wet in (False, True):
      log_ = follow(full(wet), 1., 9., 1., crawl, 14., v_cruise=13.)
      t, v, a_t = log_[:, 0], log_[:, 1], log_[:, 5]
      assert a_t[t > 6.].min() > -0.5
      assert v[t >= 11.5][0] > 3. and v[-1] > 4.

  def test_stop_and_go_waves(self):
    # queue waves: the lead stops for 3 s, goes to ~6 m/s, slows to a stop again (period ~12 s). Steady gap close to the
    # driver's (8 m at 3.6 m/s, 12 m at 6.5 m/s), go with it, no gas/brake ping-pong
    def lead(t, s):
      ph = t % 12.
      return (0. if ph < 3. else 1.5 if ph < 7. and s.v < 6. else 0. if ph < 7. else -1.5), 0., True
    log_ = follow(full(), 0., 6., 0., lead, 72.)
    t, v, a, gap = log_[:, 0], log_[:, 1], log_[:, 2], log_[:, 3]
    m = t > 12.
    sm = np.convolve(a, np.ones(5) / 5, mode='same')
    flips, s = 0, 0
    for x in sm[m]:
      ns = 1 if x > 0.2 else -1 if x < -0.2 else s
      flips += ns != s and s != 0
      s = ns
    # the lead itself changes direction 2x per wave: 10/min; more than that is ping-pong
    assert flips / ((t[-1] - 12.) / 60) <= 12.
    moving = m & (v > 2.)
    # vs the driver's gap (5 m + 1.2 s): this plant and MPC stand-in launch ~1 s after the lead, the gap opens 6 -> 15 m
    assert np.median(gap[moving] - (5. + 1.2 * v[moving])) < 6.
    assert gap[m].min() > 3. and a.min() > -1.8
    go = [k for k in range(1, len(t)) if m[k] and t[k] % 12. < 3.05 and t[k - 1] % 12. >= 2.95]
    for k in go:  # the lead goes at ph = 3: we roll within 2.5 s (the plant alone takes 0.8 s, longcontrol's stopping more)
      assert (v[k:k + 50] > 0.3).any()

  def test_stop_and_go_crawl(self):
    # waves between 1 and 6 m/s, every third to a stop: a lead slowing to a crawl is not a stop to latch, go with it
    def lead(t, s):
      ph, n = t % 14., int(t // 14.)
      return (1.0 if ph < 6. and s.v < 6. else 0. if ph < 8. else -1.2 if s.v > (0. if n % 3 == 2 else 1.) else 0.), 0., True
    log_ = follow(full(), 3., 10., 3., lead, 84.)
    t, v, a, gap = log_[:, 0], log_[:, 1], log_[:, 2], log_[:, 3]
    crawl = (t % 42. > 8.) & (t % 42. < 28.)  # the two waves that stop at 1 m/s
    assert v[crawl].min() > 0.3 and a.min() > -1.8 and gap.min() > 4.

  def test_steady_follow_no_ping_pong(self):
    # a steady 15 m/s lead and a model that mildly wants a longer gap than ours (logged: median +0.1 at every gap 0.6-3 s,
    # < -0.3 in 4-10% of frames). Handing back to it each time the lift reached its target was gas/brake ping-pong
    log_ = follow(full(), 15., 35., 15., lambda t, s: (0., 0., True), 60., v_cruise=25., model_tf=1.3)
    t, a, gap = log_[:, 0], log_[:, 2], log_[:, 3]
    m = t > 20.
    sm = np.convolve(a, np.ones(5) / 5, mode='same')
    flips, s = 0, 0
    for x in sm[m]:
      ns = 1 if x > 0.2 else -1 if x < -0.2 else s
      flips += ns != s and s != 0
      s = ns
    assert flips == 0 and np.abs(a[m]).max() < 0.3
    assert abs(np.median(gap[m]) - (6. + float(np.interp(15., T_FOLLOW_BP, T_FOLLOW_V)) * 15.)) < 3.

  def test_cut_out(self):
    # following a 10 m/s lead at 20 m, it changes lanes: road clear, speed up without the 1.5 s cut-out pause; a slower
    # car revealed behind it is still followed
    def lead(t, s):
      y = 0. if t < 5. else min(1.2 * (t - 5.), 3.5)
      return 0., y, y < 2.5
    log_ = follow(full(), 10., 20., 10., lead, 15., v_cruise=20.)
    t, a, gap = log_[:, 0], log_[:, 2], log_[:, 3]
    gone = t[np.flatnonzero(~np.isfinite(gap))[0]]
    assert t[np.flatnonzero((t > gone) & (a > 0.5))[0]] - gone < 1.5
    log_ = follow(full(), 10., 20., 10., lead, 25., v_cruise=20., second=(70., 5.))
    gap = log_[:, 3]
    assert gap[np.isfinite(gap)].min() > 8. and log_[:, 2].min() > -2.6

  def test_speed_up_to_set_speed(self):
    # free road 12 -> 20 m/s (driver: 0.79 m/s^2 mean, 1.5 peak). Engaged it averaged 0.50 and stalled near the target
    log_ = follow(full(), 12., None, 0., None, 25., v_cruise=20.)
    t, v, a = log_[:, 0], log_[:, 1], log_[:, 2]
    t_set = t[np.flatnonzero(v >= 19.5)[0]]
    assert t_set < 12.
    assert np.mean(a[t < t_set]) > 0.65
    sm = np.convolve(a, np.ones(5) / 5, mode='same')
    assert np.abs(np.diff(sm)).max() / DT_MDL < 2.5 and v.max() < 20.3


def full(wet=False):
  la = LongAssist()
  la.mode = Mode.full
  la.wet = wet
  return la


def mpc_tf(v, gap, v_l, a_l, t_follow):
  desired = 6. + t_follow * v + (v ** 2 - v_l ** 2) / (2 * 2.5)
  return float(np.clip(0.1 * (gap - desired) + 0.2 * (v_l - v) + 0.25 * max(a_l, 0.), -3.5, 2.0))


def follow(la, v0, gap0, v_l0, lead, seconds, v_cruise=30., second=None, model_tf=1.6):
  """Closed loop behind a lead: lead(t, state) -> (accel, lateral offset from our path, still tracked). The planner is
  min(MPC stand-in on what LA hands the MPC, cruise, LA-applied model), the model a sluggish follower at model_tf.
  second=(gap, v): a car further ahead, revealed when the lead goes."""
  car = Car(v0)
  car.stopping = v0 == 0.
  s = SimpleNamespace(x=gap0 or 0., v=v_l0)
  s2 = SimpleNamespace(x=second[0], v=second[1]) if second else None
  a_cruise, da = 0., 0.
  log_ = []
  for k in range(int(seconds / DT_MDL)):
    t = k * DT_MDL
    a_l, y, tracked = lead(t, s) if lead is not None else (0., 0., False)
    s.v = max(s.v + a_l * DT_MDL, 0.)
    a_l = a_l if s.v > 0. else 0.
    s.x += s.v * DT_MDL
    if s2 is not None:
      s2.x += s2.v * DT_MDL
    cur = (s.x - car.x, s.v, a_l, y) if lead is not None and tracked else (s2.x - car.x, s2.v, 0., 0.) if s2 is not None else None
    radar = make_lead(cur is not None, *(float(c) for c in (cur[:3] if cur else (0., 0., 0.))))
    tf = la.mpc_t_follow(car.v, 0) or 1.25
    rs = la.mpc_lead(SimpleNamespace(leadOne=radar, leadTwo=make_lead()), car.v)
    l1 = rs.leadOne
    a_mpc = mpc_tf(car.v, l1.dRel, l1.vLead, l1.aLeadK, tf) if l1.present else 2.0
    da_t = float(np.clip(mpc_tf(car.v, cur[0], cur[1], cur[2], model_tf), -3.5, 0.8)) if cur else float(np.clip(0.3 * (v_cruise - car.v), -1., 0.8))
    da += (da_t - da) * DT_MDL / 0.6
    stop_at = cur[0] - 8. if cur and cur[1] < 0.3 and car.v > 1. else None
    m = make_model(car.v, stop_at=max(stop_at, 0.5) if stop_at is not None else None, accel=da, desired_accel=da,
                   lead=(float(cur[0]), float(cur[1]), float(cur[2])) if cur else None, path_y=lambda x: np.zeros_like(x))
    if cur:
      m.leadsV3[0].y = [float(cur[3])] * 6
      m.leadsV3[0].v = [max(float(cur[1] + cur[2] * min(tt, 2.)), 0.) for tt in range(0, 12, 2)]  # its accel for 2 s
    la.update(m, radar, make_cs(car.v, a=car.a), True, v_cruise, 0., True)
    a_e2e, ss = la.apply(da, car.v < 0.3 and da < 0.1)
    a_cruise = float(np.clip(np.clip(v_cruise - car.v, -0.5, 2.0), a_cruise - 1.2 * DT_MDL, a_cruise + 1.2 * DT_MDL))
    a_t = min(a_mpc, a_cruise, a_e2e)
    ss = ss or (car.v < 0.3 and a_t < 0.1)
    car.step(la.actuate(a_t, car.v, car.a), ss)
    log_.append((t, car.v, car.a, cur[0] if cur else np.inf, cur[1] if cur else np.nan, a_t))
  return np.array(log_)


def mapped(d, kind=Kind.stop, cert=Cert.sure, hid=7, y=0.):
  return MapAhead(np.zeros(0), np.zeros(0), float(d), kind, cert, hid, y)


def drive_to_line(la, v0, line, kind, cert, model, seconds=45., gas_at=None, resume_at=None, blinker=False, use_map=True,
                  v_cruise=30.):
  """Close the loop toward a mapped stop line `line` m ahead on our approach. model(v, d_line) -> (plan, shouldStop) is
  the stock model; the planner is min(model, LA) with shouldStop = any. gas_at=(t0, t1): the driver's gas (override
  resets LA); resume_at: a resume press; use_map=False: the line is not in the map (no priming: v_cruise is the set speed)."""
  car = Car(v0)
  log = []
  for k in range(int(seconds / DT_MDL)):
    tt = k * DT_MDL
    d_line = line - car.x
    m, ss = model(car.v, d_line)
    gas = gas_at is not None and gas_at[0] <= tt < gas_at[1]
    buttons = ('accelCruise',) if resume_at is not None and abs(tt - resume_at) < DT_MDL / 2 else ()
    la.update(m, make_lead(), make_cs(car.v, gas=gas, a=car.a, blinker=blinker, buttons=buttons), not gas, v_cruise, 0., True,
              mapped(d_line, kind, cert) if d_line > -4. and use_map else EMPTY)
    a_t, ss = la.apply(m.action.desiredAcceleration, ss)
    if gas:
      car.step(1.0, False)
    else:
      car.step(la.actuate(a_t, car.v, car.a), ss)
    log.append((car.v, d_line, car.a, a_t, la.hold, la.a_brake if la.a_brake is not None else 0.))
  return np.array(log)


def ignores_sign(v, d):
  # the model drives through the stop sign; at rest it wants to go
  return (make_model(v, accel=1.0, desired_accel=0.5), False) if v < 0.5 else (make_model(v), False)


def red_light(v, d):
  # 249 t=469 / 24a t=582: the model brakes gently from ~190 m (its plan slowing ~1.5 m/s^2, its action -0.6), shows the
  # stop itself only from ~110 m, and its own decel then comes late (0.7x what the stop needs)
  if d > 190.:
    return make_model(v), False
  if d > 110.:
    return make_model(v, accel=-1.5, desired_accel=-0.6), False
  need = v ** 2 / (2 * max(d - 1., 1.))
  return make_model(v, stop_at=max(d - 1., 0.5), desired_accel=-float(min(0.7 * need, 3.5))), v < 0.5


def model_stops_at_line(first_seen, gap=None):
  """The model plans the stop at the line from first_seen m out, its own action 0.7x what that needs (late, as logged).
  gap=(far, near): Fairy Tale v1.1 between these distances plans a firm decel that does not reach 0.5 m/s inside 10 s, so
  there is no plan stop point (2bf t=1240-1245, a red light first seen ~110 m out at 18 m/s)."""
  def model(v, d):
    if d > first_seen:
      return make_model(v), False
    need = v ** 2 / (2 * max(d - 1., 1.))
    da = -float(min(0.7 * need, 3.5))
    if gap is not None and gap[1] < d < gap[0] and v > 3.:
      # its decel plans the stop ~35% beyond the line, and not inside 10 s (logged 2bf t=1241: 131 m extrapolated, line 95 m)
      a = v ** 2 / (2 * 1.35 * max(d - 1., 1.))
      if v / a > 10.:
        return make_model(v, accel=-a, desired_accel=da), False
      return make_model(v, stop_at=1.35 * max(d - 1., 1.), desired_accel=da), False
    return make_model(v, stop_at=max(d - 1., 0.5), desired_accel=da), v < 0.5
  return model


class TestIntersections:
  def setup_method(self):
    self.la = LongAssist()
    self.la.mode = Mode.full

  def check_line_stop(self, log, a_min=-2.2):
    v, d, a = log[:, 0], log[:, 1], log[:, 2]
    stop = np.flatnonzero(v < 0.05)
    assert stop.size, "ran it"
    k = stop[0]
    assert 0. <= d[k] <= 3.5, f"stopped {d[k]:.1f} m before the line"
    assert a[:k].min() >= a_min, f"peak {a[:k].min():.2f}"
    assert np.sum((v[:k] > 0.05) & (v[:k] < 1.5)) * DT_MDL < 2.5
    return k

  def test_stop_sign_full_stop_hold_until_resume(self):
    # a mapped stop sign the model never sees, from 35 mph: one decel started early enough for the brakes, a full stop
    # at the line, held while the model wants to go, away on resume and not stopped again
    log = drive_to_line(self.la, 15.6, 220., Kind.stop, Cert.sure, ignores_sign, seconds=45., resume_at=38.)
    k = self.check_line_stop(log)
    v, d, a = log[:, 0], log[:, 1], log[:, 2]
    assert d[np.flatnonzero(a < -0.5)[0]] > 80.
    r = int(38. / DT_MDL)
    assert v[k:r].max() < 0.05 and log[k + 5:r, 4].all()
    assert v[-1] > 1.

  def test_stop_sign_gas_goes_without_a_second_stop(self):
    log = drive_to_line(self.la, 15.6, 220., Kind.stop, Cert.sure, ignores_sign, seconds=40., gas_at=(30., 30.6))
    self.check_line_stop(log)
    v = log[:, 0]
    assert v[int(31. / DT_MDL):].min() > 0.3 and v[-1] > 2.

  def test_stop_sign_wet_starts_earlier(self):
    onset = {}
    for wet in (False, True):
      la = LongAssist()
      la.mode = Mode.full
      la.wet = wet
      log = drive_to_line(la, 15.6, 220., Kind.stop, Cert.sure, ignores_sign, seconds=40.)
      self.check_line_stop(log, a_min=-2.0 if wet else -2.2)
      onset[wet] = log[np.flatnonzero(log[:, 2] < -0.4)[0], 1]
    assert onset[True] >= onset[False]

  def test_red_light_committed_early_one_smooth_decel(self):
    log = drive_to_line(self.la, 19., 260., Kind.signal, Cert.sure, red_light, seconds=40.)
    k = self.check_line_stop(log, a_min=-2.0)
    v, d, a = log[:, 0], log[:, 1], log[:, 2]
    assert d[np.flatnonzero(log[:, 5] < -0.3)[0]] > 170.  # committed when the model first slows for it
    assert d[np.flatnonzero(a < -0.6)[0]] > 120.          # the brakes are on long before the model's own stop
    assert v[k:].max() < 0.05                              # held at the red (the plan does not go)
    # the model alone (LA shadow): powertrain only until its own late braking, then much harder or through the line
    base = LongAssist()
    base.mode = Mode.shadow
    b = drive_to_line(base, 19., 260., Kind.signal, Cert.sure, red_light, seconds=40.)
    kb = np.flatnonzero(b[:, 0] < 0.05)
    assert not kb.size or b[kb[0], 1] < 0. or b[:, 2].min() < a.min() - 0.8

  def test_late_yellow_left_to_the_model(self):
    # the model first shows a stop at the signal 44 m out at 18 m/s (~6.7 m/s^2 needed): LA neither slams nor adds later
    m = make_model(18., stop_at=44., desired_accel=-2.)
    for _ in range(40):
      self.la.update(m, make_lead(), make_cs(18.), True, 30., 0., True, mapped(45., Kind.signal))
      assert self.la.a_brake is None
    assert self.la.map_go and not self.la.map_commit
    assert self.la.apply(-2., False)[0] == -2.  # the model's own braking still goes through

  def test_green_light_never_brakes(self):
    log = drive_to_line(self.la, 17., 200., Kind.signal, Cert.sure, lambda v, d: (make_model(v), False), seconds=14.)
    assert (log[:, 5] == 0.).all() and log[:, 0].min() > 16.

  def test_light_turns_green_releases(self):
    slowing = make_model(18., accel=-1.5, desired_accel=-0.6)
    run(self.la, 30, slowing, cs=make_cs(18.), map_ahead=mapped(150., Kind.signal))
    assert self.la.map_commit and self.la.a_brake is not None and self.la.a_brake < 0.
    run(self.la, SIGNAL_GO_FRAMES + 25, make_model(18., accel=0.3), cs=make_cs(18.), map_ahead=mapped(140., Kind.signal))
    assert not self.la.map_commit and self.la.a_brake is None

  def test_moving_car_ahead_slowing_is_not_a_red_light(self):
    # the model slows for a car ahead before the signal (22a/23a/249: lights that changed as the queue moved): the
    # MPC follows the car, LA does not stop at the line
    slowing = make_model(18., accel=-1.5, desired_accel=-0.6)
    run(self.la, 40, slowing, lead=make_lead(True, 50., 12., -0.5), cs=make_cs(18.), map_ahead=mapped(150., Kind.signal))
    assert not self.la.map_commit

  def test_side_street_or_unsure_sign_needs_the_model(self):
    run(self.la, 40, make_model(15.), cs=make_cs(15.), map_ahead=mapped(60., cert=Cert.ambiguous))
    assert self.la.a_brake is None and not self.la.map_commit
    run(self.la, 5, make_model(15., stop_at=59.), cs=make_cs(15.), map_ahead=mapped(60., cert=Cert.ambiguous))
    assert self.la.a_brake is not None  # the model stopping at that line is trusted at once

  def test_path_turns_off_before_the_line(self):
    turn = make_model(15., path_y=lambda x: np.where(x > 50., -(x - 50.) ** 2 / 15., 0.))
    run(self.la, 40, turn, cs=make_cs(15., blinker=True), map_ahead=mapped(120.))
    assert not self.la.map_commit and self.la.a_brake is None

  def test_committed_stop_sign_braked_through_the_turn(self):
    # stopping at the sign before turning right there: the path bends in the first second, the blinker is on
    curving = make_model(6., kappa=lambda x: np.full_like(x, 0.03))
    run(self.la, MAP_ON_FRAMES + 10, curving, cs=make_cs(6., blinker=True), map_ahead=mapped(25.))
    assert self.la.turning and self.la.map_commit and self.la.a_brake is not None and self.la.a_brake < -0.3

  def test_model_stop_held_at_rest(self):
    # a stop only the model shows (no lead, no map): at rest its shouldStop drops and it asks a creep while its plan
    # still stops; LA holds until the plan goes (it used to let go 0.2 s after stopping, 249 t=587)
    la = LongAssist()
    la.mode = Mode.brake
    car = Car(10.)
    for k in range(int(30. / DT_MDL)):
      d = 40. - car.x
      going = k * DT_MDL > 25.
      if going:
        m, da = make_model(car.v, accel=1.0), 1.0
      elif car.v > 0.5:
        m, da = make_model(car.v, stop_at=max(d, 0.5)), -0.3
      else:
        m, da = make_model(0., accel=0.05), 0.15
      la.update(m, make_lead(), make_cs(car.v, a=car.a), True, 30., 0., True)
      a_t, ss = la.apply(da, False)
      car.step(la.actuate(a_t, car.v, car.a), ss)
      if 15. < k * DT_MDL < 25.:
        assert car.v < 0.05 and la.hold
    assert car.v > 0.5 and not la.hold

  def test_stop_with_and_without_the_map(self):
    # a stop sign from 30 mph (the model sees it from 60 m) and an arterial red from 43 mph first shown ~100 m out
    # (2bf t=1302 / 1786: LA read those as late yellows with its old 2.2 s brake onset, the driver braked -3.2..-4.1):
    # full stops at the line, mapped or not, dry and wet, no harder than the driver's -2.4..-3.2
    for kind, v0, seen, a_min in ((Kind.stop, 13.4, 60., -2.6), (Kind.signal, 19.5, 100., -2.8)):
      for use_map in (True, False):
        for wet in (False, True):
          la = full(wet)
          log_ = drive_to_line(la, v0, 160., kind, Cert.sure, model_stops_at_line(seen), seconds=30., use_map=use_map,
                                v_cruise=v0)
          k = self.check_line_stop(log_, a_min=a_min)
          assert log_[k:, 0].max() < 0.05 and not la.map_go, (kind, use_map, wet)

  def test_slow_mapped_stop_sign(self):
    # a mapped stop sign from 5-10 m/s, the model seeing it 15-60 m out: the need stays under the onset, coasted to the
    # end; the firm finish stopped it 4.3 m back (S_STOP_FIN short of the plan's V_STOP crossing, itself 0.6 m short)
    for v0 in (5., 8., 10.):
      for seen in (15., 30., 60.):
        for wet in (False, True):
          log_ = drive_to_line(full(wet), v0, 160., Kind.stop, Cert.sure, model_stops_at_line(seen), seconds=70., v_cruise=v0)
          v, d = log_[:, 0], log_[:, 1]
          stop = np.flatnonzero(v < 0.05)
          assert stop.size, (v0, seen, wet)
          k = stop[0]
          assert 0.5 <= d[k] <= 2.5 and v[k:].max() < 0.05, (v0, seen, wet, d[k])

  def test_unmapped_stop_sign_wet_no_harsher(self):
    # the same signs unmapped, seen 30-60 m out: stopped short of the line, wet no harder than dry (the wet margin added
    # to a late stop's need stepped it to -3.3, peak -3.0 vs dry -2.5)
    for v0 in (5., 8., 10.):
      for seen in (30., 60.):
        peaks = []
        for wet in (False, True):
          log_ = drive_to_line(full(wet), v0, 160., Kind.stop, Cert.sure, model_stops_at_line(seen), seconds=40., use_map=False,
                                v_cruise=v0)
          v, d, a = log_[:, 0], log_[:, 1], log_[:, 2]
          stop = np.flatnonzero(v < 0.05)
          assert stop.size, (v0, seen, wet)
          k = stop[0]
          assert 0.5 <= d[k] <= 2.5 and v[k:].max() < 0.05, (v0, seen, wet, d[k])
          peaks.append(a[:k].min())
        # gentle (under the driver's -1.0..-1.25 finish) wet stops may start earlier and end a little firmer
        assert peaks[1] >= min(peaks[0], -1.25) - 0.05, (v0, seen, peaks)

  def test_red_light_plan_without_stop_point(self):
    # Fairy Tale v1.1 at a mapped red: the stop shown from 110 m, then 60-22 m a firm decel with no stop point inside 10 s
    for wet in (False, True):
      la = full(wet)
      log_ = drive_to_line(la, 18.4, 160., Kind.signal, Cert.sure, model_stops_at_line(110., gap=(60., 22.)), seconds=30.)
      self.check_line_stop(log_, a_min=-2.8)

  def test_red_light_plan_stop_moves_past_the_line_unmapped(self):
    # the same red with no map: its plan moves the latched stop ~35% past the line from 60 m (STOP_RECEDE_V). Taking that at
    # once eased the brake -1.9 -> -1.3, then the stop back at the line 22 m out needed -3.16; held, it ends as mapped (-2.0)
    for wet in (False, True):
      la = full(wet)
      log_ = drive_to_line(la, 18.4, 160., Kind.signal, Cert.sure, model_stops_at_line(110., gap=(60., 22.)), seconds=30., use_map=False,
                           v_cruise=18.4)
      self.check_line_stop(log_, a_min=-2.5)

  def test_queue_driving_off_releases_the_stop(self):
    # 2bf t=1591: the model brakes hard for a queue 60 m ahead that is driving off (+1.8), so its plan stops short of it
    # and that stop latches; as its decel eases the stop recedes. Held there (STOP_RECEDE_V) it braked -3.0..-3.5 for 2 s+
    # behind a lead pulling away (9 -> 5.4 m/s); behind a moving lead the stop recedes with the plan and lets go
    for wet in (False, True):
      la = full(wet)
      car = Car(15.)
      lx, lv = 60., 1.
      brk = []
      for k in range(int(6. / DT_MDL)):
        tt = k * DT_MDL
        lv = min(lv + 1.8 * DT_MDL, 12.)
        lx += lv * DT_MDL
        gap = float(lx - car.x)
        da = float(np.interp(tt, [1., 3.5], [-3.0, -0.6]))
        m = make_model(car.v, accel=da, desired_accel=da, lead=(gap, lv, 1.8))
        la.update(m, make_lead(True, gap, lv, 1.8), make_cs(car.v, a=car.a), True, 20., 0., True)
        a_t, ss = la.apply(da, False)
        car.step(la.actuate(a_t, car.v, car.a), ss)
        if tt >= 2.:
          brk.append(la.a_brake if la.a_brake is not None else 0.)
      assert min(brk) > -1.0, (wet, min(brk))

  def test_arterial_late_yellow_still_the_models(self):
    # a stop first shown 55 m out at 20 m/s (~4 m/s^2 with the onset): a late yellow, left to the model (D1)
    log_ = drive_to_line(self.la, 20., 120., Kind.signal, Cert.sure, model_stops_at_line(55.), seconds=6.)
    assert self.la.map_go and (log_[:, 5] == 0.).all()


def bend_kappa(d0, length, kappa, v):
  """The plan's curvature of a bend d0 m ahead. It under-predicts distant curvature (Fairy Tale: 0.95 / 0.87 / 0.71 of what is
  driven at 3 / 4 / 6 s)."""
  return lambda x: np.where((x > d0) & (x < d0 + length), kappa * np.interp(x / v, [0., 3., 4., 6., 10.], [1., .95, .87, .71, .6]), 0.)


def curve_run(la, v0, curve_x, kappa, length, v_cruise, seconds=40., map_pts=None, plan_sees=True, powertrain=0.6):
  """Closed loop on the measured plant approaching a bend of `kappa` (1/m) that starts curve_x m ahead and is `length` m long.
  The stock planner holds v_cruise (min of cruise accel and the model's e2e); plan_sees=False leaves the model's path
  straight (only the map knows). The car's powertrain slows it by up to `powertrain` m/s^2 on its own (p90 0.66-0.71 when asked
  -0.5..-1.5, 2026-11-09..29; the Car default 0.35 is the floor). map_pts = [(world distance m, mapd target m/s)]. Returns t, v, a, x, a_target, lat accel."""
  car = Car(v0)
  car.POWERTRAIN = powertrain
  a_cruise, da = 0., 0.
  rows = []
  for k in range(int(seconds / DT_MDL)):
    da_t = float(np.clip(0.3 * (v_cruise - car.v), -1., 0.8))
    da += (da_t - da) * DT_MDL / 0.6
    d0 = curve_x - car.x
    m = make_model(car.v, accel=da, desired_accel=da, kappa=bend_kappa(d0, length, kappa, car.v) if plan_sees else None)
    mp = EMPTY
    if map_pts:
      dist = np.array([p[0] - car.x for p in map_pts])
      keep = dist > 0.
      mp = MapAhead(dist[keep], np.array([p[1] for p in map_pts])[keep], -1., Kind.none)
    la.update(m, make_lead(), make_cs(car.v, a=car.a), True, v_cruise, 0., True, mp)
    a_e2e, ss = la.apply(da, False)
    a_cruise = float(np.clip(np.clip(v_cruise - car.v, -0.5, 2.0), a_cruise - 1.2 * DT_MDL, a_cruise + 1.2 * DT_MDL))
    a_t = min(a_cruise, a_e2e)
    car.step(la.actuate(a_t, car.v, car.a), ss)
    inside = curve_x < car.x < curve_x + length
    rows.append((k * DT_MDL, car.v, car.a, car.x, a_t, car.v ** 2 * kappa if inside else 0.))
  return np.array(rows)


def v_safe(v, kappa):
  return float(np.sqrt(np.interp(v, A_LAT_BP, A_LAT_V) / kappa))


class TestClosedLoopCurves:
  def check_curve(self, log_, curve_x, length, kappa, v_cruise, a_min=-1.5, over=1.12, under=0.8, pickup_t=9.):
    t, v, a, x = log_[:, 0], log_[:, 1], log_[:, 2], log_[:, 3]
    i_in, i_out = int(np.argmax(x >= curve_x)), int(np.argmax(x >= curve_x + length))
    vs = v_safe(v[i_in], kappa)
    assert v[i_in] <= over * vs, (v[i_in], vs)          # at the curve entry no faster than the limit (+ the lift's overshoot)
    assert v[i_in:i_out].min() >= under * vs, (v[i_in:i_out].min(), vs)  # and not slowed far below it
    assert a[:i_in].min() >= a_min                        # the approach is no harder than the driver's p90 peak
    j = i_out + int(np.argmax(v[i_out:] >= 0.9 * v_cruise))
    assert v[j] >= 0.9 * v_cruise and t[j] - t[i_out] < pickup_t, t[j] - t[i_out]   # picked up again after the exit
    if v[i_out] < 0.85 * v_cruise:
      assert np.mean(a[i_out:i_out + 60]) > 0.4     # a real slowdown is picked up at the lift's pace

  def test_city_bend_plan_seen(self):
    for wet in (False, True):
      log_ = curve_run(full(wet), 16., 130., 0.025, 60., 16.)
      self.check_curve(log_, 130., 60., 0.025, 16.)

  def test_highway_bend_plan_seen(self):
    log_ = curve_run(full(), 30., 330., 0.0033, 150., 30., seconds=50.)
    self.check_curve(log_, 330., 150., 0.0033, 30., a_min=-1.0, pickup_t=14.)

  def test_roundabout_approach_and_exit(self):
    log_ = curve_run(full(), 17., 140., 0.05, 55., 17.)
    self.check_curve(log_, 140., 55., 0.05, 17., a_min=-1.9, pickup_t=10.)  # 8.8 m/s to shed: the driver's p90 peak is 2.2

  def test_gentle_bend_stays_on_the_powertrain(self):
    # a need of 0.5-0.8 m/s^2 must not trigger the engaging request (-1.8 .. -2.0 at 11+ m/s)
    log_ = curve_run(full(), 20., 150., 0.012, 80., 20.)
    assert log_[:, 2].min() > -1.0

  def test_weak_powertrain_brakes_in_at_most_the_engaging_request(self):
    # the Car's floor (0.35 m/s^2 of powertrain): the need grows, then the brakes come in once, no harder than the engaging request
    log_ = curve_run(full(), 20., 150., 0.012, 80., 20., powertrain=0.35)
    self.check_curve(log_, 150., 80., 0.012, 20., a_min=-2.0)

  def test_map_only_real_bend_beyond_the_plan(self):
    # the bend starts 330 m out at 20 m/s (the plan sees 10 s = 200 m): the map starts a gentle decel, the plan finishes it
    log_ = curve_run(full(), 20., 330., 0.03, 70., 20., seconds=45., plan_sees=True, map_pts=[(330., 11.), (370., 11.)])
    self.check_curve(log_, 330., 70., 0.03, 20., a_min=-1.5, pickup_t=12.)

  def test_false_map_target_beyond_the_plan_costs_little(self):
    # straight road, mapd says 6 m/s 280 m ahead: gentle (<= A_MAP_CURVE_MAX), released when the plan's own range reaches it
    log_ = curve_run(full(), 20., 5000., 0.0, 10., 20., seconds=40., plan_sees=False, map_pts=[(280., 6.), (300., 6.)])
    assert log_[:, 2].min() > -A_MAP_CURVE_MAX - 0.3
    assert log_[:, 1].min() > 20. - 3.5
    assert log_[-1, 1] > 19.

  def test_false_map_target_inside_the_plan_is_ignored(self):
    # 5 m/s 100 m ahead of a car doing 20 m/s on a straight plan: the plan decides, nothing brakes
    la = full()
    log_ = curve_run(la, 20., 5000., 0.0, 10., 20., seconds=15., plan_sees=False, map_pts=[(100., 5.), (130., 5.)])
    assert log_[:, 2].min() > -0.2 and la.state != State.curve
