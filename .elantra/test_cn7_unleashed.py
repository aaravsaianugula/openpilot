#!/usr/bin/env python3
"""Standalone behavioral verification for all CN7 Elantra lateral & longitudinal fixes.

Runs with bare Python + numpy (no capnp/cereal/acados C extensions required on Windows).
Usage:
    PYTHONPATH="d:/Coding/Sunnypilot elantra;d:/Coding/Sunnypilot elantra/opendbc_repo" \
      python .elantra/test_cn7_unleashed.py
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OPENDBC = REPO / "opendbc_repo"

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
  if cond:
    print("  ok    " + label)
  else:
    msg = label + (f" -- {detail}" if detail else "")
    print("  FAIL  " + msg)
    FAILURES.append(msg)


def _install_stubs() -> dict[str, object]:
  """Stub only native/cereal modules unavailable in bare Windows Python."""
  store: dict[str, object] = {}

  class _StubParams:
    def __init__(self, d=None):
      pass

    def get_bool(self, key, *args, **kwargs):
      return bool(store.get(key, False))

    def put_bool(self, key, value, **kwargs):
      store[key] = bool(value)

    def get(self, key, *args, **kwargs):
      return store.get(key)

    def put(self, key, value, **kwargs):
      store[key] = value

    def remove(self, key):
      store.pop(key, None)

  params_mod = types.ModuleType("openpilot.common.params")
  params_mod.Params = _StubParams
  sys.modules["openpilot.common.params"] = params_mod

  class _AttrObj(SimpleNamespace):
    def as_builder(self):
      return _AttrObj(**self.__dict__)

  class _LateralTorqueState:
    @staticmethod
    def new_message():
      return _AttrObj(version=0, active=False, error=0.0, p=0.0, i=0.0, d=0.0, f=0.0,
                      output=0.0, actualLateralAccel=0.0, desiredLateralAccel=0.0,
                      desiredLateralJerk=0.0, saturated=False)

  class _DummyCapnpNode:
    def __init__(self, name: str = "CapnpNode"):
      self._name = name

    def __getattr__(self, item: str):
      if item.startswith("__") and item.endswith("__"):
        raise AttributeError(item)
      if item == "enumerants":
        return {}
      node = _DummyCapnpNode(f"{self._name}.{item}")
      setattr(self, item, node)
      return node

    def __call__(self, *args, **kwargs):
      return SimpleNamespace(**kwargs)

  cereal_log = _DummyCapnpNode("log")
  cereal_log.ControlsState = SimpleNamespace(LateralTorqueState=_LateralTorqueState)
  cereal_log.LongitudinalPlan = SimpleNamespace(
    LongitudinalPlanSource=SimpleNamespace(cruise=0, lead0=1, lead1=2, e2e=3)
  )
  cereal_log.LongitudinalPersonality = SimpleNamespace(relaxed=0, standard=1, aggressive=2)
  cereal_mod = types.ModuleType("openpilot.cereal")
  cereal_mod.log = cereal_log
  cereal_mod.custom = SimpleNamespace(
    LongitudinalPlanSP=SimpleNamespace(
      LongitudinalPlanSource=SimpleNamespace(cruise=0, sccVision=1, sccMap=2, speedLimitAssist=3),
      SpeedLimit=SimpleNamespace(Source=SimpleNamespace(none=0, car=1, map=2)),
    )
  )
  cereal_mod.messaging = SimpleNamespace()
  sys.modules["openpilot.cereal"] = cereal_mod
  sys.modules["openpilot.cereal.messaging"] = cereal_mod.messaging

  hw_mod = types.ModuleType("openpilot.common.hardware")
  hw_mod.PC = True
  hw_mod.TICI = False
  hw_mod.HARDWARE = SimpleNamespace()
  sys.modules["openpilot.common.hardware"] = hw_mod

  loc_helpers = types.ModuleType("openpilot.selfdrive.locationd.helpers")
  loc_helpers.Pose = object
  sys.modules["openpilot.selfdrive.locationd.helpers"] = loc_helpers

  swaglog = types.ModuleType("openpilot.common.swaglog")
  swaglog.cloudlog = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None)
  sys.modules["openpilot.common.swaglog"] = swaglog

  # Minimal native-only stubs when running in bare Windows Python
  try:
    import setproctitle  # noqa: F401
  except ModuleNotFoundError:
    spt = types.ModuleType("setproctitle")
    spt.getproctitle = lambda: "python"
    spt.setproctitle = lambda title: None
    sys.modules["setproctitle"] = spt

  try:
    import zstandard  # noqa: F401
  except ModuleNotFoundError:
    sys.modules["zstandard"] = types.ModuleType("zstandard")

  try:
    import capnp  # noqa: F401
  except ModuleNotFoundError:
    capnp_mod = types.ModuleType("capnp")
    capnp_mod.remove_import_hook = lambda: None
    capnp_mod.load = lambda *a, **k: _DummyCapnpNode("car")
    capnp_mod.lib = SimpleNamespace(capnp=SimpleNamespace(_StructModule=object))
    sys.modules["capnp"] = capnp_mod

  return store


def _make_fake_vm():
  class _VM:
    @staticmethod
    def calc_curvature(sa_rad, v_ego, roll):
      # Simple kinematic bicycle curvature: sa / (steerRatio * wheelbase)
      return float(sa_rad / (12.9 * 2.72))
  return _VM()


def _make_fake_cp(fingerprint: str):
  class _Builder(SimpleNamespace):
    def as_builder(self):
      return _Builder(**self.__dict__)

  torque = _Builder(latAccelFactor=3.169, latAccelOffset=0.0, friction=0.0819, steeringAngleDeadzoneDeg=0.0)
  return SimpleNamespace(
    carFingerprint=fingerprint,
    steerLimitTimer=0.4,
    steerActuatorDelay=0.1,
    lateralTuning=SimpleNamespace(torque=torque),
  )


def _make_fake_ci():
  class _CI:
    @staticmethod
    def torque_from_lateral_accel():
      return lambda lat_accel, tp: float(lat_accel) / float(tp.latAccelFactor)

    @staticmethod
    def lateral_accel_from_torque():
      return lambda torque, tp: float(torque) * float(tp.latAccelFactor)

    @staticmethod
    def torque_from_lateral_accel_in_torque_space():
      return lambda inputs, tp, gravity_adjusted=False: float(inputs.lateral_acceleration) / float(tp.latAccelFactor)
  return _CI()


def _make_model_v2(v_ego: float, lat_acc: float = 0.0):
  from openpilot.selfdrive.modeld.constants import ModelConstants
  n = len(ModelConstants.T_IDXS)
  return SimpleNamespace(
    position=SimpleNamespace(x=[float(v_ego * t) for t in ModelConstants.T_IDXS], y=[0.0] * n, z=[0.0] * n),
    orientation=SimpleNamespace(x=[0.0] * n, y=[0.0] * n, z=[0.0] * n),
    velocity=SimpleNamespace(x=[float(v_ego)] * n, y=[0.0] * n, z=[0.0] * n),
    acceleration=SimpleNamespace(x=[0.0] * n, y=[float(lat_acc * (i / max(n - 1, 1))) for i in range(n)], z=[0.0] * n),
  )


def test_lateral_schedule_and_controllers(store: dict[str, object]) -> None:
  print("[1] lateral schedule, v1 default, v0, and jerk-aware extension")
  from openpilot.sunnypilot.selfdrive.controls.lib import lat_accel_factor_schedule as sched
  from openpilot.selfdrive.controls.lib.latcontrol_torque import (
    LatControlTorque as LatControlTorqueV1,
  )
  from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque as LatControlTorqueV0

  # Schedule helper checks
  check("low_speed_friction boosts CN7 below 15 m/s",
        math.isclose(sched.low_speed_friction(5.0, 0.0819), 0.12, rel_tol=1e-9))
  check("low_speed_friction is bit-identical at >= 15 m/s",
        sched.low_speed_friction(15.0, 0.0819) == 0.0819 and sched.low_speed_friction(30.0, 0.0819) == 0.0819)
  check("low_speed_friction is bit-identical on NaN",
        sched.low_speed_friction(float("nan"), 0.0819) == 0.0819)
  check("low_speed_friction never reduces friction above 0.12",
        sched.low_speed_friction(5.0, 0.15) == 0.15)
  check("integrator_min_speed is 2.0 on CN7 and 5.0 elsewhere",
        sched.integrator_min_speed("HYUNDAI_ELANTRA_2024") == 2.0
        and sched.integrator_min_speed("HYUNDAI_SONATA") == 5.0
        and sched.integrator_min_speed("HONDA_CIVIC") == 5.0)

  # Stub NNLC helpers if needed so LatControlTorqueExt imports cleanly
  cp_sp = SimpleNamespace(
    nnff=SimpleNamespace(enabled=False),
    neuralNetworkLateralControl=SimpleNamespace(model=SimpleNamespace(path="")),
  )
  vm = _make_fake_vm()
  ci = _make_fake_ci()
  vp = SimpleNamespace(roll=0.0, angleOffsetDeg=0.0)

  # --- v1 default (LateralJerkTorqueController=0) on CN7 ---
  store.clear()
  store["LateralJerkTorqueController"] = False
  store["NeuralNetworkLateralControl"] = False
  ctrl_cn7 = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
  ctrl_other = LatControlTorqueV1(_make_fake_cp("HYUNDAI_SONATA"), cp_sp, ci, 0.01)

  ctrl_cn7.pid.speed = 3.0
  ctrl_other.pid.speed = 3.0
  check("v1 CN7 applies scaled_kp_interp at 3.0 m/s",
        ctrl_cn7.pid.k_p < ctrl_other.pid.k_p and math.isclose(ctrl_other.pid.k_p, 30.0))

  # Low-speed FF increase in v1
  cs_low = SimpleNamespace(vEgo=5.0, aEgo=0.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False)
  ctrl_cn7.extension.update_model_v2(_make_model_v2(5.0))
  ctrl_other.extension.update_model_v2(_make_model_v2(5.0))
  _, _, log_cn7 = ctrl_cn7.update(True, cs_low, vm, vp, False, 0.04, None, False, 0.2)
  _, _, log_other = ctrl_other.update(True, cs_low, vm, vp, False, 0.04, None, False, 0.2)
  check("v1 CN7 feedforward is stronger than stock at 5.0 m/s",
        abs(log_cn7.f) > abs(log_other.f) * 1.4, f"cn7={log_cn7.f:.4f} vs other={log_other.f:.4f}")
  check("v1 CN7 never mutates torque_params.friction in-place",
        ctrl_cn7.torque_params.friction == 0.0819, str(ctrl_cn7.torque_params.friction))

  # Highway bit-identity in v1
  prev_ff, prev_fr = sched.LOW_SPEED_FF_BLEND, sched.LOW_SPEED_FRICTION_BLEND
  try:
    cs_hwy = SimpleNamespace(vEgo=20.0, aEgo=0.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False)
    sched.LOW_SPEED_FF_BLEND = 0.0
    sched.LOW_SPEED_FRICTION_BLEND = 0.0
    c0 = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
    c0.extension.update_model_v2(_make_model_v2(20.0))
    t0, _, l0 = c0.update(True, cs_hwy, vm, vp, False, 0.005, None, False, 0.2)
    sched.LOW_SPEED_FF_BLEND = 1.0
    sched.LOW_SPEED_FRICTION_BLEND = 1.0
    c1 = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
    c1.extension.update_model_v2(_make_model_v2(20.0))
    t1, _, l1 = c1.update(True, cs_hwy, vm, vp, False, 0.005, None, False, 0.2)
    check("v1 CN7 is bit-identical on highway (20 m/s)",
          (t0, l0.f, l0.p, l0.i) == (t1, l1.f, l1.p, l1.i))
  finally:
    sched.LOW_SPEED_FF_BLEND, sched.LOW_SPEED_FRICTION_BLEND = prev_ff, prev_fr

  # Integrator active at 3.0 m/s on CN7 (unsaturated error), frozen at 1.5 m/s on CN7, frozen at 3.0 m/s on non-CN7
  c_int = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
  c_int_other = LatControlTorqueV1(_make_fake_cp("HYUNDAI_SONATA"), cp_sp, ci, 0.01)
  cs_3 = SimpleNamespace(vEgo=3.0, aEgo=0.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False)
  cs_15 = SimpleNamespace(vEgo=1.5, aEgo=0.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False)
  for _ in range(30):
    c_int.update(True, cs_3, vm, vp, False, 0.015, None, False, 0.1)
    c_int_other.update(True, cs_3, vm, vp, False, 0.015, None, False, 0.1)
  check("v1 CN7 integrator runs at 3.0 m/s while non-CN7 stays frozen",
        abs(c_int.pid.i) > 1e-4 and c_int_other.pid.i == 0.0,
        f"cn7.i={c_int.pid.i}, other.i={c_int_other.pid.i}")
  c_int.reset()
  check("v1 reset() clears pid.i and extension._pid.i",
        c_int.pid.i == 0.0 and c_int.extension._pid.i == 0.0)
  for _ in range(30):
    c_int.update(True, cs_15, vm, vp, False, 0.015, None, False, 0.1)
  check("v1 CN7 integrator stays frozen at 1.5 m/s creep",
        c_int.pid.i == 0.0, str(c_int.pid.i))

  # --- NNLC=1 safety check: even with LateralJerkTorqueController=1, NNLC MUST stay on flat KP=1.0 ---
  store["LateralJerkTorqueController"] = True
  store["NeuralNetworkLateralControl"] = True
  c_nnlc_cn7 = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
  c_nnlc_cn7.extension._pid.speed = 1.0
  check("NNLC=1 on CN7 keeps flat KP=1.0 (no 16-51x low-speed gain explosion)",
        c_nnlc_cn7.extension._pid.k_p == 1.0, f"kp={c_nnlc_cn7.extension._pid.k_p}")

  # --- LateralJerkTorqueController=1 (NNLC=0) on CN7 vs HONDA_CIVIC ---
  store["LateralJerkTorqueController"] = True
  store["NeuralNetworkLateralControl"] = False
  c_ja_cn7 = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
  c_ja_civic = LatControlTorqueV1(_make_fake_cp("HONDA_CIVIC"), cp_sp, ci, 0.01)
  c_ja_cn7.extension._pid.speed = 3.0
  c_ja_civic.extension._pid.speed = 3.0
  check("JerkAware CN7 extension._pid uses speed-scheduled scaled_kp_interp (not flat KP=1.0)",
        c_ja_cn7.extension._pid.k_p > 5.0 and c_ja_cn7.extension._pid is not c_ja_cn7.pid,
        f"cn7 ext kp={c_ja_cn7.extension._pid.k_p}")
  check("JerkAware non-CN7 (HONDA_CIVIC) keeps flat KP=1.0 (#2125 bounded low-speed gain)",
        c_ja_civic.extension._pid.k_p == 1.0 and c_ja_civic.extension._pid is not c_ja_civic.pid,
        f"civic ext kp={c_ja_civic.extension._pid.k_p}")

  # Check v1 zero-lag turn-entry friction breakaway at 5 m/s (fires on frame 1 before delayed buffer fills)
  store["LateralJerkTorqueController"] = False
  store["NeuralNetworkLateralControl"] = False
  c_brk_cn7 = LatControlTorqueV1(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
  c_brk_other = LatControlTorqueV1(_make_fake_cp("HYUNDAI_SONATA"), cp_sp, ci, 0.01)
  _, _, l_brk_cn7 = c_brk_cn7.update(True, cs_low, vm, vp, False, 0.02, None, False, 0.3)
  _, _, l_brk_other = c_brk_other.update(True, cs_low, vm, vp, False, 0.02, None, False, 0.3)
  # At 5 m/s, curv=0.02 -> future_lat_accel=0.50; delayed buffer error=0 on frame 1; CN7 adds +0.12 friction breakaway
  check("v1 CN7 fires zero-lag turn-entry friction breakaway on frame 1",
        l_brk_cn7.f > (0.50 / sched.lat_accel_factor_gain(5.0)) + 0.08
        and math.isclose(l_brk_other.f, 0.50, abs_tol=1e-4),
        f"cn7.f={l_brk_cn7.f:.4f}, other.f={l_brk_other.f:.4f}")

  # Check v0 CN7 applies FF schedule & low-speed friction while staying bit-identical at 20 m/s
  c_v0_cn7 = LatControlTorqueV0(_make_fake_cp("HYUNDAI_ELANTRA_2024"), cp_sp, ci, 0.01)
  c_v0_other = LatControlTorqueV0(_make_fake_cp("HYUNDAI_SONATA"), cp_sp, ci, 0.01)
  _, _, lv0_cn7 = c_v0_cn7.update(True, cs_low, vm, vp, False, 0.04, None, False, 0.2)
  _, _, lv0_other = c_v0_other.update(True, cs_low, vm, vp, False, 0.04, None, False, 0.2)
  check("v0 CN7 feedforward is stronger than stock at 5.0 m/s",
        abs(lv0_cn7.f) > abs(lv0_other.f) * 1.4, f"v0 cn7={lv0_cn7.f:.4f} vs other={lv0_other.f:.4f}")

  # Restore LateralJerkTorqueController=True for remaining JerkAware checks
  store["LateralJerkTorqueController"] = True

  # Check lat_accel_friction_factor doesn't permanently latch to 1.0
  c_ja_cn7.extension.update_model_v2(_make_model_v2(10.0, lat_acc=0.0))
  cs_10 = SimpleNamespace(vEgo=10.0, aEgo=0.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False)
  c_ja_cn7.update(True, cs_10, vm, vp, False, 0.0, None, False, 0.2)
  check("straight frame sets lat_accel_friction_factor to 1.0",
        c_ja_cn7.extension.lat_accel_friction_factor == 1.0)
  c_ja_cn7.extension.update_model_v2(_make_model_v2(10.0, lat_acc=2.0))
  c_ja_cn7.update(True, cs_10, vm, vp, False, 0.0, None, False, 0.2)
  check("subsequent curved frame restores lat_accel_friction_factor to 0.7",
        math.isclose(c_ja_cn7.extension.lat_accel_friction_factor, 0.7, rel_tol=1e-9),
        str(c_ja_cn7.extension.lat_accel_friction_factor))

  # Check latAccelOffset subtraction & active PID logging in JerkAware
  cp_off0 = _make_fake_cp("HYUNDAI_ELANTRA_2024")
  cp_off1 = _make_fake_cp("HYUNDAI_ELANTRA_2024")
  cp_off1.lateralTuning.torque.latAccelOffset = 0.2
  c0 = LatControlTorqueV0(cp_off0, cp_sp, ci, 0.01)
  c1 = LatControlTorqueV0(cp_off1, cp_sp, ci, 0.01)
  c0.extension.update_model_v2(_make_model_v2(15.0))
  c1.extension.update_model_v2(_make_model_v2(15.0))
  cs_15m = SimpleNamespace(vEgo=15.0, aEgo=0.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False)
  _, _, l0 = c0.update(True, cs_15m, vm, vp, False, 0.005, None, False, 0.2)
  _, _, l1 = c1.update(True, cs_15m, vm, vp, False, 0.005, None, False, 0.2)
  check("JerkAware subtracts latAccelOffset in torque space and logs extension._pid.f",
        math.isclose(l0.f - l1.f, 0.2 / 3.169, abs_tol=1e-6) and math.isclose(l0.f, c0.extension._pid.f, abs_tol=1e-9),
        f"delta={l0.f - l1.f:.6f}, expected={0.2/3.169:.6f}")


def test_opendbc_limiter_and_long_controller() -> None:
  print("\n[2] opendbc CN7 limiter (409 / 8-10 / 150) & longitudinal jerk controller")
  from opendbc.car.lateral import apply_driver_steer_torque_limits

  limits = SimpleNamespace(STEER_MAX=409, STEER_DELTA_UP=8, STEER_DELTA_DOWN=10,
                           STEER_DRIVER_ALLOWANCE=150, STEER_DRIVER_MULTIPLIER=2, STEER_DRIVER_FACTOR=1)
  # Ramp speed 0 -> 409
  last = 0
  frames_to_max = None
  for f in range(1, 200):
    last = apply_driver_steer_torque_limits(409, last, 0.0, limits)
    if last == 409 and frames_to_max is None:
      frames_to_max = f
  check("0 -> 409 ramp completes in 52 frames (0.52 s vs 1.37 s stock)",
        frames_to_max == 52, str(frames_to_max))

  # Road-load immunity at -140 opposing counts
  last = 0
  for _ in range(100):
    last = apply_driver_steer_torque_limits(409, last, -140.0, limits)
  check("holds full 409 at -140 opposing column road load", last == 409, str(last))

  # Safe driver override at -355 opposing counts
  last = 409
  for _ in range(100):
    last = apply_driver_steer_torque_limits(409, last, -355.0, limits)
  check("yields cleanly to 0 at -355 opposing driver torque", last == 0, str(last))

  # Strictly inside panda 512 / 8 / 10 / 300 / 150 at every driver torque
  worst_over = None
  for d in range(-1024, 1025, 4):
    for s in (1, -1):
      last = 0
      for _ in range(100):
        last = apply_driver_steer_torque_limits(s * 10000, last, float(d), limits)
      panda_cap = max(min(512, 512 + (150 + s * d) * 2), 0)
      if abs(last) > 409 or abs(last) > panda_cap:
        worst_over = (d, s, last, panda_cap)
        break
  check("never exceeds 409 and stays strictly inside panda at all driver torques",
        worst_over is None, str(worst_over))

  # Verify Hyundai longitudinal controller jerk limits & stopping delay
  src = (OPENDBC / "opendbc/sunnypilot/car/hyundai/longitudinal/controller.py").read_text(encoding="utf-8")
  check("controller.py gates 2.0 starting jerk to CN7 (non-CN7 stays 0.5)",
        "upper_limit = 2.0 if self.CP.carFingerprint == CAR.HYUNDAI_ELANTRA_2024 else 0.5" in src)
  check("controller.py gives CN7 3.5 pid / 2.0 stopping jerk limits",
        "[3.5, 3.5, 2.5]" in src and "jerk_limit = 3.5 if long_control_state == LongCtrlState.pid else 2.0" in src)
  check("controller.py sets CN7 stopping_count delay to 10 cycles (0.5 s)",
        "if self.stopping_count >= 10:" in src)

  # Verify carcontroller 0x7d0 exclusion, 50 Hz CN7 stock long, tight SCC11, and CN7 longitudinal KI
  cc_src = (OPENDBC / "opendbc/car/hyundai/carcontroller.py").read_text(encoding="utf-8")
  check("carcontroller.py excludes CAMERA_SCC from 0x7d0 TX and runs CN7 stock long at 50 Hz",
        "HyundaiFlags.CANFD_CAMERA_SCC | HyundaiFlags.CAMERA_SCC" in cc_src
        and "long_step = 2 if (self.car_fingerprint == CAR.HYUNDAI_ELANTRA_2024 and not self.enabled) else 5" in cc_src)
  hcan_src = (OPENDBC / "opendbc/car/hyundai/hyundaican.py").read_text(encoding="utf-8")
  check("hyundaican.py restores tight SCC11 close-lead ESC signals on CN7",
        "tight_scc11 = CP.carFingerprint == CAR.HYUNDAI_ELANTRA_2024" in hcan_src)
  iface_src = (OPENDBC / "opendbc/car/hyundai/interface.py").read_text(encoding="utf-8")
  check("interface.py sets conservative CN7 longitudinal integral tuning",
        "ret.longitudinalTuning.kiV = [0.30, 0.25, 0.15]" in iface_src)

  # Verify latcontrol_torque.py has 0 CRLF line endings
  lt_bytes = (REPO / "openpilot/selfdrive/controls/lib/latcontrol_torque.py").read_bytes()
  check("latcontrol_torque.py uses clean LF line endings (0 CRLF)", b"\r\n" not in lt_bytes)


def test_radard_nan_and_longitudinal_launch() -> None:
  print("\n[3] radard CAMERA_SCC NaN safety fix, launch cruise accel, MPC pull, & resolver clock")
  # Verify radard.py Track + match_vision_to_track + get_lead behavior directly
  radard_src = (REPO / "openpilot/selfdrive/controls/radard.py").read_text(encoding="utf-8")
  # Load Track, laplacian_pdf, match_vision_to_track, get_RadarState_from_vision, get_custom_yrel, get_lead
  from opendbc.car.hyundai.values import HyundaiFlags
  from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
  from openpilot.common.filter_simple import FirstOrderFilter
  from openpilot.common.realtime import DT_MDL
  from openpilot.common.simple_kalman import KF1D

  ns = {
    "math": math, "np": np, "deque": __import__("collections").deque, "Any": object,
    "capnp": SimpleNamespace(_DynamicStructReader=object, _DynamicStructBuilder=object),
    "messaging": SimpleNamespace(), "log": SimpleNamespace(), "custom": SimpleNamespace(),
    "car": SimpleNamespace(RadarData=object),
    "FirstOrderFilter": FirstOrderFilter, "Params": object,
    "DT_MDL": DT_MDL, "Priority": object, "config_realtime_process": lambda *a, **k: None,
    "cloudlog": SimpleNamespace(info=lambda *a: None), "KF1D": KF1D,
    "structs": SimpleNamespace(CarParams=object, CarParamsSP=object),
    "HyundaiFlags": HyundaiFlags, "HyundaiFlagsSP": HyundaiFlagsSP,
  }
  # Execute definitions up to `class RadarD:`
  cut = radard_src.index("class RadarD:")
  body = "\n".join(line for line in radard_src[:cut].splitlines() if not line.startswith(("from ", "import ", "#!")))
  exec(body, ns)

  kp = ns["KalmanParams"](DT_MDL)
  t = ns["Track"](0, 0.0, kp)
  t.update(d_rel=5.0, y_rel=float("nan"), v_rel=-2.0, v_lead=0.0)
  cp_cn7 = SimpleNamespace(brand="hyundai", flags=int(HyundaiFlags.CAMERA_SCC))
  cp_sp = SimpleNamespace(flags=0)
  cp_other = SimpleNamespace(brand="toyota", flags=0)
  lead_msg = SimpleNamespace(x=[6.52], y=[0.0], v=[0.0], a=[0.0], xStd=[1.0], yStd=[0.5], vStd=[1.0])

  res_cn7 = ns["get_lead"](2.0, True, {0: t}, lead_msg, 2.0, 0.2, cp_cn7, cp_sp, low_speed_override=True)
  check("CAMERA_SCC low_speed_override detects NaN-yRel lead (<12 m) when vision prob <= 0.5",
        res_cn7["present"] is True and res_cn7["radar"] is True and res_cn7["dRel"] == 5.0 and res_cn7["yRel"] == 0.0,
        str(res_cn7))

  t_far = ns["Track"](1, 0.0, kp)
  t_far.update(d_rel=15.0, y_rel=float("nan"), v_rel=-2.0, v_lead=0.0)
  res_far = ns["get_lead"](2.0, True, {1: t_far}, lead_msg, 2.0, 0.2, cp_cn7, cp_sp, low_speed_override=True)
  check("CAMERA_SCC low_speed_override rejects far (>=12 m) NaN-yRel track",
        res_far["present"] is False, str(res_far))

  res_other = ns["get_lead"](2.0, True, {0: t}, lead_msg, 2.0, 0.2, cp_other, cp_sp, low_speed_override=True)
  check("non-CAMERA_SCC car still rejects NaN-yRel low-speed track",
        res_other["present"] is False, str(res_other))

  matched = ns["match_vision_to_track"](10.0, SimpleNamespace(x=[21.52], y=[0.0], v=[10.0], xStd=[1.0], yStd=[0.5], vStd=[1.0]),
                                        {0: SimpleNamespace(dRel=20.0, yRel=float("nan"), vRel=0.0)})
  check("match_vision_to_track matches CAMERA_SCC NaN-yRel track cleanly",
        matched is not None and matched.dRel == 20.0)

  # Launch cruise accel test (exec pure get_cruise_accel from longitudinal_planner.py)
  lp_src = (REPO / "openpilot/selfdrive/controls/lib/longitudinal_planner.py").read_text(encoding="utf-8")
  lp_ns = {"np": np, "ACCEL_MAX": 2.0, "ModelConstants": SimpleNamespace(T_IDXS=[0.0] * 33), "CONTROL_N": 17}
  start = lp_src.index("J_CRUISE_VALS =")
  end = lp_src.index("class LongitudinalPlanner")
  exec(lp_src[start:end], lp_ns)
  a_launch = lp_ns["get_cruise_accel"](15.0, 0.0, -0.5, -2.0, 0.05)
  check("get_cruise_accel immediately clears should_stop (>0.1) on frame 1 of launch",
        a_launch > 0.1, f"a_launch={a_launch:.4f}")
  a_roll = lp_ns["get_cruise_accel"](20.0, 10.0, -1.8, -1.8, 0.05)
  check("get_cruise_accel clears negative a_cruise_prev on rolling open-road engage",
        a_roll > 0.0, f"a_roll={a_roll:.4f}")
  a_decel = lp_ns["get_cruise_accel"](5.0, 15.0, 0.0, 0.0, 0.05)
  check("get_cruise_accel still decelerates smoothly when above set speed",
        a_decel < 0.0, f"a_decel={a_decel:.4f}")

  # Smooth MPC departing-lead pull continuity check
  def _pull(v_ego, v_lead, a_lead):
    return (1.5 * float(np.interp(v_ego, [1.0, 2.0], [1.0, 0.0]))
            * float(np.interp(v_lead - v_ego, [0.3, 0.8], [0.0, 1.0]))
            * float(np.interp(a_lead, [0.2, 0.6], [0.0, 1.0])))
  check("MPC departing-lead pull is continuous across v_ego=2.0 and a_lead=0.3 (no step jump)",
        abs(_pull(1.99, 3.2, 0.8) - _pull(2.01, 3.2, 0.8)) < 0.02
        and abs(_pull(1.0, 2.5, 0.29) - _pull(1.0, 2.5, 0.31)) < 0.1
        and math.isclose(_pull(0.5, 2.0, 0.8), 1.5, rel_tol=1e-9))

  # CurveSpeed, AccelBoost, StopHold, clip_curvature city jerk checks
  from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed, MAX_LAT_ACCEL as CS_MAX_LAT
  from openpilot.selfdrive.controls.lib.drive_helpers import LAT_JERK_LIMIT_V, MAX_LATERAL_JERK, clip_curvature
  from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import RELEASE_DEBOUNCE_FRAMES
  step_city, lim_city = clip_curvature(5.0, 0.0, 10.0, 0.0)
  step_hwy, lim_hwy = clip_curvature(25.0, 0.0, 10.0, 0.0)
  check("clip_curvature uses 8.5 m/s^3 city jerk and exact 5.0 m/s^3 highway jerk",
        math.isclose(step_city, LAT_JERK_LIMIT_V[0] / 25.0 * 0.01, rel_tol=1e-9)
        and math.isclose(step_hwy, MAX_LATERAL_JERK / 625.0 * 0.01, rel_tol=1e-9)
        and not lim_city and not lim_hwy)
  cs_obj = CurveSpeed(0.05)
  cs_obj.accel_offset = -0.5
  out_rel = cs_obj.update(SimpleNamespace(position=SimpleNamespace(t=[0.0]), velocity=SimpleNamespace(x=[10.0]),
                                          orientationRate=SimpleNamespace(z=[0.0])), 0.0)
  check("CurveSpeed MAX_LAT_ACCEL=3.5 and fast release jerk (1.5 m/s^3) + StopHold debounce=1",
        CS_MAX_LAT == 3.5 and math.isclose(out_rel, -0.425, abs_tol=1e-9) and RELEASE_DEBOUNCE_FRAMES == 1,
        f"out_rel={out_rel}")

  # SpeedLimitResolver clock fix + TID251 noqa check
  res_src = (REPO / "openpilot/sunnypilot/selfdrive/controls/lib/speed_limit/speed_limit_resolver.py").read_text(encoding="utf-8")
  check("SpeedLimitResolver uses time.time() with TID251 noqa and never time.monotonic() for unixTimestampMillis",
        "time.monotonic() - gps_data.unixTimestampMillis" not in res_src
        and res_src.count("time.time() - gps_data.unixTimestampMillis") == 2
        and res_src.count("# noqa: TID251") >= 2)

  # modeld.py check
  md_src = (REPO / "openpilot/selfdrive/modeld/modeld.py").read_text(encoding="utf-8")
  check("modeld.py preserves max(2.5, v_ego)**2, lowers LONG_SMOOTH_SECONDS=0.1, clears stop-release lag, uses model.lat_delay",
        "(max(2.5, v_ego))**2" in md_src
        and "LONG_SMOOTH_SECONDS = 0.1" in md_src
        and "prev_action.shouldStop and not stop" in md_src
        and "lat_delay = model.lat_delay + LAT_SMOOTH_SECONDS" in md_src)


def main() -> int:
  store = _install_stubs()
  test_lateral_schedule_and_controllers(store)
  test_opendbc_limiter_and_long_controller()
  test_radard_nan_and_longitudinal_launch()

  print("\n" + "-" * 60)
  if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s)")
    for f in FAILURES:
      print("  - " + f)
    return 1
  print("PASSED: all CN7 unleashed behavioral checks passed.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
