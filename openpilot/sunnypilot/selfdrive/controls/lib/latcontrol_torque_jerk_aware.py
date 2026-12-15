"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from opendbc.car.lateral import FRICTION_THRESHOLD
from opendbc.sunnypilot.car.interfaces import LatControlInputs
from opendbc.sunnypilot.car.lateral_ext import get_friction as get_friction_in_torque_space
from openpilot.common.params import Params
from openpilot.common.pid import PIDController

from openpilot.sunnypilot.selfdrive.controls.lib.lat_accel_factor_schedule import (
  ff_gain_applies,
  lat_accel_factor_gain,
  low_speed_friction,
  torque_params_with_friction,
)
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_ext_base import LatControlTorqueExtBase


class LatControlTorqueJerkAware(LatControlTorqueExtBase):
  def __init__(self, lac_torque, CP, CP_SP, CI):
    super().__init__(lac_torque, CP, CP_SP, CI)
    self.params = Params()
    self._jerk_aware_enabled = self.params.get_bool("LateralJerkTorqueController")
    # The low-speed feedforward gain schedule was measured on the CN7 and applies to it only.
    self._low_speed_ff_gain = ff_gain_applies(CP.carFingerprint)
    # CN7: use speed-scheduled scaled_kp_interp in JerkAware mode, but NEVER when NNLC is enabled
    # (NNLC already adds low_speed_factor * curvature; swapping KP would cause 16-51x over-gain).
    if self._jerk_aware_enabled and self._low_speed_ff_gain and not self.params.get_bool("NeuralNetworkLateralControl"):
      self._pid = PIDController(lac_torque.pid._k_p, lac_torque.pid._k_i,
                                pos_limit=lac_torque.steer_max, neg_limit=-lac_torque.steer_max,
                                rate=1 / lac_torque.dt)

  def update_limits(self):
    if not self._jerk_aware_enabled:
      return
    self._pid.set_limits(self.lac_torque.steer_max, -self.lac_torque.steer_max)

  def update_jerk_aware_torque_control(self, CS, roll_compensation, gravity_adjusted_lateral_accel):
    if not self._jerk_aware_enabled:
      return

    torque_from_setpoint = self.torque_from_lateral_accel_in_torque_space(
      LatControlInputs(self._setpoint, roll_compensation, CS.vEgo, CS.aEgo), self.torque_params, gravity_adjusted=False
    )
    torque_from_measurement = self.torque_from_lateral_accel_in_torque_space(
      LatControlInputs(self._measurement, roll_compensation, CS.vEgo, CS.aEgo), self.torque_params, gravity_adjusted=False
    )

    self._pid_log.error = float(torque_from_setpoint - torque_from_measurement)
    # CN7: the feedforward -- and ONLY the feedforward -- is divided by the measured low-speed gain.
    # torque_from_lateral_accel_in_torque_space returns a / latAccelFactor, so this is
    # a / (latAccelFactor * g(vEgo)). The error above keeps the unscheduled factor, so the
    # closed-loop P gain is unchanged. g is exactly 1.0 at and above 15 m/s and x / 1.0 is
    # bit-identical, so the highway is untouched. See lat_accel_factor_schedule.py.
    ff_gain = lat_accel_factor_gain(CS.vEgo) if self._low_speed_ff_gain else 1.0
    self._ff = self.torque_from_lateral_accel_in_torque_space(
      LatControlInputs(gravity_adjusted_lateral_accel, roll_compensation, CS.vEgo, CS.aEgo), self.torque_params, gravity_adjusted=True
    ) / ff_gain
    self._ff -= self.torque_from_lateral_accel_in_torque_space(
      LatControlInputs(float(self.torque_params.latAccelOffset), 0.0, CS.vEgo, CS.aEgo),
      self.torque_params, gravity_adjusted=False,
    )

    friction_input = self.update_friction_input(self._desired_lateral_accel, self._actual_lateral_accel)
    fric_params = self.torque_params
    if self._low_speed_ff_gain:
      eff_friction = low_speed_friction(CS.vEgo, float(self.torque_params.friction))
      if eff_friction != float(self.torque_params.friction):
        fric_params = torque_params_with_friction(self.torque_params, eff_friction)
    self._ff += get_friction_in_torque_space(friction_input, self._lateral_accel_deadzone, FRICTION_THRESHOLD, fric_params)

    self.update_output_torque(CS)
