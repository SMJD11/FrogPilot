"""Optional planner extensions. Loaded only on drives that start with Alpamayo enabled."""
import math
import time

from openpilot.common.conversions import Conversions as CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import desired_follow_distance
from openpilot.selfdrive.controls.lib.longitudinal_planner import ACCEL_MIN
from openpilot.frogpilot.common import frogpilot_utilities, frogpilot_variables
from openpilot.frogpilot.controls.frogpilot_planner import FrogPilotPlanner
from openpilot.frogpilot.controls.lib.conditional_experimental_mode import ConditionalExperimentalMode
from openpilot.frogpilot.controls.lib.frogpilot_acceleration import FrogPilotAcceleration
from openpilot.frogpilot.controls.lib.frogpilot_following import FrogPilotFollowing
from openpilot.frogpilot.controls.lib.frogpilot_vcruise import FrogPilotVCruise
from openpilot.frogpilot.jetlink.alpamayo_supervisor import AlpamayoChillSupervisor, LONG_MODE_CHILL, LONG_MODE_EXP


class _Acceleration(FrogPilotAcceleration):
  def update(self, v_ego, sm, frogpilot_toggles):
    # The base planner has just updated the lead and button state. Compute one
    # decision here, before any of the longitudinal components consume it.
    self.frogpilot_planner.update_supervisor(v_ego, sm, frogpilot_toggles)
    super().update(v_ego, sm, frogpilot_toggles)
    alp_dec = self.frogpilot_planner.alpamayo_decision
    if alp_dec.apply_control:
      if alp_dec.max_accel_cap is not None:
        self.max_accel = min(self.max_accel, float(alp_dec.max_accel_cap))
      if alp_dec.min_accel_override is not None:
        self.min_accel = min(self.min_accel, max(float(alp_dec.min_accel_override), ACCEL_MIN))


class _ConditionalMode(ConditionalExperimentalMode):
  def check_conditions(self, v_ego, sm, frogpilot_toggles):
    previous = self.status_value
    result = super().check_conditions(v_ego, sm, frogpilot_toggles)
    decision = self.frogpilot_planner.alpamayo_decision
    if decision.apply_control:
      stop = frogpilot_variables.CE_STATUS["STOP_LIGHT"]
      if result and self.status_value == stop and decision.cem_vote_experimental is False:
        self.status_value = previous
        return False
      if not result and decision.cem_vote_experimental is True:
        self.status_value = stop
        return True
    return result


class _Following(FrogPilotFollowing):
  def update(self, long_control_active, v_ego, sm, frogpilot_toggles):
    dec = self.frogpilot_planner.alpamayo_decision
    if not dec.apply_control or (dec.t_follow_offset_s <= 0 and dec.jerk_scale <= 1):
      return super().update(long_control_active, v_ego, sm, frogpilot_toggles)

    # Compute the normal personality/weather settings first. Defer the final
    # distance calculation until after the follow time and jerk are adjusted.
    super().update(False, v_ego, sm, frogpilot_toggles)
    if dec.t_follow_offset_s > 0:
      self.t_follow = min(self.t_follow + float(dec.t_follow_offset_s), frogpilot_variables.MAX_T_FOLLOW)
    if dec.jerk_scale > 1:
      self.acceleration_jerk *= float(dec.jerk_scale)
      self.speed_jerk *= float(dec.jerk_scale)
    self.base_t_follow = self.t_follow
    lead = self.frogpilot_planner.lead_one
    if long_control_active and lead.status:
      older_model = not frogpilot_utilities.use_model_lead_trajectory(frogpilot_toggles.model)
      if older_model and not sm["frogpilotCarState"].trafficModeEnabled and frogpilot_toggles.has_radar and frogpilot_toggles.human_following:
        self.update_follow_values(lead.dRel, v_ego, lead.vLead)
      self.desired_follow_distance = int(desired_follow_distance(v_ego, lead.vLead, self.t_follow))


class _Cruise(FrogPilotVCruise):
  alpamayo_controlling_speed = False

  def update(self, gps_position, map_match, now, time_validated, v_cruise, v_ego, sm, frogpilot_toggles):
    speed = super().update(gps_position, map_match, now, time_validated, v_cruise, v_ego, sm, frogpilot_toggles)
    dec = self.frogpilot_planner.alpamayo_decision
    self.alpamayo_controlling_speed = False
    if sm["carControl"].longActive and dec.apply_control and math.isfinite(dec.v_ceiling_mps):
      target = max(0., float(dec.v_ceiling_mps))
      self.alpamayo_controlling_speed = target < v_cruise and target <= speed
      if target < speed:
        self.csc_controlling_speed = self.taco_controlling_speed = False
        return target
    return speed

  def update_force_stop(self, v_ego, sm, frogpilot_toggles):
    dec = self.frogpilot_planner.alpamayo_decision
    paused = sm["frogpilotCarState"].pauseLongitudinal or sm["frogpilotCarState"].trafficModeEnabled
    if sm["controlsState"].enabled and not paused and dec.apply_control and dec.forcing_stop:
      self.forcing_stop = True
      self.override_force_stop = False
      self.force_stop_timer = 0
      self.stop_distance = max(0., float(dec.forcing_stop_length_m))
      return
    super().update_force_stop(v_ego, sm, frogpilot_toggles)


class _PlanPublisher:
  """Apply an authorized mode override only to the outgoing plan."""
  def __init__(self, pm, experimental):
    self.pm = pm
    self.experimental = experimental

  def send(self, service, msg):
    if service == "frogpilotPlan":
      msg.frogpilotPlan.experimentalMode = self.experimental
    self.pm.send(service, msg)


class AlpamayoPlanner(FrogPilotPlanner):
  cem_class = _ConditionalMode
  acceleration_class = _Acceleration
  following_class = _Following
  cruise_class = _Cruise

  def __init__(self, theme_manager, frogpilot_api):
    self.alpamayo_supervisor = AlpamayoChillSupervisor(dt=DT_MDL)
    self.alpamayo_decision = self.alpamayo_supervisor.last_decision
    super().__init__(theme_manager, frogpilot_api)

  def publish(self, theme_update_count, sm, pm, frogpilot_toggles, toggles_update_time):
    dec = self.alpamayo_decision
    if dec.apply_control:
      status = self.cem.status_value if frogpilot_toggles.conditional_experimental_mode else None
      if dec.long_mode == LONG_MODE_CHILL and status != frogpilot_variables.CE_STATUS["USER_OVERRIDDEN"]:
        pm = _PlanPublisher(pm, False)
      elif dec.long_mode == LONG_MODE_EXP and status != frogpilot_variables.CE_STATUS["USER_DISABLED"]:
        pm = _PlanPublisher(pm, True)
    super().publish(theme_update_count, sm, pm, frogpilot_toggles, toggles_update_time)

  def update_supervisor(self, v_ego, sm, frogpilot_toggles):
    if self.alpamayo_supervisor is None:
      return
    v_cruise = min(sm["controlsState"].vCruise, V_CRUISE_MAX) * CV.KPH_TO_MS
    long_control_active = sm["carControl"].longActive
    slc_limit_mps = None
    if frogpilot_toggles.speed_limit_controller and getattr(self.frogpilot_vcruise, "slc_target", 0) > 0:
      v_ego_diff = max(sm["carState"].vEgoCluster, v_ego) - v_ego
      slc_limit_mps = max(
        max(self.frogpilot_vcruise.slc.overridden_speed, self.frogpilot_vcruise.slc_target + self.frogpilot_vcruise.slc_offset) - v_ego_diff,
        frogpilot_variables.CRUISING_SPEED,
      )

    self.alpamayo_decision = self.alpamayo_supervisor.update(
      now_s=time.monotonic(),
      v_ego=v_ego,
      v_cruise=v_cruise,
      enabled=sm["controlsState"].enabled,
      long_active=long_control_active,
      lat_active=sm["carControl"].latActive,
      standstill=sm["carState"].standstill,
      gas_pressed=sm["carState"].gasPressed,
      accel_pressed=self.accel_pressed,
      steering_pressed=sm["carState"].steeringPressed,
      left_blinker=sm["carState"].leftBlinker,
      right_blinker=sm["carState"].rightBlinker,
      left_bsm=sm["carState"].leftBlindspot,
      right_bsm=sm["carState"].rightBlindspot,
      lane_width_left=self.lane_width_left,
      lane_width_right=self.lane_width_right,
      eps_torque=sm["carState"].steeringTorqueEps,
      steering_angle_deg=sm["carState"].steeringAngleDeg,
      lead_present=self.lead_relevant,
      lead_d_rel=float(self.lead_one.dRel) if self.lead_relevant else 999.0,
      slc_limit_mps=slc_limit_mps,
      model_v2_x=sm["modelV2"].position.x,
      model_v2_y=sm["modelV2"].position.y,
      model_v2_yaw=sm["modelV2"].orientation.z,
    )
    if self.alpamayo_supervisor.off:
      # A TCP session turned off mid-drive cannot resume until the next start.
      self.alpamayo_supervisor = None
