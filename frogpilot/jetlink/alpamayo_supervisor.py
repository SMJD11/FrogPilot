"""General, Rule-Free VLA-Physics Supervisor for Normal/Chill (`acc`) + Alpamayo 2 Edge.

Design philosophy (no hardcoded scenario rules or CoT keyword regexes):
  1. **User owns the hard upper speed cap**: `v_cruise` (driver set speed, or
     FrogPilot's Speed Limit Controller with/without user offset when enabled).
     Alpamayo NEVER exceeds the user's cap and NEVER invents hardcoded mph caps.
  2. **100% VLA-driven speed generalization**: Construction zones, lane shifts,
     temporary work-zone signs, zipper merges, workers, pedestrians, debris, or
     any unseen long-tail hazard are handled purely from Alpamayo's continuous
     6.4 s action trajectory `(x, y, v, a, yaw)` — NOT by parsing CoT text.
     CoT text is pass-through human HUD explainability only.
  3. **Immutable vehicle & safety physics envelopes** (model-agnostic):
     - 2019 Lexus ES 350 (`LEXUS_ES_TSS2`) 3-limit EPS envelope:
         * Lateral accel <= 1.55 m/s^2 (tightened continuously when VLA is braking/constrained)
         * Sustained steering-wheel rate <= 76 deg/s (safely under Toyota 100 deg/s EPS cutout)
         * Live EPS torque-saturation speed shedding before 0.40 s `steerLimitTimer`
     - Pure geometric lane-departure / blocked-lane advisory: if Alpamayo's 3 s path
       diverges laterally >= 1.35 m from the 20 Hz comma model, emit a BSM-gated
       advisory (`left_clear`/`left_bsm_wait`/`right_clear`/`right_bsm_wait`) and
       slow safely — NEVER initiate an automatic lane change.
     - Lead cut-out guard: if radar lead disappears while actively decelerating or
       under VLA speed-hold, freeze `max_accel = 0.0` until a fresh post-cutout VLA
       frame confirms open path.
     - Non-lead semantic stops: world-anchored `forcingStop` + standoff + sticky
       Confirm-to-Go (`holding_stop`) that NEVER auto-releases on disconnect — only
       on explicit driver gas or RES/+ tap.

Pure Python + NumPy (zero C++ recompiles); runs at 20 Hz inside `FrogPilotPlanner`
across ALL FrogPilot models (`v1`–`v10`) AND ALL 20 Hz JetLink big models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np

from openpilot.frogpilot.jetlink import store

ALPAMAYO_DT = 0.1
MAX_PLAN_AGE_S = 2.0
MPH_TO_MS = 0.44704
MS_TO_MPH = 1.0 / MPH_TO_MS

# Longitudinal integration strategies selectable in The Pond
LONG_MODE_CHILL = 0        # Mode A (Default): Chill (acc) + pure VLA trajectory speed/stop authority
LONG_MODE_CEM = 1          # Mode B: FrogPilot CEM with Alpamayo kinematic vote/veto + safety envelope
LONG_MODE_EXP = 2          # Mode C: Full Experimental (blended) + Alpamayo safety envelope

# Alpamayo authority modes (matching store.ALPAMAYO_MODES)
AUTH_OFF = 0
AUTH_SHADOW = 1
AUTH_LONG_ASSIST = 2
AUTH_FULL_PLAN = 3


@dataclass(frozen=True)
class ES350Limits:
  """Immutable physical & safety envelope for 2019 Lexus ES 350 (`LEXUS_ES_TSS2`)."""
  wheelbase_m: float = 2.8702                   # Exact LEXUS_ES.specs.wheelbase
  steer_ratio: float = 16.0                     # Exact LEXUS_ES.specs.steerRatio
  steer_max_torque: float = 1500.0
  max_steer_angle_deg: float = 220.0            # Safe LKA torque-mode wheel-angle ceiling (~11.7m R_min)
  max_lta_angle_deg: float = 88.0               # Safe margin below Toyota MAX_LTA_ANGLE = 94.95 deg
  max_lat_accel_mps2: float = 1.55              # Steering actuator ceiling under ES 350 ~2.00 m/s^2 EPS limit
  turn_entry_lat_accel_mps2: float = 1.05       # Nominal turn-entry speed target (reserves +0.50 m/s^2 steer margin!)
  constrained_lat_accel_mps2: float = 0.90      # Tighter speed target when VLA is braking/constrained
  max_steer_rate_deg_s: float = 76.0            # 24% safety margin below Toyota 100 deg/s EPS cutout
  torque_shed_eps_thresh: float = 1320.0        # 88% of STEER_MAX (shed speed before 0.40s timer)
  torque_shed_delay_s: float = 0.15
  accel_min_mps2: float = -3.5                  # Openpilot ACCEL_MIN braking authority
  min_comfort_decel_mps2: float = 1.35          # Base gentle look-ahead braking envelope
  max_comfort_decel_mps2: float = 2.85          # Urgent braking envelope derived from VLA decel
  v6_low_speed_max_accel_mps2: float = 1.15     # Smooths gas V6 ES 350 surge-brake lag < 18 mph
  lat_departure_thresh_m: float = 1.35          # Signed 3s FRD lateral offset vs comma -> advisory LC
  lat_departure_persist_s: float = 0.30
  nav_turn_max_speed_mps: float = 13.5          # ~30 mph max speed for nav-turn lateral handoff
  nav_turn_ramp_in_s: float = 0.35              # Smooth lateral blend-in over 0.35s
  nav_turn_ramp_out_s: float = 0.50             # Smooth lateral hand-back to 20Hz comma over 0.50s
  cutout_hold_s: float = 1.8                    # Hold accel <= 0 on lead cut-out until fresh VLA frame
  release_confirm_s: float = 0.50               # VLA must show positive accel for 0.5s to exit hold
  ceiling_ramp_up_mps2: float = 1.10            # Smooth asymmetric recovery rate (~2.5 mph/s)
  stale_ramp_up_mps2: float = 0.70              # Graceful ramp back to user cruise on disconnect


@dataclass(frozen=True)
class ES350TurnClampResult:
  """ES 350-clamped navigable turn trajectory guaranteed within EPS angle, rate, and lat-accel limits."""
  x_safe: np.ndarray
  y_safe: np.ndarray
  yaw_safe: np.ndarray
  curv_safe: np.ndarray
  steer_deg_safe: np.ndarray
  desired_curv_now: float
  raw_peak_steer_deg: float
  clamped_peak_steer_deg: float
  clamped_peak_rate_deg_s: float
  clamped_peak_lat_accel_mps2: float
  angle_limit_deg: float
  within_es350_limits: bool
  assist_steer_needed: bool


def parse_nav_turn_intent(nav_text: str | None) -> tuple[bool, str]:
  """Parse structured openpilot `navInstruction` text (NOT CoT!) for an active turn/fork maneuver.

  Returns `(is_turn_active, direction)` where direction is `"left" | "right" | "none"`.
  Only returns True when the maneuver is close enough to engage turn handling (<= 45 m or at intersection).
  """
  if not nav_text:
    return False, "none"
  txt = str(nav_text).strip().lower()
  if not txt or "continue straight" in txt or "follow lane" in txt:
    return False, "none"

  direction = "none"
  if "left" in txt:
    direction = "left"
  elif "right" in txt:
    direction = "right"
  if direction == "none":
    return False, "none"

  is_maneuver_word = any(w in txt for w in ("turn", "exit", "ramp", "fork", "merge", "keep"))
  if not is_maneuver_word:
    return False, "none"

  # Check optional distance (e.g., "Turn right in 50m") — only engage lateral handoff within 45 m
  import re
  m = re.search(r"in\s+(\d+(?:\.\d+)?)\s*m\b", txt)
  if m is not None:
    dist_m = float(m.group(1))
    if dist_m > 45.0:
      return False, "none"
  return True, direction


def clamp_trajectory_to_es350_limits(
  x_pts: np.ndarray,
  y_pts: np.ndarray,
  yaw_pts: np.ndarray,
  v_ego: float,
  limits: ES350Limits | None = None,
  *,
  max_lat_accel: float | None = None,
  lta_angle_mode: bool = False,
  prev_steer_deg: float = 0.0,
  dt: float = ALPAMAYO_DT,
) -> ES350TurnClampResult:
  """Project an FRD trajectory strictly inside 2019 Lexus ES 350 EPS physical limits:
    1. Steering wheel angle: |theta_sw| <= 220 deg (LKA torque) or <= 88 deg (LTA angle < 94.95 deg)
    2. Lateral acceleration: v^2 * |kappa| <= max_lat_accel (<= 1.55 m/s^2)
    3. Sustained steering-wheel rate: |d(theta_sw)/dt| <= 76 deg/s (< Toyota 100 deg/s EPS cutout)
  """
  lim = limits or ES350Limits()
  x_arr = np.asarray(x_pts, dtype=np.float64)
  y_arr = np.asarray(y_pts, dtype=np.float64)
  yaw_arr = np.unwrap(np.asarray(yaw_pts, dtype=np.float64))
  n = len(x_arr)
  angle_cap = lim.max_lta_angle_deg if lta_angle_mode else lim.max_steer_angle_deg
  ay_lim = max_lat_accel if max_lat_accel is not None else lim.max_lat_accel_mps2

  if n < 3:
    z = np.zeros(n, dtype=np.float64)
    return ES350TurnClampResult(
      x_safe=x_arr.copy(), y_safe=y_arr.copy(), yaw_safe=yaw_arr.copy(),
      curv_safe=z, steer_deg_safe=z, desired_curv_now=0.0,
      raw_peak_steer_deg=0.0, clamped_peak_steer_deg=0.0,
      clamped_peak_rate_deg_s=0.0, clamped_peak_lat_accel_mps2=0.0,
      angle_limit_deg=angle_cap, within_es350_limits=True, assist_steer_needed=False,
    )

  dx = np.diff(x_arr)
  dy = np.diff(y_arr)
  ds = np.hypot(dx, dy)
  dyaw = np.diff(yaw_arr)
  valid = ds >= 0.12

  kappa_raw = np.zeros(n - 1, dtype=np.float64)
  kappa_raw[valid] = np.clip(dyaw[valid] / ds[valid], -0.25, 0.25)

  # 5-step smoothing rejects flow-matching single-step yaw jitter while preserving true turn geometry
  if len(kappa_raw) >= 5:
    kernel = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
    kappa_sm = np.convolve(np.pad(kappa_raw, (2, 2), mode="edge"), kernel, mode="valid")
  else:
    kappa_sm = kappa_raw.copy()

  # Raw wheel angle requested by Alpamayo (exact bicycle model for ES 350 wheelbase & steerRatio)
  raw_steer_deg = np.degrees(np.arctan(kappa_sm * lim.wheelbase_m)) * lim.steer_ratio
  # Look over the actionable 4.0s turn window (40 steps @ 10 Hz)
  win_k = min(len(raw_steer_deg), 40)
  raw_peak_steer_deg = float(np.max(np.abs(raw_steer_deg[:win_k]))) if win_k > 0 else 0.0

  # Step speed profile along trajectory (anchored to v_ego at k=0)
  v_seg = np.maximum(ds / max(dt, 1e-3), 0.0)
  v_seg[0] = max(v_seg[0], max(v_ego, 0.0))

  # Apply Angle Cap + Lateral Accel Cap + Sequential Steer-Rate Cap (<= 76 deg/s)
  max_step_deg = lim.max_steer_rate_deg_s * dt
  steer_clamped = np.zeros(n - 1, dtype=np.float64)
  curv_clamped = np.zeros(n - 1, dtype=np.float64)
  cur_sw = float(np.clip(prev_steer_deg, -angle_cap, angle_cap))

  for k in range(n - 1):
    # Limit 1: ES 350 max steering wheel angle (220 deg LKA / 88 deg LTA)
    k_angle_cap = math.tan(math.radians(angle_cap / lim.steer_ratio)) / lim.wheelbase_m
    # Limit 2: ES 350 lateral accel cap at local speed
    v_eff = max(float(v_seg[k]), 1.0)
    k_ay_cap = ay_lim / (v_eff * v_eff)
    k_lim = min(k_angle_cap, k_ay_cap)

    k_des = float(np.clip(kappa_sm[k], -k_lim, k_lim))
    sw_des = math.degrees(math.atan(k_des * lim.wheelbase_m)) * lim.steer_ratio

    # Limit 3: Sustained steering-wheel rate <= 76 deg/s (< Toyota 100 deg/s EPS cutout)
    sw_next = float(np.clip(sw_des, cur_sw - max_step_deg, cur_sw + max_step_deg))
    sw_next = float(np.clip(sw_next, -angle_cap, angle_cap))
    cur_sw = sw_next
    steer_clamped[k] = cur_sw
    curv_clamped[k] = math.tan(math.radians(cur_sw / lim.steer_ratio)) / lim.wheelbase_m

  # Re-integrate the ES 350-safe (x_safe, y_safe, yaw_safe) curve preserving arc lengths ds
  x_safe = np.zeros(n, dtype=np.float64)
  y_safe = np.zeros(n, dtype=np.float64)
  yaw_safe = np.zeros(n, dtype=np.float64)
  x_safe[0] = x_arr[0]
  y_safe[0] = y_arr[0]
  yaw_safe[0] = yaw_arr[0]
  for k in range(n - 1):
    dyaw_k = curv_clamped[k] * ds[k]
    yaw_mid = yaw_safe[k] + 0.5 * dyaw_k
    x_safe[k + 1] = x_safe[k] + ds[k] * math.cos(yaw_mid)
    y_safe[k + 1] = y_safe[k] + ds[k] * math.sin(yaw_mid)
    yaw_safe[k + 1] = yaw_safe[k] + dyaw_k

  clamped_peak_steer = float(np.max(np.abs(steer_clamped[:win_k]))) if win_k > 0 else 0.0
  rates = np.abs(np.diff(np.concatenate([[float(np.clip(prev_steer_deg, -angle_cap, angle_cap))], steer_clamped[:win_k]]))) / max(dt, 1e-3)
  clamped_peak_rate = float(np.max(rates)) if len(rates) > 0 else 0.0
  lat_accels = (v_seg[:win_k] ** 2) * np.abs(curv_clamped[:win_k])
  clamped_peak_ay = float(np.max(lat_accels)) if len(lat_accels) > 0 else 0.0

  # Immediate curvature command (average of 0.1..0.3s window for smooth actuation)
  k_now = float(np.mean(curv_clamped[:min(3, len(curv_clamped))])) if len(curv_clamped) > 0 else 0.0

  return ES350TurnClampResult(
    x_safe=x_safe,
    y_safe=y_safe,
    yaw_safe=yaw_safe,
    curv_safe=np.concatenate([curv_clamped, curv_clamped[-1:]]),
    steer_deg_safe=np.concatenate([steer_clamped, steer_clamped[-1:]]),
    desired_curv_now=k_now,
    raw_peak_steer_deg=raw_peak_steer_deg,
    clamped_peak_steer_deg=clamped_peak_steer,
    clamped_peak_rate_deg_s=clamped_peak_rate,
    clamped_peak_lat_accel_mps2=clamped_peak_ay,
    angle_limit_deg=angle_cap,
    within_es350_limits=bool(raw_peak_steer_deg <= angle_cap + 12.0),
    assist_steer_needed=bool(raw_peak_steer_deg > angle_cap + 15.0),
  )


@dataclass(frozen=True)
class VlaKinematics:
  """Purely geometric/kinematic summary of Alpamayo's 6.4 s action trajectory (zero text rules)."""
  vla_decelerating: bool = False
  vla_accelerating: bool = False
  vla_stopping: bool = False
  min_accel_3s: float = 0.0
  max_accel_2s: float = 0.0
  v_horizon_target_mps: float = 0.0
  stop_dist_m: float | None = None
  lat_div_3s_signed_m: float = 0.0              # FRD: negative = VLA wants left, positive = right
  lat_departure_dir: str = "none"               # "none" | "left" | "right"
  restraint_level: float = 0.0                  # Continuous [0.0 .. 1.0] VLA caution/braking intensity
  label: str = "CLEAR"


@dataclass
class SupervisorDecision:
  """20 Hz planner outputs consumed by FrogPilotVCruise, Acceleration, Following, and CEM."""
  active: bool = False
  apply_control: bool = False                   # False in OFF or SHADOW mode
  stale: bool = False
  long_mode: int = LONG_MODE_CHILL
  user_v_cap_mps: float = float("inf")          # Hard upper cap strictly owned by user / SLC
  v_ceiling_mps: float = float("inf")
  turn_envelope_mps: float = float("inf")
  min_accel_override: float | None = None
  max_accel_cap: float | None = None
  t_follow_offset_s: float = 0.0
  jerk_scale: float = 1.0
  forcing_stop: bool = False
  forcing_stop_length_m: float = 0.0
  confirm_to_go_holding: bool = False
  vla_speed_hold_active: bool = False
  lane_change_recommendation: str = "none"      # "none" | "left_clear" | "left_bsm_wait" | "right_clear" | "right_bsm_wait"
  cutout_guard_active: bool = False
  torque_shed_active: bool = False
  cem_vote_experimental: bool | None = None
  nav_turn_active: bool = False
  nav_turn_dir: str = "none"                    # "none" | "left" | "right"
  nav_lat_blend_alpha: float = 0.0              # [0.0..1.0] smooth lateral handoff weight during nav turns
  nav_desired_curvature: float | None = None    # ES 350-clamped curvature (1/m) during nav turns
  es350_steer_angle_deg: float = 0.0            # Clamped peak wheel angle (<= 220 deg LKA / <= 88 deg LTA)
  es350_raw_steer_angle_deg: float = 0.0        # Unclamped VLA requested wheel angle
  es350_steer_rate_deg_s: float = 0.0           # Clamped peak wheel rate (<= 76 deg/s)
  es350_assist_steer_needed: bool = False       # True when raw turn angle exceeds ES 350 EPS authority
  kinematics: VlaKinematics = field(default_factory=VlaKinematics)
  age_ms: float = 0.0
  cot_text: str = ""                            # Pass-through HUD text ONLY (never drives control)

  def to_status_dict(self) -> dict[str, Any]:
    return {
      "active": self.active,
      "apply_control": self.apply_control,
      "stale": self.stale,
      "long_mode": store.ALPAMAYO_LONG_MODES[self.long_mode],
      "scene_label": self.kinematics.label,
      "restraint_level": round(self.kinematics.restraint_level, 2),
      "user_v_cap_mph": round(self.user_v_cap_mps * MS_TO_MPH, 1) if math.isfinite(self.user_v_cap_mps) else None,
      "v_ceiling_mph": round(self.v_ceiling_mps * MS_TO_MPH, 1) if math.isfinite(self.v_ceiling_mps) else None,
      "turn_envelope_mph": round(self.turn_envelope_mps * MS_TO_MPH, 1) if math.isfinite(self.turn_envelope_mps) else None,
      "min_accel_override": round(self.min_accel_override, 2) if self.min_accel_override is not None else None,
      "max_accel_cap": round(self.max_accel_cap, 2) if self.max_accel_cap is not None else None,
      "t_follow_offset_s": round(self.t_follow_offset_s, 2),
      "vla_speed_hold_active": self.vla_speed_hold_active,
      "forcing_stop": self.forcing_stop,
      "forcing_stop_length_m": round(self.forcing_stop_length_m, 1),
      "confirm_to_go_holding": self.confirm_to_go_holding,
      "lane_change_recommendation": self.lane_change_recommendation,
      "cutout_guard_active": self.cutout_guard_active,
      "torque_shed_active": self.torque_shed_active,
      "nav_turn_active": self.nav_turn_active,
      "nav_turn_dir": self.nav_turn_dir,
      "nav_lat_blend_alpha": round(self.nav_lat_blend_alpha, 2),
      "es350_steer_angle_deg": round(self.es350_steer_angle_deg, 1),
      "es350_raw_steer_angle_deg": round(self.es350_raw_steer_angle_deg, 1),
      "es350_steer_rate_deg_s": round(self.es350_steer_rate_deg_s, 1),
      "es350_assist_steer_needed": self.es350_assist_steer_needed,
      "age_ms": round(self.age_ms, 1),
      "cot_text": self.cot_text,
    }


def analyze_vla_kinematics(
  x_rel: np.ndarray,
  y_rel: np.ndarray,
  v_rel: np.ndarray,
  a_rel: np.ndarray,
  *,
  v_ego: float,
  pkt_should_stop: bool = False,
  nts_lat_div_3s_m: float = 0.0,
  limits: ES350Limits | None = None,
) -> VlaKinematics:
  """Extract purely physical speed, braking, stopping, and lateral-departure signals from VLA trajectory."""
  lim = limits or ES350Limits()
  n = len(v_rel)
  start_k = min(4, max(0, n - 1))
  v_fut = v_rel[start_k:]
  a_fut = a_rel[min(2, max(0, n - 1)):]

  min_a_3s = float(np.min(a_fut[:min(30, len(a_fut))])) if len(a_fut) > 0 else 0.0
  max_a_2s = float(np.max(a_fut[:min(20, len(a_fut))])) if len(a_fut) > 0 else 0.0
  v_3s = float(v_rel[min(30, n - 1)]) if n > 0 else v_ego
  v_min_ahead = float(np.min(v_fut)) if len(v_fut) > 0 else v_ego
  v_horizon_target = float(np.percentile(v_fut[:min(35, len(v_fut))], 75)) if len(v_fut) > 0 else v_ego

  stop_indices = np.where(v_rel < 0.35)[0]
  stop_dist_m = float(x_rel[stop_indices[0]]) if len(stop_indices) > 0 else None
  vla_stopping = bool(pkt_should_stop or (stop_dist_m is not None and stop_dist_m <= 45.0))

  vla_decelerating = bool(
    vla_stopping
    or min_a_3s <= -0.35
    or v_min_ahead < v_ego - 0.85
  )
  vla_accelerating = bool(
    not vla_stopping
    and min_a_3s > -0.20
    and max_a_2s >= 0.15
    and (v_3s > v_ego + 0.75 or v_horizon_target > v_ego + 0.75)
  )

  # Pure geometric lane-departure detection: FRD -Y = left, +Y = right
  lat_dir = "none"
  if abs(nts_lat_div_3s_m) >= lim.lat_departure_thresh_m and v_ego > 1.5:
    lat_dir = "left" if nts_lat_div_3s_m < 0.0 else "right"

  # Continuous caution/restraint intensity in [0.0, 1.0] derived purely from kinematics
  brake_restraint = float(np.clip(-min_a_3s / 2.2, 0.0, 1.0))
  speed_drop_restraint = float(np.clip((v_ego - v_min_ahead) / max(v_ego, 6.0), 0.0, 1.0))
  lat_restraint = 0.75 if lat_dir != "none" else 0.0
  restraint = max(brake_restraint, speed_drop_restraint, lat_restraint, 1.0 if vla_stopping else 0.0)

  if vla_stopping:
    label = "VLA STOP AHEAD"
  elif lat_dir != "none":
    label = f"VLA PATH SHIFT — RECOMMEND {lat_dir.upper()}"
  elif vla_decelerating:
    label = "VLA SLOWING"
  else:
    label = "CLEAR"

  return VlaKinematics(
    vla_decelerating=vla_decelerating,
    vla_accelerating=vla_accelerating,
    vla_stopping=vla_stopping,
    min_accel_3s=min_a_3s,
    max_accel_2s=max_a_2s,
    v_horizon_target_mps=v_horizon_target,
    stop_dist_m=stop_dist_m,
    lat_div_3s_signed_m=float(nts_lat_div_3s_m),
    lat_departure_dir=lat_dir,
    restraint_level=restraint,
    label=label,
  )


def compute_es350_turn_envelope(
  x_pts: np.ndarray,
  y_pts: np.ndarray,
  yaw_pts: np.ndarray,
  v_ego: float,
  limits: ES350Limits,
  *,
  max_lat_accel: float | None = None,
  comfort_decel: float | None = None,
  lag_time_s: float = 0.85,
) -> float:
  """Compute highest safe entry speed (m/s) honoring ALL ES 350 EPS physical constraints:
    1. Nominal lateral accel limit: v^2 * |kappa| <= turn_entry_lat_accel (1.05 m/s^2, reserving +0.50 m/s^2 steer margin)
    2. Sustained steering-wheel rate limit: |d(steer_deg)/dt| <= 76 deg/s (< Toyota 100 deg/s cutout)
    3. Constant-deceleration look-ahead braking curve so the ES 350 slows BEFORE turn-in.
  """
  if len(x_pts) < 4:
    return float("inf")

  ay_lim = max_lat_accel if max_lat_accel is not None else limits.turn_entry_lat_accel_mps2
  a_dec = comfort_decel if comfort_decel is not None else limits.min_comfort_decel_mps2

  dx = np.diff(x_pts)
  dy = np.diff(y_pts)
  ds = np.hypot(dx, dy)
  s_cum = np.concatenate([[0.0], np.cumsum(ds)])
  dyaw = np.diff(np.unwrap(yaw_pts))

  valid = ds >= 0.25
  if not np.any(valid):
    return float("inf")

  kappa_raw = np.zeros_like(ds, dtype=np.float64)
  kappa_raw[valid] = np.clip(dyaw[valid] / ds[valid], -0.25, 0.25)

  # 5-step (~0.5 s) smoothing rejects single-step flow-matching yaw jitter while preserving real turns
  if len(kappa_raw) >= 5:
    kernel = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
    kappa = np.convolve(np.pad(kappa_raw, (2, 2), mode="edge"), kernel, mode="valid")
  else:
    kappa = kappa_raw

  steer_deg = np.degrees(np.arctan(kappa * limits.wheelbase_m)) * limits.steer_ratio

  # 1) Lateral accel limit (ignore micro-jitter |kappa| < 0.004 -> R > 250 m straight highway noise)
  abs_k = np.abs(kappa)
  v_lat = np.where(abs_k >= 0.004, np.sqrt(ay_lim / np.maximum(abs_k, 1e-4)), 100.0)

  # 2) Sustained steering-wheel rate limit (span=3 ~0.3s, matching Toyota 0.18s EPS fault window)
  v_rate = np.full_like(v_lat, 100.0)
  span = 3 if len(steer_deg) >= 6 else 1
  if len(steer_deg) > span:
    s_mid = 0.5 * (s_cum[:-1] + s_cum[1:])
    d_steer = np.abs(steer_deg[span:] - steer_deg[:-span])
    ds_span = np.maximum(s_mid[span:] - s_mid[:-span], 0.5)
    deg_per_m = d_steer / ds_span
    peak_k = float(np.max(abs_k))
    turn_mask = (peak_k > 0.025) & (deg_per_m > 5.0)
    v_rate_seg = np.where(turn_mask, limits.max_steer_rate_deg_s / np.maximum(deg_per_m, 1e-4), 100.0)
    v_rate[:-span] = np.minimum(v_rate[:-span], v_rate_seg)
    v_rate[span:] = np.minimum(v_rate[span:], v_rate_seg)

  v_seg_max = np.where(valid, np.minimum(v_lat, v_rate), 100.0)

  # 3) Constant-deceleration entry speed envelope from current ego position
  d_ahead = np.maximum(s_cum[:-1] - max(v_ego, 0.0) * lag_time_s, 0.0)
  v_entry = np.sqrt(np.maximum(v_seg_max, 0.0) ** 2 + 2.0 * a_dec * d_ahead)
  best = float(np.min(v_entry))
  return best if best < 95.0 else float("inf")


def _time_shift_frd_plan(
  plan_pkt: dict[str, Any],
  now_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
  """Continuously time-shift raw 10 Hz FRD Alpamayo plan from `capture_mono_s` to `now_s`."""
  try:
    capture_s = float(plan_pkt["capture_mono_s"])
    x_frd = np.asarray(plan_pkt["traj_x_frd"], dtype=np.float64)
    y_frd = np.asarray(plan_pkt["traj_y_frd"], dtype=np.float64)
    yaw_frd = np.asarray(plan_pkt["traj_yaw_frd"], dtype=np.float64)
  except (KeyError, TypeError, ValueError):
    return None

  age_s = now_s - capture_s
  if age_s < -0.25 or age_s > MAX_PLAN_AGE_S:
    return None
  n = len(x_frd)
  if n < 20 or len(y_frd) != n or len(yaw_frd) != n:
    return None
  if not (np.isfinite(x_frd).all() and np.isfinite(y_frd).all() and np.isfinite(yaw_frd).all()):
    return None

  t_orig = np.arange(n + 1, dtype=np.float64) * ALPAMAYO_DT
  x_full = np.concatenate([[0.0], x_frd])
  y_full = np.concatenate([[0.0], y_frd])
  yaw_full = np.concatenate([[0.0], np.unwrap(yaw_frd)])

  dt_shift = float(np.clip(age_s, 0.0, t_orig[-1] - 1.0))
  x0 = float(np.interp(dt_shift, t_orig, x_full))
  y0 = float(np.interp(dt_shift, t_orig, y_full))
  yaw0 = float(np.interp(dt_shift, t_orig, yaw_full))

  dx = x_full - x0
  dy = y_full - y0
  c, s = math.cos(yaw0), math.sin(yaw0)
  x_rel_all = c * dx + s * dy
  y_rel_all = -s * dx + c * dy
  yaw_rel_all = yaw_full - yaw0

  t_rel_all = t_orig - dt_shift
  valid_horizon = float(t_rel_all[-1])
  t_grid = np.arange(0.0, valid_horizon + 1e-6, ALPAMAYO_DT, dtype=np.float64)
  if len(t_grid) < 8:
    return None

  x_rel = np.interp(t_grid, t_rel_all, x_rel_all)
  y_rel = np.interp(t_grid, t_rel_all, y_rel_all)
  yaw_rel = np.interp(t_grid, t_rel_all, yaw_rel_all)
  x_rel[0] = 0.0
  y_rel[0] = 0.0
  yaw_rel[0] = 0.0

  vx = np.gradient(x_rel, ALPAMAYO_DT)
  vy = np.gradient(y_rel, ALPAMAYO_DT)
  v_rel = np.where(vx < -0.5, 0.0, np.maximum(0.0, np.hypot(vx, vy)))
  a_rel = np.clip(np.gradient(v_rel, ALPAMAYO_DT), -6.5, 4.5)

  return x_rel, y_rel, v_rel, a_rel, yaw_rel, age_s


class AlpamayoChillSupervisor:
  """Pure VLA-physics 20 Hz supervisor pairing Normal/Chill (`acc`) with Alpamayo 2 Edge."""

  def __init__(self, limits: ES350Limits | None = None, dt: float = 0.05):
    self.limits = limits or ES350Limits()
    self.dt = float(dt)

    # Cached settings (polled at 1 Hz)
    self._last_poll_s = -10.0
    self._auth_mode = AUTH_OFF
    self._long_mode = LONG_MODE_CHILL
    self._always_confirm_go = False
    self._nav_turn_lat_enabled = True

    # Nav-turn lateral handoff smoothing & ES 350 wheel-angle continuity
    self._nav_lat_alpha = 0.0
    self._prev_es350_steer_deg = 0.0

    # Continuous VLA speed-hold state (zero scenario regexes!)
    self._smoothed_ceiling_mps: float | None = None
    self._vla_speed_hold = False
    self._vla_release_timer = 0.0

    # Geometric lane-departure persistence
    self._lat_dep_timer = 0.0
    self._lat_dep_dir = "none"

    # Lead cut-out protection
    self._prev_lead_present = False
    self._cutout_timer = 0.0
    self._cutout_frame_id: int | None = None
    self._last_frame_id: int | None = None
    self._last_min_accel_3s = 0.0

    # EPS torque-saturation shedding
    self._torque_sat_timer = 0.0

    # Standstill stop-hold state (auto-goes on fresh clear green-light VLA launch;
    # ALWAYS holds on blocked lane, disconnect/stale, or when always_confirm_go is enabled!)
    self._forcing_stop_active = False
    self._forcing_stop_dist_m = 0.0
    self._confirm_to_go_holding = False
    self._stop_hold_requires_confirm = False
    self._stop_release_timer = 0.0
    self._driver_stop_override = False
    self._stop_confirm_timer = 0.0

    self._last_status_write_s = -10.0
    self.last_decision = SupervisorDecision()

  def reset(self) -> None:
    self._smoothed_ceiling_mps = None
    self._vla_speed_hold = False
    self._vla_release_timer = 0.0
    self._lat_dep_timer = 0.0
    self._lat_dep_dir = "none"
    self._cutout_timer = 0.0
    self._cutout_frame_id = None
    self._torque_sat_timer = 0.0
    self._forcing_stop_active = False
    self._forcing_stop_dist_m = 0.0
    self._confirm_to_go_holding = False
    self._stop_hold_requires_confirm = False
    self._stop_release_timer = 0.0
    self._driver_stop_override = False
    self._stop_confirm_timer = 0.0
    self._nav_lat_alpha = 0.0
    self._prev_es350_steer_deg = 0.0

  def _poll_settings(
    self,
    now_s: float,
    *,
    override_auth_mode: int | None = None,
    override_long_mode: int | None = None,
    override_confirm_go: bool | None = None,
    override_nav_turn_lat: bool | None = None,
  ) -> None:
    if override_auth_mode is not None:
      self._auth_mode = int(override_auth_mode)
    if override_long_mode is not None:
      self._long_mode = int(override_long_mode)
    if override_confirm_go is not None:
      self._always_confirm_go = bool(override_confirm_go)
    if override_nav_turn_lat is not None:
      self._nav_turn_lat_enabled = bool(override_nav_turn_lat)
    if (
      override_auth_mode is not None
      and override_long_mode is not None
      and override_confirm_go is not None
      and override_nav_turn_lat is not None
    ):
      return
    if now_s - self._last_poll_s >= 1.0:
      self._last_poll_s = now_s
      if override_auth_mode is None:
        self._auth_mode = store.get_alpamayo_mode()
      if override_long_mode is None:
        self._long_mode = store.get_alpamayo_long_mode()
      if override_confirm_go is None:
        self._always_confirm_go = store.get_alpamayo_confirm_go()
      if override_nav_turn_lat is None:
        self._nav_turn_lat_enabled = store.get_alpamayo_nav_turn_lat()

  def _update_torque_shedding(self, lat_active: bool, steering_pressed: bool, eps_torque: float) -> float:
    if lat_active and not steering_pressed and abs(eps_torque) >= self.limits.torque_shed_eps_thresh:
      self._torque_sat_timer = min(self._torque_sat_timer + self.dt, 2.0)
    else:
      self._torque_sat_timer = max(self._torque_sat_timer - self.dt * 2.0, 0.0)

    if self._torque_sat_timer >= self.limits.torque_shed_delay_s:
      excess = min((self._torque_sat_timer - self.limits.torque_shed_delay_s) / 0.6, 1.0)
      return 0.92 - 0.14 * excess
    return 1.0

  def _recommend_lane_change(
    self,
    direction: str,
    left_bsm: bool,
    right_bsm: bool,
    lane_width_left: float,
    lane_width_right: float,
  ) -> str:
    """Purely advisory BSM-gated lane-change recommendation (NEVER auto-steers out of lane)."""
    if direction == "left":
      if left_bsm or (lane_width_left > 0.0 and lane_width_left < 2.2):
        return "left_bsm_wait"
      return "left_clear"
    if direction == "right":
      if right_bsm or (lane_width_right > 0.0 and lane_width_right < 2.2):
        return "right_bsm_wait"
      return "right_clear"
    return "none"

  def update(
    self,
    *,
    now_s: float,
    v_ego: float,
    v_cruise: float,
    enabled: bool,
    long_active: bool,
    lat_active: bool = True,
    standstill: bool = False,
    gas_pressed: bool = False,
    accel_pressed: bool = False,
    steering_pressed: bool = False,
    left_blinker: bool = False,
    right_blinker: bool = False,
    left_bsm: bool = False,
    right_bsm: bool = False,
    lane_width_left: float = 3.5,
    lane_width_right: float = 3.5,
    eps_torque: float = 0.0,
    lead_present: bool = False,
    lead_d_rel: float = 999.0,
    slc_limit_mps: float | None = None,         # FrogPilot SLC target + offset when user enables SLC
    nav_text: str | None = None,                # Structured openpilot navInstruction text (NOT CoT!)
    steering_angle_deg: float | None = None,    # Live ES 350 steering wheel angle (for rate continuity)
    lta_angle_mode: bool = False,               # True only if Toyota LTA angle control (88 deg cap) is active
    model_v2_x: np.ndarray | None = None,
    model_v2_y: np.ndarray | None = None,
    model_v2_yaw: np.ndarray | None = None,
    plan_pkt: dict[str, Any] | None = None,
    read_store_plan: bool = True,
    override_auth_mode: int | None = None,
    override_long_mode: int | None = None,
    override_confirm_go: bool | None = None,
    override_nav_turn_lat: bool | None = None,
    write_status: bool = True,
  ) -> SupervisorDecision:
    """Evaluate 20 Hz rule-free VLA-physics decisions within user speed cap & ES 350 limits."""
    self._poll_settings(
      now_s,
      override_auth_mode=override_auth_mode,
      override_long_mode=override_long_mode,
      override_confirm_go=override_confirm_go,
      override_nav_turn_lat=override_nav_turn_lat,
    )

    # Hard upper speed cap is STRICTLY owned by the user (cruise set speed, or SLC w/wo offset if enabled)
    user_v_cap = max(0.0, float(v_cruise))
    if slc_limit_mps is not None and math.isfinite(slc_limit_mps) and slc_limit_mps > 0.0:
      user_v_cap = min(user_v_cap, float(slc_limit_mps))

    if not enabled:
      self.reset()
      self._prev_lead_present = lead_present
      dec = SupervisorDecision(active=False, apply_control=False, long_mode=self._long_mode, user_v_cap_mps=user_v_cap)
      self.last_decision = dec
      return dec

    # Driver always has instant override over stop holds AND VLA reduced-speed hold
    driver_override = bool(gas_pressed or accel_pressed)
    if driver_override:
      if self._forcing_stop_active or self._confirm_to_go_holding:
        self._driver_stop_override = True
      self._forcing_stop_active = False
      self._forcing_stop_dist_m = 0.0
      self._confirm_to_go_holding = False
      self._stop_hold_requires_confirm = False
      self._stop_release_timer = 0.0
      self._stop_confirm_timer = 0.0
      self._vla_speed_hold = False
      self._vla_release_timer = 0.0
      self._smoothed_ceiling_mps = user_v_cap

    # Local 20 Hz ES 350 turn envelope ALWAYS protects EPS hardware even if Alpamayo is off/stale
    local_ay = self.limits.constrained_lat_accel_mps2 if self._vla_speed_hold else self.limits.turn_entry_lat_accel_mps2
    local_turn_v = float("inf")
    if model_v2_x is not None and model_v2_y is not None and model_v2_yaw is not None:
      local_turn_v = compute_es350_turn_envelope(
        np.asarray(model_v2_x, dtype=np.float64),
        np.asarray(model_v2_y, dtype=np.float64),
        np.asarray(model_v2_yaw, dtype=np.float64),
        v_ego,
        self.limits,
        max_lat_accel=local_ay,
      )

    shed_mult = self._update_torque_shedding(lat_active, steering_pressed, eps_torque)
    torque_shed_active = shed_mult < 0.999

    if self._auth_mode == AUTH_OFF:
      self._prev_lead_present = lead_present
      dec = SupervisorDecision(
        active=False,
        apply_control=False,
        long_mode=self._long_mode,
        user_v_cap_mps=user_v_cap,
        turn_envelope_mps=local_turn_v,
        torque_shed_active=torque_shed_active,
      )
      self.last_decision = dec
      return dec

    apply_control = (self._auth_mode in (AUTH_LONG_ASSIST, AUTH_FULL_PLAN)) and long_active

    pkt = plan_pkt if plan_pkt is not None else (store.read_alpamayo_plan() if read_store_plan else None)
    shifted = _time_shift_frd_plan(pkt, now_s) if isinstance(pkt, dict) else None

    # --- CASE 1: Alpamayo missing or STALE (> 2.0s) ---
    if shifted is None:
      self._cutout_timer = max(0.0, self._cutout_timer - self.dt)
      self._lat_dep_timer = max(0.0, self._lat_dep_timer - self.dt)

      # CRITICAL SAFETY INVARIANT: Confirm-to-Go NEVER auto-releases on disconnect!
      if self._confirm_to_go_holding and not driver_override:
        v_ceil = 0.0
        f_stop = True
        f_dist = 0.0
      else:
        f_stop = False
        f_dist = 0.0
        # Graceful ramp back up toward user_v_cap (never snap-surge on disconnect!)
        if self._smoothed_ceiling_mps is not None and self._smoothed_ceiling_mps < user_v_cap:
          self._smoothed_ceiling_mps = min(user_v_cap, self._smoothed_ceiling_mps + self.limits.stale_ramp_up_mps2 * self.dt)
          v_ceil = self._smoothed_ceiling_mps
        else:
          v_ceil = user_v_cap

      if math.isfinite(local_turn_v):
        v_ceil = min(v_ceil, local_turn_v)
      if torque_shed_active:
        v_ceil = min(v_ceil, max(v_ego * shed_mult, 2.5))

      age_ms = ((now_s - float(pkt["capture_mono_s"])) * 1000.0) if isinstance(pkt, dict) and "capture_mono_s" in pkt else 0.0
      self._prev_lead_present = lead_present
      dec = SupervisorDecision(
        active=True,
        apply_control=apply_control,
        stale=True,
        long_mode=self._long_mode,
        user_v_cap_mps=user_v_cap,
        v_ceiling_mps=v_ceil if apply_control else float("inf"),
        turn_envelope_mps=local_turn_v,
        max_accel_cap=(0.7 if self._vla_speed_hold else None) if apply_control else None,
        forcing_stop=f_stop if apply_control else False,
        forcing_stop_length_m=f_dist,
        confirm_to_go_holding=self._confirm_to_go_holding,
        vla_speed_hold_active=self._vla_speed_hold,
        torque_shed_active=torque_shed_active,
        kinematics=VlaKinematics(label="ALPAMAYO STALE — HOLD" if self._confirm_to_go_holding else "ALPAMAYO STALE"),
        age_ms=age_ms,
      )
      self.last_decision = dec
      self._maybe_write_status(now_s, dec, write_status)
      return dec

    # --- CASE 2: Fresh Alpamayo VLA trajectory ---
    x_rel, y_rel, v_rel, a_rel, yaw_rel, age_s = shifted
    frame_id = int(pkt.get("frame_id", -1))
    cot_text = str(pkt.get("cot_text", "") or "")  # HUD-only pass-through!
    eff_nav_text = nav_text if nav_text is not None else str(pkt.get("nav_text", "") or "")
    pkt_should_stop = bool(pkt.get("should_stop", False))
    nts_lat_div = float(pkt.get("nts_lat_div_3s_m", 0.0) or 0.0)

    # Structured openpilot navInstruction check (distinguishes intentional nav turns from blocked-lane shifts!)
    nav_intent_on, nav_turn_dir = parse_nav_turn_intent(eff_nav_text)
    nav_turn_active = bool(nav_intent_on and v_ego <= self.limits.nav_turn_max_speed_mps)

    kin = analyze_vla_kinematics(
      x_rel, y_rel, v_rel, a_rel,
      v_ego=v_ego,
      pkt_should_stop=pkt_should_stop,
      # During an intentional navigated turn, lateral divergence from the straight lane-keeper
      # is expected turn geometry, NOT a blocked-lane emergency!
      nts_lat_div_3s_m=0.0 if nav_turn_active else nts_lat_div,
      limits=self.limits,
    )

    # Smooth lateral handoff blend alpha [0..1] + ES 350 angle/rate/lat-accel clamp during nav turns
    if nav_turn_active and self._nav_turn_lat_enabled and lat_active and not steering_pressed:
      self._nav_lat_alpha = min(1.0, self._nav_lat_alpha + self.dt / max(self.limits.nav_turn_ramp_in_s, 0.05))
    else:
      self._nav_lat_alpha = max(0.0, self._nav_lat_alpha - self.dt / max(self.limits.nav_turn_ramp_out_s, 0.05))

    prev_sw = float(steering_angle_deg) if steering_angle_deg is not None else self._prev_es350_steer_deg
    ay_clamp_lim = self.limits.max_lat_accel_mps2 - (self.limits.max_lat_accel_mps2 - self.limits.constrained_lat_accel_mps2) * kin.restraint_level
    es350_clamp = clamp_trajectory_to_es350_limits(
      x_rel, y_rel, yaw_rel, v_ego, self.limits,
      max_lat_accel=ay_clamp_lim,
      lta_angle_mode=lta_angle_mode,
      prev_steer_deg=prev_sw,
    )
    self._prev_es350_steer_deg = float(es350_clamp.steer_deg_safe[0]) if len(es350_clamp.steer_deg_safe) > 0 else 0.0
    nav_desired_curv = es350_clamp.desired_curv_now if (self._nav_lat_alpha > 0.01 and apply_control) else None

    # Geometric lane-departure persistence (rejects 1-frame flicker; clears once driver signals & moves)
    if kin.lat_departure_dir != "none":
      self._lat_dep_timer = min(self._lat_dep_timer + self.dt, 2.0)
      self._lat_dep_dir = kin.lat_departure_dir
    else:
      if (left_blinker or right_blinker) and frame_id != self._last_frame_id:
        self._lat_dep_timer = 0.0
      else:
        self._lat_dep_timer = max(0.0, self._lat_dep_timer - self.dt * 1.5)
      if self._lat_dep_timer <= 0.0:
        self._lat_dep_dir = "none"
    lat_departure_active = self._lat_dep_timer >= self.limits.lat_departure_persist_s

    # Lead cut-out guard (pure sensor physics: lead disappears during active restraint/braking)
    lead_vanished = self._prev_lead_present and not lead_present
    if lead_vanished and (self._vla_speed_hold or self._last_min_accel_3s <= -0.55 or lat_departure_active) and v_ego > 3.0:
      self._cutout_timer = self.limits.cutout_hold_s
      self._cutout_frame_id = frame_id
    elif self._cutout_timer > 0.0:
      self._cutout_timer = max(0.0, self._cutout_timer - self.dt)
      if frame_id != self._cutout_frame_id and not kin.vla_decelerating and not lat_departure_active:
        self._cutout_timer = 0.0
    cutout_active = self._cutout_timer > 0.0

    # Adaptive look-ahead deceleration derived continuously from VLA's own braking urgency
    a_comfort = float(np.clip(max(self.limits.min_comfort_decel_mps2, -kin.min_accel_3s * 1.15),
                              self.limits.min_comfort_decel_mps2,
                              self.limits.max_comfort_decel_mps2))
    if kin.vla_stopping or lat_departure_active:
      a_comfort = max(a_comfort, 2.5)

    # Continuous ES 350 speed-planning lateral budget (reserves +0.50 m/s^2 steering headroom under 1.55 m/s^2 clamp)
    ay_budget = self.limits.turn_entry_lat_accel_mps2 - (self.limits.turn_entry_lat_accel_mps2 - self.limits.constrained_lat_accel_mps2) * kin.restraint_level
    alp_turn_v = compute_es350_turn_envelope(
      x_rel, y_rel, yaw_rel, v_ego, self.limits,
      max_lat_accel=ay_budget,
      comfort_decel=a_comfort,
    )
    turn_envelope_v = min(alp_turn_v, local_turn_v)

    # --- Pure VLA Speed Envelope (zero hardcoded scenario speeds!) ---
    start_k = min(4, len(v_rel) - 1)
    v_fut = v_rel[start_k:]
    a_fut = a_rel[start_k:]
    lag_s = 0.45 if (kin.vla_stopping or lat_departure_active) else 0.65
    d_fut = np.maximum(x_rel[start_k:] - max(v_ego, 0.0) * lag_s, 0.0)

    raw_vla_ceiling = float("inf")
    if kin.vla_decelerating or lat_departure_active:
      slow_mask = (v_fut < v_ego - 0.25) | (a_fut <= -0.35)
      if np.any(slow_mask):
        v_look = np.sqrt(np.maximum(v_fut[slow_mask], 0.0) ** 2 + 2.0 * a_comfort * d_fut[slow_mask])
      else:
        v_look = np.sqrt(np.maximum(v_fut, 0.0) ** 2 + 2.0 * a_comfort * d_fut)
      raw_vla_ceiling = float(np.min(v_look))

    # Latch VLA reduced-speed hold automatically whenever VLA pulls ceiling below user_v_cap
    # (generalizes to work zones, temporary speed limits, rain, narrow lanes, etc. without regex!)
    if raw_vla_ceiling < user_v_cap - 1.0 and (kin.vla_decelerating or lat_departure_active):
      self._vla_speed_hold = True
      self._vla_release_timer = 0.0
    elif self._vla_speed_hold:
      if kin.vla_accelerating and not lat_departure_active:
        self._vla_release_timer += self.dt
        if self._vla_release_timer >= self.limits.release_confirm_s:
          self._vla_speed_hold = False
          self._vla_release_timer = 0.0
      else:
        self._vla_release_timer = 0.0

    # While in VLA reduced-speed hold (VLA slowed us down & is NOT yet accelerating back up),
    # honor Alpamayo's own chosen driving speed instead of surging back to user_v_cap!
    if self._vla_speed_hold:
      raw_vla_ceiling = min(raw_vla_ceiling, kin.v_horizon_target_mps)

    # User's hard upper cap ALWAYS wins at the top; VLA & ES 350 EPS envelope only cap downward
    target_ceiling = min(user_v_cap, raw_vla_ceiling, turn_envelope_v)
    if cutout_active:
      target_ceiling = min(target_ceiling, v_ego)
    if torque_shed_active:
      target_ceiling = min(target_ceiling, max(v_ego * shed_mult, 2.5))

    # Asymmetric smoothing: immediate drop on slowdown, smooth recovery when road clears
    if self._smoothed_ceiling_mps is None:
      self._smoothed_ceiling_mps = target_ceiling
    elif target_ceiling < self._smoothed_ceiling_mps:
      self._smoothed_ceiling_mps = target_ceiling
    else:
      ramp_rate = self.limits.ceiling_ramp_up_mps2 if (self._vla_speed_hold or lat_departure_active) else 1.8
      self._smoothed_ceiling_mps = min(target_ceiling, self._smoothed_ceiling_mps + ramp_rate * self.dt)

    v_ceiling = max(0.0, min(user_v_cap, self._smoothed_ceiling_mps))

    # --- Non-Lead Semantic Stop & Confirm-to-Go (`forcingStop` + `holding_stop`) ---
    # Purely from VLA trajectory reaching standstill without a closer radar lead car!
    lead_closer_than_stop = lead_present and (kin.stop_dist_m is None or lead_d_rel < kin.stop_dist_m + 3.0)
    needs_semantic_stop = kin.vla_stopping and (lat_departure_active or not lead_closer_than_stop)

    if self._driver_stop_override:
      if not standstill and not needs_semantic_stop:
        self._driver_stop_override = False
    else:
      if self._confirm_to_go_holding:
        # Update whether confirmation is mandatory (blocked lane or user enabled Always Confirm)
        if lat_departure_active or self._always_confirm_go:
          self._stop_hold_requires_confirm = True
        # Auto-Go on Green: when fresh VLA clearly accelerates straight forward (>= 0.45s),
        # smoothly release red-light standstill hold automatically without requiring a tap!
        can_auto_release = (
          not self._stop_hold_requires_confirm
          and not needs_semantic_stop
          and not lat_departure_active
          and kin.vla_accelerating
        )
        if can_auto_release:
          self._stop_release_timer += self.dt
          if self._stop_release_timer >= 0.45:
            self._confirm_to_go_holding = False
            self._forcing_stop_active = False
            self._forcing_stop_dist_m = 0.0
            self._stop_release_timer = 0.0
            self._vla_speed_hold = False
          else:
            self._forcing_stop_active = True
            self._forcing_stop_dist_m = 0.0
        else:
          self._stop_release_timer = 0.0
          self._forcing_stop_active = True
          self._forcing_stop_dist_m = 0.0
      elif needs_semantic_stop:
        # Instant trigger for urgent braking / blocked-lane stop; 0.25s filter for gentle stops
        confirm_thresh = 0.0 if (lat_departure_active or kin.min_accel_3s <= -1.8) else 0.25
        self._stop_confirm_timer += self.dt
        if self._stop_confirm_timer >= confirm_thresh:
          was_active = self._forcing_stop_active
          self._forcing_stop_active = True
          standoff_m = 2.0 if lat_departure_active else 1.2
          target_stop_d = max(0.0, kin.stop_dist_m - standoff_m) if kin.stop_dist_m is not None else None
          if not was_active:
            self._forcing_stop_dist_m = target_stop_d if target_stop_d is not None else max(0.0, v_ego * 3.0)
          else:
            self._forcing_stop_dist_m = max(0.0, self._forcing_stop_dist_m - max(v_ego, 0.0) * self.dt)
            if target_stop_d is not None:
              self._forcing_stop_dist_m = min(self._forcing_stop_dist_m, target_stop_d)
          if self._forcing_stop_dist_m <= 1.2 and v_ego < 1.8:
            self._forcing_stop_dist_m = 0.0
          if standstill:
            self._confirm_to_go_holding = True
            self._stop_hold_requires_confirm = bool(self._always_confirm_go or lat_departure_active)
            self._stop_release_timer = 0.0
            self._forcing_stop_dist_m = 0.0
      else:
        self._stop_confirm_timer = 0.0
        if not self._confirm_to_go_holding:
          self._forcing_stop_active = False
          self._forcing_stop_dist_m = 0.0

    # --- Continuous Braking Authority & V6 Smoothness (zero scenario branches!) ---
    speed_drop = max(0.0, v_ego - v_ceiling)
    min_accel_override: float | None = None
    if self._forcing_stop_active or (lat_departure_active and kin.vla_decelerating):
      min_accel_override = self.limits.accel_min_mps2
    elif kin.vla_decelerating or speed_drop > 0.8:
      req_decel = min(kin.min_accel_3s * 1.25, -1.2 - 0.22 * speed_drop)
      min_accel_override = float(np.clip(req_decel, self.limits.accel_min_mps2, -1.2))

    max_accel_cap: float | None = None
    if cutout_active:
      max_accel_cap = 0.0
    elif kin.vla_decelerating or self._vla_speed_hold or lat_departure_active:
      # Continuously track VLA's own acceleration restraint (+0.35 m/s^2 headroom, capped <= 1.15)
      max_accel_cap = float(np.clip(max(0.0, kin.max_accel_2s) + 0.35, 0.35, self.limits.v6_low_speed_max_accel_mps2))
    elif v_ego < 8.0:
      max_accel_cap = self.limits.v6_low_speed_max_accel_mps2

    # Continuous following-gap & jerk scaling proportional to VLA restraint level
    eff_restraint = max(kin.restraint_level, 0.65 if self._vla_speed_hold else 0.0)
    t_follow_offset = round(0.45 * eff_restraint, 3) if eff_restraint > 0.15 else (0.15 if (v_ego < 8.0 and lead_present) else 0.0)
    jerk_scale = round(1.0 + 0.30 * eff_restraint, 3) if eff_restraint > 0.15 else (1.20 if (v_ego < 8.0 and lead_present) else 1.0)

    # Pure geometric BSM-gated Lane-Change Recommendation (advisory ONLY!)
    lc_rec = self._recommend_lane_change(
      self._lat_dep_dir if lat_departure_active else "none",
      left_bsm, right_bsm, lane_width_left, lane_width_right,
    )

    # Mode B (CEM + Alpamayo) pure kinematic vote / veto
    cem_vote: bool | None = None
    if self._long_mode == LONG_MODE_CEM:
      if self._forcing_stop_active or lat_departure_active:
        cem_vote = True
      elif not kin.vla_decelerating and not self._vla_speed_hold and kin.min_accel_3s > -0.25:
        cem_vote = False  # Veto false comma-model phantom stops when VLA trajectory is clear!

    self._last_frame_id = frame_id
    self._last_min_accel_3s = kin.min_accel_3s
    self._prev_lead_present = lead_present

    eff_label = kin.label
    if self._confirm_to_go_holding:
      eff_label = "STOPPED — TAP GAS/RES TO GO" if self._stop_hold_requires_confirm else "STOPPED — WAITING FOR GREEN"
    elif cutout_active:
      eff_label = "CUT-OUT GUARD — HOLDING SPEED"
    elif nav_turn_active and not self._forcing_stop_active:
      if es350_clamp.assist_steer_needed:
        eff_label = f"NAV TURN {nav_turn_dir.upper()} — ASSIST STEER"
      else:
        eff_label = f"NAV TURN {nav_turn_dir.upper()} (ES350)"
    elif eff_label == "CLEAR" and self._vla_speed_hold:
      eff_label = "VLA SPEED HOLD"
    elif eff_label == "CLEAR" and turn_envelope_v < user_v_cap - 0.5:
      eff_label = "ES 350 TURN LIMIT"

    eff_kin = VlaKinematics(
      vla_decelerating=kin.vla_decelerating,
      vla_accelerating=kin.vla_accelerating,
      vla_stopping=kin.vla_stopping or self._forcing_stop_active,
      min_accel_3s=kin.min_accel_3s,
      max_accel_2s=kin.max_accel_2s,
      v_horizon_target_mps=kin.v_horizon_target_mps,
      stop_dist_m=kin.stop_dist_m,
      lat_div_3s_signed_m=nts_lat_div,
      lat_departure_dir=self._lat_dep_dir if lat_departure_active else "none",
      restraint_level=eff_restraint,
      label=eff_label,
    )

    dec = SupervisorDecision(
      active=True,
      apply_control=apply_control,
      stale=False,
      long_mode=self._long_mode,
      user_v_cap_mps=user_v_cap,
      v_ceiling_mps=v_ceiling if apply_control else float("inf"),
      turn_envelope_mps=turn_envelope_v,
      min_accel_override=min_accel_override if apply_control else None,
      max_accel_cap=max_accel_cap if apply_control else None,
      t_follow_offset_s=t_follow_offset if apply_control else 0.0,
      jerk_scale=jerk_scale if apply_control else 1.0,
      forcing_stop=self._forcing_stop_active if apply_control else False,
      forcing_stop_length_m=self._forcing_stop_dist_m if apply_control else 0.0,
      confirm_to_go_holding=self._confirm_to_go_holding,
      vla_speed_hold_active=self._vla_speed_hold,
      lane_change_recommendation=lc_rec,
      cutout_guard_active=cutout_active,
      torque_shed_active=torque_shed_active,
      cem_vote_experimental=cem_vote,
      nav_turn_active=nav_turn_active,
      nav_turn_dir=nav_turn_dir if nav_turn_active else "none",
      nav_lat_blend_alpha=self._nav_lat_alpha if apply_control else 0.0,
      nav_desired_curvature=nav_desired_curv,
      es350_steer_angle_deg=es350_clamp.clamped_peak_steer_deg,
      es350_raw_steer_angle_deg=es350_clamp.raw_peak_steer_deg,
      es350_steer_rate_deg_s=es350_clamp.clamped_peak_rate_deg_s,
      es350_assist_steer_needed=es350_clamp.assist_steer_needed,
      kinematics=eff_kin,
      age_ms=age_s * 1000.0,
      cot_text=cot_text,
    )
    self.last_decision = dec
    self._maybe_write_status(now_s, dec, write_status)
    return dec

  def _maybe_write_status(self, now_s: float, dec: SupervisorDecision, write_status: bool) -> None:
    if not write_status:
      return
    if now_s - self._last_status_write_s >= 0.4:
      self._last_status_write_s = now_s
      store.write_alpamayo_supervisor_status({
        "at": time.time(),
        **dec.to_status_dict(),
      })
