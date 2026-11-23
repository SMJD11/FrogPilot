"""Physics-accurate, latency-compensated trajectory fusion for Alpamayo 2 Edge -> FrogPilot.

Coordinate conventions (verified against `common/transformations/camera.py` & `latcontrol_torque.py`):
  - Alpamayo 2 Edge ego frame (FLU, right-handed):
      +X = forward, +Y = LEFT, +Z = UP, +yaw = LEFT (CCW from above)
  - Openpilot / FrogPilot `modelV2` device frame (FRD, right-handed):
      +X = forward, +Y = RIGHT, +Z = DOWN, +yaw = RIGHT (CW from above)
  - Exact conversion:
      x_op   =  x_alp
      y_op   = -y_alp
      z_op   = -z_alp
      yaw_op = -yaw_alp

Because Alpamayo 2 Edge (`L4` MLX + CoreML ANE) runs at ~1.4 Hz (~717 ms),
naive injection would lag turns by ~0.7 s. `time_shift_trajectory()` evaluates
the car's pose along Alpamayo's 6.4 s trajectory at `dt = now - capture_ts`,
re-anchors the remaining trajectory into the car's *current* pose via SE(2)
rigid transform, resamples cleanly onto openpilot's 33-point `T_IDXS`, and
blends smoothly into the local 20 Hz NTS model past `t = 4.5 s`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from openpilot.frogpilot.jetlink.alpamayo_supervisor import (
  ES350Limits,
  clamp_trajectory_to_es350_limits,
  parse_nav_turn_intent,
)
from openpilot.frogpilot.selfdrive.modeld.tinygrad.constants import ModelConstants, Plan

ALPAMAYO_DT = 0.1           # 10 Hz waypoints (64 steps = 6.4 s)
MAX_AGE_S = 2.0             # Instantly fall back to local NTS if older than 2.0 s
MAX_ABS_ACCEL = 6.5         # m/s^2 kinematic sanity cap
MAX_ABS_CURV = 0.25         # 1/m kinematic sanity cap (~4 m turning radius)
MAX_SPEED_MPS = 45.0        # ~100 mph sanity cap
BLEND_START_S = 4.2         # Smoothly fade into local NTS plan between 4.2 s and 5.8 s
BLEND_END_S = 5.8
STOP_SPEED_THRESH = 0.35    # m/s: planned speed below this counts as Alpamayo stop intent

MODE_OFF = 0
MODE_SHADOW = 1
MODE_LONG_ASSIST = 2
MODE_FULL_PLAN = 3

T_IDXS = np.asarray(ModelConstants.T_IDXS, dtype=np.float32)


@dataclass(frozen=True)
class AlpamayoPrediction:
  """One decoded trajectory & Chain-of-Thought packet from the Mac Alpamayo server."""
  frame_id: int
  capture_mono_s: float
  received_mono_s: float
  latency_ms: float
  preset: str
  traj_xyz_flu: np.ndarray     # (N, 3) float32, N=64, 10 Hz starting at t=0.1s (Alpamayo FLU)
  traj_yaw_flu: np.ndarray     # (N,) float32 radians (Alpamayo FLU, +left)
  cot_text: str
  should_stop: bool
  min_accel: float
  nav_text: str = ""


def flu_to_frd(xyz_flu: np.ndarray, yaw_flu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Convert Alpamayo FLU (+X fwd, +Y left, +Z up, +yaw left) to openpilot FRD (+X fwd, +Y right, +Z down, +yaw right)."""
  xyz_frd = np.empty_like(xyz_flu, dtype=np.float32)
  xyz_frd[:, 0] = xyz_flu[:, 0]
  xyz_frd[:, 1] = -xyz_flu[:, 1]
  xyz_frd[:, 2] = -xyz_flu[:, 2]
  yaw_frd = -np.asarray(yaw_flu, dtype=np.float32)
  return xyz_frd, yaw_frd


def validate_prediction(pred: AlpamayoPrediction, now_s: float, max_age_s: float = MAX_AGE_S) -> str | None:
  """Return None if prediction is fresh, finite, and kinematically plausible; else rejection reason."""
  age_s = now_s - pred.capture_mono_s
  if age_s < -0.25 or age_s > max_age_s:
    return f"stale ({age_s:.2f}s)"
  xyz = np.asarray(pred.traj_xyz_flu, dtype=np.float32)
  yaw = np.asarray(pred.traj_yaw_flu, dtype=np.float32)
  if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] < 20 or yaw.shape != (xyz.shape[0],):
    return f"bad_shape ({xyz.shape}, {yaw.shape})"
  if not (np.isfinite(xyz).all() and np.isfinite(yaw).all()):
    return "non_finite"
  # Check forward progression & velocity sanity
  diffs = np.diff(np.vstack([np.zeros((1, 3), dtype=np.float32), xyz]), axis=0)
  step_speeds = np.linalg.norm(diffs[:, :2], axis=1) / ALPAMAYO_DT
  if float(np.max(step_speeds)) > MAX_SPEED_MPS:
    return f"speed_oob ({float(np.max(step_speeds)):.1f}m/s)"
  if float(np.min(xyz[:, 0])) < -1.5:
    return f"reverse_x ({float(np.min(xyz[:, 0])):.1f}m)"
  accels = np.diff(step_speeds) / ALPAMAYO_DT
  if len(accels) and float(np.max(np.abs(accels))) > MAX_ABS_ACCEL * 2.5:
    return f"accel_spike ({float(np.max(np.abs(accels))):.1f}m/s2)"
  return None


def time_shift_to_openpilot_plan(pred: AlpamayoPrediction, now_s: float, v_ego: float) -> dict[str, np.ndarray]:
  """Latency-compensate Alpamayo's 6.4s FLU trajectory and resample onto openpilot's 33-point FRD plan.

  Returns a dict with:
    - `plan`: (33, 15) float32 matching `Plan.POSITION/VELOCITY/ACCELERATION/T_FROM_CURRENT_EULER/ORIENTATION_RATE`
    - `valid_horizon_s`: scalar float, how many seconds of real Alpamayo horizon remain after time shift
    - `should_stop`: bool
    - `age_s`: float
  """
  xyz_frd, yaw_frd = flu_to_frd(pred.traj_xyz_flu, pred.traj_yaw_flu)
  n = xyz_frd.shape[0]
  # Prepend origin at t = 0.0 s (capture instant)
  t_orig = np.arange(n + 1, dtype=np.float32) * ALPAMAYO_DT
  xyz_full = np.vstack([np.zeros((1, 3), dtype=np.float32), xyz_frd])
  yaw_full = np.concatenate([np.zeros(1, dtype=np.float32), np.unwrap(yaw_frd)])

  dt_shift = float(np.clip(now_s - pred.capture_mono_s, 0.0, t_orig[-1] - 1.0))

  # Pose of ego at t = dt_shift in the capture frame
  x0 = float(np.interp(dt_shift, t_orig, xyz_full[:, 0]))
  y0 = float(np.interp(dt_shift, t_orig, xyz_full[:, 1]))
  z0 = float(np.interp(dt_shift, t_orig, xyz_full[:, 2]))
  yaw0 = float(np.interp(dt_shift, t_orig, yaw_full))

  # Rigid transform into the current pose at t = dt_shift (FRD: +yaw rotates +X toward +Y)
  dx = xyz_full[:, 0] - x0
  dy = xyz_full[:, 1] - y0
  dz = xyz_full[:, 2] - z0
  c, s = math.cos(yaw0), math.sin(yaw0)
  x_rel = c * dx + s * dy
  y_rel = -s * dx + c * dy
  z_rel = dz
  yaw_rel = yaw_full - yaw0

  # Time coordinates relative to now
  t_rel = t_orig - dt_shift
  valid_horizon_s = float(t_rel[-1])

  # Derivatives on the uniform 10 Hz grid before resampling to quadratic T_IDXS
  vx_10 = np.gradient(x_rel, ALPAMAYO_DT)
  vy_10 = np.gradient(y_rel, ALPAMAYO_DT)
  vz_10 = np.gradient(z_rel, ALPAMAYO_DT)
  ax_10 = np.clip(np.gradient(vx_10, ALPAMAYO_DT), -MAX_ABS_ACCEL, MAX_ABS_ACCEL)
  ay_10 = np.clip(np.gradient(vy_10, ALPAMAYO_DT), -MAX_ABS_ACCEL, MAX_ABS_ACCEL)
  az_10 = np.clip(np.gradient(vz_10, ALPAMAYO_DT), -MAX_ABS_ACCEL, MAX_ABS_ACCEL)
  wz_10 = np.gradient(yaw_rel, ALPAMAYO_DT)

  # Clamp curvature sanity on yaw rate
  speed_10 = np.maximum(np.hypot(vx_10, vy_10), 1.0)
  wz_10 = np.clip(wz_10, -MAX_ABS_CURV * speed_10, MAX_ABS_CURV * speed_10)

  # Sample onto openpilot's 33-point T_IDXS (clamp beyond valid_horizon_s; caller blends with NTS)
  t_q = np.clip(T_IDXS, 0.0, valid_horizon_s)
  plan = np.zeros((ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH), dtype=np.float32)
  plan[:, 0] = np.interp(t_q, t_rel, x_rel)
  plan[:, 1] = np.interp(t_q, t_rel, y_rel)
  plan[:, 2] = np.interp(t_q, t_rel, z_rel)
  plan[:, 3] = np.interp(t_q, t_rel, vx_10)
  plan[:, 4] = np.interp(t_q, t_rel, vy_10)
  plan[:, 5] = np.interp(t_q, t_rel, vz_10)
  plan[:, 6] = np.interp(t_q, t_rel, ax_10)
  plan[:, 7] = np.interp(t_q, t_rel, ay_10)
  plan[:, 8] = np.interp(t_q, t_rel, az_10)
  # Euler orientation: roll=0, pitch=0, yaw=yaw_rel
  plan[:, 11] = np.interp(t_q, t_rel, yaw_rel)
  plan[:, 14] = np.interp(t_q, t_rel, wz_10)

  # Anchor t=0 exactly at origin so openpilot's MPC never sees a position step
  plan[0, 0:3] = 0.0
  plan[0, 11] = 0.0
  if v_ego >= 0.0:
    # Gently tie t=0 forward velocity to measured v_ego if close, avoiding step impulses
    plan[0, 3] = 0.5 * plan[0, 3] + 0.5 * float(v_ego)

  v_1s = float(np.interp(1.0, T_IDXS, plan[:, 3]))
  v_2s = float(np.interp(2.0, T_IDXS, plan[:, 3]))
  should_stop = bool(pred.should_stop or (v_1s < STOP_SPEED_THRESH and v_2s < STOP_SPEED_THRESH))

  return {
    "plan": plan,
    "valid_horizon_s": valid_horizon_s,
    "should_stop": should_stop,
    "age_s": now_s - pred.capture_mono_s,
  }


def compute_divergence(nts_plan: np.ndarray, alp_plan: np.ndarray) -> dict[str, float]:
  """Compute Shadow Mode comparison metrics between local NTS and Alpamayo 2 Edge."""
  # Compare at t <= 1.0s and t <= 3.0s on T_IDXS
  m1 = T_IDXS <= 1.05
  m3 = T_IDXS <= 3.10
  d_xy = np.hypot(alp_plan[:, 0] - nts_plan[:, 0], alp_plan[:, 1] - nts_plan[:, 1])
  d_lat = np.abs(alp_plan[:, 1] - nts_plan[:, 1])
  lat_signed_3s = float(np.interp(3.0, T_IDXS, alp_plan[:, 1] - nts_plan[:, 1]))
  v_nts_1s = float(np.interp(1.0, T_IDXS, nts_plan[:, 3]))
  v_alp_1s = float(np.interp(1.0, T_IDXS, alp_plan[:, 3]))
  return {
    "ade_1s_m": round(float(np.mean(d_xy[m1])), 3),
    "ade_3s_m": round(float(np.mean(d_xy[m3])), 3),
    "lat_3s_m": round(float(np.mean(d_lat[m3])), 3),
    "lat_div_3s_signed_m": round(lat_signed_3s, 3),
    "speed_diff_1s_mps": round(v_alp_1s - v_nts_1s, 2),
  }


def fuse_model_output(
  nts_output: dict[str, np.ndarray],
  pred: AlpamayoPrediction | None,
  mode: int,
  now_s: float,
  v_ego: float,
  *,
  nav_turn_lateral_enabled: bool = True,
  nav_lat_alpha: float = 1.0,
  prev_steer_deg: float = 0.0,
  lta_angle_mode: bool = False,
  limits: ES350Limits | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Fuse Alpamayo prediction into NTS/Cheddar `model_output` according to `mode`.

  - In `MODE_LONG_ASSIST`:
      * Straight / highway / normal lanes: local 20 Hz comma steering is 100% untouched.
      * Active navigated turns (`parse_nav_turn_intent(pred.nav_text)` and `v_ego <= 13.5 m/s`):
        blends lateral path & curvature smoothly to Alpamayo's ES 350-clamped trajectory
        (strictly enforcing <= 220 deg LKA / <= 88 deg LTA wheel angle, <= 76 deg/s rate, <= 1.55 m/s^2).
  - In `MODE_FULL_PLAN`:
      * Full trajectory fusion with ES 350 steering angle/rate/lat-accel clamping always active.
  """
  if mode == MODE_OFF or pred is None:
    return nts_output, {"active": False, "reason": "off" if mode == MODE_OFF else "no_prediction"}

  reason = validate_prediction(pred, now_s)
  if reason is not None:
    return nts_output, {
      "active": False,
      "reason": reason,
      "age_ms": round((now_s - pred.capture_mono_s) * 1000.0, 1),
      "latency_ms": round(pred.latency_ms, 1),
      "preset": pred.preset,
      "should_stop": pred.should_stop,
      "cot_text": pred.cot_text,
    }

  if "plan" not in nts_output:
    return nts_output, {"active": False, "reason": "no_nts_plan"}

  lim = limits or ES350Limits()
  shifted = time_shift_to_openpilot_plan(pred, now_s, v_ego)
  alp_plan = shifted["plan"]
  nts_plan = nts_output["plan"][0]
  metrics = compute_divergence(nts_plan, alp_plan)

  nav_intent_on, nav_dir = parse_nav_turn_intent(pred.nav_text)
  nav_turn_active = bool(nav_intent_on and v_ego <= lim.nav_turn_max_speed_mps)

  # Clamp Alpamayo's FRD path to 2019 Lexus ES 350 EPS angle/rate/lat-accel limits on 10 Hz grid
  t_10hz = np.arange(0.0, min(shifted["valid_horizon_s"], 6.4) + 1e-6, ALPAMAYO_DT, dtype=np.float64)
  if len(t_10hz) < 4:
    t_10hz = np.arange(0.0, 1.0, ALPAMAYO_DT, dtype=np.float64)
  x_10 = np.interp(t_10hz, T_IDXS, alp_plan[:, 0])
  y_10 = np.interp(t_10hz, T_IDXS, alp_plan[:, 1])
  yaw_10 = np.interp(t_10hz, T_IDXS, alp_plan[:, 11])
  es350_clamp = clamp_trajectory_to_es350_limits(
    x_10, y_10, yaw_10, v_ego, lim,
    lta_angle_mode=lta_angle_mode,
    prev_steer_deg=prev_steer_deg,
  )

  # Resample ES 350-clamped lateral geometry back onto openpilot's 33-point T_IDXS
  t_q = np.clip(T_IDXS, 0.0, float(t_10hz[-1]))
  alp_plan_safe = alp_plan.copy()
  alp_plan_safe[:, 0] = np.interp(t_q, t_10hz, es350_clamp.x_safe).astype(np.float32)
  alp_plan_safe[:, 1] = np.interp(t_q, t_10hz, es350_clamp.y_safe).astype(np.float32)
  alp_plan_safe[:, 11] = np.interp(t_q, t_10hz, es350_clamp.yaw_safe).astype(np.float32)
  wz_safe_10 = np.gradient(es350_clamp.yaw_safe, ALPAMAYO_DT)
  alp_plan_safe[:, 14] = np.interp(t_q, t_10hz, wz_safe_10).astype(np.float32)
  alp_plan_safe[0, 0:3] = 0.0
  alp_plan_safe[0, 11] = 0.0

  lat_handoff_w = float(np.clip(nav_lat_alpha, 0.0, 1.0)) if (nav_turn_active and nav_turn_lateral_enabled) else 0.0

  telemetry: dict[str, Any] = {
    "active": mode in (MODE_LONG_ASSIST, MODE_FULL_PLAN),
    "shadow": mode == MODE_SHADOW,
    "mode": mode,
    "age_ms": round(shifted["age_s"] * 1000.0, 1),
    "latency_ms": round(pred.latency_ms, 1),
    "preset": pred.preset,
    "should_stop": shifted["should_stop"],
    "cot_text": pred.cot_text,
    "nav_text": pred.nav_text,
    "nav_turn_active": nav_turn_active,
    "nav_turn_dir": nav_dir if nav_turn_active else "none",
    "nav_lat_handoff_w": round(lat_handoff_w, 2),
    "es350_steer_angle_deg": round(es350_clamp.clamped_peak_steer_deg, 1),
    "es350_raw_steer_angle_deg": round(es350_clamp.raw_peak_steer_deg, 1),
    "es350_steer_rate_deg_s": round(es350_clamp.clamped_peak_rate_deg_s, 1),
    "es350_assist_steer_needed": es350_clamp.assist_steer_needed,
    **metrics,
  }

  if mode == MODE_SHADOW:
    # 100% pure NTS/Cheddar driving; Alpamayo only logs & displays telemetry/CoT
    return nts_output, telemetry

  # Smooth cosine blend weight w(t): 1.0 up to min(BLEND_START_S, horizon-1.2), 0.0 at horizon
  h_end = min(BLEND_END_S, max(2.0, shifted["valid_horizon_s"] - 0.1))
  h_start = min(BLEND_START_S, max(1.0, h_end - 1.2))
  u = np.clip((T_IDXS - h_start) / max(h_end - h_start, 0.1), 0.0, 1.0)
  w = (0.5 * (1.0 + np.cos(np.pi * u))).astype(np.float32)[:, None]  # (33, 1)

  fused = dict(nts_output)
  new_plan = nts_plan.copy()

  if mode == MODE_LONG_ASSIST:
    # Conservative longitudinal speed/decel ceiling
    blended_vx = w[:, 0] * np.minimum(nts_plan[:, 3], alp_plan[:, 3]) + (1.0 - w[:, 0]) * nts_plan[:, 3]
    blended_ax = w[:, 0] * np.minimum(nts_plan[:, 6], alp_plan[:, 6]) + (1.0 - w[:, 0]) * nts_plan[:, 6]
    new_plan[:, 3] = np.maximum(0.0, blended_vx)
    new_plan[:, 6] = np.clip(blended_ax, -MAX_ABS_ACCEL, MAX_ABS_ACCEL)
    dt_steps = np.diff(T_IDXS)
    x_int = np.zeros_like(new_plan[:, 0])
    x_int[1:] = np.cumsum(0.5 * (new_plan[:-1, 3] + new_plan[1:, 3]) * dt_steps)
    new_plan[:, 0] = np.minimum(nts_plan[:, 0], x_int)

    # Lateral: 100% untouched on straight/normal driving; ES 350-clamped handoff ONLY during active nav turns!
    if lat_handoff_w > 0.01:
      wl = (w[:, 0] * lat_handoff_w).astype(np.float32)
      new_plan[:, 1] = wl * alp_plan_safe[:, 1] + (1.0 - wl) * nts_plan[:, 1]
      new_plan[:, 11] = wl * alp_plan_safe[:, 11] + (1.0 - wl) * nts_plan[:, 11]
      new_plan[:, 14] = wl * alp_plan_safe[:, 14] + (1.0 - wl) * nts_plan[:, 14]

    if "action" in fused:
      act = fused["action"].copy()
      act[0, 1] = min(float(act[0, 1]), float(new_plan[1, 6]))
      if lat_handoff_w > 0.01:
        # In tinygrad_modeld: desired_curvature = action[0, 0] / max(2.5, v_ego)^2
        v_sq = max(2.5, float(v_ego)) ** 2
        es350_lat_accel_cmd = float(es350_clamp.desired_curv_now) * v_sq
        act[0, 0] = (1.0 - lat_handoff_w) * float(act[0, 0]) + lat_handoff_w * es350_lat_accel_cmd
      fused["action"] = act
    if lat_handoff_w > 0.01 and "desired_curvature" in fused:
      dc = fused["desired_curvature"].copy()
      dc[0, 0] = (1.0 - lat_handoff_w) * float(dc[0, 0]) + lat_handoff_w * float(es350_clamp.desired_curv_now)
      fused["desired_curvature"] = dc
  elif mode == MODE_FULL_PLAN:
    # Full trajectory fusion using ES 350-clamped lateral geometry (never exceeds EPS angle/rate limits)
    new_plan = w * alp_plan_safe + (1.0 - w) * nts_plan
    if not np.isfinite(new_plan).all():
      return nts_output, {**telemetry, "active": False, "reason": "fused_non_finite"}
    fused.pop("action", None)
    if "desired_curvature" in fused:
      dc = fused["desired_curvature"].copy()
      dc[0, 0] = float(es350_clamp.desired_curv_now)
      fused["desired_curvature"] = dc

  fused["plan"] = new_plan[np.newaxis, :, :]
  return fused, telemetry
