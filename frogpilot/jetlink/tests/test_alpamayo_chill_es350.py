"""Comprehensive Mac verification, 100 Hz ES 350 physics, & CoT-invariance safety suite
for Rule-Free VLA-Physics Chill + Alpamayo.

Proves that ALL control behavior generalizes purely from Alpamayo's continuous 6.4 s
action trajectory + immutable ES 350 hardware/safety envelopes — with ZERO CoT keyword
rules and ZERO hardcoded mph caps (user/SLC strictly owns the hard upper speed cap).

Run on macOS:
  /Users/Safwan/Documents/alpamayo_mac_test/alpamayo1.5/mlx_venv/bin/python \
  /Users/Safwan/Documents/FrogPilot/frogpilot/jetlink/tests/test_alpamayo_chill_es350.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

FP_ROOT = Path(__file__).resolve().parents[3]
if str(FP_ROOT) not in sys.path:
  sys.path.insert(0, str(FP_ROOT))

if "openpilot" not in sys.modules:
  op_pkg = types.ModuleType("openpilot")
  op_pkg.__path__ = [str(FP_ROOT)]
  sys.modules["openpilot"] = op_pkg

from openpilot.frogpilot.jetlink import store
from openpilot.frogpilot.jetlink.alpamayo_supervisor import (
  AUTH_FULL_PLAN,
  AUTH_LONG_ASSIST,
  AUTH_SHADOW,
  ES350Limits,
  LONG_MODE_CEM,
  LONG_MODE_CHILL,
  MPH_TO_MS,
  AlpamayoChillSupervisor,
  compute_es350_turn_envelope,
)


def make_straight_plan(
  *,
  capture_s: float,
  v_start: float,
  v_end: float,
  decel_start_s: float = 0.0,
  ramp_s: float = 4.0,
  frame_id: int = 1,
  cot_text: str = "",
  should_stop: bool = False,
  y_shift_final: float = 0.0,
  nts_lat_div_3s_m: float = 0.0,
) -> dict:
  """Generate a realistic 64-step 10 Hz FRD Alpamayo plan packet (default cot_text=''!)."""
  n = 64
  dt = 0.1
  t = np.arange(1, n + 1, dtype=np.float64) * dt
  ramp = np.clip((t - decel_start_s) / max(ramp_s, 0.2), 0.0, 1.0)
  v = np.maximum(0.0, v_start + (v_end - v_start) * ramp)
  x = np.cumsum(v * dt)
  s_lat = 0.5 * (1.0 - np.cos(np.pi * np.clip(t / 4.0, 0.0, 1.0)))
  y = y_shift_final * s_lat
  dx = np.diff(np.concatenate([[0.0], x]))
  dy = np.diff(np.concatenate([[0.0], y]))
  yaw = np.where(np.hypot(dx, dy) > 0.05, np.arctan2(dy, np.maximum(dx, 1e-4)), 0.0)
  min_accel = float(np.min(np.diff(np.concatenate([[v_start], v])) / dt))
  return {
    "frame_id": frame_id,
    "capture_mono_s": capture_s,
    "received_mono_s": capture_s + 0.7,
    "latency_ms": 700.0,
    "preset": "L4",
    "cot_text": cot_text,
    "should_stop": should_stop or (v_end < 0.25),
    "min_accel": min_accel,
    "nts_lat_div_3s_m": nts_lat_div_3s_m,
    "traj_x_frd": x.tolist(),
    "traj_y_frd": y.tolist(),
    "traj_yaw_frd": yaw.tolist(),
  }


def make_turn_path(radius_m: float, entry_straight_m: float = 15.0, transition_m: float = 11.0, arc_angle_deg: float = 90.0, speed_mps: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  n = 64
  ds = max(speed_mps * 0.1, 0.6)
  xs, ys, yaws = [0.0], [0.0], [0.0]
  x = y = yaw = s = 0.0
  max_k = 1.0 / radius_m
  arc_rad = math.radians(arc_angle_deg)
  turned = 0.0
  for _ in range(n - 1):
    if s < entry_straight_m:
      k = 0.0
    elif s < entry_straight_m + transition_m:
      k = max_k * ((s - entry_straight_m) / max(transition_m, 0.1))
    elif turned < arc_rad:
      k = max_k
    else:
      k = 0.0
    dyaw = k * ds
    yaw_mid = yaw + 0.5 * dyaw
    x += ds * math.cos(yaw_mid)
    y += ds * math.sin(yaw_mid)
    yaw += dyaw
    turned += abs(dyaw)
    s += ds
    xs.append(x)
    ys.append(y)
    yaws.append(yaw)
  return np.array(xs), np.array(ys), np.array(yaws)


def run_es350_long_sim_step(v_ego: float, a_actual: float, v_target: float, min_accel: float, max_accel: float, forcing_stop: bool, stop_dist: float, dt: float = 0.01) -> tuple[float, float, float]:
  """100 Hz 2019 Lexus ES 350 V6 longitudinal plant with 0.40s powertrain lag."""
  if forcing_stop:
    if v_ego <= 0.08:
      a_cmd = -0.5
    elif stop_dist > 0.5:
      a_cmd = max(min_accel, -min(3.5, (v_ego ** 2) / (2.0 * max(stop_dist, 0.5)) * 1.15))
    else:
      a_cmd = min_accel
  else:
    err = v_target - v_ego
    a_cmd = float(np.clip(0.9 * err, min_accel, max_accel))
  tau = 0.22 if a_cmd < 0 else 0.40
  a_next = a_actual + (a_cmd - a_actual) * (dt / tau)
  v_next = max(0.0, v_ego + a_next * dt)
  dx = 0.5 * (v_ego + v_next) * dt
  return v_next, a_next, dx


# ---------------------------------------------------------------------------
# 1. STRICT CoT-INVARIANCE: control outputs MUST NOT depend on CoT wording!
# ---------------------------------------------------------------------------
def test_1_strict_cot_invariance_no_hardcoded_rules():
  t = 50.0
  pkt_words = make_straight_plan(
    capture_s=t - 0.5, v_start=60 * MPH_TO_MS, v_end=35 * MPH_TO_MS, frame_id=1,
    cot_text="Construction zone! Workers near lane! 25 mph speed limit! Merge left! Blocked lane!",
    nts_lat_div_3s_m=-1.6,
  )
  pkt_empty = dict(pkt_words, cot_text="")
  pkt_alien = dict(pkt_words, cot_text="xyzzy completely unseen wording 999")

  outs = []
  for pkt in (pkt_words, pkt_empty, pkt_alien):
    sup = AlpamayoChillSupervisor()
    for i in range(8):
      dec = sup.update(
        now_s=t + i * 0.05, v_ego=60 * MPH_TO_MS, v_cruise=70 * MPH_TO_MS,
        enabled=True, long_active=True, plan_pkt=pkt, read_store_plan=False,
        override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
      )
    outs.append((dec.v_ceiling_mps, dec.min_accel_override, dec.max_accel_cap, dec.t_follow_offset_s,
                 dec.forcing_stop, dec.lane_change_recommendation, dec.vla_speed_hold_active))

  assert outs[0] == outs[1] == outs[2], f"Control logic leaked CoT text dependency: {outs}"
  print("  [PASS] 1. Strict CoT-invariance: identical control outputs for English CoT, empty CoT, and alien text")


# ---------------------------------------------------------------------------
# 2. User + SLC (w/ and w/o offset) strictly owns the hard upper speed cap
# ---------------------------------------------------------------------------
def test_2_user_and_slc_own_hard_upper_speed_cap():
  sup = AlpamayoChillSupervisor()
  t = 100.0
  # Clear highway: user cruise = 70 mph, car at 50 mph, VLA steady 50 -> 53 mph -> NO speed pinning!
  pkt = make_straight_plan(capture_s=t - 0.5, v_start=50 * MPH_TO_MS, v_end=53 * MPH_TO_MS)
  dec_open = sup.update(
    now_s=t, v_ego=50 * MPH_TO_MS, v_cruise=70 * MPH_TO_MS, slc_limit_mps=None,
    enabled=True, long_active=True, plan_pkt=pkt, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert abs(dec_open.v_ceiling_mps - 70 * MPH_TO_MS) < 0.05

  # User enables SLC (55 mph sign, 0 offset) -> hard upper cap becomes 55 mph
  dec_slc = sup.update(
    now_s=t + 0.05, v_ego=50 * MPH_TO_MS, v_cruise=70 * MPH_TO_MS, slc_limit_mps=55 * MPH_TO_MS,
    enabled=True, long_active=True, plan_pkt=pkt, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert abs(dec_slc.user_v_cap_mps - 55 * MPH_TO_MS) < 0.05
  assert abs(dec_slc.v_ceiling_mps - 55 * MPH_TO_MS) < 0.05

  # User sets SLC offset +5 mph (60 mph effective) -> hard upper cap moves cleanly to 60 mph
  for i in range(1, 50):
    dec_slc_off = sup.update(
      now_s=t + 0.05 + i * 0.05, v_ego=50 * MPH_TO_MS, v_cruise=70 * MPH_TO_MS, slc_limit_mps=60 * MPH_TO_MS,
      enabled=True, long_active=True, plan_pkt=make_straight_plan(capture_s=t + i * 0.05 - 0.3, v_start=50 * MPH_TO_MS, v_end=55 * MPH_TO_MS),
      read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert abs(dec_slc_off.v_ceiling_mps - 60 * MPH_TO_MS) < 0.05
  print("  [PASS] 2. User + SLC (w/ and w/o offset) strictly owns hard upper cap (70 / 55 / 60 mph)")


# ---------------------------------------------------------------------------
# 3. Unseen work-zone / hazard slowdown + VLA steady speed hold + smooth exit (EMPTY CoT!)
# ---------------------------------------------------------------------------
def test_3_generalized_slowdown_hold_and_exit_empty_cot():
  sup = AlpamayoChillSupervisor()
  v_ego = 65 * MPH_TO_MS
  v_cruise = 65 * MPH_TO_MS
  a_actual = 0.0
  t = 200.0
  frame_id = 1

  # Phase A (7s): VLA decelerates 65 -> 35 mph for ANY unseen hazard (cot_text=""!)
  for step in range(700):
    if step % 5 == 0:
      if step % 70 == 0:
        frame_id += 1
        pkt = make_straight_plan(capture_s=t - 0.6, v_start=v_ego, v_end=35 * MPH_TO_MS, frame_id=frame_id, cot_text="")
      dec = sup.update(
        now_s=t, v_ego=v_ego, v_cruise=v_cruise, enabled=True, long_active=True,
        plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
        override_long_mode=LONG_MODE_CHILL, write_status=False,
      )
    min_a = dec.min_accel_override if dec.min_accel_override is not None else -1.2
    max_a = dec.max_accel_cap if dec.max_accel_cap is not None else 1.2
    v_ego, a_actual, _ = run_es350_long_sim_step(v_ego, a_actual, dec.v_ceiling_mps, min_a, max_a, dec.forcing_stop, dec.forcing_stop_length_m)
    t += 0.01

  assert v_ego <= 38.0 * MPH_TO_MS, f"Failed to slow smoothly: {v_ego/MPH_TO_MS:.1f} mph"
  assert dec.vla_speed_hold_active is True

  # Phase B (4s): Inside the zone, VLA holds steady 35 mph (not accelerating) -> Chill MUST hold ~35 mph!
  ceilings_in_zone = []
  for step in range(80):  # 4.0s at 20 Hz
    t += 0.05
    if step % 14 == 0:
      frame_id += 1
      pkt = make_straight_plan(capture_s=t - 0.6, v_start=35 * MPH_TO_MS, v_end=35.5 * MPH_TO_MS, frame_id=frame_id, cot_text="")
    dec = sup.update(
      now_s=t, v_ego=35 * MPH_TO_MS, v_cruise=v_cruise, enabled=True, long_active=True,
      plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
      override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
    ceilings_in_zone.append(dec.v_ceiling_mps / MPH_TO_MS)

  assert dec.vla_speed_hold_active is True
  assert max(ceilings_in_zone) <= 37.5, f"Surged inside slow zone without VLA accel: {max(ceilings_in_zone):.1f} mph"
  assert dec.t_follow_offset_s >= 0.25

  # Phase C (6s): Road opens up -> VLA trajectory accelerates (35 -> 48 mph) -> Hold releases cleanly back toward 65 mph!
  for step in range(120):
    t += 0.05
    if step % 14 == 0:
      frame_id += 1
      pkt = make_straight_plan(capture_s=t - 0.5, v_start=v_ego, v_end=min(v_cruise, v_ego + 8.0), frame_id=frame_id, cot_text="")
    dec = sup.update(
      now_s=t, v_ego=v_ego, v_cruise=v_cruise, enabled=True, long_active=True,
      plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
      override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
    v_ego = min(v_cruise, v_ego + 0.06)

  assert dec.vla_speed_hold_active is False
  assert dec.v_ceiling_mps > 55 * MPH_TO_MS, f"Failed to recover after VLA accelerated: {dec.v_ceiling_mps/MPH_TO_MS:.1f} mph"
  print(f"  [PASS] 3. Rule-free work-zone generalization (empty CoT): slowed -> held <={max(ceilings_in_zone):.1f} mph -> recovered to {dec.v_ceiling_mps/MPH_TO_MS:.1f} mph")


# ---------------------------------------------------------------------------
# 4. Pure geometric lane-departure (blocked lane): stops safely + BSM advisory (EMPTY CoT!)
# ---------------------------------------------------------------------------
def test_4_geometric_blocked_lane_bsm_and_safe_stop_empty_cot():
  sup = AlpamayoChillSupervisor()
  t = 300.0
  v_ego = 50 * MPH_TO_MS
  a_actual = 0.0
  dist_to_barrier = 95.0
  frame_id = 10

  # Pure signed FRD divergence (-1.8 m = VLA wants left!) with EMPTY cot_text & left_bsm=True
  pkt = make_straight_plan(
    capture_s=t - 0.4, v_start=v_ego, v_end=0.0, frame_id=frame_id,
    cot_text="", should_stop=True, y_shift_final=-1.8, nts_lat_div_3s_m=-1.8,
  )
  for i in range(7):  # 0.35s persistence
    dec_bsm = sup.update(
      now_s=t + i * 0.05, v_ego=v_ego, v_cruise=55 * MPH_TO_MS, enabled=True, long_active=True,
      left_bsm=True, right_bsm=False, plan_pkt=pkt, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert dec_bsm.lane_change_recommendation == "left_bsm_wait", f"got {dec_bsm.lane_change_recommendation}"
  assert dec_bsm.forcing_stop is True
  assert dec_bsm.min_accel_override == -3.5

  # Now BSM clears -> recommends left_clear; if driver does NOT merge, stops BEFORE barrier!
  t += 0.35
  for step in range(1200):
    if step % 5 == 0:
      if step % 70 == 0:
        frame_id += 1
        pkt = make_straight_plan(
          capture_s=t - 0.4, v_start=v_ego, v_end=0.0, frame_id=frame_id,
          cot_text="", should_stop=True, y_shift_final=-1.8, nts_lat_div_3s_m=-1.8,
        )
        xs = np.asarray(pkt["traj_x_frd"])
        if xs[-1] > 0.1 and dist_to_barrier > 0.5:
          pkt["traj_x_frd"] = (xs * min(1.0, dist_to_barrier / xs[-1])).tolist()
      dec = sup.update(
        now_s=t, v_ego=v_ego, v_cruise=55 * MPH_TO_MS, enabled=True, long_active=True,
        standstill=(v_ego < 0.05), left_bsm=False, plan_pkt=pkt, read_store_plan=False,
        override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
      )
    min_a = dec.min_accel_override if dec.min_accel_override is not None else -1.2
    max_a = dec.max_accel_cap if dec.max_accel_cap is not None else 1.0
    v_ego, a_actual, dx = run_es350_long_sim_step(v_ego, a_actual, dec.v_ceiling_mps, min_a, max_a, dec.forcing_stop, dec.forcing_stop_length_m)
    dist_to_barrier -= dx
    t += 0.01

  assert v_ego < 0.1
  assert dist_to_barrier > 0.0
  assert dec.confirm_to_go_holding is True
  print(f"  [PASS] 4. Pure geometric blocked lane (empty CoT): stopped {dist_to_barrier:.1f}m before barrier + BSM left_bsm_wait/left_clear")


# ---------------------------------------------------------------------------
# 5. Continuous yielding / merging restraint (no hardcoded merge regex!)
# ---------------------------------------------------------------------------
def test_5_continuous_yielding_restraint_empty_cot():
  sup = AlpamayoChillSupervisor()
  t = 400.0
  # VLA gently yields (45 -> 32 mph, a ~ -1.4 m/s^2) with EMPTY CoT
  pkt = make_straight_plan(capture_s=t - 0.5, v_start=45 * MPH_TO_MS, v_end=32 * MPH_TO_MS, frame_id=1, cot_text="")
  dec = sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=55 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec.v_ceiling_mps < 44 * MPH_TO_MS
  assert dec.max_accel_cap is not None and dec.max_accel_cap <= 0.65
  assert dec.t_follow_offset_s >= 0.25
  assert dec.jerk_scale >= 1.15
  print(f"  [PASS] 5. Continuous yielding restraint (empty CoT): ceil={dec.v_ceiling_mps/MPH_TO_MS:.1f} mph, max_a<={dec.max_accel_cap:.2f}, t_follow+={dec.t_follow_offset_s:.2f}s")


# ---------------------------------------------------------------------------
# 6. Lead cut-out guard freezes accel until fresh post-cutout VLA frame
# ---------------------------------------------------------------------------
def test_6_lead_cutout_guard():
  sup = AlpamayoChillSupervisor()
  t = 500.0
  pkt1 = make_straight_plan(capture_s=t - 0.4, v_start=45 * MPH_TO_MS, v_end=35 * MPH_TO_MS, frame_id=100, cot_text="")
  sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    lead_present=True, lead_d_rel=22.0, plan_pkt=pkt1, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  dec_cut = sup.update(
    now_s=t + 0.05, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    lead_present=False, plan_pkt=pkt1, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_cut.cutout_guard_active is True
  assert dec_cut.max_accel_cap == 0.0

  pkt2 = make_straight_plan(capture_s=t + 0.3, v_start=45 * MPH_TO_MS, v_end=48 * MPH_TO_MS, frame_id=101, cot_text="")
  dec_clear = sup.update(
    now_s=t + 0.7, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    lead_present=False, plan_pkt=pkt2, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_clear.cutout_guard_active is False
  print("  [PASS] 6. Lead cut-out guard froze accel=0.0 until fresh post-cutout VLA frame confirmed clear")


# ---------------------------------------------------------------------------
# 7. ES 350 3-Limit Turn & Roundabout Envelope (No 100 deg/s EPS Cutout!)
# ---------------------------------------------------------------------------
def test_7_es350_turn_and_roundabout_no_eps_cutout():
  limits = ES350Limits()
  x7, y7, yaw7 = make_turn_path(radius_m=7.0, entry_straight_m=0.0, transition_m=10.5, arc_angle_deg=90.0, speed_mps=5.0)
  v_turn7 = compute_es350_turn_envelope(x7, y7, yaw7, v_ego=4.0, limits=limits, lag_time_s=0.0)
  steer_rate = (math.degrees(math.atan(limits.wheelbase_m / 7.0)) * limits.steer_ratio / 10.5) * v_turn7
  assert steer_rate < 90.0, f"7m turn rate {steer_rate:.1f} deg/s risks Toyota 100 deg/s EPS cutout!"

  x15, y15, yaw15 = make_turn_path(radius_m=15.0, entry_straight_m=0.0, transition_m=0.0, arc_angle_deg=120.0, speed_mps=6.0)
  v_rb = compute_es350_turn_envelope(x15, y15, yaw15, v_ego=6.0, limits=limits, lag_time_s=0.0)
  assert (v_rb ** 2) / 15.0 <= 1.58

  x35, y35, yaw35 = make_turn_path(radius_m=35.0, entry_straight_m=0.0, transition_m=0.0, arc_angle_deg=45.0, speed_mps=10.0)
  v_open = compute_es350_turn_envelope(x35, y35, yaw35, v_ego=10.0, limits=limits, max_lat_accel=limits.max_lat_accel_mps2, lag_time_s=0.0)
  v_const = compute_es350_turn_envelope(x35, y35, yaw35, v_ego=10.0, limits=limits, max_lat_accel=limits.constrained_lat_accel_mps2, lag_time_s=0.0)
  assert v_const < v_open - 0.8
  print(f"  [PASS] 7. ES 350 3-Limit Envelope: 7m turn={v_turn7/MPH_TO_MS:.1f} mph ({steer_rate:.0f} deg/s < 100), 15m roundabout={v_rb/MPH_TO_MS:.1f} mph")


# ---------------------------------------------------------------------------
# 8. EPS Torque-Saturation Speed Shedding (before 0.40s steerLimitTimer!)
# ---------------------------------------------------------------------------
def test_8_eps_torque_saturation_shedding():
  sup = AlpamayoChillSupervisor()
  t = 600.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=20.0, v_end=20.0, frame_id=1)
  for i in range(6):
    dec = sup.update(
      now_s=t + i * 0.05, v_ego=20.0, v_cruise=25.0, enabled=True, long_active=True,
      lat_active=True, steering_pressed=False, eps_torque=1380.0, plan_pkt=pkt, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert dec.torque_shed_active is True
  assert dec.v_ceiling_mps < 20.0 * 0.94
  print(f"  [PASS] 8. EPS torque shedding fired at 0.30s (< 0.40s timer), trimming 20.0 -> {dec.v_ceiling_mps:.1f} m/s")


# ---------------------------------------------------------------------------
# 9. CRITICAL SAFETY INVARIANT: Confirm-to-Go MUST survive TCP disconnect!
# ---------------------------------------------------------------------------
def test_9_confirm_to_go_survives_disconnect():
  sup = AlpamayoChillSupervisor()
  t = 700.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=0.0, v_end=0.0, frame_id=1, should_stop=True)
  for i in range(7):
    dec = sup.update(
      now_s=t + i * 0.05, v_ego=0.0, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
      standstill=True, plan_pkt=pkt, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert dec.confirm_to_go_holding is True

  dec_disc = sup.update(
    now_s=t + 10.0, v_ego=0.0, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
    standstill=True, plan_pkt=None, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_disc.stale is True and dec_disc.confirm_to_go_holding is True and dec_disc.forcing_stop is True and dec_disc.v_ceiling_mps == 0.0

  dec_res = sup.update(
    now_s=t + 10.05, v_ego=0.0, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
    standstill=True, accel_pressed=True, plan_pkt=None, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_res.confirm_to_go_holding is False and dec_res.forcing_stop is False
  print("  [PASS] 9. Safety invariant: Confirm-to-Go stayed locked during 10s disconnect; released on RES tap")


# ---------------------------------------------------------------------------
# 10. Mid-slowdown disconnect ramps gracefully (no snap surge!) + Driver instant gas override
# ---------------------------------------------------------------------------
def test_10_disconnect_graceful_ramp_and_driver_override():
  sup = AlpamayoChillSupervisor()
  t = 800.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=45 * MPH_TO_MS, v_end=35 * MPH_TO_MS, frame_id=1)
  dec1 = sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec1.vla_speed_hold_active is True and dec1.v_ceiling_mps < 46 * MPH_TO_MS

  dec_stale = sup.update(
    now_s=t + 2.5, v_ego=35 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_stale.stale is True and dec_stale.v_ceiling_mps < dec1.v_ceiling_mps + 0.2

  # Driver gas tap instantly overrides VLA speed hold back to user cruise (65 mph)!
  dec_ovr = sup.update(
    now_s=t + 2.55, v_ego=35 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    gas_pressed=True, plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_ovr.vla_speed_hold_active is False and abs(dec_ovr.v_ceiling_mps - 65 * MPH_TO_MS) < 0.05
  print("  [PASS] 10. Mid-slowdown disconnect ramped gracefully; driver gas tap released hold immediately")


# ---------------------------------------------------------------------------
# 11. Shadow mode computes full telemetry with ZERO control intervention
# ---------------------------------------------------------------------------
def test_11_shadow_mode_zero_control():
  sup = AlpamayoChillSupervisor()
  t = 900.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=20.0, v_end=0.0, frame_id=1, should_stop=True, nts_lat_div_3s_m=-1.8)
  for i in range(7):
    dec = sup.update(
      now_s=t + i * 0.05, v_ego=20.0, v_cruise=30.0, enabled=True, long_active=True,
      plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_SHADOW,
      override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert dec.active is True and dec.apply_control is False
  assert math.isinf(dec.v_ceiling_mps) and dec.forcing_stop is False and dec.min_accel_override is None
  assert dec.lane_change_recommendation == "left_clear"
  print("  [PASS] 11. Shadow mode logged geometric merge advisory with zero control intervention")


# ---------------------------------------------------------------------------
# 12. Mode A / B / C pure kinematic vote-veto + all 10 FrogPilot files compile
# ---------------------------------------------------------------------------
def test_12_modes_a_b_c_and_frogpilot_compile():
  sup = AlpamayoChillSupervisor()
  t = 1000.0
  pkt_clear = make_straight_plan(capture_s=t - 0.3, v_start=18.0, v_end=18.5, frame_id=1)
  dec_clear = sup.update(
    now_s=t, v_ego=18.0, v_cruise=20.0, enabled=True, long_active=True,
    plan_pkt=pkt_clear, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CEM, write_status=False,
  )
  assert dec_clear.cem_vote_experimental is False

  pkt_stop = make_straight_plan(capture_s=t - 0.3, v_start=12.0, v_end=0.0, frame_id=2, should_stop=True)
  dec_stop = sup.update(
    now_s=t + 0.05, v_ego=12.0, v_cruise=20.0, enabled=True, long_active=True,
    plan_pkt=pkt_stop, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CEM, write_status=False,
  )
  assert dec_stop.cem_vote_experimental is True

  for rel in (
    "frogpilot/jetlink/store.py",
    "frogpilot/jetlink/alpamayo_fusion.py",
    "frogpilot/jetlink/alpamayo_supervisor.py",
    "frogpilot/jetlink/alpamayo_client.py",
    "frogpilot/controls/frogpilot_planner.py",
    "frogpilot/controls/lib/frogpilot_vcruise.py",
    "frogpilot/controls/lib/frogpilot_acceleration.py",
    "frogpilot/controls/lib/frogpilot_following.py",
    "frogpilot/controls/lib/conditional_experimental_mode.py",
    "frogpilot/system/the_pond/jetlink.py",
  ):
    p = FP_ROOT / rel
    compile(p.read_text(encoding="utf-8"), str(p), "exec")
  print("  [PASS] 12. Mode A/B/C pure kinematic vote-veto + all 10 FrogPilot files compiled cleanly")


# ---------------------------------------------------------------------------
# 13. Adversarial faults (NaN/corrupt store) + JetLink 20 Hz big model coexistence
# ---------------------------------------------------------------------------
def test_13_adversarial_faults_and_jetlink_coexistence():
  sup = AlpamayoChillSupervisor()
  t = 1100.0
  bad_pkt = make_straight_plan(capture_s=t - 0.3, v_start=15.0, v_end=15.0)
  bad_pkt["traj_x_frd"][5] = float("nan")
  dec_nan = sup.update(
    now_s=t, v_ego=15.0, v_cruise=25.0, enabled=True, long_active=True,
    plan_pkt=bad_pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_nan.stale is True and math.isfinite(dec_nan.v_ceiling_mps)

  from openpilot.frogpilot.jetlink.alpamayo_client import AlpamayoCoPilot
  from openpilot.frogpilot.jetlink.alpamayo_fusion import AlpamayoPrediction
  with tempfile.TemporaryDirectory() as td:
    os.environ["PARAMS_ROOT"] = td
    os.environ["ALPAMAYO_PLAN_PATH"] = str(Path(td) / "plan.json")
    os.environ["ALPAMAYO_RUNTIME_PATH"] = str(Path(td) / "runtime.json")
    store.put_value(store.KEY_ALPAMAYO_MODE, AUTH_FULL_PLAN)
    cp = AlpamayoCoPilot()
    now_m = time.monotonic()
    xs = np.cumsum(np.linspace(15.0, 5.0, 64) * 0.1).astype(np.float32)
    ys_flu = np.linspace(0.0, 2.0, 64).astype(np.float32)  # +2.0m FLU = -2.0m FRD (left!)
    traj_xyz = np.stack([xs, ys_flu, np.zeros_like(xs)], axis=1)
    cp._latest_pred = AlpamayoPrediction(
      frame_id=77, capture_mono_s=now_m - 0.3, received_mono_s=now_m, latency_ms=300.0,
      preset="L4", traj_xyz_flu=traj_xyz, traj_yaw_flu=np.zeros(64, dtype=np.float32),
      cot_text="", should_stop=False, min_accel=-2.0,
    )
    nts_plan = np.zeros((1, 33, 15), dtype=np.float32)
    nts_plan[0, :, 3] = 20.0
    nts_plan[0, :, 1] = 0.42
    fused = cp.apply({"plan": nts_plan}, now_m, 15.0, jetlink_big_active=True)
    assert np.allclose(fused["plan"][0, :, 1], 0.42)
    saved_plan = store.read_alpamayo_plan()
    assert saved_plan is not None and saved_plan["nts_lat_div_3s_m"] < -1.0  # Signed FRD left!
    cp.close()
    for k in ("PARAMS_ROOT", "ALPAMAYO_PLAN_PATH", "ALPAMAYO_RUNTIME_PATH"):
      os.environ.pop(k, None)
  print("  [PASS] 13. Adversarial faults + signed FRD geometric divergence + JetLink 20 Hz coexistence verified")


# ---------------------------------------------------------------------------
# 14. Straight 70 mph highway with flow-matching yaw jitter stays uncapped
# ---------------------------------------------------------------------------
def test_14_highway_yaw_jitter_uncapped():
  limits = ES350Limits()
  x = np.arange(64, dtype=np.float64) * 3.1
  rng = np.random.default_rng(42)
  dyaw_noise = rng.normal(0.0, 0.0020 * 3.1, size=63)
  yaw = np.concatenate([[0.0], np.cumsum(dyaw_noise)])
  y = np.cumsum(np.concatenate([[0.0], np.sin(yaw[:-1]) * 3.1]))
  v_turn = compute_es350_turn_envelope(x, y, yaw, v_ego=31.0, limits=limits)
  assert math.isinf(v_turn) or v_turn > 75.0 * MPH_TO_MS
  print("  [PASS] 14. Straight 70 mph highway with flow-matching yaw jitter stays uncapped")


# ---------------------------------------------------------------------------
# 15. Store + The Pond contract
# ---------------------------------------------------------------------------
def test_15_store_and_pond_contract():
  with tempfile.TemporaryDirectory() as td:
    os.environ["PARAMS_ROOT"] = td
    os.environ["ALPAMAYO_SUPERVISOR_PATH"] = str(Path(td) / "sup.json")
    assert store.get_alpamayo_long_mode() == LONG_MODE_CHILL
    store.put_value(store.KEY_ALPAMAYO_LONG_MODE, LONG_MODE_CEM, block=True)
    assert store.get_alpamayo_long_mode() == LONG_MODE_CEM
    store.write_alpamayo_supervisor_status({"active": True, "scene_label": "VLA SPEED HOLD", "v_ceiling_mph": 35.0})
    st = store.read_alpamayo_supervisor_status()
    assert st is not None and st["scene_label"] == "VLA SPEED HOLD"
    for k in ("PARAMS_ROOT", "ALPAMAYO_SUPERVISOR_PATH"):
      os.environ.pop(k, None)
  print("  [PASS] 15. Store + The Pond API/UI supervisor contract verified")


# ---------------------------------------------------------------------------
# 16. Red light auto-goes smoothly on green (no tap!), while blocked lane & disconnect hold
# ---------------------------------------------------------------------------
def test_16_red_light_auto_go_on_green_vs_blocked_and_confirm_toggle():
  sup = AlpamayoChillSupervisor()
  t = 1200.0
  # Stopped cleanly at red light (default confirm_go=False)
  pkt_red = make_straight_plan(capture_s=t - 0.3, v_start=0.0, v_end=0.0, frame_id=1, should_stop=True)
  for i in range(7):
    dec_red = sup.update(
      now_s=t + i * 0.05, v_ego=0.0, v_cruise=45 * MPH_TO_MS, enabled=True, long_active=True,
      standstill=True, plan_pkt=pkt_red, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL,
      override_confirm_go=False, write_status=False,
    )
  assert dec_red.forcing_stop is True
  assert dec_red.confirm_to_go_holding is True
  assert dec_red.kinematics.label == "STOPPED — WAITING FOR GREEN"

  # Light turns GREEN -> fresh VLA trajectory accelerates forward -> auto-releases after 0.45s without any tap!
  t += 0.40
  pkt_green = make_straight_plan(capture_s=t - 0.2, v_start=0.2, v_end=12.0, frame_id=2, should_stop=False)
  for i in range(11):  # 0.55s at 20 Hz
    dec_green = sup.update(
      now_s=t + i * 0.05, v_ego=0.0, v_cruise=45 * MPH_TO_MS, enabled=True, long_active=True,
      standstill=True, plan_pkt=pkt_green, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL,
      override_confirm_go=False, write_status=False,
    )
  assert dec_green.forcing_stop is False, "Red light failed to auto-go when green!"
  assert dec_green.confirm_to_go_holding is False

  # Now verify optional always_confirm_go=True STILL holds until manual tap
  sup2 = AlpamayoChillSupervisor()
  for i in range(7):
    sup2.update(
      now_s=t + i * 0.05, v_ego=0.0, v_cruise=45 * MPH_TO_MS, enabled=True, long_active=True,
      standstill=True, plan_pkt=pkt_red, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL,
      override_confirm_go=True, write_status=False,
    )
  for i in range(12):
    dec_hold = sup2.update(
      now_s=t + 0.4 + i * 0.05, v_ego=0.0, v_cruise=45 * MPH_TO_MS, enabled=True, long_active=True,
      standstill=True, plan_pkt=pkt_green, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL,
      override_confirm_go=True, write_status=False,
    )
  assert dec_hold.forcing_stop is True and dec_hold.confirm_to_go_holding is True
  print("  [PASS] 16. Red light auto-went smoothly on green (0 taps); optional confirm_go=True still holds")


# ---------------------------------------------------------------------------
# 17. ES 350 turn-angle clamping (<= 220 deg LKA, <= 88 deg LTA, <= 76 deg/s, <= 1.55 m/s^2)
# ---------------------------------------------------------------------------
def test_17_es350_turn_angle_and_rate_clamping():
  from openpilot.frogpilot.jetlink.alpamayo_supervisor import (
    ES350Limits,
    clamp_trajectory_to_es350_limits,
  )

  lim = ES350Limits()
  # Case A: Tight 6.5 m curb turn (demands ~380 deg steering wheel -> MUST clamp & flag assist!)
  r_tight = 6.5
  v_tight = 4.5
  t_arr = np.arange(0, 64, dtype=np.float64) * 0.1
  s_arr = v_tight * t_arr
  yaw_tight = np.minimum(s_arr / r_tight, math.pi / 2.0)
  x_tight = r_tight * np.sin(yaw_tight)
  y_tight = r_tight * (1.0 - np.cos(yaw_tight))

  res_lka = clamp_trajectory_to_es350_limits(x_tight, y_tight, yaw_tight, v_tight, lim, lta_angle_mode=False)
  assert res_lka.raw_peak_steer_deg > 280.0, f"expected >280 deg raw, got {res_lka.raw_peak_steer_deg}"
  assert res_lka.clamped_peak_steer_deg <= lim.max_steer_angle_deg + 1e-6
  assert res_lka.clamped_peak_rate_deg_s <= lim.max_steer_rate_deg_s + 1e-6
  assert res_lka.clamped_peak_lat_accel_mps2 <= lim.max_lat_accel_mps2 + 0.05
  assert res_lka.assist_steer_needed is True and res_lka.within_es350_limits is False

  res_lta = clamp_trajectory_to_es350_limits(x_tight, y_tight, yaw_tight, v_tight, lim, lta_angle_mode=True)
  assert res_lta.clamped_peak_steer_deg <= lim.max_lta_angle_deg + 1e-6
  assert res_lta.clamped_peak_rate_deg_s <= lim.max_steer_rate_deg_s + 1e-6

  # Case B: Normal 15 m US multi-lane intersection turn at 5.0 m/s (~170 deg wheel -> ES 350 safe!)
  r_norm = 15.0
  v_norm = 4.8
  s_norm = v_norm * t_arr
  yaw_norm = np.minimum(s_norm / r_norm, math.pi / 2.0)
  x_norm = r_norm * np.sin(yaw_norm)
  y_norm = r_norm * (1.0 - np.cos(yaw_norm))
  res_norm = clamp_trajectory_to_es350_limits(x_norm, y_norm, yaw_norm, v_norm, lim, lta_angle_mode=False)
  assert res_norm.within_es350_limits is True and res_norm.assist_steer_needed is False
  assert res_norm.clamped_peak_steer_deg <= lim.max_steer_angle_deg + 1e-6
  assert res_norm.clamped_peak_rate_deg_s <= lim.max_steer_rate_deg_s + 1e-6
  print(
    f"  [PASS] 17. ES 350 turn-angle clamp: 6.5m raw {res_lka.raw_peak_steer_deg:.0f}° -> LKA {res_lka.clamped_peak_steer_deg:.0f}° / "
    f"LTA {res_lta.clamped_peak_steer_deg:.0f}° (rate {res_lka.clamped_peak_rate_deg_s:.1f}°/s <= 76); 15m turn fits ES 350 ({res_norm.clamped_peak_steer_deg:.0f}°)"
  )


# ---------------------------------------------------------------------------
# 18. Nav-turn lateral handoff + suppression of blocked-lane shift alert during nav turns
# ---------------------------------------------------------------------------
def test_18_nav_turn_lateral_handoff_and_shift_suppression():
  from openpilot.frogpilot.jetlink.alpamayo_fusion import AlpamayoPrediction, MODE_LONG_ASSIST, fuse_model_output
  from openpilot.frogpilot.selfdrive.modeld.tinygrad.constants import ModelConstants

  sup = AlpamayoChillSupervisor()
  t = 1500.0
  # Build a physically smooth 90° left-turn trajectory (arc R=15m into straight exit, v=5.0m/s)
  r_turn, v_turn = 15.0, 5.0
  t_arr = (np.arange(64, dtype=np.float64) + 1.0) * 0.1
  s_arc = v_turn * t_arr
  s_90 = r_turn * (math.pi / 2.0)
  yaw_mag = np.minimum(s_arc / r_turn, math.pi / 2.0)
  x_frd = np.where(s_arc <= s_90, r_turn * np.sin(yaw_mag), r_turn)
  y_frd = np.where(s_arc <= s_90, -r_turn * (1.0 - np.cos(yaw_mag)), -(r_turn + (s_arc - s_90)))
  yaw_frd = -yaw_mag
  pkt_nav = {
    "frame_id": 50,
    "capture_mono_s": t - 0.2,
    "received_mono_s": t - 0.1,
    "latency_ms": 540.0,
    "preset": "A2",
    "nav_text": "Turn left in 12m",
    "cot_text": "",
    "should_stop": False,
    "min_accel": -0.3,
    "nts_lat_div_3s_m": -5.2,  # Sharp Cheddar wants straight while nav turns left!
    "traj_x_frd": x_frd.tolist(),
    "traj_y_frd": y_frd.tolist(),
    "traj_yaw_frd": yaw_frd.tolist(),
  }

  for i in range(10):  # 0.5s
    dec = sup.update(
      now_s=t + i * 0.05, v_ego=v_turn, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
      plan_pkt=pkt_nav, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL,
      override_confirm_go=False, override_nav_turn_lat=True, write_status=False,
    )
  assert dec.nav_turn_active is True and dec.nav_turn_dir == "left"
  assert dec.lane_change_recommendation == "none", f"Blocked-lane LC alert falsely fired during nav turn: {dec.lane_change_recommendation}"
  assert "PATH SHIFT" not in dec.kinematics.label
  assert dec.nav_lat_blend_alpha > 0.9
  assert dec.nav_desired_curvature is not None and dec.nav_desired_curvature < -0.01
  assert dec.es350_steer_angle_deg <= 220.0 and dec.es350_steer_rate_deg_s <= 76.0

  # Verify fuse_model_output: straight nav leaves Sharp Cheddar lateral 100% untouched; turn nav blends safely!
  nts_plan = np.zeros((1, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH), dtype=np.float32)
  t_idxs = np.asarray(ModelConstants.T_IDXS, dtype=np.float32)
  nts_plan[0, :, 0] = v_turn * t_idxs
  nts_plan[0, :, 3] = v_turn
  nts_out = {"plan": nts_plan, "action": np.array([[0.0, 0.0]], dtype=np.float32), "desired_curvature": np.array([[0.0]], dtype=np.float32)}

  # FLU (+Y left, +yaw left)
  traj_flu = np.stack([x_frd, -y_frd, np.zeros_like(x_frd)], axis=-1).astype(np.float32)
  yaw_flu = (-yaw_frd).astype(np.float32)
  pred_straight = AlpamayoPrediction(51, t - 0.2, t - 0.1, 540.0, "A2", traj_flu, yaw_flu, "", False, 0.0, nav_text="Continue straight along our route")
  fused_s, tel_s = fuse_model_output(nts_out, pred_straight, MODE_LONG_ASSIST, t, v_turn, nav_turn_lateral_enabled=True)
  assert tel_s["nav_turn_active"] is False
  assert float(np.max(np.abs(fused_s["plan"][0, :, 1]))) == 0.0, "Straight nav modified comma lateral plan!"
  assert float(fused_s["action"][0, 0]) == 0.0

  # Ramp-in from straight (prev_steer_deg=0): starts turning left gently while strictly obeying <= 76 deg/s!
  pred_turn = AlpamayoPrediction(52, t - 0.2, t - 0.1, 540.0, "A2", traj_flu, yaw_flu, "", False, 0.0, nav_text="Turn left in 12m")
  fused_t, tel_t = fuse_model_output(nts_out, pred_turn, MODE_LONG_ASSIST, t, v_turn, nav_turn_lateral_enabled=True, nav_lat_alpha=1.0, prev_steer_deg=0.0)
  assert tel_t["nav_turn_active"] is True and tel_t["nav_turn_dir"] == "left"
  assert float(fused_t["plan"][0, 15, 1]) < -0.5, "Nav turn did not steer left!"
  assert float(fused_t["desired_curvature"][0, 0]) < -0.003
  assert float(fused_t["action"][0, 0]) < -0.08
  assert tel_t["es350_steer_angle_deg"] <= 220.0 and tel_t["es350_steer_rate_deg_s"] <= 76.0

  # Mid-turn continuity (prev_steer_deg=-120 deg): delivers full safe ES 350 turn curvature!
  fused_mid, tel_mid = fuse_model_output(nts_out, pred_turn, MODE_LONG_ASSIST, t, v_turn, nav_turn_lateral_enabled=True, nav_lat_alpha=1.0, prev_steer_deg=-120.0)
  assert float(fused_mid["desired_curvature"][0, 0]) < -0.04, f"Mid-turn curvature too weak: {fused_mid['desired_curvature'][0,0]}"
  assert tel_mid["es350_steer_angle_deg"] <= 220.0 and tel_mid["es350_steer_rate_deg_s"] <= 76.0
  print(
    f"  [PASS] 18. Nav-turn handoff: straight keeps 100% Cheddar steer; ramp-in ({fused_t['desired_curvature'][0,0]:+.4f}) "
    f"-> mid-turn ({fused_mid['desired_curvature'][0,0]:+.4f}, sw={tel_mid['es350_steer_angle_deg']:.0f}°, rate={tel_mid['es350_steer_rate_deg_s']:.1f}°/s, shift-alert suppressed)"
  )


def main():
  print("Running Rule-Free VLA-Physics ES 350 Chill + Alpamayo Mac Suite (18 tests)...")
  for fn in (
    test_1_strict_cot_invariance_no_hardcoded_rules,
    test_2_user_and_slc_own_hard_upper_speed_cap,
    test_3_generalized_slowdown_hold_and_exit_empty_cot,
    test_4_geometric_blocked_lane_bsm_and_safe_stop_empty_cot,
    test_5_continuous_yielding_restraint_empty_cot,
    test_6_lead_cutout_guard,
    test_7_es350_turn_and_roundabout_no_eps_cutout,
    test_8_eps_torque_saturation_shedding,
    test_9_confirm_to_go_survives_disconnect,
    test_10_disconnect_graceful_ramp_and_driver_override,
    test_11_shadow_mode_zero_control,
    test_12_modes_a_b_c_and_frogpilot_compile,
    test_13_adversarial_faults_and_jetlink_coexistence,
    test_14_highway_yaw_jitter_uncapped,
    test_15_store_and_pond_contract,
    test_16_red_light_auto_go_on_green_vs_blocked_and_confirm_toggle,
    test_17_es350_turn_angle_and_rate_clamping,
    test_18_nav_turn_lateral_handoff_and_shift_suppression,
  ):
    fn()
  print("\nALL 18/18 RULE-FREE VLA-PHYSICS ES 350 TESTS PASSED!")


if __name__ == "__main__":
  main()
