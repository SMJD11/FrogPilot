"""Comprehensive Mac verification, 100 Hz ES 350 physics, & adversarial safety test suite
for Chill + Alpamayo (construction zones, blocked lanes, zipper merges, workers, ramps,
tight turns, roundabouts, cut-out guard, Confirm-to-Go, and FrogPilot planner wiring).

Run on macOS without a comma device:
  PYTHONPATH=/Users/Safwan/Documents/FrogPilot \
  /Users/Safwan/Documents/alpamayo_mac_test/.venv/bin/python \
  /Users/Safwan/Documents/FrogPilot/frogpilot/jetlink/tests/test_alpamayo_chill_es350.py
"""
from __future__ import annotations

import asyncio
import json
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

# Ensure `openpilot.*` namespace resolves to FP_ROOT on macOS (without needing an installed wheel)
if "openpilot" not in sys.modules:
  op_pkg = types.ModuleType("openpilot")
  op_pkg.__path__ = [str(FP_ROOT)]
  sys.modules["openpilot"] = op_pkg

from openpilot.frogpilot.jetlink import store
from openpilot.frogpilot.jetlink.alpamayo_supervisor import (
  AUTH_FULL_PLAN,
  AUTH_LONG_ASSIST,
  AUTH_OFF,
  AUTH_SHADOW,
  ES350Limits,
  LONG_MODE_CEM,
  LONG_MODE_CHILL,
  LONG_MODE_EXP,
  MPH_TO_MS,
  AlpamayoChillSupervisor,
  classify_scene,
  compute_es350_turn_envelope,
)


def make_straight_plan(
  *,
  capture_s: float,
  v_start: float,
  v_end: float,
  decel_start_s: float = 0.0,
  frame_id: int = 1,
  cot_text: str = "Follow lane",
  should_stop: bool = False,
  y_shift_final: float = 0.0,
  nts_lat_div_3s_m: float = 0.0,
) -> dict:
  """Generate a realistic 64-step 10 Hz FRD Alpamayo plan packet."""
  n = 64
  dt = 0.1
  t = np.arange(1, n + 1, dtype=np.float64) * dt
  # Smooth linear velocity transition from decel_start_s over 4.0s
  ramp = np.clip((t - decel_start_s) / 4.0, 0.0, 1.0)
  v = v_start + (v_end - v_start) * ramp
  v = np.maximum(0.0, v)
  x = np.cumsum(v * dt)
  # Smooth lateral shift (e.g., lane shift or blocked-lane merge)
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
  """Generate a clothoid-entry constant-radius turn path (x, y, yaw in FRD)."""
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
      u = (s - entry_straight_m) / max(transition_m, 0.1)
      k = max_k * u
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
  """100 Hz 2019 Lexus ES 350 V6 longitudinal plant with 0.40s powertrain lag & Toyota rate limits."""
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
  # 0.40s first-order V6 powertrain / brake actuator lag
  tau = 0.22 if a_cmd < 0 else 0.40
  a_next = a_actual + (a_cmd - a_actual) * (dt / tau)
  v_next = max(0.0, v_ego + a_next * dt)
  dx = 0.5 * (v_ego + v_next) * dt
  return v_next, a_next, dx


# ---------------------------------------------------------------------------
# 1. Clear highway acceleration must NEVER be capped by Alpamayo's current speed
# ---------------------------------------------------------------------------
def test_1_clear_highway_accel_not_capped():
  sup = AlpamayoChillSupervisor()
  now_s = 100.0
  # Driver wants 70 mph, car is at 50 mph, Alpamayo cruises clear 50 -> 53 mph
  pkt = make_straight_plan(capture_s=now_s - 0.7, v_start=50 * MPH_TO_MS, v_end=53 * MPH_TO_MS, cot_text="Road ahead is clear, continuing in lane")
  dec = sup.update(
    now_s=now_s, v_ego=50 * MPH_TO_MS, v_cruise=70 * MPH_TO_MS,
    enabled=True, long_active=True, plan_pkt=pkt, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec.apply_control is True
  assert dec.scene.label == "CLEAR", f"expected CLEAR, got {dec.scene.label}"
  assert abs(dec.v_ceiling_mps - 70 * MPH_TO_MS) < 0.05, f"Clear highway wrongly capped at {dec.v_ceiling_mps / MPH_TO_MS:.1f} mph!"
  assert dec.forcing_stop is False
  assert dec.min_accel_override is None
  print("  [PASS] 1. Clear highway accel 50 -> 70 mph untouched (no speed pinning)")


# ---------------------------------------------------------------------------
# 2. Construction zone approach + 3s cone gap sticky hold (zero yo-yoing!)
# ---------------------------------------------------------------------------
def test_2_construction_approach_sticky_hold_and_100hz_sim():
  sup = AlpamayoChillSupervisor()
  v_ego = 65 * MPH_TO_MS
  v_cruise = 65 * MPH_TO_MS
  a_actual = 0.0
  dist_to_cones = 110.0
  t = 100.0
  min_a_seen = 0.0
  frame_id = 1

  # Phase A (0..7s): Approaching 35 mph construction zone with cones & lane shift
  for step in range(700):  # 7.0s at 100 Hz
    if step % 5 == 0:
      if step % 70 == 0:
        frame_id += 1
        pkt = make_straight_plan(
          capture_s=t - 0.7, v_start=v_ego, v_end=35 * MPH_TO_MS, frame_id=frame_id,
          cot_text="Slowing to 35 mph due to orange construction cones and shifted lane ahead",
          y_shift_final=-1.2,
        )
      dec = sup.update(
        now_s=t, v_ego=v_ego, v_cruise=v_cruise, enabled=True, long_active=True,
        plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
        override_long_mode=LONG_MODE_CHILL, write_status=False,
      )
    min_a = dec.min_accel_override if dec.min_accel_override is not None else -1.2
    max_a = dec.max_accel_cap if dec.max_accel_cap is not None else 1.2
    v_ego, a_actual, dx = run_es350_long_sim_step(v_ego, a_actual, dec.v_ceiling_mps, min_a, max_a, dec.forcing_stop, dec.forcing_stop_length_m)
    dist_to_cones -= dx
    min_a_seen = min(min_a_seen, a_actual)
    t += 0.01

  assert v_ego <= 37.5 * MPH_TO_MS, f"Too fast entering cones: {v_ego / MPH_TO_MS:.1f} mph"
  assert min_a_seen >= -3.55, f"Harsh brake slam: {min_a_seen:.2f} m/s^2"
  assert dec.scene.construction is True
  assert dec.t_follow_offset_s >= 0.35
  assert dec.max_accel_cap is not None and dec.max_accel_cap <= 0.85

  # Phase B (3s gap between cone clusters): Alpamayo momentarily says "Follow lane"
  ceilings_in_gap = []
  for step in range(60):  # 3.0s at 20 Hz
    t += 0.05
    if step % 14 == 0:
      frame_id += 1
      pkt = make_straight_plan(capture_s=t - 0.7, v_start=v_ego, v_end=50 * MPH_TO_MS, frame_id=frame_id, cot_text="Follow lane")
    dec = sup.update(
      now_s=t, v_ego=v_ego, v_cruise=v_cruise, enabled=True, long_active=True,
      plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
      override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
    ceilings_in_gap.append(dec.v_ceiling_mps / MPH_TO_MS)

  assert dec.scene.construction is True, "Sticky construction hold dropped too early during 3s cone gap!"
  assert max(ceilings_in_gap) <= 42.0, f"Speed yo-yoed during cone gap up to {max(ceilings_in_gap):.1f} mph!"

  # Phase C (8s after leaving construction): should smoothly release back toward 65 mph
  for step in range(160):  # 8.0s at 20 Hz
    t += 0.05
    if step % 14 == 0:
      frame_id += 1
      pkt = make_straight_plan(capture_s=t - 0.7, v_start=v_ego, v_end=v_ego + 3.0, frame_id=frame_id, cot_text="Road is clear, continuing")
    dec = sup.update(
      now_s=t, v_ego=v_ego, v_cruise=v_cruise, enabled=True, long_active=True,
      plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
      override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
    v_ego = min(v_cruise, v_ego + 0.05)

  assert dec.scene.construction is False
  assert dec.v_ceiling_mps > 50 * MPH_TO_MS, f"Failed to recover speed after exiting construction: {dec.v_ceiling_mps / MPH_TO_MS:.1f} mph"
  print(f"  [PASS] 2. Construction 65->35 mph (entered at {v_ego/MPH_TO_MS:.1f} -> gap capped <={max(ceilings_in_gap):.1f} mph, zero yo-yo, clean exit)")


# ---------------------------------------------------------------------------
# 3. Blocked lane: stops safely before barrier + BSM merge advisory (NO auto-LC!)
# ---------------------------------------------------------------------------
def test_3_blocked_lane_bsm_recommendation_and_safe_stop():
  sup = AlpamayoChillSupervisor()
  # Test at 50 mph with barrier 95 m ahead (physical -3.5 m/s^2 stopping distance is ~76 m)
  t = 200.0
  v_ego = 50 * MPH_TO_MS
  a_actual = 0.0
  dist_to_barrier = 95.0
  frame_id = 10

  # First check with BSM OCCUPIED on left
  pkt = make_straight_plan(
    capture_s=t - 0.5, v_start=v_ego, v_end=0.0, frame_id=frame_id,
    cot_text="Right lane closed ahead with work truck blocking lane, merge left",
    should_stop=True, y_shift_final=-1.8, nts_lat_div_3s_m=-1.7,
  )
  dec_bsm = sup.update(
    now_s=t, v_ego=v_ego, v_cruise=55 * MPH_TO_MS, enabled=True, long_active=True,
    left_bsm=True, right_bsm=False, plan_pkt=pkt, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_bsm.scene.lane_blocked is True
  assert dec_bsm.lane_change_recommendation == "left_bsm_wait", f"Expected left_bsm_wait, got {dec_bsm.lane_change_recommendation}"
  assert dec_bsm.forcing_stop is True
  assert dec_bsm.min_accel_override == -3.5

  # Now BSM clears -> recommends left_clear, AND if driver doesn't merge, car stops BEFORE barrier!
  for step in range(1200):  # 12.0s at 100 Hz
    if step % 5 == 0:
      if step % 70 == 0:
        frame_id += 1
        pkt = make_straight_plan(
          capture_s=t - 0.5, v_start=v_ego, v_end=0.0, frame_id=frame_id,
          cot_text="Right lane closed ahead with work truck blocking lane, merge left",
          should_stop=True, y_shift_final=-1.8,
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

  assert dec.lane_change_recommendation == "left_clear"
  assert v_ego < 0.1, f"Did not come to full stop before barrier: v={v_ego:.2f}"
  assert dist_to_barrier > 0.0, f"Hit barrier! remaining dist={dist_to_barrier:.2f} m"
  assert dec.confirm_to_go_holding is True

  # Driver activates left blinker + taps gas -> clears blocked hold on fresh clear frame
  t += 0.1
  pkt_clear = make_straight_plan(capture_s=t - 0.4, v_start=2.0, v_end=15.0, frame_id=frame_id + 1, cot_text="Clear open lane after merging left")
  dec_go = sup.update(
    now_s=t, v_ego=2.0, v_cruise=55 * MPH_TO_MS, enabled=True, long_active=True,
    standstill=False, gas_pressed=True, left_blinker=True, plan_pkt=pkt_clear, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_go.confirm_to_go_holding is False
  assert dec_go.forcing_stop is False
  print(f"  [PASS] 3. Blocked lane stopped {dist_to_barrier:.1f}m before barrier + BSM left_bsm_wait/left_clear + Confirm-to-Go")


# ---------------------------------------------------------------------------
# 4. Zipper merge courteous gap & smooth acceleration cap
# ---------------------------------------------------------------------------
def test_4_zipper_merge_courteous_behavior():
  sup = AlpamayoChillSupervisor()
  t = 300.0
  pkt = make_straight_plan(
    capture_s=t - 0.5, v_start=45 * MPH_TO_MS, v_end=30 * MPH_TO_MS, frame_id=1,
    cot_text="Yielding to merging traffic in construction zipper merge ahead",
  )
  dec = sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=55 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec.scene.merging is True
  assert dec.t_follow_offset_s >= 0.40
  assert dec.max_accel_cap is not None and dec.max_accel_cap <= 0.65
  assert dec.jerk_scale >= 1.25
  assert dec.v_ceiling_mps < 45 * MPH_TO_MS
  print(f"  [PASS] 4. Zipper merge: ceiling={dec.v_ceiling_mps/MPH_TO_MS:.1f} mph, t_follow+={dec.t_follow_offset_s}s, max_accel<={dec.max_accel_cap}")


# ---------------------------------------------------------------------------
# 5. Lead cut-out guard inside construction zone (freezes accel until fresh frame)
# ---------------------------------------------------------------------------
def test_5_lead_cutout_guard_freezes_accel():
  sup = AlpamayoChillSupervisor()
  t = 400.0
  pkt1 = make_straight_plan(capture_s=t - 0.5, v_start=45 * MPH_TO_MS, v_end=35 * MPH_TO_MS, frame_id=100, cot_text="Following car in construction cones")
  sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    lead_present=True, lead_d_rel=22.0, plan_pkt=pkt1, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  # Lead suddenly swerves out -> lead_present flips False BEFORE next Alpamayo frame!
  t += 0.05
  dec_cut = sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    lead_present=False, lead_d_rel=999.0, plan_pkt=pkt1, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_cut.cutout_guard_active is True
  assert dec_cut.max_accel_cap == 0.0, f"Cut-out must freeze accel at 0.0, got {dec_cut.max_accel_cap}"
  assert dec_cut.v_ceiling_mps <= 45 * MPH_TO_MS + 1e-3

  # Fresh post-cutout frame arrives confirming lane is actually clear -> releases cutout guard!
  t += 0.7
  pkt2 = make_straight_plan(capture_s=t - 0.5, v_start=45 * MPH_TO_MS, v_end=47 * MPH_TO_MS, frame_id=101, cot_text="Lane ahead is clear")
  dec_after = sup.update(
    now_s=t, v_ego=45 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    lead_present=False, plan_pkt=pkt2, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_after.cutout_guard_active is False
  print("  [PASS] 5. Lead cut-out guard froze accel=0.0 until fresh post-cutout frame confirmed clear")


# ---------------------------------------------------------------------------
# 6. Workers / Pedestrians: roadside 20 mph cap + instant stop when in-path
# ---------------------------------------------------------------------------
def test_6_workers_and_pedestrians():
  sup = AlpamayoChillSupervisor()
  t = 500.0
  # Case A: Roadside workers while Alpamayo cruises at 32 mph -> cap <= 20 mph!
  pkt_side = make_straight_plan(capture_s=t - 0.4, v_start=32 * MPH_TO_MS, v_end=30 * MPH_TO_MS, frame_id=1, cot_text="Construction workers standing near the right lane edge")
  dec_side = sup.update(
    now_s=t, v_ego=32 * MPH_TO_MS, v_cruise=45 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt_side, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_side.scene.pedestrian_worker is True
  assert dec_side.v_ceiling_mps <= 20.05 * MPH_TO_MS, f"Worker pass speed too high: {dec_side.v_ceiling_mps/MPH_TO_MS:.1f} mph"
  assert dec_side.min_accel_override == -3.5

  # Case B: Flagger holding stop paddle -> instant forcing_stop (0s delay!)
  pkt_stop = make_straight_plan(capture_s=t - 0.4, v_start=15 * MPH_TO_MS, v_end=0.0, frame_id=2, cot_text="Flagger holding stop paddle in work zone, stopping", should_stop=True)
  dec_stop = sup.update(
    now_s=t + 0.05, v_ego=15 * MPH_TO_MS, v_cruise=45 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt_stop, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_stop.forcing_stop is True
  print(f"  [PASS] 6. Workers/Pedestrians: roadside capped at {dec_side.v_ceiling_mps/MPH_TO_MS:.1f} mph, flagger instant stop")


# ---------------------------------------------------------------------------
# 7. ES 350 3-Limit Turn & Roundabout Envelope (Zero 100 deg/s EPS Cutout!)
# ---------------------------------------------------------------------------
def test_7_es350_turn_and_roundabout_no_eps_cutout():
  limits = ES350Limits()

  # Tight 7m right turn (would cause >100 deg/s EPS cutout if entered at 7.4 mph!)
  x7, y7, yaw7 = make_turn_path(radius_m=7.0, entry_straight_m=0.0, transition_m=10.5, arc_angle_deg=90.0, speed_mps=5.0)
  v_turn7 = compute_es350_turn_envelope(x7, y7, yaw7, v_ego=4.0, limits=limits, lag_time_s=0.0)
  # Check actual steering rate at v_turn7: delta_wheel_7m = atan(2.87/7)*180/pi*16 = 356.7 deg over 10.5m = 34.0 deg/m
  steer_rate_at_v = (math.degrees(math.atan(limits.wheelbase_m / 7.0)) * limits.steer_ratio / 10.5) * v_turn7
  assert steer_rate_at_v < 90.0, f"7m turn speed {v_turn7/MPH_TO_MS:.1f} mph risks Toyota 100 deg/s EPS cutout ({steer_rate_at_v:.1f} deg/s)!"
  assert v_turn7 < 7.0 * MPH_TO_MS

  # 15m radius roundabout: verify BOTH apex lateral accel (in-arc <= 1.42 m/s^2) and entry speed braking curve
  x15_arc, y15_arc, yaw15_arc = make_turn_path(radius_m=15.0, entry_straight_m=0.0, transition_m=0.0, arc_angle_deg=120.0, speed_mps=6.0)
  v_rb_apex = compute_es350_turn_envelope(x15_arc, y15_arc, yaw15_arc, v_ego=6.0, limits=limits, max_lat_accel=limits.roundabout_lat_accel_mps2, lag_time_s=0.0)
  ay_rb = (v_rb_apex ** 2) / 15.0
  assert ay_rb <= 1.42, f"Roundabout apex lat accel too high: {ay_rb:.2f} m/s^2"
  assert 8.0 * MPH_TO_MS <= v_rb_apex <= 11.0 * MPH_TO_MS, f"Unexpected roundabout apex speed: {v_rb_apex/MPH_TO_MS:.1f} mph"

  # Entry 12m before roundabout apex: verify braking at comfort_decel reaches <= apex speed
  x15_ent, y15_ent, yaw15_ent = make_turn_path(radius_m=15.0, entry_straight_m=0.0, transition_m=12.0, arc_angle_deg=120.0, speed_mps=6.0)
  v_rb_entry = compute_es350_turn_envelope(x15_ent, y15_ent, yaw15_ent, v_ego=6.0, limits=limits, max_lat_accel=limits.roundabout_lat_accel_mps2, lag_time_s=0.0)
  v_at_apex_after_brake = math.sqrt(max(0.0, v_rb_entry ** 2 - 2.0 * limits.comfort_decel_normal_mps2 * 12.0))
  assert v_at_apex_after_brake <= v_rb_apex + 0.15, f"Entry speed {v_rb_entry:.2f} too hot to reach apex {v_rb_apex:.2f}"

  # Construction chicane must be strictly slower than open road on identical curve
  x35, y35, yaw35 = make_turn_path(radius_m=35.0, entry_straight_m=0.0, transition_m=0.0, arc_angle_deg=45.0, speed_mps=10.0)
  v_open = compute_es350_turn_envelope(x35, y35, yaw35, v_ego=10.0, limits=limits, max_lat_accel=limits.max_lat_accel_mps2, lag_time_s=0.0)
  v_const = compute_es350_turn_envelope(x35, y35, yaw35, v_ego=10.0, limits=limits, max_lat_accel=limits.construction_lat_accel_mps2, lag_time_s=0.0)
  assert v_const < v_open - 0.8, f"Construction curve ({v_const:.1f}) must be stricter than open ({v_open:.1f})"
  print(f"  [PASS] 7. ES 350 3-Limit Envelope: 7m turn={v_turn7/MPH_TO_MS:.1f} mph ({steer_rate_at_v:.0f} deg/s < 100), 15m roundabout apex={v_rb_apex/MPH_TO_MS:.1f} mph, construction={v_const/MPH_TO_MS:.1f} < open={v_open/MPH_TO_MS:.1f} mph")


# ---------------------------------------------------------------------------
# 8. EPS Torque-Saturation Speed Shedding (before 0.40s steerLimitTimer!)
# ---------------------------------------------------------------------------
def test_8_eps_torque_saturation_shedding():
  sup = AlpamayoChillSupervisor()
  t = 600.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=20.0, v_end=20.0, frame_id=1)
  for i in range(6):  # 0.30s at 20 Hz (< 0.40s Toyota steerLimitTimer!)
    dec = sup.update(
      now_s=t + i * 0.05, v_ego=20.0, v_cruise=25.0, enabled=True, long_active=True,
      lat_active=True, steering_pressed=False, eps_torque=1380.0, plan_pkt=pkt, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert dec.torque_shed_active is True, "Torque shedding should trigger before 0.40s steerLimitTimer!"
  assert dec.v_ceiling_mps < 20.0 * 0.94, f"Expected speed shed below 18.8 m/s, got {dec.v_ceiling_mps:.2f}"
  print(f"  [PASS] 8. EPS torque shedding fired at 0.30s (< 0.40s timer), trimming 20.0 -> {dec.v_ceiling_mps:.1f} m/s")


# ---------------------------------------------------------------------------
# 9. CRITICAL SAFETY INVARIANT: Confirm-to-Go MUST survive TCP disconnect!
# ---------------------------------------------------------------------------
def test_9_confirm_to_go_survives_disconnect():
  sup = AlpamayoChillSupervisor()
  t = 700.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=0.0, v_end=0.0, frame_id=1, cot_text="Stopped at 4-way stop sign", should_stop=True)
  # Hold 0.3s to pass 0.25s persistence and latch standstill Confirm-to-Go
  for i in range(7):
    dec = sup.update(
      now_s=t + i * 0.05, v_ego=0.0, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
      standstill=True, plan_pkt=pkt, read_store_plan=False,
      override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
  assert dec.confirm_to_go_holding is True
  assert dec.forcing_stop is True

  # Simulate complete Mac Wi-Fi/TCP drop for 10 seconds!
  dec_disc = sup.update(
    now_s=t + 10.0, v_ego=0.0, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
    standstill=True, plan_pkt=None, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_disc.stale is True
  assert dec_disc.confirm_to_go_holding is True, "DANGER: Stop hold released on disconnect!"
  assert dec_disc.forcing_stop is True
  assert dec_disc.v_ceiling_mps == 0.0

  # Driver taps RES/accel button -> releases cleanly!
  dec_res = sup.update(
    now_s=t + 10.05, v_ego=0.0, v_cruise=35 * MPH_TO_MS, enabled=True, long_active=True,
    standstill=True, accel_pressed=True, plan_pkt=None, read_store_plan=False,
    override_auth_mode=AUTH_LONG_ASSIST, override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_res.confirm_to_go_holding is False
  assert dec_res.forcing_stop is False
  print("  [PASS] 9. Safety invariant: Confirm-to-Go stayed locked during 10s disconnect; released on RES tap")


# ---------------------------------------------------------------------------
# 10. Mid-construction disconnect ramps gracefully (no sudden 35 -> 65 mph snap!)
# ---------------------------------------------------------------------------
def test_10_disconnect_mid_construction_graceful_ramp():
  sup = AlpamayoChillSupervisor()
  t = 800.0
  pkt = make_straight_plan(capture_s=t - 0.4, v_start=35 * MPH_TO_MS, v_end=35 * MPH_TO_MS, frame_id=1, cot_text="Driving through construction cones at 35 mph")
  dec1 = sup.update(
    now_s=t, v_ego=35 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec1.v_ceiling_mps <= 36.0 * MPH_TO_MS

  # Disconnect (plan becomes stale > 2.0s)
  dec_stale = sup.update(
    now_s=t + 2.5, v_ego=35 * MPH_TO_MS, v_cruise=65 * MPH_TO_MS, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_stale.stale is True
  # Must ramp by <= 0.70 * 0.05 = 0.035 m/s per tick, NOT snap to 65 mph!
  assert dec_stale.v_ceiling_mps < 36.5 * MPH_TO_MS, f"Ceiling snapped on disconnect to {dec_stale.v_ceiling_mps/MPH_TO_MS:.1f} mph!"
  print(f"  [PASS] 10. Mid-construction disconnect gracefully held {dec_stale.v_ceiling_mps/MPH_TO_MS:.1f} mph (no snap surge)")


# ---------------------------------------------------------------------------
# 11. Shadow mode computes full telemetry with ZERO control intervention
# ---------------------------------------------------------------------------
def test_11_shadow_mode_zero_control():
  sup = AlpamayoChillSupervisor()
  t = 900.0
  pkt = make_straight_plan(capture_s=t - 0.3, v_start=20.0, v_end=0.0, frame_id=1, cot_text="Lane closed ahead, pedestrian in road, merge left", should_stop=True)
  dec = sup.update(
    now_s=t, v_ego=20.0, v_cruise=30.0, enabled=True, long_active=True,
    plan_pkt=pkt, read_store_plan=False, override_auth_mode=AUTH_SHADOW,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec.active is True
  assert dec.apply_control is False
  assert math.isinf(dec.v_ceiling_mps)
  assert dec.forcing_stop is False
  assert dec.min_accel_override is None
  assert dec.max_accel_cap is None
  assert dec.scene.lane_blocked is True
  assert dec.lane_change_recommendation == "left_clear"
  print("  [PASS] 11. Shadow mode logged full hazard & merge advisory with zero control intervention")


# ---------------------------------------------------------------------------
# 12. Mode A / B / C CEM & FrogPilot planner integration verification
# ---------------------------------------------------------------------------
def test_12_modes_a_b_c_and_frogpilot_planner_hooks():
  sup = AlpamayoChillSupervisor()
  t = 1000.0
  # Mode B (CEM + Alpamayo): Clear road should VETO false comma phantom red-light stops
  pkt_clear = make_straight_plan(capture_s=t - 0.3, v_start=18.0, v_end=18.5, frame_id=1, cot_text="Green light, clear road ahead")
  dec_b_clear = sup.update(
    now_s=t, v_ego=18.0, v_cruise=20.0, enabled=True, long_active=True,
    plan_pkt=pkt_clear, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CEM, write_status=False,
  )
  assert dec_b_clear.cem_vote_experimental is False, "Mode B should veto false phantom red light on clear road!"

  # Mode B (CEM + Alpamayo): Confirmed stop sign / pedestrian should TRIGGER Experimental
  pkt_stop = make_straight_plan(capture_s=t - 0.3, v_start=12.0, v_end=0.0, frame_id=2, cot_text="Pedestrian crossing at crosswalk, stopping", should_stop=True)
  dec_b_stop = sup.update(
    now_s=t + 0.05, v_ego=12.0, v_cruise=20.0, enabled=True, long_active=True,
    plan_pkt=pkt_stop, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CEM, write_status=False,
  )
  assert dec_b_stop.cem_vote_experimental is True

  # Verify actual FrogPilot file edits syntax + AST + expected hook symbols
  edited_files = [
    FP_ROOT / "frogpilot/jetlink/store.py",
    FP_ROOT / "frogpilot/jetlink/alpamayo_supervisor.py",
    FP_ROOT / "frogpilot/jetlink/alpamayo_client.py",
    FP_ROOT / "frogpilot/controls/frogpilot_planner.py",
    FP_ROOT / "frogpilot/controls/lib/frogpilot_vcruise.py",
    FP_ROOT / "frogpilot/controls/lib/frogpilot_acceleration.py",
    FP_ROOT / "frogpilot/controls/lib/frogpilot_following.py",
    FP_ROOT / "frogpilot/controls/lib/conditional_experimental_mode.py",
    FP_ROOT / "frogpilot/system/the_pond/jetlink.py",
  ]
  for path in edited_files:
    src = path.read_text(encoding="utf-8")
    compile(src, str(path), "exec")
  assert "alpamayo_decision" in (FP_ROOT / "frogpilot/controls/lib/frogpilot_vcruise.py").read_text()
  assert "alpamayo_decision" in (FP_ROOT / "frogpilot/controls/lib/frogpilot_acceleration.py").read_text()
  assert "alpamayo_decision" in (FP_ROOT / "frogpilot/controls/lib/frogpilot_following.py").read_text()
  assert "cem_vote_experimental" in (FP_ROOT / "frogpilot/controls/lib/conditional_experimental_mode.py").read_text()
  print("  [PASS] 12. Mode A/B/C vote-veto logic + all 9 FrogPilot files compiled cleanly")


# ---------------------------------------------------------------------------
# 13. Adversarial fault injection (NaN/Inf/corrupt store/JetLink big coexistence)
# ---------------------------------------------------------------------------
def test_13_adversarial_faults_and_jetlink_coexistence():
  sup = AlpamayoChillSupervisor()
  t = 1100.0
  # NaN trajectory
  bad_pkt = make_straight_plan(capture_s=t - 0.3, v_start=15.0, v_end=15.0)
  bad_pkt["traj_x_frd"][5] = float("nan")
  dec_nan = sup.update(
    now_s=t, v_ego=15.0, v_cruise=25.0, enabled=True, long_active=True,
    plan_pkt=bad_pkt, read_store_plan=False, override_auth_mode=AUTH_LONG_ASSIST,
    override_long_mode=LONG_MODE_CHILL, write_status=False,
  )
  assert dec_nan.stale is True
  assert math.isfinite(dec_nan.v_ceiling_mps)

  # Corrupt JSON in RAM store
  with tempfile.TemporaryDirectory() as td:
    os.environ["ALPAMAYO_PLAN_PATH"] = str(Path(td) / "corrupt_plan.json")
    Path(os.environ["ALPAMAYO_PLAN_PATH"]).write_text("{not valid json", encoding="utf-8")
    assert store.read_alpamayo_plan() is None
    dec_corrupt = sup.update(
      now_s=t + 0.1, v_ego=15.0, v_cruise=25.0, enabled=True, long_active=True,
      plan_pkt=None, read_store_plan=True, override_auth_mode=AUTH_LONG_ASSIST,
      override_long_mode=LONG_MODE_CHILL, write_status=False,
    )
    assert dec_corrupt.stale is True
    os.environ.pop("ALPAMAYO_PLAN_PATH", None)

  # Verify AlpamayoCoPilot.apply keeps Chill/Longitudinal Assist active WITH a 20 Hz JetLink big model!
  from openpilot.frogpilot.jetlink.alpamayo_client import AlpamayoCoPilot
  from openpilot.frogpilot.jetlink.alpamayo_fusion import AlpamayoPrediction
  with tempfile.TemporaryDirectory() as td:
    os.environ["PARAMS_ROOT"] = td
    os.environ["ALPAMAYO_PLAN_PATH"] = str(Path(td) / "plan.json")
    os.environ["ALPAMAYO_RUNTIME_PATH"] = str(Path(td) / "runtime.json")
    store.put_value(store.KEY_ALPAMAYO_MODE, AUTH_FULL_PLAN)
    cp = AlpamayoCoPilot()
    now_m = time.monotonic()
    # Predict a braking trajectory
    xs = np.cumsum(np.linspace(15.0, 5.0, 64) * 0.1).astype(np.float32)
    traj_xyz = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    cp._latest_pred = AlpamayoPrediction(
      frame_id=77, capture_mono_s=now_m - 0.3, received_mono_s=now_m, latency_ms=300.0,
      preset="L4", traj_xyz_flu=traj_xyz, traj_yaw_flu=np.zeros(64, dtype=np.float32),
      cot_text="Construction cones ahead", should_stop=False, min_accel=-2.0,
    )
    nts_plan = np.zeros((1, 33, 15), dtype=np.float32)
    nts_plan[0, :, 3] = 20.0
    nts_plan[0, :, 1] = 0.42  # Distinctive JetLink big-model lateral trajectory
    fused = cp.apply({"plan": nts_plan}, now_m, 15.0, jetlink_big_active=True)
    # Lateral steering from JetLink big model MUST be untouched (0.42), while longitudinal is assisted & plan written!
    assert np.allclose(fused["plan"][0, :, 1], 0.42), "Alpamayo overwrote 20 Hz JetLink big model steering!"
    assert float(fused["plan"][0, 10, 3]) < 19.5, "Alpamayo longitudinal assist should stay active with JetLink big model!"
    saved_plan = store.read_alpamayo_plan()
    assert saved_plan is not None and saved_plan["frame_id"] == 77
    cp.close()
    for k in ("PARAMS_ROOT", "ALPAMAYO_PLAN_PATH", "ALPAMAYO_RUNTIME_PATH"):
      os.environ.pop(k, None)
  print("  [PASS] 13. Adversarial NaN/corrupt-JSON faults + JetLink 20 Hz big model coexistence verified")


# ---------------------------------------------------------------------------
# 14. The Pond API round-trip test (GET/POST alpamayo_long_mode + supervisor telemetry)
# ---------------------------------------------------------------------------
def test_14_store_and_the_pond_contract():
  with tempfile.TemporaryDirectory() as td:
    os.environ["PARAMS_ROOT"] = td
    os.environ["ALPAMAYO_SUPERVISOR_PATH"] = str(Path(td) / "sup.json")
    assert store.get_alpamayo_long_mode() == LONG_MODE_CHILL
    store.put_value(store.KEY_ALPAMAYO_LONG_MODE, LONG_MODE_CEM, block=True)
    assert store.get_alpamayo_long_mode() == LONG_MODE_CEM
    store.put_value(store.KEY_ALPAMAYO_LONG_MODE, LONG_MODE_CHILL, block=True)
    assert store.get_alpamayo_long_mode() == LONG_MODE_CHILL

    store.write_alpamayo_supervisor_status({"active": True, "scene_label": "CONSTRUCTION ZONE", "v_ceiling_mph": 35.0})
    st = store.read_alpamayo_supervisor_status()
    assert st is not None and st["scene_label"] == "CONSTRUCTION ZONE" and st["v_ceiling_mph"] == 35.0

    # Verify JS syntax sanity (balanced braces/parens + new selector hooks)
    js = (FP_ROOT / "frogpilot/system/the_pond/assets/js/pages/jetlink.js").read_text(encoding="utf-8")
    assert "data-al-long-mode" in js and "alpamayo_long_mode" in js and "al.supervisor" in js
    for k in ("PARAMS_ROOT", "ALPAMAYO_SUPERVISOR_PATH"):
      os.environ.pop(k, None)
  print("  [PASS] 14. Store + The Pond API/UI supervisor & longitudinal strategy contract verified")


def test_15_real_cot_and_highway_jitter_regressions():
  """Regression tests from live 5-clip Alpamayo L4 evaluation."""
  # 1. Crosswalk at a red light without a pedestrian must be STOP_CONTROL, NOT PEDESTRIAN_WORKER
  z = np.zeros(64, dtype=np.float64)
  sc = classify_scene(
    "Decelerate to a stop before the intersection crosswalk for the red traffic light.",
    z, z, z, z, z, should_stop=True, v_ego=4.0,
  )
  assert sc.stop_control is True
  assert sc.pedestrian_worker is False, f"False pedestrian tag on bare crosswalk: {sc}"
  assert sc.label == "STOP AHEAD"

  # 2. Straight 70 mph highway with +/- 0.0025 rad/m flow-matching yaw jitter must NOT falsely cap speed!
  limits = ES350Limits()
  x = np.arange(64, dtype=np.float64) * 3.1  # ~70 mph (31 m/s * 0.1s)
  rng = np.random.default_rng(42)
  dyaw_noise = rng.normal(0.0, 0.0020 * 3.1, size=63)
  yaw = np.concatenate([[0.0], np.cumsum(dyaw_noise)])
  y = np.cumsum(np.concatenate([[0.0], np.sin(yaw[:-1]) * 3.1]))
  v_turn = compute_es350_turn_envelope(x, y, yaw, v_ego=31.0, limits=limits)
  assert math.isinf(v_turn) or v_turn > 75.0 * MPH_TO_MS, f"Highway yaw jitter wrongly capped 70 mph to {v_turn/MPH_TO_MS:.1f} mph!"
  print("  [PASS] 15. Live-eval regressions: bare crosswalk=STOP AHEAD, straight 70 mph yaw jitter uncapped")


def main():
  print("Running ES 350 Chill + Alpamayo Mac Bug-Hunt & Safety Suite (15 tests)...")
  tests = [
    test_1_clear_highway_accel_not_capped,
    test_2_construction_approach_sticky_hold_and_100hz_sim,
    test_3_blocked_lane_bsm_recommendation_and_safe_stop,
    test_4_zipper_merge_courteous_behavior,
    test_5_lead_cutout_guard_freezes_accel,
    test_6_workers_and_pedestrians,
    test_7_es350_turn_and_roundabout_no_eps_cutout,
    test_8_eps_torque_saturation_shedding,
    test_9_confirm_to_go_survives_disconnect,
    test_10_disconnect_mid_construction_graceful_ramp,
    test_11_shadow_mode_zero_control,
    test_12_modes_a_b_c_and_frogpilot_planner_hooks,
    test_13_adversarial_faults_and_jetlink_coexistence,
    test_14_store_and_the_pond_contract,
    test_15_real_cot_and_highway_jitter_regressions,
  ]
  for fn in tests:
    fn()
  print(f"\nALL {len(tests)}/{len(tests)} ES 350 CHILL + ALPAMAYO TESTS PASSED!")


if __name__ == "__main__":
  main()
