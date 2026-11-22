"""ES 350 Chill-First + Alpamayo 2 Edge Semantic Speed, Construction & Safety Supervisor.

Runs at 20 Hz inside `FrogPilotPlanner` (pure Python + NumPy, zero C++ recompiles),
so it works identically across ALL FrogPilot models (`v1`–`v10`) AND ALL JetLink
20 Hz big models.

Core architecture (`Mode A — Chill + Alpamayo`, default):
  - Keeps FrogPilot Normal/Chill (`mpc.mode = 'acc'`) as the base longitudinal
    controller for rock-solid radar following and zero comma-model phantom braking.
  - Consumes the latest Alpamayo 2 Edge 6.4 s trajectory + CoT reasoning from
    RAM (`/dev/shm/alpamayo_plan.json`), continuously latency-compensating it at 20 Hz.
  - Enforces a constant-deceleration look-ahead speed ceiling for:
      * Construction zones, cone corridors, lane shifts, temporary speed signs
      * Blocked lanes & zipper merges (slows/stops safely + BSM lane-change recommendation;
        NEVER initiates an automatic lane change)
      * Workers, flaggers, pedestrians, and road hazards
      * Highway ramps, tight turns, and roundabouts within the 2019 Lexus ES 350's
        exact 3 EPS limits (`a_y <= 1.55 m/s^2`, `|d(steer)/dt| <= 80 deg/s`,
        and pre-saturation torque speed shedding before `0.40 s` `steerLimitTimer`)
      * Lead-car cut-out protection (freezes acceleration when a lead darts out in a
        construction/blocked-lane scene until a fresh Alpamayo frame confirms clear)
      * Non-lead semantic stops (stop signs, red lights, flaggers, blocked lanes) via
        FrogPilot's native `forcingStop` + `forcingStopLength` + sticky Confirm-to-Go
        `holding_stop` (which NEVER releases on a Wi-Fi/TCP disconnect!)
  - Also supports Mode B (`CEM + Alpamayo` vote/veto) and Mode C (`Experimental + Alpamayo`)
    so all 3 strategies can be A/B benchmarked on the exact same routes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import time
from typing import Any

import numpy as np

from openpilot.frogpilot.jetlink import store

ALPAMAYO_DT = 0.1
MAX_PLAN_AGE_S = 2.0
MPH_TO_MS = 0.44704
MS_TO_MPH = 1.0 / MPH_TO_MS

# Longitudinal integration strategies selectable in The Pond
LONG_MODE_CHILL = 0        # Mode A (Default): Chill (acc) + Alpamayo ceiling/stop/construction authority
LONG_MODE_CEM = 1          # Mode B: FrogPilot CEM with Alpamayo vote/veto + ceiling/safety
LONG_MODE_EXP = 2          # Mode C: Full Experimental (blended) + Alpamayo safety ceiling/stop guard

# Alpamayo authority modes (matching store.ALPAMAYO_MODES)
AUTH_OFF = 0
AUTH_SHADOW = 1
AUTH_LONG_ASSIST = 2
AUTH_FULL_PLAN = 3

# Compiled CoT hazard regexes (fast < 0.05 ms per frame)
_RE_CONSTRUCTION = re.compile(
  r"\b(construction|cone|cones|barrel|barrels|pylon|pylons|work\s*zone|road\s*work|roadwork|"
  r"detour|lane\s*shift|shifted\s+lane|jersey\s*barrier|barricade|arrow\s*board|narrow\s*lane|"
  r"temporary\s+lane|work\s*area|orange\s+cone)\b",
  re.IGNORECASE,
)
_RE_LANE_BLOCKED = re.compile(
  r"\b(lane\s+(?:is\s+)?(?:closed|blocked|obstructed|ending|ends)|blocked\s+lane|"
  r"blocking\s+(?:the|my|our|this|current)\s+lane|road\s+(?:is\s+)?blocked|"
  r"obstruction\s+ahead|work\s+truck\s+blocking|stopped\s+truck\s+in\s+lane|"
  r"must\s+merge|forced\s+merge|lane\s+closure)\b",
  re.IGNORECASE,
)
_RE_MERGING = re.compile(
  r"\b(merg(?:e|ing|er)|zipper|cut(?:ting)?\s+in|yield\s+to\s+merg|lane\s+ends|"
  r"merging\s+traffic|entering\s+from\s+(?:the\s+)?(?:left|right)|on-?ramp\s+traffic)\b",
  re.IGNORECASE,
)
_RE_PEDESTRIAN_WORKER = re.compile(
  r"\b(pedestrian|pedestrians|worker|workers|construction\s+worker|flagger|flagman|"
  r"person\s+(?:walking|crossing|standing|in|near)|people\s+(?:walking|crossing)|"
  r"(?:pedestrian|person|people)\s+in\s+(?:the\s+)?crosswalk|cyclist|bicyclist|bicycle|"
  r"runner|jogger|debris|road\s+hazard|object\s+in\s+(?:the\s+)?road)\b",
  re.IGNORECASE,
)
_RE_STOP_CONTROL = re.compile(
  r"\b(stop\s*sign|all-?way\s+stop|four-?way\s+stop|4-?way\s+stop|red\s+(?:traffic\s+)?light|"
  r"red\s+signal|stop\s+line|flagger\s+(?:holding\s+)?stop|stop\s+paddle|"
  r"come\s+to\s+a\s+(?:full\s+|complete\s+)?stop|stopping\s+for\s+(?:the\s+)?(?:red|stop|pedestrian|flagger))\b",
  re.IGNORECASE,
)
_RE_ROUNDABOUT_RAMP = re.compile(
  r"\b(roundabout|traffic\s+circle|rotary|exit\s+ramp|off-?ramp|on-?ramp|"
  r"sharp\s+(?:left|right)?\s*turn|tight\s+(?:left|right)?\s*turn|hairpin|u-?turn)\b",
  re.IGNORECASE,
)
_RE_MERGE_LEFT = re.compile(
  r"\b((?:merge|shift|move|change|pass)\s+(?:to\s+the\s+)?left|left\s+lane\s+is\s+open)\b",
  re.IGNORECASE,
)
_RE_MERGE_RIGHT = re.compile(
  r"\b((?:merge|shift|move|change|pass)\s+(?:to\s+the\s+)?right|right\s+lane\s+is\s+open)\b",
  re.IGNORECASE,
)
_RE_SPEED_MPH = re.compile(
  r"(?:speed\s+limit(?:\s+(?:is|of|drops?\s+to|reduced\s+to))?\s*|posted\s+|zone\s+|slow(?:ing)?\s+to\s+)(\d{1,2})\s*mph\b"
  r"|\b(\d{1,2})\s*mph\s+(?:work\s*zone|construction|speed\s+limit|limit|zone|ramp|advisory)\b",
  re.IGNORECASE,
)


@dataclass(frozen=True)
class ES350Limits:
  """Verified hardware envelope for 2019 Lexus ES 350 (`LEXUS_ES_TSS2`)."""
  wheelbase_m: float = 2.87
  steer_ratio: float = 16.0
  steer_max_torque: float = 1500.0
  max_lat_accel_mps2: float = 1.55              # Safe margin under ES 350 ~2.00 m/s^2 EPS ceiling
  construction_lat_accel_mps2: float = 1.15     # Tighter budget in narrow cone corridors / lane shifts
  roundabout_lat_accel_mps2: float = 1.40       # Smooth roundabout cornering
  max_steer_rate_deg_s: float = 76.0            # 24% safety margin below Toyota 100 deg/s EPS cutout!
  torque_shed_eps_thresh: float = 1320.0        # 88% of STEER_MAX (shed speed before 0.40s timer!)
  torque_shed_delay_s: float = 0.15
  accel_min_mps2: float = -3.5                  # Openpilot ACCEL_MIN emergency/stop authority
  comfort_decel_normal_mps2: float = 1.35       # Gentle curves / highway ramps
  comfort_decel_construction_mps2: float = 1.85 # Construction / lane shift / merge slowdown
  comfort_decel_urgent_mps2: float = 2.75       # Blocked lane / worker / pedestrian / cut-out
  v6_low_speed_max_accel_mps2: float = 1.15     # Prevents gas V6 ES 350 surge-brake yo-yoing < 18 mph
  construction_max_accel_mps2: float = 0.85     # Calm acceleration inside construction zones
  merge_max_accel_mps2: float = 0.65            # Courteous acceleration during zipper merges
  construction_hold_s: float = 5.5              # Sticky hold between cone clusters (no speed yo-yo)
  blocked_lane_hold_s: float = 3.0
  merge_hold_s: float = 3.5
  pedestrian_hold_s: float = 2.5
  cutout_hold_s: float = 1.8                    # Hold accel <= 0 if lead darts out in a hazard scene
  ceiling_ramp_up_mps2: float = 0.85            # Gentle speed recovery exiting construction (~1.9 mph/s)
  stale_ramp_up_mps2: float = 0.70              # Graceful ramp back to Chill on disconnect


@dataclass(frozen=True)
class SceneAssessment:
  """Semantic + kinematic hazard classification for the current Alpamayo frame."""
  construction: bool = False
  lane_blocked: bool = False
  merging: bool = False
  pedestrian_worker: bool = False
  stop_control: bool = False
  roundabout_turn: bool = False
  advisory_speed_mps: float | None = None
  recommended_lane_change: str = "none"   # "none" | "left" | "right"
  severity: int = 0                       # 0=clear, 1=advisory/curve, 2=construction/merge, 3=urgent/stop
  label: str = "CLEAR"
  tags: tuple[str, ...] = ()


@dataclass
class SupervisorDecision:
  """20 Hz planner outputs consumed by FrogPilotVCruise, Acceleration, Following, and CEM."""
  active: bool = False
  apply_control: bool = False             # False in OFF or SHADOW mode
  stale: bool = False
  long_mode: int = LONG_MODE_CHILL
  v_ceiling_mps: float = float("inf")
  turn_envelope_mps: float = float("inf")
  min_accel_override: float | None = None # Unlocks progressive braking below Chill CRUISE_MIN_ACCEL
  max_accel_cap: float | None = None      # Caps V6 surge in construction / merge / cut-out
  t_follow_offset_s: float = 0.0          # Extra following gap in construction / merge / workers
  jerk_scale: float = 1.0                 # >1.0 softens V6 stop-and-go jerk
  forcing_stop: bool = False
  forcing_stop_length_m: float = 0.0
  confirm_to_go_holding: bool = False
  lane_change_recommendation: str = "none" # "none" | "left_clear" | "left_bsm_wait" | "right_clear" | "right_bsm_wait"
  cutout_guard_active: bool = False
  torque_shed_active: bool = False
  cem_vote_experimental: bool | None = None  # For Mode B (CEM + Alpamayo): True=trigger, False=veto, None=abstain
  scene: SceneAssessment = field(default_factory=SceneAssessment)
  age_ms: float = 0.0
  cot_text: str = ""

  def to_status_dict(self) -> dict[str, Any]:
    return {
      "active": self.active,
      "apply_control": self.apply_control,
      "stale": self.stale,
      "long_mode": store.ALPAMAYO_LONG_MODES[self.long_mode],
      "scene_label": self.scene.label,
      "scene_tags": list(self.scene.tags),
      "severity": self.scene.severity,
      "v_ceiling_mph": round(self.v_ceiling_mps * MS_TO_MPH, 1) if math.isfinite(self.v_ceiling_mps) else None,
      "turn_envelope_mph": round(self.turn_envelope_mps * MS_TO_MPH, 1) if math.isfinite(self.turn_envelope_mps) else None,
      "min_accel_override": round(self.min_accel_override, 2) if self.min_accel_override is not None else None,
      "max_accel_cap": round(self.max_accel_cap, 2) if self.max_accel_cap is not None else None,
      "t_follow_offset_s": round(self.t_follow_offset_s, 2),
      "forcing_stop": self.forcing_stop,
      "forcing_stop_length_m": round(self.forcing_stop_length_m, 1),
      "confirm_to_go_holding": self.confirm_to_go_holding,
      "lane_change_recommendation": self.lane_change_recommendation,
      "cutout_guard_active": self.cutout_guard_active,
      "torque_shed_active": self.torque_shed_active,
      "age_ms": round(self.age_ms, 1),
      "cot_text": self.cot_text,
    }


def classify_scene(
  cot_text: str,
  x_rel: np.ndarray,
  y_rel: np.ndarray,
  v_rel: np.ndarray,
  a_rel: np.ndarray,
  yaw_rel: np.ndarray,
  *,
  nts_lat_div_3s_m: float = 0.0,
  should_stop: bool = False,
  v_ego: float = 0.0,
) -> SceneAssessment:
  """Classify semantic road hazards from Alpamayo CoT text + trajectory kinematics."""
  text = (cot_text or "").strip()

  construction = bool(_RE_CONSTRUCTION.search(text))
  lane_blocked = bool(_RE_LANE_BLOCKED.search(text))
  merging = bool(_RE_MERGING.search(text))
  pedestrian_worker = bool(_RE_PEDESTRIAN_WORKER.search(text))
  stop_control = bool(_RE_STOP_CONTROL.search(text))
  roundabout_turn = bool(_RE_ROUNDABOUT_RAMP.search(text))

  # Kinematic cross-checks (catch hazards even if CoT uses unexpected wording)
  min_a = float(np.min(a_rel[:30])) if len(a_rel) >= 10 else 0.0
  max_abs_yaw = float(np.max(np.abs(yaw_rel))) if len(yaw_rel) else 0.0
  y_3s = float(y_rel[min(30, len(y_rel) - 1)]) if len(y_rel) else 0.0

  # Large lateral divergence vs comma model (>1.25m) while braking indicates blocked lane / cone shift
  if abs(nts_lat_div_3s_m) >= 1.25 and (min_a <= -1.2 or should_stop) and v_ego > 2.0:
    lane_blocked = True

  # Large heading change (> 35 deg) over 6.4s implies turn / roundabout / tight ramp
  if max_abs_yaw >= math.radians(35.0):
    roundabout_turn = True

  # Extract posted / work-zone advisory speed from CoT if explicitly stated
  advisory_speed_mps: float | None = None
  m_spd = _RE_SPEED_MPH.search(text)
  if m_spd:
    raw_mph = int(m_spd.group(1) or m_spd.group(2))
    if 10 <= raw_mph <= 80:
      advisory_speed_mps = raw_mph * MPH_TO_MS

  # Merge / lane-change recommendation direction (FRD: -Y is left, +Y is right)
  rec_dir = "none"
  if lane_blocked or (construction and abs(y_3s) >= 1.6):
    if _RE_MERGE_LEFT.search(text):
      rec_dir = "left"
    elif _RE_MERGE_RIGHT.search(text):
      rec_dir = "right"
    elif y_3s <= -0.75:
      rec_dir = "left"
    elif y_3s >= 0.75:
      rec_dir = "right"

  tags: list[str] = []
  if lane_blocked:
    tags.append("LANE_BLOCKED")
  if construction:
    tags.append("CONSTRUCTION")
  if merging:
    tags.append("MERGING")
  if pedestrian_worker:
    tags.append("PEDESTRIAN_WORKER")
  if stop_control or should_stop:
    tags.append("STOP_CONTROL")
  if roundabout_turn:
    tags.append("TURN_RAMP")

  if lane_blocked or pedestrian_worker or stop_control or should_stop:
    severity = 3
  elif construction or merging:
    severity = 2
  elif roundabout_turn or advisory_speed_mps is not None:
    severity = 1
  else:
    severity = 0

  if lane_blocked:
    label = f"LANE BLOCKED — MERGE {rec_dir.upper()}" if rec_dir != "none" else "LANE BLOCKED"
  elif pedestrian_worker:
    label = "WORKERS / PEDESTRIAN"
  elif stop_control or should_stop:
    label = "STOP AHEAD"
  elif construction and merging:
    label = "CONSTRUCTION MERGE"
  elif construction:
    label = "CONSTRUCTION ZONE"
  elif merging:
    label = "ZIPPER MERGE"
  elif roundabout_turn:
    label = "TURN / RAMP LIMIT"
  else:
    label = "CLEAR"

  return SceneAssessment(
    construction=construction,
    lane_blocked=lane_blocked,
    merging=merging,
    pedestrian_worker=pedestrian_worker,
    stop_control=stop_control,
    roundabout_turn=roundabout_turn,
    advisory_speed_mps=advisory_speed_mps,
    recommended_lane_change=rec_dir,
    severity=severity,
    label=label,
    tags=tuple(tags),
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
  lag_time_s: float = 0.6,
) -> float:
  """Compute the highest safe entry speed (m/s) honoring ALL ES 350 EPS constraints:
    1. Lateral acceleration limit: v^2 * |kappa| <= max_lat_accel (1.55 normal, 1.15 construction)
    2. Steering wheel rate limit:  |d(steer_deg)/dt| <= 80 deg/s (safely below Toyota 100 deg/s cutout!)
    3. Constant-deceleration look-ahead braking curve so the ES 350 slows BEFORE turn-in.
  """
  if len(x_pts) < 4:
    return float("inf")

  ay_lim = max_lat_accel if max_lat_accel is not None else limits.max_lat_accel_mps2
  a_dec = comfort_decel if comfort_decel is not None else limits.comfort_decel_normal_mps2

  dx = np.diff(x_pts)
  dy = np.diff(y_pts)
  ds = np.hypot(dx, dy)
  # Forward cumulative arc distance from current pose
  s_cum = np.concatenate([[0.0], np.cumsum(ds)])
  dyaw = np.diff(np.unwrap(yaw_pts))

  # Filter stationary / noisy micro-steps (< 0.25 m) so stopped points don't create bogus curvature
  valid = ds >= 0.25
  if not np.any(valid):
    return float("inf")

  kappa_raw = np.zeros_like(ds, dtype=np.float64)
  kappa_raw[valid] = np.clip(dyaw[valid] / ds[valid], -0.25, 0.25)

  # Smooth curvature over a 5-step (~0.5 s) window to reject single-step flow-matching yaw jitter
  # (prevents false highway speed caps at 70 mph and false turn dips, while preserving real turns!)
  if len(kappa_raw) >= 5:
    kernel = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
    kappa = np.convolve(np.pad(kappa_raw, (2, 2), mode="edge"), kernel, mode="valid")
  else:
    kappa = kappa_raw

  # Steering wheel angle at each arc segment: atan(kappa * wheelbase) * steer_ratio (degrees)
  steer_deg = np.degrees(np.arctan(kappa * limits.wheelbase_m)) * limits.steer_ratio

  # 1) Lateral acceleration speed limit per segment
  # Ignore micro-jitter curvature |kappa| < 0.004 (R > 250 m: gentle highway sweep / lane-keep noise)
  abs_k = np.abs(kappa)
  v_lat = np.where(abs_k >= 0.004, np.sqrt(ay_lim / np.maximum(abs_k, 1e-4)), 100.0)

  # 2) Steering-wheel rate speed limit per segment (sustained >= 0.3s ramp, matching Toyota 0.18s EPS window!)
  v_rate = np.full_like(v_lat, 100.0)
  span = 3 if len(steer_deg) >= 6 else 1
  if len(steer_deg) > span:
    s_mid = 0.5 * (s_cum[:-1] + s_cum[1:])
    d_steer = np.abs(steer_deg[span:] - steer_deg[:-span])
    ds_span = np.maximum(s_mid[span:] - s_mid[:-span], 0.5)
    deg_per_m = d_steer / ds_span
    peak_k = float(np.max(abs_k))
    # Enforce whenever turn is meaningful (peak |kappa| > 0.025 -> R < 40 m) & real ramp (> 5 deg/m)
    turn_mask = (peak_k > 0.025) & (deg_per_m > 5.0)
    v_rate_seg = np.where(turn_mask, limits.max_steer_rate_deg_s / np.maximum(deg_per_m, 1e-4), 100.0)
    v_rate[:-span] = np.minimum(v_rate[:-span], v_rate_seg)
    v_rate[span:] = np.minimum(v_rate[span:], v_rate_seg)

  v_seg_max = np.minimum(v_lat, v_rate)
  # Only evaluate valid moving segments
  v_seg_max = np.where(valid, v_seg_max, 100.0)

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

  # Keep only points at or ahead of now (t_orig >= dt_shift)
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
  v_rel = np.maximum(0.0, np.hypot(vx, vy))
  # Signed forward velocity sanity (don't treat reverse noise as forward speed)
  v_rel = np.where(vx < -0.5, 0.0, v_rel)
  a_rel = np.clip(np.gradient(v_rel, ALPAMAYO_DT), -6.5, 4.5)

  return x_rel, y_rel, v_rel, a_rel, yaw_rel, age_s


class AlpamayoChillSupervisor:
  """Stateful 20 Hz supervisor pairing Normal/Chill (`acc`) with Alpamayo 2 Edge."""

  def __init__(self, limits: ES350Limits | None = None, dt: float = 0.05):
    self.limits = limits or ES350Limits()
    self.dt = float(dt)

    # Cached settings (polled at 1 Hz to avoid filesystem overhead at 20 Hz)
    self._last_poll_s = -10.0
    self._auth_mode = AUTH_OFF
    self._long_mode = LONG_MODE_CHILL

    # Sticky scene hysteresis timers
    self._construction_timer = 0.0
    self._blocked_timer = 0.0
    self._merge_timer = 0.0
    self._pedestrian_timer = 0.0
    self._last_rec_dir = "none"
    self._last_advisory_speed_mps: float | None = None

    # Smooth ceiling state (fast attack, gentle release)
    self._smoothed_ceiling_mps: float | None = None
    self._prev_lead_present = False
    self._cutout_timer = 0.0
    self._cutout_frame_id: int | None = None
    self._last_frame_id: int | None = None
    self._last_min_accel_cmd = 0.0

    # EPS torque-saturation shedding
    self._torque_sat_timer = 0.0

    # Sticky Confirm-to-Go hold state (NEVER auto-releases on disconnect!)
    self._forcing_stop_active = False
    self._forcing_stop_dist_m = 0.0
    self._confirm_to_go_holding = False
    self._driver_stop_override = False
    self._stop_confirm_timer = 0.0

    # Status write throttle
    self._last_status_write_s = -10.0
    self.last_decision = SupervisorDecision()

  def reset(self) -> None:
    self._construction_timer = 0.0
    self._blocked_timer = 0.0
    self._merge_timer = 0.0
    self._pedestrian_timer = 0.0
    self._last_rec_dir = "none"
    self._last_advisory_speed_mps = None
    self._smoothed_ceiling_mps = None
    self._cutout_timer = 0.0
    self._cutout_frame_id = None
    self._torque_sat_timer = 0.0
    self._forcing_stop_active = False
    self._forcing_stop_dist_m = 0.0
    self._confirm_to_go_holding = False
    self._driver_stop_override = False
    self._stop_confirm_timer = 0.0

  def _poll_settings(self, now_s: float, *, override_auth_mode: int | None = None, override_long_mode: int | None = None) -> None:
    if override_auth_mode is not None:
      self._auth_mode = int(override_auth_mode)
    if override_long_mode is not None:
      self._long_mode = int(override_long_mode)
    if override_auth_mode is not None and override_long_mode is not None:
      return
    if now_s - self._last_poll_s >= 1.0:
      self._last_poll_s = now_s
      if override_auth_mode is None:
        self._auth_mode = store.get_alpamayo_mode()
      if override_long_mode is None:
        self._long_mode = store.get_alpamayo_long_mode()

  def _update_torque_shedding(self, lat_active: bool, steering_pressed: bool, eps_torque: float) -> float:
    """Return speed-shedding multiplier in [0.78, 1.0] if ES 350 EPS torque nears saturation."""
    if lat_active and not steering_pressed and abs(eps_torque) >= self.limits.torque_shed_eps_thresh:
      self._torque_sat_timer = min(self._torque_sat_timer + self.dt, 2.0)
    else:
      self._torque_sat_timer = max(self._torque_sat_timer - self.dt * 2.0, 0.0)

    if self._torque_sat_timer >= self.limits.torque_shed_delay_s:
      excess = min((self._torque_sat_timer - self.limits.torque_shed_delay_s) / 0.6, 1.0)
      return 0.92 - 0.14 * excess  # 0.92 -> 0.78
    return 1.0

  def _recommend_lane_change(
    self,
    direction: str,
    left_bsm: bool,
    right_bsm: bool,
    lane_width_left: float,
    lane_width_right: float,
  ) -> str:
    """Purely advisory lane-change recommendation gated by ES 350 BSM + lane width (NEVER auto-steers!)."""
    if direction == "left":
      if left_bsm:
        return "left_bsm_wait"
      if lane_width_left > 0.0 and lane_width_left < 2.2:
        return "left_bsm_wait"
      return "left_clear"
    if direction == "right":
      if right_bsm:
        return "right_bsm_wait"
      if lane_width_right > 0.0 and lane_width_right < 2.2:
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
    model_v2_x: np.ndarray | None = None,
    model_v2_y: np.ndarray | None = None,
    model_v2_yaw: np.ndarray | None = None,
    plan_pkt: dict[str, Any] | None = None,
    read_store_plan: bool = True,
    override_auth_mode: int | None = None,
    override_long_mode: int | None = None,
    write_status: bool = True,
  ) -> SupervisorDecision:
    """Evaluate 20 Hz Chill + Alpamayo speed/construction/turn/stop decisions."""
    self._poll_settings(now_s, override_auth_mode=override_auth_mode, override_long_mode=override_long_mode)

    if not enabled:
      self.reset()
      self._prev_lead_present = lead_present
      dec = SupervisorDecision(active=False, apply_control=False, long_mode=self._long_mode)
      self.last_decision = dec
      return dec

    # Driver Confirm-to-Go override clears any active stop hold immediately
    driver_override = bool(gas_pressed or accel_pressed)
    if driver_override:
      if self._forcing_stop_active or self._confirm_to_go_holding:
        self._driver_stop_override = True
      self._forcing_stop_active = False
      self._forcing_stop_dist_m = 0.0
      self._confirm_to_go_holding = False
      self._stop_confirm_timer = 0.0

    # Local 20 Hz ES 350 turn envelope ALWAYS protects against EPS cutout, even if Alpamayo is off/stale
    local_turn_v = float("inf")
    if model_v2_x is not None and model_v2_y is not None and model_v2_yaw is not None:
      local_turn_v = compute_es350_turn_envelope(
        np.asarray(model_v2_x, dtype=np.float64),
        np.asarray(model_v2_y, dtype=np.float64),
        np.asarray(model_v2_yaw, dtype=np.float64),
        v_ego,
        self.limits,
        max_lat_accel=(self.limits.construction_lat_accel_mps2 if self._construction_timer > 0.0 else self.limits.max_lat_accel_mps2),
      )

    # EPS live torque-saturation shedding
    shed_mult = self._update_torque_shedding(lat_active, steering_pressed, eps_torque)
    torque_shed_active = shed_mult < 0.999

    if self._auth_mode == AUTH_OFF:
      self._prev_lead_present = lead_present
      dec = SupervisorDecision(
        active=False,
        apply_control=False,
        long_mode=self._long_mode,
        turn_envelope_mps=local_turn_v,
        torque_shed_active=torque_shed_active,
      )
      self.last_decision = dec
      return dec

    apply_control = (self._auth_mode in (AUTH_LONG_ASSIST, AUTH_FULL_PLAN)) and long_active

    # Load latest Alpamayo plan packet from RAM store if not explicitly injected
    pkt = plan_pkt if plan_pkt is not None else (store.read_alpamayo_plan() if read_store_plan else None)
    shifted = _time_shift_frd_plan(pkt, now_s) if isinstance(pkt, dict) else None

    # --- CASE 1: Alpamayo missing or STALE (> 2.0s) ---
    if shifted is None:
      # Count down timers gracefully
      self._construction_timer = max(0.0, self._construction_timer - self.dt)
      self._blocked_timer = max(0.0, self._blocked_timer - self.dt)
      self._merge_timer = max(0.0, self._merge_timer - self.dt)
      self._pedestrian_timer = max(0.0, self._pedestrian_timer - self.dt)
      self._cutout_timer = max(0.0, self._cutout_timer - self.dt)

      # CRITICAL SAFETY INVARIANT: If stopped and waiting for Confirm-to-Go, NEVER release on disconnect!
      if self._confirm_to_go_holding and not driver_override:
        v_ceil = 0.0
        f_stop = True
        f_dist = 0.0
      else:
        f_stop = False
        f_dist = 0.0
        # Graceful speed ramp back up toward v_cruise (never snap-surge inside a construction zone!)
        if self._smoothed_ceiling_mps is not None and self._smoothed_ceiling_mps < v_cruise:
          self._smoothed_ceiling_mps = min(v_cruise, self._smoothed_ceiling_mps + self.limits.stale_ramp_up_mps2 * self.dt)
          v_ceil = self._smoothed_ceiling_mps
        else:
          v_ceil = v_cruise

      # Keep local ES 350 turn envelope active even when Alpamayo is stale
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
        v_ceiling_mps=v_ceil if apply_control else float("inf"),
        turn_envelope_mps=local_turn_v,
        max_accel_cap=(0.6 if self._construction_timer > 0.0 else None) if apply_control else None,
        forcing_stop=f_stop if apply_control else False,
        forcing_stop_length_m=f_dist,
        confirm_to_go_holding=self._confirm_to_go_holding,
        torque_shed_active=torque_shed_active,
        scene=SceneAssessment(label="ALPAMAYO STALE — HOLD" if self._confirm_to_go_holding else "ALPAMAYO STALE"),
        age_ms=age_ms,
      )
      self.last_decision = dec
      self._maybe_write_status(now_s, dec, write_status)
      return dec

    # --- CASE 2: Fresh Alpamayo trajectory available ---
    x_rel, y_rel, v_rel, a_rel, yaw_rel, age_s = shifted
    frame_id = int(pkt.get("frame_id", -1))
    cot_text = str(pkt.get("cot_text", "") or "")
    pkt_should_stop = bool(pkt.get("should_stop", False))
    nts_lat_div = float(pkt.get("nts_lat_div_3s_m", 0.0) or 0.0)

    # Determine if trajectory itself plans a stop within its horizon
    stop_indices = np.where(v_rel < 0.35)[0]
    traj_stop_dist_m = float(x_rel[stop_indices[0]]) if len(stop_indices) > 0 else None
    traj_wants_stop = bool(pkt_should_stop or (traj_stop_dist_m is not None and traj_stop_dist_m <= 45.0))

    scene = classify_scene(
      cot_text, x_rel, y_rel, v_rel, a_rel, yaw_rel,
      nts_lat_div_3s_m=nts_lat_div,
      should_stop=traj_wants_stop,
      v_ego=v_ego,
    )

    # Update sticky scene timers (fast attack, slow sticky release to prevent construction yo-yoing!)
    if scene.construction:
      self._construction_timer = self.limits.construction_hold_s
    else:
      self._construction_timer = max(0.0, self._construction_timer - self.dt)

    if scene.lane_blocked:
      self._blocked_timer = self.limits.blocked_lane_hold_s
      if scene.recommended_lane_change != "none":
        self._last_rec_dir = scene.recommended_lane_change
    else:
      # Clear blocked-lane timer immediately once driver changes lanes & a fresh frame sees clear road
      if (left_blinker or right_blinker) and frame_id != self._last_frame_id:
        self._blocked_timer = 0.0
      else:
        self._blocked_timer = max(0.0, self._blocked_timer - self.dt)
      if self._blocked_timer <= 0.0:
        self._last_rec_dir = "none"

    if scene.merging:
      self._merge_timer = self.limits.merge_hold_s
    else:
      self._merge_timer = max(0.0, self._merge_timer - self.dt)

    if scene.pedestrian_worker:
      self._pedestrian_timer = self.limits.pedestrian_hold_s
    else:
      self._pedestrian_timer = max(0.0, self._pedestrian_timer - self.dt)

    if scene.advisory_speed_mps is not None:
      self._last_advisory_speed_mps = scene.advisory_speed_mps
    elif self._construction_timer <= 0.0:
      self._last_advisory_speed_mps = None

    in_construction = self._construction_timer > 0.0
    in_blocked = self._blocked_timer > 0.0
    in_merge = self._merge_timer > 0.0
    in_pedestrian = self._pedestrian_timer > 0.0

    # --- Lead Cut-Out Guard ---
    # If a lead car abruptly leaves our lane inside construction / blocked lane / braking,
    # freeze acceleration until a FRESH post-cutout Alpamayo frame confirms clear path!
    lead_vanished = self._prev_lead_present and not lead_present
    hazard_or_braking = in_construction or in_blocked or in_merge or in_pedestrian or (self._last_min_accel_cmd <= -0.8)
    if lead_vanished and hazard_or_braking and v_ego > 3.0:
      self._cutout_timer = self.limits.cutout_hold_s
      self._cutout_frame_id = frame_id
    elif self._cutout_timer > 0.0:
      self._cutout_timer = max(0.0, self._cutout_timer - self.dt)
      # Release early if a newer post-cutout frame arrives with clear road & no braking
      if frame_id != self._cutout_frame_id and not (in_blocked or in_pedestrian or traj_wants_stop) and float(np.min(a_rel[:20])) > -0.4:
        self._cutout_timer = 0.0
    cutout_active = self._cutout_timer > 0.0

    # --- ES 350 3-Limit Turn & Chicane Envelope (Alpamayo + Local modelV2) ---
    if in_construction or in_blocked:
      ay_budget = self.limits.construction_lat_accel_mps2
      a_comfort = self.limits.comfort_decel_urgent_mps2 if in_blocked else self.limits.comfort_decel_construction_mps2
    elif in_pedestrian:
      ay_budget = self.limits.construction_lat_accel_mps2
      a_comfort = self.limits.comfort_decel_urgent_mps2
    elif scene.roundabout_turn:
      ay_budget = self.limits.roundabout_lat_accel_mps2
      a_comfort = self.limits.comfort_decel_normal_mps2
    elif in_merge:
      ay_budget = self.limits.max_lat_accel_mps2
      a_comfort = self.limits.comfort_decel_construction_mps2
    else:
      ay_budget = self.limits.max_lat_accel_mps2
      a_comfort = self.limits.comfort_decel_normal_mps2

    alp_turn_v = compute_es350_turn_envelope(
      x_rel, y_rel, yaw_rel, v_ego, self.limits,
      max_lat_accel=ay_budget,
      comfort_decel=a_comfort,
    )
    turn_envelope_v = min(alp_turn_v, local_turn_v)

    # --- Constant-Deceleration Look-Ahead Speed Envelope across Alpamayo's 6.4s plan ---
    # Critically: on a CLEAR road where Alpamayo is NOT decelerating, do NOT cap Chill below
    # driver's set speed (otherwise Chill could never accelerate from 50 -> 70 mph!).
    # Inside construction/merge/blocked/worker scenes OR whenever Alpamayo is decelerating,
    # enforce both the constant-decel look-ahead braking envelope AND the zone's sustained cap.
    lag_s = 0.45 if (in_blocked or in_pedestrian) else 0.65
    d_ahead = np.maximum(x_rel - max(v_ego, 0.0) * lag_s, 0.0)

    v_goal = v_rel.copy()
    if self._last_advisory_speed_mps is not None:
      v_goal = np.minimum(v_goal, self._last_advisory_speed_mps)
    if in_pedestrian:
      # Cap passing speed near workers/pedestrians at 20 mph (8.94 m/s) even if Alpamayo passes faster
      v_goal = np.minimum(v_goal, 20.0 * MPH_TO_MS)

    start_k = min(4, len(v_goal) - 1)  # Skip t < 0.4s anchored to current v_ego
    v_future = v_goal[start_k:]
    a_future = a_rel[start_k:]
    d_future = d_ahead[start_k:]

    alp_is_decelerating = bool(
      traj_wants_stop
      or (len(a_future) > 0 and float(np.min(a_future[:30])) <= -0.45)
      or (len(v_future) > 0 and float(np.min(v_future)) < v_ego - 1.0)
    )
    in_active_zone = in_construction or in_blocked or in_merge or in_pedestrian or (self._last_advisory_speed_mps is not None)

    raw_alp_ceiling = float("inf")
    if alp_is_decelerating:
      # Evaluate look-ahead braking curve over decelerating/slower waypoints
      slow_mask = (v_future < v_ego - 0.25) | (a_future <= -0.35)
      if np.any(slow_mask):
        v_look = np.sqrt(np.maximum(v_future[slow_mask], 0.0) ** 2 + 2.0 * a_comfort * d_future[slow_mask])
        raw_alp_ceiling = min(raw_alp_ceiling, float(np.min(v_look)))
      else:
        v_look = np.sqrt(np.maximum(v_future, 0.0) ** 2 + 2.0 * a_comfort * d_future)
        raw_alp_ceiling = min(raw_alp_ceiling, float(np.min(v_look)))

    if in_active_zone and len(v_future) > 0:
      # Inside construction/merge/blocked/worker zone, cap sustained cruise at Alpamayo's planned
      # zone speed (up to 3.5s horizon) so Chill won't surge back to 65 mph inside a 35 mph work zone,
      # while still allowing smooth acceleration if work-zone flow rises from 35 -> 45 mph!
      zone_window = v_future[:min(35, len(v_future))]
      zone_sustained_cap = float(np.percentile(zone_window, 85))
      # If blocked lane and not yet stopped, enforce strict look-ahead braking to the minimum speed
      if in_blocked:
        v_block_look = np.sqrt(np.maximum(v_future, 0.0) ** 2 + 2.0 * a_comfort * d_future)
        zone_sustained_cap = min(zone_sustained_cap, float(np.min(v_block_look)))
      raw_alp_ceiling = min(raw_alp_ceiling, zone_sustained_cap)

    # Never exceed driver's cruise set speed, ES 350 turn envelope, or advisory work-zone cap
    target_ceiling = min(v_cruise, raw_alp_ceiling, turn_envelope_v)
    if self._last_advisory_speed_mps is not None:
      target_ceiling = min(target_ceiling, self._last_advisory_speed_mps)
    if in_pedestrian:
      target_ceiling = min(target_ceiling, 20.0 * MPH_TO_MS)
    if cutout_active:
      target_ceiling = min(target_ceiling, v_ego)
    if torque_shed_active:
      target_ceiling = min(target_ceiling, max(v_ego * shed_mult, 2.5))

    # --- Asymmetric Ceiling Smoothing (Instant drop for hazards, gentle ramp-up exiting construction!) ---
    if self._smoothed_ceiling_mps is None:
      self._smoothed_ceiling_mps = target_ceiling
    elif target_ceiling < self._smoothed_ceiling_mps:
      # Instant attack when hazard/turn/construction requires lower speed
      self._smoothed_ceiling_mps = target_ceiling
    else:
      # Gentle release: slower inside sticky construction/merge hold, slightly brisker on clear open road
      ramp_rate = self.limits.ceiling_ramp_up_mps2 if (in_construction or in_blocked or in_merge or in_pedestrian) else 1.8
      self._smoothed_ceiling_mps = min(target_ceiling, self._smoothed_ceiling_mps + ramp_rate * self.dt)

    v_ceiling = max(0.0, self._smoothed_ceiling_mps)

    # --- Non-Lead Semantic Stop & Confirm-to-Go (`forcingStop` + `holding_stop`) ---
    # Distinguish radar-lead stop-and-go (handled smoothly by Chill radar!) from semantic stops
    # (stop signs, red lights, blocked lane before cones, flagger/pedestrians).
    semantic_stop_reason = scene.stop_control or in_blocked or in_pedestrian
    lead_closer_than_stop = lead_present and (traj_stop_dist_m is None or lead_d_rel < traj_stop_dist_m + 3.0)
    needs_semantic_stop = traj_wants_stop and (semantic_stop_reason or not lead_closer_than_stop)

    if self._driver_stop_override:
      # Stay overridden until car moves past the stop and Alpamayo no longer requests a stop
      if not standstill and not needs_semantic_stop:
        self._driver_stop_override = False
    else:
      if self._confirm_to_go_holding:
        # Stay latched at standstill until explicit driver gas/RES override
        self._forcing_stop_active = True
        self._forcing_stop_dist_m = 0.0
      elif needs_semantic_stop:
        # Require 0.25s persistence (or instant for pedestrian/blocked lane) to reject single-frame noise
        confirm_thresh = 0.0 if (in_pedestrian or in_blocked) else 0.25
        self._stop_confirm_timer += self.dt
        if self._stop_confirm_timer >= confirm_thresh:
          was_active = self._forcing_stop_active
          self._forcing_stop_active = True
          # Leave a 1.5m safety standoff before cones / stop line / crosswalk
          standoff_m = 2.0 if (in_blocked or in_pedestrian) else 1.2
          target_stop_d = max(0.0, traj_stop_dist_m - standoff_m) if traj_stop_dist_m is not None else None
          if not was_active:
            self._forcing_stop_dist_m = target_stop_d if target_stop_d is not None else max(0.0, v_ego * 3.0)
          else:
            # Continuously advance world-anchored stop distance at 20 Hz; never let a noisy frame push it back
            self._forcing_stop_dist_m = max(0.0, self._forcing_stop_dist_m - max(v_ego, 0.0) * self.dt)
            if target_stop_d is not None:
              self._forcing_stop_dist_m = min(self._forcing_stop_dist_m, target_stop_d)
          # Final-meter crisp stop (prevents Zeno low-speed crawl against gas V6 idle creep!)
          if self._forcing_stop_dist_m <= 1.2 and v_ego < 1.8:
            self._forcing_stop_dist_m = 0.0
          if standstill:
            self._confirm_to_go_holding = True
            self._forcing_stop_dist_m = 0.0
      else:
        self._stop_confirm_timer = 0.0
        if not self._confirm_to_go_holding:
          self._forcing_stop_active = False
          self._forcing_stop_dist_m = 0.0

    # --- Progressive Braking Authority & V6 Smooth Accel Cap ---
    speed_drop = max(0.0, v_ego - v_ceiling)
    min_accel_override: float | None = None
    if self._forcing_stop_active or in_blocked or in_pedestrian:
      min_accel_override = self.limits.accel_min_mps2  # Full -3.5 m/s^2 available if needed
    elif (in_construction or in_merge or turn_envelope_v < v_ego - 0.5) and speed_drop > 0.5:
      # Scale braking authority smoothly from -1.6 to -3.0 m/s^2 proportional to speed excess
      min_accel_override = float(np.clip(-1.4 - 0.25 * speed_drop, -3.0, -1.4))
    elif speed_drop > 1.5:
      min_accel_override = float(np.clip(-1.2 - 0.20 * speed_drop, -2.5, -1.2))

    max_accel_cap: float | None = None
    if cutout_active:
      max_accel_cap = 0.0
    elif in_blocked or in_pedestrian:
      max_accel_cap = 0.45
    elif in_merge:
      max_accel_cap = self.limits.merge_max_accel_mps2
    elif in_construction:
      max_accel_cap = self.limits.construction_max_accel_mps2
    elif v_ego < 8.0:  # < 18 mph: smooth gas V6 ES 350 stop-and-go anti-surge cap
      max_accel_cap = self.limits.v6_low_speed_max_accel_mps2

    # --- Following Distance & V6 Stop-and-Go Smoothness ---
    t_follow_offset = 0.0
    jerk_scale = 1.0
    if in_blocked or in_pedestrian:
      t_follow_offset = 0.45
      jerk_scale = 1.25
    elif in_merge:
      t_follow_offset = 0.40
      jerk_scale = 1.30
    elif in_construction:
      t_follow_offset = 0.35
      jerk_scale = 1.25
    elif v_ego < 8.0 and lead_present:
      # Gentle low-speed stop-and-go cushion for gas V6 lag
      t_follow_offset = 0.15
      jerk_scale = 1.20

    # --- BSM-Gated Lane Change Recommendation (Advisory ONLY — never auto-changes lanes!) ---
    rec_dir = scene.recommended_lane_change if scene.recommended_lane_change != "none" else self._last_rec_dir
    lc_rec = self._recommend_lane_change(rec_dir, left_bsm, right_bsm, lane_width_left, lane_width_right)

    # --- Mode B (CEM + Alpamayo) Vote / Veto ---
    cem_vote: bool | None = None
    if self._long_mode == LONG_MODE_CEM:
      if self._forcing_stop_active or in_blocked or in_pedestrian:
        cem_vote = True    # Confirm Experimental trigger
      elif not (in_construction or in_merge or scene.roundabout_turn) and float(np.min(a_rel[:25])) > -0.35 and not traj_wants_stop:
        cem_vote = False   # Veto false comma-model phantom stop-light triggers!

    self._last_frame_id = frame_id
    self._last_min_accel_cmd = float(np.min(a_rel[:15])) if len(a_rel) >= 15 else 0.0
    self._prev_lead_present = lead_present

    # Build final scene summary reflecting sticky construction/merge holds
    sticky_tags = list(scene.tags)
    if in_construction and "CONSTRUCTION" not in sticky_tags:
      sticky_tags.append("CONSTRUCTION_HOLD")
    if in_blocked and "LANE_BLOCKED" not in sticky_tags:
      sticky_tags.append("LANE_BLOCKED_HOLD")
    if in_merge and "MERGING" not in sticky_tags:
      sticky_tags.append("MERGE_HOLD")
    if cutout_active:
      sticky_tags.append("CUTOUT_GUARD")
    if self._confirm_to_go_holding:
      sticky_tags.append("CONFIRM_TO_GO")

    eff_label = scene.label
    if self._confirm_to_go_holding:
      eff_label = "STOPPED — TAP GAS/RES TO GO"
    elif cutout_active:
      eff_label = "CUT-OUT GUARD — HOLDING SPEED"
    elif eff_label == "CLEAR" and in_construction:
      eff_label = "CONSTRUCTION ZONE (HOLD)"
    elif eff_label == "CLEAR" and in_merge:
      eff_label = "MERGE ZONE (HOLD)"

    eff_scene = SceneAssessment(
      construction=in_construction,
      lane_blocked=in_blocked,
      merging=in_merge,
      pedestrian_worker=in_pedestrian,
      stop_control=scene.stop_control or self._forcing_stop_active,
      roundabout_turn=scene.roundabout_turn,
      advisory_speed_mps=self._last_advisory_speed_mps,
      recommended_lane_change=rec_dir,
      severity=max(scene.severity, 3 if self._confirm_to_go_holding else (2 if in_construction or in_merge else 0)),
      label=eff_label,
      tags=tuple(sticky_tags),
    )

    dec = SupervisorDecision(
      active=True,
      apply_control=apply_control,
      stale=False,
      long_mode=self._long_mode,
      v_ceiling_mps=v_ceiling if apply_control else float("inf"),
      turn_envelope_mps=turn_envelope_v,
      min_accel_override=min_accel_override if apply_control else None,
      max_accel_cap=max_accel_cap if apply_control else None,
      t_follow_offset_s=t_follow_offset if apply_control else 0.0,
      jerk_scale=jerk_scale if apply_control else 1.0,
      forcing_stop=self._forcing_stop_active if apply_control else False,
      forcing_stop_length_m=self._forcing_stop_dist_m if apply_control else 0.0,
      confirm_to_go_holding=self._confirm_to_go_holding,
      lane_change_recommendation=lc_rec,
      cutout_guard_active=cutout_active,
      torque_shed_active=torque_shed_active,
      cem_vote_experimental=cem_vote,
      scene=eff_scene,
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
