"""Async USB/TCP client & co-pilot runner for Alpamayo 2 Edge VLA on Mac / external GPU.

Wire protocol (`ALPM` v1):
  Header: `<4sHHII` = (magic=b'ALPM', version=1, msg_type, meta_len, payload_len)
    - msg_type=1 (REQ):  UTF-8 JSON metadata + binary `[wide_bytes][tele_bytes]`
    - msg_type=2 (RESP): UTF-8 JSON metadata + binary `traj_xyz(64*3 f32)` + `traj_yaw(64 f32)`
    - msg_type=3 (PING) / 4 (PONG)

Frame processing:
  - modeld copies frames at submission. Resizing, image encoding and USB/TCP I/O
    run in a background worker.
  - Backpressure-aware: if Alpamayo is busy running inference (~717 ms on M3 Pro L4),
    intermediate 20 Hz frames are silently skipped so the Mac always sees the freshest frame.
"""
from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import numpy as np

from openpilot.frogpilot.jetlink import store
from openpilot.frogpilot.jetlink.alpamayo_fusion import (
  AlpamayoPrediction,
  MODE_LONG_ASSIST,
  MODE_OFF,
  MODE_SHADOW,
  flu_to_frd,
  fuse_model_output,
  validate_prediction,
)
from openpilot.frogpilot.jetlink.alpamayo_supervisor import parse_nav_turn_intent
from openpilot.frogpilot.jetlink.warp import nv12_to_rgb_resized

ALPM_MAGIC = b"ALPM"
ALPM_VERSION = 1
MSG_REQ = 1
MSG_RESP = 2
MSG_PING = 3
MSG_PONG = 4
HEADER_STRUCT = struct.Struct("<4sHHII")

# 576x320 = 184,320 px -> exact 20x36 = 720 SigLIP2 patches matching CoreML ANE 163k!
CAM_SEND_W = 576
CAM_SEND_H = 320
MIN_SUBMIT_INTERVAL_S = 0.45   # ~2.2 Hz max send rate (pairs with 717 ms L4 inference)
CONNECT_TIMEOUT_S = 1.5
IO_TIMEOUT_S = 5.0
SETTINGS_POLL_S = 2.0
RUNTIME_WRITE_S = 0.5


def pack_message(msg_type: int, meta: dict[str, Any], payload: bytes = b"") -> bytes:
  meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
  hdr = HEADER_STRUCT.pack(ALPM_MAGIC, ALPM_VERSION, msg_type, len(meta_bytes), len(payload))
  return hdr + meta_bytes + payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray(n)
  view = memoryview(buf)
  got = 0
  while got < n:
    chunk = sock.recv_into(view[got:], n - got)
    if chunk == 0:
      raise ConnectionError("peer closed connection")
    got += chunk
  return bytes(buf)


def recv_message(sock: socket.socket) -> tuple[int, dict[str, Any], bytes]:
  hdr = _recv_exact(sock, HEADER_STRUCT.size)
  magic, version, msg_type, meta_len, payload_len = HEADER_STRUCT.unpack(hdr)
  if magic != ALPM_MAGIC:
    raise ValueError(f"bad ALPM magic: {magic!r}")
  if version != ALPM_VERSION:
    raise ValueError(f"unsupported ALPM version: {version}")
  if meta_len > 1_048_576 or payload_len > 16_777_216:
    raise ValueError(f"oversized ALPM frame: meta={meta_len} payload={payload_len}")
  meta_raw = _recv_exact(sock, meta_len) if meta_len else b"{}"
  payload = _recv_exact(sock, payload_len) if payload_len else b""
  return msg_type, json.loads(meta_raw.decode("utf-8")), payload


def _snapshot(buf):
  """VisionIPC reuses buffers after submit. Copy bytes before handing them to the worker."""
  if isinstance(buf, np.ndarray):
    return buf.copy()
  w, h = int(getattr(buf, "width", 1928)), int(getattr(buf, "height", 1208))
  stride = int(getattr(buf, "stride", w))
  return SimpleNamespace(width=w, height=h, stride=stride, uv_offset=int(getattr(buf, "uv_offset", stride * h)),
                         data=memoryview(buf.data).tobytes())


def encode_rgb_frame(rgb: np.ndarray, quality: int = 85) -> tuple[str, bytes]:
  """Encode (H, W, 3) uint8 RGB as compact JPEG (or raw RGB fallback if cv2/PIL unavailable)."""
  try:
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
      return "jpeg", enc.tobytes()
  except Exception:
    pass
  return "rgb", np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()


def current_navigation(sm, now_s: float):
  key = "navInstruction"
  if sm.seen[key] and sm.valid[key] and 0 <= now_s - sm.recv_time[key] < 2.0:
    return sm[key]
  return None


def format_nav_instruction(nav_msg: Any) -> str:
  """Convert FrogPilot `navInstruction` message into a concise Alpamayo 2 Edge navigation command."""
  if nav_msg is None:
    return "Follow lane"
  try:
    m_type = str(getattr(nav_msg, "maneuverType", "") or "").strip().lower()
    m_mod = str(getattr(nav_msg, "maneuverModifier", "") or "").strip().lower()
    m_text = str(getattr(nav_msg, "maneuverPrimaryText", "") or "").strip()
    dist = float(getattr(nav_msg, "maneuverDistance", 0.0) or 0.0)
  except Exception:
    return "Follow lane"

  if not m_type and not m_text:
    return "Follow lane"
  if not math.isfinite(dist) or dist < 0 or dist > 250.0:
    return "Follow lane"

  if m_type in ("arrive", "depart", "roundabout", "rotary", "roundabout turn", "exit roundabout"):
    action = {"arrive": "Arrive at destination", "depart": "Continue straight"}.get(m_type, "Follow roundabout")
  elif "right" in m_mod or "right" in m_type:
    action = "Turn right" if "sharp" not in m_mod and "slight" not in m_mod else f"Make a {m_mod} turn"
  elif "left" in m_mod or "left" in m_type:
    action = "Turn left" if "sharp" not in m_mod and "slight" not in m_mod else f"Make a {m_mod} turn"
  elif "uturn" in m_mod:
    action = "Make a U-turn"
  else:
    action = "Continue straight"

  dist_str = f" in {math.ceil(dist)} meters" if 1.0 <= dist <= 250.0 else ""
  road_str = f" onto {m_text}" if m_text and len(m_text) <= 48 else ""
  return f"{action}{dist_str}{road_str}"


class EgoHistoryTracker:
  """Maintains a 20-step 10 Hz ego-motion history in Alpamayo's FLU frame for `ego_history_{xyz,rot}`.

  Alpamayo 2 Edge expects 20 past ego poses at 0.1 s intervals (19 deltas = 57 history tokens)
  ending at t=0 (pose 19 = origin, identity rot), expressed in the *current* t=0 ego FLU frame.
  """

  def __init__(self, steps: int = 20, dt: float = 0.1):
    self.steps = steps
    self.dt = dt
    # Ring buffer of (t_s, v_ego_mps, yaw_rate_flu_rps)
    self._samples: deque[tuple[float, float, float]] = deque(maxlen=64)
    self._last_t: float | None = None

  def update(self, now_s: float, v_ego: float, yaw_rate_flu: float) -> None:
    if self._last_t is not None and now_s - self._last_t < 0.04:
      return
    self._last_t = now_s
    self._samples.append((now_s, float(max(0.0, v_ego)), float(yaw_rate_flu)))

  def build_history(self) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ego_history_xyz (1, 16, 3), ego_history_rot (1, 16, 3, 3))` float32."""
    xyz = np.zeros((1, self.steps, 3), dtype=np.float32)
    rot = np.broadcast_to(np.eye(3, dtype=np.float32), (1, self.steps, 3, 3)).copy()
    if not self._samples:
      return xyz, rot

    ts = np.array([s[0] for s in self._samples], dtype=np.float64)
    vs = np.array([s[1] for s in self._samples], dtype=np.float64)
    ws = np.array([s[2] for s in self._samples], dtype=np.float64)
    t_now = ts[-1]

    # Integrate backward from index 15 (t=0, x=0, y=0, yaw=0) to index 0 (t=-1.5s)
    x, y, yaw = 0.0, 0.0, 0.0
    for k in range(self.steps - 2, -1, -1):
      t_mid = t_now - (self.steps - 1 - k - 0.5) * self.dt
      v_mid = float(np.interp(t_mid, ts, vs))
      w_mid = float(np.interp(t_mid, ts, ws))
      yaw_mid = yaw - 0.5 * w_mid * self.dt
      x -= v_mid * math.cos(yaw_mid) * self.dt
      y -= v_mid * math.sin(yaw_mid) * self.dt
      yaw -= w_mid * self.dt
      xyz[0, k, 0] = x
      xyz[0, k, 1] = y
      c, s = math.cos(yaw), math.sin(yaw)
      rot[0, k, 0, 0] = c
      rot[0, k, 0, 1] = -s
      rot[0, k, 1, 0] = s
      rot[0, k, 1, 1] = c
    return xyz, rot


def parse_host_port(spec: str) -> tuple[str, int]:
  text = (spec or store.DEFAULT_ALPAMAYO_HOST).strip()
  if ":" in text:
    host, _, port_s = text.rpartition(":")
    try:
      return host.strip("[]") or "127.0.0.1", int(port_s)
    except ValueError:
      pass
  return text or "127.0.0.1", 8765


class AlpamayoCoPilot:
  """Background client & realtime fusion manager attached to `tinygrad_modeld`."""

  def __init__(self, log=None):
    self._log = log
    self._lock = threading.Lock()
    self._wake = threading.Event()
    self._stop = threading.Event()

    self._mode: int = store.get_alpamayo_mode()
    # The port can only be reassigned while parked, between modeld runs.
    self._usb = store.alpamayo_usb()
    self._usb_ready = False
    self._tcp_reconnecting = False
    self._host: str = "USB" if self._usb else store.get_alpamayo_host()
    self._preset: str = store.get_alpamayo_preset()
    self._nav_turn_lat: bool = store.get_alpamayo_nav_turn_lat()
    self._last_settings_poll = 0.0
    self._last_steer_deg = 0.0
    self._nav_lat_alpha = 0.0
    self._last_apply_s: float | None = None

    self._pending_job: dict[str, Any] | None = None
    self._busy = False
    self._last_submit_s = 0.0
    self._generation = 0
    self._route = None
    self._latest_pred: AlpamayoPrediction | None = None
    self._connected = False
    self._last_error: str | None = None
    self._frames_done = 0
    self._last_runtime_write = 0.0
    self._last_published_frame_id = -1
    self._last_lat_div_3s_m = 0.0

    self._ego = EgoHistoryTracker()
    self._thread: threading.Thread | None = None
    if self._mode != MODE_OFF:
      self._ensure_thread()

  @property
  def mode(self) -> int:
    return self._mode

  def _ensure_thread(self) -> None:
    if self._thread is None or not self._thread.is_alive():
      self._stop.clear()
      self._thread = threading.Thread(target=self._worker_loop, name="alpamayo_copilot", daemon=True)
      self._thread.start()

  def _invalidate(self):
    # A reply already in flight belongs to the previous route or configuration.
    with self._lock:
      self._generation += 1
      self._latest_pred = None
    self._nav_lat_alpha = 0.0
    self._last_published_frame_id = -1
    store.write_alpamayo_plan({})

  def _poll_settings(self, now_s: float) -> None:
    if self._mode == MODE_OFF or now_s - self._last_settings_poll < SETTINGS_POLL_S:
      return
    self._last_settings_poll = now_s
    new_mode = store.get_alpamayo_mode() if self._usb == store.alpamayo_usb() else MODE_OFF
    if new_mode == MODE_OFF:
      # Off is terminal for this drive. Never join a network worker on modeld.
      self._mode = MODE_OFF
      self._stop.set()
      self._wake.set()
      self._invalidate()
      return
    new_host = "USB" if self._usb else store.get_alpamayo_host()
    new_preset = store.get_alpamayo_preset()
    new_nav_turn_lat = store.get_alpamayo_nav_turn_lat()
    if new_mode != self._mode or new_host != self._host or new_preset != self._preset or new_nav_turn_lat != self._nav_turn_lat:
      self._invalidate()
      self._mode = new_mode
      self._host = new_host
      self._preset = new_preset
      self._nav_turn_lat = new_nav_turn_lat
      if self._mode != MODE_OFF:
        self._ensure_thread()

  def submit(
    self,
    *,
    now_s: float,
    frame_id: int,
    buf_main: Any,
    buf_extra: Any,
    v_ego: float,
    a_ego: float,
    yaw_rate_flu: float,
    steering_angle_deg: float,
    desire: int,
    nav_msg: Any = None,
  ) -> bool:
    """Non-blocking frame submission from `tinygrad_modeld` (0 ms stall when busy or off)."""
    self._poll_settings(now_s)
    if self._mode == MODE_OFF:
      return False
    self._ego.update(now_s, v_ego, yaw_rate_flu)
    self._last_steer_deg = float(steering_angle_deg)
    nav_text = format_nav_instruction(nav_msg)
    # A decreasing distance is still the same maneuver. A reroute or invalid
    # navInstruction must retire the old packet even while the worker is busy.
    maneuver, _, road = nav_text.partition(" onto ")
    route = (maneuver.partition(" in ")[0], road, parse_nav_turn_intent(nav_text)[0])
    if self._route != route:
      self._invalidate()
      self._route = route
    if self._busy or (now_s - self._last_submit_s) < MIN_SUBMIT_INTERVAL_S:
      return False

    # Reconnect without capturing frames. Resume with a fresh pair once ready.
    if (self._usb and not self._usb_ready) or self._tcp_reconnecting:
      with self._lock:
        self._pending_job = {"preset": self._preset}
        self._busy = True
        self._last_submit_s = now_s
      self._wake.set()
      return True
    try:
      wide = buf_extra if buf_extra is not None else buf_main
      tele_frame = _snapshot(buf_main)
      wide_frame = tele_frame if wide is buf_main else _snapshot(wide)
    except Exception as e:
      self._last_error = f"capture: {e}"
      return False

    ego_xyz, ego_rot = self._ego.build_history()
    job = {
      "frame_id": int(frame_id),
      "capture_mono_s": now_s,
      "timestamp_us": int(time.time() * 1e6),
      "wide_frame": wide_frame,
      "tele_frame": tele_frame,
      "v_ego": float(v_ego),
      "a_ego": float(a_ego),
      "yaw_rate": float(yaw_rate_flu),
      "steering_angle_deg": float(steering_angle_deg),
      "desire": int(desire),
      "nav_text": nav_text,
      "generation": self._generation,
      "preset": self._preset,
      "ego_history_xyz": ego_xyz.tolist(),
      "ego_history_rot": ego_rot.tolist(),
    }
    with self._lock:
      if self._busy:
        return False
      self._pending_job = job
      self._busy = True
      self._last_submit_s = now_s
    self._wake.set()
    return True

  def _publish_plan_packet(self, pred: AlpamayoPrediction, lat_div_3s_m: float = 0.0) -> None:
    """Publish compact FRD trajectory packet to RAM for 20 Hz `FrogPilotPlanner` supervisor."""
    xyz_frd, yaw_frd = flu_to_frd(pred.traj_xyz_flu, pred.traj_yaw_flu)
    store.write_alpamayo_plan({
      "frame_id": pred.frame_id,
      "capture_mono_s": pred.capture_mono_s,
      "received_mono_s": pred.received_mono_s,
      "latency_ms": round(pred.latency_ms, 1),
      "preset": pred.preset,
      "nav_text": pred.nav_text,
      "cot_text": pred.cot_text,
      "should_stop": pred.should_stop,
      "min_accel": pred.min_accel,
      "nts_lat_div_3s_m": round(float(lat_div_3s_m), 3),
      "traj_x_frd": np.round(xyz_frd[:, 0], 3).tolist(),
      "traj_y_frd": np.round(xyz_frd[:, 1], 3).tolist(),
      "traj_yaw_frd": np.round(yaw_frd, 4).tolist(),
    })

  def apply(
    self,
    model_output: dict[str, np.ndarray],
    now_s: float,
    v_ego: float,
    *,
    jetlink_big_active: bool = False,
  ) -> dict[str, np.ndarray]:
    """Fuse latest Alpamayo prediction into `model_output` when enabled and safe."""
    self._poll_settings(now_s)
    if self._mode == MODE_OFF:
      self._nav_lat_alpha = 0.0
      return model_output
    # Never fight an active 20 Hz JetLink big model on steering; keep Longitudinal/Chill supervision active!
    effective_mode = MODE_LONG_ASSIST if (jetlink_big_active and self._mode > MODE_LONG_ASSIST) else self._mode
    with self._lock:
      pred = self._latest_pred

    dt = 0.05 if self._last_apply_s is None else float(np.clip(now_s - self._last_apply_s, 0.01, 0.25))
    self._last_apply_s = now_s
    nav_on = bool(pred is not None and self._nav_turn_lat and not jetlink_big_active and parse_nav_turn_intent(pred.nav_text)[0] and v_ego <= 13.5)
    if nav_on:
      self._nav_lat_alpha = min(1.0, self._nav_lat_alpha + dt / 0.35)
    else:
      self._nav_lat_alpha = max(0.0, self._nav_lat_alpha - dt / 0.50)

    # Shadow only consumes telemetry on a new prediction or a runtime write.
    # Keep route invalidation and the navigation ramp above at model frequency.
    new_prediction = pred is not None and pred.frame_id != self._last_published_frame_id
    write_runtime = now_s - self._last_runtime_write >= RUNTIME_WRITE_S
    if effective_mode == MODE_SHADOW and not (new_prediction or write_runtime):
      return model_output

    fused, telemetry = fuse_model_output(
      model_output, pred, effective_mode, now_s, v_ego,
      nav_turn_lateral_enabled=(self._nav_turn_lat and not jetlink_big_active),
      nav_lat_alpha=self._nav_lat_alpha,
      prev_steer_deg=self._last_steer_deg,
    )
    if pred is not None and new_prediction and "nav_text" in telemetry:
      self._last_published_frame_id = pred.frame_id
      self._last_lat_div_3s_m = float(telemetry.get("lat_div_3s_signed_m", 0.0) or 0.0)
      self._publish_plan_packet(pred, self._last_lat_div_3s_m)
    if write_runtime:
      self._last_runtime_write = now_s
      store.write_alpamayo_runtime({
        "at": time.time(),
        "mode": store.ALPAMAYO_MODES[self._mode],
        "mode_index": self._mode,
        "host": self._host,
        "preset": self._preset,
        "connected": self._connected,
        "frames": self._frames_done,
        "error": self._last_error,
        **telemetry,
      })
    return fused

  def _worker_loop(self) -> None:
    try:
      from jetlink.transport.priority import background_thread
      background_thread()
    except Exception:
      pass

    sock: socket.socket | None = None
    sock_host: str | None = None
    usb = None

    while not self._stop.is_set():
      self._wake.wait(timeout=1.0)
      self._wake.clear()
      if self._stop.is_set():
        break
      with self._lock:
        job = self._pending_job
        self._pending_job = None
      if job is None:
        continue

      try:
        target_host = self._host
        if self._usb and usb is None:
          from openpilot.frogpilot.jetlink.alpamayo_usb import AlpamayoUSB
          usb = AlpamayoUSB()
          usb.ping(job["preset"], reset=True)
          self._usb_ready = True
          self._last_error = None
          continue
        if not self._usb and (sock is None or sock_host != target_host):
          if sock is not None:
            try:
              sock.close()
            except OSError:
              pass
          host, port = parse_host_port(target_host)
          sock = socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_S)
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
          sock.settimeout(IO_TIMEOUT_S)
          sock_host = target_host
          self._tcp_reconnecting = False
          if "frame_id" not in job:
            # This was a connection-only retry. No images were queued.
            continue

        if self._stop.is_set() or job["generation"] != self._generation:
          continue
        # Only convert after connecting. A failed TCP retry costs no resize on modeld.
        wide_rgb = nv12_to_rgb_resized(job["wide_frame"], CAM_SEND_W, CAM_SEND_H)
        tele_rgb = (wide_rgb if job["wide_frame"] is job["tele_frame"] else
                    nv12_to_rgb_resized(job["tele_frame"], CAM_SEND_W, CAM_SEND_H))
        if usb is not None:
          fmt_w = fmt_t = "rgb"
        else:
          fmt_w, wide_bytes = encode_rgb_frame(wide_rgb)
          fmt_t, tele_bytes = encode_rgb_frame(tele_rgb)
        if usb is not None or fmt_w != fmt_t:
          fmt_w = "rgb"
          wide_bytes = np.ascontiguousarray(wide_rgb, dtype=np.uint8).tobytes()
          tele_bytes = np.ascontiguousarray(tele_rgb, dtype=np.uint8).tobytes()

        meta = {
          "frame_id": job["frame_id"],
          "timestamp_us": job["timestamp_us"],
          "v_ego": job["v_ego"],
          "a_ego": job["a_ego"],
          "yaw_rate": job["yaw_rate"],
          "steering_angle_deg": job["steering_angle_deg"],
          "desire": job["desire"],
          "nav_text": job["nav_text"],
          "preset": job["preset"],
          "ego_history_xyz": job["ego_history_xyz"],
          "ego_history_rot": job["ego_history_rot"],
          "img_format": fmt_w,
          "width": CAM_SEND_W,
          "height": CAM_SEND_H,
          "wide_len": len(wide_bytes),
          "tele_len": len(tele_bytes),
        }
        if self._stop.is_set() or job["generation"] != self._generation:
          continue
        if usb is not None:
          msg_type, resp_meta, payload = usb.infer(meta, wide_bytes + tele_bytes)
        else:
          sock.sendall(pack_message(MSG_REQ, meta, wide_bytes + tele_bytes))
          msg_type, resp_meta, payload = recv_message(sock)
        if msg_type != MSG_RESP or not resp_meta.get("ok", False):
          raise RuntimeError(resp_meta.get("error") or f"bad response type {msg_type}")

        if resp_meta.get("frame_id") != job["frame_id"]:
          raise ValueError("Alpamayo frame mismatch")
        n_steps = int(resp_meta.get("n_steps", 64))
        xyz_bytes = n_steps * 3 * 4
        yaw_bytes = n_steps * 4
        if len(payload) < xyz_bytes + yaw_bytes:
          raise ValueError(f"truncated trajectory payload: {len(payload)} < {xyz_bytes + yaw_bytes}")

        traj_xyz = np.frombuffer(payload[:xyz_bytes], dtype=np.float32).reshape(n_steps, 3).copy()
        traj_yaw = np.frombuffer(payload[xyz_bytes:xyz_bytes + yaw_bytes], dtype=np.float32).copy()
        now_s = time.monotonic()
        pred = AlpamayoPrediction(
          frame_id=job["frame_id"],
          capture_mono_s=job["capture_mono_s"],
          received_mono_s=now_s,
          latency_ms=float(resp_meta.get("latency_ms", (now_s - job["capture_mono_s"]) * 1000.0)),
          preset=str(resp_meta.get("preset", job["preset"])),
          traj_xyz_flu=traj_xyz,
          traj_yaw_flu=traj_yaw,
          cot_text=str(resp_meta.get("cot_text", "")),
          should_stop=bool(resp_meta.get("should_stop", False)),
          min_accel=float(resp_meta.get("min_accel", 0.0)),
          nav_text=str(job.get("nav_text", "") or ""),
        )
        reason = validate_prediction(pred, now_s)
        if reason:
          raise ValueError(reason)
        with self._lock:
          if job["generation"] != self._generation:
            continue
          self._latest_pred = pred
          self._connected = True
          self._last_error = None
          self._frames_done += 1
      except Exception as e:
        with self._lock:
          self._connected = False
          self._usb_ready = False
          self._tcp_reconnecting = not self._usb
          if self._usb:
            self._latest_pred = None
          self._last_error = f"{type(e).__name__}: {e}"
        if sock is not None:
          try:
            sock.close()
          except OSError:
            pass
          sock = None
        if usb is not None:
          usb.close()
          usb = None
        if self._usb:
          store.write_alpamayo_plan({})
          self._stop.wait(1.0)
        if self._log is not None:
          self._log.warning("alpamayo: link error (%s)", self._last_error)
      finally:
        with self._lock:
          self._busy = False

    if usb is not None:
      usb.close()
    if sock is not None:
      try:
        sock.close()
      except OSError:
        pass

  def close(self) -> None:
    self._stop.set()
    self._wake.set()
    if self._thread is not None and self._thread.is_alive():
      self._thread.join(timeout=1.5)


def process_frame(client, output, nav_sm, frame_id, main, wide, v_ego, car_state, desire, big_active):
  nav_sm.update(0)
  now = time.monotonic()
  yaw_rate = float(output["pose"][0, 5]) if "pose" in output else 0.
  client.submit(now_s=now, frame_id=frame_id, buf_main=main, buf_extra=wide, v_ego=v_ego,
                a_ego=float(car_state.aEgo), yaw_rate_flu=-yaw_rate, steering_angle_deg=float(car_state.steeringAngleDeg),
                desire=int(desire), nav_msg=current_navigation(nav_sm, now))
  return client.apply(output, now, v_ego, jetlink_big_active=big_active)
