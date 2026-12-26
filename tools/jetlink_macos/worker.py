"""Private, per-USB-session Alpamayo worker. FD 0 is a socketpair, never a listener."""
import socket
import sys
import time
from pathlib import Path

ROOT = Path.home() / "Documents/alpamayo_mac_test"
sys.path.insert(0, str(ROOT / "alpamayo2-edge/scripts"))
import run_alpamayo_jetlink_server as server
import numpy as np


def infer(engine, meta, payload):
  frame_bytes = 576 * 320 * 3
  if (meta["width"], meta["height"], meta["img_format"], meta["wide_len"], meta["tele_len"], len(payload)) != (
    576, 320, "rgb", frame_bytes, frame_bytes, 2 * frame_bytes
  ):
    raise ValueError("Expected two 576x320 RGB images")
  if meta["preset"] not in server.PRESETS or not isinstance(meta["nav_text"], str) or len(meta["nav_text"]) > 512:
    raise ValueError("Invalid preset or navigation")
  start = time.monotonic()
  wide, tele = (server.decode_rgb_image(image, "rgb", 576, 320) for image in (payload[:frame_bytes], payload[frame_bytes:]))
  xyz, yaw, text, stop, accel = engine.infer(wide, tele, meta)
  if xyz.shape != (64, 3) or yaw.size != 64 or not np.isfinite(xyz).all() or not np.isfinite(yaw).all():
    raise ValueError("Invalid trajectory")
  reply = dict(ok=True, frame_id=meta["frame_id"], capture_timestamp_us=meta["timestamp_us"],
               latency_ms=round(1000 * (time.monotonic() - start), 1), n_steps=64, preset=engine.preset,
               cot_text=text, should_stop=bool(stop), min_accel=float(accel), navigation=meta["nav_text"] not in ("", "Follow lane"))
  return server.pack_message(server.MSG_RESP, reply, xyz.astype("<f4").tobytes() + yaw.astype("<f4").tobytes())


def serve(conn):
  engine = None
  try:
    while True:
      kind, meta, payload = server.recv_message(conn)
      try:
        if kind == server.MSG_PING:
          preset = meta["preset"]
          if preset not in server.PRESETS:
            raise ValueError("Invalid preset")
          if engine is None:
            engine = server.RealAlpamayoEngine(str(ROOT / "checkpoints/Alpamayo2-Edge-MLX-bf16"), preset)
          elif meta.get("reset"):
            engine.reset()
          reply = server.pack_message(server.MSG_PONG, dict(ok=True, preset=engine.preset, engine=type(engine).__name__))
        elif kind == server.MSG_REQ and engine is not None:
          reply = infer(engine, meta, payload)
        else:
          raise ValueError("Alpamayo needs a USB handshake")
      except Exception as exc:
        reply = server.pack_message(server.MSG_RESP, dict(ok=False, error=f"{type(exc).__name__}: {str(exc)[:200]}"))
      conn.sendall(reply)
  except ConnectionError:
    pass
  finally:
    if engine is not None:
      engine.close()


if __name__ == "__main__":
  with socket.socket(fileno=0) as conn:
    serve(conn)
