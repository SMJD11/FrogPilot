"""Shared input layout for the CARLA bench. All paths use forward/right in meters."""
import json
import math
import socket
import struct
import cv2
import numpy as np

FPS = 20
WIDTH, HEIGHT = 1928, 1208
FOCAL = {"wide": 567., "road": 2648.}
CAMERAS = {k: math.degrees(2 * math.atan(WIDTH / (2 * f))) for k, f in FOCAL.items()}
PORT = 45873
RGB_BYTES = 576 * 320 * 3
SMALL_BYTES = 2 * 6 * 128 * 256
FRAME_BYTES = 2 * RGB_BYTES + SMALL_BYTES


def model_view(image, camera):
  # Map the ideal, level CARLA pinhole into openpilot's medmodel and sbigmodel.
  h, w = image.shape[:2]
  focal, cy = (910., 47.6) if camera == "road" else (455., 151.8)
  scale = FOCAL[camera] * w / WIDTH / focal
  transform = np.float32([[scale, 0, w/2 - 256 * scale], [0, scale, h/2 - cy * scale]])
  crop = cv2.warpAffine(image, transform, (512, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
  yuv = cv2.cvtColor(crop, cv2.COLOR_BGR2YUV_I420)
  y = yuv[:256]
  return np.stack((y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2],
                   yuv[256:320].reshape(128, 256), yuv[320:].reshape(128, 256)))


def pack_rgb(wide, road):
  def rgb(image):
    return cv2.cvtColor(cv2.resize(image, (576, 320), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).tobytes()
  return rgb(wide) + rgb(road)


def pack_small(wide, road):
  return model_view(road, "road").tobytes() + model_view(wide, "wide").tobytes()


def pack_views(wide, road):
  return pack_rgb(wide, road) + pack_small(wide, road)


def read_exact(conn, length):
  data = bytearray(length)
  view = memoryview(data)
  while view:
    n = conn.recv_into(view)
    if not n:
      raise EOFError("Connection closed")
    view = view[n:]
  return data


def send(conn, obj, body=b""):
  meta = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
  conn.sendall(struct.pack("!I", len(meta)) + meta + body)


def receive(conn):
  n, = struct.unpack("!I", read_exact(conn, 4))
  if not 0 < n <= 32768:
    raise ValueError("Invalid bench header length")
  return json.loads(read_exact(conn, n))


def local_xy(origin, x, y):
  a = math.radians(origin["yaw"])
  dx, dy = x - origin["x"], y - origin["y"]
  return dx*math.cos(a) + dy*math.sin(a), -dx*math.sin(a) + dy*math.cos(a)


def relative_path(origin, current, path):
  a = math.radians(origin["yaw"])
  return [local_xy(current, origin["x"] + x*math.cos(a) - y*math.sin(a),
                   origin["y"] + x*math.sin(a) + y*math.cos(a)) for x, y in path]
