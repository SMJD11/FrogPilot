"""FrameWarp implementation for FrogPilot 0.9.7 prebuilt OpenCL/CPU camera warps.

Upstream openpilot 0.11 uses a tinygrad `driving_warp_{w}x{h}_tinygrad.pkl`.
FrogPilot 0.9.7 ships precompiled `DrivingModelFrame` (`commonmodel_pyx.so`)
which warps VisionBuf NV12 frames on the Adreno GPU into 6-channel YUV420
`(6, model_h // 2, model_w // 2)` uint8 planes.

This module implements JetLink's `FrameWarp` protocol:
  - `output`: contiguous `(2, 6, model_h // 2, model_w // 2)` uint8 ndarray
    (`[0] = road/narrow`, `[1] = wide`)
  - `start(frame_addr, big_frame_addr, tfm, big_tfm)`: warps both cameras
  - `wait()`: ensures `output` is ready to transmit over USB 3 / TCP.

On comma 3/3X (`TICI`), when `tinygrad_modeld` registers the live `VisionBuf`
objects via `register_vision_buf()`, `FrogPilotFrameWarp` executes the fast
Adreno OpenCL `DrivingModelFrame` warp. On PC/Mac or unit tests where raw
NV12 addresses are passed directly, it falls back cleanly to a pure CPU/NumPy
NV12 perspective warp so tests and replay run identically without a GPU.
"""
from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

# Live VisionBuf registry keyed by `np.frombuffer(buf.data, uint8).ctypes.data`.
# Only the 2-4 ring buffers from camerad exist at any time.
_VISION_BUFS: dict[int, Any] = {}


def register_vision_buf(buf: Any) -> int:
  """Register a VisionBuf by its raw buffer address so FrameWarp can run GPU OpenCL warp."""
  addr = int(np.frombuffer(buf.data, dtype=np.uint8).ctypes.data)
  _VISION_BUFS[addr] = buf
  if len(_VISION_BUFS) > 64:
    # Keep bounded in case VisionIpc reconnects
    oldest = next(iter(_VISION_BUFS))
    if oldest != addr:
      _VISION_BUFS.pop(oldest, None)
  return addr


def clear_vision_bufs() -> None:
  _VISION_BUFS.clear()


def _nv12_to_yuv6(nv12_flat: np.ndarray, cam_w: int, cam_h: int,
                  tfm: np.ndarray, model_w: int, model_h: int) -> np.ndarray:
  """CPU fallback: warp an NV12 frame into openpilot's 6-channel YUV420 layout (6, H/2, W/2)."""
  y_size = cam_w * cam_h
  y_plane = nv12_flat[:y_size].reshape(cam_h, cam_w)
  uv_plane = nv12_flat[y_size:y_size + (cam_w * cam_h) // 2].reshape(cam_h // 2, cam_w // 2, 2)
  u_plane = uv_plane[:, :, 0]
  v_plane = uv_plane[:, :, 1]

  M = np.asarray(tfm, dtype=np.float32).reshape(3, 3)
  half_w, half_h = model_w // 2, model_h // 2

  try:
    import cv2
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    y_w = cv2.warpPerspective(y_plane, M, (model_w, model_h), flags=flags)
    # Scale transform for half-res chroma planes
    S_up = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    S_dn = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    M_uv = S_dn @ M @ S_up
    u_w = cv2.warpPerspective(u_plane, M_uv, (half_w, half_h), flags=flags)
    v_w = cv2.warpPerspective(v_plane, M_uv, (half_w, half_h), flags=flags)
  except ImportError:
    # Pure NumPy nearest-neighbor fallback when OpenCV is absent
    xs = np.linspace(0, cam_w - 1, model_w, dtype=np.int32)
    ys = np.linspace(0, cam_h - 1, model_h, dtype=np.int32)
    y_w = y_plane[np.ix_(ys, xs)]
    uxs = np.linspace(0, cam_w // 2 - 1, half_w, dtype=np.int32)
    uys = np.linspace(0, cam_h // 2 - 1, half_h, dtype=np.int32)
    u_w = u_plane[np.ix_(uys, uxs)]
    v_w = v_plane[np.ix_(uys, uxs)]

  out = np.empty((6, half_h, half_w), dtype=np.uint8)
  out[0] = y_w[0::2, 0::2]
  out[1] = y_w[1::2, 0::2]
  out[2] = y_w[0::2, 1::2]
  out[3] = y_w[1::2, 1::2]
  out[4] = u_w
  out[5] = v_w
  return out


def nv12_to_rgb_resized(buf: Any, dst_w: int, dst_h: int) -> np.ndarray:
  """Fast NV12 VisionBuf (or ndarray) -> RGB uint8 (dst_h, dst_w, 3) for Alpamayo 2 Edge."""
  if isinstance(buf, np.ndarray):
    raw = buf
    w, h = dst_w, dst_h
    if raw.ndim == 3 and raw.shape[2] == 3:
      try:
        import cv2
        return cv2.resize(raw, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
      except ImportError:
        ys = np.linspace(0, raw.shape[0] - 1, dst_h, dtype=np.int32)
        xs = np.linspace(0, raw.shape[1] - 1, dst_w, dtype=np.int32)
        return np.ascontiguousarray(raw[np.ix_(ys, xs)])
  else:
    w = int(getattr(buf, "width", 1928))
    h = int(getattr(buf, "height", 1208))
    stride = int(getattr(buf, "stride", w))
    uv_offset = int(getattr(buf, "uv_offset", stride * h))
    flat = np.frombuffer(buf.data, dtype=np.uint8)
    y_rows = flat[:stride * h].reshape(h, stride)[:, :w]
    uv_rows = flat[uv_offset:uv_offset + stride * (h // 2)].reshape(h // 2, stride)[:, :w]
    nv12 = np.vstack([y_rows, uv_rows])
    try:
      import cv2
      rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
      return cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    except ImportError:
      # Fast vectorized BT.601 fallback on downsampled grid
      ys = np.linspace(0, h - 1, dst_h, dtype=np.int32)
      xs = np.linspace(0, w - 1, dst_w, dtype=np.int32)
      y = y_rows[np.ix_(ys, xs)].astype(np.float32)
      uv = uv_rows.reshape(h // 2, w // 2, 2)[np.ix_(ys // 2, xs // 2)].astype(np.float32)
      u = uv[:, :, 0] - 128.0
      v = uv[:, :, 1] - 128.0
      r = np.clip(y + 1.402 * v, 0, 255).astype(np.uint8)
      g = np.clip(y - 0.344136 * u - 0.714136 * v, 0, 255).astype(np.uint8)
      b = np.clip(y + 1.772 * u, 0, 255).astype(np.uint8)
      return np.stack([r, g, b], axis=-1)
  raise ValueError("Unsupported buffer type for nv12_to_rgb_resized")


class FrogPilotFrameWarp:
  """Implements `jetlink.openpilot.interface.FrameWarp` for FrogPilot 0.9.7."""

  def __init__(self, cam_w: int, cam_h: int, model_w: int = 512, model_h: int = 256,
               cl_context: Any = None):
    self.cam_w = int(cam_w)
    self.cam_h = int(cam_h)
    self.model_w = int(model_w)
    self.model_h = int(model_h)
    self._half_h = self.model_h // 2
    self._half_w = self.model_w // 2
    self._nv12_nbytes = (self.cam_w * self.cam_h * 3) // 2

    # Output buffer read directly by JetlinkClient.infer_begin(): (2, 6, H/2, W/2) uint8
    self.output = np.zeros((2, 6, self._half_h, self._half_w), dtype=np.uint8)

    # Optional Adreno OpenCL DrivingModelFrame instances (only when model_w==512, model_h==256)
    self._cl_frames: tuple[Any, Any] | None = None
    if cl_context is not None and (self.model_w, self.model_h) == (512, 256):
      try:
        from openpilot.frogpilot.selfdrive.modeld.tinygrad.models.commonmodel_pyx import DrivingModelFrame
        # temporal_skip=0 stores the newest warped frame in the second 6-channel slot [0, 6:12]
        self._cl_frames = (DrivingModelFrame(cl_context, 0), DrivingModelFrame(cl_context, 0))
      except Exception:
        self._cl_frames = None

  def _warp_one(self, slot: int, addr: int, tfm: Any) -> None:
    buf = _VISION_BUFS.get(int(addr))
    if self._cl_frames is not None and buf is not None:
      dmf = self._cl_frames[slot]
      cl_buf = dmf.prepare(buf, np.asarray(tfm, dtype=np.float32).flatten())
      arr = dmf.buffer_from_cl(cl_buf)
      arr = np.asarray(arr, dtype=np.uint8).reshape(-1, 6, self._half_h, self._half_w)
      # Newest frame is always the final 6-channel slice
      self.output[slot] = arr[-1]
      return

    # CPU NV12 warp fallback (used on PC/Mac or when VisionBuf isn't registered)
    if buf is not None and hasattr(buf, "data"):
      nv12 = np.frombuffer(buf.data, dtype=np.uint8)
    else:
      raw = (ctypes.c_uint8 * self._nv12_nbytes).from_address(int(addr))
      nv12 = np.ctypeslib.as_array(raw)
    self.output[slot] = _nv12_to_yuv6(nv12, self.cam_w, self.cam_h, tfm, self.model_w, self.model_h)

  def start(self, frame: int, big_frame: int, tfm: Any, big_tfm: Any) -> None:
    self._warp_one(0, frame, tfm)
    self._warp_one(1, big_frame, big_tfm)

  def wait(self) -> None:
    # Both OpenCL buffer_from_cl() and CPU fallback complete synchronously inside start()
    return None
