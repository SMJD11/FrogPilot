"""FrogPilot 0.9.7 (NTS-Oct31) adapter to jetlink.openpilot (API v4).

IMPORTANT: Top-level imports MUST remain standard library only. `manager`
imports this module to build its process list, and `jetlinkd` runs it as the
resident USB gadget owner (verified by `jetlink.openpilot.testing.check_adapter`).
"""
from __future__ import annotations

import functools
import time
from pathlib import Path

API = 4
OWNER = "jetlinkd"
JETLINK_SHUTDOWN_CAP_S = 30.
UNSUPPORTED = "Jetlink requires a comma 3 or comma 3X"


def supported_device(device_type: str | None = None) -> bool:
  if device_type is None:
    try:
      from openpilot.system.hardware import HARDWARE
      device_type = HARDWARE.get_device_type()
    except Exception:
      return False
  return device_type in ("tici", "tizi", "mici")


def link_on() -> bool:
  from openpilot.frogpilot.jetlink import store
  return store.get_jetlink_mode() in (1, 2)


def model_link_enabled() -> bool:
  """Only a model link can swap models. Port assignment is fixed while onroad."""
  from openpilot.frogpilot.jetlink import store
  return link_on() and not store.alpamayo_usb()


def _cloudlog():
  try:
    from openpilot.common.swaglog import cloudlog
    return cloudlog
  except Exception:
    import logging

    class _FallbackLog:
      def __init__(self):
        self._l = logging.getLogger("frogpilot.jetlink")

      def debug(self, msg, *a, **kw): self._l.debug(msg, *a, **kw)
      def info(self, msg, *a, **kw): self._l.info(msg, *a, **kw)
      def warning(self, msg, *a, **kw): self._l.warning(msg, *a, **kw)
      def error(self, msg, *a, **kw): self._l.error(msg, *a, **kw)
      def exception(self, msg, *a, **kw): self._l.exception(msg, *a, **kw)
      def event(self, name, **fields): self._l.info("%s %s", name, fields)

    return _FallbackLog()


@functools.cache
def _adapter_class():
  from jetlink.openpilot.interface import Keys, ModelFace, OwnerConfig
  from jetlink.openpilot.stock import Stock
  from openpilot.frogpilot.jetlink import store

  class FrogPilotAdapter(Stock):
    """Jetlink Openpilot adapter tailored for prebuilt FrogPilot 0.9.7 (NTS-Oct31)."""

    ADAPTER_MODULE = "openpilot.frogpilot.jetlink.adapter"
    KEYS = Keys(
      link=store.KEY_JETLINK_LINK,
      offroad=store.KEY_IS_OFFROAD,
      progress=store.KEY_JETLINK_PROGRESS,
      spec=store.KEY_JETLINK_SPEC,
      fetch=store.KEY_JETLINK_FETCH,
      big_model=store.KEY_JETLINK_MODEL,
      charge_phone=store.KEY_JETLINK_CHARGE_PHONE,
    )
    # FrogPilot 0.9.7 uses `controlsState` (not 0.11's `selfdriveState`) plus
    # `frogpilotCarState` for Always-On Lateral (AOL) arming/engagement safety.
    IN_CONTROL_SERVICES = ("carState", "carControl", "controlsState", "frogpilotCarState")

    def params_dir(self) -> Path:
      return store.params_dir()

    @functools.cached_property
    def log(self):
      return _cloudlog()

    def get(self, key: str):
      try:
        return store.get_value(key, self.params_dir())
      except Exception:
        return None

    def put(self, key: str, value, *, block: bool = False) -> None:
      store.put_value(key, value, block=block, directory=self.params_dir())

    def remove(self, key: str) -> None:
      store.remove_key(key, directory=self.params_dir())

    def camera(self) -> tuple[int, int, int, int]:
      from openpilot.common.transformations.camera import _ar_ox_config, _os_config
      from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE
      from openpilot.system.hardware import HARDWARE

      cam = _os_config.fcam if HARDWARE.get_device_type() == "mici" else _ar_ox_config.fcam
      return cam.width, cam.height, *MEDMODEL_INPUT_SIZE

    def warp_path(self, cam_w: int, cam_h: int, model_w: int, model_h: int) -> Path:
      # FrogPilot uses `model_warp()` (OpenCL DrivingModelFrame / CPU fallback)
      # rather than openpilot 0.11's tinygrad warp pickle. JetLink's offroad
      # `Warps.built()` still checks `warp_path().is_file()` (interface.py), so
      # point to our warp module sentinel file.
      return self.basedir / "frogpilot" / "jetlink" / "warp.py"

    def model_root(self) -> Path:
      from openpilot.system.hardware.hw import Paths
      return Path("/data/media/0/models") if store.is_agnos() else Path(Paths.comma_home()) / "media" / "0" / "models"

    def parser(self):
      from openpilot.frogpilot.jetlink.parser import JetlinkParser
      return JetlinkParser(ignore_missing=True)

    def model_constants(self):
      from openpilot.frogpilot.selfdrive.modeld.tinygrad.constants import ModelConstants
      return ModelConstants

    def action_function(self):
      from openpilot.frogpilot.selfdrive.modeld.tinygrad.tinygrad_modeld import get_action_from_model
      return get_action_from_model

    def model_face(self) -> ModelFace:
      from openpilot.frogpilot.common.frogpilot_variables import LAT_SMOOTH_SECONDS
      from openpilot.frogpilot.selfdrive.modeld.tinygrad.constants import ModelConstants
      from openpilot.frogpilot.selfdrive.modeld.tinygrad.tinygrad_modeld import LONG_SMOOTH_SECONDS

      return ModelFace(
        parser=self.parser,
        frame_size=lambda w, h: (w * h * 3) // 2,
        desire_len=ModelConstants.DESIRE_LEN,
        constants=self.model_constants(),
        lat_smooth_seconds=LAT_SMOOTH_SECONDS,
        long_smooth_seconds=LONG_SMOOTH_SECONDS,
        get_action_from_model=self.action_function(),
      )

    def engaged(self, sm) -> bool:
      """Return True if openpilot cruise OR FrogPilot Always-On Lateral is active or armed."""
      cc = sm["carControl"]
      if getattr(cc, "enabled", False) or getattr(cc, "latActive", False) or getattr(cc, "longActive", False):
        return True
      cs = sm["controlsState"]
      if getattr(cs, "enabled", False) or getattr(cs, "active", False):
        return True
      fp_cs = sm["frogpilotCarState"]
      if getattr(fp_cs, "alwaysOnLateralEnabled", False) or getattr(fp_cs, "alwaysOnLateralAllowed", False):
        return True
      return False

    def in_control(self) -> bool:
      """Override Stock.in_control() for 0.9.7's top-level `cereal.messaging` import path."""
      import time
      from jetlink.openpilot.stock import RETRY_S

      try:
        if self._sm is None:
          if time.monotonic() < self._sm_after:
            return True
          self._sm_after = time.monotonic() + RETRY_S
          import cereal.messaging as messaging
          self._sm = messaging.SubMaster(list(self.IN_CONTROL_SERVICES))
        services = self.IN_CONTROL_SERVICES
        self._sm.update(0)
        result = not (self._sm.all_alive(services) and self._sm.all_valid(services)) or self.engaged(self._sm)
      except Exception as e:
        text = f"{type(e).__name__}: {e}"
        if self._in_control_error != text:
          self._in_control_error = text
          try:
            self.log.error("jetlink: in_control() failed: %s", text)
          except Exception:
            pass
        return True
      self._in_control_error = None
      return bool(result)

    def model_warp(self, small, cam_w: int, cam_h: int, model_w: int, model_h: int):
      from openpilot.frogpilot.jetlink.warp import FrogPilotFrameWarp

      cl_ctx = getattr(small, "_cl_context", None)
      return FrogPilotFrameWarp(cam_w, cam_h, model_w, model_h, cl_context=cl_ctx)

    def small_reset(self, small):
      """Prepare the local history reset before allowing a remote model to join."""
      inner = getattr(small, "_inner", small)
      arrays = list(inner.numpy_inputs.values())
      arrays.append(inner.prev_desire)
      if hasattr(inner, "full_input_queues"):
        arrays.extend(inner.full_input_queues.q.values())
        arrays.append(inner.full_prev_desired_curv)

      # The combined model's captured graph references these exact buffers.
      # Map them once, as in StarPilot. Never compile tensor assignments or
      # allocate replacement queues on a disconnect. If mapping fails, attach()
      # declines the join and modeld continues running the original local model.
      devices = {}
      for tensor in getattr(inner, "states", {}).values():
        import numpy as np
        from tinygrad import Device
        buf = tensor.uop.base.buffer
        if not buf.is_initialized():
          raise ValueError("JetLink: local model state is not allocated")
        view = buf.as_buffer(force_zero_copy=True)
        if view.readonly or view.nbytes != buf.nbytes:
          raise ValueError("JetLink: local model state cannot be reset in place")
        arrays.append(np.frombuffer(view, dtype=np.uint8))
        devices[buf.device] = Device[buf.device]
      sync = tuple(device.synchronize for device in devices.values())

      def reset():
        for synchronize in sync:
          synchronize()
        for array in arrays:
          array.fill(0)

      return reset

    @classmethod
    def owner_config(cls) -> OwnerConfig:
      from openpilot.common.basedir import BASEDIR

      op = cls()
      return OwnerConfig(
        params_dir=op.params_dir(),
        keys=op.keys,
        chestnut_ids=cls.CHESTNUT_IDS,
        adapter=cls.ADAPTER_MODULE,
        cwd=Path(BASEDIR),
        env={"PYTHONPATH": BASEDIR},
        log_file=cls.OWNER_LOG,
      )

  return FrogPilotAdapter


def adapter():
  return _adapter_class()()


def owner_config():
  return _adapter_class().owner_config()


def main():
  import sys
  from jetlink.openpilot.owner import main as run_owner
  from openpilot.frogpilot.jetlink import store

  def usb_worker():
    if store.alpamayo_usb():
      return [sys.executable, "-m", "openpilot.frogpilot.jetlink.alpamayo_usb"]
    return None

  run_owner(owner_config(), usb_worker=usb_worker)


@functools.cache
def hooks():
  """Process-wide JetLink hook facade. Never raises."""
  try:
    from jetlink.openpilot.hooks import Hooks, Off
  except Exception as e:
    return _NoJetlink(f"jetlink is missing: {e}")
  try:
    if not supported_device():
      return Off(UNSUPPORTED, link_on=link_on)
    return Hooks(API, adapter, link_on=link_on, log=_cloudlog)
  except Exception as e:
    return Off(str(e), link_on=link_on)


def should_run(started, params, CP, frogpilot_toggles=None) -> bool:
  """Manager process predicate (accepts both 3-arg JetLink and 4-arg FrogPilot signatures)."""
  return link_on() and hooks().should_run(started, params, CP)


def offroad_step(should_shutdown: bool, since: float | None, off_ts: float | None) -> tuple[bool, float | None, str | None]:
  """Offroad alert and bounded Jetson power-off. Only the USB model host can be a Jetson."""
  from openpilot.frogpilot.jetlink import store
  mode = store.get_jetlink_mode()
  link = hooks() if mode else None
  reason = link.reason() if link else None
  if mode != 1 or store.alpamayo_usb():
    # A mode change cannot cancel a power-off already committed by hardwared.
    return should_shutdown or since is not None, since, reason
  if should_shutdown and since is None:
    since = time.monotonic()
  capped = since is not None and time.monotonic() - since >= JETLINK_SHUTDOWN_CAP_S
  # The first step clears a stale request even when there is no power-off.
  return link.shutdown_step(should_shutdown, f"offroad since {off_ts}") or capped, since, reason


def record_unavailable_reason(reason: str | None) -> None:
  """Store/clear JetLink's offroad unavailable reason safely without touching params_pyx.so."""
  try:
    from openpilot.frogpilot.jetlink import store

    if reason:
      store.put_value(store.KEY_JETLINK_UNAVAILABLE, reason)
    else:
      store.remove_key(store.KEY_JETLINK_UNAVAILABLE)
  except Exception:
    pass


class SmallModelBridge:
  """Adapts FrogPilot 0.9.7 ModelState.run(..., prepare_only) to JetLink's SmallModel protocol.

  JetLink's JoiningModelState calls `small.run(bufs, transforms, inputs, after_enqueue)`
  where the 4th argument is an optional callback (not FrogPilot's `prepare_only` bool).
  `tinygrad_modeld` sets `prepare_only` on this bridge before each frame, and registers
  live VisionBufs so `FrogPilotFrameWarp` can use Adreno OpenCL when the remote big model
  is driving.
  """

  def __init__(self, inner, cl_context=None):
    self._inner = inner
    self._cl_context = cl_context
    self.prepare_only = False
    self.lat_delay = 0.0
    self.PLANPLUS_CONTROL = 1.0
    self.vision_input_names = list(getattr(inner, "vision_input_names", ["img", "big_img"]))
    self.desire_type = getattr(inner, "desire_type", "desire")
    self.desire_key = self.desire_type
    self.use_lateral_control_params = bool(getattr(inner, "use_lateral_control_params", False))

  def __getattr__(self, name: str):
    if name.startswith("_"):
      raise AttributeError(name)
    return getattr(self._inner, name)

  def prepare_frame(self, main, wide, transform, wide_transform, prepare_only):
    from openpilot.frogpilot.jetlink.warp import register_vision_buf
    register_vision_buf(main)
    if wide is not main:
      register_vision_buf(wide)
    self.prepare_only = prepare_only
    return {"img": main, "big_img": wide}, {"img": transform, "big_img": wide_transform}

  def _remap_for_inner(self, bufs, transforms):
    """Map canonical JetLink keys ('img', 'big_img') to inner model's keys (e.g. 'input_imgs', 'big_input_imgs')."""
    names = getattr(self._inner, "vision_input_names", ["img", "big_img"])
    if all(n in bufs for n in names):
      return bufs, transforms
    main_buf = bufs.get("img") or bufs.get("input_imgs") or next(iter(bufs.values()))
    wide_buf = bufs.get("big_img") or bufs.get("big_input_imgs") or main_buf
    main_tfm = transforms.get("img") if "img" in transforms else transforms.get("input_imgs", next(iter(transforms.values())))
    wide_tfm = transforms.get("big_img") if "big_img" in transforms else transforms.get("big_input_imgs", main_tfm)
    mapped_bufs = {n: wide_buf if "big" in n else main_buf for n in names}
    mapped_tfms = {n: wide_tfm if "big" in n else main_tfm for n in names}
    return mapped_bufs, mapped_tfms

  def run(self, bufs, transforms, inputs, after_enqueue=None):
    mapped_bufs, mapped_tfms = self._remap_for_inner(bufs, transforms)
    result = self._inner.run(mapped_bufs, mapped_tfms, inputs, self.prepare_only)
    if callable(after_enqueue):
      after_enqueue()
    return result


class _NoJetlink:
  """Fallback facade when jetlink_repo is missing or incompatible; matches jetlink.openpilot.hooks.Off."""

  def __init__(self, why: str):
    self._why = why

  def should_run(self, started, params, CP, frogpilot_toggles=None) -> bool:
    return False

  def status(self):
    return None

  def reason(self) -> str | None:
    return self._why if link_on() else None

  def prepare(self, chestnut: bool) -> bool:
    return False

  def attach(self, model, small, cam_w: int, cam_h: int):
    return model

  def handed_over(self, model) -> bool:
    return False

  def state(self, model) -> str:
    return "none"

  def shutdown_step(self, should_shutdown: bool, reason: str = "") -> bool:
    return should_shutdown

  def runtime(self):
    return None

  def swap_events(self, tick_s: float):
    return None
