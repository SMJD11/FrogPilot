"""Conformance, safety, and integration tests for FrogPilot JetLink."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))


def _isolated_env(tmp: Path):
  os.environ["PARAMS_ROOT"] = str(tmp / "params")
  os.environ["OPENPILOT_PREFIX"] = "test"


def test_jetlink_adapter_conformance():
  from jetlink.openpilot.testing import check_adapter, check_fallback, check_seam, install_guard
  from openpilot.frogpilot.jetlink import adapter as jetlink_adapter

  with tempfile.TemporaryDirectory() as td:
    _isolated_env(Path(td))
    guard = install_guard()
    guard.start()
    try:
      problems = check_adapter(
        jetlink_adapter,
        heavy=("openpilot.common.params", "openpilot.common.swaglog", "cereal"),
      )
      assert problems == [], f"check_adapter failed: {problems}"

      seam_problems = check_seam(REPO_ROOT / "frogpilot/selfdrive/modeld/tinygrad/tinygrad_modeld.py")
      assert seam_problems == [], f"check_seam failed: {seam_problems}"

      hooks = (
        "should_run", "status", "reason", "prepare", "attach",
        "handed_over", "state", "shutdown_step", "runtime", "swap_events",
      )
      fb_problems = check_fallback(
        jetlink_adapter._NoJetlink("jetlink missing"),
        hooks,
        link_on=jetlink_adapter.link_on,
      )
      assert fb_problems == [], f"check_fallback failed: {fb_problems}"
    finally:
      leaks = guard.stop()
      assert leaks == [], f"Test touched machine paths: {leaks}"


def test_engaged_respects_frogpilot_aol():
  from openpilot.frogpilot.jetlink import adapter as jetlink_adapter

  with tempfile.TemporaryDirectory() as td:
    _isolated_env(Path(td))
    op = jetlink_adapter.adapter()

    def make_sm(*, enabled=False, lat=False, lon=False, cs_en=False, cs_act=False, aol_en=False, aol_allow=False):
      return {
        "carControl": SimpleNamespace(enabled=enabled, latActive=lat, longActive=lon),
        "controlsState": SimpleNamespace(enabled=cs_en, active=cs_act),
        "frogpilotCarState": SimpleNamespace(alwaysOnLateralEnabled=aol_en, alwaysOnLateralAllowed=aol_allow),
      }

    assert op.engaged(make_sm()) is False
    assert op.engaged(make_sm(enabled=True)) is True
    assert op.engaged(make_sm(lat=True)) is True
    assert op.engaged(make_sm(cs_en=True)) is True
    assert op.engaged(make_sm(aol_en=True)) is True
    assert op.engaged(make_sm(aol_allow=True)) is True


def test_frame_warp_conformance_and_cpu_output():
  from jetlink.openpilot.interface import FrameWarp, conformance
  from openpilot.frogpilot.jetlink.warp import FrogPilotFrameWarp

  w, h = 640, 480
  warp = FrogPilotFrameWarp(w, h, 512, 256, cl_context=None)
  assert conformance(warp, FrameWarp) == []
  assert warp.output.shape == (2, 6, 128, 256)
  assert warp.output.dtype == np.uint8

  nv12_a = np.full((w * h * 3) // 2, 120, dtype=np.uint8)
  nv12_b = np.full((w * h * 3) // 2, 200, dtype=np.uint8)
  eye = np.eye(3, dtype=np.float32)
  warp.start(nv12_a.ctypes.data, nv12_b.ctypes.data, eye, eye)
  warp.wait()
  assert warp.output[0, 0, 64, 128] == 120
  assert warp.output[1, 0, 64, 128] == 200


def test_small_model_bridge_remaps_v7_keys():
  from openpilot.frogpilot.jetlink.adapter import SmallModelBridge

  seen = {}

  class FakeV7:
    vision_input_names = ["input_imgs", "big_input_imgs"]
    desire_type = "desire"
    use_lateral_control_params = True

    def run(self, bufs, transforms, inputs, prepare_only):
      seen["buf_keys"] = sorted(bufs.keys())
      seen["tfm_keys"] = sorted(transforms.keys())
      seen["prepare_only"] = prepare_only
      return {"ok": True}

  bridge = SmallModelBridge(FakeV7())
  bridge.prepare_only = True
  ran_cb = []
  res = bridge.run({"img": "A", "big_img": "B"}, {"img": 1, "big_img": 2}, {}, lambda: ran_cb.append(1))
  assert res == {"ok": True}
  assert seen["buf_keys"] == ["big_input_imgs", "input_imgs"]
  assert seen["tfm_keys"] == ["big_input_imgs", "input_imgs"]
  assert seen["prepare_only"] is True
  assert ran_cb == [1]
