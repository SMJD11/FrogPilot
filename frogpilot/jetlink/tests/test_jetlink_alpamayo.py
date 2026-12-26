"""Conformance, safety, and integration tests for FrogPilot JetLink + Alpamayo 2 Edge."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest import SkipTest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))


def _isolated_env(tmp: Path):
  os.environ["PARAMS_ROOT"] = str(tmp / "params")
  os.environ["OPENPILOT_PREFIX"] = "test"
  os.environ["ALPAMAYO_RUNTIME_PATH"] = str(tmp / "alpamayo_runtime.json")
  os.environ["ALPAMAYO_PLAN_PATH"] = str(tmp / "alpamayo_plan.json")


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


def test_alpamayo_fusion_coordinate_sign_and_modes():
  from openpilot.frogpilot.jetlink.alpamayo_fusion import (
    AlpamayoPrediction,
    MODE_FULL_PLAN,
    MODE_LONG_ASSIST,
    MODE_SHADOW,
    T_IDXS,
    fuse_model_output,
    time_shift_to_openpilot_plan,
  )

  # Left turn in Alpamayo FLU (+X forward, +Y LEFT, +yaw LEFT)
  t = (np.arange(64, dtype=np.float32) + 1.0) * 0.1
  v = 10.0
  w_left = 0.08  # rad/s left turn
  yaw_flu = w_left * t
  r = v / w_left
  xyz_flu = np.stack([r * np.sin(yaw_flu), r * (1.0 - np.cos(yaw_flu)), np.zeros_like(t)], axis=-1).astype(np.float32)

  t0 = 100.0
  pred = AlpamayoPrediction(
    frame_id=10,
    capture_mono_s=t0,
    received_mono_s=t0 + 0.72,
    latency_ms=720.0,
    preset="L4",
    traj_xyz_flu=xyz_flu,
    traj_yaw_flu=yaw_flu,
    cot_text="Gentle left turn",
    should_stop=False,
    min_accel=0.0,
  )

  # Evaluate at t = t0 + 0.72s (simulating 720 ms L4 latency!)
  shifted = time_shift_to_openpilot_plan(pred, now_s=t0 + 0.72, v_ego=10.0)
  plan = shifted["plan"]
  # Origin anchored at 0 after SE(2) time shift
  assert abs(plan[0, 0]) < 1e-5 and abs(plan[0, 1]) < 1e-5 and abs(plan[0, 11]) < 1e-5
  # Left turn in FLU (+Y, +yaw) MUST be negative Y and negative yaw in openpilot FRD (+Y right, +yaw right)!
  idx_2s = int(np.argmin(np.abs(T_IDXS - 2.0)))
  assert plan[idx_2s, 0] > 15.0, f"expected forward progress > 15m, got {plan[idx_2s, 0]}"
  assert plan[idx_2s, 1] < -1.0, f"expected negative FRD Y for left turn, got {plan[idx_2s, 1]}"
  assert plan[idx_2s, 11] < -0.1, f"expected negative FRD yaw for left turn, got {plan[idx_2s, 11]}"

  # Straight NTS baseline at 12 m/s
  nts_plan = np.zeros((1, 33, 15), dtype=np.float32)
  nts_plan[0, :, 0] = 12.0 * T_IDXS
  nts_plan[0, :, 3] = 12.0
  nts_out = {"plan": nts_plan.copy(), "desired_curvature": np.zeros((1, 1), dtype=np.float32)}

  # 1. Shadow mode must leave NTS untouched
  out_sh, tel_sh = fuse_model_output(nts_out, pred, MODE_SHADOW, t0 + 0.72, 10.0)
  assert out_sh is nts_out
  assert tel_sh["shadow"] is True and tel_sh["active"] is False and tel_sh["cot_text"] == "Gentle left turn"

  # 2. Long-Assist mode must NOT touch lateral Y/yaw, ONLY cap longitudinal speed/accel
  out_la, tel_la = fuse_model_output(nts_out, pred, MODE_LONG_ASSIST, t0 + 0.72, 10.0)
  assert tel_la["active"] is True
  assert np.allclose(out_la["plan"][0, :, 1], 0.0)  # lateral completely untouched
  assert out_la["plan"][0, idx_2s, 3] <= 10.5       # capped down toward Alpamayo's 10 m/s

  # 3. Full-Plan mode fuses lateral & longitudinal cleanly and updates desired_curvature
  out_fp, tel_fp = fuse_model_output(nts_out, pred, MODE_FULL_PLAN, t0 + 0.72, 10.0)
  assert tel_fp["active"] is True
  assert out_fp["plan"][0, idx_2s, 1] < -1.0
  assert out_fp["desired_curvature"][0, 0] < -0.002  # negative curvature = left turn in openpilot

  # 4. Stale prediction (> 2.0s old) falls back cleanly to pure NTS
  out_stale, tel_stale = fuse_model_output(nts_out, pred, MODE_FULL_PLAN, t0 + 2.5, 10.0)
  assert out_stale is nts_out and tel_stale["active"] is False and "stale" in tel_stale["reason"]

  # 5. NaN prediction falls back cleanly to pure NTS
  bad_xyz = xyz_flu.copy()
  bad_xyz[5, 1] = np.nan
  bad_pred = AlpamayoPrediction(11, t0, t0 + 0.5, 500.0, "L4", bad_xyz, yaw_flu, "bad", False, 0.0)
  out_nan, tel_nan = fuse_model_output(nts_out, bad_pred, MODE_FULL_PLAN, t0 + 0.5, 10.0)
  assert out_nan is nts_out and tel_nan["reason"] == "non_finite"


def test_alpamayo_tcp_end_to_end_mock():
  from openpilot.frogpilot.jetlink import store
  from openpilot.frogpilot.jetlink.alpamayo_client import AlpamayoCoPilot
  from openpilot.frogpilot.jetlink.alpamayo_fusion import T_IDXS

  srv_path = Path(os.environ.get("ALPAMAYO_SERVER_PATH", REPO_ROOT.parent / "alpamayo_mac_test/alpamayo2-edge/scripts/run_alpamayo_jetlink_server.py"))
  try:
    with srv_path.open("rb"):
      pass
  except (FileNotFoundError, PermissionError) as exc:
    raise SkipTest(f"Optional external MLX server unavailable: {exc}") from exc
  spec = importlib.util.spec_from_file_location("alp_srv", str(srv_path))
  alp_srv = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(alp_srv)

  # Find a free localhost port
  with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]

  stop_ev = threading.Event()
  engine = alp_srv.MockAlpamayoEngine("L4")
  srv_thread = threading.Thread(target=alp_srv.serve, args=("127.0.0.1", port, engine, stop_ev), daemon=True)
  srv_thread.start()
  time.sleep(0.15)

  with tempfile.TemporaryDirectory() as td:
    _isolated_env(Path(td))
    store.put_value(store.KEY_ALPAMAYO_MODE, 1)  # Shadow
    store.put_value(store.KEY_ALPAMAYO_HOST, f"127.0.0.1:{port}")
    store.put_value(store.KEY_ALPAMAYO_PRESET, "L4")

    copilot = AlpamayoCoPilot()
    try:
      fake_rgb = np.zeros((320, 512, 3), dtype=np.uint8)
      now = time.monotonic()
      assert copilot.submit(
        now_s=now, frame_id=1, buf_main=fake_rgb, buf_extra=fake_rgb,
        v_ego=11.0, a_ego=0.0, yaw_rate_flu=0.0, steering_angle_deg=0.0, desire=0,
        nav_msg=SimpleNamespace(maneuverType="turn", maneuverModifier="right", maneuverPrimaryText="Main St", maneuverDistance=40.0),
      ) is True

      # Wait up to 2s for async round-trip
      deadline = time.monotonic() + 2.0
      while copilot._frames_done == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
      assert copilot._frames_done >= 1, f"no response received; error={copilot._last_error}"

      nts_plan = np.zeros((1, 33, 15), dtype=np.float32)
      nts_plan[0, :, 0] = 11.0 * T_IDXS
      nts_plan[0, :, 3] = 11.0
      copilot.apply({"plan": nts_plan}, time.monotonic(), 11.0)
      rt = store.read_alpamayo_runtime()
      assert rt is not None and rt["connected"] is True
      assert "Turn right in 40 meters onto Main St" in rt["cot_text"]
    finally:
      copilot.close()
      stop_ev.set()
      srv_thread.join(timeout=2.0)


if __name__ == "__main__":
  tests = [
    test_jetlink_adapter_conformance,
    test_engaged_respects_frogpilot_aol,
    test_frame_warp_conformance_and_cpu_output,
    test_small_model_bridge_remaps_v7_keys,
    test_alpamayo_fusion_coordinate_sign_and_modes,
    test_alpamayo_tcp_end_to_end_mock,
  ]
  skipped = 0
  for fn in tests:
    t0 = time.perf_counter()
    try:
      fn()
    except SkipTest as exc:
      skipped += 1
      print(f"SKIP  {fn.__name__}: {exc}")
      continue
    print(f"PASS  {fn.__name__} ({(time.perf_counter() - t0)*1e3:.0f} ms)")
  print(f"\n{len(tests) - skipped} passed, {skipped} skipped")
