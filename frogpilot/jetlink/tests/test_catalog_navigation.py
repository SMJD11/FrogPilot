"""Exercise the picker and Mapbox-to-ALPM path without device-specific binaries."""
import socket
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from jetlink.openpilot.models import Models
from jetlink.registry.index import NetworkError, parse_index
from openpilot.frogpilot.jetlink import adapter, alpamayo_client, catalog, store
from openpilot.frogpilot.jetlink.alpamayo_client import (
  AlpamayoCoPilot, current_navigation, format_nav_instruction, MSG_REQ, MSG_RESP, pack_message, recv_message,
)
from openpilot.frogpilot.jetlink.alpamayo_fusion import MODE_LONG_ASSIST, MODE_SHADOW, T_IDXS
from openpilot.frogpilot.jetlink.alpamayo_supervisor import parse_nav_turn_intent


@pytest.fixture
def isolated(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path / "params"))
  monkeypatch.setenv("ALPAMAYO_PLAN_PATH", str(tmp_path / "plan"))
  monkeypatch.setenv("ALPAMAYO_RUNTIME_PATH", str(tmp_path / "runtime"))
  monkeypatch.setenv("ALPAMAYO_SUPERVISOR_PATH", str(tmp_path / "supervisor"))
  monkeypatch.setattr(adapter._adapter_class(), "model_root", lambda self: tmp_path / "models")
  monkeypatch.setattr(catalog, "_retry_after", 0)
  monkeypatch.setattr(catalog, "_refresh_error", None)


@pytest.mark.parametrize("link,usb,expected", [(0, False, False), (1, False, True), (1, True, False), (2, False, True)])
def test_model_link_port_assignment(isolated, link, usb, expected):
  store.put_value(store.KEY_JETLINK_LINK, link)
  store.put_value(store.KEY_ALPAMAYO_USB, usb)
  assert adapter.model_link_enabled() is expected


def test_ios_join_and_unplug_with_alpamayo_off(isolated, monkeypatch):
  from unittest.mock import Mock
  from jetlink.openpilot.joining import JoiningModelState

  store.put_value(store.KEY_JETLINK_LINK, 2)
  store.put_value(store.KEY_JETLINK_CHARGE_PHONE, True)
  store.put_value(store.KEY_ALPAMAYO_MODE, 0)
  store.put_value(store.KEY_ALPAMAYO_PRESET, "A2")
  assert adapter.model_link_enabled() and not store.get_alpamayo_mode()
  # Exercise the real join, engagement interlock, handover and fallback.
  # Substitute only the USB peer, background I/O and inference.
  monkeypatch.setattr(JoiningModelState, "_join_loop", lambda self: None)
  monkeypatch.setattr(JoiningModelState, "_write_loop", lambda self: None)
  engaged = False
  reset = Mock()
  small = SimpleNamespace(run=Mock(return_value="local"), lat_delay=0., chestnut=False)
  bridge = adapter.SmallModelBridge(small)
  register = Mock()
  monkeypatch.setattr("openpilot.frogpilot.jetlink.warp.register_vision_buf", register)
  big = SimpleNamespace(run=Mock(return_value="remote"), lat_delay=0., behind=False, chestnut=True)
  in_control = Mock(side_effect=lambda: engaged)
  joined = JoiningModelState(bridge, Mock(), lambda *args: big, reset_small=reset, progress=Mock(),
                             log=Mock(), in_control=in_control)

  def run():
    if joined.chestnut or joined.big_model_available:
      frames, warps = bridge.prepare_frame(1, 2, 3, 4, False)
      return joined.run(frames, warps, {})
    return small.run({}, {}, {}, False)

  try:
    for _ in range(12000):
      assert run() == "local" and not joined.chestnut
    register.assert_not_called()
    in_control.assert_not_called()
    assert small.run.call_count == 12000
    assert joined.handovers == 0
    for cycle in range(3):
      engaged = True
      joined._joined = (Mock(), Mock())
      joined._available = True
      for _ in range(5):
        assert run() == "local" and not joined.chestnut
      assert joined.big_model_state == "ready"
      engaged = False
      big.run.side_effect = None
      assert run() == "remote" and joined.chestnut
      engaged = True
      assert run() == "remote" and joined.chestnut
      big.run.side_effect = ConnectionError("disconnected")
      assert run() == "local" and not joined.chestnut
      assert not joined.big_model_available
      assert reset.call_count == cycle + 1
      assert joined.handovers == 2 * (cycle + 1)
  finally:
    joined.close()


def test_disable_stops_tcp_worker_and_ignores_settings(isolated, monkeypatch):
  store.put_value(store.KEY_ALPAMAYO_MODE, MODE_SHADOW)
  client = AlpamayoCoPilot()
  store.put_value(store.KEY_ALPAMAYO_MODE, 0)
  base = {}
  try:
    assert client.apply(base, 10, 0) is base
    client._thread.join(timeout=2)
    assert not client._thread.is_alive()
    monkeypatch.setattr(store, "get_alpamayo_mode", lambda: pytest.fail("polled mode after Off"))
    monkeypatch.setattr(client._ego, "update", lambda *a: pytest.fail("updated motion history after Off"))
    assert not client.submit(now_s=20., frame_id=100, buf_main=None, buf_extra=None, v_ego=0., a_ego=0.,
                             yaw_rate_flu=0., steering_angle_deg=0., desire=0)
    assert client.apply(base, 20, 0) is base
  finally:
    client.close()


@pytest.mark.parametrize("online", [False, True])
def test_tcp_resize_after_connect_on_worker(isolated, monkeypatch, online):
  store.put_value(store.KEY_ALPAMAYO_MODE, MODE_SHADOW)
  ready = threading.Event()
  calls = []
  def connect(*args, **kwargs):
    if not online:
      raise ConnectionRefusedError("offline")
    assert ready.wait(2)
    return SimpleNamespace(setsockopt=lambda *a: None, settimeout=lambda *a: None, close=lambda: None,
                           sendall=lambda data: None)

  def resize(frame, w, h):
    calls.append((threading.get_ident(), frame.data[0], frame.stride, frame.uv_offset))
    return np.zeros((h, w, 3), np.uint8)

  monkeypatch.setattr(socket, "create_connection", connect)
  monkeypatch.setattr(alpamayo_client, "nv12_to_rgb_resized", resize)
  monkeypatch.setattr(alpamayo_client, "recv_message", lambda sock: (MSG_RESP, {"ok": True, "frame_id": 7}, bytes(1024)))
  buffers = [SimpleNamespace(width=4, height=2, stride=8, uv_offset=16, data=bytearray([n]*24)) for n in (1, 2)]
  client = AlpamayoCoPilot()
  try:
    assert client.submit(now_s=time.monotonic(), frame_id=7, buf_main=buffers[0], buf_extra=buffers[1],
                         v_ego=0, a_ego=0, yaw_rate_flu=0, steering_angle_deg=0, desire=0)
    for buf in buffers:
      buf.data[0] = 0
    ready.set()
    end = time.monotonic() + 3
    while client._busy and time.monotonic() < end:
      time.sleep(.01)
    assert not client._busy
    if online:
      assert calls == [(client._thread.ident, n, 8, 16) for n in (2, 1)]
      assert client._connected
    else:
      assert not calls and "offline" in client._last_error
  finally:
    ready.set()
    client.close()


def test_tcp_retries_without_capturing_stale_frames(isolated, monkeypatch):
  store.put_value(store.KEY_ALPAMAYO_MODE, MODE_SHADOW)
  monkeypatch.setattr(alpamayo_client, "MIN_SUBMIT_INTERVAL_S", 0)
  captured = []
  sent = []
  attempts = iter([False, False, True])

  def connect(*args, **kwargs):
    if not next(attempts):
      raise TimeoutError("offline")
    return SimpleNamespace(setsockopt=lambda *a: None, settimeout=lambda *a: None, close=lambda: None, sendall=sent.append)

  def snapshot(frame):
    captured.append(int(frame[0, 0, 0]))
    return frame.copy()

  monkeypatch.setattr(socket, "create_connection", connect)
  monkeypatch.setattr(alpamayo_client, "_snapshot", snapshot)
  monkeypatch.setattr(alpamayo_client, "recv_message", lambda sock: (MSG_RESP, {"ok": True, "frame_id": 4}, bytes(1024)))
  client = AlpamayoCoPilot()
  try:
    for i in range(1, 5):
      frame = np.full((320, 576, 3), i, np.uint8)
      assert client.submit(now_s=time.monotonic(), frame_id=i, buf_main=frame, buf_extra=None,
                           v_ego=0, a_ego=0, yaw_rate_flu=0, steering_angle_deg=0, desire=0)
      end = time.monotonic() + 3
      while client._busy and time.monotonic() < end:
        time.sleep(.01)
      assert not client._busy
      if i < 4:
        assert captured == [1] and not sent and not client._connected
    assert captured == [1, 4] and len(sent) == 1
    assert client._connected and client._latest_pred.frame_id == 4
  finally:
    client.close()


@pytest.mark.parametrize("mode,expected", [(MODE_SHADOW, [1, 2, 2]), (MODE_LONG_ASSIST, [1, 1, 2, 2, 2])])
def test_only_shadow_skips_repeated_telemetry(isolated, monkeypatch, mode, expected):
  store.put_value(store.KEY_ALPAMAYO_MODE, mode)
  calls = []
  def fuse(base, pred, *args, **kwargs):
    calls.append(pred.frame_id)
    return base, {"nav_text": "Follow lane"}

  monkeypatch.setattr(alpamayo_client, "fuse_model_output", fuse)
  client = AlpamayoCoPilot()
  monkeypatch.setattr(client, "_publish_plan_packet", lambda *a: None)
  try:
    base = {}
    for t, frame in [(10, 1), (10.05, 1), (10.1, 2), (10.15, 2), (10.5, 2)]:
      client._latest_pred = SimpleNamespace(frame_id=frame, nav_text="Follow lane")
      assert client.apply(base, t, 10) is base
    assert calls == expected
  finally:
    client.close()


def test_picker_cache_and_provisioning(isolated, monkeypatch):
  ref, oid = "a" * 40, "b" * 64
  entry = dict(ref=ref, oid=oid, size=123, name="Big", is_20hz=True)
  data = dict(schema=1, default=ref, models=[entry, dict(entry, ref="c" * 40, is_20hz=False)])
  monkeypatch.setattr("jetlink.registry.index.fetch_index", lambda: (data, parse_index(data)))
  with pytest.raises(PermissionError):
    catalog.select_model(ref)
  assert not catalog.catalog(True)["models"]
  store.put_value(store.KEY_IS_OFFROAD, True)
  assert catalog.catalog(True)["models"] == [{"name": "Big", "ref": ref, "size": 123}]
  for invalid in [None, "c" * 40, "unknown"]:
    with pytest.raises(ValueError):
      catalog.select_model(invalid)
  catalog.select_model(ref)
  assert catalog.catalog()["selected"] == ref
  models = Models(adapter.adapter())
  assert models.selected_slot() == {"ref": ref, "sha256": oid, "name": "Big"}
  assert models.resolve(ref, None) == (oid, 123)

  def offline():
    raise NetworkError("offline")

  monkeypatch.setattr("jetlink.registry.index.fetch_index", offline)
  monkeypatch.setattr(catalog, "_retry_after", 0)
  result = catalog.catalog(True)
  assert result["error"] and result["selected"] == ref
  store.put_value(store.KEY_IS_OFFROAD, False)
  with pytest.raises(PermissionError):
    catalog.select_model("")
  store.put_value(store.KEY_IS_OFFROAD, True)
  catalog.select_model("")
  assert store.get_value(store.KEY_JETLINK_MODEL) is None


def banner(monkeypatch, distance):
  # navd's banner parser is pure Python, but the Params extension is AGNOS-only.
  monkeypatch.setitem(sys.modules, "openpilot.common.params", SimpleNamespace(Params=object))
  from openpilot.selfdrive.navd.helpers import parse_banner_instructions
  primary = {"type": "turn", "modifier": "right", "text": "Left Fork Road"}
  fields = parse_banner_instructions([{"primary": primary, "distanceAlongGeometry": 250}], distance)
  return SimpleNamespace(**fields, maneuverDistance=distance)


def test_mapbox_turn_threshold_and_freshness(monkeypatch):
  msg = banner(monkeypatch, 45)
  assert parse_nav_turn_intent(format_nav_instruction(msg)) == (True, "right")
  for distance in [45.1, 100, 251, -1, float("nan")]:
    assert parse_nav_turn_intent(format_nav_instruction(banner(monkeypatch, distance))) == (False, "none")
  class Messages(dict):
    seen = {"navInstruction": True}
    valid = {"navInstruction": True}
    recv_time = {"navInstruction": 10.0}
  sm = Messages(navInstruction=msg)
  assert current_navigation(sm, 11.9) is msg
  assert current_navigation(sm, 12.0) is None
  sm.valid["navInstruction"] = False
  assert current_navigation(sm, 10.1) is None


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("mode, big", [(MODE_SHADOW, False), (MODE_LONG_ASSIST, False), (MODE_LONG_ASSIST, True)])
def test_route_round_trip(isolated, monkeypatch, cancel, mode, big):
  store.put_value(store.KEY_ALPAMAYO_MODE, mode)
  store.put_value(store.KEY_ALPAMAYO_NAV_TURN_LAT, True)
  store.put_value(store.KEY_ALPAMAYO_PRESET, "A2")
  frame = np.zeros((320, 576, 3), dtype=np.uint8)
  msg = banner(monkeypatch, 40)
  with socket.socket() as server:
    server.bind(("127.0.0.1", 0))
    server.listen()
    server.settimeout(3)
    store.put_value(store.KEY_ALPAMAYO_HOST, f"127.0.0.1:{server.getsockname()[1]}")
    client = AlpamayoCoPilot()
    def submit(nav):
      return client.submit(now_s=time.monotonic(), frame_id=12, buf_main=frame, buf_extra=frame,
                           v_ego=10, a_ego=0, yaw_rate_flu=0, steering_angle_deg=0, desire=0, nav_msg=nav)
    try:
      assert submit(msg)
      conn, _ = server.accept()
      with conn:
        conn.settimeout(3)
        kind, meta, images = recv_message(conn)
        assert kind == MSG_REQ and meta["preset"] == "A2"
        assert len(images) == meta["wide_len"] + meta["tele_len"]
        assert meta["nav_text"] == "Turn right in 40 meters onto Left Fork Road"
        if cancel:
          assert not submit(None)
        xyz = np.zeros((64, 3), dtype=np.float32)
        # Synthetic rightward curve in Alpamayo's forward-left-up coordinates.
        angle = np.arange(1, 65, dtype=np.float32) / 80
        xyz[:, 0] = 80 * np.sin(angle)
        xyz[:, 1] = -80 * (1 - np.cos(angle))
        payload = xyz.tobytes() + (-angle).tobytes()
        conn.sendall(pack_message(MSG_RESP, {"ok": True, "frame_id": 12}, payload))
        deadline = time.monotonic() + 2
        while client._busy and time.monotonic() < deadline:
          time.sleep(.01)
        assert not client._busy and not client._last_error
        plan = np.zeros((1, 33, 15), np.float32)
        plan[0, :, 0] = 10 * T_IDXS
        plan[0, :, 3] = 10
        base = {"plan": plan, "action": np.zeros((1, 4), np.float32)}
        result = client.apply(base, time.monotonic(), 10, jetlink_big_active=big)
        if mode == MODE_SHADOW or cancel:
          assert result is base
        if mode == MODE_LONG_ASSIST and not cancel and not big:
          assert result["plan"][0, 15, 1] > 0
          assert result["action"][0, 0] > 0
        else:
          assert not result["plan"][0, :, 1].any()
          assert result["action"][0, 0] == 0
        if cancel:
          assert not store.read_alpamayo_plan() and client._latest_pred is None
        else:
          assert store.read_alpamayo_plan()["nav_text"] == meta["nav_text"]
          assert store.read_alpamayo_runtime()["nav_turn_active"]
          submit(None)
          assert not store.read_alpamayo_plan()
    finally:
      client.close()


@pytest.mark.parametrize("mode, expected", [(1, "usb"), (2, "ios")])
def test_apple_mode_survives_manager_cleanup(isolated, mode, expected):
  from pathlib import Path
  from jetlink.openpilot.settings import FileParams, Settings

  config = adapter.owner_config()
  owner = Settings(FileParams(config.params_dir), config.keys)
  launch = (Path(__file__).resolve().parents[3] / "launch_chffrplus.sh").read_text()
  assert f"boot /data/params/d/{config.keys.link} " in launch
  store.put_value(store.KEY_JETLINK_LINK, mode)
  store.put_value(store.KEY_JETLINK_MODEL, {"ref": "a" * 40})
  store.put_value(store.KEY_JETLINK_SPEC, {"ready": True})
  store.put_value(store.KEY_JETLINK_FETCH, {"state": "downloading"})
  store.put_value(store.KEY_ALPAMAYO_MODE, 1)
  store.put_value(store.KEY_ALPAMAYO_HOST, "localhost:8765")
  store.clear_session_status()
  assert store.get_value(store.KEY_JETLINK_FETCH) is None
  for parked in (True, False, True):
    # Simulate clearAll on this temporary prefix, then manager's write_onroad_params.
    for entry in config.params_dir.iterdir():
      if entry.is_file() and entry.name != "IsOffroad":
        entry.unlink()
    (config.params_dir / "IsOffroad").write_text(str(int(parked)))
    assert adapter.link_on() and owner.mode() == expected
    assert owner.offroad() == parked
    assert adapter.adapter().get(config.keys.spec)["ready"]
    assert adapter.adapter().get(config.keys.big_model)["ref"] == "a" * 40
    assert store.get_alpamayo_mode() == 1
    assert store.get_alpamayo_host() == "localhost:8765"


def test_alpamayo_usb_worker(isolated, monkeypatch):
  import json
  from jetlink.client import JetlinkClient
  from jetlink.comma import lending
  from jetlink.protocol import Msg
  from jetlink.transport.base import Message
  from openpilot.frogpilot.jetlink.alpamayo_client import HEADER_STRUCT, MSG_PING, MSG_PONG

  store.put_value(store.KEY_JETLINK_LINK, 1)
  store.put_value(store.KEY_ALPAMAYO_MODE, 3)
  store.put_value(store.KEY_ALPAMAYO_USB, True)
  assert store.get_alpamayo_mode() == MODE_SHADOW
  sent, closed = [], []

  class Endpoint:
    def send(self, kind, seq, parts, timeout):
      assert kind == Msg.ALPAMAYO_REQ
      self.seq = seq
      data, = parts
      magic, version, kind, meta_len, size = HEADER_STRUCT.unpack_from(data)
      assert magic == b"ALPM" and version == 1 and len(data) == 16 + meta_len + size
      meta = json.loads(data[16:16 + meta_len])
      sent.append((kind, meta))
      if kind == MSG_PING:
        self.reply = pack_message(MSG_PONG, dict(ok=True, engine="RealAlpamayoEngine"))
      else:
        assert size == 2 * 576 * 320 * 3 and meta["img_format"] == "rgb"
        self.reply = pack_message(MSG_RESP, dict(ok=True, frame_id=meta["frame_id"], n_steps=64,
                                                 capture_timestamp_us=meta["timestamp_us"]), bytes(1024))

    def recv(self, timeout):
      if len(sent) > 2:
        raise ConnectionError("unplugged")
      return Message(Msg.ALPAMAYO_RESP, self.seq, 0, memoryview(self.reply))

    def close(self):
      closed.append("endpoints")

  loan = SimpleNamespace(mount="test", udc="fake", cable=False, bounce=None, close=lambda: closed.append("loan"))
  monkeypatch.setattr(lending, "borrow", lambda *a, **kw: loan)
  monkeypatch.setattr(JetlinkClient, "open_borrowed_ffs", lambda *a, **kw: JetlinkClient(Endpoint()))
  monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("unexpected TCP"))
  monkeypatch.setattr("openpilot.frogpilot.jetlink.alpamayo_client.MIN_SUBMIT_INTERVAL_S", 0)
  frame = np.zeros((320, 576, 3), dtype=np.uint8)
  msg = banner(monkeypatch, 40)
  client = AlpamayoCoPilot()

  def submit(index):
    assert client.submit(now_s=time.monotonic(), frame_id=index, buf_main=frame, buf_extra=frame, v_ego=0,
                         a_ego=0, yaw_rate_flu=0, steering_angle_deg=0, desire=0, nav_msg=msg)
    end = time.monotonic() + 3
    while client._busy and time.monotonic() < end:
      time.sleep(.01)
    assert not client._busy

  try:
    submit(1)
    assert sent == [(MSG_PING, {"preset": "A2", "reset": True})] and not client._connected
    submit(2)
    assert client._connected and client._latest_pred.frame_id == 2
    assert sent[1][1]["nav_text"] == "Turn right in 40 meters onto Left Fork Road"
    base = {"plan": np.zeros((1, 33, 15), np.float32), "action": np.zeros((1, 4), np.float32)}
    assert client.apply(base, time.monotonic(), 0) is base
    submit(3)
    assert not client._connected and "unplugged" in client._last_error
    assert closed == ["endpoints", "loan"]
    assert client.apply(base, time.monotonic(), 0) is base
  finally:
    client.close()


def test_usb_rejects_bad_packet_and_wrong_lease(isolated, monkeypatch):
  from jetlink.comma import lending
  from openpilot.frogpilot.jetlink.alpamayo_usb import AlpamayoUSB, unpack_reply
  closed = []
  loan = SimpleNamespace(cable=True, close=lambda: closed.append(True))
  monkeypatch.setattr(lending, "borrow", lambda *a, **kw: loan)
  with pytest.raises(ConnectionError):
    AlpamayoUSB()
  assert closed
  with pytest.raises(ValueError):
    unpack_reply(pack_message(MSG_RESP, {"ok": True}, bytes(1025)))
  with pytest.raises(ValueError):
    unpack_reply(pack_message(MSG_RESP, {"ok": True})[:-1])


def test_pond_usb_selection_and_exit(isolated, monkeypatch):
  import asyncio
  import json
  from aiohttp import web

  async def read_json(body):
    return body

  monkeypatch.setitem(sys.modules, "openpilot.frogpilot.system.the_pond.utilities", SimpleNamespace(read_json=read_json))
  from openpilot.frogpilot.system.the_pond import jetlink as pond

  def update(**body):
    return json.loads(asyncio.run(pond.update_jetlink(body)).text)

  store.put_value(store.KEY_ALPAMAYO_MODE, 3)
  with pytest.raises(web.HTTPConflict):
    update(jetlink_mode=3)
  store.put_value(store.KEY_IS_OFFROAD, True)
  state = update(jetlink_mode=3)
  assert state["jetlink"]["mode_name"] == "alpamayo_usb"
  assert state["alpamayo"]["mode"] == MODE_SHADOW
  assert store.get_jetlink_mode() == 1 and store.alpamayo_usb()
  with pytest.raises(web.HTTPConflict):
    update(alpamayo_mode=3)
  with pytest.raises(web.HTTPConflict):
    asyncio.run(pond.ping_alpamayo(None))
  store.put_value(store.KEY_IS_OFFROAD, False)
  with pytest.raises(web.HTTPConflict):
    update(jetlink_mode=2)
  store.put_value(store.KEY_IS_OFFROAD, True)
  state = update(jetlink_mode=1)
  assert state["jetlink"]["mode_name"] == "usb" and state["alpamayo"]["mode"] == 0
  assert not store.alpamayo_usb()
  state = update(jetlink_mode=2, alpamayo_mode=MODE_SHADOW, charge_phone=True)
  assert state["jetlink"]["parked"] is True
  assert state["jetlink"]["charge_phone"] is True
  from jetlink.comma import gadget
  with monkeypatch.context() as mocks:
    owner = {"mode": "ios", "pid": 1, "at": time.monotonic(), "power_role": "sink", "draw_cut": True}
    model = {"pid": 2, "at": time.monotonic(), "drops": 2, "lags": 5}
    mocks.setattr(gadget, "pid_alive", lambda pid: True)
    mocks.setattr(gadget, "owner_status", lambda: owner)
    mocks.setattr(gadget, "read_record", lambda path: model)
    assert pond._link_diagnostics(2) == ({"role": "sink", "draw_cut": True}, {"drops": 2, "lags": 5})
    owner["at"] -= 300
    model["stopping"] = True
    assert pond._link_diagnostics(2) == (None, {})
  store.put_value(store.KEY_IS_OFFROAD, False)
  with pytest.raises(web.HTTPConflict):
    update(charge_phone=True)
  with pytest.raises(web.HTTPBadRequest):
    update(charge_phone="false")
  state = update(charge_phone=False)
  assert state["jetlink"]["charge_phone"] is False and state["jetlink"]["parked"] is False
  store.write_alpamayo_supervisor_status({"active": True})
  state = update(alpamayo_mode=0)
  assert state["jetlink"]["mode_name"] == "ios"
  assert state["alpamayo"]["supervisor"] is None and state["alpamayo"]["runtime"] is None
  with pytest.raises(web.HTTPConflict):
    update(alpamayo_mode=MODE_SHADOW)
  assert store.get_alpamayo_mode() == 0


def test_owner_reserves_usb_and_releases_parked_borrower(monkeypatch):
  from unittest.mock import Mock
  from jetlink.comma import owner
  worker = ["python", "-m", "openpilot.frogpilot.jetlink.alpamayo_usb"]
  state = Mock(usb_worker=lambda: worker, auxiliary=None, tuned="usb", built_ios=False, configured=True)
  state.settings.mode.return_value = "usb"
  state.settings.offroad.return_value = True
  state.switch_mode.return_value = False
  state.worker_running.return_value = False
  state.lender.lent = False
  state.link_step.side_effect = lambda *args: owner.Owner.link_step(state, *args)
  monkeypatch.setattr(owner.gadget, "host_attached", lambda: True)
  owner.Owner.step(state)
  state.fetch_step.assert_not_called()
  state.stop_fetch.assert_called_once()
  state._spawn.assert_called_once_with(worker, "USB warmup")
  state.spawn_worker.assert_not_called()
  state.stop_worker.reset_mock()
  state.settings.offroad.return_value = False
  state.lender.lent = True
  owner.Owner.step(state)
  state.stop_worker.assert_called_once()
  assert state.hold.call_count == 2
