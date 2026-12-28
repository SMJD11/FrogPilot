"""Isolated phone link tests. No USB hardware, root scripts, or live settings."""
import importlib.util
import signal
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from jetlink.client import JetlinkClient
from jetlink.comma import port
from jetlink.comma.owner import Owner
from jetlink.openpilot import joining
from jetlink.openpilot.settings import FileParams, Settings
from jetlink.transport.base import LinkError
from jetlink.transport.tcp import TcpTransport
from openpilot.frogpilot.jetlink import adapter, store


def test_charge_request_requires_confirmed_offroad_and_draw_cut(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  store.put_value(store.KEY_JETLINK_LINK, 2)
  store.put_value(store.KEY_JETLINK_CHARGE_PHONE, True)
  config = adapter.owner_config()
  settings = Settings(FileParams(config.params_dir), config.keys)
  assert settings.mode() == "ios"
  assert settings.offroad() and not settings.charge_phone()  # startup, no manager signal yet

  commands = Mock(return_value=True)
  monkeypatch.setattr(port, "run_script", commands)
  monkeypatch.setattr(port, "power_role", lambda: "sink")
  monkeypatch.setattr(port, "data_role", lambda: "ufp")
  monkeypatch.setattr(port, "thermal_zones", lambda: [])
  monkeypatch.setattr(port.gadget, "read", lambda path: "explicit" if path == port.CONTRACT else "")
  usb = port.Port(())
  usb.cleared = True
  usb.update(now=0., configured=True)
  owner = SimpleNamespace(cut=False, settings=settings, port=usb, configured=True, built_ios=True,
                          ensure_lender=Mock(), switch_mode=Mock(return_value=True))
  def step():
    Owner.link_step(owner, True, settings.offroad())

  store.put_value(store.KEY_IS_OFFROAD, True)
  step()  # failed draw cut
  owner.cut = True
  store.put_value(store.KEY_IS_OFFROAD, False)
  step()  # plugged in onroad
  commands.assert_not_called()
  store.put_value(store.KEY_IS_OFFROAD, True)
  monkeypatch.setattr(port.gadget, "host_attached", lambda: False)
  step()  # host disappeared after the previous configured poll
  commands.assert_not_called()
  monkeypatch.setattr(port.gadget, "host_attached", lambda: True)
  owner.built_ios = False
  step()  # switch to iOS has not rebuilt the gadget yet
  commands.assert_not_called()
  owner.built_ios = True
  step()
  commands.assert_called_once_with("source")
  monkeypatch.setattr(port, "power_role", lambda: "source")
  store.put_value(store.KEY_IS_OFFROAD, False)
  step()
  assert usb.charging
  commands.assert_called_once_with("source")


@pytest.mark.parametrize("ios", [True, False])
def test_onroad_owner_ignores_stale_shutdown(ios):
  owner = Mock(cut=False, configured=False, auxiliary=None)
  owner.switch_mode.return_value = False
  owner.lender.lent = False
  with patch.object(port.gadget, "host_attached", return_value=True), \
       patch.object(port.gadget, "pending_shutdown", return_value="stale") as pending:
    Owner.link_step(owner, ios, False)
  pending.assert_not_called()
  owner.spawn_worker.assert_not_called()
  owner.stop_worker.assert_called_once()
  owner.hold.assert_called_once_with(ios)


@pytest.mark.parametrize("mode,aux", [(0, False), (1, True), (2, False)])
def test_non_jetson_modes_do_not_wait_for_remote_shutdown(tmp_path, monkeypatch, mode, aux):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  store.put_value(store.KEY_JETLINK_LINK, mode)
  store.put_value(store.KEY_ALPAMAYO_USB, aux)
  with patch.object(adapter, "hooks") as hooks:
    for requested in (False, True):
      assert adapter.offroad_step(requested, None, 1.)[:2] == (requested, None)
    hooks.return_value.shutdown_step.assert_not_called()
    if not mode:
      hooks.assert_not_called()


def test_usb_shutdown_remains_bounded(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  store.put_value(store.KEY_JETLINK_LINK, 1)
  with patch.object(adapter, "hooks") as hooks, patch.object(adapter, "time") as clock:
    hooks.return_value.shutdown_step.return_value = False
    clock.monotonic.return_value = 10.
    assert adapter.offroad_step(True, None, 1.)[:2] == (False, 10.)
    clock.monotonic.return_value = 40.
    assert adapter.offroad_step(False, 10., 1.)[:2] == (True, 10.)
    store.put_value(store.KEY_JETLINK_LINK, 2)
    assert adapter.offroad_step(False, 10., 1.)[:2] == (True, 10.)


def test_manager_never_joins_or_duplicates_a_stopping_owner():
  # Load the real manager class without native messaging or a live device.
  path = Path(__file__).resolve().parents[3] / "system/manager/process.py"
  spec = importlib.util.spec_from_file_location("isolated_manager_process", path)
  module = importlib.util.module_from_spec(spec)
  deps = ("setproctitle", "cereal", "cereal.messaging", "openpilot.system.sentry",
          "openpilot.common.basedir", "openpilot.common.params", "openpilot.common.swaglog")
  with patch.dict(sys.modules, {name: MagicMock() for name in deps}):
    spec.loader.exec_module(module)
  module.join_process = Mock(side_effect=AssertionError("blocking join"))
  module.Process = Mock()
  module.time = Mock()
  module.time.monotonic.return_value = 1.
  owner = module.RestartingPythonProcess("jetlinkd", "unused", lambda: True)
  owner.proc = Mock(exitcode=None)
  owner.signal = Mock()
  owner.stop(block=False)
  owner.stop(block=False)
  owner.start()
  owner.signal.assert_called_once_with(signal.SIGINT)
  module.time.monotonic.return_value = 6.
  owner.start()
  owner.stop(block=False)
  assert [c.args[0] for c in owner.signal.call_args_list] == [signal.SIGINT, signal.SIGKILL]
  module.Process.assert_not_called()
  owner.proc.exitcode = -9
  owner.start()
  module.Process.return_value.start.assert_called_once()


def test_lag_streak_backs_off_without_delaying_first_recovery_or_cable_loss():
  with patch.object(joining, "time") as clock:
    clock.monotonic.return_value = 100.
    for behind, expected in [(True, [1, 5, 10, 20, 40, 60, 60]), (False, [1, 1, 1, 5, 10, 20, 40])]:
      state = SimpleNamespace(_joined_at=99., _failures=0, _rejoin=Mock(), _log=Mock(), _drops=0, _lags=0)
      for delay in expected:
        joining.JoiningModelState._back_off(state, behind=behind)
        assert state._rejoin_at == 100. + delay
      state._joined_at = 1.
      joining.JoiningModelState._back_off(state, behind=behind)
      assert state._rejoin_at == 101.


def test_phone_congestion_is_bounded_and_disconnect_fails_closed():
  transport = TcpTransport(Mock())
  udp = Mock()
  transport._udp = (udp, 123)
  client = JetlinkClient(transport)
  client.spec = SimpleNamespace(warped_nbytes=393216, packed_nbytes=8)
  image, inputs = bytes(client.spec.warped_nbytes), bytes(8)
  udp.sendmsg.side_effect = [1, BlockingIOError()]
  assert client.infer_begin(image, inputs, 1, skip_if_busy=True) is None
  assert not client._in_flight and not client.dead
  assert all(call.args[2] == socket.MSG_DONTWAIT for call in udp.sendmsg.call_args_list)
  udp.sendmsg.side_effect = None
  assert client.infer_begin(image, inputs, 2, skip_if_busy=True) is not None
  assert [frame.frame_id for frame in client._in_flight] == [2]
  udp.sendmsg.side_effect = ConnectionRefusedError()
  with pytest.raises(LinkError):
    client.infer_begin(image, inputs, 3, skip_if_busy=True)
  assert client.dead


@pytest.mark.parametrize("kind", ["cable", "usb", "tcp"])
def test_rejoin_clears_stale_output_and_bounds_only_phone_keepalive(kind):
  transport = Mock(spec=TcpTransport)
  transport.link_info.return_value = {"kind": kind}
  client = JetlinkClient(transport)
  client.last_output = np.ones(4)
  with patch.object(client, "_expect", return_value=SimpleNamespace(payload=b"{}")) as expect:
    with patch("jetlink.client.time.perf_counter", side_effect=[1., 1.25]):
      client.hello(timeout=2.)
    assert expect.call_args.args[2] == (1.75 if kind == "cable" else 2.)
    assert client.last_output is None
    assert transport.send_json.call_args.kwargs == ({"timeout": 2.} if kind == "cable" else {})
    clock = [1., 1.25, 1.5] if kind == "cable" else [1., 1.5]
    with patch("jetlink.client.time.perf_counter", side_effect=clock):
      assert client.ping(timeout=1.) == .5
    assert transport.send.call_args.kwargs == ({"timeout": 1.} if kind == "cable" else {})
    assert expect.call_args.args[2] == (.75 if kind == "cable" else 1.)


def test_history_reset_preserves_captured_buffers():
  from tinygrad import Tensor
  history = np.ones((2, 8), dtype=np.float32)
  tensor = Tensor(history, device="NPY").realize()
  queue = SimpleNamespace(q={"features": history.copy()})
  small = SimpleNamespace(states={"history": tensor}, prev_desire=history.copy(),
                          numpy_inputs={"inputs": history.copy()}, full_input_queues=queue,
                          full_prev_desired_curv=history.copy())
  arrays = [history, queue.q["features"], small.prev_desire, small.numpy_inputs["inputs"], small.full_prev_desired_curv]
  reset = adapter.adapter().small_reset(adapter.SmallModelBridge(small))
  assert all(a.all() for a in arrays)
  for _ in range(3):
    for a in arrays:
      a.fill(1.)
    reset()
    assert all(not a.any() for a in arrays)
    assert small.states["history"] is tensor
    assert queue.q["features"] is arrays[1]


def test_missing_history_mapping_refuses_remote_attachment():
  buf = SimpleNamespace(is_initialized=lambda: True, as_buffer=lambda **kw: memoryview(b"1234"), nbytes=4)
  tensor = SimpleNamespace(uop=SimpleNamespace(base=SimpleNamespace(buffer=buf)))
  small = SimpleNamespace(states={"x": tensor}, numpy_inputs={}, prev_desire=np.ones(8))
  with pytest.raises(ValueError, match="cannot be reset"):
    adapter.adapter().small_reset(small)
