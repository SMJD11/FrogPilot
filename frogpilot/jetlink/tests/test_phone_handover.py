"""Isolated phone link tests. No USB hardware, elevated privileges or live settings."""
import importlib.util
import os
import signal
import socket
import subprocess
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
  monkeypatch.setattr(port, "thermal_zones", lambda: [tmp_path / "temp"])
  monkeypatch.setattr(port, "hottest", lambda zones: 50.)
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


def test_phone_promotion_requires_fresh_disengaged_controls(monkeypatch):
  op = adapter.adapter()
  sm = MagicMock()
  messages = {service: SimpleNamespace() for service in op.IN_CONTROL_SERVICES}
  sm.__getitem__.side_effect = messages.__getitem__
  monkeypatch.setattr(op, "_sm", sm)
  sm.all_alive.return_value = sm.all_valid.return_value = True
  assert not op.in_control()
  for service, flag in (("carControl", "enabled"), ("carControl", "latActive"), ("carControl", "longActive"),
                        ("controlsState", "enabled"), ("controlsState", "active"),
                        ("frogpilotCarState", "alwaysOnLateralEnabled"), ("frogpilotCarState", "alwaysOnLateralAllowed")):
    setattr(messages[service], flag, True)
    assert op.in_control()
    setattr(messages[service], flag, False)
  for check in (sm.all_alive, sm.all_valid):
    check.return_value = False
    assert op.in_control()
    check.return_value = True
  assert not op.in_control()


def test_ios_launch_does_not_wait_for_dial(monkeypatch):
  from jetlink.openpilot import ahead, link
  parts = Mock()
  parts.spec.load.return_value = SimpleNamespace(model_hw=(128, 256))
  parts.op.model_warp.return_value = SimpleNamespace(start=lambda frame, big_frame, tfm, big_tfm: None,
                                                     wait=lambda: None, output=b"")
  monkeypatch.setattr(joining.JoiningModelState, "_join_loop", lambda self: None)
  monkeypatch.setattr(joining.JoiningModelState, "_write_loop", lambda self: None)
  monkeypatch.setattr(ahead, "prepare", Mock(return_value=None))
  with patch.object(link, "present_early") as early:
    for mode in ("ios", "usb"):
      parts.settings.mode.return_value = mode
      state = joining.join(parts, 1928, 1208, SimpleNamespace(chestnut=False))
      state.close()
      assert early.call_count == (0 if mode == "ios" else 1)


def test_phone_owner_restart_releases_listener(monkeypatch):
  from jetlink.comma import lending
  from jetlink.openpilot.link import Link
  conn, owner = socket.socketpair()
  loan = lending.Loan(conn, bytearray(), "", "")
  loan.cable = True
  link = Link(Mock())
  link.loan = loan
  replacement = Mock()
  monkeypatch.setattr(lending, "borrow", Mock(return_value=replacement))
  monkeypatch.setattr(lending.gadget, "CABLE_ADDR", ("127.0.0.1", 0))
  try:
    with pytest.raises(TimeoutError):
      loan.accept(.01)
    bound = loan.bound
    assert bound
    owner.close()
    with pytest.raises(ConnectionError, match="owner lost"):
      loan.accept(1.)
    assert loan.closed and loan.bound is None
    assert link._borrow(None) is replacement
    with TcpTransport.listen(*bound):
      pass
  finally:
    owner.close()
    loan.close()


@pytest.mark.parametrize("phone,deadline,expected", [(True, None, 5.), (False, None, None), (True, .2, .2)])
def test_phone_write_deadline_preserves_frame_timeout(phone, deadline, expected):
  from jetlink.transport.base import StreamTransport
  transport = TcpTransport(Mock())
  with patch.object(transport, "on_the_cable", return_value=phone), patch.object(StreamTransport, "send") as send:
    transport.send(1, 1, timeout=deadline)
    assert send.call_args.args[-1] == expected


def test_failed_draw_cut_waits_before_retry_and_never_binds():
  from jetlink.comma import owner
  settings = Mock()
  settings.mode.return_value = "ios"
  usb = Owner([], settings=settings, chestnut_ids=())
  usb.link_step = Mock()
  usb.fetch_step = Mock()
  usb.tuned = "ios"
  with patch.object(owner.root, "run", side_effect=[False, True]) as command, patch.object(owner, "time") as clock:
    clock.monotonic.return_value = 100.
    usb.step()
    clock.monotonic.return_value = 104.
    usb.step()
    usb.link_step.assert_not_called()
    assert not usb.cut and command.call_count == 1
    clock.monotonic.return_value = 105.
    usb.step()
    assert usb.cut and command.call_count == 2
    usb.link_step.assert_called_once()


def test_unreadable_power_role_does_not_rearm_charging(monkeypatch):
  usb = port.Port(())
  usb.cleared = usb.held = usb.charge_asked = True
  monkeypatch.setattr(port, "power_role", lambda: None)
  with patch.object(port, "run_script") as command:
    usb.update(now=0.)
    usb.update(now=10.)
    assert usb.charge_asked and usb.held
    command.assert_not_called()


@pytest.mark.parametrize("data_role", [None, "none"])
def test_configured_charging_phone_survives_missing_data_role(monkeypatch, data_role):
  usb = port.Port(())
  usb.cleared = usb.charging = usb.charge_asked = True
  monkeypatch.setattr(port, "power_role", lambda: "source")
  monkeypatch.setattr(port, "data_role", lambda: data_role)
  with patch.object(port, "run_script") as command:
    for tick in range(60):
      usb.update(now=float(tick), configured=True, charge=False)
    assert usb.charging and not usb.held
    command.assert_not_called()


def test_no_phone_charge_on_unknown_or_hot_temperature(monkeypatch):
  usb = port.Port(())
  monkeypatch.setattr(port.gadget, "read", lambda path: "explicit")
  monkeypatch.setattr(port, "thermal_zones", lambda: [])
  with patch.object(port, "hottest", side_effect=[None, port.HOT_C + 1]), patch.object(port, "run_script") as command:
    usb._charge_the_phone(1.)
    usb._charge_the_phone(2.)
    command.assert_not_called()
    assert not usb.charge_asked


def test_boot_power_readback_uses_only_fake_voter(tmp_path):
  from jetlink.comma import root
  setting = tmp_path / "mode"
  setting.write_text("2")
  voter = tmp_path / "voter"
  voter.mkdir()
  env = {**os.environ, "JETLINK_USB_ICL_VOTER": str(voter)}
  args = ["bash", str(root.SCRIPT), "boot", str(setting)]
  subprocess.run(args, env=env, check=True)
  assert (voter / "force_val").read_text().strip() == "0"
  assert (voter / "force_active").read_text().strip() == "1"
  # Writes to the fake device succeed, but readback is empty.
  (voter / "force_active").unlink()
  (voter / "force_active").symlink_to(os.devnull)
  result = subprocess.run(args, env=env, capture_output=True, text=True)
  assert result.returncode != 0 and "could not verify" in result.stderr


def test_phone_disconnect_cleanup_failure_and_recovery(monkeypatch):
  monkeypatch.setattr(joining.JoiningModelState, "_join_loop", lambda self: None)
  monkeypatch.setattr(joining.JoiningModelState, "_write_loop", lambda self: None)
  small = SimpleNamespace(chestnut=False, run=Mock(return_value="local"))
  big = SimpleNamespace(chestnut=True, run=Mock(return_value="phone"), lat_delay=0., behind=False,
                        stop_ahead=Mock(side_effect=OSError("sender closed")))
  reset = Mock()
  engaged = False
  state = joining.JoiningModelState(small, Mock(), lambda *args: big, reset_small=reset,
                                   progress=Mock(), log=Mock(), in_control=lambda: engaged)
  try:
    for cycle in range(25):
      state._joined, state._available = (Mock(), Mock()), True
      small.run.return_value = None
      for _ in range(4):
        assert state.run({}, {}, {}) is None
      small.run.return_value = "local"
      for _ in range(joining.SMALL_WARMUP_FRAMES):
        assert state.run({}, {}, {}) == "local"
      big.run.side_effect = ["phone", ConnectionError("app suspended")]
      assert state.run({}, {}, {}) == "phone"
      engaged = True
      assert state.run({"img": cycle}, {}, {}) == "local"
      assert small.run.call_args.args[0] == {"img": cycle}
      assert not state.chestnut and reset.call_count == cycle + 1
      engaged = False
      # In production the join thread collects each retired client.
      state._retired = None
  finally:
    state.close()


def test_ios_creation_requires_park_but_existing_gadget_can_reconnect(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path))
  config = adapter.owner_config()
  settings = Settings(FileParams(config.params_dir), config.keys)
  owner = Owner([], settings=settings, chestnut_ids=())
  owner.publish = Mock()
  with patch.object(port.gadget, "setup_gadget", return_value=True) as setup, \
       patch.object(port.gadget, "link_configured", return_value=False) as configured:
    assert not owner.ensure_gadget(True)
    store.put_value(store.KEY_IS_OFFROAD, False)
    assert not owner.ensure_gadget(True)
    configured.return_value = True
    assert owner.ensure_gadget(True)
    setup.assert_not_called()
    configured.return_value = False
    store.put_value(store.KEY_IS_OFFROAD, True)
    assert owner.ensure_gadget(True)
    setup.assert_called_once_with(True)


def test_ncm_reuses_one_function_and_refuses_competing_allocation(tmp_path):
  from jetlink.comma import root
  helpers = root.SCRIPT.read_text().split("\ncmd=${1:-}", 1)
  assert len(helpers) == 2
  script = helpers[0] + """
CONFIGFS="$PWD"
GADGET="$PWD/usb_gadget/jetlink"
STATUS_FILE="$PWD/status"
net_down() { :; }
mkdir -p "$GADGET/functions" "$GADGET/configs/c.1"
"""
  subprocess.run(["bash", "-c", script + """
net_attach
net_present
touch "$GADGET/functions/$NET_FN/marker"
for i in {1..10}; do
  net_detach
  if net_present; then exit 2; fi
  net_attach
  net_attach
  net_present
  test -f "$GADGET/functions/$NET_FN/marker"
done
rm "$GADGET/functions/$NET_FN/marker"
net_remove
test ! -d "$GADGET/functions/$NET_FN"
"""], cwd=tmp_path, check=True)
  other = tmp_path / "usb_gadget/other/functions/ncm.usb1"
  other.mkdir(parents=True)
  result = subprocess.run(["bash", "-c", script + "net_attach"], cwd=tmp_path, capture_output=True, text=True)
  assert result.returncode and "already registered" in result.stderr
  assert other.is_dir() and not (tmp_path / "usb_gadget/jetlink/functions/ncm.usb0").exists()
