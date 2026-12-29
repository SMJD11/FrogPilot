"""Exercise JetLink model selection, branch isolation and phone fallback."""
import sys
import time
from types import SimpleNamespace

import pytest

from jetlink.openpilot.models import Models
from jetlink.registry.index import NetworkError, parse_index
from openpilot.frogpilot.jetlink import adapter, catalog, store


@pytest.fixture
def isolated(tmp_path, monkeypatch):
  monkeypatch.setenv("PARAMS_ROOT", str(tmp_path / "params"))
  monkeypatch.setattr(adapter._adapter_class(), "model_root", lambda self: tmp_path / "models")
  monkeypatch.setattr(catalog, "_retry_after", 0)
  monkeypatch.setattr(catalog, "_refresh_error", None)


def test_combined_usb_shadow_settings_cannot_activate_jetlink(isolated):
  from jetlink.openpilot.settings import FileParams, Settings

  store.put_value("jetlink/JetlinkLink", 1)
  store.put_value("jetlink/JetlinkChargePhone", True)
  store.put_value("jetlink/AlpamayoUSB", True)
  config = adapter.owner_config()
  owner = Settings(FileParams(config.params_dir), config.keys)
  assert not adapter.link_on() and owner.mode() == "off"
  store.put_value(store.KEY_IS_OFFROAD, True)
  store.put_value(store.KEY_JETLINK_LINK, 2)
  assert owner.mode() == "ios" and not owner.charge_phone()
  assert store.read_raw("jetlink/JetlinkLink") == b"1"


def test_ios_join_and_unplug(isolated, monkeypatch):
  from unittest.mock import Mock
  from jetlink.openpilot.joining import JoiningModelState

  store.put_value(store.KEY_JETLINK_LINK, 2)
  store.put_value(store.KEY_JETLINK_CHARGE_PHONE, True)
  assert adapter.link_on()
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


def test_pond_jetlink_settings(isolated, monkeypatch):
  import asyncio
  import json
  from aiohttp import web

  async def read_json(body):
    return body

  monkeypatch.setitem(sys.modules, "openpilot.frogpilot.system.the_pond.utilities", SimpleNamespace(read_json=read_json))
  from openpilot.frogpilot.system.the_pond import jetlink as pond

  def update(**body):
    return json.loads(asyncio.run(pond.update_jetlink(body)).text)

  with pytest.raises(web.HTTPConflict):
    update(jetlink_mode=2)
  store.put_value(store.KEY_IS_OFFROAD, True)
  for obsolete in ({"jetlink_mode": 3}, {"jetlink_mode": 1, "alpamayo_mode": 1}):
    with pytest.raises(web.HTTPBadRequest):
      update(**obsolete)
  assert not adapter.link_on()
  state = update(jetlink_mode=1)
  assert set(state) == {"jetlink"} and state["jetlink"]["mode_name"] == "usb"
  state = update(jetlink_mode=2, charge_phone=True)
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
