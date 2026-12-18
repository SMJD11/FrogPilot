import functools
import json
import os
import tempfile
from pathlib import Path

API = 4              # the jetlink.openpilot API this adapter is written to
OWNER = 'jetlinkd'   # manager's name for the gadget owner

# commaai/openpilot #39609, training run 96459b27-133d-440c-9c50-3eb0f95bcb58.
SPRINGBOK = {
  'displayName': 'Springbock Model (December 08, 2026)',
  'ref': '2acfece9d7154f096c6ea80fb6a12a2923c0fa50',
  'sha256': '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432',
}

def _adapter_class():
  from jetlink.openpilot.stock import Stock
  from jetlink.openpilot.interface import Keys

  class Adapter(Stock):
    # The release ships libparams_c.so with a fixed key table. clearAll
    # deletes unknown files but preserves directories. Keep IsOffroad native.
    KEYS = Keys(link='jetlink/link', offroad='IsOffroad', spec='jetlink/spec',
                progress='jetlink/progress', fetch='jetlink/fetch', big_model='jetlink/model',
                charge_phone='jetlink/charge')

    @property
    def required_model_sha256(self):
      return None if self.get('jetlink/host_model') is True else SPRINGBOK['sha256']

    def model_warp(self, small, cam_w, cam_h, model_w, model_h):
      from jetlink.openpilot.warp import Warp, Warps
      from tinygrad.codegen.compile import lower_and_compile
      from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

      warp = Warps(self).load(cam_w, cam_h, model_w, model_h)
      captured = warp['run'].captured
      captured._linear = lower_and_compile(captured._linear)
      return Warp(warp, get_nv12_info(cam_w, cam_h)[3])

    def small_reset(self, small):
      from jetlink.openpilot.warp import reset_queues

      # v1.0 exchanges the input and next-state tensors after each frame.
      # Capture both banks so either frame parity starts with fresh history.
      queues = [small.input_queues[name] for name in small.state_pairs]
      queues.extend(small.outputs[name] for name in small.state_pairs.values())
      return reset_queues(queues, (small.packed_input,), small.prev_desire)

    def get(self, key):
      if key == self.keys.offroad:
        return super().get(key)
      try:
        return json.loads((self.params_dir() / key).read_text())
      except (OSError, ValueError):
        return None

    def put(self, key, value, *, block=False):
      path = self.params_dir() / key
      path.parent.mkdir(parents=True, exist_ok=True)
      with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        try:
          json.dump(value, f)
          f.flush()
          os.fsync(f.fileno())
          os.replace(f.name, path)
        finally:
          Path(f.name).unlink(missing_ok=True)

    def remove(self, key):
      (self.params_dir() / key).unlink(missing_ok=True)

  return Adapter

def adapter():
  return _adapter_class()()

def owner_config():
  return _adapter_class().owner_config()

def main():
  from openpilot.jetlink_owner import CableOwner
  from jetlink.openpilot.owner import run_owner
  run_owner(owner_config(), owner_class=CableOwner)

def link_on() -> bool:
  """The Jetlink setting, read as a file, so it works with no jetlink at all."""
  prefix = os.environ.get('OPENPILOT_PREFIX', '')
  root = os.environ.get('PARAMS_ROOT') or ('/data/params' if os.path.isfile('/AGNOS') else
                                           os.path.expanduser(f'~/.comma{prefix}/params'))
  try:
    with open(os.path.join(root, os.environ.get('OPENPILOT_PREFIX', 'd'), 'jetlink/link')) as f:
      return f.read().strip() in ('1', '2', '3')
  except (OSError, UnicodeError):
    return False

def _cloudlog():
  from openpilot.common.swaglog import cloudlog
  return cloudlog

@functools.cache
def hooks():
  """What every hook line calls, one per process. Never raises."""
  try:
    from jetlink.openpilot.hooks import Hooks
    return Hooks(API, adapter, link_on=link_on, log=_cloudlog)
  except Exception as e:
    try:
      from jetlink.openpilot.hooks import Off
    except Exception:
      return _NoJetlink(f"jetlink is missing: {e}")
    return Off(str(e), link_on=link_on)

def should_run(started, params, CP) -> bool:
  return hooks().should_run(started, params, CP)

class _NoJetlink:
  """The hooks with no usable jetlink checkout: the link off on every one."""
  def __init__(self, why): self._why = why
  def should_run(self, started, params, CP): return False
  def status(self): return None
  def reason(self): return self._why if link_on() else None
  def prepare(self, chestnut): return False
  def handed_over(self, model): return False
  def state(self, model): return 'none'
  def shutdown_step(self, should_shutdown, reason=''): return should_shutdown
  def runtime(self): return None
  def swap_events(self, tick_s): return None

def harness_powered(sm):
  from openpilot.cereal import log
  if not sm.alive['pandaStates'] or not sm.valid['pandaStates'] or not len(sm['pandaStates']):
    return False
  panda = sm['pandaStates'][0]
  # Panda reports vehicle voltage in mV. USB alone can supply 5 V.
  return panda.harnessStatus != log.PandaState.HarnessStatus.notConnected and panda.voltage >= 9000

def initialize():
  try:
    op = adapter()
    # First boot of the prebuilt release. Keep an explicit off across reboots.
    if os.path.isfile('/AGNOS') and op.get(op.keys.link) is None:
      op.put(op.keys.big_model, SPRINGBOK)
      op.put(op.keys.link, 1)
    op.remove(op.keys.progress)
    op.remove(op.keys.fetch)
  except Exception:
    _cloudlog().exception("Could not initialize Jetlink")

def current_status():
  status = hooks().status()
  if status is not None and status.standin and adapter().required_model_sha256:
    # A cached model is ineligible while the release is pinned.
    return status._replace(standin=None, standin_ref=None)
  return status

def offroad_status():
  from openpilot.selfdrive.ui.ui_state import ui_state
  if not harness_powered(ui_state.sm) or not link_on():
    return None
  try:
    return _offroad_status()
  except Exception:
    # Optional status reporting must never take down the offroad UI.
    return {'text': 'Jetlink status unavailable', 'severity': 0}

def _offroad_status():
  status = current_status()
  if status is None:
    message = hooks().reason() or 'Unavailable'
  else:
    detail = status.model if status.ready else status.phase
    message = status.reason or (status.progress or {}).get('msg') or f'{status.transport} · {detail}'
  return {'text': f'Jetlink: {message}', 'severity': 0}

def configure():
  import argparse
  from jetlink.openpilot.interface import MODES
  parser = argparse.ArgumentParser(description="Configure Jetlink while parked or show its current status")
  parser.add_argument("mode", choices=(*MODES, "auto"), nargs="?")
  parser.add_argument("--host-model", action="store_true", help="Let the Jetlink host select other big models")
  args = parser.parse_args()
  mode = args.mode
  if args.host_model and mode in (None, 'off'):
    parser.error("--host-model requires a connection mode")
  op = adapter()
  if mode is not None:
    from jetlink.openpilot.settings import FileParams
    if FileParams(op.params_dir()).get_bool(op.keys.offroad) is not True:
      parser.error("Change Jetlink mode only while offroad")
    if mode in ('usb', 'ios') and op.chestnut_present():
      parser.error("Disconnect chestnut before enabling USB Jetlink")
    if mode != 'off':
      op.put('jetlink/host_model', args.host_model)
      if args.host_model:
        op.remove(op.keys.big_model)
      else:
        op.put(op.keys.big_model, SPRINGBOK)
    op.put('jetlink/manual', mode != 'auto')
    op.put(op.keys.link, 1 if mode == 'auto' else MODES.index(mode))
  status = current_status()
  print(json.dumps(status._asdict() if status else {'reason': hooks().reason()}, indent=2, default=str))

if __name__ == '__main__':
  configure()
