"""Atomic file settings shared with JetLink's FileParams on prebuilt FrogPilot.

Params.clearAll deletes unregistered files at the root on manager start and
drive transitions. Keep the private keys in a child directory and leave the
manager's IsOffroad at its native location. All keys are relative to params_dir().
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

# JetLink keys (matching Stock.KEYS + big_model)
KEY_JETLINK_LINK = "jetlink/JetlinkLink"                 # INT: 0=off, 1=usb, 2=ios
KEY_JETLINK_PROGRESS = "jetlink/JetlinkProgress"         # JSON
KEY_JETLINK_FETCH = "jetlink/JetlinkFetch"               # JSON (host model transfer)
KEY_JETLINK_SPEC = "jetlink/JetlinkSpec"                 # JSON
KEY_JETLINK_CHARGE_PHONE = "jetlink/JetlinkChargePhone"  # BOOL ("0"/"1")
KEY_JETLINK_MODEL = "jetlink/JetlinkModel"               # JSON ({sha256, displayName, ref})
KEY_JETLINK_UNAVAILABLE = "jetlink/JetlinkUnavailable"   # STR (offroad unavailable reason)
KEY_IS_OFFROAD = "IsOffroad"                     # BOOL ("0"/"1")

# Alpamayo 2 Edge VLA sidecar keys
KEY_ALPAMAYO_USB = "jetlink/AlpamayoUSB"
KEY_ALPAMAYO_MODE = "jetlink/AlpamayoMode"               # INT: 0=off, 1=shadow, 2=long_assist, 3=full_plan
KEY_ALPAMAYO_HOST = "jetlink/AlpamayoHost"               # STR: "host:port" (e.g. "10.0.0.2:8765")
KEY_ALPAMAYO_PRESET = "jetlink/AlpamayoPreset"           # STR: "A2" (default ~1.87Hz near-lossless), "L4", "L2", "L1"
KEY_ALPAMAYO_LONG_MODE = "jetlink/AlpamayoLongMode"      # INT: 0=chill_alpamayo, 1=cem_alpamayo, 2=exp_alpamayo
KEY_ALPAMAYO_CONFIRM_GO = "jetlink/AlpamayoConfirmGo"    # BOOL ("0"=auto-go on green/clear VLA, "1"=always confirm non-lead stops)
KEY_ALPAMAYO_NAV_TURN_LAT = "jetlink/AlpamayoNavTurnLat" # BOOL ("1"=default ES 350-clamped nav-turn lateral handoff, "0"=off)

ALPAMAYO_MODES = ("off", "shadow", "long_assist", "full_plan")
ALPAMAYO_PRESETS = ("A2", "L4", "L2", "L1")
ALPAMAYO_LONG_MODES = ("chill_alpamayo", "cem_alpamayo", "exp_alpamayo")
DEFAULT_ALPAMAYO_HOST = "192.168.43.1:8765"
DEFAULT_ALPAMAYO_PRESET = "A2"

JSON_KEYS = frozenset({
  KEY_JETLINK_PROGRESS,
  KEY_JETLINK_SPEC,
  KEY_JETLINK_FETCH,
  KEY_JETLINK_MODEL,
})
INT_KEYS = frozenset({
  KEY_JETLINK_LINK,
  KEY_ALPAMAYO_MODE,
  KEY_ALPAMAYO_LONG_MODE,
})
BOOL_KEYS = frozenset({
  KEY_ALPAMAYO_USB,
  KEY_JETLINK_CHARGE_PHONE,
  KEY_IS_OFFROAD,
  KEY_ALPAMAYO_CONFIRM_GO,
  KEY_ALPAMAYO_NAV_TURN_LAT,
})


def is_agnos() -> bool:
  return os.path.isfile("/AGNOS")


def params_dir() -> Path:
  """Return openpilot's active params directory, honoring PARAMS_ROOT & OPENPILOT_PREFIX."""
  prefix = os.environ.get("OPENPILOT_PREFIX", "")
  store = os.environ.get("PARAMS_ROOT")
  if store is None:
    store = "/data/params" if is_agnos() else os.environ.get("HOME", "") + "/.comma" + prefix + "/params"
  return Path(store) / (prefix or "d")


def alpamayo_runtime_path() -> Path:
  """Volatile status file written by tinygrad_modeld's Alpamayo worker and read by The Pond."""
  override = os.environ.get("ALPAMAYO_RUNTIME_PATH")
  if override:
    return Path(override)
  if is_agnos() and os.path.isdir("/dev/shm"):
    return Path("/dev/shm/alpamayo_runtime.json")
  return Path(tempfile.gettempdir()) / f"alpamayo_runtime_{os.environ.get('OPENPILOT_PREFIX', 'd')}.json"


def alpamayo_plan_path() -> Path:
  """Volatile RAM-backed latest Alpamayo trajectory packet consumed at 20 Hz by FrogPilotPlanner."""
  override = os.environ.get("ALPAMAYO_PLAN_PATH")
  if override:
    return Path(override)
  if is_agnos() and os.path.isdir("/dev/shm"):
    return Path("/dev/shm/alpamayo_plan.json")
  return Path(tempfile.gettempdir()) / f"alpamayo_plan_{os.environ.get('OPENPILOT_PREFIX', 'd')}.json"


def alpamayo_supervisor_status_path() -> Path:
  """Volatile RAM-backed supervisor decision telemetry (scene, ceiling mph, BSM merge, stop-hold)."""
  override = os.environ.get("ALPAMAYO_SUPERVISOR_PATH")
  if override:
    return Path(override)
  if is_agnos() and os.path.isdir("/dev/shm"):
    return Path("/dev/shm/alpamayo_supervisor.json")
  return Path(tempfile.gettempdir()) / f"alpamayo_supervisor_{os.environ.get('OPENPILOT_PREFIX', 'd')}.json"


def _atomic_write_bytes(path: Path, data: bytes, *, block: bool = False) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
  try:
    with os.fdopen(fd, "wb") as f:
      f.write(data)
      f.flush()
      if block:
        os.fsync(f.fileno())
    os.replace(tmp_name, path)
  except Exception:
    try:
      os.unlink(tmp_name)
    except OSError:
      pass
    raise


def read_raw(key: str, directory: Path | None = None) -> bytes | None:
  try:
    return (directory or params_dir()).joinpath(key).read_bytes()
  except OSError:
    return None


def get_value(key: str, directory: Path | None = None) -> Any:
  """Read and decode a key according to its schema; returns None if missing/malformed."""
  raw = read_raw(key, directory)
  if raw is None:
    return None
  if key in JSON_KEYS:
    try:
      return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
      return None
  if key in INT_KEYS:
    try:
      return int(raw.strip())
    except ValueError:
      return None
  if key in BOOL_KEYS:
    return raw.strip() in (b"1", b"true", b"True")
  try:
    return raw.decode("utf-8")
  except UnicodeDecodeError:
    return raw


def put_value(key: str, value: Any, *, block: bool = False, directory: Path | None = None) -> None:
  """Atomically serialize and store a key in params_dir()."""
  if isinstance(value, bool):
    data = b"1" if value else b"0"
  elif isinstance(value, int):
    data = str(value).encode("ascii")
  elif isinstance(value, (dict, list)):
    data = json.dumps(value, separators=(",", ":")).encode("utf-8")
  elif isinstance(value, bytes):
    data = value
  elif isinstance(value, str):
    data = value.encode("utf-8")
  else:
    data = json.dumps(value, separators=(",", ":")).encode("utf-8")
  _atomic_write_bytes((directory or params_dir()).joinpath(key), data, block=block)


def remove_key(key: str, directory: Path | None = None) -> None:
  try:
    (directory or params_dir()).joinpath(key).unlink()
  except FileNotFoundError:
    pass


def clear_session_status() -> None:
  """Mirror CLEAR_ON_MANAGER_START for the prebuilt's private status files."""
  for key in (KEY_JETLINK_PROGRESS, KEY_JETLINK_FETCH, KEY_JETLINK_UNAVAILABLE):
    remove_key(key)


def get_jetlink_mode(directory: Path | None = None) -> int:
  val = get_value(KEY_JETLINK_LINK, directory)
  return val if isinstance(val, int) and val in (0, 1, 2) else 0


def alpamayo_usb(directory: Path | None = None) -> bool:
  return get_value(KEY_ALPAMAYO_USB, directory) is True and get_jetlink_mode(directory) == 1


def get_alpamayo_mode(directory: Path | None = None) -> int:
  if alpamayo_usb(directory):
    return 1  # USB is shadow-only, including in the longitudinal supervisor.
  val = get_value(KEY_ALPAMAYO_MODE, directory)
  return val if isinstance(val, int) and 0 <= val < len(ALPAMAYO_MODES) else 0


def get_alpamayo_host(directory: Path | None = None) -> str:
  val = get_value(KEY_ALPAMAYO_HOST, directory)
  if isinstance(val, str) and val.strip():
    return val.strip()
  return DEFAULT_ALPAMAYO_HOST


def get_alpamayo_preset(directory: Path | None = None) -> str:
  val = get_value(KEY_ALPAMAYO_PRESET, directory)
  if isinstance(val, str) and val.strip() in ALPAMAYO_PRESETS:
    return val.strip()
  return DEFAULT_ALPAMAYO_PRESET


def get_alpamayo_long_mode(directory: Path | None = None) -> int:
  val = get_value(KEY_ALPAMAYO_LONG_MODE, directory)
  return val if isinstance(val, int) and 0 <= val < len(ALPAMAYO_LONG_MODES) else 0


def get_alpamayo_confirm_go(directory: Path | None = None) -> bool:
  return bool(get_value(KEY_ALPAMAYO_CONFIRM_GO, directory))


def get_alpamayo_nav_turn_lat(directory: Path | None = None) -> bool:
  """Default True: allow ES 350-clamped Alpamayo lateral handoff ONLY during active nav turns."""
  val = get_value(KEY_ALPAMAYO_NAV_TURN_LAT, directory)
  return True if val is None else bool(val)


def write_alpamayo_runtime(payload: dict[str, Any]) -> None:
  try:
    _atomic_write_bytes(alpamayo_runtime_path(), json.dumps(payload, separators=(",", ":")).encode("utf-8"))
  except OSError:
    pass


def read_alpamayo_runtime() -> dict[str, Any] | None:
  try:
    return json.loads(alpamayo_runtime_path().read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError):
    return None


def write_alpamayo_plan(payload: dict[str, Any]) -> None:
  try:
    _atomic_write_bytes(alpamayo_plan_path(), json.dumps(payload, separators=(",", ":")).encode("utf-8"))
  except OSError:
    pass


def read_alpamayo_plan() -> dict[str, Any] | None:
  try:
    return json.loads(alpamayo_plan_path().read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError):
    return None


def write_alpamayo_supervisor_status(payload: dict[str, Any]) -> None:
  try:
    _atomic_write_bytes(alpamayo_supervisor_status_path(), json.dumps(payload, separators=(",", ":")).encode("utf-8"))
  except OSError:
    pass


def read_alpamayo_supervisor_status() -> dict[str, Any] | None:
  try:
    return json.loads(alpamayo_supervisor_status_path().read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError):
    return None
