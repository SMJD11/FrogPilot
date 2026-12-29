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

# Use a separate namespace. A saved shadow-only USB session must never become a model link.
KEY_JETLINK_LINK = "jetlink_only/JetlinkLink"                 # INT: 0=off, 1=usb, 2=ios
KEY_JETLINK_PROGRESS = "jetlink_only/JetlinkProgress"         # JSON
KEY_JETLINK_FETCH = "jetlink_only/JetlinkFetch"               # JSON (host model transfer)
KEY_JETLINK_SPEC = "jetlink_only/JetlinkSpec"                 # JSON
KEY_JETLINK_CHARGE_PHONE = "jetlink_only/JetlinkChargePhone"  # BOOL ("0"/"1")
KEY_JETLINK_MODEL = "jetlink_only/JetlinkModel"               # JSON ({sha256, displayName, ref})
KEY_JETLINK_UNAVAILABLE = "jetlink_only/JetlinkUnavailable"   # STR (offroad unavailable reason)
KEY_IS_OFFROAD = "IsOffroad"                     # BOOL ("0"/"1")

JSON_KEYS = frozenset({
  KEY_JETLINK_PROGRESS,
  KEY_JETLINK_SPEC,
  KEY_JETLINK_FETCH,
  KEY_JETLINK_MODEL,
})
INT_KEYS = frozenset({
  KEY_JETLINK_LINK,
})
BOOL_KEYS = frozenset({
  KEY_JETLINK_CHARGE_PHONE,
  KEY_IS_OFFROAD,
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
