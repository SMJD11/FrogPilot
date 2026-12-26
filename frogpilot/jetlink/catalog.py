"""Share jetlinkd's model index with FrogPilot update checks and The Pond."""
import threading
import time

from jetlink.openpilot.models import Models
from jetlink.registry.index import RegistryError
from openpilot.frogpilot.jetlink import adapter, store

_refresh_lock = threading.Lock()
_retry_after = 0.0
_refresh_error = None


def catalog(refresh=False):
  global _retry_after, _refresh_error
  models = Models(adapter.adapter())
  index = models.index()
  parked = store.get_value(store.KEY_IS_OFFROAD) is True
  if refresh and parked and _refresh_lock.acquire(blocking=False):
    try:
      if time.monotonic() >= _retry_after:
        index = models.refresh_index()
        _refresh_error = None
        _retry_after = time.monotonic() + 3600
    except (RegistryError, OSError, ValueError) as exc:
      _retry_after = time.monotonic() + 60
      _refresh_error = str(exc)
    finally:
      _refresh_lock.release()

  slot = store.get_value(store.KEY_JETLINK_MODEL)
  slot = slot if isinstance(slot, dict) else {}
  available = [m for m in index.models if m.is_20hz] if index else []
  selected = next((m.ref for m in available if m.ref == slot.get("ref") or m.oid == slot.get("sha256")), None)
  return {
    "parked": parked,
    "models": [{"name": m.name, "ref": m.ref, "size": m.size} for m in available],
    "default": next((m.name for m in available if m.ref == index.default), None),
    "selected": selected,
    "unlisted": slot.get("displayName", "Previous selection") if slot and not selected else None,
    "error": _refresh_error,
  }


def select_model(ref):
  """Resolve identity locally. Never accept a caller-supplied URL, hash or name."""
  if store.get_value(store.KEY_IS_OFFROAD) is not True:
    raise PermissionError("Park before changing big models")
  if ref == "":
    store.remove_key(store.KEY_JETLINK_MODEL)
    return
  index = Models(adapter.adapter()).index()
  model = next((m for m in index.models if m.ref == ref and m.is_20hz), None) if index else None
  if model is None:
    raise ValueError("Unknown big model")
  store.put_value(store.KEY_JETLINK_MODEL, {"ref": model.ref, "sha256": model.oid, "displayName": model.name}, block=True)
