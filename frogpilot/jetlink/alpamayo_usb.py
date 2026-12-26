"""One ALPM stream on Jetlink's borrowed USB endpoints, with no network fallback."""
from __future__ import annotations

import json
import secrets
import time

from openpilot.frogpilot.jetlink import store
from openpilot.frogpilot.jetlink.alpamayo_client import (
  ALPM_MAGIC, ALPM_VERSION, HEADER_STRUCT, MSG_PING, MSG_PONG, MSG_REQ, MSG_RESP, pack_message,
)


def unpack_reply(data):
  magic, version, kind, size, length = HEADER_STRUCT.unpack_from(data)
  if (magic, version) != (ALPM_MAGIC, ALPM_VERSION) or size > 65536 or length > 1024 or len(data) != 16 + size + length:
    raise ValueError("Invalid USB Alpamayo response")
  meta = json.loads(data[16:16 + size])
  if not meta.get("ok"):
    raise RuntimeError(meta.get("error", "Alpamayo failed"))
  return kind, meta, data[16 + size:]


class AlpamayoUSB:
  def __init__(self):
    from jetlink.comma import lending
    from jetlink.client import JetlinkClient
    self.loan = lending.borrow("alpamayo", timeout=1.5)
    if self.loan is None:
      raise TimeoutError("Waiting for Jetlink USB")
    try:
      if self.loan.cable:
        raise ConnectionError("Alpamayo requires USB Computer endpoints")
      self.client = JetlinkClient.open_borrowed_ffs(self.loan.mount, self.loan.udc, bounce=self.loan.bounce, name="alpamayo")
      # A parked probe and modeld may take turns on one physical connection.
      self.client.seq = secrets.randbits(31)
    except Exception:
      self.loan.close()
      raise

  def ping(self, preset, reset=False):
    req = pack_message(MSG_PING, {"preset": preset, "reset": reset})
    kind, meta, payload = unpack_reply(self.client.alpamayo(req, timeout=125 if reset else 5))
    if kind != MSG_PONG or payload or meta.get("engine") != "RealAlpamayoEngine":
      raise ConnectionError("Jetlink Alpamayo Mac handshake failed")
    return meta

  def infer(self, meta, images):
    request = pack_message(MSG_REQ, meta, images)
    kind, reply, payload = unpack_reply(self.client.alpamayo(request, timeout=5))
    if (kind != MSG_RESP or reply.get("capture_timestamp_us") != meta["timestamp_us"]
        or reply.get("n_steps") != 64 or len(payload) != 1024):
      raise ValueError("Invalid USB trajectory or capture time")
    return kind, reply, payload

  def close(self):
    try:
      self.client.close()
    finally:
      self.loan.close()


def parked():
  """Warm the Mac while parked. The owner stops this borrower before modeld takes over."""
  link = None
  try:
    while store.alpamayo_usb() and store.get_value(store.KEY_IS_OFFROAD):
      status = {"host": "USB", "mode": "shadow", "preset": store.get_alpamayo_preset(), "connected": False}
      try:
        if link is None:
          link = AlpamayoUSB()
          store.write_alpamayo_runtime(dict(status, at=time.time(), warming=True))
          link.ping(status["preset"], reset=True)
        else:
          link.ping(status["preset"])
        status["connected"] = True
      except Exception as exc:
        if link is not None:
          link.close()
          link = None
        status["error"] = str(exc)
      store.write_alpamayo_runtime(dict(status, at=time.time()))
      time.sleep(1.5)
  finally:
    if link is not None:
      link.close()


if __name__ == "__main__":
  parked()
