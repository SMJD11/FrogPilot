"""Run from the repo root with PYTHONPATH=. See README for swiftc command."""
import os
import select
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from jetlink.client import JetlinkClient
from jetlink.protocol import GADGET_TX_ALIGN
from jetlink.transport.base import StreamTransport
from openpilot.frogpilot.jetlink.alpamayo_client import EgoHistoryTracker, format_nav_instruction
from openpilot.frogpilot.jetlink.alpamayo_usb import AlpamayoUSB


class TestEndpoints(StreamTransport):
  tx_align = GADGET_TX_ALIGN

  def __init__(self, process):
    super().__init__()
    self.process = process

  def _write(self, bufs):
    return os.writev(self.process.stdin.fileno(), bufs)

  def _read_into(self, dest, timeout):
    if not select.select([self.process.stdout], [], [], timeout)[0]:
      return 0
    n = os.readv(self.process.stdout.fileno(), [dest])
    if not n:
      raise ConnectionError("Swift test endpoint closed")
    return n

  def close(self):
    self.process.stdin.close()


if __name__ == "__main__":
  with subprocess.Popen([sys.argv[1]],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
    link = object.__new__(AlpamayoUSB)
    link.client = JetlinkClient(TestEndpoints(process))
    print(link.ping("A2", reset=True), flush=True)
    history = EgoHistoryTracker()
    for i in range(21):
      history.update(i * .1, 5., 0.)
    xyz, rot = history.build_history()
    wide = np.zeros((320, 576, 3), np.uint8).tobytes()
    nav = SimpleNamespace(maneuverType="turn", maneuverModifier="right", maneuverDistance=40., maneuverPrimaryText="Main St")
    for i, msg in enumerate([nav, None]):
      meta = dict(frame_id=i, timestamp_us=int(time.time() * 1e6), preset="A2", v_ego=5.,
                  img_format="rgb", width=576, height=320, wide_len=len(wide), tele_len=len(wide),
                  nav_text=format_nav_instruction(msg), ego_history_xyz=xyz.tolist(), ego_history_rot=rot.tolist())
      _, reply, payload = link.infer(meta, wide + wide)
      assert reply["frame_id"] == i and reply["navigation"] == (msg is not None)
      assert np.isfinite(np.frombuffer(payload, dtype="<f4")).all()
      print(meta["nav_text"], reply["n_steps"], "steps", reply["latency_ms"], "ms", flush=True)
