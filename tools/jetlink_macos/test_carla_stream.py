"""Synthetic loopback over the real live stream, with a local-only socket pair."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys
import time
import tempfile
import csv
import numpy as np

from tools.jetlink_macos.carla_mac import Small, TurnCheck, TurnPulse, bridge, stream
from tools.jetlink_macos.carla_windows.frames import WIDTH, HEIGHT, pack_views, pack_small, pack_rgb, send, receive, relative_path


def test_coordinates():
  origin = dict(x=10, y=20, yaw=90)
  current = dict(x=10, y=23, yaw=90)
  assert np.allclose(relative_path(origin, current, [[8, 1]]), [[5, 1]])


def test_turn_input():
  pulses = TurnPulse()
  def path(frame, sign):
    return dict(frame=frame, path=[[t, sign*.04*t*t] for t in np.arange(1,65)*.4])
  assert [pulses.update(path(i,s)) for i,s in enumerate([-1,-1,0,0,-1,1,1])] == [1,0,0,0,1,2,0]
  img = np.full((604,964,4), 90, np.uint8)
  packet = pack_small(img,img)
  small = Small()
  for _ in range(20):
    small.run(packet)
  neutral = small.run(packet, commit=False)
  for pulse in (1,2):
    plan = small.run(packet, pulse, commit=False)
    assert np.isfinite(plan).all() and not np.array_equal(plan,neutral)
  assert np.array_equal(neutral,small.run(packet))
  small.run(packet,2)
  assert small.inputs["state_desire_q"][-1,0,2] == 1.
  small.run(packet)
  assert small.inputs["state_desire_q"][-1,0].sum() == 0.
  small.reset()
  assert not small.inputs["state_desire_q"].any()


def check(binary):
  test_coordinates()
  test_turn_input()
  img = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
  img[:HEIGHT//2, :, :3] = [230, 160, 120]
  img[HEIGHT//2:, :, :3] = 80
  packet = pack_views(img, img)
  rgb, packed = pack_rgb(img, img), pack_small(img, img)
  assert packet == rgb + packed
  small = Small()
  full = Small().run(packet)
  assert np.array_equal(full, small.run(packed))
  print("Cheddar", full.shape, flush=True)
  with bridge(binary) as link, ThreadPoolExecutor(1) as pool:
    a, b = socket.socketpair()
    with a, b:
      a.settimeout(15)
      b.settimeout(15)
      audit = TurnCheck()
      job = pool.submit(stream, a, small, link, split=True, check=audit, lexus=True)
      uploads = 0
      try:
        for i in range(260):
          send(b, dict(frame=i, x=i*.2, y=0, yaw=0., speed=4., turn=dict(direction="right", distance_m=8.)), packed)
          if job.done():
            job.result()
          result = receive(b)
          assert result["frame"] == i and len(result["small"]) == 33
          if result["want_rgb"]:
            assert i >= 40
            b.sendall(rgb)
            uploads += 1
          if result["alp"]:
            assert result["alp"]["nav"] == "Turn right in 8 meters" and len(result["alp"]["path"]) == 64
            if audit.samples and i >= next(iter(audit.samples.values()))[0]["frame"] + 60:
              print("Dual prediction at frame", i, result["small_ms"], result["alp"]["ms"], "uploads", uploads, flush=True)
              break
          time.sleep(.035)
        else:
          raise AssertionError("No usable Alpamayo prediction")
        send(b, {"quit": True})
      finally:
        if job.done():
          job.result()
      job.result(timeout=12)
      with tempfile.TemporaryDirectory() as folder:
        audit.report(link, Path(folder))
        with next(Path(folder).glob("*.csv")).open() as file:
          result, = csv.DictReader(file)
          assert result["prompt"] == "Turn right in 8 meters" and float(result["driven_right_3s_m"]) == 0.


if __name__ == "__main__":
  check(Path(sys.argv[1]))
