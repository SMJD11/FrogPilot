"""Entry point for the portable Windows build. Select exactly one matching CARLA client."""
from pathlib import Path
import runpy
import sys
import subprocess

if __name__ == "__main__":
  version = sys.argv.pop(1)
  if version == "lexus":
    print("ES 350 simulator | Cheddar control | A2 turn input | no map steering")
    v = input("CARLA [Enter] 1.0 or [9] 0.9.16: ").strip()
    version = {"":"1.0", "1":"1.0", "1.0":"1.0", "9":"0.9.16", "0.9.16":"0.9.16"}[v]
    sys.argv = [sys.argv[0], "live", "--lexus"]
    print("The paired Mac selects the tests and camera setting.")
  if version == "test":
    for client in ("0.9.16", "1.0"):
      subprocess.run([sys.executable, "-B", "-m", "bench", client, "check"], check=True)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "test_pilot"], check=True)
    print("Both clients loaded. No simulator or connection was used.")
  else:
    if version not in ("1.0", "0.9.16"):
      raise ValueError("Unrecognized CARLA release")
    if sys.argv[1:] == ["live", "--lexus", "--auto"]:
      # Isolate native CARLA/OpenCV exits so the existing foreground launcher
      # can reconnect to idle. Never restart on Ctrl+C or pairing failures.
      child = subprocess.run([sys.executable, "-B", "-u", "-X", "faulthandler", "-m", "bench",
                              version, "live", "--lexus", "--auto", "--worker"])
      code = child.returncode & 0xffffffff
      if code in (0xc0000005, 0xc0000409, 0xc0000374, 0x40000015):
        print(f"Native simulator error 0x{code:08x}. Returning to the Mac for a fresh session.",flush=True)
        raise SystemExit(75)
      raise SystemExit(child.returncode)
    if sys.argv[1:] == ["live", "--lexus", "--auto", "--worker"]:
      sys.argv.pop()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / version))
    import carla
    import cv2
    import numpy
    mode = sys.argv.pop(1)
    if mode == "check":
      import live, pilot, navigation
      from frames import FRAME_BYTES, pack_views
      image = numpy.zeros((604, 964, 4), numpy.uint8)
      assert len(pack_views(image, image)) == FRAME_BYTES
      print("Loaded", carla.__file__, "OpenCV", cv2.__version__, "NumPy", numpy.__version__)
    elif mode in ("live", "record"):
      runpy.run_module(mode, run_name="__main__", alter_sys=True)
    else:
      raise ValueError("Unknown mode")
