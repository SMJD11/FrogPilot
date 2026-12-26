"""Cross-build the Windows distribution. Usage: python3 build_portable.py CACHE OUTPUT.zip"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

here = Path(__file__).resolve().parent
cache, target = [Path(p).resolve() for p in sys.argv[1:]]
cache.mkdir(exist_ok=True, parents=True)
launcher = cache / "FrogPilot CARLA.exe"
subprocess.run(["go", "build", "-trimpath", "-o", str(launcher), "launcher.go"], cwd=here, check=True,
               env=dict(os.environ, CGO_ENABLED="0", GOOS="windows", GOARCH="amd64", GOCACHE=str(cache / "go-cache")))
records = json.loads((here / "downloads.json").read_text())
with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as out:
  out.write(launcher, launcher.name)
  for name in ("Lexus Tests.cmd", "README.txt", "GO-LICENSE.txt", "CARLA-LICENSE.txt", "downloads.json"):
    out.write(here / name, name)
  for name in ("lexus.py", "bench.py", "live.py", "record.py", "frames.py", "navigation.py", "pilot.py", "test_pilot.py"):
    out.write(here / name, "runtime/app/" + name)
  for filename, url, digest in records:
    file = cache / filename
    if not file.exists():
      with urllib.request.urlopen(url, timeout=180) as response:
        file.write_bytes(response.read())
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
      raise ValueError("Download does not match pinned checksum: " + filename)
    prefix = "runtime/"
    if filename.startswith("carla-"):
      prefix += filename.split("-")[1] + "/"
    with zipfile.ZipFile(file) as archive:
      for item in archive.infolist():
        if item.is_dir() or item.filename == "python312._pth":
          continue
        out.writestr(prefix + item.filename, archive.read(item))
  out.writestr("runtime/python312._pth", "python312.zip\r\n.\r\napp\r\n")
with zipfile.ZipFile(target) as out:
  names = set(out.namelist())
  assert len(names) == len(out.namelist()) and out.testzip() is None
  for name in ["FrogPilot CARLA.exe", "runtime/python.exe", "runtime/python312.dll", "runtime/app/bench.py",
               "runtime/1.0/carla.cp312-win_amd64.pyd", "runtime/0.9.16/carla/libcarla.cp312-win_amd64.pyd",
               "runtime/cv2/cv2.pyd", "runtime/numpy/__init__.py"]:
    assert name in names, name
  assert all(not (n.startswith("/") or ".." in Path(n).parts) for n in names)
  print(target, target.stat().st_size, len(names), "files verified")
