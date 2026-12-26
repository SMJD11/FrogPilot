"""Publish an explicitly built Windows CARLA bundle. Only public material enters the launcher."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

HERE = Path(__file__).resolve().parent


def initialize(state):
  state.mkdir(mode=0o700, parents=True, exist_ok=True)
  if not (state / "sign.key").exists():
    subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out","sign.key"],cwd=state,check=True)
  if not (state / "tls.key").exists():
    subprocess.run(["openssl","req","-new","-x509","-newkey","ec","-pkeyopt","ec_paramgen_curve:prime256v1",
                    "-noenc","-days","1095","-subj","/CN=carla-bench.local",
                    "-addext","subjectAltName=DNS:carla-bench.local","-addext","basicConstraints=critical,CA:TRUE",
                    "-addext","keyUsage=critical,digitalSignature,keyCertSign","-addext","extendedKeyUsage=serverAuth",
                    "-keyout","tls.key","-out","tls.pem"],cwd=state,check=True)
  for name in ("tls.key","sign.key"):
    (state/name).chmod(0o600)


def build(state, archive, host, cache):
  initialize(state)
  pub = subprocess.check_output(["openssl","pkey","-in","sign.key","-pubout","-outform","DER"],cwd=state)
  assert len(pub)==44 and pub[:12].hex()=="302a300506032b6570032100"
  def enc(raw):
    return base64.b64encode(raw).decode("ascii")
  cert = enc((state/"tls.pem").read_bytes())
  out = state.parent/"CARLA-Connect.exe"
  flags = f"-s -w -X main.host={host} -X main.cert64={cert} -X main.verify64={enc(pub[12:])}"
  if not out.exists():
    subprocess.run(["go","build","-trimpath","-ldflags",flags,"-o",str(out), "carla_windows/auto/main.go"],
                   cwd=HERE,env=dict(os.environ,GOOS="windows",GOARCH="amd64",CGO_ENABLED="0",GOCACHE=str(cache)),check=True)
  manifest = dict(Version=time.time_ns()//1000)
  with zipfile.ZipFile(archive) as src:
    assert src.testzip() is None
    for chunk in ("Runtime","App"):
      buf = io.BytesIO()
      with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name in sorted(src.namelist()):
          if name.startswith("runtime/") and name.startswith("runtime/app/") == (chunk=="App"):
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(entry,src.read(name))
      data = buf.getvalue()
      digest = hashlib.sha256(data).hexdigest()
      manifest[chunk] = digest
      file = state/(digest+".zip")
      if not file.exists():
        file.write_bytes(data)
      assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
      print(chunk,len(data),digest)
  plain = json.dumps(manifest,sort_keys=True).encode()
  (state/"data.tmp").write_bytes(plain)
  signature = subprocess.check_output(["openssl","pkeyutl","-sign","-inkey","sign.key","-rawin","-in","data.tmp"],cwd=state)
  pending = state/"release.pending"
  pending.write_text(json.dumps(dict(Data=enc(plain), Signature=enc(signature))))
  pending.replace(state/"release.json")
  print(out,hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
  cli=argparse.ArgumentParser()
  cli.add_argument("directory",type=Path)
  cli.add_argument("archive",type=Path)
  cli.add_argument("host")
  cli.add_argument("cache",type=Path)
  a=cli.parse_args()
  build(a.directory.resolve(), a.archive, a.host, a.cache.resolve())
