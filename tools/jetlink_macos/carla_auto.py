"""Private LAN test session. Release publication is a separate local operation."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import secrets
import shutil
import socket
import ssl
import threading
import sys
import time

from tools.jetlink_macos.carla_windows.frames import send, receive


def manifest(state):
  env = json.loads((state/"release.json").read_bytes())
  return json.loads(base64.b64decode(env["Data"]))


def context(state):
  ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
  ctx.minimum_version = ssl.TLSVersion.TLSv1_3
  ctx.load_cert_chain(state/"tls.pem", state/"tls.key")
  return ctx


def updates(host, peer, state):
  tls = context(state)
  class Downloads(ThreadingHTTPServer):
    def get_request(self):
      sock, addr = super().get_request()
      sock.settimeout(10)
      if addr[0] not in (peer, host):
        sock.close()
        raise ConnectionRefusedError
      return tls.wrap_socket(sock,server_side=True),addr

  class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
      pass
    def do_GET(self):
      current = manifest(state)
      allowed = {"/release.json","/"+current["App"]+".zip","/"+current["Runtime"]+".zip"}
      if self.path not in allowed:
        self.send_error(404)
        return
      with (state/self.path[1:]).open("rb") as src:
        self.send_response(200)
        self.send_header("Content-Length",str(src.seek(0,2)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        src.seek(0)
        shutil.copyfileobj(src,self.wfile)

  server = Downloads((host,45874),Handler)
  threading.Thread(target=server.serve_forever,daemon=True).start()
  return server


def authenticated(state, token, allow_new):
  if not isinstance(token,str) or len(token)!=64 or any(c not in "0123456789abcdef" for c in token):
    return False
  pin = state/"paired.sha256"
  digest = hashlib.sha256(token.encode()).hexdigest()
  if not pin.exists() and allow_new:
    with pin.open("x") as out:
      out.write(digest)
    print("Registered this PC for future connections.",flush=True)
  return pin.exists() and secrets.compare_digest(pin.read_text(),digest)


def serve(host, peer, binary, run_all):
  from tools.jetlink_macos.carla_mac import Small, bridge, orchestrate
  for ip in (host,peer):
    if not ipaddress.IPv4Address(ip).is_private or ipaddress.IPv4Address(ip).is_unspecified:
      raise ValueError("Choose a private local address")
  folder = binary.parent
  sys.path.append(str(folder/".control-libs"))
  state = folder/".auto"
  tls = context(state)
  enrollment = time.monotonic()+1800
  with updates(host,peer,state), socket.socket() as server:
    server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    server.bind((host,45875))
    server.listen(3)
    print("Verified updates ready. Waiting for CARLA Connect from",peer,flush=True)
    with bridge(binary) as link:
      small = Small()
      while True:
        raw, addr = server.accept()
        with raw:
          if addr[0]!=peer:
            continue
          raw.settimeout(15)
          raw.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
          try:
            with tls.wrap_socket(raw,server_side=True) as conn:
              hello = receive(conn)
              version = manifest(state)["Version"]
              if hello.get("release")!=version:
                send(conn,{"update":True})
                continue
              if not authenticated(state,hello.get("client"),time.monotonic()<enrollment):
                send(conn,{"denied":True})
                continue
              conn.settimeout(180)
              send(conn,{"ready": True})
              report=folder/time.strftime("lexus-%Y%m%d-%H%M%S.jsonl")
              queue=folder/"mac-cases.json"
              print("Paired. Results:", report,flush=True)
              first=run_all
              run_all=False
              last_check = time.monotonic()
              def changed():
                nonlocal last_check
                if time.monotonic()-last_check > 10:
                  conn.settimeout(8)
                  send(conn,{"idle":True})
                  if receive(conn).get("idle") is not True:
                    raise ConnectionError("Bad idle response")
                  last_check=time.monotonic()
                  conn.settimeout(180)
                return manifest(state)["Version"]!=version
              with report.open("a") as handle:
                orchestrate(conn,small,link,folder,handle,queue,first,changed=changed)
          except (OSError,EOFError,ValueError,ConnectionError) as exc:
            print("Session closed. No active case will resume.",type(exc).__name__,str(exc)[:150],flush=True)
