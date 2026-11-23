"""The Pond API routes for JetLink & Alpamayo 2 Edge configuration and live status."""
from __future__ import annotations

import socket

from aiohttp import web

from openpilot.frogpilot.jetlink import adapter as jetlink_adapter
from openpilot.frogpilot.jetlink import store
from openpilot.frogpilot.jetlink.alpamayo_client import MSG_PING, MSG_PONG, pack_message, parse_host_port, recv_message
from openpilot.frogpilot.system.the_pond import utilities

routes = web.RouteTableDef()


def _jetlink_status_dict() -> dict:
  hooks = jetlink_adapter.hooks()
  st = hooks.status()
  rt = hooks.runtime()
  return {
    "mode": store.get_jetlink_mode(),
    "mode_name": ("off", "usb", "ios")[store.get_jetlink_mode()],
    "charge_phone": bool(store.get_value(store.KEY_JETLINK_CHARGE_PHONE)),
    "unavailable": store.get_value(store.KEY_JETLINK_UNAVAILABLE),
    "phase": getattr(st, "phase", None) if st is not None else "off",
    "shown": bool(getattr(st, "shown", False)) if st is not None else False,
    "port_state": getattr(st, "port_state", None) if st is not None else None,
    "progress": getattr(st, "progress", None) if st is not None else None,
    "runtime": {
      "active": bool(getattr(rt, "active", False)),
      "state": getattr(rt, "state", "none"),
      "name": getattr(rt, "name", None),
      "transport": getattr(rt, "transport", None),
      "drops": getattr(rt, "drops", 0),
      "lags": getattr(rt, "lags", 0),
    } if rt is not None else None,
  }


def _alpamayo_status_dict() -> dict:
  mode = store.get_alpamayo_mode()
  long_mode = store.get_alpamayo_long_mode()
  return {
    "mode": mode,
    "mode_name": store.ALPAMAYO_MODES[mode],
    "long_mode": long_mode,
    "long_mode_name": store.ALPAMAYO_LONG_MODES[long_mode],
    "long_modes": list(store.ALPAMAYO_LONG_MODES),
    "confirm_go": store.get_alpamayo_confirm_go(),
    "nav_turn_lat": store.get_alpamayo_nav_turn_lat(),
    "host": store.get_alpamayo_host(),
    "preset": store.get_alpamayo_preset(),
    "presets": list(store.ALPAMAYO_PRESETS),
    "runtime": store.read_alpamayo_runtime(),
    "supervisor": store.read_alpamayo_supervisor_status(),
  }


@routes.get("/api/jetlink")
async def get_jetlink(request):
  return web.json_response({
    "jetlink": _jetlink_status_dict(),
    "alpamayo": _alpamayo_status_dict(),
  })


@routes.post("/api/jetlink")
async def update_jetlink(request):
  body = await utilities.read_json(request)

  if "jetlink_mode" in body:
    mode = body["jetlink_mode"]
    if not isinstance(mode, int) or mode not in (0, 1, 2):
      raise web.HTTPBadRequest(text="invalid_jetlink_mode")
    store.put_value(store.KEY_JETLINK_LINK, mode, block=True)

  if "charge_phone" in body:
    store.put_value(store.KEY_JETLINK_CHARGE_PHONE, bool(body["charge_phone"]), block=True)

  if "alpamayo_mode" in body:
    mode = body["alpamayo_mode"]
    if not isinstance(mode, int) or not (0 <= mode < len(store.ALPAMAYO_MODES)):
      raise web.HTTPBadRequest(text="invalid_alpamayo_mode")
    store.put_value(store.KEY_ALPAMAYO_MODE, mode, block=True)

  if "alpamayo_host" in body:
    host = str(body["alpamayo_host"] or "").strip()
    if not host or len(host) > 128 or any(c.isspace() for c in host):
      raise web.HTTPBadRequest(text="invalid_alpamayo_host")
    store.put_value(store.KEY_ALPAMAYO_HOST, host, block=True)

  if "alpamayo_preset" in body:
    preset = str(body["alpamayo_preset"] or "").strip()
    if preset not in store.ALPAMAYO_PRESETS:
      raise web.HTTPBadRequest(text="invalid_alpamayo_preset")
    store.put_value(store.KEY_ALPAMAYO_PRESET, preset, block=True)

  if "alpamayo_long_mode" in body:
    long_mode = body["alpamayo_long_mode"]
    if not isinstance(long_mode, int) or not (0 <= long_mode < len(store.ALPAMAYO_LONG_MODES)):
      raise web.HTTPBadRequest(text="invalid_alpamayo_long_mode")
    store.put_value(store.KEY_ALPAMAYO_LONG_MODE, long_mode, block=True)

  if "alpamayo_confirm_go" in body:
    store.put_value(store.KEY_ALPAMAYO_CONFIRM_GO, bool(body["alpamayo_confirm_go"]), block=True)

  if "alpamayo_nav_turn_lat" in body:
    store.put_value(store.KEY_ALPAMAYO_NAV_TURN_LAT, bool(body["alpamayo_nav_turn_lat"]), block=True)

  return web.json_response({
    "jetlink": _jetlink_status_dict(),
    "alpamayo": _alpamayo_status_dict(),
  })


@routes.post("/api/jetlink/alpamayo/ping")
async def ping_alpamayo(request):
  host, port = parse_host_port(store.get_alpamayo_host())
  try:
    with socket.create_connection((host, port), timeout=2.0) as sock:
      sock.settimeout(2.0)
      sock.sendall(pack_message(MSG_PING, {"client": "frogpilot-the-pond"}))
      msg_type, meta, _ = recv_message(sock)
      if msg_type != MSG_PONG:
        raise RuntimeError(f"unexpected reply {msg_type}")
      return web.json_response({"ok": True, "host": f"{host}:{port}", "server": meta})
  except Exception as e:
    return web.json_response({"ok": False, "host": f"{host}:{port}", "error": f"{type(e).__name__}: {e}"}, status=502)
