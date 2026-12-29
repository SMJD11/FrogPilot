"""The Pond API routes for JetLink & Alpamayo 2 Edge configuration and live status."""
from __future__ import annotations

import asyncio
import socket
import time

from aiohttp import web

from openpilot.frogpilot.jetlink import adapter as jetlink_adapter
from openpilot.frogpilot.jetlink import catalog, store
from openpilot.frogpilot.system.the_pond import utilities

routes = web.RouteTableDef()


def _link_diagnostics(mode):
  try:
    from jetlink.comma import gadget
    from jetlink.openpilot.status import owner_record
  except ImportError:
    return None, {}
  power = None
  if mode == 2:
    _, live = owner_record()
    if live and live.get("mode") == "ios" and not live.get("stopping") and gadget.pid_alive(live.get("pid")):
      power = {"role": live.get("power_role"), "draw_cut": live.get("draw_cut")}
  # Runtime's public tuple omits the fallback counters written by modeld.
  record = gadget.read_record(gadget.MODELD)
  if not record or record.get("stopping") or not gadget.owner_alive(record) or not gadget.pid_alive(record.get("pid")):
    return power, {}
  return power, {k: record[k] for k in ("drops", "lags") if type(record.get(k)) is int and record[k] >= 0}


def _jetlink_status_dict() -> dict:
  hooks = jetlink_adapter.hooks()
  st = hooks.status()
  rt = hooks.runtime()
  mode = 3 if store.alpamayo_usb() else store.get_jetlink_mode()
  power, counters = _link_diagnostics(mode) if mode in (1, 2) else (None, {})
  return {
    "mode": mode,
    "parked": store.get_value(store.KEY_IS_OFFROAD) is True,
    "mode_name": ("off", "usb", "ios", "alpamayo_usb")[mode],
    "charge_phone": bool(store.get_value(store.KEY_JETLINK_CHARGE_PHONE)),
    "phone_power": power,
    "unavailable": store.get_value(store.KEY_JETLINK_UNAVAILABLE),
    "phase": getattr(st, "phase", "off"),
    "shown": bool(getattr(st, "shown", False)) if st is not None else False,
    "port_state": getattr(st, "port_state", None) if st is not None else None,
    "progress": getattr(st, "progress", None) if st is not None else None,
    "fetch": getattr(st, "fetch", None),
    "downloaded": bool(getattr(st, "downloaded", False)),
    "target": getattr(st, "model", None),
    "ready": bool(getattr(st, "ready", False)),
    "runtime": {
      "active": bool(getattr(rt, "active", False)),
      "state": getattr(rt, "state", "none"),
      "name": getattr(st, "active_model", None) if getattr(rt, "active", False) else None,
      "transport": getattr(st, "transport", None),
      "drops": counters.get("drops"),
      "lags": counters.get("lags"),
    } if rt is not None else None,
  }


def _alpamayo_status_dict() -> dict:
  mode = store.get_alpamayo_mode()
  long_mode = store.get_alpamayo_long_mode()
  runtime = store.read_alpamayo_runtime() if mode else None
  if (not mode or not runtime or (runtime.get("host") == "USB") != store.alpamayo_usb()
      or not 0 <= time.time() - runtime.get("at", 0) < (125 if runtime.get("warming") else 3.0)):
    runtime = None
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
    "runtime": runtime,
    "supervisor": store.read_alpamayo_supervisor_status() if mode else None,
  }


@routes.get("/api/jetlink/models")
async def get_big_models(request):
  return web.json_response(await asyncio.to_thread(catalog.catalog, True))


@routes.post("/api/jetlink/models")
async def set_big_model(request):
  body = await utilities.read_json(request)
  try:
    catalog.select_model(body.get("ref"))
  except PermissionError as exc:
    raise web.HTTPConflict(text=str(exc)) from exc
  except ValueError as exc:
    raise web.HTTPBadRequest(text=str(exc)) from exc
  return web.json_response({"ok": True})


@routes.get("/api/jetlink")
async def get_jetlink(request):
  return web.json_response({
    "jetlink": _jetlink_status_dict(),
    "alpamayo": _alpamayo_status_dict(),
  })


@routes.post("/api/jetlink")
async def update_jetlink(request):
  body = await utilities.read_json(request)

  if "charge_phone" in body:
    if type(body["charge_phone"]) is not bool:
      raise web.HTTPBadRequest(text="invalid_charge_phone")
    if body["charge_phone"] and store.get_value(store.KEY_IS_OFFROAD) is not True:
      raise web.HTTPConflict(text="Enable phone charging while offroad")

  if "jetlink_mode" in body:
    mode = body["jetlink_mode"]
    if type(mode) is not int or mode not in (0, 1, 2, 3):
      raise web.HTTPBadRequest(text="invalid_jetlink_mode")
    if store.get_value(store.KEY_IS_OFFROAD) is not True:
      raise web.HTTPConflict(text="Park before changing USB mode")
    if mode == 3 and "alpamayo_mode" in body:
      raise web.HTTPBadRequest(text="USB Alpamayo is shadow only")
    if mode == 3 or store.alpamayo_usb():
      # Never enable the TCP stream automatically after leaving USB.
      store.put_value(store.KEY_ALPAMAYO_MODE, 0, block=True)
      store.write_alpamayo_runtime({})
      store.write_alpamayo_plan({})
    store.put_value(store.KEY_ALPAMAYO_USB, mode == 3, block=True)
    store.put_value(store.KEY_JETLINK_LINK, 1 if mode == 3 else mode, block=True)

  if "charge_phone" in body:
    store.put_value(store.KEY_JETLINK_CHARGE_PHONE, bool(body["charge_phone"]), block=True)

  if "alpamayo_mode" in body:
    if store.alpamayo_usb():
      raise web.HTTPConflict(text="USB Alpamayo is shadow only")
    mode = body["alpamayo_mode"]
    if type(mode) is not int or not (0 <= mode < len(store.ALPAMAYO_MODES)):
      raise web.HTTPBadRequest(text="invalid_alpamayo_mode")
    if mode and not store.get_alpamayo_mode() and store.get_value(store.KEY_IS_OFFROAD) is not True:
      raise web.HTTPConflict(text="Enable Alpamayo while offroad, before the next drive")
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
  from openpilot.frogpilot.jetlink.alpamayo_client import MSG_PING, MSG_PONG, pack_message, parse_host_port, recv_message
  if store.alpamayo_usb():
    raise web.HTTPConflict(text="USB is tested automatically by jetlinkd")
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
