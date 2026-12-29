"""The Pond API routes for JetLink configuration and live status."""
from __future__ import annotations

import asyncio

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
  mode = store.get_jetlink_mode()
  power, counters = _link_diagnostics(mode) if mode in (1, 2) else (None, {})
  return {
    "mode": mode,
    "parked": store.get_value(store.KEY_IS_OFFROAD) is True,
    "mode_name": ("off", "usb", "ios")[mode],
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
  return web.json_response({"jetlink": _jetlink_status_dict()})


@routes.post("/api/jetlink")
async def update_jetlink(request):
  body = await utilities.read_json(request)

  if not isinstance(body, dict) or not body or body.keys() - {"charge_phone", "jetlink_mode"}:
    raise web.HTTPBadRequest(text="invalid_jetlink_setting")
  if "charge_phone" in body:
    if type(body["charge_phone"]) is not bool:
      raise web.HTTPBadRequest(text="invalid_charge_phone")
    if body["charge_phone"] and store.get_value(store.KEY_IS_OFFROAD) is not True:
      raise web.HTTPConflict(text="Enable phone charging while offroad")

  if "jetlink_mode" in body:
    mode = body["jetlink_mode"]
    if type(mode) is not int or mode not in (0, 1, 2):
      raise web.HTTPBadRequest(text="invalid_jetlink_mode")
    if store.get_value(store.KEY_IS_OFFROAD) is not True:
      raise web.HTTPConflict(text="Park before changing USB mode")
    store.put_value(store.KEY_JETLINK_LINK, mode, block=True)

  if "charge_phone" in body:
    store.put_value(store.KEY_JETLINK_CHARGE_PHONE, bool(body["charge_phone"]), block=True)

  return web.json_response({"jetlink": _jetlink_status_dict()})
