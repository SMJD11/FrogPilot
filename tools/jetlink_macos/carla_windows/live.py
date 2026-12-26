"""Live CARLA view. Closed-loop drive or Traffic Manager comparison."""
import argparse
import contextlib
import base64
import os
import ssl
import csv
from datetime import datetime
import json
import math
import socket
import time

import cv2
import numpy as np

from frames import FPS, WIDTH, HEIGHT, FOCAL, PORT, pack_views, pack_small, pack_rgb, send, receive
from record import drive
from pilot import SimPilot, fresh_path

TITLE = "FrogPilot   /   CARLA driving bench"
GREEN, GOLD, WHITE = (143, 240, 65), (45, 189, 255), (235, 241, 247)


@contextlib.contextmanager
def telemetry(enabled):
  if not enabled:
    yield None
    return
  name = datetime.now().strftime("steering-%Y%m%d-%H%M%S-%f.csv")
  try:
    file = open(name, "x", newline="", encoding="utf-8")
  except OSError as exc:
    print(f"Cannot save steering CSV: {exc}", flush=True)
    yield None
    return
  with file:
    print(f"Saving {name} beside the launcher. Steering + right, - left.", flush=True)
    writer = csv.DictWriter(file, fieldnames=(
      "frame", "status", "turn_id", "direction", "distance_m", "route_prompt", "yaw_deg", "offset_m",
      "speed_mps", "target_mps", "steer", "throttle", "brake", "a2_frame", "a2_age_s", "a2_prompt",
      "a2_weight", "lookahead_m", "route_right_m", "cheddar_right_m", "a2_right_m", "steer_no_a2",
      "steer_no_cheddar", "a2_delta", "cheddar_delta", "target_no_a2_mps", "target_no_cheddar_mps",
      "sim_ms", "pack_ms", "roundtrip_ms", "cheddar_ms", "rgb_ms", "camera_bytes", "fps",
      "source", "raw_deg", "wheel_deg", "cap_deg", "accel_request", "a2_speed", "cheddar_speed",
      "pulse", "pulse_effect_m", "lat_mps2", "long_mps2", "lane_events", "nearest_car_m", "red", "danger",
      "measured_deg", "measured_rate", "pulse_a2_frame", "model_accel", "model_lat", "signal","stop_distance","driver_speed","cheddar_reference_accel"))
    writer.writeheader()
    yield writer


def log_command(writer, row, result, cmd, timing):
  turn = row.get("turn") or {}
  fields = cmd.get("comparison", {}).copy()
  if "source" in cmd:
    fields.update({k:cmd.get(k) for k in ("source","raw_deg","wheel_deg","cap_deg","accel_request","a2_speed","cheddar_speed")})
    if result.get("driver") == "Springbock":
      fields["driver_speed"] = fields.pop("cheddar_speed",None)
      fields["cheddar_reference_accel"] = result["reference"]["action"][1]
    fields.update(signal=row.get("signal"),stop_distance=row.get("stop_distance"))
    if result.get("action"):
      fields.update(model_lat=result["action"][0],model_accel=result["action"][1])
    fields.update(pulse=result["pulse"], pulse_effect_m=result["pulse_effect"], lat_mps2=row["lat"],
                  long_mps2=row["long"], lane_events=row["lane_events"], nearest_car_m=row["nearest"],
                  red=row["red"], danger=row.get("danger",False), measured_deg=row["measured_deg"],
                  measured_rate=row["measured_rate"], pulse_a2_frame=result["alp"]["frame"] if result["pulse"] else None)
    if result.get("alp"):
      fields.update(a2_frame=result["alp"]["frame"], a2_prompt=result["alp"]["nav"], a2_age_s=(row["frame"]-result["alp"]["frame"])/FPS)
  writer.writerow(dict(frame=row["frame"], status=cmd["status"], turn_id=turn.get("id"),
                       direction=turn.get("direction"), distance_m=turn.get("distance_m"),
                       route_prompt=result["nav"], yaw_deg=row["yaw"], offset_m=row["offset"],
                       speed_mps=row["speed"], target_mps=cmd["target"], steer=cmd["steer"],
                       throttle=cmd["throttle"], brake=cmd["brake"], **fields, **timing))


def influence(delta):
  return "0.00" if abs(delta) < .00005 else f"{abs(delta)*100:.2f} {'R' if delta > 0 else 'L'}"


def viewer(images, camera, row, history, result, fps, cmd=None, preview=None, stats=None):
  w, h = 1152, round(1152 * HEIGHT / WIDTH)
  display = cv2.resize(images[camera][:, :, :3], (w, h))
  display = cv2.copyMakeBorder(display, 65, 68, 0, 0, cv2.BORDER_CONSTANT, value=(31, 23, 17))
  f = FOCAL[camera]*w/WIDTH

  def draw_path(path, color):
    pts = []
    for x, y in path:
      z = x - 1.1
      if z > 1. and math.isfinite(y) and abs(y) < 150.:
        pts.append((int(w/2+f*y/z), int(65+h/2+f*1.55/z)))
    if len(pts) > 1:
      overlay = display[65:65+h]
      coords = np.array(pts, dtype=np.int32) - [0, 65]
      cv2.polylines(overlay, [coords.astype(np.int32)], False, (20, 21, 23), 7, cv2.LINE_AA)
      cv2.polylines(overlay, [coords.astype(np.int32)], False, color, 4, cv2.LINE_AA)

  def label(text, x, y, color=WHITE, size=.65):
    cv2.putText(display, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

  if preview:
    draw_path(preview, (240, 168, 65))
  draw_path(result["small"], GREEN)
  alp = result["alp"]
  message = "Alpamayo A2   waiting"
  now = time.monotonic()
  active = fresh_path(row, history, alp, now)
  if active is not None:
    age = now-history[alp["frame"]][1]
    draw_path(active, GOLD)
    message = f"Alpamayo A2   {alp['ms']:.0f} ms   |   age {age:.1f}s"
  driver = result.get("driver","Cheddar")
  if cmd is not None:
    if cmd["aim"] is not None:
      x, y = cmd["aim"]
      if x > 1.2:
        cv2.circle(display, (int(w/2+f*y/(x-1.1)), int(65+h/2+f*1.55/(x-1.1))), 8, WHITE, -1, cv2.LINE_AA)
    title = ("ES350 / " if "source" in cmd else "MODELS / ") + cmd["status"]
    label(title, 22, 38, GREEN if cmd["aim"] is not None or cmd.get("source")==driver.upper() else GOLD, .57)
    progress = f"#{row['leg']+1}  {row['progress']:.0f} m" if row.get("continuous") else f"{row['remaining']:.0f} m left"
    label(progress, 758, 39, WHITE, .54)
    display = cv2.copyMakeBorder(display, 0, 114, 0, 0, cv2.BORDER_CONSTANT, value=(31, 23, 17))
    motion = (f"ACCEL {result['action'][1]:+.2f} m/s2" if "source" in cmd and result.get("action")
              else f"TARGET {cmd['target']*2.237:.0f} mph")
    label(f"STEER {cmd['steer']:+.2f}    GAS {cmd['throttle']*100:.0f}%    BRAKE {cmd['brake']*100:.0f}%    "
          f"{motion}    OFFSET {row['offset']:.1f} m", 22, h+155, WHITE, .58)
    label(("CONTINUOUS" if row.get("continuous") else "ROLLING TEST" if row.get("rolling") else "NO MAP STEER") if "source" in cmd else "Route", 952, h+155, (240,168,65), .54)
    check = cmd.get("comparison")
    if "source" in cmd:
      prompt = alp["nav"] if active is not None else "advisory pending"
      label("A2  " + prompt, 22, h+192, GOLD, .50)
      label(f"Wheel {cmd['wheel_deg']:+.1f} deg", 405, h+192, WHITE, .52)
      label("A2 -> "+driver+"   " + cmd.get("cue","no recent pulse"), 640, h+192, GREEN, .48)
      if result.get("reference"):
        ref = result["reference"]
        other = "HOLD" if ref["stop"] else f"{ref['action'][1]:+.2f} m/s2"
        details = [f"Cheddar comparison   {other}"]
        if row.get("lead_m") is not None:
          details.append(f"car ahead {row['lead_m']:.1f} m")
        if row.get("sign_m") is not None:
          details.append(f"STOP area {row['sign_m']:.1f} m")
        if row.get("signal"):
          details.append(row["signal"].upper())
        cv2.rectangle(display,(0,65),(w,95),(31,23,17),-1)
        label("     |     ".join(details),22,86,WHITE,.5)
    elif check:
      label(f"A2 input   {check['a2_prompt']}   |   blend {check['a2_weight']:.0%}", 22, h+192, GOLD, .56)
      label("Steer change (pts)", 559, h+192, WHITE, .56)
      label("A2  " + influence(check["a2_delta"]), 755, h+192, GOLD, .56)
      label("Cheddar  " + influence(check["cheddar_delta"]), 925, h+192, GREEN, .56)
    else:
      label("Braking   |   No model command applied", 22, h+192, GOLD, .56)
    if stats:
      label(f"SIM + CAM {stats['sim_ms']:.0f} ms    PACK {stats['pack_ms']:.0f} ms    "
            f"MAC ROUND TRIP {stats['roundtrip_ms']:.0f} ms    A2 UPLOAD {stats['rgb_ms']:.0f} ms    "
            f"SIM SPEED {fps/FPS:.2f}x", 22, h+226, WHITE, .55)
  else:
    label("SHADOW    /    CARLA driving", 22, 39)
  label(result["nav"], 394, 39, GOLD, .51 if len(result["nav"]) > 25 else .62)
  label(f"{row['speed']*2.237:.0f} mph    {fps:.1f} fps", 918, 39)
  label(f"{driver}   {result['small_ms']:.0f} ms", 22, h+106, GREEN,.56)
  label(message, 277, h+106, GOLD)
  label(f"{camera.upper()}    C  camera     Q  quit", 821, h+106, WHITE, .58)
  return display


def paired(args):
  # The launcher pins this installation's Mac certificate. Use no system roots.
  ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
  ctx.minimum_version = ssl.TLSVersion.TLSv1_3
  ctx.load_verify_locations(cadata=base64.b64decode(os.environ["BENCH_CERT"]).decode("ascii"))
  with socket.create_connection((os.environ["BENCH_HOST"],45875),timeout=180) as raw:
    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    with ctx.wrap_socket(raw,server_hostname="carla-bench.local") as conn:
      send(conn,dict(client=os.environ["BENCH_CLIENT"],release=int(os.environ["BENCH_VERSION"])))
      hello=receive(conn)
      if hello.get("update"):
        raise SystemExit(75)
      if not hello.get("ready"):
        raise ValueError("Pairing denied. Check the Mac console.")
      print("Paired with the Mac. Only simulated vehicles on localhost are controlled.",flush=True)
      suite(args,conn,pack_small)


def live(args):
  pilot = SimPilot() if args.drive else None
  host, code = input("Mac address/code: ").strip().split("/")
  with socket.create_connection((host, PORT), timeout=20) as conn:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send(conn, {"code": code, "split": True, "cheddar_driver": True, "lexus": int(getattr(args, "lexus", False))})
    hello = receive(conn)
    if not hello.get("ready"):
      raise ConnectionError("Mac pairing failed")
    split = hello.get("split") is True
    pack = pack_small if split else pack_views
    print("A2 camera upload:", "on demand" if split else "every frame", flush=True)
    if getattr(args, "lexus", False):
      if hello.get("lexus") != 1 or not split or not hello.get("cheddar_driver"):
        raise RuntimeError("Restart the updated Mac launcher before running Lexus Tests.")
      suite(args, conn, pack)
      return
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TITLE, 1152, 855)
    run_case(args, pilot, conn, pack, split)
    send(conn, {"quit": True})


def suite(args, conn, pack):
  from lexus import ESPilot, Score
  cases = [("Straight",0), ("Left",0), ("Right",0), ("Left",10), ("Right",10), ("Roundabout",0), ("Roundabout",10),
           ("Straight",0), ("Left",0), ("Right",0), ("Straight",0), ("Left",0), ("Right",0)]
  output = datetime.now().strftime("lexus-%Y%m%d-%H%M%S.jsonl")
  with open(output, "x", encoding="utf-8") as report:
    while True:
      print("Waiting for case selection on the Mac. Ctrl+C closes the client.", flush=True)
      conn.settimeout(180 if getattr(args,"auto",False) else 900)
      job = receive(conn)
      if job.get("idle") is True and getattr(args,"auto",False):
        send(conn, {"idle":True})
        continue
      if job.get("update") is True and getattr(args,"auto",False):
        raise SystemExit(75)
      if job.get("done") is True:
        break
      case = job.get("case")
      if type(case) is not int or not 1 <= case <= 15 or type(job.get("light")) is not bool:
        raise ValueError("Invalid test selection")
      conn.settimeout(15)
      args.light = job["light"]
      args.rolling = case >= 8
      args.continuous = case in (14,15)
      args.driver = "Springbock" if case == 15 else "Cheddar"
      args.leg = job.get("leg",0)
      if type(args.leg) is not int or args.leg < 0:
        raise ValueError("Invalid leg number")
      args.signal = 11 <= case <= 13
      if args.continuous:
        # Change start conditions only after a failed leg or road end.
        starts = [("Left",False), ("Right",True), ("Right",False), ("Left",True),
                  ("Roundabout",False), ("Straight",True)]
        args.turn, args.signal = starts[args.leg % len(starts)]
        args.traffic = (10,4,0,8,6,10)[args.leg % len(starts)]
      else:
        args.turn, args.traffic = cases[case-1]
      print(f"Case {case} | {args.turn} | {args.traffic} NPCs | {args.driver} driving, A2 advising, no map steering", flush=True)
      pilot = ESPilot()
      pilot.controller.driver = args.driver.upper()
      score = Score(args, pilot)
      if args.continuous:
        score.result["leg"] = args.leg
      score.result["rolling_start"] = args.rolling
      cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
      cv2.resizeWindow(TITLE, 1152, 855)
      try:
        run_case(args, pilot, conn, pack, True, score)
      except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        if score.result["frames"]:
          if not args.continuous:
            raise
          print(f"Simulator failed during leg or cleanup: {exc}",flush=True)
          # Do not resume an interrupted CARLA world without a fresh handshake.
          raise SystemExit(75) from exc
        score.result.update(outcome="UNAVAILABLE", reason=str(exc)[:240])
      finally:
        if not args.continuous or score.result["outcome"] == "ABORTED":
          cv2.destroyAllWindows()
          cv2.waitKey(1)
        elif cv2.waitKey(1) & 0xff in (27,ord("q")):
          score.result["outcome"] = "ABORTED"
      summary = dict(score.result, case=case, light=args.light)
      if case == 15:
        summary["driver_frames"] = summary.pop("cheddar_frames")
        summary["peak_driver_speed"] = summary.pop("peak_cheddar_speed")
      if summary["outcome"] == "STALLED":
        print(f"Cheddar held {summary['hold_frames']} frames | peak target {summary['peak_target']:.2f} m/s | "
              f"peak gas {summary['peak_throttle']:.2f}", flush=True)
      print(json.dumps(summary), file=report, flush=True)
      print(summary, flush=True)
      send(conn, summary)
  print("Case results saved to", output)


def run_case(args, pilot, conn, pack, split, score=None):
  camera, history, fps = "wide", {}, 0.
  previous, stats = None, {}
  with telemetry(args.drive) as log, contextlib.closing(drive(args, pilot)) as stream:
    sim_start = time.monotonic()
    for row, images, town in stream:
      tick = time.monotonic()
      history[row["frame"]] = row, tick
      history.pop(row["frame"]-2*FPS-1, None)
      body = pack(images["wide"], images["road"])
      packed = time.monotonic()
      if score:
        row["rolling"] = getattr(args,"rolling",False)
        row["live_status"] = score.prev_status or "START"
        row["fps"] = round(fps,1)
        row["prev_request"] = getattr(score, "last_request", None)
        row["prev_steer"] = getattr(score, "last_steer", None)
      send(conn, row, body)
      result = receive(conn)
      replied = time.monotonic()
      if result["frame"] != row["frame"]:
        raise ValueError("Out-of-order camera reply")
      if previous is not None:
        period = tick-previous if not fps else .9/fps + .1*(tick-previous)
        fps = 1/max(.001, period)
      if score:
        result["require_action"] = getattr(args, "auto", False)
        # The stateful Cheddar network needs an initial sequence of images.
        result["roll_setup"] = getattr(args,"rolling",False) and score.result["frames"] < 2*FPS
        result["warming"] = not getattr(args, "rolling",False) and score.result["frames"] < 2*FPS
      if score and result.get("driver","Cheddar") != args.driver:
        raise ValueError("Wrong driving model")
      if score and result.get("cancel") and not result.get("want_rgb"):
        # Closing the generator brakes and destroys just this session’s actors.
        score.result["outcome"] = "ABORTED"
        return
      cmd = pilot.apply(row, history, result) if pilot else None
      if score:
        score.record(row, result, cmd, town)
        score.last_steer = cmd["steer"]
        score.last_request = [round(cmd[k],3) for k in ("target","throttle","brake")]
      rgb_start = time.monotonic()
      size = len(body)
      if split and result.get("want_rgb"):
        rgb = pack_rgb(images["wide"], images["road"])
        conn.sendall(rgb)
        size += len(rgb)
      timing = dict(sim_ms=(tick-sim_start)*1000, pack_ms=(packed-tick)*1000,
                    roundtrip_ms=(replied-packed)*1000, cheddar_ms=result["small_ms"],
                    rgb_ms=(time.monotonic()-rgb_start)*1000, camera_bytes=size, fps=fps)
      if previous is not None:
        for name, value in timing.items():
          stats[name] = .9*stats.get(name, value) + .1*value
      if log is not None:
        try:
          log_command(log, row, result, cmd, timing)
        except OSError as exc:
          print(f"Steering log stopped: {exc}", flush=True)
          log = None
      cv2.imshow(TITLE, viewer(images, camera, row, history, result, fps, cmd, pilot.preview if pilot else None, stats))
      terminal = pilot and (pilot.controller.finished or pilot.controller.fault)
      delay = round(1000*(sim_start+1/FPS-time.monotonic()))
      if terminal:
        delay = 850
      key = (cv2.waitKey(delay) if delay > 0 else cv2.pollKey()) & 0xff
      if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
        if score:
          score.result["outcome"] = "ABORTED"
        return
      if terminal:
        print(f"{cmd['status']} | {row['remaining']:.1f} m remaining", flush=True)
        break
      if key == ord("c"):
        camera = "road" if camera == "wide" else "wide"
      previous = tick
      sim_start = time.monotonic()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--auto",action="store_true")
  parser.add_argument("--lexus", action="store_true")
  parser.add_argument("--drive", action="store_true")
  parser.add_argument("--destination", type=int, help="CARLA destination spawn index")
  parser.add_argument("--light", action="store_true", help="Render half-size at the same FOV")
  parser.add_argument("--seconds", type=int, default=300)
  parser.add_argument("--spawn", type=int, default=0)
  parser.add_argument("--turn", choices=["Left", "Right", "Straight"], default="Right")
  try:
    args = parser.parse_args()
    if args.lexus:
      args.drive = True
      args.seconds = min(120, args.seconds)
    if args.auto and args.lexus:
      try:
        paired(args)
      except ssl.SSLCertVerificationError:
        raise
      except (OSError, EOFError) as exc:
        print("Connection ended. Reconnecting from idle.",exc,flush=True)
        raise SystemExit(75)
    else:
      live(args)
  finally:
    cv2.destroyAllWindows()
