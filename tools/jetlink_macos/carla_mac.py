"""CARLA model server. Trajectories go only to the simulation client."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import csv
import hashlib
import ipaddress
import itertools
import json
import math
from pathlib import Path
import secrets
import select
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
import onnxruntime as ort

from jetlink.client import JetlinkClient
from jetlink.onnx_meta import OnnxMeta
from openpilot.frogpilot.jetlink.alpamayo_client import EgoHistoryTracker, format_nav_instruction
from openpilot.frogpilot.jetlink.alpamayo_usb import AlpamayoUSB
from openpilot.frogpilot.jetlink.alpamayo_fusion import T_IDXS
from openpilot.frogpilot.jetlink.parser import JetlinkParser
from tools.jetlink_macos.smoke import TestEndpoints
from tools.jetlink_macos.carla_windows.frames import FPS, PORT, FRAME_BYTES, RGB_BYTES, SMALL_BYTES, local_xy, pack_views, read_exact, receive, send

MODEL = Path.home() / "Documents/alpamayo_mac_test/onnx_models/cheddar/driving_supercombo.onnx"


class Small:
  name = "Cheddar"
  def __init__(self):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.log_severity_level = 3
    self.net = ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    slices = OnnxMeta(props=self.net.get_modelmeta().custom_metadata_map).output_slices
    self.plan, self.action = slices["plan"], slices["action"]
    self.inputs = {v.name: np.zeros(v.shape, np.uint8 if "uint8" in v.type else np.float32) for v in self.net.get_inputs()}
    self.inputs["traffic_convention"][0, 0] = 1
    self.parser = JetlinkParser()
    self.reset()

  def reset(self):
    self.inputs["action_t"][:] = .3
    for name, value in self.inputs.items():
      if name.startswith("state_"):
        self.inputs[name] = np.zeros_like(value)
    self.first = True
    self.command = None

  def infer(self):
    return dict(zip((x.name for x in self.net.get_outputs()),self.net.run(None,self.inputs)))

  def run(self, packet, pulse=0, *, commit=True):
    # cereal/log.capnp Desire.turnLeft=1, turnRight=2. The ONNX graph
    # maintains state_desire_q internally. Do not repeat a held turn.
    self.inputs["desire"].fill(0)
    if pulse:
      self.inputs["desire"][pulse] = 1.
    self.inputs["new_img"] = np.frombuffer(packet, np.uint8, offset=len(packet)-SMALL_BYTES).reshape(2, 6, 128, 256).astype(self.inputs["state_img_q"].dtype,copy=False)
    if self.first:
      self.inputs["state_img_q"][:] = self.inputs["new_img"][:, None]
      self.first = not commit
    result = self.infer()
    for key in self.inputs:
      if commit and key.startswith("state_"):
        self.inputs[key] = result["next_" + key]
    plan = self.parser.parse_outputs({"plan": result["outputs"][:, self.plan].astype(np.float32,copy=False)})["plan"][0, :, :2]
    # Cheddar action head contains two means followed by their log standard deviations.
    action = result["outputs"][0, self.action]
    if action.shape != (4,) or not np.isfinite(action).all():
      raise ValueError(f"Invalid {self.name} action")
    if commit:
      self.command = action[:2].tolist()
    if not np.isfinite(plan).all():
      raise ValueError("Non-finite small model output")
    return plan


class Springbock(Small):
  """Jetlink split Core ML graphs for the December 8 v29 catalog checkpoint."""
  name = "Springbock"
  parts = {
    "vision":"c63a3ecd2c9a022392f0b4a0785a99883d7d9467c45f9f4dadd69f51292c13b4",
    "policy":"0be3e0d23b841cfab2e5b26100f1a2df05675b7d271785cdba9a284a544928d6",
  }

  def __init__(self,directory):
    root = directory/".models"/"833d8f965c5d"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    providers = [("CoreMLExecutionProvider",dict(ModelFormat="MLProgram",MLComputeUnits="CPUAndNeuralEngine",
                  SpecializationStrategy="FastPrediction",ModelCacheDirectory=str(root/"cache"))),"CPUExecutionProvider"]
    self.sessions = []
    self.inputs = {}
    produced = set()
    for name,digest in self.parts.items():
      path = root/(name+".onnx")
      with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != digest:
          raise ValueError(f"Springbock {name} checksum mismatch")
      net = ort.InferenceSession(str(path),opts,providers=providers)
      if "CoreMLExecutionProvider" not in net.get_providers():
        raise ValueError("Springbock Core ML unavailable")
      names = [v.name for v in net.get_inputs()]
      outputs = [v.name for v in net.get_outputs()]
      for v in net.get_inputs():
        if v.name not in produced:
          if v.type != "tensor(float16)":
            raise ValueError("Unexpected Springbock input type")
          self.inputs[v.name] = np.zeros(v.shape,np.float16)
      self.sessions.append((net,names,outputs))
      produced.update(outputs)
    self.inputs["traffic_convention"][0,0] = 1
    # Slices from the verified source ONNX metadata, stripped during conversion.
    self.plan,self.action = slice(917,1907),slice(2062,2066)
    self.parser = JetlinkParser()
    self.reset()
    self.run(bytes(SMALL_BYTES))
    self.reset()

  def infer(self):
    values = self.inputs.copy()
    for net,inputs,outputs in self.sessions:
      values.update(zip(outputs, net.run(None,{k:values[k] for k in inputs})))
    if values["outputs"].shape != (1,18452):
      raise ValueError("Unexpected Springbock output shape")
    return values


def instruction(row):
  turn = row["turn"]
  if turn and turn["direction"] == "roundabout":
    return "Take exit 2" if turn.get("exiting") else "Enter roundabout, take second exit"
  if not turn or turn["direction"] not in ("left", "right"):
    return "Follow lane"
  msg = SimpleNamespace(maneuverType="turn", maneuverModifier=turn["direction"], maneuverDistance=turn["distance_m"])
  return format_nav_instruction(msg)


class TurnPulse:
  """Decide only from the predicted forward/right geometry, never route direction."""
  def __init__(self):
    self.last_frame = self.held = None
    self.straight = 0

  def update(self, alp):
    if not alp or alp["frame"] == self.last_frame:
      return 0
    self.last_frame = alp["frame"]
    path = np.asarray(alp["path"])[:40]
    # Reject very short paths, including noisy motion while waiting at a light.
    if not np.isfinite(path).all() or np.linalg.norm(path[-1]) < 4.:
      return 0
    dx, dy = path[-1]-path[19]
    heading = math.degrees(math.atan2(dy, dx))
    if abs(heading) < 10:
      self.straight += 1
      if self.straight >= 2:
        self.held = None
      return 0
    self.straight = 0
    if abs(heading) < 22 or abs(heading) > 150 or abs(dy) < 1.4 or dy*path[-1,1] <= 0:
      return 0
    direction = 2 if dy > 0 else 1
    if self.held == direction:
      return 0
    self.held = direction
    return direction


class History:
  def __init__(self):
    self.tracker = EgoHistoryTracker()
    self.yaw = None

  def update(self, row):
    yaw = row["yaw"]
    rate = 0 if self.yaw is None else -math.radians((yaw-self.yaw+180) % 360 - 180) * FPS
    self.yaw = yaw
    self.tracker.update(row["frame"]/FPS, row["speed"], rate)

  def meta(self, row, nav):
    xyz, rot = self.tracker.build_history()
    return dict(frame_id=row["frame"], timestamp_us=row["frame"] * 50000, preset="A2", v_ego=row["speed"],
                nav_text=nav, img_format="rgb", width=576, height=320, wide_len=RGB_BYTES, tele_len=RGB_BYTES,
                ego_history_xyz=xyz.tolist(), ego_history_rot=rot.tolist())


@contextlib.contextmanager
def bridge(binary):
  with subprocess.Popen([binary, str(sys.maxsize)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
    link = object.__new__(AlpamayoUSB)
    link.client = JetlinkClient(TestEndpoints(proc))
    try:
      print("Loading Alpamayo A2 and warming the Mac...", flush=True)
      print(link.ping("A2", reset=True), flush=True)
      yield link
    finally:
      proc.stdin.close()
      if proc.poll() is None:
        proc.terminate()


def predict(link, meta, rgb):
  _, reply, payload = link.infer(meta, rgb)
  if reply["frame_id"] != meta["frame_id"] or reply["navigation"] != (meta["nav_text"] != "Follow lane"):
    raise ValueError("Prediction mismatch")
  raw = np.frombuffer(payload, "<f4")
  if not np.isfinite(raw).all():
    raise ValueError("Non-finite Alpamayo output")
  path = raw[:192].reshape(64, 3)[:, :2] * [1, -1]
  return dict(frame=meta["frame_id"], path=path.tolist(), ms=reply["latency_ms"], nav=meta["nav_text"])


class TurnCheck:
  """Keep only a few three-frame A2 windows in RAM, never block driving for replay."""
  def __init__(self):
    self.recent = deque(maxlen=3)
    self.samples = {}
    self.positions = {}

  def capture(self, row, meta, rgb):
    self.recent.append((meta, rgb))
    turn = row.get("turn")
    if not turn or turn["direction"] not in ("left", "right") or row["speed"] < 1. or meta["nav_text"] == "Follow lane" or len(self.recent) < 3:
      return
    distance = turn["distance_m"]
    if distance > 12:
      return
    key = (turn.get("id"), turn["direction"], "approach" if distance > 4 else "entry" if distance > 0 else "inside")
    if len(self.samples) < 4 and key not in self.samples:
      self.samples[key] = (row, list(self.recent))

  def report(self, link, directory):
    if not self.samples:
      print("No moving turn samples within 12 m for the prompt check.")
      return
    print("Drive ended. Checking turn prompts on the same images and ego history. Please keep this window open.")
    results = []
    for (_, direction, phase), (row, window) in self.samples.items():
      # Reset both branches and prime identical preceding images and prompts.
      # Only the last instruction differs. This is a short replay, not the full live state.
      paths = []
      for use_nav in (False, True):
        link.ping("A2", reset=True)
        for meta, rgb in window[:-1]:
          predict(link, meta, rgb)
        meta, rgb = window[-1]
        prediction = predict(link, meta if use_nav else dict(meta, nav_text="Follow lane"), rgb)
        paths.append(np.asarray(prediction["path"][:30]))
      default, guided = paths
      sign = 1 if direction == "right" else -1
      shift = float((guided[-1, 1]-default[-1, 1])*sign)
      metrics = dict(frame=row["frame"], phase=phase, prompt=meta["nav_text"],
                     lane_right_3s_m=default[-1, 1], nav_right_3s_m=guided[-1, 1], toward_turn_3s_m=shift,
                     mean_path_change_m=np.linalg.norm(guided-default, axis=1).mean())
      future = [self.positions.get(row["frame"]+i) for i in range(2, 61, 2)]
      if all(p is not None for p in future):
        observed = np.array([local_xy(row, *p) for p in future])
        metrics.update(driven_right_3s_m=observed[-1, 1],
                       lane_error_m=np.linalg.norm(default-observed, axis=1).mean(),
                       nav_error_m=np.linalg.norm(guided-observed, axis=1).mean())
      results.append(metrics)
      print(f"Frame {row['frame']} | {meta['nav_text']} | 3s shift toward {direction}: {shift:+.2f} m "
            f"| mean path change {metrics['mean_path_change_m']:.2f} m")
    path = directory / time.strftime("turn-check-%Y%m%d-%H%M%S.csv")
    with path.open("x", newline="") as file:
      writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for sample in results for k in sample)))
      writer.writeheader()
      writer.writerows(results)
    print("Positive shift means more toward the requested side than 'Follow lane'. Driven path includes route guidance.")
    print("Turn check saved to", path)


def stream(conn, small, link, limit=1000000, *, split=False, check=None, lexus=False, telemetry=None, stop_file=None, observer=None):
  hist = History()
  pulses = TurnPulse()
  future = latest = prev = None
  maneuver = pending_maneuver = None
  started = 0.
  with ThreadPoolExecutor(1) as pool:
    controls = None
    if stop_file is not None:
      from tools.jetlink_macos.carla_controls import SimControls
      controls = SimControls()
      small.inputs["action_t"][:] = controls.action_t
      if observer:
        observer.inputs["action_t"][:] = controls.action_t
    for i in itertools.count() if controls else range(limit):
      row = receive(conn)
      if row.get("quit"):
        return
      if lexus and row.get("case_end"):
        return row
      if prev is not None and prev+1 != row["frame"]:
        raise ValueError("Non-consecutive simulator frames")
      prev = row["frame"]
      packet = read_exact(conn, SMALL_BYTES if split else FRAME_BYTES)
      if check is not None:
        check.positions[prev] = (row["x"], row["y"])
      hist.update(row)
      nav = instruction(row)
      if lexus and i % FPS == 0:
        if telemetry and not controls:
          print(json.dumps({k:row.get(k) for k in ("frame","speed","rolling","live_status","remaining","offset","fps","prev_request","signal","stop_distance","red","turn")}),file=telemetry,flush=True)
        request_summary = row.get("prev_request")
        if request_summary:
          print(f"Speed target {request_summary[0]:.2f} m/s | gas {request_summary[1]:.1%} | brake {request_summary[2]:.1%}", flush=True)
        print(f"{i/FPS:4.0f}s | {row.get('live_status','')} | {row['speed']*2.237:.1f} mph | {nav} | "
              f"{row.get('remaining',0.):.0f} m left | offset {row.get('offset',0.):.2f} m | {row.get('fps',0)} fps")

      tick = time.monotonic()
      if future and future.done():
        latest, future = future.result(), None
        latest["capture"] = started
        maneuver = pending_maneuver
      request = i >= 2*FPS and future is None and tick-started >= .45
      def launch(rgb):
        meta = hist.meta(row, nav)
        if check is not None:
          check.capture(row, meta, rgb)
        return pool.submit(predict, link, meta, rgb)
      if request and not split:
        started = tick
        future = launch(bytes(packet[:2*RGB_BYTES]))
      if latest and (row["frame"]-latest["frame"] >= FPS*2 or time.monotonic()-latest["capture"] >= 2.0):
        latest = None
      turn = row.get("turn") or {}
      current = (turn.get("id"), turn.get("direction"))
      pulse = pulses.update(latest) if lexus and maneuver == current else 0
      effect = None
      if pulse:
        neutral = small.run(packet, commit=False)
        plan = small.run(packet, pulse)
        effect = float(np.linalg.norm(plan-neutral, axis=1).max())
        print(f"Frame {prev}: A2 -> {small.name} {('none','left','right')[pulse]}, peak change {effect:.4f} m")
      else:
        plan = small.run(packet)
      driver_ms = (time.monotonic()-tick)*1000
      reference = None
      if observer:
        observer.run(packet,pulse)
        reference = dict(action=observer.command,stop=row["speed"] < .3 and observer.command[1] < .1)
      control = controls.step(row, small.command) if controls else None
      cancel = bool(controls and stop_file.exists())
      if cancel:
        request = False
      if telemetry and controls and (i % FPS == 0 or pulse or cancel):
        sample = {k:row.get(k) for k in ("frame","speed","rolling","live_status","remaining","offset","fps",
                  "prev_request","signal","stop_distance","red","turn","leg","course","traffic","progress",
                  "nearest","measured_deg","lat","long","limit","lane_events","prev_steer",
                  "gear","actual_gas","actual_brake","signal_id","lead_m","sign_m")}
        sample.update(driver=small.name,driver_ms=round(driver_ms,2),reference=reference,pulse=pulse,effect=effect,action=small.command,control=control,
                      a2_frame=latest["frame"] if latest else None,nav=nav,cancel=cancel,
                      a2_nav=latest["nav"] if latest else None,a2_4s=latest["path"][39] if latest else None,
                      a2_6s=latest["path"][59] if latest else None)
        print(json.dumps(sample),file=telemetry,flush=True)
      send(conn, dict(frame=prev, driver=getattr(small,"name","Cheddar"),reference=reference,small=plan.tolist(), small_ms=round(driver_ms, 1), alp=latest, nav=nav,
                      control=control, cancel=cancel, action=getattr(small,"command",None), pulse=pulse, pulse_effect=effect, want_rgb=split and request))
      if split and request:
        started = tick
        pending_maneuver = current
        future = launch(bytes(read_exact(conn, 2*RGB_BYTES)))


def local_address():
  options = []
  for interface in ("en0", "en1", "en2", "en3", "en4", "en5", "en6", "en7", "en8"):
    value = subprocess.run(["/usr/sbin/ipconfig", "getifaddr", interface], capture_output=True, text=True).stdout.strip()
    if value and value not in options and ipaddress.ip_address(value).is_private and not ipaddress.ip_address(value).is_link_local:
      options.append(value)
  if not options:
    raise RuntimeError("Connect the Mac to the PC's private Wi-Fi or Ethernet network, or use --bind IP.")
  if len(options) == 1:
    return options[0]
  print("Mac addresses", options)
  while True:
    choice = input("Choose address number starting from 1 [1]: ") or "1"
    if choice.isdigit() and 1 <= int(choice) <= len(options):
      return options[int(choice)-1]


def next_cases(queue, changed=None):
  """One local queue per session. Never take commands, paths or code from a peer."""
  if queue is not None:
    print("Local test queue:", queue, flush=True)
    print("Enter case numbers here or wait for a local queue request.", flush=True)
    while not select.select([sys.stdin], [], [], .35)[0]:
      if changed and changed():
        return "update", True
      if not queue.is_file() or queue.is_symlink():
        continue
      inbox = queue.with_suffix(".processing")
      queue.rename(inbox)
      try:
        if inbox.stat().st_size > 512:
          raise ValueError
        job = json.loads(inbox.read_text())
        if not isinstance(job,dict) or type(job.get("light")) is not bool:
          raise ValueError
        cases = job.get("cases")
        if not isinstance(cases,list) or not 1 <= len(cases) <= 20 or not all(type(c) is int and 1 <= c <= 15 for c in cases):
          raise ValueError
        return cases, job["light"]
      except ValueError:
        print("Rejected invalid queue file")
      finally:
        inbox.rename(queue.with_name(queue.stem + "-" + str(time.monotonic_ns()) + ".used"))
  selection = input("Cases in order (e.g. 2 3 6): ").strip().lower()
  if selection == "q":
    return [], True
  choices = selection.replace(",", " ").split() or list("1234567")
  if not 1 <= len(choices) <= 20 or not all(c in {str(i) for i in range(1,16)} for c in choices):
    print("Choose up to 20 cases using numbers 1 to 15.")
    return None, True
  return [int(c) for c in choices], input("Camera resolution [Enter] light or [F] full: ").strip().lower() != "f"


def orchestrate(conn, small, link, directory, report, queue=None, run_all=False, changed=None):
  print("Mac control ready. Q in the Windows viewer cancels the queue. Ctrl+C ends the connection.")
  while True:
    print("1 Straight   2 Left   3 Right   4 Left + traffic   5 Right + traffic")
    print("6 Roundabout   7 Roundabout + traffic   8 Rolling diagnostic   Enter runs 1-7   Q ends")
    print("Rolling: 8 Straight  9 Left  10 Right  |  Red signal: 11 Straight  12 Left  13 Right")
    if changed:
      print("14 Cheddar  15 Springbock + Cheddar comparison (select alone). Q in the Windows viewer stops the session.")
    choices, light = (list(range(1,8)), True) if run_all else next_cases(queue, changed)
    run_all = False
    if choices is None:
      continue
    if choices == "update":
      send(conn, {"update":True})
      return
    if not choices:
      send(conn, {"done": True})
      return
    continuous = choices in ([14],[15])
    if continuous and not changed:
      print("Use Auto Lexus and CARLA Connect for continuous driving.")
      continue
    if any(c >= 14 for c in choices) and not continuous:
      print("Select 14 or 15 alone.")
      continue
    stop_file = directory/"stop-drive"
    if continuous and stop_file.exists():
      stop_file.unlink()
      print("Pending stop acknowledged.")
      continue
    driver = small
    if choices == [15]:
      try:
        driver = Springbock(directory)
      except (OSError,ValueError,RuntimeError) as exc:
        print("Cannot start Springbock:",exc,flush=True)
        continue
    runs = itertools.repeat(choices[0]) if continuous else choices
    for index, choice in enumerate(runs):
      if continuous and stop_file.exists():
        stop_file.unlink()
        break
      if changed and changed():
        print("New signed release. Ending the queue before updating.")
        send(conn, {"update":True})
        return
      print(f"Continuous drive, leg {index+1}" if continuous else f"Running {index+1}/{len(choices)} | case {choice}", flush=True)
      small.reset()
      if driver is not small:
        driver.reset()
      link.ping("A2", reset=True)
      send(conn, {"case": int(choice), "light": light, "leg": index})
      check = None if continuous else TurnCheck()
      with (directory/time.strftime(f"case-{choice}-%Y%m%d-%H%M%S.jsonl")).open("a") as telemetry:
        end = stream(conn, driver, link, split=True, check=check, lexus=True, telemetry=telemetry,
                     observer=small if driver is not small else None,
                     stop_file=stop_file if continuous else None)
      if not end or end.get("case") != int(choice):
        raise ValueError("Missing or mismatched case result")
      print(json.dumps(end), file=report, flush=True)
      print(f"{end['scenario']} | {end['outcome']} | {end['pulses']} {driver.name} pulses | "
            f"{end['max_offset_m']:.2f} m max offset | {end['limit_frames']} frames outside limits")
      if end.get("driver") == "Cheddar":
        print(f"Cheddar {end['cheddar_frames']} control frames | A2 {end['a2_predictions']} plans | "
              f"travel {end['distance_driven']:.1f} m | max target {end['peak_target']:.2f} m/s | max gas {end['peak_throttle']:.0%}")
      if end.get("rolling_start"):
        print("Rolling setup",end.get("setup_m"),"m | handoff",end.get("handoff_speed"),"m/s | 5 seconds",end.get("speed_5s"),"m/s")
        if "signal" in end:
          print("Light outcome",end["signal"])
      if end.get("reason"):
        print(end["reason"])
      if end["outcome"] == "ABORTED":
        if continuous:
          stop_file.unlink(missing_ok=True)
        break
      if continuous and end["outcome"] == "UNAVAILABLE":
        time.sleep(2.)
      if check and check.samples:
        check.report(link, directory)


def listen(host, binary, run_all=False):
  address = ipaddress.ip_address(host)
  if not address.is_private or address.is_unspecified or address.version != 4:
    raise ValueError("Choose a private IPv4 address")
  code = secrets.token_hex(4)
  with socket.socket() as server, bridge(binary) as link:
    small = Small()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, PORT))
    server.listen(1)
    server.settimeout(600)
    print(f"On Windows open Lexus Tests.cmd for Mac control, or FrogPilot CARLA.exe for guided mode. Enter    {host}/{code}    (valid for 10 minutes)", flush=True)
    conn, addr = server.accept()
    server.close()
    with conn:
      conn.settimeout(45)
      conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      hello = receive(conn)
      if not secrets.compare_digest(str(hello.get("code", "")), code):
        raise ValueError("Invalid pairing code. Restart the Mac launcher.")
      split = hello.get("split") is True
      lexus = hello.get("lexus") == 1 and split
      if lexus and hello.get("cheddar_driver") is not True:
        send(conn, {"ready": False})
        raise ValueError("Old A2-steering client. Install the Cheddar Windows update first.")
      send(conn, {"ready": True, "split": split, "lexus": int(lexus), "cheddar_driver": lexus})
      print(f"Streaming to {addr[0]}. Press Q in the Windows viewer to finish.", flush=True)
      if lexus:
        conn.settimeout(180)
        report = binary.parent / time.strftime("lexus-%Y%m%d-%H%M%S.jsonl")
        print("Saving CARLA case results to", report)
        with report.open("x") as file:
          orchestrate(conn, small, link, binary.parent, file, report.with_suffix(".next.json"), run_all)
        return
      check = TurnCheck()
      stream(conn, small, link, split=split, check=check)
    check.report(link, binary.parent)


def replay(path, binary):
  with zipfile.ZipFile(path) as clip:
    manifest = json.loads(clip.read("drive.json"))
    rows = manifest["rows"]
    if manifest["version"] != 2 or manifest["fps"] != FPS or not 140 <= len(rows) <= 3600:
      raise ValueError("Use the current portable viewer to record a drive.")
    samples = {}
    hist, small = History(), Small()
    times = np.arange(1, 31) / 10
    for i, row in enumerate(rows[:-60]):
      hist.update(row)
      images = [cv2.imdecode(np.frombuffer(clip.read(f"{name}/{i}.jpg"), np.uint8), cv2.IMREAD_COLOR) for name in ("wide", "road")]
      packet = pack_views(*images)
      plan = small.run(packet)
      if i >= 2 * FPS and i % FPS == 0:
        truth = np.array([local_xy(row, r["x"], r["y"]) for r in rows[i+2:i+61:2]])
        small_path = np.stack([np.interp(times, T_IDXS, col) for col in plan.T], axis=1)
        samples[i] = (truth, hist.meta(row, instruction(row)), packet[:2*RGB_BYTES], small_path)
  results = []
  with bridge(binary) as link:
    for enabled in (False, True):
      link.ping("A2", reset=True)
      for i, (truth, meta, packet, small_path) in samples.items():
        pred = predict(link, meta if enabled else dict(meta, nav_text="Follow lane"), packet)
        def ade(points):
          return round(float(np.linalg.norm(truth - np.array(points)[:30], axis=1).mean()), 3)
        results.append(dict(seconds=i/FPS, prompts=enabled, nav=pred["nav"], small_ade_m=ade(small_path),
                            alp_ade_m=ade(pred["path"]), alp_ms=pred["ms"]))
  output = path.with_suffix(".comparison.csv")
  with output.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
  print("Scored", len(samples), "timestamps with and without prompts. Turn samples:",
        sum(r["nav"] != "Follow lane" for r in results), output)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("binary", type=Path)
  parser.add_argument("--bind")
  parser.add_argument("--paired-pc")
  parser.add_argument("--suite", action="store_true", help="Queue all seven light-camera cases when Lexus Tests pairs")
  parser.add_argument("--replay", type=Path)
  args = parser.parse_args()
  if args.paired_pc:
    from tools.jetlink_macos.carla_auto import serve
    serve(args.bind or local_address(),args.paired_pc,args.binary.resolve(),args.suite)
  elif args.replay:
    replay(args.replay, args.binary.resolve())
  else:
    listen(args.bind or local_address(), args.binary.resolve(), args.suite)
