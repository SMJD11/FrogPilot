"""CARLA only. ES 350 command envelope on a surrogate, without route following."""
import math
import numpy as np

from frames import FPS, local_xy
from pilot import SMALL_TIMES, Controller, SimPilot, clamp, model_target

# Repository profile ES350Limits and LEXUS_ES_TSS2. These are controller
# assumptions, not a measured steering rack, torque model or brake calibration.
BASE, RATIO, MASS = 2.8702, 16., 3677*.45359237
ANGLE, RATE, LAT = 220., 76., 1.55


def steering(aim, speed, previous, curvature=None):
  """Use the Cheddar action when available. Legacy sessions use its path."""
  if curvature is None:
    x, y = aim
    curvature = 2*y / ((x + BASE/2)**2 + y*y)
  raw = RATIO*math.degrees(math.atan(BASE*curvature))
  cap = min(ANGLE, RATIO*math.degrees(math.atan(BASE*LAT/max(.1, speed**2))))
  limited = clamp(raw, -cap, cap)
  wheel = previous + clamp(limited-previous, -RATE/FPS, RATE/FPS)
  return raw, wheel, cap, curvature


class ESController(Controller):
  def __init__(self):
    super().__init__()
    self.lock = None
    self.driver = "CHEDDAR"
    self.wheel = 0.
    self.stalled = 0
    self.clear_hold = self.green_hold = 0
    self.engaged = False
    self.startup_late = 0
    self.effort = 0.
    self.accel = 0.
    self.setup_done = False

  def stop(self, reason, terminal=False):
    cmd = super().stop(reason, terminal)
    self.effort = 0.
    self.accel = 0.
    # Do not snap steering back to zero during a safety stop.
    self.wheel += clamp(-self.wheel, -RATE/FPS, RATE/FPS)
    if self.lock:
      cmd["steer"] = self.wheel / (RATIO*self.lock)
    cmd.update(wheel_deg=self.wheel, source="STOP")
    return cmd

  def step(self, row, route, history, result, now):
    del route  # A route preview is never read by this controller.
    if self.fault:
      return self.stop(self.fault)
    if not self.lock or not all(math.isfinite(row[k]) for k in ("speed","offset","remaining","yaw","x","y")):
      return self.stop("INVALID STATE", True)
    if row["offset"] > 3.:
      return self.stop("OFF ROUTE", True)
    if result.get("frame") != row["frame"]:
      return self.stop("FRAME MISMATCH", True)
    if not 0 <= now-history[row["frame"]][1] < .5:
      if not self.engaged and row["speed"] < .05 and self.startup_late < 8:
        self.startup_late += 1
        return self.stop("LATE / PARKED")
      return self.stop("LATE FRAME", True)
    if row.get("violation"):
      return self.stop(row["violation"], True)
    if row.get("danger"):
      return self.stop("TRAFFIC GUARD", True)
    if row["remaining"] <= 1.6:
      self.finished = row["speed"] < .15
      return self.stop("ARRIVED" if self.finished else "STOPPING")
    if row.get("continuous"):
      # A missed full green or prolonged immobility away from a signal is
      # a failed drive. Never add propulsion to escape a stopped state.
      phase = row.get("signal") if row.get("stop_distance",0.) <= 14 else None
      if row["speed"] >= .15:
        self.clear_hold = self.green_hold = 0
      elif phase == "green":
        self.green_hold += 1
        self.clear_hold = 0
      elif row.get("red") or phase in ("yellow","red"):
        if self.green_hold >= 3*FPS:
          return self.stop("MISSED GREEN",True)
        self.green_hold = self.clear_hold = 0
      else:
        self.green_hold = 0
        self.clear_hold += 1
        if self.clear_hold >= 45*FPS:
          return self.stop("NO PROGRESS",True)
    if row.get("red"):
      return self.stop("TRAFFIC LIGHT")
    if result.get("roll_setup") and not self.setup_done:
      if row["offset"] > 1. or row["speed"] > 5.1 or row.get("stop_distance",100.) < 18.:
        return self.stop("SETUP BLOCKED",True)
      # This stage is clearly labelled and excluded from all Cheddar mileage.
      # The only input is longitudinal speed error, no steering or path following.
      # With first engaged the simulated powertrain adds engine braking.
      # Only compensate during the labelled two-second initialization.
      in_drive = row.get("continuous") and row.get("gear") == 1
      trim = .10 if in_drive else .025
      gas = clamp(trim + .04*(3.-row["speed"]) - .018*row.get("long",0.),0.,.13 if in_drive else .06)
      return dict(status="ROLL SETUP",source="SETUP",steer=0.,wheel_deg=0.,throttle=gas,
                  brake=0.,target=3.,aim=None)
    if row.get("rolling") and not self.setup_done and not 2.0 <= row["speed"] <= 4.:
      return self.stop("SETUP SPEED",True)
    self.setup_done = True
    # A2 only conditions Cheddar on the Mac. No A2 trajectory, waiting gate
    # or map target is used in the actuator loop.
    speed = row["speed"]
    look = clamp(3.5+.6*speed, 3.5, 8.)
    try:
      aim, small_speed = model_target(result["small"], SMALL_TIMES, 0., look)
    except (ValueError, KeyError, TypeError):
      return self.stop("BAD "+self.driver, True)
    if result.get("warming"):
      return self.stop("WARMING CHEDDAR")
    self.stalled = self.stalled+1 if speed < .15 else 0
    if self.stalled >= 10*FPS and not row.get("continuous"):
      return self.stop("STALLED", True)
    action = result.get("action")
    if result.get("require_action") or action is not None:
      if (not isinstance(action,list) or len(action)!=2 or
          not all(type(x) in (float,int) and math.isfinite(x) for x in action)):
        return self.stop("INVALID ACTION", True)
      # Same action layout and low-speed stop gate as tinygrad_modeld.
      lateral, requested = action
      hold = speed < .3 and requested < .1
    else:
      hold = aim[0] < .35 or small_speed <= .1
    fp = result.get("control")
    if row.get("continuous"):
      if (not isinstance(fp,dict) or type(fp.get("stop")) is not bool or
          not all(type(fp.get(k)) in (float,int) and math.isfinite(fp[k]) for k in ("accel","curvature","wheel"))):
        return self.stop("INVALID CONTROL",True)
      hold = fp["stop"]
    else:
      fp = None
    if hold:
      cmd = self.stop(self.driver+" HOLD")
      cmd["cheddar_speed"] = small_speed
      return cmd
    if action is not None:
      curvature = lateral/max(2.5,speed)**2 if speed > .3 else 0.
      if fp:
        curvature = fp["curvature"]
      raw, wheel, cap, curvature = steering(aim, speed, self.wheel, curvature)
      if fp:
        raw = fp["wheel"]
        wheel = self.wheel + clamp(clamp(raw,-cap,cap)-self.wheel,-RATE/FPS,RATE/FPS)
    else:
      raw, wheel, cap, curvature = steering(aim, speed, self.wheel)
    if abs(wheel) > cap+1e-6:
      return self.stop("LIMIT CONFLICT", True)
    # No minimum target or launch override in a standing-start test.
    posted = row.get("limit") or 8.
    ceiling = min(posted if fp else min(8.,posted),
                 math.sqrt((LAT if fp else 1.05)/max(.00001, abs(curvature))),
                 math.sqrt(3.*max(0., row["remaining"]-1.)))
    if action is not None:
      if fp:
        self.accel = clamp(fp["accel"],-3.5,1.15)
      else:
        self.accel += (clamp(requested,-3.5,1.15)-self.accel)/(1+.3*FPS)
      accel = min(self.accel, clamp(.9*(ceiling-speed),-3.5,1.15))
      target = clamp(speed+accel,0.,ceiling)
    else:
      target = min(small_speed,ceiling)
      accel = clamp(.9*(target-speed), -3.5, 1.15)
    self.wheel = wheel
    self.steer = wheel/(RATIO*self.lock)
    self.engaged = True
    # CARLA's surrogate can coast in gear zero during the rolling setup.
    # Never wind up the acceleration controller with a disconnected drivetrain.
    if fp and row.get("gear",1) <= 0:
      self.effort = 0.
    elif fp and accel > .05:
      # Track positive acceleration through the surrogate drivetrain. Drop
      # the integral immediately on deceleration, hold or guard intervention.
      error = accel - clamp(row.get("long",0.),-1.,2.)
      self.effort = clamp(self.effort + .055*error/FPS, 0., .12)
    elif accel > .05 and speed < 1.:
      self.effort = clamp(self.effort + .20*(accel-row.get("long",0.))/FPS, 0., .18)
    else:
      self.effort = 0.
    gas = clamp(accel*(.045 if fp else .17) + (.035 if target > .2 and accel >= 0 else 0) + self.effort,0.,.38)
    if fp:
      gas = min(gas, row.get("actual_gas",0.) + .2/FPS)
    return dict(steer=self.steer, source=self.driver, raw_deg=raw, wheel_deg=wheel, cap_deg=cap,
                accel_request=accel, target=target, aim=None if action is not None else aim.tolist(), status=self.driver,
                cheddar_speed=small_speed,
                throttle=gas,
                brake=clamp(-accel*.13, 0., .5) if accel <= 0. else 0.)


class ESPilot(SimPilot):
  def __init__(self):
    super().__init__()
    self.controller = ESController()
    self.traffic = []
    self.last = None
    self.over_limit = 0
    self.lane_events = 0

  def bind(self, carla, world, car, route, cleanup):
    super().bind(carla, world, car, route, cleanup)
    physics = car.get_physics_control()
    mass = MASS + (136. if getattr(self,"continuous",False) else 0.)
    physics.mass = mass
    physics.steering_curve = [carla.Vector2D(0., 1.), carla.Vector2D(100., 1.)]
    car.apply_physics_control(physics)
    # Flush the asynchronous physics update before checking the actor.
    world.tick(20.)
    current = car.get_physics_control()
    locks = [float(w.max_steer_angle) for w in current.wheels[:2]]
    if len(locks) != 2 or not all(15 <= x <= 90 for x in locks) or abs(current.mass-mass) > 2:
      raise ValueError(f"Surrogate physics mismatch: mass {current.mass}, front locks {locks}")
    if not current.steering_curve or any(abs(p.y-1.) > .01 for p in current.steering_curve):
      raise ValueError("Surrogate steering curve unavailable")
    self.controller.lock = max(locks)
    self.front = (carla.VehicleWheelLocation.FL_Wheel, carla.VehicleWheelLocation.FR_Wheel)
    print(f"ES 350 profile | {car.type_id} surrogate | {current.mass:.0f} kg | front lock {locks}")
    sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.lane_invasion"),
                               carla.Transform(), attach_to=car)
    cleanup.callback(sensor.destroy)
    sensor.listen(lambda event: setattr(self, "lane_events", self.lane_events+1))
    cleanup.callback(sensor.stop)

  def observe(self, row):
    super().observe(row)
    self.preview = []  # No blue steering guide in this mode.
    row["lane_events"] = self.lane_events
    angles = [self.car.get_wheel_steer_angle(w) for w in self.front]
    row["measured_deg"] = sum(angles)*RATIO/2
    row["measured_rate"] = 0.
    if not all(math.isfinite(a) for a in angles):
      raise ValueError("Non-finite measured wheel angle")
    row["lat"] = row["long"] = 0.
    if self.last is not None:
      dyaw = (row["yaw"]-self.last["yaw"]+180)%360-180
      row["lat"] = row["speed"]*math.radians(dyaw)*FPS
      row["long"] = (row["speed"]-self.last["speed"])*FPS
      row["measured_rate"] = (row["measured_deg"]-self.last["measured_deg"])*FPS
      exceeded = outside_profile(row)
      self.over_limit = self.over_limit+1 if exceeded else 0
      if self.over_limit >= 5:
        row["violation"] = "MEASURED LIMIT"
    self.last = row
    # Independent simulation-only stop guard. Actor locations cannot steer.
    row["lead_m"] = row["nearest"] = None
    for actor in self.traffic:
      pos = actor.get_location()
      if abs(pos.z-row["z"]) > 2.5:
        continue
      x, y = local_xy(row, pos.x, pos.y)
      dist = math.hypot(x,y)
      row["nearest"] = min(row["nearest"] or math.inf, dist)
      if x > 0 and abs(y) < 2.2:
        row["lead_m"] = min(x,row["lead_m"] or math.inf)
      if 0 < x < 5.5 + .55*row["speed"] + row["speed"]**2/7 and abs(y) < 2.2:
        row["danger"] = True


def outside_profile(row):
  return (abs(row["lat"]) > LAT or not -3.5 <= row["long"] <= 1.15 or
          abs(row["measured_deg"]) > ANGLE+.1 or abs(row["measured_rate"]) > RATE+.1)


class Score:
  """Never award completion just for reaching the last waypoint."""
  def __init__(self, args, pilot):
    self.pilot, self.args = pilot, args
    self.result = dict(case_end=True, scenario=args.turn, traffic_requested=args.traffic, outcome="TIMEOUT",
                       frames=0, a2_frames=0, pulses=0, guards=0, stops=0, limit_frames=0,
                       lane_events=0, max_offset_m=0., peak_lat=0., peak_accel=0., peak_braking=0.,
                       nearest_car_m=None, peak_wheel_deg=0., min_body_margin_m=None,
                       peak_measured_deg=0., peak_measured_rate=0., saturation_frames=0,
                       driver="Cheddar", cheddar_frames=0, peak_speed=0., peak_target=0.,
                       peak_throttle=0., a2_predictions=0, peak_cheddar_speed=0., late_parked=0,
                       distance_driven=0., hold_frames=0, peak_action_mps2=None, action_frames=0)
    self.driver = getattr(args,"driver","Cheddar").upper()
    self.result["driver"] = getattr(args,"driver","Cheddar")
    self.prev_status = None
    self.turn_yaw = {}
    self.exits = []
    self.last_pulse = self.last_a2 = None
    self.signal_id = None
    self.green_frame = None
    self.red_count = 0
    self.green_requested = False
    self.result.update(setup_m=0., setup_frames=0, handoff_speed=None, speed_5s=None, throttle_frames=0)
    if getattr(args,"signal",False) or getattr(args,"continuous",False):
      self.result["signal"] = dict(red_stop=False, green_seen=False, resumed=False, guard=False)

  def record(self, row, result, cmd, town):
    d = self.result
    d.update(town=town, traffic=len(self.pilot.traffic), remaining_m=row["remaining"], lane_events=row["lane_events"])
    d["frames"] += 1
    if cmd["source"] == "SETUP":
      d["setup_m"] += row["speed"]/FPS
      d["setup_frames"] += 1
      d["setup_speed"] = row["speed"]
    if cmd["source"] == "SETUP" or (row.get("rolling") and not self.pilot.controller.setup_done):
      self.prev_status = cmd["status"]
      if self.pilot.controller.fault:
        d["outcome"] = "SETUP / " + cmd["status"]
      return
    if d["handoff_speed"] is None and row.get("rolling") and self.pilot.controller.setup_done:
      d["handoff_speed"] = row["speed"]
    if d["frames"]-d["setup_frames"] == 5*FPS+1:
      d["speed_5s"] = row["speed"]
    d["throttle_frames"] += int(cmd["throttle"]>0 and cmd["source"]==self.driver)
    if "signal" in d:
      signal = d["signal"]
      state = row.get("signal")
      if row.get("signal_id") is not None and self.signal_id != row["signal_id"]:
        self.signal_id = row["signal_id"]
        if "id" in signal:
          d.setdefault("past_signals", []).append(signal)
          d["past_signals"] = d["past_signals"][-16:]
          d["signal"] = signal = dict(red_stop=False,green_seen=False,resumed=False,guard=False)
        signal.update(id=self.signal_id)
        self.red_count = 0
        self.green_frame = None
        self.green_requested = False
      signal["guard"] |= cmd["status"] == "TRAFFIC LIGHT"
      stopped = state == "red" and -.5 <= row.get("stop_distance",math.inf) <= 14 and row["speed"] < .15
      self.red_count = self.red_count+1 if stopped else 0
      if self.red_count >= FPS//2:
        signal["red_stop"] = True
      if signal["red_stop"] and state == "green":
        if self.green_frame is None:
          self.green_frame = row["frame"]
          signal["green_seen"] = True
        if self.green_requested and row["speed"] > .5 and not signal["resumed"]:
          signal.update(resumed=True,restart_seconds=(row["frame"]-self.green_frame)/FPS)
        self.green_requested |= cmd["throttle"]>0 and cmd["source"]==self.driver
      elif state != "green":
        self.green_requested = False
        self.green_frame = None
    if result.get("reference") and row["speed"] < .3:
      ref = result["reference"]
      observed = "blocked" if row.get("red") or row.get("danger") else "unguarded"
      key = f"{observed}_spring_{int(result['control']['stop'])}_cheddar_{int(ref['stop'])}"
      counts = d.setdefault("hold_comparison",{})
      counts[key] = counts.get(key,0)+1
    if result.get("action") and cmd["status"] in (self.driver, self.driver+" HOLD"):
      d["action_frames"] += 1
      a = result["action"][1]
      d["peak_action_mps2"] = a if d["peak_action_mps2"] is None else max(a,d["peak_action_mps2"])
    d["cheddar_frames"] += int(cmd["source"] == self.driver)
    d["peak_speed"] = max(d["peak_speed"], row["speed"])
    d["distance_driven"] += row["speed"]/FPS
    d["peak_target"] = max(d["peak_target"], cmd["target"])
    d["peak_throttle"] = max(d["peak_throttle"], cmd["throttle"])
    if result.get("alp") and self.last_a2 != result["alp"]["frame"]:
      self.last_a2 = result["alp"]["frame"]
      d["a2_predictions"] += 1
    d["peak_cheddar_speed"] = max(d["peak_cheddar_speed"], cmd.get("cheddar_speed",0.))
    d["late_parked"] += int(cmd["status"] == "LATE / PARKED")
    d["hold_frames"] += int(cmd["status"] == self.driver+" HOLD")
    d["a2_frames"] += int(bool(result.get("alp")))
    if result.get("pulse"):
      d["pulses"] += 1
      self.last_pulse = (row["frame"], ("","LEFT","RIGHT")[result["pulse"]], result["pulse_effect"])
    if self.last_pulse and row["frame"]-self.last_pulse[0] < 3*FPS:
      cmd["cue"] = f"{self.last_pulse[1]}  change {self.last_pulse[2]:.4f} m"
    if cmd["status"] != self.prev_status:
      if cmd["status"] == "TRAFFIC LIGHT":
        d["guards"] += 1
      if cmd["status"] == self.driver+" HOLD":
        d["stops"] += 1
      self.prev_status = cmd["status"]
    if row["nearest"] is not None:
      d["nearest_car_m"] = min(d["nearest_car_m"] or math.inf, row["nearest"])
    d["max_offset_m"] = max(d["max_offset_m"], row["offset"])
    d["peak_wheel_deg"] = max(d["peak_wheel_deg"], abs(cmd["wheel_deg"]))
    d["peak_lat"] = max(d["peak_lat"], abs(row["lat"]))
    d["peak_accel"] = max(d["peak_accel"], row["long"])
    d["peak_braking"] = max(d["peak_braking"], -row["long"])
    d["limit_frames"] += int(outside_profile(row))
    d["peak_measured_deg"] = max(d["peak_measured_deg"], abs(row["measured_deg"]))
    d["peak_measured_rate"] = max(d["peak_measured_rate"], abs(row["measured_rate"]))
    d["saturation_frames"] += int(abs(cmd.get("raw_deg",cmd["wheel_deg"])-cmd["wheel_deg"]) > .1)
    route = self.pilot.route
    margin = (route.widths[route.index]-1.865)/2-row["offset"]
    d["min_body_margin_m"] = min(margin, d["min_body_margin_m"]) if d["min_body_margin_m"] is not None else margin
    for t in route.turns:
      turn_id = route.base+t.start
      if route.progress >= route.s[t.start] and turn_id not in self.turn_yaw:
        self.turn_yaw[turn_id] = row["yaw"]
      if route.progress >= route.s[t.end] and turn_id not in self.exits:
        change = (row["yaw"]-self.turn_yaw[turn_id]+180)%360-180
        self.exits.append(turn_id)
        error = abs((row["yaw"]-route.headings[t.end]+180)%360-180)
        d.setdefault("exits", []).append(dict(direction=t.direction, yaw_change=change, error_deg=error))
    if row.get("continuous"):
      d["junction_exits"] = len(self.exits)
      if len(d.get("exits",[])) > 24:
        d["exits"].pop(0)
      if self.pilot.controller.finished:
        d["outcome"] = "ROAD END"
        return
    if self.pilot.controller.fault:
      d["outcome"] = cmd["status"]
    elif self.pilot.controller.finished:
      complete = len(self.exits) == len(route.turns) and all(
        e["error_deg"] <= 25 and (e["direction"] == "roundabout" or
        e["yaw_change"]*(1 if e["direction"] == "right" else -1) > 20) for e in d.get("exits", []))
      if not complete or not d["cheddar_frames"]:
        d["outcome"] = "MISSED MANEUVER"
      elif "signal" in d and not d["signal"]["resumed"]:
        d["outcome"] = "INCOMPLETE SIGNAL TEST"
      elif not d["a2_predictions"] or (route.turns and not d["pulses"]):
        d["outcome"] = "ARRIVED / NO A2 CUE"
      elif self.args.traffic and (d["nearest_car_m"] is None or d["nearest_car_m"] > 25):
        d["outcome"] = "NO TRAFFIC ENCOUNTER"
      elif d["guards"] or d["stops"] or d["lane_events"] or d["limit_frames"] or d["min_body_margin_m"] < 0:
        d["outcome"] = "ARRIVED / REVIEW"
      else:
        d["outcome"] = "ARRIVED"
