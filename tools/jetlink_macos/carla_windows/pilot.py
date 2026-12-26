"""Closed-loop simulator controller. The sole actuator is a locally spawned CARLA actor."""
import math
import time
import numpy as np

from frames import FPS, relative_path

SMALL_TIMES = 10 * (np.arange(33) / 32.)**2
ALP_TIMES = np.arange(1, 65) * .1


def clamp(x, low, high):
  return min(high, max(low, x))


def along(points, distance):
  points = np.asarray(points, dtype=float)
  axis = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
  return np.array([np.interp(distance, axis, col) for col in points.T])


def fresh_path(row, history, alp, now):
  if not alp or alp["frame"] not in history:
    return None
  origin, stamp = history[alp["frame"]]
  if not 0 <= now-stamp < 2 or not 0 <= row["frame"]-alp["frame"] < 2*FPS:
    return None
  def maneuver(r):
    t = r.get("turn") or {}
    return t.get("id"), t.get("direction")
  if maneuver(origin) != maneuver(row):
    return None
  return relative_path(origin, row, alp["path"])


def model_target(path, times, elapsed, lookahead):
  points = np.asarray(path, dtype=float)
  if points.shape != (len(times), 2) or not np.isfinite(points).all():
    raise ValueError("Invalid model trajectory")
  # Compare predictions at equal distance. Remove the elapsed portion of the slow plan.
  future = points[times > elapsed]
  xy = np.vstack(([0., 0.], future))
  speed = np.linalg.norm(np.diff(future, axis=0), axis=1) / np.diff(times[times > elapsed])
  if not np.isfinite(speed).all() or np.max(speed) > 65:
    raise ValueError("Implausible model trajectory")
  target_speed = float(np.median(speed[(times[times > elapsed][1:] - elapsed) <= 2.0]))
  return along(xy, lookahead), target_speed


class Controller:
  def __init__(self):
    self.steer = 0.
    self.finished = False
    self.fault = None

  def stop(self, reason, terminal=False):
    self.steer = 0.
    if terminal:
      self.fault = reason
    return dict(steer=0., throttle=0., brake=1., status=reason, target=0., aim=None)

  def step(self, row, route, history, result, now):
    if self.fault:
      return self.stop(self.fault)
    if row["offset"] > 4:
      return self.stop("OFF ROUTE", True)
    if row["remaining"] <= 1.6:
      self.finished = row["speed"] < .15
      return self.stop("ARRIVED" if self.finished else "STOPPING")
    if row.get("red"):
      return self.stop("TRAFFIC LIGHT")
    if result["frame"] != row["frame"] or not 0 <= now-history[row["frame"]][1] < 1.:
      return self.stop("LATE FRAME")
    alp = result.get("alp")
    path = fresh_path(row, history, alp, now)
    if path is None:
      return self.stop("WAITING FOR A2")
    speed = row["speed"]
    turn = row.get("turn")
    near = turn and turn["distance_m"] < 18
    weight = .72 if near else .32
    look = clamp(4. + .55*speed, 4., 9.)
    age = (row["frame"]-alp["frame"]) / FPS
    try:
      small_xy, small_speed = model_target(result["small"], SMALL_TIMES, 0., look)
      alp_xy, alp_speed = model_target(path, ALP_TIMES, age, look)
    except ValueError:
      return self.stop("BAD PREDICTION")
    # The route defines the desired branch and a lane corridor. The two
    # predicted paths choose the pursuit point within that corridor.
    anchor = along(route, look)
    if anchor[0] < .4:
      return self.stop("ROUTE BEHIND", True)
    normal = np.array([-anchor[1], anchor[0]]) / max(.01, np.linalg.norm(anchor))
    # Both comparisons use the actual previous steering state and the same
    # route, speed caps and rate limiter. Only the mixed command is applied.
    def evaluate(w):
      proposal = (1-w)*small_xy + w*alp_xy
      predicted = small_speed*(1-w)+alp_speed*w
      return self._pursuit(row, anchor, normal, proposal, predicted, near)

    cmd = evaluate(weight)
    no_alp, no_small = evaluate(0.), evaluate(1.)
    cmd["comparison"] = dict(a2_weight=weight, a2_frame=alp["frame"], a2_prompt=alp.get("nav", ""),
                             a2_age_s=now-history[alp["frame"]][1], lookahead_m=look,
                             cheddar_right_m=small_xy[1], a2_right_m=alp_xy[1], route_right_m=anchor[1],
                             steer_no_a2=no_alp["steer"], steer_no_cheddar=no_small["steer"],
                             a2_delta=cmd["steer"]-no_alp["steer"], cheddar_delta=cmd["steer"]-no_small["steer"],
                             target_no_a2_mps=no_alp["target"], target_no_cheddar_mps=no_small["target"])
    self.steer = cmd["steer"]
    return cmd

  def _pursuit(self, row, anchor, normal, proposal, predicted, near):
    speed, turn = row["speed"], row.get("turn")
    delta = float((proposal-anchor) @ normal)
    span = .55 if near else .85
    aim = anchor + normal * (span*math.tanh(delta/span))
    # Pure pursuit referenced to the rear axle of the simulated Model 3.
    curvature = 2*aim[1] / ((aim[0]+1.4)**2 + aim[1]**2)
    desired = math.atan(2.88*curvature)/math.radians(60)
    steer = clamp(self.steer+clamp(desired-self.steer, -.09, .09), -.88, .88)
    cruise = min(9., row.get("limit") or 9., math.sqrt(2.3 / max(.005, abs(curvature))))
    if turn:
      cruise = min(cruise, math.sqrt(4.2**2 + 3*max(0., turn["distance_m"]-5)))
    # Blend both predicted speeds with a low-speed launch bias. A stationary
    # initial prediction should not keep the simulated car parked indefinitely.
    goal = min(cruise, .73*predicted+.27*cruise, math.sqrt(3.0*max(0., row["remaining"]-1.)))
    error = goal-speed
    return dict(steer=steer, throttle=clamp(.07+.21*error, 0., .48) if error > -.15 else 0.,
                brake=clamp(-.16*error, 0., 1.) if error <= -.15 else 0., status="TURN" if near else "DRIVE",
                target=goal, aim=aim.tolist())


class SimPilot:
  def __init__(self):
    self.controller = Controller()
    self.collision = False
    self.preview = []

  def bind(self, carla, world, car, route, cleanup):
    self.car = car
    self.route = route
    self.control = carla.VehicleControl
    cleanup.callback(self.brake)
    self.brake()
    sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=car)
    cleanup.callback(sensor.destroy)
    sensor.listen(lambda event: setattr(self, "collision", True))
    cleanup.callback(sensor.stop)

  def brake(self):
    self.car.apply_control(self.control(brake=1.))

  def observe(self, row):
    self.preview = self.route.update(row)
    row["red"] = bool(self.car.is_at_traffic_light() and
                      str(self.car.get_traffic_light_state()).split(".")[-1].lower() in ("red", "yellow"))
    row["limit"] = max(0., self.car.get_speed_limit()/3.6)

  def apply(self, row, history, result):
    cmd = (self.controller.stop("COLLISION", True) if self.collision else
           self.controller.step(row, self.preview, history, result, time.monotonic()))
    control = self.control(steer=float(cmd["steer"]), throttle=float(cmd["throttle"]), brake=float(cmd["brake"]))
    if row.get("continuous") and row.get("gear") == 0 and cmd["throttle"] > 0. and cmd["brake"] == 0.:
      # Engage first with no pedal. Restore automatic shifting once engaged.
      control.manual_gear_shift = True
      control.gear = 1
      control.throttle = cmd["throttle"] = 0.
    self.car.apply_control(control)
    return cmd
