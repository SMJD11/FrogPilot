"""Record one CARLA drive for offline Jetlink shadow replay."""
import argparse
import contextlib
import datetime
import json
import itertools
import math
import random
import queue
import zipfile
from pathlib import Path

import cv2
import numpy as np
from frames import WIDTH, HEIGHT, CAMERAS, FPS



def frame_at(inbox, expected):
  while True:
    image = inbox.get(timeout=15)
    if image.frame == expected:
      return image
    if image.frame > expected:
      raise RuntimeError(f"Missed frame {expected}, got {image.frame}. Retry with lower graphics settings.")


def next_turn(actions, current):
  for option, waypoint in actions:
    if waypoint is not None and option in ("Left", "Right"):
      loc = waypoint.transform.location
      return {"direction": option.lower(), "distance_m": math.hypot(current.x - loc.x, current.y - loc.y)}
  return None


def drive(args, pilot=None):
  import carla
  width, height = (WIDTH // 2, HEIGHT // 2) if args.light else (WIDTH, HEIGHT)
  client = carla.Client("127.0.0.1", 2000)
  client.set_timeout(20)
  version = client.get_client_version()
  server = client.get_server_version()
  print(f"Simulator {server} / client {version}")
  if any(version.startswith(v) and server.startswith(other) for v, other in (("1.0", "0.9.16"), ("0.9.16", "1.0"))):
    raise RuntimeError("Choose the same CARLA version as the running Windows server.")
  world = client.get_world()
  old = world.get_settings()
  if old.synchronous_mode or old.no_rendering_mode:
    raise RuntimeError("Use a fresh CARLA server with rendering enabled, with no other tick client.")
  road_map = world.get_map()
  library = world.get_blueprint_library()
  points = road_map.get_spawn_points()
  continuous = getattr(args,"continuous",False)
  traffic = getattr(args, "traffic", 0)
  tm = client.get_trafficmanager(8000) if pilot is None or traffic else None
  special_route = signal = None
  if args.turn == "Roundabout":
    from navigation import roundabout
    start, special_route = roundabout(road_map)
    start.location.z += .5
    points = [start] + points
  elif getattr(args, "signal", False):
    from navigation import red_approach
    start, special_route, signal, stop_s = red_approach(world,args.turn.lower())
    start.location.z += .5
    points = [start] + points
  if not 0 <= args.spawn < len(points):
    raise ValueError(f"Start must be a spawn index from 0 to {len(points)-1}")
  if pilot is not None:
    from navigation import Route, trace
    if args.destination is not None and not 0 <= args.destination < len(points):
      raise ValueError(f"Destination must be a spawn index from 0 to {len(points)-1}")
    goal = road_map.get_waypoint(points[args.destination].location) if args.destination is not None else None
  cameras = []
  car = None
  with contextlib.ExitStack() as cleanup:
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1 / FPS
    cleanup.callback(world.apply_settings, old)
    world.apply_settings(settings)
    if tm is not None:
      tm.set_synchronous_mode(True)
      cleanup.callback(tm.set_synchronous_mode, False)
      if not continuous:
        tm.set_random_device_seed(42)
    choices = list(range(args.spawn, len(points))) + list(range(args.spawn))
    if continuous:
      start_idx = (args.leg*17) % len(points)
      choices = choices[start_idx:] + choices[:start_idx]
    elif pilot is not None:
      choices = choices[:1 if goal is not None or args.spawn else 64 if getattr(args,"rolling",False) else 16]
    for spawn in [0] if special_route else choices:
      point = points[spawn]
      if pilot is not None:
        try:
          route = special_route or Route(trace(road_map.get_waypoint(point.location), goal, args.turn.lower()))
          if getattr(args, "rolling", False) and args.turn != "Roundabout" and (len(route.points) < 20 or
             any(abs((h-route.headings[0]+180)%360-180)>5 for h in route.headings[:8]) or
             any(road_map.get_waypoint(carla.Location(x=x,y=y,z=z)).is_junction for x,y,z in route.points[:14])):
            continue
          if getattr(args, "lexus", False) and not special_route:
            if args.turn == "Straight" and route.turns:
              continue
            if args.turn != "Straight" and not any(t.direction == args.turn.lower() for t in route.turns):
              continue
            if getattr(args,"rolling",False) and route.turns and route.turns[0].direction != args.turn.lower():
              continue
            if continuous and route.turns and not 30 <= route.s[route.turns[0].start] <= 80:
              continue
          if continuous:
            route.extend()
        except ValueError as exc:
          print(f"Spawn {spawn}: {exc}")
          continue
      car = world.try_spawn_actor(library.find("vehicle.tesla.model3"), point)
      if car is not None:
        cleanup.callback(car.destroy)
        break
    if car is None:
      raise RuntimeError("No open starting lane with that route. Try a different spawn or destination.")
    if pilot is not None:
      pilot.continuous = continuous
      pilot.bind(carla, world, car, route, cleanup)
      if getattr(args, "rolling", False):
        # Settle wheels before the single velocity initialization. No camera
        # listeners exist yet, so no frames can accumulate in the queues.
        for _ in range(FPS):
          world.tick(20.)
        if signal and not continuous and str(signal.get_state()).split(".")[-1].lower() != "red":
          raise ValueError("Signal changed before the start")
      print(f"Spawn {spawn} | {route.s[-1]:.0f} m | turns {[m.direction for m in route.turns]}", flush=True)
    for name, fov in CAMERAS.items():
      bp = library.find("sensor.camera.rgb")
      for key, value in dict(image_size_x=width, image_size_y=height, fov=fov, sensor_tick=0).items():
        bp.set_attribute(key, str(value))
      camera = world.spawn_actor(bp, carla.Transform(carla.Location(x=1.1, z=1.55)), attach_to=car)
      cleanup.callback(camera.destroy)
      inbox = queue.Queue()
      camera.listen(inbox.put)
      cleanup.callback(camera.stop)
      cameras.append((name, inbox))
    def spawn_traffic(origin):
      rng = random.Random(42)
      # The ego blueprint has already spawned on this release. UE5 does
      # not consistently expose base_type or number_of_wheels for filtering.
      models = [library.find("vehicle.tesla.model3")]
      focus = route.points[route.turns[0].start if route.turns else len(route.points)//2]
      for p in sorted(points, key=lambda p: math.dist((p.location.x,p.location.y,p.location.z), focus)):
        if math.dist((origin.location.x,origin.location.y,origin.location.z),(p.location.x,p.location.y,p.location.z)) < 12:
          continue
        npc = world.try_spawn_actor(rng.choice(models), p)
        if npc is not None:
          cleanup.callback(npc.destroy)
          npc.set_autopilot(True, tm.get_port())
          cleanup.callback(npc.set_autopilot,False,tm.get_port())
          pilot.traffic.append(npc)
          if len(pilot.traffic) >= traffic:
            break
      if not pilot.traffic and not continuous:
        raise ValueError("No traffic spawned")
      print(f"Traffic Manager controls {len(pilot.traffic)} background cars")
    if traffic and not continuous:
      spawn_traffic(point)
    if pilot is None:
      car.set_autopilot(True, tm.get_port())
      tm.auto_lane_change(car, False)
      tm.set_route(car, [args.turn, "Straight", "Left", "Right"] * 4)
    driver = getattr(args,"driver","Cheddar")+" + Alpamayo" if pilot is not None else "Traffic Manager"
    print(f"{road_map.name} | {driver} | {width}x{height} at {FPS} simulated fps", flush=True)
    if getattr(args, "rolling", False):
      # Separate initialization experiment, never used to rescue a stalled case.
      # Reject occupied scenes and starts within a traffic-light trigger.
      actors = world.get_actors()
      if ((traffic and not continuous) or car.is_at_traffic_light() or actors.filter("walker.*")
          or any(a.id != car.id for a in actors.filter("vehicle.*"))):
        raise ValueError("Rolling-start diagnostic requires an empty world and a clear start")
      print("Rolling test. Initial 5 m/s impulse, two seconds of setup, measured handoff at 2-4 m/s.", flush=True)
      car.apply_control(carla.VehicleControl(manual_gear_shift=True,gear=1) if continuous else carla.VehicleControl())
      world.tick(20.)
      forward = car.get_transform().get_forward_vector()
      car.set_target_velocity(carla.Vector3D(x=5*forward.x,y=5*forward.y,z=0.))
    if continuous:
      from navigation import SignalMonitor
      monitor = SignalMonitor(world)
      # Sign trigger centers are observational only. A nearby sign can
      # belong to the cross street and must not drive throttle or steering.
      sign_centers = []
      for sign in world.get_actors().filter("traffic.stop*"):
        volume = getattr(sign,"trigger_volume",None)
        if volume is not None:
          center = volume.location
          sign.get_transform().transform(center)
          sign_centers.append((center.x,center.y,center.z))
    extendable = continuous
    for tick in itertools.count() if continuous else range(args.seconds * FPS):
      if continuous and traffic and tick == FPS*2:
        # Only introduce background vehicles after the empty-world launch.
        spawn_traffic(car.get_transform())
      if extendable and route.s[-1]-route.progress < 80:
        extendable = route.extend()
      frame = world.tick(20.0)
      state = world.get_snapshot().find(car.id)
      pose, v = state.get_transform(), state.get_velocity()
      turn = next_turn(tm.get_all_actions(car), pose.location) if pilot is None else None
      images = {}
      for name, inbox in cameras:
        image = frame_at(inbox, frame)
        images[name] = np.frombuffer(image.raw_data, np.uint8).reshape(height, width, 4).copy()
      row = dict(frame=frame, x=pose.location.x, y=pose.location.y, z=pose.location.z, yaw=pose.rotation.yaw,
                 speed=math.hypot(v.x, v.y), turn=turn)
      if pilot is not None:
        pilot.observe(row)
        if continuous:
          row.update(continuous=True,leg=args.leg,progress=route.progress,traffic=len(pilot.traffic),
                     course=[m.direction for m in route.turns if route.s[m.end] >= route.progress][:5])
          actual = car.get_control()
          row.update(gear=actual.gear,actual_gas=actual.throttle,actual_brake=actual.brake)
          monitor.observe(route,row)
          from frames import local_xy
          signs = [local_xy(row,x,y) for x,y,z in sign_centers if abs(z-row["z"]) < 3.]
          row["sign_m"] = min((x for x,y in signs if -2 <= x <= 35 and abs(y)<2.5),default=None)
          if "signal" not in row and car.is_at_traffic_light():
            row["signal"] = str(car.get_traffic_light_state()).split(".")[-1].lower()
        if signal is not None and (not continuous or route.progress <= stop_s+1):
          row["signal"] = str(signal.get_state()).split(".")[-1].lower()
          row["stop_distance"] = stop_s-pilot.route.progress
      yield row, images, road_map.name


def record(args):
  output = Path(datetime.datetime.now().strftime("carla-%Y%m%d-%H%M%S.zip"))
  rows = []
  with contextlib.closing(drive(args)) as stream, zipfile.ZipFile(output, "x") as clip:
    for i, (row, images, town) in enumerate(stream):
      rows.append(row)
      for name, image in images.items():
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
          raise ValueError("JPEG encoding failed")
        clip.writestr(f"{name}/{i}.jpg", data.tobytes())
      if i % FPS == 0:
        print(f"{i // FPS:3d}s   {row['speed']:.1f} m/s   {row['turn'] or 'lane follow'}", flush=True)
    clip.writestr("drive.json", json.dumps(dict(version=2, fps=FPS, cameras=CAMERAS, town=town, rows=rows)))
  print("Copy this file to the Mac:", output.resolve())
  if not any(row["turn"] for row in rows[40:-60:20]):
    print("No turn prompt at replay times. Try another spawn point or a longer recording.")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--light", action="store_true", help="Render half-size at the same FOV")
  parser.add_argument("--seconds", type=int, default=30)
  parser.add_argument("--spawn", type=int, default=0)
  parser.add_argument("--turn", choices=["Left", "Right", "Straight"], default="Right")
  args = parser.parse_args()
  if not 7 <= args.seconds <= 180:
    parser.error("Choose 7 to 180 seconds")
  record(args)
