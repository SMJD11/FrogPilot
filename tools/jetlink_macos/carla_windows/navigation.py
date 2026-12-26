"""Directed CARLA lane routes and local maneuver progress. No Traffic Manager required."""
import heapq
import itertools
import math
from dataclasses import dataclass

from frames import local_xy


def angle(degrees):
  return (degrees + 180) % 360 - 180


def location(wp):
  p = wp.transform.location
  return p.x, p.y, p.z


def key(wp):
  return wp.road_id, wp.section_id, wp.lane_id, round(wp.s)


class SignalMonitor:
  """Match actual stop lines to the directed lane. Never change a signal."""
  def __init__(self,world):
    self.stops = [(light,location(w),w.transform.rotation.yaw)
                  for light in world.get_actors().filter("traffic.traffic_light*")
                  for w in light.get_stop_waypoints()]
    self.tail = None
    self.matches = []

  def observe(self,route,row):
    if self.tail is not route.tail:
      self.tail = route.tail
      self.matches = []
      for light,point,yaw in self.stops:
        for i,loc in enumerate(route.points):
          if math.dist(loc,point) <= 1.5 and abs(angle(route.headings[i]-yaw)) < 20:
            self.matches.append((route.s[i],light))
      self.matches.sort(key=lambda pair:pair[0])
    for s, light in self.matches:
      distance = s-route.progress
      if -1 <= distance <= 60:
        row.update(signal=str(light.get_state()).split(".")[-1].lower(),
                   stop_distance=distance, signal_id=light.id)
        return


def red_approach(world, requested):
  """Choose a real, currently red signal on the intended approach. Never edit lights."""
  signals = world.get_actors().filter("traffic.traffic_light*")
  for light in sorted(signals, key=lambda light:light.id):
    if str(light.get_state()).split(".")[-1].lower() != "red":
      continue
    for stop in light.get_stop_waypoints():
      for start in stop.previous(34.):
        try:
          path = trace(start, requested=requested, max_nodes=700)
        except ValueError:
          continue
        if len(path) < 20 or any(w.is_junction for w in path[:14]):
          continue
        route = Route(path)
        if requested == "straight":
          if route.turns:
            continue
        elif not route.turns or route.turns[0].direction != requested or route.s[route.turns[0].start] > 60:
          continue
        if any(abs(angle(route.headings[i]-route.headings[0])) > 5 for i in range(8)):
          continue
        index = min(range(14,20),key=lambda i:math.dist(location(stop),route.points[i]))
        if math.dist(location(stop),route.points[index]) > 1.5 or path[index].lane_id != stop.lane_id:
          continue
        return start.transform, route, light, route.s[index]
  raise ValueError("No matching approach to a red light on this map and signal phase")


def trace(start, goal=None, requested="right", max_nodes=50000):
  """A* to a spawn lane, or breadth-first search for an example turn and its exit."""
  target = location(goal) if goal is not None else None
  serial = itertools.count()
  pending = [(0, next(serial), 0., start, None, None)]
  seen = set()
  nodes = []
  while pending and len(nodes) < max_nodes:
    _, _, distance, wp, parent, exit_at = heapq.heappop(pending)
    ident = (key(wp), exit_at is not None)
    if ident in seen:
      continue
    seen.add(ident)
    index = len(nodes)
    nodes.append((wp, parent))
    if target is not None:
      reached = (wp.road_id == goal.road_id and wp.lane_id == goal.lane_id and
                 math.dist(location(wp), target) < 2.5)
    else:
      if exit_at is None and parent is not None and nodes[parent][0].is_junction and not wp.is_junction:
        before = parent
        while nodes[before][0].is_junction and nodes[before][1] is not None:
          before = nodes[before][1]
        dyaw = angle(wp.transform.rotation.yaw - nodes[before][0].transform.rotation.yaw)
        if (requested == "right" and 32 < dyaw < 145 or requested == "left" and -145 < dyaw < -32
            or requested == "straight" and abs(dyaw) < 25):
          exit_at = distance
      reached = exit_at is not None and distance >= exit_at + 45 and not wp.is_junction
      if distance > 450:
        continue
    if reached:
      path = []
      while index is not None:
        node, index = nodes[index]
        path.append(node)
      return path[::-1]
    for child in wp.next(2.0):
      cost = distance + math.dist(location(wp), location(child))
      h = math.dist(location(child), target) if target is not None else 0
      heapq.heappush(pending, (cost+h, next(serial), cost, child, index, exit_at))
  raise ValueError("No directed lane route found. Try another start or destination.")


@dataclass
class Maneuver:
  start: int
  end: int
  direction: str


class Route:
  def __init__(self, waypoints):
    self.tail = waypoints[-1]
    self.base = 0
    self.points = [location(wp) for wp in waypoints]
    self.widths = [getattr(w, "lane_width", 3.5) for w in waypoints]
    self.headings = [w.transform.rotation.yaw for w in waypoints]
    self.s = [0.]
    for a, b in zip(self.points, self.points[1:]):
      self.s.append(self.s[-1] + math.dist(a, b))
    if self.s[-1] < 12:
      raise ValueError("Choose a destination farther from the starting lane")
    self.index = 0
    self.progress = 0.
    self.turns = []
    i = 0
    while i < len(waypoints):
      if not waypoints[i].is_junction:
        i += 1
        continue
      start = max(0, i-1)
      while i < len(waypoints) and waypoints[i].is_junction:
        i += 1
      end = min(i, len(waypoints)-1)
      change = angle(waypoints[end].transform.rotation.yaw - waypoints[start].transform.rotation.yaw)
      if abs(change) > 30:
        self.turns.append(Maneuver(start, end, "right" if change > 0 else "left"))

  def extend(self):
    """Append alternating maneuvers, preserving progress and stable cue IDs."""
    first = "left" if self.turns and self.turns[-1].direction == "right" else "right"
    for direction in (first, "right" if first == "left" else "left", "straight"):
      try:
        add = Route(trace(self.tail, requested=direction))
      except ValueError:
        continue
      # Keep the current maneuver intact when dropping travelled segments.
      cut = max(0, self.index-8)
      for m in self.turns:
        if m.start < cut <= m.end:
          cut = m.start
      offset = len(self.points)-1-cut
      self.turns = [Maneuver(m.start-cut, m.end-cut, m.direction) for m in self.turns if m.start >= cut]
      self.turns.extend(Maneuver(m.start+offset, m.end+offset, m.direction) for m in add.turns)
      for key in ("points","widths","headings"):
        setattr(self,key,getattr(self,key)[cut:]+getattr(add,key)[1:])
      self.s = self.s[cut:] + [self.s[-1]+x for x in add.s[1:]]
      self.base += cut
      self.index -= cut
      self.tail = add.tail
      return True
    return False

  def update(self, row):
    # Project on nearby lane segments only. Crossing roads must not jump the route forward.
    pos = (row["x"], row["y"], row.get("z", 0.))
    best = None
    for i in range(max(0, self.index-1), min(len(self.points)-1, self.index+7)):
      a, b = self.points[i:i+2]
      v = [y-x for x, y in zip(a, b)]
      t = sum((p-x)*d for p, x, d in zip(pos, a, v)) / max(1e-6, sum(d*d for d in v))
      t = min(1., max(0., t))
      foot = tuple(x+t*d for x, d in zip(a, v))
      candidate = (math.dist(pos, foot), i, self.s[i]+t*(self.s[i+1]-self.s[i]), foot)
      if best is None or candidate < best:
        best = candidate
    offset, self.index, progress, foot = best
    self.progress = max(self.progress, progress)
    remaining = self.s[-1]-self.progress
    turn = next((m for m in self.turns if self.s[m.end]+2 >= self.progress and self.s[m.start]-self.progress < 65), None)
    row["turn"] = (dict(direction=turn.direction, distance_m=max(0., self.s[turn.start]-self.progress), id=self.base+turn.start)
                   if turn else None)
    if turn and turn.direction == "roundabout":
      row["turn"]["exiting"] = self.s[turn.end]-self.progress < 10
    row["remaining"] = remaining
    row["offset"] = offset
    preview = [foot] + self.points[self.index+1:self.index+32]
    return [local_xy(row, x, y) for x, y, _ in preview]


def roundabout(road_map):
  """Find a near-circular directed lane with an entry and two distinct exits.
  Require a complete loop, not just a series of turns through a city block.
  """
  def yaw(w):
    return w.transform.rotation.yaw

  def extend(w, backward, count):
    path = [w]
    for _ in range(count):
      choices = path[-1].previous(2.) if backward else path[-1].next(2.)
      if not choices:
        return []
      path.append(min(choices, key=lambda p: abs(angle(yaw(p)-yaw(path[-1])))))
    return path

  candidates = road_map.generate_waypoints(4.)
  # Town03's central circle first. Other maps are searched geometrically.
  candidates.sort(key=lambda w: math.hypot(*location(w)[:2]))
  for seed in candidates:
    for other in seed.next(10.):
      change = angle(yaw(other)-yaw(seed))
      if not 10 < abs(change) < 74:
        continue
      sign = 1 if change > 0 else -1
      radius = math.dist(location(seed), location(other))/(2*math.sin(math.radians(abs(change)/2)))
      x,y,z = location(seed)
      a = math.radians(yaw(seed))
      cx,cy = x-sign*radius*math.sin(a), y+sign*radius*math.cos(a)

      def error(w):
        u,v,h = location(w)
        tangent = math.degrees(math.atan2(v-cy,u-cx))+90*sign
        return abs(math.hypot(u-cx,v-cy)-radius) + .12*abs(angle(yaw(w)-tangent)) + abs(h-z)

      ring = [seed]
      exits, entries = [], []
      for _ in range(int(math.pi*radius*1.3)+3):
        wp = ring[-1]
        choices = sorted(wp.next(2.), key=error)
        if not choices or error(choices[0]) > 4.:
          break
        if len(choices) > 1:
          exits.append((len(ring)-1, choices[-1]))
        incoming = sorted(wp.previous(2.), key=error)
        if len(incoming) > 1:
          entries.append((len(ring)-1, incoming[-1]))
        if (len(ring) > math.pi*radius*.85 and math.dist(location(choices[0]),location(seed)) < 1.6
            and abs(angle(yaw(choices[0])-yaw(seed))) < 15):
          for i, branch in entries:
            approach = extend(branch, True, 16)
            if not approach or error(approach[-1]) < 8 or approach[-1].is_junction:
              continue
            found = []
            for delta, exit_wp in sorted((((j-i)%len(ring), w) for j,w in exits), key=lambda item:item[0]):
              if delta < 2 or (found and delta-found[-1] < 5):
                continue
              leave = extend(exit_wp, False, 16)
              if not leave or error(leave[-1]) < 8:
                continue
              found.append(delta)
              if len(found) == 2:
                arc = (ring+ring)[i:i+delta+1]
                route = Route(approach[::-1]+arc+leave)
                route.turns = [Maneuver(len(approach), len(approach)+len(arc), "roundabout")]
                return approach[-1].transform, route
          break
        ring.append(choices[0])
  raise ValueError("No supported roundabout with two exits found on this map. Try Town03 if installed.")
