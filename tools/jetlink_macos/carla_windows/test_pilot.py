"""Tests use a synthetic CARLA-shaped road graph, trajectory inputs and a bicycle model."""
import math
from types import SimpleNamespace as NS
import unittest
import numpy as np

from navigation import Route, trace
from pilot import ALP_TIMES, SMALL_TIMES, Controller, SimPilot


class Waypoint:
  def __init__(self, x, y, yaw, s, junction=False):
    self.transform = NS(location=NS(x=x, y=y, z=0), rotation=NS(yaw=yaw))
    self.road_id, self.lane_id, self.section_id, self.s = 1, 1, 0, s
    self.is_junction = junction
    self.children = []

  def previous(self, distance):
    return []

  def next(self, distance):
    return self.children


def turn_path(sign):
  points = [Waypoint(x, 0, 0, x) for x in range(0, 41, 2)]
  for i in range(1, 9):
    a = i*math.pi/16
    points.append(Waypoint(40+10*math.sin(a), sign*10*(1-math.cos(a)), sign*math.degrees(a), 40+2*i, True))
  points.extend(Waypoint(50, sign*y, sign*90, 46+y) for y in range(12, 80, 2))
  for a, b in zip(points, points[1:]):
    a.children.append(b)
  return points


def output(frame, small=0., alp=0., speed=6.):
  def path(times, bias):
    return [[t*speed, bias*t*speed] for t in times]
  return dict(frame=frame, small=path(SMALL_TIMES, small), alp=dict(frame=frame, path=path(ALP_TIMES, alp)))


class DrivingTests(unittest.TestCase):
  def setUp(self):
    self.row = dict(frame=0, speed=4., x=0., y=0., yaw=0., turn=None, remaining=90., offset=0.)
    self.history = {0:(dict(self.row), 0.)}
    self.route = [[0., 0.], [30., 0.]]

  def command(self, **kw):
    return Controller().step(self.row, self.route, self.history, output(0, **kw), 0.)

  def test_each_model_changes_actuation(self):
    for source in ("small", "alp"):
      self.assertGreater(self.command(**{source:.1})["steer"], 0.)
      self.assertLess(self.command(**{source:-.1})["steer"], 0.)
    self.assertGreater(self.command()["throttle"], 0.)
    self.row["speed"] = 7.
    self.assertGreater(self.command(speed=1.)["brake"], self.command(speed=8.)["brake"])

  def test_steering_comparisons(self):
    regular = self.command()["comparison"]
    self.assertEqual(regular["a2_weight"], .32)
    self.assertAlmostEqual(regular["a2_delta"], 0.)
    self.assertAlmostEqual(regular["cheddar_delta"], 0.)
    for sign in (-1, 1):
      self.row["turn"] = dict(direction="right" if sign > 0 else "left", id=1, distance_m=10.)
      self.history[0] = (self.row, 0.)
      cmd = self.command(alp=sign*.1)
      diff = cmd["comparison"]
      self.assertEqual(diff["a2_weight"], .72)
      self.assertGreater(sign*diff["a2_delta"], 0.)
      self.assertLess(sign*diff["cheddar_delta"], 0.)
      self.assertAlmostEqual(diff["steer_no_a2"], self.command()["steer"])
      self.assertAlmostEqual(diff["steer_no_cheddar"], self.command(small=sign*.1, alp=sign*.1)["steer"])
      pilot = Controller()
      pilot.steer = .7
      limited = pilot.step(self.row, self.route, self.history, output(0, alp=sign*.1), 0.)
      self.assertAlmostEqual(pilot.steer, .61)
      self.assertEqual(limited["comparison"]["a2_delta"], 0.)

  def test_traffic_and_fallback(self):
    self.row["red"] = True
    self.assertEqual(self.command()["brake"], 1.)
    self.row["red"] = False
    self.row["turn"] = dict(direction="left", id=21)
    self.assertEqual(self.command()["brake"], 1.)
    self.row["turn"] = None
    for change in (dict(alp=None), dict(frame=10), dict(small=[[float('nan'),0.]]*33)):
      cmd = Controller().step(self.row,self.route,self.history,dict(output(0),**change),0.)
      self.assertEqual((cmd["throttle"],cmd["brake"]), (0.,1.))
    self.row["frame"] = 39
    self.history[39] = (self.row, 2.1)
    result = output(39)
    result["alp"]["frame"] = 0
    cmd = Controller().step(self.row,self.route,self.history,result,2.1)
    self.assertEqual(cmd["status"], "WAITING FOR A2")
    self.assertNotIn("comparison", cmd)

  def test_carla_actuation(self):
    calls = []
    pilot = SimPilot()
    pilot.car = NS(apply_control=calls.append)
    pilot.control = NS
    pilot.preview = self.route
    import time
    self.history[0] = (self.row,time.monotonic())
    pilot.apply(self.row,self.history,output(0,alp=.1))
    self.assertEqual(len(calls), 1)
    self.assertGreater(calls[-1].steer, 0.)
    self.assertGreater(calls[-1].throttle, 0.)
    pilot.collision = True
    pilot.apply(self.row,self.history,output(0))
    self.assertEqual(calls[-1].brake,1.)
    pilot.brake()
    self.assertEqual(calls[-1].brake,1.)

  def test_routing(self):
    left, right = turn_path(-1), turn_path(1)
    for wp in left[21:]:
      wp.road_id = 2
    right[20].children.append(left[21])
    for direction in ("right","left"):
      route = Route(trace(right[0],requested=direction))
      self.assertEqual(route.turns[0].direction,direction)
    self.assertEqual(Route(trace(right[0],left[-1])).turns[0].direction,"left")

  def test_turns_and_destination(self):
    for sign in (-1, 1):
      route = Route(turn_path(sign))
      controller = Controller()
      x = y = yaw = speed = max_offset = 0.
      for frame in range(1200):
        row = dict(frame=frame, speed=speed, x=x, y=y, yaw=math.degrees(yaw))
        preview = route.update(row)
        max_offset = max(max_offset,row["offset"])
        cmd = controller.step(row,preview,{frame:(row,0.)},output(frame),0.)
        if controller.finished or controller.fault:
          break
        speed = max(0.,speed+.05*(4*cmd["throttle"]-7*cmd["brake"]-.05*speed))
        yaw_rate = speed*math.tan(math.radians(60)*cmd["steer"])/2.88
        x += .05*(speed*math.cos(yaw)-1.4*yaw_rate*math.sin(yaw))
        y += .05*(speed*math.sin(yaw)+1.4*yaw_rate*math.cos(yaw))
        yaw += .05*yaw_rate
      print("Turn",sign,cmd["status"],"max offset",round(max_offset,2),"m, remaining",round(row["remaining"],2))
      self.assertTrue(controller.finished)
      self.assertLess(max_offset, 1.8)



class ESTests(unittest.TestCase):
  setUp = DrivingTests.setUp
  def es_step(self, sign, route, cue):
    from lexus import ESController
    c = ESController()
    c.lock = 60.
    row = dict(self.row, turn=dict(direction=cue, id=1, distance_m=5))
    return c.step(row, route, {0:(row,0.)}, output(0, small=sign*.15, alp=-sign*.8), 0.)

  def test_no_map_steering(self):
    for sign in (-1, 1):
      a = self.es_step(sign, None, "left")
      b = self.es_step(sign, [[-10,10],[0,-100]], "right")
      self.assertEqual(a, b)
      self.assertGreater(sign*a["steer"], 0.)
      self.assertLessEqual(abs(a["wheel_deg"]), 3.8)
      self.assertEqual(a["source"], "CHEDDAR")

  def test_profile(self):
    from lexus import steering, ESController
    for speed in (0.,4.,8.,15.):
      prev = 0.
      for sign in (-1,1):
        for _ in range(150):
          raw, wheel, cap, curvature = steering((3.,sign*5.), speed, prev)
          self.assertLessEqual(abs(wheel-prev), 3.800001)
          self.assertLessEqual(abs(wheel), min(cap, 220.)+.0001)
          self.assertLessEqual(speed**2*abs(math.tan(math.radians(wheel/16)))/2.8702, 1.550001)
          prev = wheel
    for key, expected in (("danger","TRAFFIC GUARD"),("red","TRAFFIC LIGHT"),("offset","OFF ROUTE")):
      c = ESController()
      c.lock = 60.
      row = dict(self.row, **{key: 10})
      cmd = c.step(row, None, self.history, output(0), 0.)
      self.assertEqual(cmd["status"], expected)
      self.assertEqual(cmd["brake"],1.)
    for now, data in ((.51,output(0)), (0.,dict(output(0),small=None)), (0.,output(0,small=float("nan")))):
      c = ESController()
      c.lock = 60.
      cmd = c.step(self.row,None,self.history,data,now)
      self.assertEqual((cmd["source"],cmd["brake"]),("STOP",1.))

  def test_advisory_only(self):
    from lexus import ESController
    def evaluate(alp):
      c = ESController()
      c.lock = 60.
      return c.step(self.row,None,self.history,dict(output(0,small=.2),alp=alp),0.)
    active = evaluate(None)
    self.assertEqual(active["source"],"CHEDDAR")
    self.assertEqual(active,evaluate(output(0,alp=-.8,speed=1.)["alp"]))
    self.assertEqual(active,evaluate(output(0,alp=.8,speed=9.)["alp"]))
    self.assertEqual(active,evaluate(output(0,alp=float("nan"))["alp"]))
    self.assertGreater(active["steer"],0.)

  def test_launch(self):
    from lexus import ESController
    c = ESController()
    c.lock = 60.
    self.row["speed"] = 0.
    def tick(v,t=0.):
      return c.step(self.row,None,self.history,dict(output(0,speed=v),alp=None),t)
    self.assertEqual(tick(3.,.6)["status"],"LATE / PARKED")
    self.assertEqual(tick(0.)["throttle"],0.)
    start = tick(2.)["throttle"]
    self.assertGreater(start,0.)
    self.assertGreater(tick(2.)["throttle"],start)
    self.assertEqual(tick(0.)["brake"],1.)
    self.assertEqual(tick(2.,.6)["status"],"LATE FRAME")

  def test_cheddar_action(self):
    from lexus import ESController
    def tick(speed,action,plan_speed=0.02):
      c = ESController()
      c.lock = 60.
      row = dict(self.row,speed=speed)
      result = dict(output(0,small=-.1,speed=plan_speed),require_action=True,action=action)
      return c.step(row,None,self.history,result,0.)
    self.assertGreater(tick(0.,[0.,.7])["throttle"],0.)
    self.assertEqual(tick(0.,[0.,.09],6.)["brake"],1.)
    self.assertEqual(tick(0.,[0.,-.2],6.)["throttle"],0.)
    self.assertLess(tick(4.,[-.8,.3])["steer"],0.)
    self.assertGreater(tick(4.,[.8,-.3])["steer"],0.)
    self.assertGreater(tick(4.,[.8,-.3])["brake"],0.)
    for bad in (None,[],[1.,float("nan")],[1.,"bad"]):
      self.assertEqual(tick(1.,bad)["status"],"INVALID ACTION")

  def test_roundabout(self):
    from navigation import roundabout
    class Point(Waypoint):
      def __init__(self, x, y, yaw):
        super().__init__(x,y,yaw,0)
        self.parents = []
      def previous(self, d):
        return self.parents
      def next(self,d):
        if d == 10:
          return [ring[5]]
        return self.children
      def connect(self, child):
        self.children.append(child)
        child.parents.append(self)
    ring = [Point(16*math.cos(i*math.pi/25),16*math.sin(i*math.pi/25),i*7.2+90) for i in range(50)]
    for i, point in enumerate(ring):
      ring[i-1].connect(point)
    last = ring[5]
    for n in range(1,19):
      point = Point((16+2*n)*math.cos(math.pi/5),(16+2*n)*math.sin(math.pi/5),216)
      point.connect(last)
      last = point
    for i in (15,27):
      last = ring[i]
      for n in range(1,19):
        point = Point((16+2*n)*math.cos(i*math.pi/25),(16+2*n)*math.sin(i*math.pi/25),i*7.2)
        last.connect(point)
        last = point
    _, route = roundabout(NS(generate_waypoints=lambda d:[ring[0]]))
    self.assertEqual(route.turns[0].direction,"roundabout")
    self.assertEqual(route.turns[0].end-route.turns[0].start,23)
    with self.assertRaises(ValueError):
      roundabout(NS(generate_waypoints=lambda d:turn_path(1)))

  def test_continuous_holds_and_faults(self):
    from lexus import ESController
    c = ESController()
    c.lock = 60.
    row = dict(self.row, continuous=True, speed=0.)
    result = dict(output(0), action=[0.,-.1], control=dict(accel=-.1,curvature=0.,wheel=0.,stop=True))
    for _ in range(220):
      cmd = c.step(row,None,self.history,result,0.)
      self.assertEqual(cmd["status"],"CHEDDAR HOLD")
      self.assertEqual(cmd["throttle"],0.)
    self.assertFalse(c.fault)
    row.update(speed=9.,limit=14.)
    result.update(action=[0.,.4],control=dict(accel=.4,curvature=0.,wheel=0.,stop=False))
    self.assertGreater(c.step(row,None,self.history,result,0.)["target"],9.)
    row.update(red=True)
    self.assertEqual(c.step(row,None,self.history,result,0.)["brake"],1.)
    row.update(red=False,offset=4.)
    self.assertEqual(c.step(row,None,self.history,result,0.)["status"],"OFF ROUTE")

  def test_signal_hold_and_recovery(self):
    from lexus import ESController
    c = ESController()
    c.lock = 60.
    row = dict(self.row, continuous=True,speed=0.,signal="red")
    result = dict(output(0),action=[0.,0.],control=dict(accel=0.,curvature=0.,wheel=0.,stop=True))
    for _ in range(1000):
      c.step(row,None,self.history,result,0.)
    self.assertFalse(c.fault)
    row.update(signal="green")
    for _ in range(100):
      c.step(row,None,self.history,result,0.)
    self.assertFalse(c.fault)
    row.update(signal="yellow")
    self.assertEqual(c.step(row,None,self.history,result,0.)["status"],"MISSED GREEN")
    c = ESController()
    c.lock = 60.
    row.update(signal=None)
    for _ in range(900):
      cmd = c.step(row,None,self.history,result,0.)
    self.assertEqual(cmd["status"],"NO PROGRESS")
    self.assertEqual(cmd["throttle"],0.)

  def test_no_neutral_windup(self):
    from lexus import ESPilot
    from unittest.mock import Mock, patch
    pilot = ESPilot()
    pilot.controller.lock = 60.
    pilot.car = Mock()
    pilot.control = NS
    row = dict(self.row,continuous=True,gear=0,actual_gas=0.)
    result = dict(output(0),action=[0.,.5],control=dict(accel=.5,curvature=0.,wheel=0.,stop=False))
    with patch("pilot.time.monotonic",return_value=.01):
      for _ in range(30):
        cmd = pilot.apply(row,self.history,result)
        self.assertEqual(cmd["throttle"],0.)
        self.assertEqual(pilot.controller.effort,0.)
      self.assertEqual(pilot.car.apply_control.call_args.args[0].gear,1)
      row["gear"]=1
      cmd = pilot.apply(row,self.history,result)
      self.assertGreater(cmd["throttle"],0.)
      self.assertLessEqual(cmd["throttle"],.01)
      row.update(gear=0,red=True)
      cmd = pilot.apply(row,self.history,result)
      self.assertEqual(cmd["brake"],1.)
      self.assertFalse(hasattr(pilot.car.apply_control.call_args.args[0],"gear"))

  def test_continuous_extension(self):
    from unittest.mock import patch
    route = Route(turn_path(1))
    route.index = 18
    route.progress = route.s[18]
    before = route.s[-1]
    current = route.turns[0].start
    tail = turn_path(-1)
    with patch("navigation.trace",return_value=tail) as search:
      self.assertTrue(route.extend())
      self.assertEqual(search.call_args.kwargs["requested"],"left")
    self.assertEqual(current,route.base+route.turns[0].start)
    self.assertEqual(route.s[route.index],route.progress)
    self.assertGreater(route.s[-1],before)
    self.assertEqual([m.direction for m in route.turns],["right","left"])

  def test_rolling_handoff(self):
    from lexus import ESController
    c = ESController()
    c.lock = 60.
    row = dict(self.row,rolling=True,speed=3.)
    def step(setup):
      result = dict(output(0),action=[0.,-.3],roll_setup=setup)
      return c.step(row,None,self.history,result,0.)
    self.assertEqual(step(True)["source"],"SETUP")
    self.assertEqual(step(False)["source"],"CHEDDAR")
    self.assertEqual(step(True)["throttle"],0.)
    row["red"] = True
    self.assertEqual(step(False)["brake"],1.)

  def test_rolling_signal(self):
    from lexus import ESPilot, Score
    pilot=ESPilot()
    pilot.route=Route(turn_path(1))
    score=Score(NS(turn="Right",traffic=0,signal=True),pilot)
    row=dict(self.row,signal="red",stop_distance=5.,speed=0.,lat=0.,long=0.,
             lane_events=0,nearest=None,measured_deg=0.,measured_rate=0.)
    cmd=dict(status="TRAFFIC LIGHT",source="STOP",wheel_deg=0.,throttle=0.,target=0.)
    for i in range(10):
      row["frame"]=i
      score.record(row,{},cmd,"town")
    sig=score.result["signal"]
    self.assertTrue(sig["red_stop"] and sig["guard"])
    row.update(frame=10,signal="green")
    cmd.update(status="CHEDDAR",source="CHEDDAR",throttle=.15)
    score.record(row,{},cmd,"town")
    self.assertFalse(sig["resumed"])
    row.update(frame=30,speed=.6)
    score.record(row,{},cmd,"town")
    self.assertEqual(sig["restart_seconds"],1.)


if __name__ == "__main__":
  unittest.main()
