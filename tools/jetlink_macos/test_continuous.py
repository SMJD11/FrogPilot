"""Exercise both ends of the continuous CARLA protocol on a local socket pair."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.jetlink_macos.carla_mac import orchestrate, stream, Small
from tools.jetlink_macos.carla_controls import SimControls
from tools.jetlink_macos.carla_windows.frames import SMALL_BYTES, receive, send

sys.path.insert(0, str(Path(__file__).resolve().parent/"carla_windows"))
import live
from navigation import Route, SignalMonitor
from test_pilot import turn_path


class Continuous(unittest.TestCase):
  def test_signals(self):
    path = turn_path(1)
    light = Mock(id=15)
    light.get_stop_waypoints.return_value=[path[19]]
    light.get_state.return_value="TrafficLightState.Red"
    world=Mock()
    world.get_actors.return_value.filter.return_value=[light]
    monitor = SignalMonitor(world)
    route=Route(path)
    row={}
    monitor.observe(route,row)
    self.assertEqual(row,dict(signal="red",stop_distance=38.,signal_id=15))
    route.progress=41.
    row={}
    monitor.observe(route,row)
    self.assertEqual(row,{})

  def test_controllers(self):
    controls=SimControls()
    np.testing.assert_allclose(controls.action_t,[.195,.525])
    row=dict(speed=5.,long=0.)
    result=controls.step(row,[.8,.4])
    self.assertGreater(result["wheel"],0.)
    self.assertAlmostEqual(result["curvature"],.01)
    self.assertGreater(result["accel"],0.)
    self.assertTrue(controls.step(dict(speed=0.,long=0.),[0.,-.5])["stop"])
    with self.assertRaises(ValueError):
      controls.step(row,[0.,float("nan")])

  def test_cancel_stream(self):
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool:
      stop=Path(folder)/"stop-drive"
      a,b=socket.socketpair()
      with a,b:
        b.settimeout(5)
        job=pool.submit(stream,a,Small(),None,limit=1,split=True,lexus=True,stop_file=stop)
        for i in range(3):
          if i==2:
            stop.touch()
          send(b,dict(frame=i,long=0.,x=0.,y=0.,yaw=0.,speed=3.,turn=None),bytes(SMALL_BYTES))
          r=receive(b)
          self.assertEqual(r["cancel"],i==2)
          self.assertFalse(r["want_rgb"])
        send(b,dict(case_end=True))
        self.assertTrue(job.result(timeout=5)["case_end"])

  def test_comparison_cannot_steer(self):
    from lexus import ESController
    from test_pilot import output
    row = dict(speed=3.,x=0.,y=0.,yaw=0.,offset=0.,remaining=50.,frame=0,continuous=True)
    def command(other):
      controller = ESController()
      controller.driver = "SPRINGBOCK"
      controller.lock = 60.
      result = dict(output(0),action=[.2,.4],control=dict(stop=False,accel=.3,curvature=.02,wheel=30.),
                    reference=dict(action=other,stop=other[1]<0))
      return controller.step(row,None,{0:(row,0.)},result,.02)
    left=command([-1.,-3.])
    right=command([1.,1.])
    self.assertEqual(left,right)
    self.assertEqual(left["source"],"SPRINGBOCK")
    self.assertGreater(left["steer"],0.)
    self.assertGreater(left["throttle"],0.)
    row["red"]=True
    self.assertEqual(command([1.,1.])["brake"],1.)

  def test_recover_until_quit(self):
    starts=[]
    def drive(args,pilot):
      starts.append(args.turn)
      pilot.route=Route(turn_path(1))
      pilot.car=Mock()
      pilot.control=NS
      pilot.controller.lock=60.
      for i in range(3):
        row=dict(frame=i,long=0.,x=0.,y=0.,yaw=0.,speed=3.,turn=None,continuous=True,
                 offset=0. if len(starts)==2 else 4.,remaining=100.,lane_events=0,nearest=None,
                 measured_deg=0.,measured_rate=0.,lat=0.,red=False)
        yield row,dict(wide=None,road=None),"synthetic"
    args=NS(auto=True,drive=False,lexus=True)
    a,b=socket.socketpair()
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool, a,b,contextlib.chdir(folder), \
        patch.object(live,"cv2") as cv, patch.object(live,"viewer"),patch.object(live,"drive",drive), \
        patch("tools.jetlink_macos.carla_mac.next_cases",side_effect=[([14],True),([],True)]):
      cv.waitKey.side_effect=lambda ms: ord("q") if len(starts)==2 else -1
      cv.pollKey.side_effect=lambda:cv.waitKey(1)
      cv.getWindowProperty.return_value=1
      report=io.StringIO()
      job=pool.submit(live.suite,args,b,lambda *a:bytes(SMALL_BYTES))
      a.settimeout(5)
      orchestrate(a,Small(),Mock(),Path(folder),report,changed=lambda:False)
      job.result(timeout=5)
      self.assertEqual(starts,["Left","Right"])
      self.assertEqual([json.loads(x)["outcome"] for x in report.getvalue().splitlines()],["SETUP / OFF ROUTE","ABORTED"])


if __name__=="__main__":
  unittest.main()
