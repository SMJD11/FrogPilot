"""Exercise the real switch timer, entry gate and card dispatch without a vehicle."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cereal import car, custom, log
from jetlink.openpilot.events import SwapEvents
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.car.card import Car
from openpilot.selfdrive.controls.controlsd import JetLinkControls
from openpilot.selfdrive.controls.lib.events import ET, Events


class Messages(dict):
  alive = valid = {"modelV2": True}
  seen = {"onroadEvents": True, "modelV2": True}

  def all_alive(self, services):
    return all(s in self for s in services)


class TestJetlinkHandover(unittest.TestCase):
  def setUp(self):
    c = self.controls = JetLinkControls.__new__(JetLinkControls)
    c.events = Events()
    c.frogpilot_events = Events(frogpilot=True, jetlink=c.track_model_swaps)
    c.sm = Messages(frogpilotCarState=custom.FrogPilotCarState.new_message(),
                    frogpilotPlan=SimpleNamespace(speedLimitChanged=False, slcSpeedLimit=0, slcSpeedLimitOffset=0))
    c.sm["modelV2"] = log.ModelDataV2.new_message(jetlinkActive=True)
    c.jetlink_swaps = SwapEvents(DT_CTRL)
    c.enabled = c.experimental_mode = c.is_metric = False
    c.state = log.ControlsState.OpenpilotState.disabled
    c.soft_disable_timer = 0
    c.v_cruise_helper = Mock()
    c.frogpilot_toggles = SimpleNamespace()

    d = self.device = Car.__new__(Car)
    self.cs = car.CarState.new_message(canValid=True)
    d.sm = Messages(carControl=car.CarControl.new_message())
    d.CP = SimpleNamespace(passive=False)
    d.initialized_prev = True
    d.state_update = Mock(return_value=(self.cs, None))
    d.update_events = Mock()
    d.state_publish = Mock()
    d.CI = Mock()
    d.CI.apply.return_value = (None, [])
    d.pm = Mock()
    d.params = Mock()
    d.frogpilot_toggles = c.frogpilot_toggles
    d.can_log_mono_time = 0
    self.enterContext(patch("openpilot.selfdrive.car.card.can_list_to_can_capnp"))

  def step(self):
    self.device.sm["onroadEvents"] = self.controls.events.to_msg()
    self.device.step()

  def test_join_blocks_entry_without_stopping_car_updates(self):
    c = self.controls
    for tick in range(110):
      c.events.clear()
      c.frogpilot_events.clear()
      c.update_jetlink_events()
      if tick in (0, 50):
        c.events.add(car.CarEvent.EventName.pcmEnable)
        c.state_transition(self.cs)
        self.assertFalse(c.enabled)
        self.assertIn(ET.NO_ENTRY, c.current_alert_types)
        event, = c.frogpilot_events.to_msg()
        self.assertEqual(event.name, "jetlinkModelSwitching")
        self.assertTrue(event.noEntry)
      self.step()
      self.assertTrue(self.device.initialized_prev)
      self.assertEqual(self.device.pm.send.call_count, tick + 1)
      self.assertEqual(self.device.pm.send.call_args.args[0], "sendcan")
    self.device.CI.init.assert_not_called()
    self.assertFalse(c.contains_event_type(ET.NO_ENTRY))
    self.assertFalse(c.enabled)

  def test_startup_still_blocks_car_updates(self):
    self.controls.events.add(car.CarEvent.EventName.controlsInitializing)
    self.step()
    self.device.pm.send.assert_not_called()
    self.assertFalse(self.device.initialized_prev)

  def test_seven_short_joins_do_not_interrupt_card(self):
    # Model source transitions only. No CAN payloads or driving data.
    c = self.controls
    ticks = 0
    for active_ticks in (85, 690, 53, 56, 81, 112, 59):
      for remote, count in [(True, active_ticks), (False, 100)]:
        c.sm["modelV2"].jetlinkActive = remote
        for _ in range(count):
          c.events.clear()
          c.frogpilot_events.clear()
          c.update_jetlink_events()
          self.step()
          ticks += 1
          self.assertTrue(self.device.initialized_prev)
          self.assertEqual(self.device.pm.send.call_count, ticks)
    self.device.CI.init.assert_not_called()

  def test_local_frames_and_repeated_connections(self):
    c = self.controls
    for _ in range(3):
      c.sm["modelV2"] = log.ModelDataV2.new_message()
      for _ in range(200):
        c.frogpilot_events.clear()
        c.update_jetlink_events()
        self.assertFalse(c.contains_event_type(ET.NO_ENTRY))
      c.sm["modelV2"].jetlinkActive = True
      c.update_jetlink_events()
      self.assertTrue(c.contains_event_type(ET.NO_ENTRY))

  def test_timing_faults_still_soft_disable_during_a_swap(self):
    c = self.controls
    for name in ("commIssue", "commIssueAvgFreq", "modeldLagging"):
      with self.subTest(name=name):
        c.events.clear()
        c.frogpilot_events.clear()
        c.enabled = True
        c.state = log.ControlsState.OpenpilotState.enabled
        c.events.add(getattr(car.CarEvent.EventName, name))
        c.update_jetlink_events()
        c.state_transition(self.cs)
        self.assertEqual(c.state, log.ControlsState.OpenpilotState.softDisabling)
        self.assertIn(ET.SOFT_DISABLE, c.current_alert_types)

  def test_invalid_frame_is_not_a_handback(self):
    c = self.controls
    c.update_jetlink_events()
    c.enabled = True
    c.sm["modelV2"].jetlinkActive = False
    c.sm.valid = {"modelV2": False}
    c.frogpilot_events.clear()
    c.update_jetlink_events()
    self.assertTrue(c.jetlink_big)
    self.assertFalse(c.frogpilot_events.contains(ET.WARNING))

    c.sm.valid["modelV2"] = True
    c.frogpilot_events.clear()
    c.update_jetlink_events()
    event, = c.frogpilot_events.to_msg()
    self.assertEqual(event.name, "jetlinkLocalFallback")
    self.assertTrue(event.warning)
    self.assertFalse(event.noEntry)
    self.assertFalse(c.jetlink_big)
    self.step()
    self.device.CI.init.assert_not_called()
    self.assertEqual(self.device.pm.send.call_args.args[0], "sendcan")

  def test_fault_during_swap_remains_an_immediate_disable(self):
    c = self.controls
    c.update_jetlink_events()
    c.events.add(car.CarEvent.EventName.accFaulted)
    c.enabled = True
    c.state = log.ControlsState.OpenpilotState.enabled
    c.state_transition(self.cs)
    self.assertFalse(c.enabled)
    self.assertIn(ET.IMMEDIATE_DISABLE, c.current_alert_types)
