"""Mac-side simulation adapter. No messaging, CAN, or vehicle device access."""
import math
from types import SimpleNamespace

from cereal import car
from openpilot.common.conversions import Conversions as CV
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.selfdrive.car import STD_CARGO_KG, scale_rot_inertia, scale_tire_stiffness
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature, smooth_value
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.vehicle_model import VehicleModel


def es_params():
  # Gas LEXUS_ES_TSS2 from toyota/values.py and toyota/interface.py with
  # interfaces.py standard payload and longitudinal tuning. No ECU probing.
  cp = car.CarParams.new_message()
  cp.mass = 3677. * CV.LB_TO_KG + STD_CARGO_KG
  cp.wheelbase, cp.steerRatio = 2.8702, 16.
  cp.centerToFront = cp.wheelbase * .44
  cp.rotationalInertia = scale_rot_inertia(cp.mass, cp.wheelbase)
  cp.tireStiffnessFront, cp.tireStiffnessRear = scale_tire_stiffness(cp.mass, cp.wheelbase, cp.centerToFront, .444)
  cp.steerActuatorDelay, cp.longitudinalActuatorDelay = .12, .15
  cp.stoppingDecelRate, cp.stopAccel, cp.vEgoStarting = .3, -2., .25
  cp.longitudinalTuning.kfDEPRECATED = 1.
  cp.longitudinalTuning.kpBP = cp.longitudinalTuning.kiBP = [0.]
  cp.longitudinalTuning.kpV = cp.longitudinalTuning.kiV = [0.]
  return cp


class SimControls:
  def __init__(self):
    cp = es_params()
    self.vm = VehicleModel(cp)
    self.long = LongControl(cp)
    self.cs = car.CarState.new_message()
    self.toggles = SimpleNamespace(vEgoStarting=cp.vEgoStarting, stopAccel=cp.stopAccel,
                                   stoppingDecelRate=cp.stoppingDecelRate)
    # Cheddar v10 combined model, catalog lateral tau 0, no live delay estimator.
    self.action_t = [cp.steerActuatorDelay + 1.5*DT_MDL, cp.longitudinalActuatorDelay + .3 + 1.5*DT_MDL]
    self.curvature = self.acceleration = self.desired = 0.

  def step(self, row, action):
    speed = row["speed"]
    lat, accel = action
    if not all(math.isfinite(n) for n in (speed,row["long"],lat,accel)) or speed < 0:
      raise ValueError("Invalid simulation state")
    self.cs.vEgo, self.cs.aEgo = speed, row["long"]
    # Action-head branch in tinygrad_modeld. CARLA and model space are right-positive.
    stop = speed < .3 and accel < .1
    self.acceleration = smooth_value(accel,self.acceleration,.3)
    if speed > .3:
      self.desired = lat / max(2.5,speed)**2
    # Five controller ticks per camera frame, with held simulated observations.
    for _ in range(round(DT_MDL / DT_CTRL)):
      self.curvature,_ = clip_curvature(speed,self.curvature,self.desired,0.)
      output = self.long.update(not row.get("red"), self.cs, self.acceleration, stop,
                                (-3.5,1.15), self.toggles)
    wheel = math.degrees(self.vm.get_steer_from_curvature(self.curvature,speed,0.))
    return dict(wheel=wheel,accel=float(output),stop=bool(stop),curvature=self.curvature,
                state=int(self.long.long_control_state))
