"""Single-pass output parser for JetLink remote big driving models.

FrogPilot 0.9.7's `tinygrad/parse_model_outputs.py` `Parser.parse_outputs()`
runs both `parse_vision_outputs()` and `parse_policy_outputs()`, which
double-processes shared keys (`lane_lines`, `road_edges`, `lead`, etc.) on
single-output combined big models (e.g. openpilot 0.11 / Cinque Terre V3).

This wrapper parses every slice exactly once and supports both MHP and
single-hypothesis plans, plus `action`, `desired_curvature`, and `sim_pose`.
"""
from __future__ import annotations

import numpy as np

from openpilot.frogpilot.selfdrive.modeld.tinygrad.constants import ModelConstants
from openpilot.frogpilot.selfdrive.modeld.tinygrad.parse_model_outputs import Parser


class JetlinkParser(Parser):
  def __init__(self, ignore_missing: bool = True):
    super().__init__(ignore_missing=ignore_missing)

  def parse_outputs(self, outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    self.parse_vision_outputs(outs)
    if 'plan' in outs:
      plan_mhp = self.is_mhp(outs, 'plan', ModelConstants.IDX_N * ModelConstants.PLAN_WIDTH)
      plan_in_N, plan_out_N = (ModelConstants.PLAN_MHP_N, ModelConstants.PLAN_MHP_SELECTION) if plan_mhp else (0, 0)
      self.parse_mdn('plan', outs, in_N=plan_in_N, out_N=plan_out_N,
                     out_shape=(ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH))
    if 'sim_pose' in outs:
      self.parse_mdn('sim_pose', outs, in_N=0, out_N=0, out_shape=(ModelConstants.POSE_WIDTH,))
    if 'desired_curvature' in outs:
      self.parse_mdn('desired_curvature', outs, in_N=0, out_N=0, out_shape=(ModelConstants.DESIRED_CURV_WIDTH,))
    if 'desire_state' in outs:
      self.parse_categorical_crossentropy('desire_state', outs, out_shape=(ModelConstants.DESIRE_PRED_WIDTH,))
    return outs
