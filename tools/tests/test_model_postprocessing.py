"""Numerical parity checks for the 20 Hz model output path. No device or drive data."""
from types import SimpleNamespace
import unittest

import numpy as np

from cereal import log
from openpilot.frogpilot.selfdrive.modeld.tinygrad.constants import ModelConstants
from openpilot.frogpilot.selfdrive.modeld.tinygrad.fill_model_msg import fill_pose_msg, fill_xyz_poly
from openpilot.frogpilot.selfdrive.modeld.tinygrad.parse_model_outputs import safe_exp, softmax


class TestPostprocessing(unittest.TestCase):
  def test_scaled_fit_matches_original_polyfit(self):
    rng = np.random.default_rng(73)
    for dtype in (np.float32, np.float64):
      for scale in (0., 1.e-6, 1., 200.):
        xyz = (rng.normal(size=(ModelConstants.IDX_N, 3)) * scale).astype(dtype)
        for degree in (ModelConstants.POLY_PATH_DEGREE, 3):
          expected = np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, xyz, degree)
          result = SimpleNamespace()
          fill_xyz_poly(result, degree, *xyz.T)
          actual = np.array([result.xCoefficients, result.yCoefficients, result.zCoefficients]).T
          np.testing.assert_array_equal(actual, expected)

  def test_parser_preserves_clipping_and_normalization(self):
    for dtype in (np.float16, np.float32, np.float64):
      x = np.array([[-np.inf, -20., 0., 11., 12., np.inf, np.nan]], dtype=dtype)
      expected = np.exp(np.clip(x, -np.inf, 11))
      np.testing.assert_array_equal(safe_exp(x), expected)
      np.testing.assert_array_equal(safe_exp(x, out=x), expected)
      y = np.random.default_rng(70).normal(size=(3, 4, 8)).astype(dtype)
      for axis in (-1, 1):
        centered = y - np.max(y, axis=axis, keepdims=True)
        reference = np.exp(np.clip(centered, -np.inf, 11))
        reference /= np.sum(reference, axis=axis, keepdims=True)
        np.testing.assert_array_equal(softmax(y.copy(), axis), reference)

  def test_camera_odometry_still_rejects_missing_calibration_and_dropped_frames(self):
    data = {key + suffix: np.zeros((1, 6)) for key in ('pose', 'wide_from_device_euler', 'road_transform')
            for suffix in ('', '_stds')}
    for calibrated, missed in ((True, 0), (False, 0), (True, 1), (True, 2)):
      message = log.Event.new_message(cameraOdometry={})
      fill_pose_msg(message, data, 100, missed, 123, calibrated)
      self.assertEqual(message.valid, calibrated and not missed)
