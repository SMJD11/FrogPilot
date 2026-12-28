import io
import os
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cereal import log
from tools.diagnose_model_timing import CAMERAS, Timing, main, newest_drives, check_drive


def record(ms, name, valid=True, **fields):
  return log.Event.new_message(logMonoTime=ms * 1000000, valid=valid, **{name: fields}).to_bytes()


class TestTiming(unittest.TestCase):
  def test_older_build_handover_does_not_require_per_frame_source_bit(self):
    timing = Timing()
    timing.add(record(0, 'carState', canValid=False) + record(1, 'carState', canValid=True, accFaulted=True) +
               record(5, 'modelV2') + log.Event.new_message(logMonoTime=10_000_000, logMessage='jetlinkHandover').to_bytes() +
               log.Event.new_message(logMonoTime=20_000_000, sendcan=[]).to_bytes() +
               log.Event.new_message(logMonoTime=30_000_000, onroadEvents=[{'name': 'controlsInitializing'}]).to_bytes() +
               log.Event.new_message(logMonoTime=570_000_000, sendcan=[]).to_bytes())
    report = timing.alert_summary()
    self.assertEqual(report['remote model observed'], 'unconfirmed')
    self.assertTrue(report['ACC fault on first valid CAN sample'])
    self.assertEqual(report['controls initialization starts within 500 ms after handover'], 1)
    self.assertEqual(report['longest overlapping sendcan gap ms'], 550)

  def test_latest_three_split_storage_privacy_and_coverage(self):
    with tempfile.TemporaryDirectory() as tmp:
      roots = [Path(tmp) / sub for sub in ('base', 'hd')]
      def write(i, segment, name, stamp, data, root=0):
        directory = roots[root] / f'{i:08x}--abcdef1234--{segment}'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_bytes(data)
        os.utime(path, (stamp, stamp))
      for i in range(4):
        write(i, 0, 'rlog', 100-i, record(10, 'modelV2'))
      warning = record(30, 'controlsState', alertType='locationdTemporaryError/noEntry', alertText2='private')
      write(0, 2, 'qlog', 101, warning, 1)
      write(0, 3, 'rlog', 102, record(400, 'modelV2') + b'partial', 1)
      drives = newest_drives(roots)
      self.assertEqual(len(drives), 3)
      report = check_drive(drives[0], lambda: True)
      self.assertEqual(report['full segments'], 2)
      self.assertEqual(report['reduced segments'], 1)
      self.assertEqual(report['missing through last segment'], 1)
      self.assertEqual(report['partial tails'], 1)
      self.assertEqual(report['location starts s from first model frame'], [.02])
      self.assertNotIn('model gaps', report)
      for secret in ['abcdef1234', 'private', tmp]:
        self.assertNotIn(secret, str(report))
      with self.assertRaises(InterruptedError):
        check_drive(drives[0], lambda: False)

  def test_engagement_join_and_fallback_are_distinct(self):
    timing = Timing()
    timing.add(record(0, 'controlsState') + record(10, 'controlsState', enabled=True) +
               record(30, 'modelV2') + record(50, 'controlsState', alertType='locationdTemporaryError/noEntry'))
    first = timing.alert_summary()
    self.assertEqual(first['locationd alerts within 2 s after engagement'], 1)
    self.assertEqual(first['locationd alerts within 2 s after JetLink join'], 'unconfirmed')
    timing.add(record(80, 'modelV2', jetlinkActive=True) + record(3000, 'modelV2', jetlinkActive=True) +
               record(3050, 'modelV2') + record(3100, 'controlsState', alertType='accFaulted/immediateDisable'))
    summary = timing.alert_summary()
    self.assertEqual(summary['locationd alerts within 2 s after JetLink join'], 0)
    self.assertEqual(summary['cruise alerts within 2 s after local fallback'], 1)
    self.assertEqual(summary['cruise alerts within 2 s after engagement'], 0)

  def test_branch_and_catalog_are_separate_and_private(self):
    timing = Timing()
    self.assertEqual(timing.alert_summary()['recorded branch'], 'unknown')
    for i, commit in enumerate(('88bbbf4a00cad672c414bde3e1f9fac292377d72', 'ec144ae559ed8e407bc0a0daa78511502ff68f1e')):
      timing.add(record(i, 'initData', gitBranch='NTS-Oct31', gitCommit=commit, dongleId='private-token'))
      report = timing.alert_summary()
      self.assertEqual(report['recorded branch'], 'NTS-Oct31')
      self.assertEqual(report['catalog at recorded commit'], 'mixed or incomplete' if i else 'v18')
      self.assertNotIn(commit, str(report))
      self.assertNotIn('private-token', str(report))
    timing = Timing()
    timing.add(record(0, 'initData', gitBranch='private-token', gitCommit='private-token'))
    self.assertNotIn('private-token', str(timing.alert_summary()))
    self.assertEqual(timing.alert_summary()['catalog at recorded commit'], 'unknown')

  def test_communication_then_location_uses_pre_alert_mode(self):
    timing = Timing()
    def controls(ms, mode, alert='', enabled=True):
      return record(ms, 'controlsState', experimentalMode=mode, enabled=enabled, alertType=alert,
                    alertText2='liveTorqueParameters, private-token')
    timing.add(controls(10, False) + controls(30, False) + controls(40, True) +
               controls(50, True, 'commIssue/noEntry') + controls(60, True, 'commIssue/noEntry') +
               controls(80, False, 'locationdTemporaryError/softDisable', enabled=False) +
               controls(18000, True, 'locationdTemporaryError/noEntry') + controls(18010, False) +
               controls(18020, False, 'commIssueAvgFreq/softDisable'))
    report = timing.alert_summary()
    self.assertEqual(report['communication alert episodes'], 2)
    self.assertEqual(report['no-entry warnings naming liveTorqueParameters (episodes)'], 1)
    self.assertEqual(report['locationd alerts with communication warning in prior 10 s'], 1)
    self.assertEqual(report['locationd alerts while engaged with Experimental Mode on'], 1)
    self.assertEqual(report['locationd alerts disengaged or missing prior state'], 1)
    self.assertEqual(report['locationd alerts within 2 s after an engaged mode switch'], 1)
    self.assertEqual(report['communication alerts while engaged with Experimental Mode off'], 1)
    self.assertEqual(report['engaged seconds with Experimental Mode off'], .04)
    self.assertNotIn('private-token', str(report))

  def test_compare_preferences_and_alerts(self):
    with tempfile.TemporaryDirectory() as folder:
      paths = [Path(folder) / ('private-token' + str(i)) for i in range(2)]
      for i, model in enumerate([b'dark-souls_default', b'cheddar-model']):
        data = record(0, 'initData', params={'entries': [{'key': 'Model', 'value': model},
                                                        {'key': 'Other', 'value': b'private-token'}]})
        for k in (*CAMERAS, 'modelV2'):
          for frame in [0, 260, 261, 262]:
            if i and k == 'modelV2' and frame == 261:
              continue
            data += record(frame * 50, k, frameId=frame)
        data += record(13100, 'liveLocationKalman', inputsOK=not i, sensorsOK=True)
        if i:
          data += record(13101, 'gyroscope', timestamp=12900 * 1000000)
          data += record(13110, 'controlsState', alertType='locationdTemporaryError/noEntry')
        paths[i].write_bytes(data)
      with patch.object(sys, 'argv', ['test', *map(str, paths)]), redirect_stdout(io.StringIO()) as output:
        self.assertEqual(main(), 0)
      report = output.getvalue()
      self.assertNotIn('private-token', report)
      self.assertIn('Dark Souls | Cheddar Model', report)
      self.assertIn('locationd alert episodes in entire export 0 | 1', report)
      self.assertIn('model gaps 0 | 1', report)
      self.assertIn('alerts within 100 ms of sensor timestamp skew over 100 ms n/a | 1', report)

  def test_unrecognized_or_randomized_model_is_never_echoed(self):
    for randomizer in (b'0', b'1'):
      timing = Timing()
      timing.add(record(0, 'initData', params={'entries': [{'key': 'Model', 'value': b'private-token'},
                                                          {'key': 'ModelRandomizer', 'value': randomizer}]}))
      self.assertNotIn('private-token', str(timing.alert_summary()))
      self.assertIn('randomizer enabled' if randomizer == b'1' else 'unknown', timing.alert_summary().values())

  def test_alert_in_first_seconds_uses_only_preceding_samples(self):
    timing = Timing()
    timing.add(record(20, 'modelV2', frameId=1, modelExecutionTime=.068) +
               record(90, 'peripheralState', voltage=12500) +
               record(100, 'modelV2', frameId=3, modelExecutionTime=.044) +
               record(101, 'cameraOdometry', valid=False) +
               record(104, 'liveLocationKalman', inputsOK=False) +
               record(110, 'controlsState', alertType='locationdTemporaryError/softDisable') +
               record(111, 'peripheralState', voltage=9500) +
               record(120, 'controlsState', alertType='locationdTemporaryError/softDisable') +
               record(1500, 'controlsState', alertType='locationdTemporaryError/noEntry') +
               record(1501, 'liveLocationKalman', inputsOK=False, sensorsOK=False))
    results = timing.alert_summary()
    self.assertEqual(results['locationd alert episodes in entire export'], 2)
    self.assertEqual(results['alerts within 100 ms of a model gap'], 1)
    self.assertEqual(results['median inference before those gaps ms'], 68)
    self.assertEqual(results['alerts within 100 ms of invalid camera odometry'], 1)
    self.assertEqual(results['alerts within 100 ms of unhealthy motion sensors'], 0)
    self.assertEqual(results['minimum device voltage V within 1 s before alerts'], 12.5)
    self.assertEqual(results['highest thermal status code within 1 s before alerts'], 'unavailable')

  def test_gap_and_incomplete_tail(self):
    timing = Timing()
    for camera in CAMERAS:
      timing.add(b''.join(record(i * 50, camera, frameId=i) for i in range(244)))
    timing.add(record(12150, 'modelV2', frameId=243, modelExecutionTime=.044) +
               record(12151, 'cameraOdometry', valid=False) +
               record(12152, 'liveLocationKalman', inputsOK=False) + b'abc')
    timing.add(record(12050, 'modelV2', frameId=241, modelExecutionTime=.069) +
               record(5000, 'cameraOdometry', valid=False))
    result = timing.summary()
    self.assertEqual(result['model gaps preceded by >50 ms inference'], 1)
    self.assertEqual(result['roadCameraState skipped frames'], 0)
    self.assertEqual(result['cameraOdometry invalid messages'], 1)
    self.assertEqual(result['location inputs failed (samples)'], 1)
    self.assertEqual(result['segments with incomplete tail'], 1)

  def test_archive_output(self):
    data = record(0, 'initData', dongleId='private-token')
    for k in (*CAMERAS, 'modelV2'):
      data += record(0, k, frameId=0) + record(13000, k, frameId=260) + record(14000, k, frameId=280)
    data += record(14000, 'liveLocationKalman', inputsOK=True)
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'private-token.tar'
      with tarfile.open(path, 'w') as archive:
        entry = tarfile.TarInfo('private-token/rlog')
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
      with patch.object(sys, 'argv', ['test', str(path)]), redirect_stdout(io.StringIO()) as output:
        self.assertEqual(main(), 0)
      self.assertNotIn('private-token', output.getvalue())
      self.assertIn('model gaps 0', output.getvalue())
      self.assertIn('modelV2 excluded discontinuities 1', output.getvalue())

  def test_missing_path_is_private(self):
    with patch.object(sys, 'argv', ['test', 'private-token']), redirect_stdout(io.StringIO()) as output:
      self.assertEqual(main(), 1)
    self.assertNotIn('private-token', output.getvalue())


if __name__ == '__main__':
  unittest.main()
