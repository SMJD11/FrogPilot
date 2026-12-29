"""Offline timing check for a full-rate FrogPilot rlog or The Pond rlog.tar.

Run with PYTHONPATH=. python3 tools/diagnose_model_timing.py FILE [SECOND_FILE]
using a Python environment with pycapnp. Reads one segment at a time, without
extracting files. On the parked device, --latest-three checks local storage
and reports only known labels, counts and relative timing. A reduced qlog
can identify a recorded warning but cannot establish frame-level timing.
"""
import json
import re
import struct
import sys
import tarfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

from cereal import log

WARMUP_NS = 12_000_000_000
MAX_SEGMENT = 512 * 1024 * 1024
CAMERAS = ('roadCameraState', 'wideRoadCameraState')
CHAIN = ('cameraOdometry', 'liveCalibration', 'liveDelay', 'liveTorqueParameters')
# Labels only. Both October branches span more than one catalog revision.
KNOWN_BRANCHES = {'NTS-Oct31', 'NTS-Oct31-JL', 'NTS-Oct31-Alpa', 'NTS-Oct31-JetLink-Alpamayo', 'FrogPilot'}
# MODEL_LIST_VERSION at each verified commit, independent of the branch name.
CATALOG_BY_COMMIT = {
  '6609781916bfd20ccdad37c3069929efec0cdf5a': 'v20',
  '88bbbf4a00cad672c414bde3e1f9fac292377d72': 'v18',
  '6999a288676a329b60481f628f3ba06c2e96dacb': 'v18',
  '9411a8e5849c55c3ed0ea25f7aa59285733fee0f': 'v18',
  'a7cf1c574d2fbfd97fe3390602905fd24ab6799b': 'v18',
  '9725fe177b295d9f38008bbf74c2baa0a80adbfb': 'v18',
  'b8eba32bbe7f1bf59d12966c9d02dbcc02b5ecb4': 'v18',
  'b3166bd6afede15a374009eb76e8c58ec795596c': 'v18',
  '5d15ae4b498a6615df3a41b3eda2196b8cbd8964': 'v18',
  '2910d66e6adce29f23caaedd105d3876f8b76ade': 'v18',
  'ec144ae559ed8e407bc0a0daa78511502ff68f1e': 'v20',
  'd3206487911ded918fb23d8705c5f21ce9440da8': 'v20',
  'fce433a9cac9c5fd6c07a290944dad3403c5f21f': 'v20',
}

# Display labels from the v18/v20 catalogs and the local NTS entry.
KNOWN_MODELS = {
  b'alabama': 'Alabama',
  b'cd210-model': 'CD210 model',
  b'certified-herbalist': 'Certified Herbalist',
  b'cheddar-model': 'Cheddar Model',
  b'crumbly-cheddar-model': 'Crumbly Cheddar Model',
  b'dark-souls': 'Dark Souls',
  b'down-to-ride': 'Down to Ride',
  b'dragon-rider': 'Dragon Rider',
  b'duck-amigo': 'Duck Amigo',
  b'filet-o-fish': 'Filet-O-Fish',
  b'firehose': 'Firehose',
  b'frankenweenie': 'Frankenweenie',
  b'kerrygold': 'Kerrygold',
  b'last-horizon': 'Last Horizon',
  b'liquid-crystal': 'Liquid Crystal',
  b'los-angeles': 'Los Angeles',
  b'macrostiff': 'MacroStiff',
  b'national-public-radio': 'National Public Radio',
  b'nevada': 'Nevada',
  b'north-america': 'North America',
  b'north-dakota': 'North Dakota',
  b'north-nevada': 'North Nevada',
  b'not-too-shabby': 'Not Too Shabby',
  b'notre-dame': 'Notre Dame',
  b'null-pointer': 'Null Pointer',
  b'pop-model': 'POP Model',
  b'postal-service': 'Postal Service',
  b'radical-turtle': 'Radical Turtle',
  b'recertified-herbalist': 'Recertified Herbalist',
  b'sc-driving': 'SC driving',
  b'secret-good-openpilot': 'SecretGoodOpenpilot',
  b'smoked-cheddar-model': 'Smoked Cheddar Model',
  b'space-lab': 'Space Lab',
  b'steam-powered': 'Steam Powered',
  b'the-cool-peoples-model': "The Cool People's Model",
  b'tomb-raider': 'Tomb Raider',
  b'vegan-filet-o-fish': 'Vegan Filet-O-Fish',
  b'vegetarian-filet-o-fish': 'Vegetarian Filet-O-Fish',
  b'wd-40': 'WD-40',
  b'wmi-model': 'WMI model',
}


def recent(times, t, ms):
  """Index of the last sample in the lookback window, never a future sample."""
  i = bisect_right(times, t) - 1
  return i if i >= 0 and t - times[i] <= ms * 1_000_000 else None


def episodes(samples):
  ordered = sorted(samples)
  return [t for i, t in enumerate(ordered) if not i or t - ordered[i-1] > 250_000_000]


def complete_records(data):
  """A recorder shutdown can leave a partial Cap'n Proto message at EOF."""
  pos = 0
  while pos + 8 <= len(data):
    count = struct.unpack_from('<I', data, pos)[0] + 1
    if count > 512:
      raise ValueError('invalid segment table')
    if pos + 4 * (count + 1) > len(data):
      break
    words = sum(struct.unpack_from(f'<{count}I', data, pos + 4))
    end = pos + 8 * ((count + 2) // 2 + words)
    if end > len(data):
      break
    pos = end
  return pos


def segments(path):
  if tarfile.is_tarfile(path):
    with tarfile.open(path, 'r:*') as archive:
      for entry in archive:
        if entry.isfile() and Path(entry.name).name == 'rlog':
          if entry.size > MAX_SEGMENT:
            raise ValueError('oversized segment')
          with archive.extractfile(entry) as stream:
            yield stream.read()
  else:
    if path.stat().st_size > MAX_SEGMENT:
      raise ValueError('oversized segment')
    yield path.read_bytes()


class Timing:
  def __init__(self):
    self.frames = defaultdict(list)
    self.invalid = defaultdict(list)
    self.location = []
    self.alerts = []
    self.comm_alerts = []
    self.modes = []
    self.model_sources = []
    self.cruise_alerts = []
    self.torque_mentions = []
    self.sensor_faults = []
    self.sensor_skew = []
    self.volts = []
    self.thermal = []
    self.partial = 0
    self.model_settings = set()
    self.branches = set()
    self.catalogs = set()
    self.control_init = False
    self.init_reentries = []
    self.handover_events = []
    self.send_gaps = []
    self.last_send = None
    self.first_valid_acc_fault = None

  def add(self, data):
    end = complete_records(data)
    self.partial += int(end < len(data))
    for event in log.Event.read_multiple_bytes(data[:end]):
      kind = event.which()
      if kind == 'initData':
        header = event.initData
        self.branches.add(header.gitBranch if header.gitBranch in KNOWN_BRANCHES else 'unknown')
        self.catalogs.add(CATALOG_BY_COMMIT.get(header.gitCommit, 'unknown'))
        # A saved preference can differ from the running model after fallback.
        # Never print raw params or use an unrecognized value as a label.
        settings = {p.key: p.value for p in event.initData.params.entries if p.key in ('Model', 'ModelRandomizer')}
        if settings.get('ModelRandomizer') == b'1':
          self.model_settings.add('randomizer enabled')
        elif bname := settings.get('Model'):
          self.model_settings.add(KNOWN_MODELS.get(bname.removesuffix(b'_default'), 'unknown'))
      elif kind in CAMERAS or kind == 'modelV2':
        msg = getattr(event, kind)
        ms = msg.modelExecutionTime * 1000 if kind == 'modelV2' else 0
        self.frames[kind].append((event.logMonoTime, msg.frameId, ms))
        if kind == 'modelV2' and event.valid:
          self.model_sources.append((event.logMonoTime, getattr(msg, 'jetlinkActive', False)))
      elif kind in CHAIN and not event.valid:
        self.invalid[kind].append(event.logMonoTime)
      elif kind == 'liveLocationKalman':
        self.location.append((event.logMonoTime, event.liveLocationKalman.inputsOK))
        if not event.liveLocationKalman.sensorsOK:
          self.sensor_faults.append(event.logMonoTime)
      elif kind == 'controlsState':
        state = event.controlsState
        if event.valid:
          self.modes.append((event.logMonoTime, state.experimentalMode, state.enabled))
        if state.alertType.startswith('locationdTemporaryError/'):
          self.alerts.append(event.logMonoTime)
        elif state.alertType.startswith(('accFaulted/', 'cruiseMismatch/')):
          self.cruise_alerts.append(event.logMonoTime)
        elif state.alertType.startswith(('commIssue/', 'commIssueAvgFreq/')):
          self.comm_alerts.append(event.logMonoTime)
          if state.alertType == 'commIssue/noEntry' and 'liveTorqueParameters' in state.alertText2.split(', '):
            self.torque_mentions.append(event.logMonoTime)
      elif kind in ('accelerometer', 'gyroscope'):
        if not event.valid:
          self.sensor_faults.append(event.logMonoTime)
        elif abs(event.logMonoTime - getattr(event, kind).timestamp) > 100_000_000:
          self.sensor_skew.append(event.logMonoTime)
      elif kind == 'carState':
        if not event.valid:
          self.invalid[kind].append(event.logMonoTime)
        elif self.first_valid_acc_fault is None and event.carState.canValid:
          self.first_valid_acc_fault = event.carState.accFaulted
      elif kind == 'onroadEvents':
        initializing = any(str(a.name) == 'controlsInitializing' for a in event.onroadEvents)
        if initializing and not self.control_init and self.frames['modelV2']:
          self.init_reentries.append(event.logMonoTime)
        self.control_init = initializing
      elif kind == 'logMessage' and 'jetlinkHandover' in event.logMessage:
        # Earlier builds had a transition event but no per-frame source bit.
        self.handover_events.append(event.logMonoTime)
      elif kind == 'sendcan':
        if self.last_send is not None and event.logMonoTime - self.last_send > 100_000_000:
          self.send_gaps.append((self.last_send, event.logMonoTime))
        self.last_send = event.logMonoTime
      elif kind == 'peripheralState' and event.valid and 0 < event.peripheralState.voltage < 30000:
        self.volts.append((event.logMonoTime, event.peripheralState.voltage / 1000))
      elif kind == 'deviceState' and event.valid:
        self.thermal.append((event.logMonoTime, event.deviceState.thermalStatus.raw))

  def alert_summary(self):
    # Include the start of the export. A selected minute may start mid-drive.
    alerts = episodes(self.alerts)
    comm = episodes(self.comm_alerts)
    def label(values):
      return next(iter(values), 'unknown') if len(values) <= 1 else 'mixed or incomplete'

    results = {'recorded branch': label(self.branches),
               'catalog at recorded commit': label(self.catalogs),
               'saved model preference (actual runner unverified)': label(self.model_settings),
               'locationd alert episodes in entire export': len(alerts),
               'communication alert episodes': len(comm),
               'no-entry warnings naming liveTorqueParameters (episodes)': len(episodes(self.torque_mentions))}
    modes = sorted(self.modes)
    stamps = [t for t, _, _ in modes]
    switches = []
    engagements = []
    enabled_ns = [0, 0]
    for (prev, prev_mode, enabled), (t, mode, engaged) in zip(modes, modes[1:]):
      if not enabled and engaged and 0 < t - prev <= 100_000_000:
        engagements.append(t)
      if enabled and engaged and 0 < t - prev <= 100_000_000:
        enabled_ns[prev_mode] += t - prev
        if mode != prev_mode:
          switches.append(t)
    for mode, label in enumerate(('off', 'on')):
      results['engaged seconds with Experimental Mode ' + label] = round(enabled_ns[mode] / 1e9, 2)
    results['Experimental Mode switches while engaged'] = len(switches)
    # Old logs have no source bit. A zero alone cannot prove local operation.
    sources = sorted(self.model_sources)
    remote_seen = any(remote for _, remote in sources)
    results['remote model observed'] = 'yes' if remote_seen else 'unconfirmed'
    results['ACC fault on first valid CAN sample'] = self.first_valid_acc_fault
    transitions = sorted(self.handover_events)
    results['JetLink handover log messages'] = len(transitions)
    reentries = [t for t in self.init_reentries if recent(transitions, t, 500) is not None]
    results['controls initialization starts within 500 ms after handover'] = len(reentries)
    gaps = [end - start for start, end in self.send_gaps if any(start-20_000_000 <= t <= end for t in reentries)]
    results['sendcan gaps over 100 ms overlapping those starts'] = len(gaps)
    if gaps:
      results['longest overlapping sendcan gap ms'] = round(max(gaps) / 1e6)
    joins, returns = [], []
    for (prev, was_remote), (t, remote) in zip(sources, sources[1:]):
      if was_remote != remote and 0 < t - prev <= 250_000_000:
        (joins if remote else returns).append(t)
    cruise = episodes(self.cruise_alerts)
    results['cruise fault or mismatch alert episodes'] = len(cruise)
    for kind, starts in [('locationd', alerts), ('cruise', cruise)]:
      for name, ticks in [('engagement', engagements), ('JetLink join', joins), ('local fallback', returns)]:
        results[f'{kind} alerts within 2 s after {name}'] = (
          sum(recent(ticks, t, 2000) is not None for t in starts)
          if remote_seen or name == 'engagement' else 'unconfirmed')
    for label, starts in [('communication', comm), ('locationd', alerts)]:
      # Use the preceding valid sample to avoid counting a resulting disengagement.
      prior = [modes[i] for t in starts if (i := recent(stamps, t - 1, 100)) is not None]
      for mode, name in enumerate(('off', 'on')):
        results[f'{label} alerts while engaged with Experimental Mode {name}'] = sum(e and m == mode for _, m, e in prior)
      results[f'{label} alerts disengaged or missing prior state'] = len(starts) - sum(e for _, _, e in prior)
      results[f'{label} alerts within 2 s after an engaged mode switch'] = sum(recent(switches, t - 1, 2000) is not None for t in starts)
    comm_samples = sorted(self.comm_alerts)
    results['locationd alerts with communication warning in prior 10 s'] = sum(recent(comm_samples, t - 1, 10000) is not None for t in alerts)
    if not alerts:
      return results
    model = sorted(self.frames['modelV2'])
    gaps = [(b[0], a[2]) for a, b in zip(model, model[1:]) if 0 < b[0]-a[0] < 500_000_000 and b[1] > a[1]+1]
    gap_times = [t for t, _ in gaps]
    times = [gaps[i][1] for t in alerts if (i := recent(gap_times, t, 100)) is not None]
    results['alerts within 100 ms of a model gap'] = len(times)
    results['alerts without a model gap in prior 100 ms'] = len(alerts) - len(times)
    if times:
      results['median inference before those gaps ms'] = round(median(times), 2)
    for label, samples in [('invalid camera odometry', self.invalid['cameraOdometry']),
                           ('bad localization inputs', [t for t, ok in self.location if not ok]),
                           ('invalid car state', self.invalid['carState']),
                           ('invalid live torque parameters', self.invalid['liveTorqueParameters']),
                           ('sensor timestamp skew over 100 ms', self.sensor_skew),
                           ('unhealthy motion sensors', self.sensor_faults)]:
      ordered = sorted(samples)
      results['alerts within 100 ms of ' + label] = sum(recent(ordered, t, 100) is not None for t in alerts)
    calibration = sorted(self.invalid['liveCalibration'])
    results['alerts within 350 ms of invalid calibration'] = sum(recent(calibration, t, 350) is not None for t in alerts)
    for label, readings, aggregate in [('minimum device voltage V', self.volts, min),
                                       ('highest thermal status code', self.thermal, max)]:
      values = sorted(readings)
      stamps = [t for t, _ in values]
      matched = [values[i][1] for t in alerts if (i := recent(stamps, t, 1000)) is not None]
      results[label + ' within 1 s before alerts'] = aggregate(matched) if matched else 'unavailable'
    return results

  def summary(self, warmup_ns=WARMUP_NS):
    if not self.location or not all(self.frames[k] for k in (*CAMERAS, 'modelV2')):
      raise ValueError('need full-rate logs')
    start = min(min(rows)[0] for rows in self.frames.values()) + warmup_ns
    rows = sorted(row for row in self.frames['modelV2'] if row[0] >= start)
    if len(rows) < 2:
      raise ValueError('too short')
    times = sorted(r[2] for r in rows)
    results = {'segments with incomplete tail': self.partial,
               'model frames analyzed': len(rows),
               'median inference ms': round(median(times), 2),
               'p99 inference ms': round(times[int(.99 * len(times))], 2),
               'inferences over 60 ms per 1000 frames': round(1000 * sum(ms > 60 for ms in times) / len(times), 2),
               'inferences over 50 ms': sum(ms > 50 for ms in times)}
    for kind in (*CAMERAS, 'modelV2'):
      ordered = sorted(r for r in self.frames[kind] if r[0] >= start)
      # Exclude discontinuities between nonadjacent segments or across restarts.
      pairs = [(a, b) for a, b in zip(ordered, ordered[1:]) if 0 < b[0] - a[0] < 500_000_000 and b[1] > a[1]]
      results[kind + ' excluded discontinuities'] = max(0, len(ordered) - 1 - len(pairs))
      gaps = [(a, b) for a, b in pairs if b[1] != a[1] + 1]
      results[kind + ' skipped frames'] = sum(b[1] - a[1] - 1 for a, b in gaps)
      if kind == 'modelV2':
        results['model gaps'] = len(gaps)
        results['model gaps per 1000 consecutive pairs checked'] = round(1000 * len(gaps) / len(pairs), 2) if pairs else 'unavailable'
        results['model gaps preceded by >50 ms inference'] = sum(a[2] > 50 for a, b in gaps)
        results['model gaps preceded by >60 ms inference'] = sum(a[2] > 60 for a, b in gaps)
        if gaps:
          results['median inference before gap ms'] = round(median(a[2] for a, b in gaps), 2)
    for kind in CHAIN:
      results[kind + ' invalid messages'] = sum(t >= start for t in self.invalid[kind])
    results['location inputs failed (samples)'] = sum(t >= start and not ok for t, ok in self.location)
    return results


def analyze(path):
  timing = Timing()
  for data in segments(path):
    timing.add(data)
  try:
    results = timing.summary()
    warmup = 'excluded'
  except ValueError:
    results = timing.summary(warmup_ns=0)
    warmup = 'included'
  return timing.alert_summary(), {'first 12 seconds of timing data': warmup, **results}


def newest_drives(roots):
  # The Pond groups by the route prefix, including split storage roots.
  routes = defaultdict(dict)
  for root in roots:
    for directory in root.glob('*--*--*'):
      match = re.fullmatch(r'([0-9a-f]{8}--[0-9a-f]{10})--(\d+)', directory.name)
      if not match or directory.is_symlink() or not directory.is_dir():
        continue
      segment = routes[match[1]].setdefault(int(match[2]), {})
      for name in ('rlog', 'qlog'):
        path = directory / name
        if not path.is_symlink() and path.is_file() and path.stat().st_size:
          segment.setdefault(name, path)
  # Only compare log mtimes. Opening the UI can update the directory mtime.
  def latest(route):
    return max((p.stat().st_mtime_ns for part in route.values() for p in part.values()), default=0)
  return sorted(routes.values(), key=latest, reverse=True)[:3]


def check_drive(route, parked):
  timing = Timing()
  full = reduced = failed = 0
  for number in sorted(route):
    if not parked():
      raise InterruptedError
    part = route[number]
    path = part.get('rlog') or part.get('qlog')
    if path is None:
      continue
    try:
      if path.stat().st_size > MAX_SEGMENT:
        raise ValueError
      timing.add(path.read_bytes())
      if 'rlog' in part:
        full += 1
      else:
        reduced += 1
    except Exception:
      failed += 1
  report = {'full segments': full, 'reduced segments': reduced, 'unreadable': failed,
            'missing through last segment': max(route) + 1 - full - reduced - failed,
            'partial tails': timing.partial}
  if full + reduced:
    if reduced:
      report.update({key + ' episodes observed (incomplete sampling)': len(episodes(samples))
                     for key, samples in [('location', timing.alerts), ('communication', timing.comm_alerts),
                                          ('cruise', timing.cruise_alerts)]})
    else:
      report.update(timing.alert_summary())
    rows = sorted(timing.frames['modelV2'])
    if rows:
      start = rows[0][0]
      report['observed model span s'] = round((rows[-1][0]-start)/1e9, 1)
      for key, samples in [('location', timing.alerts), ('communication', timing.comm_alerts), ('cruise', timing.cruise_alerts)]:
        report[key + ' starts s from first model frame'] = [round((t-start)/1e9, 2) for t in episodes(samples)[:20]]
    if full and not reduced:
      try:
        report.update(timing.summary(warmup_ns=0))
      except ValueError:
        report['timing'] = 'insufficient coverage'
  return report


def latest_three():
  roots = [Path('/data/media/0') / name for name in ('realdata', 'realdata_HD', 'realdata_konik')]
  def parked():
    return (Path('/data/params/d/IsOffroad').read_bytes() == b'1' and
            Path('/data/params/d/IsOnroad').read_bytes() == b'0')
  try:
    if not parked():
      raise InterruptedError
    drives = newest_drives(roots)
    print(json.dumps({'available': len(drives)}), flush=True)
    for i, route in enumerate(drives, 1):
      print(json.dumps({'newest first': i, **check_drive(route, parked)}), flush=True)
  except InterruptedError:
    print('Paused because offroad status is unconfirmed')
    return 1
  except Exception:
    print('Unable to read stored drive data')
    return 1
  return 0


def main():
  if sys.argv[1:] == ['--latest-three']:
    return latest_three()
  if len(sys.argv) not in (2, 3):
    print('Supply one or two full-rate log files or The Pond full logs archives.')
    return 2
  try:
    reports = [analyze(Path(arg)) for arg in sys.argv[1:]]
  except Exception:
    # File paths and decoder errors can include sensitive log contents.
    print('Unable to read full-rate logs. Use raw rlog data from a single drive.')
    return 1
  if len(reports) == 2:
    print('Columns in selection order    First | Second')
  for title, columns in zip(('Alert checks for entire export', 'Timing statistics'), zip(*reports)):
    print(title)
    for label in dict.fromkeys(k for column in columns for k in column):
      print(label, ' | '.join(str(column.get(label, 'n/a')) for column in columns))
  return 0


if __name__ == '__main__':
  sys.exit(main())
