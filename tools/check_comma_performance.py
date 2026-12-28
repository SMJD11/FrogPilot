"""Read-only two-minute AGNOS bench check. Keep the vehicle parked and disengaged.

Run from /data/openpilot with PYTHONPATH=. python3 -B - < check_comma_performance.py
No bench workload is started. Model timing is available only if modeld is already
publishing. The only message subscription is modelV2, for execution time only.
No log files, cameras, identifiers, route, or vehicle data are accessed.
"""
import math
import sys
import time
from pathlib import Path
from statistics import median

KGSL = Path('/sys/class/kgsl/kgsl-3d0')
THERMAL = Path('/sys/class/thermal')
CPU = Path('/sys/devices/system/cpu/cpufreq/policy4')


def numbers(path):
  try:
    values = tuple(map(int, path.read_text().split()))
    if values and min(values) >= 0:
      return values
  except (ValueError, OSError):
    pass
  return None


def value(path, divisor=1):
  values = numbers(path)
  return values[0] / divisor if values and len(values) == 1 else None


def utilization(before, after, elapsed_us):
  # gpu_clock_stats counts cumulative busy microseconds at each power level.
  # Reject absent, reset or incompatible counters instead of reporting 0%.
  if not before or not after or len(before) != len(after) or elapsed_us <= 0:
    return None
  if any(b < a for a, b in zip(before, after)):
    return None
  return min(100, 100 * (sum(after) - sum(before)) / elapsed_us)


def zones():
  result = {'CPU': [], 'GPU': []}
  for zone in THERMAL.glob('thermal_zone*'):
    try:
      name = (zone / 'type').read_text().strip()
    except OSError:
      continue
    if name in ('gpu0-usr', 'gpu1-usr'):
      result['GPU'].append(zone / 'temp')
    if name.startswith('cpu') and name.endswith(('-gold-usr', '-silver-usr')):
      result['CPU'].append(zone / 'temp')
  return result


def model_reader():
  try:
    if Path('cereal/messaging').is_dir():
      from cereal import messaging
    else:
      from openpilot.cereal import messaging
    sock = messaging.sub_sock('modelV2', conflate=False)
  except Exception:
    return None

  def read():
    for msg in messaging.drain_sock(sock):
      ms = msg.modelV2.modelExecutionTime * 1000
      if math.isfinite(ms) and ms > 0:
        yield ms
  return read


def stats(values):
  data = sorted(v for v in values if v is not None)
  if not data:
    return 'unavailable'
  return f'{data[0]:.1f} / {median(data):.1f} / {data[-1]:.1f}'


def summarize(samples, resets):
  print('Minimum / median / maximum over one-second samples')
  for key in ('GPU busy %', 'GPU MHz', 'CPU big cluster MHz', 'CPU C', 'GPU C'):
    print(key, stats(s[key] for s in samples))
  print('GPU busy samples available', sum(s['GPU busy %'] is not None for s in samples), 'of', len(samples))
  first, last = resets
  delta = int(last-first) if None not in resets and last >= first else 'unavailable'
  print('GPU reset count increase', delta)
  times = sorted(t for s in samples for t in s['model'])
  if not times:
    print('No model timings observed. This only measured background load.')
    return
  print('Model samples', len(times), 'median / p99 / maximum ms',
        f'{median(times):.1f} / {times[math.ceil(.99 * len(times)) - 1]:.1f} / {times[-1]:.1f}')
  print('Model calls over 50 ms', sum(t > 50 for t in times))
  for slow in (False, True):
    group = [s for s in samples if s['model'] and (max(s['model']) > 50) == slow]
    if group:
      print('Seconds with' if slow else 'Seconds without', 'a >50 ms call', len(group),
            'GPU busy %', stats(s['GPU busy %'] for s in group), 'GPU MHz', stats(s['GPU MHz'] for s in group))


def main():
  if not KGSL.is_dir():
    print('Run on the comma device. No KGSL counters found.')
    return 1
  read = model_reader()
  sensors = zones()
  samples = []
  first = value(KGSL / 'reset_count')
  prev = numbers(KGSL / 'gpu_clock_stats')
  then = time.monotonic_ns()
  for _ in range(120):
    timings = []
    for _ in range(5):
      time.sleep(.2)
      if read is not None:
        try:
          timings.extend(read())
        except Exception:
          print('Model subscription interrupted. Hardware sampling continues.')
          read = None
    counters = numbers(KGSL / 'gpu_clock_stats')
    now = time.monotonic_ns()
    sample = {'GPU busy %': utilization(prev, counters, (now-then)/1000),
              'GPU MHz': value(KGSL / 'gpuclk', 1e6),
              'CPU big cluster MHz': value(CPU / 'scaling_cur_freq', 1e3),
              'model': timings}
    prev, then = counters, now
    for name, paths in sensors.items():
      sample[name + ' C'] = max((x for p in paths if (x := value(p, 1000)) is not None), default=None)
    samples.append(sample)
  summarize(samples, (first, value(KGSL / 'reset_count')))
  return 0


if __name__ == '__main__':
  sys.exit(main())
