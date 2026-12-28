import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import check_comma_performance as bench


class TestPerformance(unittest.TestCase):
  def test_busy_time(self):
    self.assertEqual(bench.utilization((0, 20), (250000, 500020), 1000000), 75)
    self.assertEqual(bench.utilization((20,), (20,), 1000000), 0)
    self.assertEqual(bench.utilization((0,), (1000001,), 1000000), 100)

  def test_missing_and_reset(self):
    for before, after in [(None, (0,)), ((0,), None), ((5, 10), (4, 100)), ((1,), (1, 2))]:
      self.assertIsNone(bench.utilization(before, after, 1000000))
    self.assertIsNone(bench.utilization((0,), (0,), 0))

  def test_missing_model(self):
    sample = {k: None for k in ('GPU busy %', 'GPU MHz', 'CPU big cluster MHz', 'CPU C', 'GPU C')}
    with redirect_stdout(io.StringIO()) as out:
      bench.summarize([{**sample, 'model': []}], (None, None))
    self.assertIn('only measured background load', out.getvalue())
    self.assertIn('GPU reset count increase unavailable', out.getvalue())

  def test_mock_bench(self):
    with tempfile.TemporaryDirectory() as d:
      p = Path(d)
      (p / 'gpuclk').write_text('675000000')
      (p / 'gpu_clock_stats').write_text('0 0')
      (p / 'reset_count').write_text('10')
      (p / 'scaling_cur_freq').write_text('2400000')
      z = p / 'thermal_zone0'
      z.mkdir()
      (z / 'type').write_text('gpu0-usr')
      (z / 'temp').write_text('65000')
      counter = iter(range(1, 121))
      tick = iter(range(1, 601))

      def reader():
        if next(tick) % 5:
          return []
        n = next(counter)
        (p / 'gpu_clock_stats').write_text(f'0 {750000*n}')
        if n == 60:
          (p / 'reset_count').write_text('11')
        return [40, 40, 40, 65 if n % 2 else 40]

      clock = iter(i*1000000000 for i in range(121))
      with patch.multiple(bench, KGSL=p, CPU=p, THERMAL=p, model_reader=lambda: reader), \
           patch.object(bench.time, 'sleep'), patch.object(bench.time, 'monotonic_ns', side_effect=lambda: next(clock)), \
           redirect_stdout(io.StringIO()) as out:
        self.assertEqual(bench.main(), 0)
      self.assertIn('GPU busy % 75.0 / 75.0 / 75.0', out.getvalue())
      self.assertIn('GPU reset count increase 1', out.getvalue())
      self.assertIn('GPU C 65.0', out.getvalue())
      self.assertIn('Model calls over 50 ms 60', out.getvalue())
      self.assertNotIn(d, out.getvalue())
