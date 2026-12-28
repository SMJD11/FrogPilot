import tempfile
import unittest
from pathlib import Path

from cereal import log
from tools.diagnose_boot_faults import MARKERS, summarize


class TestBootFaults(unittest.TestCase):
  def test_only_allowlisted_counters_once_per_file(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      event = log.Event.new_message(boot={
        "launchLog": "private kernel panic - not syncing",
        "pstore": {"entries": [
          {"key": "console-ramoops-0", "value": b"POFF reason: UVLO\nPOFF reason: UVLO"},
          {"key": "pmsg-ramoops-0", "value": b"watchdog reset"},
        ]},
        "commands": {"entries": [
          {"key": "journalctl", "value": b"private kernel: Out of memory: Killed process 123\napp: thermal shutdown"},
          {"key": "unrelated", "value": b"watchdog reset"},
        ]},
      })
      (root / "private").write_bytes(event.to_bytes())
      (root / "empty").write_bytes(log.Event.new_message(boot={}).to_bytes())
      (root / "link").symlink_to(root / "private")
      counts = summarize(root)
      expected = dict.fromkeys(MARKERS, 0)
      expected.update(undervoltage_reason=1, out_of_memory=1, files_with_kernel_data=1,
                      files_without_kernel_data=1, skipped=1)
      self.assertEqual(counts, expected)
