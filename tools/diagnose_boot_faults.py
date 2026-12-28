"""Read saved boot records locally while parked. Output fixed counters only.

PYTHONPATH=. python3 -B tools/diagnose_boot_faults.py
Counts are files with a marker, not unique boots or confirmed causes. A
manager restart can capture the same kernel messages more than once.
"""
import json
import re
from pathlib import Path

from cereal import log

BOOT_DIR = Path("/data/media/0/realdata/boot")
MAX_BYTES = 32 * 1024 * 1024
MARKERS = {
  "undervoltage_reason": rb"\b(?:poff|power[- ]off|shutdown) reason[^\n]{0,160}\buvlo\b",
  "kernel_panic": rb"kernel panic - not syncing",
  "watchdog_reset": rb"\bwatchdog (?:bite|reset|hard lockup)\b",
  "thermal_shutdown": rb"\bthermal shutdown\b|critical temperature reached",
  "out_of_memory": rb"\b(?:oom-kill:|out of memory: kill(?:ed)? process)",
  "usb_disconnect": rb"\busb [0-9.-]+: usb disconnect\b",
}
PATTERNS = {key: re.compile(pattern, re.I) for key, pattern in MARKERS.items()}


def kernel_records(boot):
  for entry in boot.pstore.entries:
    if entry.key.startswith(("console-", "dmesg-")):
      yield entry.value
  for entry in boot.commands.entries:
    if "journalctl" in entry.key:
      for line in entry.value.splitlines():
        if b"kernel: " in line:
          yield line


def summarize(directory):
  counts = dict(files_with_kernel_data=0, files_without_kernel_data=0, skipped=0, **dict.fromkeys(MARKERS, 0))
  for path in directory.iterdir():
    try:
      if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        counts["skipped"] += 1
        continue
      hits = set()
      seen = False
      for event in log.Event.read_multiple_bytes(path.read_bytes()):
        if event.which() == "boot":
          for data in kernel_records(event.boot):
            if data:
              seen = True
              hits.update(k for k, pattern in PATTERNS.items() if k not in hits and pattern.search(data))
      counts["files_with_kernel_data" if seen else "files_without_kernel_data"] += 1
      for key in hits:
        counts[key] += 1
    except Exception:
      # A partial or corrupt file must not leak a filename or decoder error.
      counts["skipped"] += 1
  return counts


if __name__ == "__main__":
  try:
    print(json.dumps(summarize(BOOT_DIR), sort_keys=True))
  except OSError:
    raise SystemExit("Boot records unavailable") from None
