"""Read-only Mac view for simulator case 15. No connection to CARLA or the vehicle."""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time


def tail(path, length):
  with path.open("rb") as stream:
    stream.seek(max(0, path.stat().st_size - length * 4096))
    for line in deque(stream, length):
      try:
        yield json.loads(line)
      except (json.JSONDecodeError, UnicodeDecodeError):
        continue  # Concurrent writer or a partial leading line.


def decision(hold, accel):
  state = "HOLD" if hold else "    "
  return f"{state}  {accel:+.2f} m/s²"


def distance(m):
  return "—" if m is None else f"{m:.1f} m"


def snapshot(folder):
  files = list(folder.glob("case-15-*.jsonl"))
  reports = list(folder.glob("lexus-*.jsonl"))
  if not files:
    return "Waiting for a Springbock run"
  source = max(files)
  updated = source.stat().st_mtime
  age = time.time()-updated
  recent = list(tail(source,20))
  if not recent:
    return "Waiting for camera frames"
  r = recent[-1]
  signal = r.get("signal") or "—"
  light = "signal guard active" if r["red"] else "signal guard inactive"
  reference = r["reference"]
  a2 = f"frame {r['a2_frame']}" if r.get("a2_frame") is not None else "no fresh prediction"
  last = next((x for x in reversed(recent) if x["pulse"]),None)
  pulse = f"{('none','left','right')[last['pulse']]} at frame {last['frame']}" if last else "none in recent samples"
  status = "Stale sample" if age > 10 else "Latest sample"
  lines = [
    "CARLA     /     SPRINGBOCK + ALPAMAYO     /     CHEDDAR COMPARISON",
    f"{status}   {datetime.fromtimestamp(updated):%H:%M:%S}   {age:.0f}s ago     leg {r['leg']+1}    {r['fps']:.1f} fps",
    "",
    f"{r['live_status']}    {r['speed']*2.237:.1f} mph    gear {r['gear']}    {r['nav']}",
    f"Pedals    gas {r['actual_gas']:.0%}   brake {r['actual_brake']:.0%}     {light}",
    "",
    "Raw acceleration requests",
    "  Springbock    driving       " + decision(r["control"]["stop"],r["action"][1]),
    "  Cheddar       observing     " + decision(reference["stop"],reference["action"][1]),
    "",
    f"Alpamayo    {a2}    turn cue    {pulse}",
    f"Light       {signal}    stop line {distance(r['stop_distance'])}",
    f"Stop sign trigger {distance(r['sign_m'])}    car ahead {distance(r['lead_m'])}    nearest car {distance(r['nearest'])}",
    "",
    "Recent completed legs",
  ]
  for report in sorted(reports,reverse=True)[:4]:
    legs=[x for x in tail(report,12) if x.get("case")==15]
    if legs:
      for leg in legs[-5:]:
        lines.append(f"  {leg['leg']+1:>3}   {leg['scenario']:<12} {leg['distance_driven']:>6.1f} m    {leg['outcome']:<21} cues {leg['pulses']}")
      break
  lines.extend(["","Nearby signs and cars are observations. They cannot identify why a model stopped.",
                "Ctrl+C closes this view. Q in the Windows viewer ends the drive."])
  return "\n".join(lines)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("folder",type=Path)
  parser.add_argument("--watch",action="store_true")
  options = parser.parse_args()
  try:
    while True:
      print(("\033[2J\033[H" if options.watch else "")+snapshot(options.folder),flush=True)
      if not options.watch:
        break
      time.sleep(1.)
  except KeyboardInterrupt:
    pass
