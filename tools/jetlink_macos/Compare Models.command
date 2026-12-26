#!/bin/bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/Documents/FrogPilot"
exec python3 -B tools/jetlink_macos/compare_drive.py "$folder" --watch
