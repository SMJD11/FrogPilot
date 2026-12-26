#!/bin/bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/Documents/FrogPilot"
export PYTHONPATH="$PWD"
exec "$HOME/Documents/alpamayo_mac_test/alpamayo1.5/mlx_venv/bin/python" -B -u -m tools.jetlink_macos.carla_mac "$folder/bridge-smoke" "$@"
