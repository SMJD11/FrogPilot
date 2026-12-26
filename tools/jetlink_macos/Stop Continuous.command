#!/bin/bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
touch "$folder/stop-drive"
echo "Stop requested for the current or queued continuous CARLA session."
