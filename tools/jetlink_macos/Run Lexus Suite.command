#!/bin/bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
echo "Lexus ES 350 simulator | All 7 cases will start when Lexus Tests.cmd pairs."
echo "Close other CARLA clients. Press Q in the Windows viewer to stop the queue."
exec "$folder/Start CARLA.command" --suite "$@"
