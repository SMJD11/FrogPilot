#!/bin/bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
clip="${1:-}"
if [[ -z "$clip" ]]; then
  clip="$(osascript -e 'POSIX path of (choose file with prompt "Choose a CARLA recording ZIP")')"
fi
exec "$folder/Start CARLA.command" --replay "$clip"
