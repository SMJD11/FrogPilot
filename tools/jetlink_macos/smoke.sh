#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
products="$2/Build/Products/Release"
testdir="${3:-$(mktemp -d)}"
mkdir -p "$testdir"
cp "$here/worker.py" "$testdir/"
swiftc -module-cache-path "$testdir/cache" -package-name jetlinkkit -module-name JetlinkServer -target arm64-apple-macosx15.0 \
  -I "$products" "$products"/{JetlinkKit,JetlinkLog,JetlinkONNX,JetlinkRegistry}.o \
  "$1"/JetlinkKit/Sources/JetlinkServer/*.swift "$here/Smoke.swift" -o "$testdir/bridge-smoke"
if [[ -n "${3:-}" ]]; then exit 0; fi
PYTHONPATH=. "${PYTHON:-python3}" -B "$here/smoke.py" "$testdir/bridge-smoke"
