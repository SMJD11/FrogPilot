#!/bin/bash
# Build in a fresh staging directory, never modify an upstream checkout or installed app.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
revision=f90e94946dc91846d6de5c09699e79d7d4149f0d
stage="$(mktemp -d)"
source_dir="$stage/jetlink"
derived="${JETLINK_DERIVED_DATA:-$stage/DerivedData}"
out="${1:-$PWD}/Jetlink Alpamayo.app"
if [[ -e "$out" ]]; then
  echo "Choose an output directory without an existing Jetlink Alpamayo.app" >&2
  exit 1
fi
echo "Staging source at $source_dir"
if [[ -n "${JETLINK_SOURCE:-}" ]]; then
  mkdir "$source_dir"
  git -C "$JETLINK_SOURCE" archive "$revision" | tar -xf - -C "$source_dir"
else
  git clone --no-checkout https://github.com/zoompilot/jetlink.git "$source_dir"
  git -C "$source_dir" checkout --detach "$revision"
fi
git -C "$source_dir" apply "$here/jetlink.patch"
cp "$here/Alpamayo.swift" "$source_dir/JetlinkKit/Sources/JetlinkServer/"
project="$source_dir/macos/Jetlink.xcodeproj"
mkdir -p "$project/project.xcworkspace/xcshareddata/swiftpm"
cp "$here/Package.resolved" "$project/project.xcworkspace/xcshareddata/swiftpm/"
xcodebuild -quiet -project "$project" -scheme Jetlink -configuration Release \
  -derivedDataPath "$derived" -destination 'platform=macOS,arch=arm64' -onlyUsePackageVersionsFromResolvedFile \
  build MARKETING_VERSION=0.11.2 CURRENT_PROJECT_VERSION=1 PRODUCT_BUNDLE_IDENTIFIER=local.frogpilot.JetlinkAlpamayo \
  ARCHS=arm64 CODE_SIGN_IDENTITY=- CODE_SIGNING_ALLOWED=YES JETLINK_UPDATE_FEED_URL= JETLINK_UPDATE_PUBLIC_KEY=
bundle="$stage/Jetlink Alpamayo.app"
ditto "$derived/Build/Products/Release/Jetlink.app" "$bundle"
cp "$here/worker.py" "$bundle/Contents/Resources/"
SIGN_IDENTITY=- bash "$source_dir/macos/scripts/sign.sh" "$bundle"
ditto "$bundle" "$out"
codesign --verify --deep --strict "$out"
echo "$out"
echo "Optional simulated USB smoke test: $here/smoke.sh $source_dir $derived"
