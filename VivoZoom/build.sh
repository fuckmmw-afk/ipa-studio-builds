#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out="${RUNNER_TEMP:-/tmp}/zoom"; mkdir -p "$out"
xcodebuild -quiet -project VivoZoom.xcodeproj -target VivoZoom -configuration Release -sdk iphoneos \
  SYMROOT="$out/build" OBJROOT="$out/obj" ARCHS=arm64 CODE_SIGNING_ALLOWED=NO DEBUG_INFORMATION_FORMAT=dwarf \
  COMPILER_INDEX_STORE_ENABLE=NO CURRENT_PROJECT_VERSION="${GITHUB_RUN_NUMBER:-1}" build
app="$out/build/Release-iphoneos/VivoCamera.app"
test -x "$app/VivoCamera"; test -d "$app/ZoomUNet.mlmodelc"; test -s "$app/Assets.car"; test -s "$app/DetailPlan.json"
for m in LiveSmall LiveLarge Sharp; do test -d "$app/$m.mlmodelc"; done
for i in 0 1 2 3 4 5; do test -d "$app/Detail$i.mlmodelc"; done
rm -rf "$out/Payload" dist; mkdir -p "$out/Payload" dist
cp -R "$app" "$out/Payload/"
(cd "$out" && zip -qry - Payload) > dist/VivoCamera.ipa
unzip -tq dist/VivoCamera.ipa; ls -l dist
