#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dd=$(mktemp -d)
trap 'rm -rf "$dd"' EXIT
for model in Models/*.mlpackage; do mkdir -p "$model/Data/com.apple.CoreML/weights"; done
cat Sources/ResponseDisplay.swift Tests/Display.swift > "$dd/Display.swift"
xcrun swift "$dd/Display.swift"
cat Sources/Journal.swift Tests/Journal.swift > "$dd/JournalTest.swift"
xcrun swift "$dd/JournalTest.swift"
xcrun swift Tests/Check.swift
cp ../GANTests/Compare.swift "$dd/main.swift"
xcrun swiftc -O "$dd/main.swift" ../GANTests/Fusion.swift Sources/GANFrame.swift -o "$dd/parity"
(cd ../GANTests && "$dd/parity")
xcodebuild -project VivoCamera.xcodeproj -scheme VivoCamera -configuration Release -destination 'generic/platform=iOS' -derivedDataPath "$dd" CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" CURRENT_PROJECT_VERSION="${GITHUB_RUN_NUMBER:-1}" build
mkdir -p "$dd/Payload"
app="$dd/Payload/VivoCamera.app"
ditto "$dd/Build/Products/Release-iphoneos/VivoCamera.app" "$app"
test -x "$app/VivoCamera"
plutil -lint "$app/Info.plist"
test "$(plutil -extract CFBundleShortVersionString raw "$app/Info.plist")" = "0.2.${GITHUB_RUN_NUMBER:-1}"
plutil -extract CFBundleIcons.CFBundlePrimaryIcon.CFBundleIconName raw "$app/Info.plist" | grep -qx AppIcon
test -s "$app/Assets.car"
lipo "$app/VivoCamera" -verify_arch arm64
for model in Models/{VivoCNR,VivoGAN,VivoViT}.mlpackage; do test -d "$app/$(basename "$model" .mlpackage).mlmodelc"; done
for profile in base highratio; do
  test -s "$app/SD/$profile/plan.json"
  test "$(find "$app/SD/$profile" -name "*.mlmodelc" | wc -l)" -eq 40
done
test ! -e "$app/embedded.mobileprovision"
test ! -e "$app/_CodeSignature"
mkdir -p dist
ditto -c -k --norsrc --keepParent "$dd/Payload" dist/VivoCamera.ipa
cd dist
unzip -tq VivoCamera.ipa
shasum -a 256 VivoCamera.ipa > SHA256.txt
