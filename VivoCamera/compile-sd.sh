#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for profile in base highratio; do
  src="../SDTests/Programs/$profile"
  dst="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/SD/$profile"
  mkdir -p "$dst"
  cp "$src/plan.json" "$dst/"
  for m in "$src"/SD*.mlpackage; do
    xcrun coremlcompiler compile "$m" "$dst"
    test -d "$dst/$(basename "$m" .mlpackage).mlmodelc"
  done
  for m in encoder decoder; do
    xcrun coremlcompiler compile "../SDTests/${profile}_$m.mlpackage" "$dst"
    mv "$dst/${profile}_$m.mlmodelc" "$dst/$m.mlmodelc"
  done
  test "$(find "$dst" -maxdepth 1 -name '*.mlmodelc' | wc -l)" -eq 40
done
