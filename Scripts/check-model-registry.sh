#!/bin/bash
# Fails the build when the model registry, THIRD_PARTY.md and the models in
# the app bundle do not fit the build flavor (CLAUDE.md, rule "Lizenzen").
#
# In Xcode: run as the last build phase of the app target. Uses the build
# settings LIVESPLAT_FLAVOR, TARGET_BUILD_DIR and
# UNLOCALIZED_RESOURCES_FOLDER_PATH.
#
# Standalone: Scripts/check-model-registry.sh appStore|research [bundle-dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/Packages/LiveSplatCore/Sources/LiveSplatCore/Models"

FLAVOR="${1:-${LIVESPLAT_FLAVOR:-}}"
if [[ -z "$FLAVOR" ]]; then
    echo "error: build flavor missing (argument or LIVESPLAT_FLAVOR)" >&2
    exit 1
fi

BUNDLE="${2:-}"
if [[ -z "$BUNDLE" && -n "${TARGET_BUILD_DIR:-}" && -n "${UNLOCALIZED_RESOURCES_FOLDER_PATH:-}" ]]; then
    BUNDLE="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
fi

# Compile the checker from the package's own sources, cached by content hash.
SOURCES=("$MODELS/ModelRegistry.swift" "$MODELS/RegistryValidator.swift" "$ROOT/Scripts/RegistryCheck/main.swift")
CACHE="${DERIVED_FILE_DIR:-${TMPDIR:-/tmp}/livesplat}/registry-check"
mkdir -p "$CACHE"
HASH="$(cat "${SOURCES[@]}" | shasum -a 256 | cut -c1-16)"
TOOL="$CACHE/registry-check-$HASH"
if [[ ! -x "$TOOL" ]]; then
    if command -v xcrun >/dev/null 2>&1; then
        # Build for the host, not for the iOS SDK of the surrounding build.
        SWIFTC=(xcrun --sdk macosx swiftc)
    else
        SWIFTC=(swiftc)
    fi
    env -u SDKROOT "${SWIFTC[@]}" -O -swift-version 6 -o "$TOOL" "${SOURCES[@]}"
fi

ARGS=(--registry "$MODELS/model-registry.json" --third-party "$ROOT/THIRD_PARTY.md" --flavor "$FLAVOR")
if [[ -n "$BUNDLE" ]]; then
    ARGS+=(--bundle "$BUNDLE")
fi
exec "$TOOL" "${ARGS[@]}"
