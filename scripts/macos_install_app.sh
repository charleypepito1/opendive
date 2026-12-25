#!/usr/bin/env bash
# Clean macOS app builder/installer for OpenDive (ai.opendive.overlay).
# Bundles opendive-apple-speech, signs with persistent "OpenDive Dev" cert,
# installs to /Applications/OpenDive.app, and deletes the duplicate target bundle
# so macOS LaunchServices & TCC never get stuck on stale ad-hoc CDHashes.

set -euo pipefail

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAURI_APP="$REPO_ROOT/apps/overlay-tauri"
BUNDLE_SRC="$TAURI_APP/src-tauri/target/release/bundle/macos/OpenDive.app"
HELPER_BIN="$TAURI_APP/src-tauri/target/apple-speech/opendive-apple-speech"
CAPTURE_SWIFT="$REPO_ROOT/scripts/macos_ram_capture.swift"
CAPTURE_BIN="$TAURI_APP/src-tauri/target/macos-capture/opendive-macos-capture"
OCR_SWIFT="$REPO_ROOT/scripts/macos_ram_ocr.swift"
OCR_BIN="$TAURI_APP/src-tauri/target/macos-ocr/opendive-macos-ocr"
HELPER_PLIST="$REPO_ROOT/scripts/macos_helper_info.plist"
DEST_APP="/Applications/OpenDive.app"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: macos_install_app.sh is for macOS only." >&2
  exit 1
fi

echo "[opendive] Building release OpenDive.app..."
(cd "$TAURI_APP" && cargo tauri build --bundles app)

if [[ -f "$HELPER_BIN" ]]; then
  cp -f "$HELPER_BIN" "$BUNDLE_SRC/Contents/MacOS/opendive-apple-speech"
  chmod +x "$BUNDLE_SRC/Contents/MacOS/opendive-apple-speech"
fi

PLIST_LINKER_FLAGS=()
if [[ -f "$HELPER_PLIST" ]]; then
  PLIST_LINKER_FLAGS=(-Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$HELPER_PLIST")
fi

if [[ -f "$CAPTURE_SWIFT" ]] && command -v swiftc >/dev/null 2>&1; then
  mkdir -p "$(dirname "$CAPTURE_BIN")"
  swiftc -O -parse-as-library -framework ScreenCaptureKit -framework CoreGraphics -framework ImageIO -framework UniformTypeIdentifiers "${PLIST_LINKER_FLAGS[@]}" "$CAPTURE_SWIFT" -o "$CAPTURE_BIN"
  cp -f "$CAPTURE_BIN" "$BUNDLE_SRC/Contents/MacOS/opendive-macos-capture"
  chmod +x "$BUNDLE_SRC/Contents/MacOS/opendive-macos-capture"
fi

if [[ -f "$OCR_SWIFT" ]] && command -v swiftc >/dev/null 2>&1; then
  mkdir -p "$(dirname "$OCR_BIN")"
  swiftc -O -parse-as-library -framework ScreenCaptureKit -framework Vision -framework CoreGraphics -framework Foundation "${PLIST_LINKER_FLAGS[@]}" "$OCR_SWIFT" -o "$OCR_BIN"
  cp -f "$OCR_BIN" "$BUNDLE_SRC/Contents/MacOS/opendive-macos-ocr"
  chmod +x "$BUNDLE_SRC/Contents/MacOS/opendive-macos-ocr"
fi

if bash "$REPO_ROOT/scripts/macos_self_sign.sh" --check-only >/dev/null 2>&1; then
  bash "$REPO_ROOT/scripts/macos_self_sign.sh" "$BUNDLE_SRC"
else
  echo "[opendive] Note: 'OpenDive Dev' cert missing; run scripts/macos_self_sign.sh --create-cert to persist TCC across rebuilds."
fi

pkill -f opendive-overlay || true
sleep 1.2
rm -rf "$DEST_APP"
cp -R "$BUNDLE_SRC" "$DEST_APP"
rm -rf "$BUNDLE_SRC"
echo "[opendive] Installed signed app to $DEST_APP (removed duplicate build bundle)."
open -n "$DEST_APP"
