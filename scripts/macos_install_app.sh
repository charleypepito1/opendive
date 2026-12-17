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
