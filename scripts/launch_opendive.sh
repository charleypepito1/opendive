#!/usr/bin/env bash
# One-command launcher for the OpenDive desktop app (macOS & Linux).
# Bootstraps Python (.venv via uv sync), builds the Rust Tauri release binary
# on first run (or with --rebuild), and launches OpenDive.

set -euo pipefail

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAURI_DIR="$REPO_ROOT/apps/overlay-tauri/src-tauri"
BIN_PATH="$TAURI_DIR/target/release/opendive-overlay"
VENV_DAEMON="$REPO_ROOT/.venv/bin/opendive"

REBUILD=0
PASS_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --no-audio) export OPENDIVE_NO_AUDIO=1 ;;
    --dry-run) export OPENDIVE_DRY_RUN=1 ;;
    -h|--help)
      cat <<EOF
Usage: $(basename "$0") [--rebuild] [--no-audio] [--dry-run]

Builds (if needed) and launches the OpenDive desktop overlay app.
  --rebuild   Force cargo build --release before launching
  --no-audio  Launch daemon without audio capture (OPENDIVE_NO_AUDIO=1)
  --dry-run   Launch daemon in dry-run mode (OPENDIVE_DRY_RUN=1)
EOF
      exit 0
      ;;
    *) PASS_ARGS+=("$arg") ;;
  esac
done

if [[ ! -x "$VENV_DAEMON" ]]; then
  command -v uv >/dev/null 2>&1 || {
    echo "Error: 'uv' is required to bootstrap Python dependencies (https://docs.astral.sh/uv/)." >&2
    exit 1
  }
  echo "[opendive] Bootstrapping Python environment via 'uv sync'..."
  (cd "$REPO_ROOT" && uv sync)
fi

if [[ "$REBUILD" -eq 1 ]] || [[ ! -x "$BIN_PATH" ]]; then
  command -v cargo >/dev/null 2>&1 || {
    echo "Error: 'cargo' not found in PATH or ~/.cargo/bin (install Rust via https://rustup.rs)." >&2
    exit 1
  }
  echo "[opendive] Building opendive-overlay (release)..."
  (cd "$TAURI_DIR" && cargo build --release)
fi

export OPENDIVE_DAEMON_BIN="${OPENDIVE_DAEMON_BIN:-$VENV_DAEMON}"

echo "[opendive] Launching OpenDive desktop app..."
if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
  exec "$BIN_PATH" "${PASS_ARGS[@]}"
else
  exec "$BIN_PATH"
fi
