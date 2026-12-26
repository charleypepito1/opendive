#!/usr/bin/env bash
# Frictionless SHA-256 verified installer for OpenDive (macOS & Linux).
# Usage: curl -fsSL https://raw.githubusercontent.com/charleypepito1/opendive/main/scripts/install.sh | bash

set -euo pipefail

REPO="${OPENDIVE_REPO:-charleypepito1/opendive}"
BASE_URL="${OPENDIVE_RELEASE_BASE:-https://github.com/${REPO}/releases/latest/download}"
OS="$(uname -s)"
ARCH="$(uname -m)"

sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    echo "Error: neither shasum nor sha256sum found." >&2
    exit 1
  fi
}

verify_checksum() {
  local file="$1"
  local name="$2"
  local sums="$3"
  local expected actual
  expected="$(awk -v f="$name" '$2 == f || $2 == "*"f {print $1}' "$sums" | head -n 1)"
  if [[ -z "$expected" ]]; then
    echo "Error: checksum entry for $name not found in SHA256SUMS.txt." >&2
    exit 1
  fi
  actual="$(sha256_of "$file")"
  if [[ "$actual" != "$expected" ]]; then
    echo "Error: SHA-256 mismatch for $name! Expected $expected, got $actual." >&2
    exit 1
  fi
  echo "[opendive] SHA-256 verified: $name"
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/opendive-install.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[opendive] Fetching SHA256SUMS.txt from $BASE_URL..."
curl -fsSL "$BASE_URL/SHA256SUMS.txt" -o "$TMP_DIR/SHA256SUMS.txt"

if [[ "$OS" == "Darwin" ]]; then
  if [[ "$ARCH" != "arm64" && "$ARCH" != "aarch64" ]]; then
    echo "[opendive] Prebuilt macOS binaries target Apple Silicon (arm64)." >&2
    echo "[opendive] On Intel Macs, install from source: git clone https://github.com/${REPO}.git && cd opendive && uv sync" >&2
    exit 1
  fi
  ASSET="OpenDive-macos-arm64.app.tar.gz"
  echo "[opendive] Downloading $ASSET..."
  curl -fL --progress-bar "$BASE_URL/$ASSET" -o "$TMP_DIR/$ASSET"
  verify_checksum "$TMP_DIR/$ASSET" "$ASSET" "$TMP_DIR/SHA256SUMS.txt"

  echo "[opendive] Installing OpenDive.app to /Applications..."
  tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
  DEST="/Applications/OpenDive.app"
  if [[ ! -w "/Applications" ]]; then
    DEST="$HOME/Applications/OpenDive.app"
    mkdir -p "$HOME/Applications"
  fi
  pkill -f opendive-overlay >/dev/null 2>&1 || true
  sleep 0.5
  rm -rf "$DEST"
  mv "$TMP_DIR/OpenDive.app" "$DEST"
  xattr -dr com.apple.quarantine "$DEST" >/dev/null 2>&1 || true

  echo "[opendive] Installed to $DEST"
  echo "[opendive] Launching OpenDive (first launch opens Setup & macOS permission guide)..."
  open -n "$DEST"
elif [[ "$OS" == "Linux" ]]; then
  if [[ "$ARCH" != "x86_64" && "$ARCH" != "amd64" ]]; then
    echo "[opendive] Prebuilt Linux binaries target x86_64. Install from source with: uv sync" >&2
    exit 1
  fi
  ASSET="OpenDive-linux-x64.tar.gz"
  echo "[opendive] Downloading $ASSET..."
  curl -fL --progress-bar "$BASE_URL/$ASSET" -o "$TMP_DIR/$ASSET"
  verify_checksum "$TMP_DIR/$ASSET" "$ASSET" "$TMP_DIR/SHA256SUMS.txt"

  INSTALL_DIR="$HOME/.local/share/opendive"
  BIN_DIR="$HOME/.local/bin"
  mkdir -p "$INSTALL_DIR" "$BIN_DIR"
  rm -rf "$INSTALL_DIR/OpenDive"
  tar -xzf "$TMP_DIR/$ASSET" -C "$INSTALL_DIR"
  ln -sf "$INSTALL_DIR/OpenDive/opendive-overlay" "$BIN_DIR/opendive-overlay"
  ln -sf "$INSTALL_DIR/OpenDive/daemon/opendive" "$BIN_DIR/opendive"
  echo "[opendive] Installed to $INSTALL_DIR/OpenDive"
  echo "[opendive] Run 'opendive-overlay' (GUI) or 'opendive doctor' (CLI). Ensure ~/.local/bin is in your PATH."
else
  echo "Error: Unsupported OS '$OS'. On Windows, run scripts/install.ps1." >&2
  exit 1
fi
