#!/usr/bin/env bash
# Persistent macOS Code Signing helper for OpenDive (ai.opendive.overlay).
#
# Why this script exists:
#   `tauri dev` emits ad-hoc signed binaries whose CDHash changes on every
#   rebuild, causing macOS TCC (Accessibility, Input Monitoring, Microphone,
#   Screen Recording) to silently reset permissions after each build
#   (see tauri-apps/tauri#5566). Signing the built `.app` bundle with a stable
#   local Code Signing identity + fixed CFBundleIdentifier (`ai.opendive.overlay`)
#   keeps TCC grants persistent across rebuilds.

set -euo pipefail

EXPECTED_BUNDLE_ID="ai.opendive.overlay"
DEFAULT_IDENTITY="OpenDive Dev"
DEFAULT_BUNDLE="apps/overlay-tauri/src-tauri/target/release/bundle/macos/OpenDive.app"

IDENTITY="${OPENDIVE_SIGN_IDENTITY:-$DEFAULT_IDENTITY}"
APP_BUNDLE="$DEFAULT_BUNDLE"
CREATE_CERT=0
CHECK_ONLY=0
CERT_TMPDIR=""

cleanup_cert_tmpdir() {
  if [[ -n "${CERT_TMPDIR:-}" && -d "$CERT_TMPDIR" ]]; then
    rm -rf "$CERT_TMPDIR"
    CERT_TMPDIR=""
  fi
}
trap cleanup_cert_tmpdir EXIT

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] [path/to/OpenDive.app]

Sign OpenDive.app with a persistent local Keychain Code Signing certificate so
macOS TCC permissions persist across rebuilds (avoids tauri-apps/tauri#5566).

Options:
  --identity NAME    Signing identity common name (default: "\$OPENDIVE_SIGN_IDENTITY" or "$DEFAULT_IDENTITY")
  --bundle PATH      Path to OpenDive.app bundle (default: "$DEFAULT_BUNDLE")
  --create-cert      Create & import a self-signed Code Signing cert in the login Keychain if missing
  --check-only       Check whether the signing identity exists and exit without signing
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --identity)
      [[ $# -ge 2 ]] || { echo "Error: --identity requires a value" >&2; exit 2; }
      IDENTITY="$2"
      shift 2
      ;;
    --bundle)
      [[ $# -ge 2 ]] || { echo "Error: --bundle requires a value" >&2; exit 2; }
      APP_BUNDLE="$2"
      shift 2
      ;;
    --create-cert)
      CREATE_CERT=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      APP_BUNDLE="$1"
      shift
      ;;
  esac
done

resolve_signing_hash() {
  security find-identity -p codesigning 2>/dev/null \
    | grep -F "\"${IDENTITY}\"" \
    | head -n 1 \
    | awk '{print $2}'
}

has_signing_identity() {
  [[ -n "$(resolve_signing_hash)" ]]
}

print_missing_cert_instructions() {
  cat >&2 <<EOF
Error: Code Signing identity "${IDENTITY}" was not found in your macOS Keychain.

To keep macOS TCC grants persistent across rebuilds (preventing tauri-apps/tauri#5566
ad-hoc resets), create a persistent local Code Signing certificate using either:

  Option A (automated helper - non-destructive):
    scripts/macos_self_sign.sh --create-cert --identity "${IDENTITY}"

  Option B (Keychain Access GUI):
    1. Open Keychain Access -> Certificate Assistant -> Create a Certificate...
    2. Name:             ${IDENTITY}
    3. Identity Type:    Self Signed Root
    4. Certificate Type: Code Signing
    5. Keychain:         login
    6. Double-click the created cert -> Trust -> Code Signing -> Always Trust

Then re-run:
  OPENDIVE_SIGN_IDENTITY="${IDENTITY}" scripts/macos_self_sign.sh "${APP_BUNDLE}"
EOF
}

create_persistent_cert() {
  if has_signing_identity; then
    echo "Signing identity \"${IDENTITY}\" already exists in Keychain; leaving untouched."
    return 0
  fi

  command -v openssl >/dev/null 2>&1 || {
    echo "Error: openssl is required for --create-cert." >&2
    exit 1
  }

  CERT_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/opendive-cert.XXXXXX")"
  chmod 700 "$CERT_TMPDIR"
  local tmpdir="$CERT_TMPDIR"

  local cfg="${tmpdir}/cert.cnf"
  local key="${tmpdir}/dev.key"
  local crt="${tmpdir}/dev.crt"
  local p12="${tmpdir}/dev.p12"
  local p12_pass
  p12_pass="$(openssl rand -hex 16)"

  cat >"$cfg" <<EOF
[req]
distinguished_name = req_dn
x509_extensions = v3_codesign
prompt = no

[req_dn]
CN = ${IDENTITY}
O = OpenDive Local Development

[v3_codesign]
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
basicConstraints = critical, CA:false
subjectKeyIdentifier = hash
EOF

  openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$key" \
    -out "$crt" \
    -days 3650 \
    -config "$cfg" >/dev/null 2>&1

  openssl pkcs12 -export \
    -inkey "$key" \
    -in "$crt" \
    -out "$p12" \
    -passout "pass:${p12_pass}" \
    -legacy >/dev/null 2>&1 || \
  openssl pkcs12 -export \
    -inkey "$key" \
    -in "$crt" \
    -out "$p12" \
    -passout "pass:${p12_pass}" >/dev/null 2>&1

  local login_keychain
  login_keychain="$(security default-keychain -d user | tr -d '[:space:]"')"

  security import "$p12" \
    -k "$login_keychain" \
    -P "$p12_pass" \
    -T /usr/bin/codesign \
    -T /usr/bin/security >/dev/null
  cleanup_cert_tmpdir

  echo "Imported Code Signing certificate \"${IDENTITY}\" into ${login_keychain}."
  echo "Note: You may need to trust \"${IDENTITY}\" for Code Signing in Keychain Access"
  echo "or run: security add-trusted-cert -d -r trustRoot -p codeSign -k \"${login_keychain}\" <cert>"
}

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: macos_self_sign.sh must be run on macOS (Darwin)." >&2
  exit 1
fi

if [[ "$CREATE_CERT" -eq 1 ]]; then
  create_persistent_cert
  if [[ "$CHECK_ONLY" -eq 1 ]] || [[ ! -d "$APP_BUNDLE" ]]; then
    exit 0
  fi
fi

if ! has_signing_identity; then
  print_missing_cert_instructions
  exit 1
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "OK: Found macOS Code Signing identity \"${IDENTITY}\"."
  exit 0
fi

if [[ ! -d "$APP_BUNDLE" ]]; then
  echo "Error: App bundle not found at \"${APP_BUNDLE}\"." >&2
  echo "Build it first (e.g. 'cargo tauri build') or pass the bundle path explicitly." >&2
  exit 1
fi

INFO_PLIST="${APP_BUNDLE}/Contents/Info.plist"
if [[ ! -f "$INFO_PLIST" ]]; then
  echo "Error: Missing Info.plist at \"${INFO_PLIST}\"." >&2
  exit 1
fi

ACTUAL_BUNDLE_ID="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$INFO_PLIST" 2>/dev/null || true)"
if [[ "$ACTUAL_BUNDLE_ID" != "$EXPECTED_BUNDLE_ID" ]]; then
  echo "Error: CFBundleIdentifier mismatch: expected \"${EXPECTED_BUNDLE_ID}\", got \"${ACTUAL_BUNDLE_ID}\"." >&2
  exit 1
fi

SIGN_TARGET="$(resolve_signing_hash)"
echo "Signing \"${APP_BUNDLE}\" (${ACTUAL_BUNDLE_ID}) with identity \"${IDENTITY}\" (${SIGN_TARGET})..."
codesign --force --deep --options runtime --sign "$SIGN_TARGET" "$APP_BUNDLE"

echo "Verifying signature..."
codesign --verify --deep --strict "$APP_BUNDLE"
codesign -dv --verbose=2 "$APP_BUNDLE" 2>&1 | grep -E '^(Identifier|Authority|TeamIdentifier|Signature)=' || true

echo "OK: \"${APP_BUNDLE}\" signed and verified (${ACTUAL_BUNDLE_ID})."
