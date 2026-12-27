"""Unit invariants for v3.8 macOS 100% RAM-Only Apple Vision OCR."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SWIFT_OCR = REPO_ROOT / "scripts" / "macos_ram_ocr.swift"
INSTALL_SH = REPO_ROOT / "scripts" / "macos_install_app.sh"
OCR_WIN_RS = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "src" / "ocr_win.rs"
NATIVE_RPC_RS = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "src" / "native_rpc_win.rs"

EM_DASH = "\u2014"


def _line_count(path: Path) -> int:
    return sum(1 for _ in path.open("r", encoding="utf-8"))


def test_macos_ram_ocr_swift_invariants() -> None:
    assert SWIFT_OCR.is_file(), f"Missing {SWIFT_OCR}"
    assert _line_count(SWIFT_OCR) <= 130

    src = SWIFT_OCR.read_text(encoding="utf-8")
    assert EM_DASH not in src, "Em-dash forbidden in macos_ram_ocr.swift"

    for token in (
        "import ScreenCaptureKit",
        "import Vision",
        "CGPreflightScreenCaptureAccess()",
        "macos_screen_recording_permission_off",
        "SCShareableContent",
        "SCScreenshotManager.captureImage",
        "VNRecognizeTextRequest",
        "recognitionLevel = .fast",
        "usesLanguageCorrection = false",
        "boundingBox(for:",
        "1.0 - Double(box.maxY)",
        "JSONEncoder",
        "excludingApplications:",
        "opendive",
    ):
        assert token in src, f"macos_ram_ocr.swift missing required token: {token}"

    cap_src = (REPO_ROOT / "scripts" / "macos_ram_capture.swift").read_text(encoding="utf-8")
    assert EM_DASH not in cap_src
    assert "excludingApplications:" in cap_src and "isOpenDiveApp" in cap_src

    for forbidden in (
        "screencapture",
        ".write(to:",
        "FileManager",
        "temporaryDirectory",
        "NSTemporaryDirectory",
        "mktemp",
        "/tmp/",
    ):
        assert forbidden not in src, f"macos_ram_ocr.swift contains forbidden disk token: {forbidden}"


def test_macos_install_app_bundles_ram_ocr_helper() -> None:
    assert INSTALL_SH.is_file()
    src = INSTALL_SH.read_text(encoding="utf-8")
    assert EM_DASH not in src

    for token in (
        "scripts/macos_ram_ocr.swift",
        "target/macos-ocr/opendive-macos-ocr",
        "swiftc -O -parse-as-library -framework ScreenCaptureKit -framework Vision -framework CoreGraphics -framework Foundation",
        "$BUNDLE_SRC/Contents/MacOS/opendive-macos-ocr",
        'chmod +x "$BUNDLE_SRC/Contents/MacOS/opendive-macos-ocr"',
    ):
        assert token in src, f"macos_install_app.sh missing token: {token}"


def test_rust_ocr_and_rpc_macos_wiring_and_budgets() -> None:
    assert _line_count(OCR_WIN_RS) <= 280
    assert _line_count(NATIVE_RPC_RS) <= 280
    assert _line_count(Path(__file__).resolve()) <= 120

    ocr_src = OCR_WIN_RS.read_text(encoding="utf-8")
    rpc_src = NATIVE_RPC_RS.read_text(encoding="utf-8")
    assert EM_DASH not in ocr_src
    assert EM_DASH not in rpc_src

    for token in (
        '#[cfg(target_os = "macos")]',
        "mod mac_impl",
        "opendive-macos-ocr",
        "macos_vision_ram",
        "ocr_helper_missing",
        "macos_screen_recording_permission_off",
        "cluster_words_into_lines",
    ):
        assert token in ocr_src, f"ocr_win.rs missing macOS token: {token}"

    assert 'cfg!(any(target_os = "windows", target_os = "macos"))' in rpc_src
    assert '"ocr_helper_missing"' in rpc_src
