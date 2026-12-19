"""Track 1 tests for OpenDive v3.7: Zero-VRAM OS-Native OCR (WinRT Rust + Python Adapter)."""

from __future__ import annotations

import hmac
import json
import threading
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from opendive_os.native_ocr import (
    OcrElement,
    cluster_ocr_boxes,
    scan_screen_native_ocr,
)
from opendive_os.win_native_rpc import (
    NativeCaptureBounds,
    OcrLine,
    OcrResult,
    OcrWord,
    WinNativeRpcClient,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_TAURI = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri"
CARGO_TOML = SRC_TAURI / "Cargo.toml"
CAPTURE_WIN_RS = SRC_TAURI / "src" / "capture_win.rs"
OCR_WIN_RS = SRC_TAURI / "src" / "ocr_win.rs"
NATIVE_RPC_WIN_RS = SRC_TAURI / "src" / "native_rpc_win.rs"
LIB_RS = SRC_TAURI / "src" / "lib.rs"
PY_CLIENT = REPO_ROOT / "packages" / "os_adapters" / "src" / "opendive_os" / "win_native_rpc.py"
PY_NATIVE_OCR = REPO_ROOT / "packages" / "os_adapters" / "src" / "opendive_os" / "native_ocr.py"

REQUIRED_OCR_WIN_FEATURES = {
    "Foundation_Collections",
    "Globalization",
    "Graphics_Imaging",
    "Media_Ocr",
    "Storage_Streams",
}


def _count_lines(path: Path) -> int:
    return sum(1 for _ in path.open("r", encoding="utf-8"))


@contextmanager
def _fake_ocr_rpc_server(expected_token: str) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Ephemeral loopback HTTP/1.1 test double for GET /health and POST /ocr."""
    seen_bodies: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization") or ""
            supplied = auth[7:] if auth.startswith("Bearer ") else ""
            if not hmac.compare_digest(supplied, expected_token):
                self._send_json(401, {"ok": False, "reason_code": "unauthorized", "error": "invalid bearer token"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True, "os": "windows", "capture_supported": True,
                    "uia_supported": True, "ocr_supported": True, "protocol_version": "1.0",
                })
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            seen_bodies.append(body)
            if self.path != "/ocr":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            if body.get("hwnd") == 501:
                self._send_json(501, {
                    "ok": False, "reason_code": "unsupported_os",
                    "error": "windows_ocr_unsupported_on_this_os", "elapsed_ms": 0,
                })
                return
            if body.get("hwnd") == 403:
                self._send_json(403, {
                    "ok": False, "reason_code": "PERM_DENIED",
                    "error": "PERM_DENIED: elevated target window", "elapsed_ms": 2,
                })
                return
            self._send_json(200, {
                "ok": True,
                "width": 400,
                "height": 200,
                "bounds": {"x": 10, "y": 20, "width": 400, "height": 200},
                "dpi_scale": 1.25,
                "backend": "windows_media_ocr",
                "elapsed_ms": 18,
                "words": [
                    {"text": "Cancel", "x": 100.0, "y": 401.0, "width": 52.0, "height": 18.0, "line_idx": 0},
                    {"text": "Launch", "x": 230.0, "y": 399.0, "width": 62.0, "height": 18.0, "line_idx": 1},
                    {"text": "Anyway", "x": 300.0, "y": 400.0, "width": 60.0, "height": 18.0, "line_idx": 1},
                ],
                "lines": [
                    {"text": "Cancel", "x": 100.0, "y": 401.0, "width": 52.0, "height": 18.0},
                    {"text": "Launch Anyway", "x": 230.0, "y": 399.0, "width": 130.0, "height": 19.0},
                ],
            })

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", seen_bodies
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_v37_ocr_file_budgets_and_manifest_invariants() -> None:
    budgets = {
        CAPTURE_WIN_RS: 450,
        OCR_WIN_RS: 280,
        NATIVE_RPC_WIN_RS: 280,
        LIB_RS: 450,
        PY_CLIENT: 260,
        PY_NATIVE_OCR: 260,
        Path(__file__).resolve(): 450,
    }
    for path, limit in budgets.items():
        assert path.is_file(), f"Missing file: {path}"
        lines = _count_lines(path)
        assert lines <= limit, f"{path.relative_to(REPO_ROOT)} has {lines} lines (> {limit})"

    manifest = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))
    win_features = set(manifest["target"]["cfg(windows)"]["dependencies"]["windows"]["features"])
    assert not (REQUIRED_OCR_WIN_FEATURES - win_features)

    ocr_rs = OCR_WIN_RS.read_text(encoding="utf-8")
    for token in (
        "pub struct OcrWord",
        "pub struct OcrLine",
        "pub struct OcrRequest",
        "pub struct OcrResponse",
        "pub fn cluster_words_into_lines",
        "pub fn ocr_screen",
        "capture_region_bgra",
        "DataWriter::new",
        "SoftwareBitmap::CreateCopyFromBuffer",
        "OcrEngine::TryCreateFromUserProfileLanguages",
        "RecognizeAsync",
        "windows_ocr_unsupported_on_this_os",
    ):
        assert token in ocr_rs, f"ocr_win.rs missing token: {token}"
    for forbidden in ("File::create", "fs::write", "NamedTempFile", "temp_dir"):
        assert forbidden not in ocr_rs

    rpc_rs = NATIVE_RPC_WIN_RS.read_text(encoding="utf-8")
    assert '"/ocr"' in rpc_rs and '"ocr_supported"' in rpc_rs
    assert "pub mod ocr_win;" in LIB_RS.read_text(encoding="utf-8")


def test_win_native_rpc_client_ocr_screen_and_health_loopback() -> None:
    token = "a1b2c3d4e5f60718" * 4
    with _fake_ocr_rpc_server(token) as (base_url, seen_bodies):
        client = WinNativeRpcClient(base_url, token, timeout_s=2.0)

        health = client.health()
        assert health.ok and health.ocr_supported is True

        res = client.ocr_screen(hwnd=42, crop_rect=(10, 20, 400, 200), max_words=120)
        assert res.ok
        assert res.width == 400 and res.height == 200
        assert res.bounds == NativeCaptureBounds(10, 20, 400, 200)
        assert res.dpi_scale == pytest.approx(1.25)
        assert res.backend == "windows_media_ocr"
        assert res.elapsed_ms == 18
        assert [ln.text for ln in res.lines] == ["Cancel", "Launch Anyway"]
        assert [w.text for w in res.words] == ["Cancel", "Launch", "Anyway"]
        assert seen_bodies[0] == {"hwnd": 42, "crop_rect": [10, 20, 400, 200], "max_words": 120}

        unsup = client.ocr_screen(hwnd=501)
        assert not unsup.ok and unsup.reason_code == "unsupported_os"

        denied = client.ocr_screen(hwnd=403)
        assert not denied.ok and denied.reason_code == "PERM_DENIED"

        unauth = WinNativeRpcClient(base_url, "f" * 64, timeout_s=2.0).ocr_screen()
        assert not unauth.ok and unauth.reason_code == "unauthorized"


def test_cluster_ocr_boxes_merges_jitter_and_splits_side_by_side_buttons() -> None:
    assert cluster_ocr_boxes([]) == ()
    assert cluster_ocr_boxes([OcrElement("   ", 0, 0, 10, 10)]) == ()

    boxes = [
        OcrElement("Anyway", 300.0, 400.0, 60.0, 18.0),
        OcrElement("World", 165.0, 203.0, 50.0, 20.0),
        OcrElement("Cancel", 100.0, 401.0, 52.0, 18.0),
        OcrElement("Hello", 100.0, 200.0, 55.0, 20.0),
        OcrElement("Launch", 230.0, 399.0, 62.0, 18.0),
    ]
    lines = cluster_ocr_boxes(boxes, y_tolerance_px=4.0, gap_factor=2.8)
    assert [ln.text for ln in lines] == ["Hello World", "Cancel", "Launch Anyway"]
    assert lines[0].x == pytest.approx(100.0)
    assert lines[0].width == pytest.approx(115.0)
    assert lines[0].y == pytest.approx(200.0)
    assert lines[0].height == pytest.approx(23.0)
    assert lines[1].x == pytest.approx(100.0) and lines[1].width == pytest.approx(52.0)
    assert lines[2].x == pytest.approx(230.0) and lines[2].width == pytest.approx(130.0)

    # Duck-typed OcrWord objects from win_native_rpc also cluster cleanly
    rpc_words = [
        OcrWord("Save", 10.0, 10.0, 40.0, 16.0, 0),
        OcrWord("Changes", 56.0, 12.0, 64.0, 16.0, 0),
    ]
    clustered = cluster_ocr_boxes(rpc_words)
    assert len(clustered) == 1 and clustered[0].text == "Save Changes"


def test_scan_screen_native_ocr_with_mocked_rpc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)

    token = "0987654321fedcba" * 4
    with _fake_ocr_rpc_server(token) as (base_url, _seen):
        client = WinNativeRpcClient(base_url, token, timeout_s=2.0)
        scan = scan_screen_native_ocr(win_native_rpc=client, hwnd=42, crop_rect=(10, 20, 400, 200))
        assert scan.ok
        assert scan.backend == "windows_media_ocr"
        assert scan.bounds == (10, 20, 400, 200)
        assert [ln.text for ln in scan.lines] == ["Cancel", "Launch Anyway"]
        assert [el.text for el in scan.elements] == ["Cancel", "Launch Anyway", "Launch", "Anyway"]

        failed = scan_screen_native_ocr(win_native_rpc=client, hwnd=403)
        assert not failed.ok and failed.error and "PERM_DENIED" in failed.error

    # Fallback clustering when RPC returns words without pre-clustered lines
    class WordsOnlyRpc:
        def ocr_screen(self, **_kwargs: Any) -> OcrResult:
            return OcrResult(
                ok=True,
                width=400,
                height=200,
                bounds=NativeCaptureBounds(0, 0, 400, 200),
                dpi_scale=1.0,
                backend="windows_media_ocr",
                words=(
                    OcrWord("Open", 20.0, 30.0, 40.0, 18.0, 0),
                    OcrWord("Settings", 66.0, 31.0, 70.0, 18.0, 0),
                ),
                lines=(OcrLine("Open Settings", 20.0, 30.0, 116.0, 19.0),) if False else (),
                elapsed_ms=5,
            )

    res2 = scan_screen_native_ocr(win_native_rpc=WordsOnlyRpc())
    assert res2.ok and [ln.text for ln in res2.lines] == ["Open Settings"]


def test_scan_screen_native_ocr_test_mode_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")

    called = False

    class SpyRpc:
        def ocr_screen(self, **_kwargs: Any) -> OcrResult:
            nonlocal called
            called = True
            return OcrResult(ok=True)

    res = scan_screen_native_ocr(win_native_rpc=SpyRpc())
    assert not res.ok
    assert res.backend == "test_mode"
    assert res.elements == () and res.lines == ()
    assert not called


def test_scan_screen_native_ocr_macos_vision_unavailable_graceful(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.setattr("opendive_os.native_ocr.sys.platform", "darwin")

    def _raise_import(name: str) -> Any:
        raise ImportError(f"no module named {name}")

    monkeypatch.setattr("opendive_os.native_ocr.importlib.import_module", _raise_import)

    class _FakeImg:
        width = 100
        height = 50

        def save(self, buf: Any, format: str = "PNG") -> None:
            buf.write(b"\x89PNG\r\n\x1a\n")

    res = scan_screen_native_ocr(image=_FakeImg())
    assert not res.ok
    assert res.backend == "unavailable"
    assert res.error and "apple_vision_unavailable" in res.error
