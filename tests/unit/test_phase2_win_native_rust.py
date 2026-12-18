"""Phase 2 Workstream 3 tests: Native Win11 Rust WGC+WIC, MTA UIA, Loopback RPC & Python Client."""

from __future__ import annotations

import base64
import hmac
import http.client
import json
import threading
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from opendive_os.win_native_rpc import (
    NativeCaptureBounds,
    WinNativeRpcClient,
    validate_loopback_base_url,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_TAURI = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri"
CARGO_TOML = SRC_TAURI / "Cargo.toml"
CAPTURE_WIN_RS = SRC_TAURI / "src" / "capture_win.rs"
UIA_WIN_RS = SRC_TAURI / "src" / "uia_win.rs"
NATIVE_RPC_WIN_RS = SRC_TAURI / "src" / "native_rpc_win.rs"
LIB_RS = SRC_TAURI / "src" / "lib.rs"
PY_CLIENT = REPO_ROOT / "packages" / "os_adapters" / "src" / "opendive_os" / "win_native_rpc.py"

REQUIRED_WIN_FEATURES = {
    "Foundation", "Foundation_Metadata", "Graphics_Capture", "Graphics_DirectX",
    "Graphics_DirectX_Direct3D11", "Win32_Foundation", "Win32_Graphics_Direct3D",
    "Win32_Graphics_Direct3D11", "Win32_Graphics_Dwm", "Win32_Graphics_Dxgi",
    "Win32_Graphics_Dxgi_Common", "Win32_Graphics_Gdi", "Win32_Graphics_Imaging",
    "Win32_Graphics_Imaging_D2D", "Win32_Security", "Win32_Security_Cryptography",
    "Win32_Storage_Xps", "Win32_System_Com", "Win32_System_Com_StructuredStorage",
    "Win32_System_Memory", "Win32_System_Threading", "Win32_System_Variant",
    "Win32_System_WinRT", "Win32_System_WinRT_Direct3D11",
    "Win32_System_WinRT_Graphics_Capture", "Win32_UI_Accessibility",
    "Win32_UI_HiDpi", "Win32_UI_WindowsAndMessaging",
}
FORBIDDEN_CRATES = {"base64", "gpl", "agpl", "espeak-rs", "webkit2gtk-sys-gpl"}


def _count_lines(path: Path) -> int:
    return sum(1 for _ in path.open("r", encoding="utf-8"))


def _check_rust_delimiters(src: str) -> bool:
    """Verify balanced {}, (), [] across Rust source, respecting comments, strings, raw strings, and char literals."""
    stack: list[str] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "r" and i + 1 < n and src[i + 1] == "#":
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                end_tok = '"' + "#" * (j - i - 1)
                end_pos = src.find(end_tok, j + 1)
                if end_pos == -1:
                    return False
                i = end_pos + len(end_tok)
                continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'" and i + 2 < n:
            if src[i + 1] == "\\" and i + 3 < n and src[i + 3] == "'":
                i += 4
                continue
            if src[i + 1] != "'" and src[i + 2] == "'":
                i += 3
                continue
        if ch in "{([":
            stack.append(ch)
        elif ch in "})]":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        i += 1
    return not stack


def test_phase2_file_budgets_and_cargo_windows_0622_manifest() -> None:
    budgets = {
        CAPTURE_WIN_RS: 450,
        UIA_WIN_RS: 450,
        NATIVE_RPC_WIN_RS: 280,
        LIB_RS: 450,
        PY_CLIENT: 260,
        Path(__file__).resolve(): 440,
    }
    for path, limit in budgets.items():
        assert path.is_file(), f"Missing deliverable: {path}"
        lines = _count_lines(path)
        assert lines <= limit, f"{path.relative_to(REPO_ROOT)} has {lines} lines (> {limit})"

    manifest = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))
    assert manifest["package"]["license"] == "Apache-2.0"
    win_deps: dict[str, Any] = manifest["target"]["cfg(windows)"]["dependencies"]
    win_crate = win_deps["windows"]
    assert win_crate["version"] == "0.62.2"
    missing = REQUIRED_WIN_FEATURES - set(win_crate["features"])
    assert not missing, f"Missing windows 0.62.2 features in Cargo.toml: {sorted(missing)}"

    all_crates = {
        k.lower()
        for k in (
            *manifest["dependencies"].keys(),
            *manifest["target"]['cfg(target_os = "macos")']["dependencies"].keys(),
            *win_deps.keys(),
        )
    }
    assert not (all_crates & FORBIDDEN_CRATES)


def test_capture_win_rs_wgc_border_guard_hdr_wic_and_printwindow_invariants() -> None:
    src = CAPTURE_WIN_RS.read_text(encoding="utf-8")
    assert _check_rust_delimiters(src), "Unbalanced delimiters in capture_win.rs"
    for token in (
        "pub struct WindowCaptureResponse", "pub jpeg_b64: Option<String>", "pub hdr_tone_mapped: bool",
        '#[cfg(target_os = "windows")]', '#[cfg(not(target_os = "windows"))]',
        "windows_capture_unsupported_on_this_os", "DwmGetWindowAttribute", "DWMWA_EXTENDED_FRAME_BOUNDS",
        "GetWindowRect", "GetDpiForWindow", "IGraphicsCaptureItemInterop", "CreateForWindow",
        "Direct3D11CaptureFramePool::CreateFreeThreaded", "ApiInformation::IsPropertyPresent",
        '"IsBorderRequired"', "SetIsBorderRequired(false)", "IDXGIOutput6",
        "DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020", "DirectXPixelFormat::R16G16B16A16Float",
        "DirectXPixelFormat::B8G8R8A8UIntNormalized", "IWICImagingFactory", "CreateBitmapFromMemory",
        "CreateBitmapScaler", "GUID_ContainerFormatJpeg", '"ImageQuality\\0"',
        "CreateStreamOnHGlobal", "PrintWindow", "PW_RENDERFULLCONTENT", "BitBlt",
    ):
        assert token in src, f"capture_win.rs missing invariant token: {token}"
    for forbidden in ("temp_dir", "File::create", "fs::write", "NamedTempFile"):
        assert forbidden not in src


def test_uia_win_rs_mta_cache_uipi_blindfold_and_patterns_invariants() -> None:
    src = UIA_WIN_RS.read_text(encoding="utf-8")
    assert _check_rust_delimiters(src), "Unbalanced delimiters in uia_win.rs"
    for token in (
        "pub struct UiaNode", "pub struct UiaSnapshotResponse", "pub struct UiaActRequest",
        "pub struct UiaActResponse", '#[cfg(target_os = "windows")]', '#[cfg(not(target_os = "windows"))]',
        "windows_uia_unsupported_on_this_os", "COINIT_MULTITHREADED", "CUIAutomation", "IUIAutomation2",
        "SetTransactionTimeout", "SetConnectionTimeout", "UIA_CONNECTION_TIMEOUT_MS: u32 = 500",
        "UIA_TRANSACTION_TIMEOUT_MS: u32 = 1200", "OpenProcess",
        "OpenProcessToken", "GetTokenInformation", "TokenIntegrityLevel", "GetSidSubAuthority",
        '"no_permission"', "IUIAutomationCacheRequest", "ControlViewWalker",
        "BuildUpdatedCache", "UIA_NamePropertyId", "UIA_AutomationIdPropertyId",
        "UIA_ControlTypePropertyId", "UIA_BoundingRectanglePropertyId", "UIA_IsEnabledPropertyId",
        "UIA_IsPasswordPropertyId", "UIA_IsValuePatternAvailablePropertyId",
        "UIA_IsInvokePatternAvailablePropertyId", "UIA_IsLegacyIAccessiblePatternAvailablePropertyId",
        "CurrentIsPassword", '"blindfold_blocked"', "IUIAutomationInvokePattern",
        "IUIAutomationValuePattern", "IUIAutomationLegacyIAccessiblePattern", "CurrentValue",
    ):
        assert token in src, f"uia_win.rs missing invariant token: {token}"
    act_fn = src[src.index("fn run_act(") :]
    assert act_fn.index("check_uipi_access") < act_fn.index("find_target_bounded")
    assert act_fn.index("CurrentIsPassword") < act_fn.index("GetCurrentPattern")


def test_native_rpc_win_rs_and_lib_rs_security_and_wiring() -> None:
    rpc_src = NATIVE_RPC_WIN_RS.read_text(encoding="utf-8")
    lib_src = LIB_RS.read_text(encoding="utf-8")
    assert _check_rust_delimiters(rpc_src), "Unbalanced delimiters in native_rpc_win.rs"
    assert _check_rust_delimiters(lib_src), "Unbalanced delimiters in lib.rs"

    for token in (
        'TcpListener::bind("127.0.0.1:0")', "pub fn base64_encode", "pub fn ct_eq",
        "pub fn is_loopback_host", "BCryptGenRandom", "BCRYPT_USE_SYSTEM_PREFERRED_RNG",
        '"/dev/urandom"', "Bearer ", "401", "403", '"/health"', '"/capture"', '"/uia/snapshot"', '"/uia/act"',
    ):
        assert token in rpc_src, f"native_rpc_win.rs missing token: {token}"
    for wired in (
        "pub mod capture_win;", "pub mod native_rpc_win;", "pub mod uia_win;",
        "pub fn get_native_rpc_handshake", "commands::get_native_rpc_handshake",
        "NativeRpcState::default()", "native_rpc_win::init_native_rpc_server", "rpc.shutdown()",
    ):
        assert wired in lib_src, f"lib.rs missing Phase 2 wiring: {wired}"


@contextmanager
def _fake_native_rpc_server(expected_token: str) -> Iterator[tuple[str, int, list[str]]]:
    """Ephemeral loopback HTTP/1.1 test double mirroring native_rpc_win.rs wire protocol."""
    seen_routes: list[str] = []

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
            host = (self.headers.get("Host") or "").strip().lower()
            port = srv.server_port
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost"):
                self._send_json(403, {"ok": False, "reason_code": "forbidden_host", "error": "non-loopback Host"})
                return False
            auth = self.headers.get("Authorization") or ""
            supplied = auth[7:] if auth.startswith("Bearer ") else ""
            if not hmac.compare_digest(supplied, expected_token):
                self._send_json(401, {"ok": False, "reason_code": "unauthorized", "error": "invalid bearer token"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            seen_routes.append(f"GET {self.path}")
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True, "os": "windows", "capture_supported": True,
                    "uia_supported": True, "protocol_version": "1.0",
                })
                return
            self._send_json(404, {"ok": False, "error": "route not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            seen_routes.append(f"POST {self.path}")
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/capture":
                if body.get("hwnd") == 9999:
                    self._send_json(200, {"ok": True, "jpeg_b64": "!!!not-base64!!!", "width": 1, "height": 1})
                    return
                jpeg_stub = b"\xff\xd8\xff\xe0OPEN_DIVE_JPEG\xff\xd9"
                is_hdr = body.get("hwnd") == 777
                self._send_json(200, {
                    "ok": True, "jpeg_b64": base64.b64encode(jpeg_stub).decode("ascii"),
                    "width": 1280, "height": 720,
                    "bounds": {"x": 100, "y": 50, "width": 1920, "height": 1080},
                    "dpi_scale": 1.5, "backend": "wgc" if is_hdr else "print_window",
                    "hdr_tone_mapped": is_hdr, "elapsed_ms": 14, "error": None,
                })
                return

            if self.path == "/uia/snapshot":
                self._send_json(200, {
                    "ok": True, "hwnd": body.get("hwnd") or 4242, "truncated": False, "elapsed_ms": 22,
                    "nodes": [
                        {
                            "id": "uia-0", "name": "Search", "automation_id": "SearchBox",
                            "control_type": 50004, "bounds": [10, 20, 300, 32], "is_enabled": True,
                            "is_password": False, "supports_value": True, "supports_invoke": False,
                            "supports_legacy_value": True,
                        },
                        {
                            "id": "uia-1", "name": "", "automation_id": "PasswordField",
                            "control_type": 50004, "bounds": [10, 60, 300, 32], "is_enabled": True,
                            "is_password": True, "supports_value": True, "supports_invoke": False,
                            "supports_legacy_value": False,
                        },
                    ],
                })
                return

            if self.path == "/uia/act":
                if body.get("hwnd") == 1001:
                    self._send_json(403, {"ok": False, "action": body["action"], "reason_code": "no_permission", "error": "UIPI E_ACCESSDENIED"})
                    return
                if body.get("automation_id") == "PasswordField":
                    self._send_json(403, {"ok": False, "action": body["action"], "reason_code": "blindfold_blocked", "error": "masked password field"})
                    return
                if body.get("hwnd") == 501:
                    self._send_json(501, {"ok": False, "action": body["action"], "reason_code": "unsupported_os", "error": "windows_uia_unsupported_on_this_os"})
                    return
                self._send_json(200, {
                    "ok": True, "action": body["action"],
                    "pattern_used": "ValuePattern" if body["action"] == "set_value" else "InvokePattern",
                    "readback_value": body.get("value"), "readback_verified": True, "elapsed_ms": 9,
                })
                return
            self._send_json(404, {"ok": False, "error": "route not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", port, seen_routes
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


@pytest.mark.parametrize(
    "bad_url",
    [
        "", "https://127.0.0.1:8080", "http://192.168.1.10:8080", "http://evil.example:8080",
        "http://127.0.0.1", "http://user:pass@127.0.0.1:8080", "http://127.0.0.1:8080/capture",
        "http://127.0.0.1:8080?x=1", "http://0.0.0.0:8080",
    ],
)
def test_win_native_rpc_client_rejects_non_loopback_and_malformed_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_loopback_base_url(bad_url)
    with pytest.raises(ValueError):
        WinNativeRpcClient(bad_url, "a" * 64)


def test_win_native_rpc_client_rejects_bad_token_or_timeout() -> None:
    with pytest.raises(ValueError):
        WinNativeRpcClient("http://127.0.0.1:9999", "   ")
    with pytest.raises(ValueError):
        WinNativeRpcClient("http://localhost:9999", "tok\r\nX-Injected: 1")
    with pytest.raises(ValueError):
        WinNativeRpcClient("http://127.0.0.1:9999", "a" * 64, timeout_s=0.0)


def test_win_native_rpc_client_end_to_end_auth_capture_uia_and_error_codes() -> None:
    token = "0123456789abcdef" * 4
    with _fake_native_rpc_server(token) as (base_url, port, seen_routes):
        client = WinNativeRpcClient(base_url, token, timeout_s=2.0)

        health = client.health()
        assert health.ok and health.os == "windows" and health.capture_supported and health.uia_supported
        bad_health = WinNativeRpcClient(base_url, "f" * 64, timeout_s=2.0).health()
        assert not bad_health.ok and bad_health.reason_code == "unauthorized"

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
        conn.request("GET", "/health", headers={"Host": f"evil.example:{port}", "Authorization": f"Bearer {token}"})
        assert conn.getresponse().status == 403
        conn.close()

        cap_hdr = client.capture_window(hwnd=777, max_dim=1280, jpeg_quality=0.80)
        assert cap_hdr.ok and cap_hdr.backend == "wgc" and cap_hdr.hdr_tone_mapped is True
        assert cap_hdr.jpeg_bytes is not None and cap_hdr.jpeg_bytes.startswith(b"\xff\xd8")
        assert cap_hdr.bounds == NativeCaptureBounds(100, 50, 1920, 1080) and cap_hdr.dpi_scale == 1.5

        cap_pw = client.capture_window(hwnd=42)
        assert cap_pw.ok and cap_pw.backend == "print_window" and cap_pw.hdr_tone_mapped is False
        assert client.capture_window(hwnd=9999).reason_code == "invalid_capture_payload"

        snap = client.uia_snapshot(hwnd=4242, max_nodes=100)
        assert snap.ok and snap.hwnd == 4242 and len(snap.nodes) == 2
        assert snap.nodes[0].automation_id == "SearchBox" and snap.nodes[0].supports_value
        assert snap.nodes[1].is_password and snap.nodes[1].name == ""

        act_ok = client.uia_act("set_value", hwnd=4242, automation_id="SearchBox", value="bonjour québec")
        assert act_ok.ok and act_ok.pattern_used == "ValuePattern"
        assert act_ok.readback_verified and act_ok.readback_value == "bonjour québec"
        assert client.uia_act("set_value", hwnd=1001, automation_id="AdminBox", value="x").reason_code == "no_permission"
        assert client.uia_act("set_value", hwnd=4242, automation_id="PasswordField", value="s").reason_code == "blindfold_blocked"
        assert client.uia_act("invoke", hwnd=501, name="OK").reason_code == "unsupported_os"
        assert {"GET /health", "POST /capture", "POST /uia/snapshot", "POST /uia/act"} <= set(seen_routes)

    dead = client.health()
    assert not dead.ok and dead.reason_code == "rpc_unavailable"
