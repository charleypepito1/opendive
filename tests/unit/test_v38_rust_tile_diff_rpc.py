"""Wire contract and Gate S checks for the native tile diff service."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from opendive_os import win_native_rpc as rpc

SRC = Path(__file__).resolve().parents[2] / "apps/overlay-tauri/src-tauri/src"
BOUNDS = {"x": -128, "y": 90, "width": 128, "height": 77}
RECT = {"x": -96, "y": 122, "width": 64, "height": 45}


def test_diff_gate_s() -> None:
    core = (SRC / "dxgi_diff_win.rs").read_text(encoding="utf-8")
    assert len(core.splitlines()) <= 360
    assert "capture_region_bgra" in core
    for forbidden in ("std::fs", "fs::", "File::", "OpenOptions", "temp_dir", "NamedTempFile",
                      "PrintWindow", "capture_wgc", "StartCapture"):
        assert forbidden not in core
    assert "pub mod dxgi_diff_win;" in (SRC / "lib.rs").read_text(encoding="utf-8")
    server = (SRC / "native_rpc_win.rs").read_text(encoding="utf-8")
    assert '("POST", "/diff")' in server and '"diff_supported"' in server


@pytest.fixture
def loopback() -> Iterator[tuple[rpc.WinNativeRpcClient, list[dict[str, Any]]]]:
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def reply(self, status: int, **data: Any) -> None:
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.reply(200, ok=True, diff_supported=True, os="windows")
            else:
                self.reply(404, ok=False)

        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.headers.get("Authorization") != "Bearer stub":
                self.reply(401, ok=False, error="bad bearer")
                return
            if self.path != "/diff":
                self.reply(404, ok=False)
                return
            requests.append(payload)
            match payload.get("hwnd"):
                case 501:
                    self.reply(501, ok=False, error="windows_diff_unsupported_on_this_os")
                case 403:
                    self.reply(403, ok=False, reason_code="PERM_DENIED", error="elevated", elapsed_ms=3)
                case 500:
                    self.reply(500, ok=False, reason_code="capture_failed", error="capture failed")
                case 400:
                    self.reply(200, ok=True, dirty_rects=[{"x": 5}])
                case _:
                    baseline = payload.get("reset", False)
                    suppressed = "hwnd" not in payload and not baseline
                    emitted = not suppressed and not baseline
                    drift = 0.25 if "stencil_point" in payload and not baseline else None
                    self.reply(
                        200, ok=True, width=128, height=77, bounds=BOUNDS,
                        dirty_rects=[RECT] if emitted else [], dirty_tile_count=4 if emitted else 0,
                        dynamic_media_tiles=0 if baseline else 1, max_tile_l1=0.0 if baseline else 0.75,
                        quiescent=baseline, suppressed_media_only=suppressed, stencil_l1_drift=drift,
                        elapsed_ms=4, backend="windows_tile_diff",
                    )

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield rpc.WinNativeRpcClient(f"http://127.0.0.1:{server.server_port}", "stub"), requests
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_diff_round_trip(loopback: tuple[rpc.WinNativeRpcClient, list[dict[str, Any]]]) -> None:
    client, seen = loopback
    assert not rpc.NativeHealthResult(ok=True).diff_supported
    assert client.health().diff_supported
    result = client.diff_screen(hwnd=77, stencil_point=(-80, 130))
    assert seen == [{"hwnd": 77, "reset": False, "stencil_point": [-80, 130]}]
    assert result.ok and (result.width, result.height) == (128, 77)
    assert result.bounds == rpc.NativeCaptureBounds(-128, 90, 128, 77)
    assert result.dirty_rects == (rpc.DirtyRect(-96, 122, 64, 45),)
    assert result.dirty_rects[0].crop_rect == (-96, 122, 64, 45)
    assert (result.dirty_tile_count, result.dynamic_media_tiles) == (4, 1)
    assert not result.quiescent and not result.suppressed_media_only
    assert result.max_tile_l1 == 0.75 and result.stencil_l1_drift == 0.25
    assert result.elapsed_ms == 4 and result.backend == "windows_tile_diff"
    for obj, field in ((result, "ok"), (result.dirty_rects[0], "x")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, field, 0)
    media = client.diff_screen()
    assert media.suppressed_media_only and not media.quiescent and not media.dirty_rects
    assert media.stencil_l1_drift is None
    baseline = client.diff_screen(reset=True)
    assert baseline.ok and baseline.quiescent and baseline.stencil_l1_drift is None
    assert seen[1:] == [{"reset": False}, {"reset": True}]


def test_diff_errors(loopback: tuple[rpc.WinNativeRpcClient, list[dict[str, Any]]]) -> None:
    client, _ = loopback
    assert rpc.WinNativeRpcClient(client.base_url, "bad").diff_screen().reason_code == "unauthorized"
    denied = client.diff_screen(hwnd=403)
    assert not denied.ok and denied.reason_code == "PERM_DENIED" and denied.elapsed_ms == 3
    assert denied.error == "elevated" and denied.stencil_l1_drift is None
    for hwnd, code in ((501, "unsupported_os"), (500, "capture_failed"), (400, "invalid_diff_payload")):
        result = client.diff_screen(hwnd=hwnd)
        assert not result.ok and result.reason_code == code and result.error
        assert not result.dirty_rects and not result.quiescent
