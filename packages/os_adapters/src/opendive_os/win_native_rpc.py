"""Loopback HTTP/1.1 Bearer-authenticated client for the Rust native Windows RPC server."""

from __future__ import annotations

import base64
import binascii
import http.client
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


@dataclass(frozen=True, slots=True)
class NativeCaptureBounds:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class NativeHealthResult:
    ok: bool
    os: str = ""
    capture_supported: bool = False
    uia_supported: bool = False
    protocol_version: str = ""
    reason_code: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class NativeCaptureResult:
    ok: bool
    jpeg_bytes: bytes | None = None
    width: int = 0
    height: int = 0
    bounds: NativeCaptureBounds | None = None
    dpi_scale: float = 1.0
    backend: str = ""
    hdr_tone_mapped: bool = False
    elapsed_ms: int = 0
    reason_code: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class UiaNode:
    id: str
    name: str
    automation_id: str
    control_type: int
    bounds: tuple[int, int, int, int]
    is_enabled: bool
    is_password: bool
    supports_value: bool
    supports_invoke: bool
    supports_legacy_value: bool


@dataclass(frozen=True, slots=True)
class UiaSnapshotResult:
    ok: bool
    hwnd: int = 0
    nodes: tuple[UiaNode, ...] = ()
    truncated: bool = False
    elapsed_ms: int = 0
    reason_code: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class UiaActResult:
    ok: bool
    action: str
    pattern_used: str | None = None
    readback_value: str | None = None
    readback_verified: bool = False
    elapsed_ms: int = 0
    reason_code: str | None = None
    error: str | None = None


def validate_loopback_base_url(base_url: str) -> tuple[str, int]:
    """Validate that `base_url` is strictly `http://127.0.0.1:<port>` or `http://localhost:<port>`."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("base_url must be a non-empty single-line loopback HTTP URL")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "http":
        raise ValueError(f"refusing non-HTTP scheme '{parsed.scheme}'; expected 'http'")
    if parsed.username or parsed.password:
        raise ValueError("base_url must not contain userinfo credentials")
    if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
        raise ValueError("base_url must not include a path, query, or fragment")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"refusing non-loopback host '{host or '<empty>'}'")
    port = parsed.port
    if port is None or not (1 <= port <= 65535):
        raise ValueError("base_url must specify an explicit valid loopback port (1..65535)")
    return host, port


class WinNativeRpcClient:
    """Strict loopback Bearer HTTP/1.1 client for OpenDive's Rust native capture & UIA server."""

    def __init__(self, base_url: str, token: str, timeout_s: float = 3.0) -> None:
        host, port = validate_loopback_base_url(base_url)
        cleaned_token = token.strip()
        if not cleaned_token or any(ch in cleaned_token for ch in ("\r", "\n", "\x00")):
            raise ValueError("bearer token must be a non-empty single-line string")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._host, self._port = host, port
        self._base_url = f"http://{host}:{port}"
        self._token = cleaned_token
        self._timeout_s = float(timeout_s)

    @property
    def base_url(self) -> str:
        return self._base_url

    def _request_json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any] | None, str | None]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Host": f"{self._host}:{self._port}",
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
            "Connection": "close",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout_s)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw, status = resp.read(), resp.status
        except (OSError, http.client.HTTPException) as exc:
            return 0, None, f"rpc_unavailable: {exc}"
        finally:
            conn.close()
        if not raw:
            return status, {}, None
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return status, None, f"invalid_json_response: {exc}"
        if not isinstance(parsed, dict):
            return status, None, "invalid_json_response: expected object"
        return status, parsed, None

    @staticmethod
    def _error_info(status: int, data: dict[str, Any] | None, err: str | None) -> tuple[str | None, str]:
        rc = data.get("reason_code") if isinstance(data, dict) else None
        reason = rc if isinstance(rc, str) and rc else {
            0: "rpc_unavailable", 401: "unauthorized", 403: "no_permission", 501: "unsupported_os"
        }.get(status, "rpc_error" if err else None)
        msg = data.get("error") if isinstance(data, dict) else None
        return reason, str(msg or err or f"HTTP {status}")

    def health(self) -> NativeHealthResult:
        status, data, err = self._request_json("GET", "/health")
        if data is None or status != 200 or not data.get("ok"):
            reason, msg = self._error_info(status, data, err)
            return NativeHealthResult(ok=False, reason_code=reason, error=msg)
        return NativeHealthResult(
            ok=True, os=str(data.get("os", "")),
            capture_supported=bool(data.get("capture_supported", False)),
            uia_supported=bool(data.get("uia_supported", False)),
            protocol_version=str(data.get("protocol_version", "")),
        )

    def capture_window(
        self, hwnd: int | None = None, *, max_dim: int = 1280, jpeg_quality: float = 0.80
    ) -> NativeCaptureResult:
        req: dict[str, Any] = {"max_dim": int(max_dim), "jpeg_quality": float(jpeg_quality)}
        if hwnd is not None:
            req["hwnd"] = int(hwnd)
        status, data, err = self._request_json("POST", "/capture", req)
        if data is None or status != 200 or not data.get("ok"):
            reason, msg = self._error_info(status, data, err)
            return NativeCaptureResult(ok=False, reason_code=reason, error=msg)
        jpeg_bytes: bytes | None = None
        if isinstance(b64_val := data.get("jpeg_b64"), str) and b64_val:
            try:
                jpeg_bytes = base64.b64decode(b64_val, validate=True)
            except (binascii.Error, ValueError) as exc:
                return NativeCaptureResult(ok=False, reason_code="invalid_capture_payload", error=f"invalid base64: {exc}")
        br = data.get("bounds")
        bounds = (
            NativeCaptureBounds(int(br["x"]), int(br["y"]), int(br["width"]), int(br["height"]))
            if isinstance(br, dict) else None
        )
        return NativeCaptureResult(
            ok=True, jpeg_bytes=jpeg_bytes, width=int(data.get("width", 0)), height=int(data.get("height", 0)),
            bounds=bounds, dpi_scale=float(data.get("dpi_scale", 1.0)), backend=str(data.get("backend", "")),
            hdr_tone_mapped=bool(data.get("hdr_tone_mapped", False)), elapsed_ms=int(data.get("elapsed_ms", 0)),
        )

    def uia_snapshot(self, hwnd: int | None = None, *, max_nodes: int = 150) -> UiaSnapshotResult:
        req: dict[str, Any] = {"max_nodes": int(max_nodes)}
        if hwnd is not None:
            req["hwnd"] = int(hwnd)
        status, data, err = self._request_json("POST", "/uia/snapshot", req)
        if data is None or status != 200 or not data.get("ok"):
            reason, msg = self._error_info(status, data, err)
            return UiaSnapshotResult(ok=False, hwnd=int(hwnd or 0), reason_code=reason, error=msg)
        nodes: list[UiaNode] = []
        for item in data.get("nodes") or []:
            if not isinstance(item, dict):
                continue
            rb = item.get("bounds") or [0, 0, 0, 0]
            b4 = (int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3])) if len(rb) == 4 else (0, 0, 0, 0)
            nodes.append(UiaNode(
                id=str(item.get("id", "")), name=str(item.get("name", "")),
                automation_id=str(item.get("automation_id", "")), control_type=int(item.get("control_type", 0)),
                bounds=b4, is_enabled=bool(item.get("is_enabled", False)), is_password=bool(item.get("is_password", False)),
                supports_value=bool(item.get("supports_value", False)), supports_invoke=bool(item.get("supports_invoke", False)),
                supports_legacy_value=bool(item.get("supports_legacy_value", False)),
            ))
        return UiaSnapshotResult(
            ok=True, hwnd=int(data.get("hwnd", hwnd or 0)), nodes=tuple(nodes),
            truncated=bool(data.get("truncated", False)), elapsed_ms=int(data.get("elapsed_ms", 0)),
        )

    def uia_act(
        self, action: str, *, hwnd: int | None = None, automation_id: str | None = None,
        name: str | None = None, control_type: int | None = None, value: str | None = None,
    ) -> UiaActResult:
        req: dict[str, Any] = {"action": action}
        if hwnd is not None:
            req["hwnd"] = int(hwnd)
        if automation_id is not None:
            req["automation_id"] = automation_id
        if name is not None:
            req["name"] = name
        if control_type is not None:
            req["control_type"] = int(control_type)
        if value is not None:
            req["value"] = value
        status, data, err = self._request_json("POST", "/uia/act", req)
        if data is None or status != 200 or not data.get("ok"):
            reason, msg = self._error_info(status, data, err)
            ms = int(data.get("elapsed_ms", 0)) if isinstance(data, dict) else 0
            return UiaActResult(ok=False, action=action, elapsed_ms=ms, reason_code=reason, error=msg)
        pat, rb = data.get("pattern_used"), data.get("readback_value")
        return UiaActResult(
            ok=True, action=str(data.get("action", action)),
            pattern_used=str(pat) if pat is not None else None,
            readback_value=str(rb) if rb is not None else None,
            readback_verified=bool(data.get("readback_verified", False)),
            elapsed_ms=int(data.get("elapsed_ms", 0)),
        )
