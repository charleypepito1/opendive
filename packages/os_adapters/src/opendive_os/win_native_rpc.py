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
    x: int; y: int; width: int; height: int  # noqa: E702

@dataclass(frozen=True, slots=True)
class NativeHealthResult:
    ok: bool; os: str = ""; capture_supported: bool = False; uia_supported: bool = False; ocr_supported: bool = False  # noqa: E702
    protocol_version: str = ""; reason_code: str | None = None; error: str | None = None  # noqa: E702
    diff_supported: bool = False

@dataclass(frozen=True, slots=True)
class DirtyRect:
    x: int; y: int; width: int; height: int  # noqa: E702

    @property
    def crop_rect(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height

@dataclass(frozen=True, slots=True)
class TileDiffResult:
    ok: bool; width: int = 0; height: int = 0; bounds: NativeCaptureBounds | None = None  # noqa: E702
    dirty_rects: tuple[DirtyRect, ...] = (); dirty_tile_count: int = 0; dynamic_media_tiles: int = 0  # noqa: E702
    max_tile_l1: float = 0.0; quiescent: bool = False; suppressed_media_only: bool = False  # noqa: E702
    stencil_l1_drift: float | None = None; elapsed_ms: int = 0; backend: str = ""  # noqa: E702
    reason_code: str | None = None; error: str | None = None  # noqa: E702

@dataclass(frozen=True, slots=True)
class NativeCaptureResult:
    ok: bool; jpeg_bytes: bytes | None = None; width: int = 0; height: int = 0  # noqa: E702
    bounds: NativeCaptureBounds | None = None; dpi_scale: float = 1.0; backend: str = ""  # noqa: E702
    hdr_tone_mapped: bool = False; elapsed_ms: int = 0; reason_code: str | None = None; error: str | None = None  # noqa: E702

@dataclass(frozen=True, slots=True)
class OcrWord:
    text: str; x: float; y: float; width: float; height: float; line_idx: int = 0  # noqa: E702

@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str; x: float; y: float; width: float; height: float  # noqa: E702

@dataclass(frozen=True, slots=True)
class OcrResult:
    ok: bool; width: int = 0; height: int = 0; bounds: NativeCaptureBounds | None = None  # noqa: E702
    dpi_scale: float = 1.0; backend: str = ""; words: tuple[OcrWord, ...] = (); lines: tuple[OcrLine, ...] = ()  # noqa: E702
    elapsed_ms: int = 0; reason_code: str | None = None; error: str | None = None  # noqa: E702

@dataclass(frozen=True, slots=True)
class UiaNode:
    id: str; name: str; automation_id: str; control_type: int; bounds: tuple[int, int, int, int]  # noqa: E702
    is_enabled: bool; is_password: bool; supports_value: bool; supports_invoke: bool; supports_legacy_value: bool  # noqa: E702

@dataclass(frozen=True, slots=True)
class UiaSnapshotResult:
    ok: bool; hwnd: int = 0; nodes: tuple[UiaNode, ...] = (); truncated: bool = False  # noqa: E702
    elapsed_ms: int = 0; reason_code: str | None = None; error: str | None = None  # noqa: E702

@dataclass(frozen=True, slots=True)
class UiaActResult:
    ok: bool; action: str; pattern_used: str | None = None; readback_value: str | None = None  # noqa: E702
    readback_verified: bool = False; elapsed_ms: int = 0; reason_code: str | None = None; error: str | None = None  # noqa: E702


def _parse_bounds(raw: Any) -> NativeCaptureBounds | None:
    if not isinstance(raw, dict):
        return None
    return NativeCaptureBounds(int(raw["x"]), int(raw["y"]), int(raw["width"]), int(raw["height"]))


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
    """Strict loopback Bearer HTTP/1.1 client for OpenDive's Rust native capture, OCR & UIA server."""

    def __init__(self, base_url: str, token: str, timeout_s: float = 3.0) -> None:
        host, port = validate_loopback_base_url(base_url)
        cleaned_token = token.strip()
        if not cleaned_token or any(ch in cleaned_token for ch in ("\r", "\n", "\x00")):
            raise ValueError("bearer token must be a non-empty single-line string")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._host, self._port, self._base_url = host, port, f"http://{host}:{port}"
        self._token, self._timeout_s = cleaned_token, float(timeout_s)

    @property
    def base_url(self) -> str:
        return self._base_url

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any] | None, str | None]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Host": f"{self._host}:{self._port}", "Authorization": f"Bearer {self._token}",
                   "Accept": "application/json", "Connection": "close"}
        if body is not None:
            headers["Content-Type"], headers["Content-Length"] = "application/json", str(len(body))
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
        return (status, parsed, None) if isinstance(parsed, dict) else (status, None, "invalid_json_response: expected object")

    def _rpc(self, method: str, path: str, **fields: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return the decoded body and, on failure, shared result error fields."""
        payload = {k: int(v) if k in ("hwnd", "control_type") else v for k, v in fields.items() if v is not None}
        status, data, err = self._request_json(method, path, payload if method == "POST" else None)
        if status == 200 and data and data.get("ok"):
            return data, {}
        data = data or {}
        rc = data.get("reason_code")
        reason = rc if isinstance(rc, str) and rc else {0: "rpc_unavailable", 401: "unauthorized", 403: "no_permission", 501: "unsupported_os"}.get(status, "rpc_error" if err else None)
        return data, {"reason_code": reason, "error": str(data.get("error") or err or f"HTTP {status}")}

    def health(self) -> NativeHealthResult:
        data, error = self._rpc("GET", "/health")
        if error:
            return NativeHealthResult(ok=False, **error)
        return NativeHealthResult(
            ok=True, os=str(data.get("os", "")), protocol_version=str(data.get("protocol_version", "")),
            capture_supported=bool(data.get("capture_supported")), uia_supported=bool(data.get("uia_supported")),
            ocr_supported=bool(data.get("ocr_supported")), diff_supported=bool(data.get("diff_supported")),
        )

    def diff_screen(
        self, *, hwnd: int | None = None, reset: bool = False, stencil_point: tuple[int, int] | None = None,
    ) -> TileDiffResult:
        """Compare physical screen pixels. A missing stencil drift means no valid comparison."""
        data, error = self._rpc("POST", "/diff", hwnd=hwnd, reset=reset, stencil_point=stencil_point)
        try:
            elapsed = int(data.get("elapsed_ms", 0))
            if error:
                return TileDiffResult(ok=False, backend=str(data.get("backend", "")), elapsed_ms=elapsed, **error)
            rects = tuple(DirtyRect(int(r["x"]), int(r["y"]), int(r["width"]), int(r["height"])) for r in data["dirty_rects"])
            drift = data.get("stencil_l1_drift")
            if drift is not None and (type(drift) not in (int, float) or not 0 <= drift <= 1):
                raise ValueError("invalid stencil drift")
            if not isinstance(data["quiescent"], bool) or not isinstance(data["suppressed_media_only"], bool):
                raise ValueError("invalid diff flags")
            return TileDiffResult(
                ok=True, width=int(data["width"]), height=int(data["height"]), bounds=_parse_bounds(data.get("bounds")),
                dirty_rects=rects, dirty_tile_count=int(data["dirty_tile_count"]), dynamic_media_tiles=int(data["dynamic_media_tiles"]),
                max_tile_l1=float(data["max_tile_l1"]), quiescent=data["quiescent"], suppressed_media_only=data["suppressed_media_only"],
                stencil_l1_drift=None if drift is None else float(drift), elapsed_ms=elapsed, backend=str(data.get("backend", "")),
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            return TileDiffResult(ok=False, reason_code="invalid_diff_payload", error=str(exc))

    def capture_window(self, hwnd: int | None = None, *, max_dim: int = 1280, jpeg_quality: float = 0.80) -> NativeCaptureResult:
        data, error = self._rpc("POST", "/capture", hwnd=hwnd, max_dim=int(max_dim), jpeg_quality=float(jpeg_quality))
        if error:
            return NativeCaptureResult(ok=False, **error)
        jpeg_bytes: bytes | None = None
        if isinstance(b64_val := data.get("jpeg_b64"), str) and b64_val:
            try:
                jpeg_bytes = base64.b64decode(b64_val, validate=True)
            except (binascii.Error, ValueError) as exc:
                return NativeCaptureResult(ok=False, reason_code="invalid_capture_payload", error=f"invalid base64: {exc}")
        return NativeCaptureResult(
            ok=True, jpeg_bytes=jpeg_bytes, width=int(data.get("width", 0)), height=int(data.get("height", 0)),
            bounds=_parse_bounds(data.get("bounds")), dpi_scale=float(data.get("dpi_scale", 1.0)),
            backend=str(data.get("backend", "")), hdr_tone_mapped=bool(data.get("hdr_tone_mapped", False)),
            elapsed_ms=int(data.get("elapsed_ms", 0)),
        )

    def ocr_screen(
        self, *, hwnd: int | None = None, crop_rect: tuple[int, int, int, int] | None = None, max_words: int = 600
    ) -> OcrResult:
        data, error = self._rpc("POST", "/ocr", hwnd=hwnd, max_words=int(max_words), crop_rect=[int(v) for v in crop_rect] if crop_rect is not None else None)
        if error:
            return OcrResult(ok=False, elapsed_ms=int(data.get("elapsed_ms", 0)), **error)
        words = tuple(
            OcrWord(str(w.get("text", "")), float(w.get("x", 0.0)), float(w.get("y", 0.0)), float(w.get("width", 0.0)), float(w.get("height", 0.0)), int(w.get("line_idx", 0)))
            for w in (data.get("words") or []) if isinstance(w, dict)
        )
        lines = tuple(
            OcrLine(str(ln.get("text", "")), float(ln.get("x", 0.0)), float(ln.get("y", 0.0)), float(ln.get("width", 0.0)), float(ln.get("height", 0.0)))
            for ln in (data.get("lines") or []) if isinstance(ln, dict)
        )
        return OcrResult(
            ok=True, width=int(data.get("width", 0)), height=int(data.get("height", 0)),
            bounds=_parse_bounds(data.get("bounds")), dpi_scale=float(data.get("dpi_scale", 1.0)),
            backend=str(data.get("backend", "")), words=words, lines=lines, elapsed_ms=int(data.get("elapsed_ms", 0)),
        )

    def uia_snapshot(self, hwnd: int | None = None, *, max_nodes: int = 150) -> UiaSnapshotResult:
        data, error = self._rpc("POST", "/uia/snapshot", hwnd=hwnd, max_nodes=int(max_nodes))
        if error:
            return UiaSnapshotResult(ok=False, hwnd=int(hwnd or 0), **error)
        nodes = tuple(
            UiaNode(
                id=str(it.get("id", "")), name=str(it.get("name", "")), automation_id=str(it.get("automation_id", "")),
                control_type=int(it.get("control_type", 0)),
                bounds=(int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3])) if len(rb := (it.get("bounds") or [0, 0, 0, 0])) == 4 else (0, 0, 0, 0),
                is_enabled=bool(it.get("is_enabled", False)), is_password=bool(it.get("is_password", False)),
                supports_value=bool(it.get("supports_value", False)), supports_invoke=bool(it.get("supports_invoke", False)),
                supports_legacy_value=bool(it.get("supports_legacy_value", False)),
            )
            for it in (data.get("nodes") or []) if isinstance(it, dict)
        )
        return UiaSnapshotResult(
            ok=True, hwnd=int(data.get("hwnd", hwnd or 0)), nodes=nodes,
            truncated=bool(data.get("truncated", False)), elapsed_ms=int(data.get("elapsed_ms", 0)),
        )

    def uia_act(
        self, action: str, *, hwnd: int | None = None, automation_id: str | None = None,
        name: str | None = None, control_type: int | None = None, value: str | None = None,
    ) -> UiaActResult:
        data, error = self._rpc("POST", "/uia/act", action=action, hwnd=hwnd, automation_id=automation_id,
                                name=name, control_type=control_type, value=value)
        if error:
            return UiaActResult(ok=False, action=action, elapsed_ms=int(data.get("elapsed_ms", 0)), **error)
        pat, rb = data.get("pattern_used"), data.get("readback_value")
        return UiaActResult(
            ok=True, action=str(data.get("action", action)), pattern_used=str(pat) if pat is not None else None,
            readback_value=str(rb) if rb is not None else None, readback_verified=bool(data.get("readback_verified", False)),
            elapsed_ms=int(data.get("elapsed_ms", 0)),
        )
