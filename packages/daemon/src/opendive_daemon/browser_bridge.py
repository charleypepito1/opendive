"""CSWSH-hardened loopback-only (127.0.0.1) WebSocket bridge to the OpenDive MV3 Extension.

Enforces exact ``Origin`` / ``Host`` validation, 256-bit ``0600`` pairing token via
``auth_hello``/``auth_ack`` (WS ``4401`` on failure), dual Blindfold, and pinned MV3
document identity (``documentId``, ``origin``, ``href``, ``domRevision``).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import websockets.asyncio.server as ws_server_mod
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from opendive_daemon.diag_log import log_diag
from opendive_os.base import OSAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig
from opendive_router import safety_gate as _sg

LOOPBACK_HOST, DEFAULT_BRIDGE_PORT, DEFAULT_EXTENSION_ID = "127.0.0.1", 18766, "ceokckepdjjfebjegdeeiiellnejnnid"
WS_CLOSE_UNAUTHORIZED, DEFAULT_AUTH_TIMEOUT_S, TOKEN_FILENAME = 4401, 2.0, "browser_bridge_token"
STRUCTURED_ERROR_CODES = frozenset({"target_stale", "tab_identity_changed", "blindfold_blocked"})
MUTATING_RPC_METHODS = frozenset({"click_text", "type_text", "insert_text", "scroll_page", "youtube_action"})
_CLICK_VIDEO_OR_LINK_RE = re.compile(r"^(?:open|click(?:\s+on)?|play|watch)\s+(?:that\s+|the\s+)?(.+?)(?:\s+(?:video|link|button|right\s+there))?$", flags=re.IGNORECASE)
_GENERIC_FAST_TARGETS = frozenset({"it", "this", "that", "here", "video", "link", "button", "first", "second", "third", "last"})


class BlindfoldBlockedError(RuntimeError):
    """Raised when daemon-side or extension-side Blindfold blocks a browser action."""
    error_code: str = "blindfold_blocked"


def _opt_int(val: Any) -> int | None: return val if isinstance(val, int) and not isinstance(val, bool) else None


def _parse_json_dict(raw: str | bytes | bytearray) -> dict[str, Any] | None:
    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
    with contextlib.suppress(ValueError):
        if isinstance(parsed := json.loads(text), dict):
            return parsed
    return None


@dataclass(frozen=True)
class PinnedTabIdentity:
    """Immutable pinned identity of an observed MV3 browser document."""

    window_id: int | None
    tab_id: int
    document_id: str
    origin: str
    href: str
    dom_revision: int = 1
    frame_id: int = 0
    element_fingerprint: dict[str, Any] | None = None

    def to_wire(self, *, strict_revision: bool = True) -> dict[str, Any]:
        wire: dict[str, Any] = {"windowId": self.window_id, "tabId": self.tab_id, "frameId": self.frame_id, "documentId": self.document_id, "origin": self.origin, "href": self.href, "domRevision": self.dom_revision, "strictRevision": strict_revision}
        if self.element_fingerprint is not None:
            wire["elementFingerprint"] = dict(self.element_fingerprint)
        return wire

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> PinnedTabIdentity:
        tab_id = _opt_int(data.get("tabId", data.get("tab_id")))
        doc_id = data.get("documentId", data.get("document_id"))
        if tab_id is None:
            raise ValueError("PinnedTabIdentity requires integer tabId")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("PinnedTabIdentity requires non-empty documentId")
        rev = _opt_int(data.get("domRevision", data.get("dom_revision", 1)))
        raw_fp = data.get("elementFingerprint", data.get("element_fingerprint"))
        return cls(
            window_id=_opt_int(data.get("windowId", data.get("window_id"))), tab_id=tab_id, document_id=doc_id,
            origin=str(data.get("origin") or ""), href=str(data.get("href") or ""),
            dom_revision=rev if rev is not None and rev >= 1 else 1, frame_id=_opt_int(data.get("frameId", data.get("frame_id", 0))) or 0,
            element_fingerprint=dict(raw_fp) if isinstance(raw_fp, Mapping) else None,
        )


def compute_extension_id_from_key(b64_spki_key: str) -> str:
    """Compute Chromium's deterministic 32-char extension ID from a manifest base64 SPKI key."""
    digest = hashlib.sha256(base64.b64decode(b64_spki_key.strip(), validate=True)).digest()[:16]
    return "".join(chr(ord("a") + (b >> 4)) + chr(ord("a") + (b & 0x0F)) for b in digest)


def resolve_pairing_token_path(token_path: Path | None = None) -> Path:
    """Resolve pairing token path, honoring OPENDIVE_CACHE_DIR / XDG_CONFIG_HOME."""
    if token_path is not None:
        return Path(token_path)
    if cache_dir := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        return Path(cache_dir).expanduser() / TOKEN_FILENAME
    if xdg := os.environ.get("XDG_CONFIG_HOME", "").strip():
        return Path(xdg).expanduser() / "opendive" / TOKEN_FILENAME
    return Path.home() / ".config" / "opendive" / TOKEN_FILENAME


def _chmod_quiet(path: Path, mode: int) -> None:
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(path, mode)


def load_or_create_pairing_token(token_path: Path | None = None) -> tuple[str, Path]:
    """Load an existing 256-bit pairing token or persist a fresh one with 0600 permissions."""
    path = resolve_pairing_token_path(token_path)
    if path.is_file() and len(existing := path.read_text(encoding="utf-8").strip()) >= 32:
        _chmod_quiet(path, 0o600)
        return existing, path
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        _chmod_quiet(path.parent, 0o700)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
        _chmod_quiet(path, 0o600)
    else:
        path.write_text(token + "\n", encoding="utf-8")
    return token, path


def build_blindfold_policy_snapshot(safety: SafetyConfig) -> dict[str, Any]:
    """Build the daemon's authoritative Blindfold policy snapshot sent in ``auth_ack``."""
    bf = _sg.blindfold_config_from_safety(safety)
    return {"enabled": bf.enabled, "block_incognito": True, "app_patterns": list(bf.app_patterns), "window_title_patterns": list(bf.window_title_patterns), "url_patterns": list(bf.url_patterns), "custom_patterns": list(bf.custom_patterns)}


def _normalize_extension_ids(allowed_extension_ids: Sequence[str] | None) -> tuple[str, ...]:
    vals = [i.strip().lower().removeprefix("chrome-extension://").rstrip("/") for i in (allowed_extension_ids or [DEFAULT_EXTENSION_ID])]
    return tuple(dict.fromkeys(v for v in vals if v)) or (DEFAULT_EXTENSION_ID,)


def _extract_error_code(payload: Mapping[str, Any]) -> str | None:
    for key in ("error_code", "errorCode", "code"):
        if isinstance(val := payload.get(key), str) and val:
            return val
    return err if isinstance(err := payload.get("error"), str) and err in STRUCTURED_ERROR_CODES else None


class BrowserBridgeServer:
    """CSWSH-hardened loopback ``127.0.0.1`` JSON-RPC server for the MV3 browser extension."""

    def __init__(
        self, *, port: int = DEFAULT_BRIDGE_PORT, pairing_token: str | None = None,
        token_path: Path | None = None, safety: SafetyConfig | None = None,
        allowed_extension_ids: Sequence[str] | None = None, auth_timeout_s: float = DEFAULT_AUTH_TIMEOUT_S,
        on_status_change: Callable[[bool], Any] | None = None,
        on_state_trigger: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        if not (0 <= port <= 65535):
            raise ValueError(f"port must be in 0..65535, got {port}")
        if auth_timeout_s <= 0:
            raise ValueError("auth_timeout_s must be positive")
        self._requested_port, self._bound_port = int(port), None
        self._safety, self._auth_timeout_s = safety or SafetyConfig(), float(auth_timeout_s)
        self._allowed_extension_ids = _normalize_extension_ids(allowed_extension_ids)
        self._allowed_origins = frozenset(f"chrome-extension://{eid}" for eid in self._allowed_extension_ids)
        if pairing_token is not None:
            if not pairing_token.strip():
                raise ValueError("pairing_token must not be empty")
            self._pairing_token = pairing_token.strip()
            self._token_path: Path | None = Path(token_path) if token_path is not None else None
        else:
            self._pairing_token, self._token_path = load_or_create_pairing_token(token_path)
        self._server: ws_server_mod.Server | None = None
        self._client: ws_server_mod.ServerConnection | None = None
        self._server_loop: asyncio.AbstractEventLoop | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._pins_by_tab: dict[int, PinnedTabIdentity] = {}
        self._last_pin: PinnedTabIdentity | None = None
        self._on_status_change, self._on_state_trigger = on_status_change, on_state_trigger

    @property
    def is_connected(self) -> bool: return self._client is not None
    @property
    def bound_port(self) -> int | None: return self._bound_port
    @property
    def pairing_token(self) -> str: return self._pairing_token
    @property
    def token_path(self) -> Path | None: return self._token_path
    @property
    def allowed_extension_ids(self) -> tuple[str, ...]: return self._allowed_extension_ids
    @property
    def allowed_origins(self) -> frozenset[str]: return self._allowed_origins
    @property
    def last_pin(self) -> PinnedTabIdentity | None: return self._last_pin
    def get_pinned_identity(self, tab_id: int | None = None) -> PinnedTabIdentity | None: return self._last_pin if tab_id is None else self._pins_by_tab.get(tab_id)
    def record_pin(self, pin: PinnedTabIdentity) -> None: self._pins_by_tab[pin.tab_id] = self._last_pin = pin
    def set_state_trigger_handler(self, cb: Callable[[dict[str, Any]], Any] | None) -> None: self._on_state_trigger = cb

    def get_pairing_info(self) -> dict[str, Any]:
        """Return pairing metadata for Setup / Chrome extension 1-click pairing."""
        port = self._bound_port if self._bound_port is not None else self._requested_port
        return {"token": self._pairing_token, "extension_id": self._allowed_extension_ids[0], "ws_url": f"ws://{LOOPBACK_HOST}:{port}/browser", "connected": self.is_connected, "token_path": str(self._token_path) if self._token_path is not None else None}

    def _validate_handshake(self, connection: ws_server_mod.ServerConnection, request: Request) -> Response | None:
        if urlsplit(request.path).path != "/browser":
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")
        port = self._bound_port if self._bound_port is not None else self._requested_port
        hosts, origins = request.headers.get_all("Host"), request.headers.get_all("Origin")
        if len(hosts) != 1 or hosts[0].strip().lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            log_diag(f"browser_bridge_rejected: bad_host={hosts!r}")
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden host\n")
        if len(origins) != 1 or origins[0].strip() not in self._allowed_origins:
            log_diag(f"browser_bridge_rejected: bad_origin={origins!r}")
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden origin\n")
        return None

    def _fail_pending(self, reason: str) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(RuntimeError(reason))
        self._pending.clear()

    async def start(self) -> int:
        if self._server is not None and self._bound_port is not None:
            return self._bound_port
        self._server_loop = asyncio.get_running_loop()
        self._server = await ws_server_mod.serve(self._handle_connection, host=LOOPBACK_HOST, port=self._requested_port, process_request=self._validate_handshake, max_size=4 * 1024 * 1024)
        self._bound_port = int(self._server.sockets[0].getsockname()[1]) if self._server.sockets else self._requested_port
        return self._bound_port

    async def stop(self) -> None:
        self._fail_pending("BrowserBridgeServer stopped")
        self._pins_by_tab.clear()
        self._last_pin = None
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.close()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
        self._client, self._server, self._bound_port, self._server_loop = None, None, None, None

    async def _authenticate_client(self, ws: ws_server_mod.ServerConnection) -> bool:
        try:
            async with asyncio.timeout(self._auth_timeout_s):
                raw = await ws.recv()
        except (TimeoutError, ConnectionClosed):
            with contextlib.suppress(Exception):
                await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="auth_timeout")
            return False
        msg = _parse_json_dict(raw)
        if msg is None or msg.get("type") != "auth_hello":
            await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="auth_hello_required")
            return False
        presented = msg.get("token")
        if not isinstance(presented, str) or not hmac.compare_digest(presented, self._pairing_token):
            log_diag(f"browser_bridge_auth_failed: invalid_pairing_token token_path={self._token_path}")
            await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="invalid_pairing_token")
            return False
        ack = {"type": "auth_ack", "ok": True, "protocol_version": "1.0", "blindfold": build_blindfold_policy_snapshot(self._safety)}
        await ws.send(json.dumps(ack, separators=(",", ":")))
        return True

    def _notify_status(self, connected: bool) -> None:
        if self._on_status_change is not None:
            with contextlib.suppress(Exception):
                self._on_status_change(connected)

    async def _handle_connection(self, ws: ws_server_mod.ServerConnection) -> None:
        self._server_loop = asyncio.get_running_loop()
        if not await self._authenticate_client(ws):
            return
        self._client = ws
        log_diag("browser_bridge_connected")
        self._notify_status(True)
        try:
            async for raw in ws:
                msg = _parse_json_dict(raw)
                if msg is None:
                    continue
                if msg.get("type") == "ping":
                    with contextlib.suppress(Exception):
                        await ws.send(json.dumps({"type": "pong", "ts": msg.get("ts")}, separators=(",", ":")))
                elif msg.get("type") == "browser_state_trigger":
                    if self._on_state_trigger is not None:
                        with contextlib.suppress(Exception):
                            self._on_state_trigger(msg)
                elif msg.get("type") not in {"hello", "auth_hello"} and isinstance(msg.get("id"), int) and (fut := self._pending.pop(msg["id"], None)) is not None and not fut.done():
                    fut.set_result(msg)
        except ConnectionClosed:
            pass
        finally:
            if self._client is ws:
                self._client = None
                self._fail_pending("Browser extension disconnected")
                self._pins_by_tab.clear()
                self._last_pin = None
                log_diag("browser_bridge_disconnected")
                self._notify_status(False)

    def check_tab_blindfold(self, *, url: str | None = None, title: str | None = None, incognito: bool = False, safety: SafetyConfig | None = None, base_probe: ContextProbe | None = None) -> tuple[bool, str]:
        bf_cfg = _sg.blindfold_config_from_safety(safety or self._safety)
        if not bf_cfg.enabled:
            return (False, "")
        if incognito:
            return (True, "sensitive_app_blindfold: Incognito/InPrivate tab blocked by blindfold")
        probe = ContextProbe(utterance=base_probe.utterance if base_probe else "", os=base_probe.os if base_probe else "darwin", active_app=base_probe.active_app if base_probe else "Browser", active_window_title=title if title is not None else (base_probe.active_window_title if base_probe else ""), active_url=url if url is not None else (base_probe.active_url if base_probe else None))
        bf = _sg.check_blindfold(probe, bf_cfg)
        return (True, f"sensitive_app_blindfold: {bf.reason}") if bf.blocked else (False, "")

    def _enforce_response_blindfold(self, result: dict[str, Any], *, safety: SafetyConfig, probe: ContextProbe | None) -> None:
        tab_meta: dict[str, Any] = result["tab"] if isinstance(result.get("tab"), dict) else {}
        url = tab_meta.get("url") if isinstance(tab_meta.get("url"), str) else result.get("url")
        title = tab_meta.get("title") if isinstance(tab_meta.get("title"), str) else result.get("title")
        blocked, reason = self.check_tab_blindfold(url=url if isinstance(url, str) else None, title=title if isinstance(title, str) else None, incognito=bool(tab_meta.get("incognito", result.get("incognito", False))), safety=safety, base_probe=probe)
        if blocked:
            raise BlindfoldBlockedError(reason)

    async def _enforce_active_tab_blindfold(self, *, safety: SafetyConfig, probe: ContextProbe | None, timeout_s: float = 1.5) -> None:
        tab_info = await self.call("get_active_tab", {}, timeout_s=timeout_s, safety=safety, probe=probe)
        if tab_info.get("blindfold_blocked"):
            raise BlindfoldBlockedError(f"sensitive_app_blindfold: {tab_info.get('blindfold_reason') or 'Blocked by extension blindfold'}")
        self._enforce_response_blindfold(tab_info, safety=safety, probe=probe)

    async def call(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float = 3.0,
        safety: SafetyConfig | None = None, probe: ContextProbe | None = None,
        pin: PinnedTabIdentity | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke an RPC method on the authenticated MV3 extension with Blindfold & pin checks."""
        coro = self._call_on_server_loop(method, params, timeout_s=timeout_s, safety=safety, probe=probe, pin=pin)
        if (loop := self._server_loop) is not None and loop.is_running() and asyncio.get_running_loop() is not loop:
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))
        return await coro

    async def _call_on_server_loop(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float = 3.0,
        safety: SafetyConfig | None = None, probe: ContextProbe | None = None,
        pin: PinnedTabIdentity | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._client is None:
            raise RuntimeError("OpenDive browser extension is not connected")
        eff_safety, req_params = safety or self._safety, dict(params or {})
        if pin is not None:
            req_params["pin"] = pin.to_wire() if isinstance(pin, PinnedTabIdentity) else dict(pin)
        elif isinstance(req_params.get("pin"), PinnedTabIdentity):
            req_params["pin"] = req_params["pin"].to_wire()
        if method == "open_url" and isinstance(req_params.get("url"), str):
            blocked, reason = self.check_tab_blindfold(url=req_params["url"], safety=eff_safety, base_probe=probe)
            if blocked:
                raise BlindfoldBlockedError(reason)
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await self._client.send(json.dumps({"id": rid, "method": method, "params": req_params}, separators=(",", ":")))
            async with asyncio.timeout(timeout_s):
                reply = await fut
        except TimeoutError as exc:
            raise RuntimeError(f"Browser extension RPC '{method}' timed out") from exc
        finally:
            self._pending.pop(rid, None)
        if not reply.get("ok"):
            err_code = _extract_error_code(reply)
            if err_code == "blindfold_blocked":
                raise BlindfoldBlockedError(f"sensitive_app_blindfold: {reply.get('detail') or 'Blocked by extension blindfold'}")
            if err_code in {"target_stale", "tab_identity_changed"}:
                return {"ok": False, "error_code": err_code, "error": str(reply.get("error") or err_code), "detail": str(reply.get("detail") or ""), "current": reply.get("current"), "tab": reply.get("tab")}
            raise RuntimeError(str(reply.get("error") or f"RPC {method} failed"))
        raw_result = reply.get("result")
        result = raw_result if isinstance(raw_result, dict) else {"value": raw_result}
        if result.get("ok") is False and (res_code := _extract_error_code(result)) is not None:
            if res_code == "blindfold_blocked":
                raise BlindfoldBlockedError(f"sensitive_app_blindfold: {result.get('detail') or result.get('reason') or 'Blocked by extension blindfold'}")
            result["error_code"] = res_code
        if isinstance(raw_pin := result.get("pin"), Mapping):
            with contextlib.suppress(ValueError):
                self.record_pin(PinnedTabIdentity.from_wire(raw_pin))
        if method != "get_active_tab":
            self._enforce_response_blindfold(result, safety=eff_safety, probe=probe)
        return result

    async def dom_snapshot(self, *, tab_id: int | None = None, probe: ContextProbe | None = None, safety: SafetyConfig | None = None, timeout_s: float = 3.0) -> dict[str, Any]:
        return await self.call("dom_snapshot", {"tabId": tab_id} if tab_id is not None else {}, timeout_s=timeout_s, safety=safety, probe=probe)

    async def render_lens_highlights(self, items: Sequence[Mapping[str, Any]], *, pin: PinnedTabIdentity | Mapping[str, Any] | None = None, probe: ContextProbe | None = None, safety: SafetyConfig | None = None, timeout_s: float = 3.0) -> dict[str, Any]:
        return await self.call("render_lens_highlights", {"items": [dict(i) for i in items]}, timeout_s=timeout_s, safety=safety, probe=probe, pin=pin)

    async def clear_lens_highlights(self, pin: PinnedTabIdentity | Mapping[str, Any] | None = None, *, probe: ContextProbe | None = None, safety: SafetyConfig | None = None, timeout_s: float = 3.0) -> dict[str, Any]:
        return await self.call("clear_lens_highlights", {}, timeout_s=timeout_s, safety=safety, probe=probe, pin=pin)

    async def type_text(self, text: str, *, selector: str | None = None, query: str | None = None, replace: bool = False, submit: bool = False, tab_id: int | None = None, probe: ContextProbe | None = None, safety: SafetyConfig | None = None, timeout_s: float = 3.0, pin: PinnedTabIdentity | None = None) -> dict[str, Any]:
        eff_safety = safety or self._safety
        if probe is not None and (bf := _sg.check_blindfold(probe, _sg.blindfold_config_from_safety(eff_safety))).blocked:
            raise BlindfoldBlockedError(f"sensitive_app_blindfold: {bf.reason}")
        if pin is None and tab_id is None:
            await self._enforce_active_tab_blindfold(safety=eff_safety, probe=probe)
        params = {k: v for k, v in (("text", text), ("replace", replace), ("submit", submit), ("selector", selector), ("query", query), ("tabId", tab_id)) if v is not None}
        return await self.call("type_text", params, timeout_s=timeout_s, safety=eff_safety, probe=probe, pin=pin)

    async def try_fast_browser_goal(self, goal: str, probe: ContextProbe, *, safety: SafetyConfig, adapter: OSAdapter | None = None) -> tuple[bool, str] | None:
        if not self.is_connected:
            return None
        if (bf := _sg.check_blindfold(probe, _sg.blindfold_config_from_safety(safety))).blocked:
            return (False, f"sensitive_app_blindfold: {bf.reason}")
        lower = " ".join(goal.strip().split()).lower()
        from opendive_daemon.fastpath_guards import is_interactive_game_goal
        if is_interactive_game_goal(lower):
            return None
        is_comment = "comment" in lower and any(w in lower for w in ("scroll", "check", "go to", "show"))
        is_desc = not is_comment and "description" in lower and any(w in lower for w in ("copy", "read", "go to", "open"))
        m = None if (is_comment or is_desc) else _CLICK_VIDEO_OR_LINK_RE.match(lower)
        cand = m.group(1).strip() if m is not None else ""
        click_target = cand if (len(cand) >= 3 and cand not in _GENERIC_FAST_TARGETS and not _sg.check_name_floor_override(cand)) else ""
        if not (is_comment or is_desc or click_target):
            return None
        try:
            await self._enforce_active_tab_blindfold(safety=safety, probe=probe)
            if is_comment:
                res = await self.call("youtube_action", {"action": "scroll_comments"}, safety=safety, probe=probe)
                return (bool(res.get("ok")), str(res.get("detail") or "Scrolled to comments"))
            if is_desc:
                res = await self.call("youtube_action", {"action": "copy_description"}, safety=safety, probe=probe)
                text = str(res.get("text") or "").strip()
                if text and adapter is not None:
                    adapter.clipboard_write(text)
                return (True, f"Copied video description ({len(text)} chars)") if (res.get("ok") and text) else None
            res = await self.call("click_text", {"query": click_target}, safety=safety, probe=probe)
            return (True, f"Clicked '{res.get('label', click_target)}' via Turbo Browser DOM") if res.get("clicked") else None
        except BlindfoldBlockedError as exc:
            return (False, str(exc))


__all__ = [
    "DEFAULT_AUTH_TIMEOUT_S", "DEFAULT_BRIDGE_PORT", "DEFAULT_EXTENSION_ID", "LOOPBACK_HOST",
    "MUTATING_RPC_METHODS", "STRUCTURED_ERROR_CODES", "WS_CLOSE_UNAUTHORIZED", "BlindfoldBlockedError",
    "BrowserBridgeServer", "PinnedTabIdentity", "build_blindfold_policy_snapshot",
    "compute_extension_id_from_key", "load_or_create_pairing_token", "resolve_pairing_token_path",
]
