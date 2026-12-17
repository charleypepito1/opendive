"""CSWSH-hardened loopback-only (127.0.0.1) WebSocket bridge to the OpenDive MV3 Extension.

Enforces exact ``Origin`` (``chrome-extension://<pinned_id>``) and ``Host`` validation,
a 256-bit ``0600`` pairing token via ``auth_hello``/``auth_ack`` (WS ``4401`` on failure
or 2 s timeout), and daemon-side Blindfold on extension-reported tab URLs & Incognito state.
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
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import websockets.asyncio.server as ws_server_mod
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from opendive_os.base import OSAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig
from opendive_router.safety_gate import blindfold_config_from_safety, check_blindfold

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 18766
DEFAULT_EXTENSION_ID = "ceokckepdjjfebjegdeeiiellnejnnid"
WS_CLOSE_UNAUTHORIZED = 4401
DEFAULT_AUTH_TIMEOUT_S = 2.0
TOKEN_FILENAME = "browser_bridge_token"

_CLICK_VIDEO_OR_LINK_RE = re.compile(
    r"^(?:open|click(?:\s+on)?|play|watch)\s+(?:that\s+|the\s+)?(.+?)(?:\s+(?:video|link|button|right\s+there))?$",
    flags=re.IGNORECASE,
)


class BlindfoldBlockedError(RuntimeError):
    """Raised when daemon-side or extension-side Blindfold blocks a browser action."""


def compute_extension_id_from_key(b64_spki_key: str) -> str:
    """Compute Chromium's deterministic 32-char extension ID from a manifest base64 SPKI key."""
    der = base64.b64decode(b64_spki_key.strip(), validate=True)
    digest = hashlib.sha256(der).digest()[:16]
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


def load_or_create_pairing_token(token_path: Path | None = None) -> tuple[str, Path]:
    """Load an existing 256-bit pairing token or persist a fresh one with 0600 permissions."""
    path = resolve_pairing_token_path(token_path)
    if path.is_file():
        existing = path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.chmod(path, 0o600)
            return existing, path

    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(path.parent, 0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (token + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
    else:
        path.write_text(token + "\n", encoding="utf-8")
    return token, path


def build_blindfold_policy_snapshot(safety: SafetyConfig) -> dict[str, Any]:
    """Build the daemon's authoritative Blindfold policy snapshot sent in ``auth_ack``."""
    bf = blindfold_config_from_safety(safety)
    return {
        "enabled": bf.enabled,
        "block_incognito": True,
        "app_patterns": list(bf.app_patterns),
        "window_title_patterns": list(bf.window_title_patterns),
        "url_patterns": list(bf.url_patterns),
        "custom_patterns": list(bf.custom_patterns),
    }


def _normalize_extension_ids(allowed_extension_ids: Sequence[str] | None) -> tuple[str, ...]:
    raw = list(allowed_extension_ids) if allowed_extension_ids else [DEFAULT_EXTENSION_ID]
    cleaned: list[str] = []
    for item in raw:
        val = item.strip().lower().removeprefix("chrome-extension://").rstrip("/")
        if val and val not in cleaned:
            cleaned.append(val)
    return tuple(cleaned or [DEFAULT_EXTENSION_ID])


class BrowserBridgeServer:
    """CSWSH-hardened loopback ``127.0.0.1`` JSON-RPC server for the MV3 browser extension."""

    def __init__(
        self,
        *,
        port: int = DEFAULT_BRIDGE_PORT,
        pairing_token: str | None = None,
        token_path: Path | None = None,
        safety: SafetyConfig | None = None,
        allowed_extension_ids: Sequence[str] | None = None,
        auth_timeout_s: float = DEFAULT_AUTH_TIMEOUT_S,
    ) -> None:
        if not (0 <= port <= 65535):
            raise ValueError(f"port must be in 0..65535, got {port}")
        if auth_timeout_s <= 0:
            raise ValueError("auth_timeout_s must be positive")
        self._requested_port = int(port)
        self._bound_port: int | None = None
        self._safety = safety or SafetyConfig()
        self._allowed_extension_ids = _normalize_extension_ids(allowed_extension_ids)
        self._allowed_origins = frozenset(f"chrome-extension://{eid}" for eid in self._allowed_extension_ids)
        self._auth_timeout_s = float(auth_timeout_s)
        if pairing_token is not None:
            if not pairing_token.strip():
                raise ValueError("pairing_token must not be empty")
            self._pairing_token = pairing_token.strip()
            self._token_path: Path | None = Path(token_path) if token_path is not None else None
        else:
            self._pairing_token, self._token_path = load_or_create_pairing_token(token_path)

        self._server: ws_server_mod.Server | None = None
        self._client: ws_server_mod.ServerConnection | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def pairing_token(self) -> str:
        return self._pairing_token

    @property
    def token_path(self) -> Path | None:
        return self._token_path

    @property
    def allowed_extension_ids(self) -> tuple[str, ...]:
        return self._allowed_extension_ids

    @property
    def allowed_origins(self) -> frozenset[str]:
        return self._allowed_origins

    def _validate_handshake(self, connection: ws_server_mod.ServerConnection, request: Request) -> Response | None:
        """Enforce exact single Origin (chrome-extension://<pinned_id>) and exact loopback Host."""
        if urlsplit(request.path).path != "/browser":
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")
        port = self._bound_port if self._bound_port is not None else self._requested_port
        hosts = request.headers.get_all("Host")
        if len(hosts) != 1 or hosts[0].strip().lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden host\n")
        origins = request.headers.get_all("Origin")
        if len(origins) != 1 or origins[0].strip() not in self._allowed_origins:
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden origin\n")
        return None

    async def start(self) -> int:
        if self._server is not None and self._bound_port is not None:
            return self._bound_port
        self._server = await ws_server_mod.serve(
            self._handle_connection, host=LOOPBACK_HOST, port=self._requested_port,
            process_request=self._validate_handshake, max_size=4 * 1024 * 1024,
        )
        sockets = self._server.sockets
        self._bound_port = int(sockets[0].getsockname()[1]) if sockets else self._requested_port
        return self._bound_port

    async def stop(self) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError("BrowserBridgeServer stopped"))
        self._pending.clear()
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.close()
            self._client = None
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        self._bound_port = None

    async def _authenticate_client(self, ws: ws_server_mod.ServerConnection) -> bool:
        """Require ``auth_hello`` with matching 256-bit pairing token within ``auth_timeout_s``."""
        try:
            async with asyncio.timeout(self._auth_timeout_s):
                raw = await ws.recv()
        except (TimeoutError, ConnectionClosed):
            with contextlib.suppress(Exception):
                await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="auth_timeout")
            return False

        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        try:
            msg = json.loads(text)
        except ValueError:
            await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="invalid_auth_json")
            return False

        if not isinstance(msg, dict) or msg.get("type") != "auth_hello":
            await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="auth_hello_required")
            return False

        presented = msg.get("token")
        if not isinstance(presented, str) or not hmac.compare_digest(presented, self._pairing_token):
            await ws.close(code=WS_CLOSE_UNAUTHORIZED, reason="invalid_pairing_token")
            return False

        ack = {
            "type": "auth_ack", "ok": True, "protocol_version": "1.0",
            "blindfold": build_blindfold_policy_snapshot(self._safety),
        }
        await ws.send(json.dumps(ack, separators=(",", ":")))
        return True

    async def _handle_connection(self, ws: ws_server_mod.ServerConnection) -> None:
        if not await self._authenticate_client(ws):
            return
        self._client = ws
        try:
            async for raw in ws:
                text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
                try:
                    msg = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "ping":
                    with contextlib.suppress(Exception):
                        await ws.send(json.dumps({"type": "pong", "ts": msg.get("ts")}, separators=(",", ":")))
                    continue
                if msg_type in {"hello", "auth_hello"}:
                    continue
                rid = msg.get("id")
                if isinstance(rid, int):
                    fut = self._pending.pop(rid, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except ConnectionClosed:
            pass
        finally:
            if self._client is ws:
                self._client = None

    def check_tab_blindfold(
        self,
        *,
        url: str | None = None,
        title: str | None = None,
        incognito: bool = False,
        safety: SafetyConfig | None = None,
        base_probe: ContextProbe | None = None,
    ) -> tuple[bool, str]:
        """Authoritative daemon-side Blindfold check on extension-reported tab URL/incognito."""
        bf_cfg = blindfold_config_from_safety(safety or self._safety)
        if not bf_cfg.enabled:
            return (False, "")
        if incognito:
            return (True, "sensitive_app_blindfold: Incognito/InPrivate tab blocked by blindfold")
        probe = ContextProbe(
            utterance=base_probe.utterance if base_probe is not None else "",
            os=base_probe.os if base_probe is not None else "darwin",
            active_app=base_probe.active_app if base_probe is not None else "Browser",
            active_window_title=title if title is not None else (base_probe.active_window_title if base_probe else ""),
            active_url=url if url is not None else (base_probe.active_url if base_probe else None),
        )
        bf = check_blindfold(probe, bf_cfg)
        return (True, f"sensitive_app_blindfold: {bf.reason}") if bf.blocked else (False, "")

    def _enforce_response_blindfold(
        self, result: dict[str, Any], *, safety: SafetyConfig, probe: ContextProbe | None
    ) -> None:
        raw_tab = result.get("tab")
        tab_meta: dict[str, Any] = raw_tab if isinstance(raw_tab, dict) else {}
        url = tab_meta.get("url") if isinstance(tab_meta.get("url"), str) else result.get("url")
        title = tab_meta.get("title") if isinstance(tab_meta.get("title"), str) else result.get("title")
        incognito = bool(tab_meta.get("incognito", result.get("incognito", False)))
        blocked, reason = self.check_tab_blindfold(
            url=url if isinstance(url, str) else None, title=title if isinstance(title, str) else None,
            incognito=incognito, safety=safety, base_probe=probe,
        )
        if blocked:
            raise BlindfoldBlockedError(reason)

    async def _enforce_active_tab_blindfold(
        self, *, safety: SafetyConfig, probe: ContextProbe | None, timeout_s: float = 1.5
    ) -> None:
        """Query extension active-tab metadata and enforce daemon-side Blindfold before acting."""
        tab_info = await self.call("get_active_tab", {}, timeout_s=timeout_s, safety=safety, probe=probe)
        if tab_info.get("blindfold_blocked"):
            detail = str(tab_info.get("blindfold_reason") or "Blocked by extension blindfold")
            raise BlindfoldBlockedError(f"sensitive_app_blindfold: {detail}")
        self._enforce_response_blindfold(tab_info, safety=safety, probe=probe)

    async def call(
        self, method: str, params: dict[str, Any] | None = None, *,
        timeout_s: float = 3.0, safety: SafetyConfig | None = None, probe: ContextProbe | None = None,
    ) -> dict[str, Any]:
        """Invoke an RPC method on the authenticated MV3 extension with Blindfold enforcement."""
        if self._client is None:
            raise RuntimeError("OpenDive browser extension is not connected")
        eff_safety = safety or self._safety
        req_params = dict(params or {})
        if method == "open_url" and isinstance(req_params.get("url"), str):
            blocked, reason = self.check_tab_blindfold(url=req_params["url"], safety=eff_safety, base_probe=probe)
            if blocked:
                raise BlindfoldBlockedError(reason)

        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self._client.send(json.dumps({"id": rid, "method": method, "params": req_params}, separators=(",", ":")))
        try:
            async with asyncio.timeout(timeout_s):
                reply = await fut
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            raise RuntimeError(f"Browser extension RPC '{method}' timed out") from exc

        if not reply.get("ok"):
            if reply.get("code") == "blindfold_blocked" or reply.get("error") == "blindfold_blocked":
                raise BlindfoldBlockedError(
                    f"sensitive_app_blindfold: {reply.get('detail') or 'Blocked by extension blindfold'}"
                )
            raise RuntimeError(str(reply.get("error") or f"RPC {method} failed"))

        raw_result = reply.get("result")
        result = raw_result if isinstance(raw_result, dict) else {"value": raw_result}
        if method != "get_active_tab":
            self._enforce_response_blindfold(result, safety=eff_safety, probe=probe)
        return result

    async def type_text(
        self, text: str, *, selector: str | None = None, query: str | None = None,
        replace: bool = False, submit: bool = False, probe: ContextProbe | None = None,
        safety: SafetyConfig | None = None, timeout_s: float = 3.0,
    ) -> dict[str, Any]:
        """Insert text into a browser input/contenteditable via Track 1 Tier 1A/1B with Blindfold."""
        eff_safety = safety or self._safety
        if probe is not None:
            bf = check_blindfold(probe, blindfold_config_from_safety(eff_safety))
            if bf.blocked:
                raise BlindfoldBlockedError(f"sensitive_app_blindfold: {bf.reason}")
        await self._enforce_active_tab_blindfold(safety=eff_safety, probe=probe)
        params: dict[str, Any] = {"text": text, "replace": replace, "submit": submit}
        if selector:
            params["selector"] = selector
        if query:
            params["query"] = query
        return await self.call("type_text", params, timeout_s=timeout_s, safety=eff_safety, probe=probe)

    async def try_fast_browser_goal(
        self, goal: str, probe: ContextProbe, *, safety: SafetyConfig, adapter: OSAdapter | None = None
    ) -> tuple[bool, str] | None:
        """Attempt zero-screenshot deterministic DOM execution with dual Blindfold enforcement."""
        if not self.is_connected:
            return None
        bf = check_blindfold(probe, blindfold_config_from_safety(safety))
        if bf.blocked:
            return (False, f"sensitive_app_blindfold: {bf.reason}")
        try:
            await self._enforce_active_tab_blindfold(safety=safety, probe=probe)
        except BlindfoldBlockedError as exc:
            return (False, str(exc))

        lower = " ".join(goal.strip().split()).lower()
        try:
            if "comment" in lower and any(w in lower for w in ("scroll", "check", "go to", "show")):
                res = await self.call("youtube_action", {"action": "scroll_comments"}, safety=safety, probe=probe)
                return (bool(res.get("ok")), str(res.get("detail") or "Scrolled to comments"))

            if "description" in lower and any(w in lower for w in ("copy", "read", "go to", "open")):
                res = await self.call("youtube_action", {"action": "copy_description"}, safety=safety, probe=probe)
                text = str(res.get("text") or "").strip()
                if text and adapter is not None:
                    adapter.clipboard_write(text)
                return (True, f"Copied video description ({len(text)} chars)") if (res.get("ok") and text) else None

            m = _CLICK_VIDEO_OR_LINK_RE.match(lower)
            if m is not None:
                target = m.group(1).strip()
                if target and len(target) >= 3 and target not in {"it", "this", "that", "here"}:
                    res = await self.call("click_text", {"query": target}, safety=safety, probe=probe)
                    if res.get("clicked"):
                        return (True, f"Clicked '{res.get('label', target)}' via Turbo Browser DOM")
        except BlindfoldBlockedError as exc:
            return (False, str(exc))
        return None


__all__ = [
    "DEFAULT_AUTH_TIMEOUT_S",
    "DEFAULT_BRIDGE_PORT",
    "DEFAULT_EXTENSION_ID",
    "LOOPBACK_HOST",
    "WS_CLOSE_UNAUTHORIZED",
    "BlindfoldBlockedError",
    "BrowserBridgeServer",
    "build_blindfold_policy_snapshot",
    "compute_extension_id_from_key",
    "load_or_create_pairing_token",
    "resolve_pairing_token_path",
]
