"""Loopback-only (127.0.0.1) WebSocket bridge to the OpenDive MV3 Browser Extension.

Gives OpenDive sub-400 ms zero-screenshot control over the user's real logged-in
Chrome/Edge/Brave tabs (switching tabs, clicking visible links/videos by title,
expanding & copying YouTube descriptions, scrolling directly to comments) while
strictly enforcing OpenDive's sensitive-site Blindfold before every DOM action.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from typing import Any

import websockets.asyncio.server as ws_server_mod
from websockets.exceptions import ConnectionClosed

from opendive_os.base import OSAdapter
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig
from opendive_router.safety_gate import blindfold_config_from_safety, check_blindfold

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 18766

_CLICK_VIDEO_OR_LINK_RE = re.compile(
    r"^(?:open|click(?:\s+on)?|play|watch)\s+(?:that\s+|the\s+)?(.+?)(?:\s+(?:video|link|button|right\s+there))?$",
    flags=re.IGNORECASE,
)


class BrowserBridgeServer:
    """Loopback ``127.0.0.1`` JSON-RPC server for the MV3 browser companion extension."""

    def __init__(self, *, port: int = DEFAULT_BRIDGE_PORT) -> None:
        if not (0 <= port <= 65535):
            raise ValueError(f"port must be in 0..65535, got {port}")
        self._requested_port = int(port)
        self._bound_port: int | None = None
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

    async def start(self) -> int:
        if self._server is not None and self._bound_port is not None:
            return self._bound_port
        self._server = await ws_server_mod.serve(
            self._handle_connection,
            host=LOOPBACK_HOST,
            port=self._requested_port,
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

    async def _handle_connection(self, ws: ws_server_mod.ServerConnection) -> None:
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
                if msg.get("type") in {"ping", "hello"}:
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

    async def call(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float = 3.0
    ) -> dict[str, Any]:
        """Invoke an RPC method on the connected MV3 browser extension."""
        if self._client is None:
            raise RuntimeError("OpenDive browser extension is not connected")
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        payload = {"id": rid, "method": method, "params": params or {}}
        await self._client.send(json.dumps(payload, separators=(",", ":")))
        try:
            async with asyncio.timeout(timeout_s):
                reply = await fut
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            raise RuntimeError(f"Browser extension RPC '{method}' timed out") from exc
        if not reply.get("ok"):
            raise RuntimeError(str(reply.get("error") or f"RPC {method} failed"))
        result = reply.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def try_fast_browser_goal(
        self,
        goal: str,
        probe: ContextProbe,
        *,
        safety: SafetyConfig,
        adapter: OSAdapter | None = None,
    ) -> tuple[bool, str] | None:
        """Attempt zero-screenshot deterministic DOM execution for common browser goals.

        Returns ``(ok, message)`` when handled directly via the MV3 extension, or ``None``
        to fall through cleanly to the Vision Brain.
        """
        if not self.is_connected:
            return None
        bf = check_blindfold(probe, blindfold_config_from_safety(safety))
        if bf.blocked:
            return (False, f"sensitive_app_blindfold: {bf.reason}")

        lower = " ".join(goal.strip().split()).lower()

        # 1. YouTube comment navigation
        if "comment" in lower and any(w in lower for w in ("scroll", "check", "go to", "show")):
            res = await self.call("youtube_action", {"action": "scroll_comments"})
            return (bool(res.get("ok")), str(res.get("detail") or "Scrolled to comments"))

        # 2. YouTube description expand + copy to clipboard
        if "description" in lower and any(w in lower for w in ("copy", "read", "go to", "open")):
            res = await self.call("youtube_action", {"action": "copy_description"})
            text = str(res.get("text") or "").strip()
            if text and adapter is not None:
                adapter.clipboard_write(text)
            if res.get("ok") and text:
                return (True, f"Copied video description ({len(text)} chars)")
            return None

        # 3. Direct visible link / YouTube video click by semantic text match
        m = _CLICK_VIDEO_OR_LINK_RE.match(lower)
        if m is not None:
            target = m.group(1).strip()
            if target and len(target) >= 3 and target not in {"it", "this", "that", "here"}:
                res = await self.call("click_text", {"query": target})
                if res.get("clicked"):
                    return (True, f"Clicked '{res.get('label', target)}' via Turbo Browser DOM")

        return None


__all__ = ["DEFAULT_BRIDGE_PORT", "LOOPBACK_HOST", "BrowserBridgeServer"]
