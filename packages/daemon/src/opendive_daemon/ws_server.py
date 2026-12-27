"""Authenticated loopback-only WebSocket server and stdin-EOF shutdown watchdog.

Security & lifecycle invariants:
- Strictly binds ONLY to ``127.0.0.1`` (non-loopback hosts raise ``ValueError``).
- Supports ``port=0`` for ephemeral tests and dynamic Tauri sidecar launch.
- Authenticates every client with a 256-bit random per-launch bearer token
  (``secrets.token_urlsafe(32)``), compared via ``hmac.compare_digest``, accepted
  via ``Authorization: Bearer <token>`` or ``?token=<token>``; closes unauthorized
  clients with code ``4401``.
- Validates every frame against ``WsEnvelope`` (``protocol_version="1.0"``, ``extra="forbid"``).
- Watches parent stdin EOF so parent death triggers clean shutdown in ``< 500 ms``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import logging
import os
import secrets
import selectors
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import websockets.asyncio.server as ws_server_mod
from pydantic import ValidationError
from websockets.exceptions import ConnectionClosed

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_protocol import events as ev
from opendive_protocol.config import OverlayConfig
from opendive_protocol.events import ClientEvent, ServerEvent, WsEnvelope

LOGGER = logging.getLogger(__name__)

LOOPBACK_HOST = "127.0.0.1"
WS_CLOSE_UNAUTHORIZED = 4401
WS_CLOSE_GOING_AWAY = 1001
DEFAULT_STDIN_POLL_S = 0.02

CLIENT_EVENT_TYPES: tuple[type[Any], ...] = (
    ev.TypedCommandEvent, ev.ConfirmDecisionEvent, ev.AbortRequestEvent, ev.HudFocusChangedEvent,
    ev.SetModeEvent, ev.VoiceTriggerEvent, ev.ResumeHoldEvent, ev.RevisePlanEvent,
    ev.UpdateRuntimeSettingsEvent, ev.MacroDecisionEvent, ev.SkillDecisionEvent,
    ev.BrowserStateTriggerEvent, ev.CircleAskEvent,
)

ClientEventCallback = Callable[[ClientEvent], Awaitable[None] | None]
ClientConnectCallback = Callable[[], Awaitable[Any] | Any]
InvalidFrameCallback = Callable[[str | bytes, Exception], None]
EofCallback = Callable[[], Awaitable[None] | None]


def generate_bearer_token() -> str:
    """Generate a fresh 256-bit URL-safe per-launch bearer token."""
    return secrets.token_urlsafe(32)


def extract_bearer_token(headers: Mapping[str, str] | None, request_path: str) -> str | None:
    """Extract bearer token from ``Authorization: Bearer <tok>`` or ``?token=<tok>``."""
    if headers is not None:
        auth_header = headers.get("Authorization") or headers.get("authorization")
        if auth_header:
            parts = auth_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
    if request_path:
        tokens = parse_qs(urlsplit(request_path).query, keep_blank_values=False).get("token")
        if tokens and tokens[0].strip():
            return tokens[0].strip()
    return None


def _dispatch_eof_callback(on_eof: EofCallback, loop: asyncio.AbstractEventLoop | None) -> None:
    if loop is not None and not loop.is_closed():
        if inspect.iscoroutinefunction(on_eof):
            asyncio.run_coroutine_threadsafe(on_eof(), loop)
            return

        def _run_on_loop() -> None:
            result = on_eof()
            if inspect.isawaitable(result):
                loop.create_task(cast(Any, result))

        loop.call_soon_threadsafe(_run_on_loop)
        return

    result = on_eof()
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()


class StdinEofWatcher:
    """Background daemon watcher invoking ``on_eof`` immediately on stdin EOF."""

    def __init__(
        self, on_eof: EofCallback, *, stream: Any = None,
        loop: asyncio.AbstractEventLoop | None = None, poll_interval_s: float = DEFAULT_STDIN_POLL_S,
    ) -> None:
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        self._on_eof = on_eof
        self._stream = sys.stdin if stream is None else stream
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
        self._loop = loop
        self._poll_interval_s = float(poll_interval_s)
        self._stop_event = threading.Event()
        self._eof_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="opendive-stdin-eof-watcher", daemon=True
        )

    def start(self) -> StdinEofWatcher:
        if not self._thread.is_alive():
            self._thread.start()
        return self

    def stop(self, timeout_s: float = 0.5) -> None:
        """Stop monitoring without triggering ``on_eof``."""
        self._stop_event.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout_s)

    @property
    def eof_detected(self) -> bool:
        return self._eof_event.is_set()

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _trigger_eof(self) -> None:
        self._eof_event.set()
        if self._stop_event.is_set():
            return
        try:
            _dispatch_eof_callback(self._on_eof, self._loop)
        except Exception:  # pragma: no cover - defensive logging
            LOGGER.exception("Unhandled error in stdin EOF callback")

    def _try_fileno(self) -> int | None:
        if os.name != "posix":
            return None
        fileno_fn = getattr(self._stream, "fileno", None)
        if not callable(fileno_fn):
            return None
        try:
            raw_fd = fileno_fn()
        except (OSError, ValueError, TypeError):
            return None
        if isinstance(raw_fd, int) and not isinstance(raw_fd, bool) and raw_fd >= 0:
            return raw_fd
        return None

    def _run(self) -> None:
        fd = self._try_fileno()
        if fd is not None:
            self._watch_posix_fd(fd)
        else:
            self._watch_stream_fallback()

    def _watch_posix_fd(self, fd: int) -> None:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(fd, selectors.EVENT_READ)
                while not self._stop_event.is_set():
                    if not selector.select(timeout=self._poll_interval_s):
                        continue
                    try:
                        chunk = os.read(fd, 256)
                    except OSError:
                        self._trigger_eof()
                        return
                    if not chunk:
                        self._trigger_eof()
                        return
        except (OSError, ValueError):
            self._trigger_eof()

    def _watch_stream_fallback(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._stream.read(1)
            except (OSError, ValueError):
                self._trigger_eof()
                return
            if not chunk:
                self._trigger_eof()
                return


def start_stdin_eof_watcher(
    on_eof: EofCallback, *, stream: Any = None,
    loop: asyncio.AbstractEventLoop | None = None, poll_interval_s: float = DEFAULT_STDIN_POLL_S,
) -> StdinEofWatcher:
    """Start a daemon watcher that invokes ``on_eof`` in ``< 500 ms`` upon stdin EOF."""
    return StdinEofWatcher(on_eof, stream=stream, loop=loop, poll_interval_s=poll_interval_s).start()


class LoopbackWsServer:
    """Authenticated ``127.0.0.1``-only WebSocket server speaking strict ``WsEnvelope`` v1.0."""

    def __init__(
        self, *, host: str = LOOPBACK_HOST, port: int = 0, token: str | None = None,
        on_client_event: ClientEventCallback | None = None,
        on_invalid_frame: InvalidFrameCallback | None = None,
        on_client_connect: ClientConnectCallback | None = None,
        keyframe_watcher: Any | None = None,
        learning_runtime: Any | None = None,
        keyframe_ring: Any | None = None,
    ) -> None:
        if host != LOOPBACK_HOST:
            raise ValueError(f"LoopbackWsServer strictly binds only to {LOOPBACK_HOST!r}; got {host!r}")
        if not (0 <= port <= 65535):
            raise ValueError(f"port must be in 0..65535; got {port}")
        if token is not None and not token.strip():
            raise ValueError("bearer token must not be empty")

        self._host, self._requested_port, self._bound_port = host, int(port), None
        self._token = token if token is not None else generate_bearer_token()
        self._on_client_event, self._on_invalid_frame, self._on_client_connect = on_client_event, on_invalid_frame, on_client_connect
        self._keyframe_watcher, self._learning_runtime, self._keyframe_ring = keyframe_watcher, learning_runtime, keyframe_ring
        self._server: ws_server_mod.Server | None = None
        self._clients: set[ws_server_mod.ServerConnection] = set()
        self._stdin_watcher: StdinEofWatcher | None = None
        self._seq, self._malformed_count = 0, 0

    @classmethod
    def from_config(
        cls, overlay: OverlayConfig, *, token: str | None = None,
        on_client_event: ClientEventCallback | None = None,
    ) -> LoopbackWsServer:
        """Construct a server from ``OverlayConfig``."""
        return cls(host=overlay.ws_host, port=overlay.ws_port, token=token, on_client_event=on_client_event)

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._bound_port if self._bound_port is not None else self._requested_port

    @property
    def token(self) -> str:
        return self._token

    @property
    def url(self) -> str:
        return f"ws://{self._host}:{self.port}"

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def malformed_count(self) -> int:
        return self._malformed_count

    def verify_token(self, candidate: str | None) -> bool:
        """Verify a candidate bearer token in constant time."""
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self._token.encode("utf-8"))

    def handover_info(self) -> dict[str, Any]:
        """Return structured connection metadata for sidecar bootstrap."""
        return {
            "host": self._host,
            "port": self.port,
            "token": self._token,
            "protocol_version": "1.0",
        }

    def build_envelope(self, event: ServerEvent) -> WsEnvelope:
        """Wrap a ``ServerEvent`` in a monotonic, strictly validated ``WsEnvelope``."""
        self._seq += 1
        return WsEnvelope(
            protocol_version="1.0",
            seq=self._seq,
            timestamp_ms=int(time.time() * 1000),
            event=event,
        )

    async def start(
        self, *, watch_stdin: bool = False, stdin_stream: Any = None,
        on_stdin_eof: EofCallback | None = None,
    ) -> int:
        """Bind to ``127.0.0.1`` and begin accepting authenticated WebSocket connections."""
        if self._server is not None:
            return self.port
        server = await ws_server_mod.serve(
            self._handle_connection, self._host, self._requested_port, max_size=1024 * 1024
        )
        self._server = server
        self._bound_port = (
            int(server.sockets[0].getsockname()[1]) if server.sockets else self._requested_port
        )
        if watch_stdin:
            self.attach_stdin_watcher(stream=stdin_stream, on_eof=on_stdin_eof)
        return self.port

    def attach_stdin_watcher(
        self, *, stream: Any = None, on_eof: EofCallback | None = None,
        poll_interval_s: float = DEFAULT_STDIN_POLL_S,
    ) -> StdinEofWatcher:
        """Attach a stdin-EOF watchdog that stops this server in ``< 500 ms``."""
        if self._stdin_watcher is not None:
            self._stdin_watcher.stop()

        async def _shutdown_on_eof() -> None:
            if on_eof is not None:
                res = on_eof()
                if inspect.isawaitable(res):
                    await res
            await self.stop()

        self._stdin_watcher = start_stdin_eof_watcher(
            _shutdown_on_eof,
            stream=stream,
            loop=asyncio.get_running_loop(),
            poll_interval_s=poll_interval_s,
        )
        return self._stdin_watcher

    async def stop(self) -> None:
        """Close all client connections, stop listening, and clean up the stdin watcher."""
        watcher = self._stdin_watcher
        self._stdin_watcher = None
        if watcher is not None:
            watcher.stop()
        clients = list(self._clients)
        self._clients.clear()
        if clients:
            await asyncio.gather(
                *(self._close_client_quietly(ws) for ws in clients), return_exceptions=True
            )
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            await server.wait_closed()

    async def __aenter__(self) -> LoopbackWsServer:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    async def broadcast(self, event: ServerEvent) -> WsEnvelope:
        """Broadcast a validated ``ServerEvent`` wrapped in ``WsEnvelope`` to all clients."""
        envelope = self.build_envelope(event)
        payload = envelope.model_dump_json()
        clients = list(self._clients)
        if clients:
            await asyncio.gather(*(self._send_safe(ws, payload) for ws in clients))
        return envelope

    async def _close_client_quietly(self, ws: ws_server_mod.ServerConnection) -> None:
        with contextlib.suppress(ConnectionClosed, OSError):
            await ws.close(code=WS_CLOSE_GOING_AWAY, reason="Server shutting down")

    async def _send_safe(self, ws: ws_server_mod.ServerConnection, payload: str) -> None:
        try:
            await ws.send(payload)
        except (ConnectionClosed, OSError):
            self._clients.discard(ws)

    def _record_malformed(self, raw: str | bytes, exc: Exception) -> None:
        self._malformed_count += 1
        LOGGER.warning("Rejected invalid WebSocket frame: %s", exc)
        if self._on_invalid_frame is not None:
            self._on_invalid_frame(raw, exc)

    async def _handle_connection(self, websocket: ws_server_mod.ServerConnection) -> None:
        req = websocket.request
        token = extract_bearer_token(req.headers if req else None, req.path if req else "")
        if not self.verify_token(token):
            await websocket.close(code=WS_CLOSE_UNAUTHORIZED, reason="Unauthorized")
            return
        self._clients.add(websocket)
        if self._on_client_connect is not None:
            try:
                connected_res = self._on_client_connect()
                if inspect.isawaitable(connected_res):
                    await connected_res
            except Exception:
                LOGGER.exception("Unhandled error in on_client_connect callback")
        try:
            async for raw_message in websocket:
                if not isinstance(raw_message, str):
                    self._record_malformed(raw_message, ValueError("Binary frames are not allowed"))
                    continue
                try:
                    envelope = WsEnvelope.model_validate_json(raw_message)
                except (ValidationError, ValueError) as exc:
                    self._record_malformed(raw_message, exc)
                    continue
                if not isinstance(envelope.event, CLIENT_EVENT_TYPES):
                    self._record_malformed(
                        raw_message,
                        ValueError(f"Unexpected non-client event type: {envelope.event.type}"),
                    )
                    continue
                if self._on_client_event is not None:
                    try:
                        outcome = self._on_client_event(cast(ClientEvent, envelope.event))
                        if inspect.isawaitable(outcome):
                            await outcome
                    except Exception:
                        LOGGER.exception("Unhandled error in on_client_event callback")
                if self._keyframe_watcher is not None or self._learning_runtime is not None or self._keyframe_ring is not None:
                    emitted: list[Any] = []
                    try:
                        _v36.handle_client_v36_event(
                            envelope.event, keyframe_watcher=self._keyframe_watcher,
                            learning_runtime=self._learning_runtime, keyframe_ring=self._keyframe_ring, emit=emitted.append,
                        )
                    except Exception:
                        LOGGER.exception("Unhandled error in v3.6 client event handler")
                    for out_ev in emitted:
                        await self.broadcast(out_ev)
        except ConnectionClosed:
            pass
        finally:
            self._clients.discard(websocket)
