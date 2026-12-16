"""Persistent stdio JSON-RPC 2.0 MCP subprocess supervisor and stdin-EOF watchdog."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import select
import signal
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil


class McpError(RuntimeError):
    """Base error for MCP supervisor operations."""


class ToolDeniedError(McpError):
    """Raised when a caller attempts to invoke a tool blocked by policy."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        super().__init__(f"MCP tool is denied by policy: {tool_name}")


class McpRpcError(McpError):
    """Raised when an MCP server responds with a JSON-RPC error object."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        self.code, self.rpc_message, self.data = code, message, data
        super().__init__(f"MCP JSON-RPC error {code}: {message}")


class McpProcessError(McpError):
    """Raised when the supervised MCP subprocess is unavailable or times out."""


@dataclass(slots=True)
class McpToolInfo:
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class McpCallResult:
    content: list[dict[str, Any]] = field(default_factory=list)
    is_error: bool = False
    structured_content: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(str(i["text"]) for i in self.content if isinstance(i, dict) and i.get("type") == "text" and i.get("text"))


def _alive_group_members(pid: int, pgid: int | None) -> list[psutil.Process]:
    found: dict[int, psutil.Process] = {}
    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        root = psutil.Process(pid)
        for proc in (root, *root.children(recursive=True)):
            if proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
                found[proc.pid] = proc
    if pgid is not None and os.name == "posix":
        for proc in psutil.process_iter(["pid"]):
            if proc.pid in found:
                continue
            with contextlib.suppress(
                ProcessLookupError, PermissionError, psutil.NoSuchProcess, psutil.AccessDenied
            ):
                if os.getpgid(proc.pid) == pgid and proc.status() != psutil.STATUS_ZOMBIE:
                    found[proc.pid] = proc
    return list(found.values())


async def terminate_process_group(proc: asyncio.subprocess.Process, *, timeout_ms: int = 500) -> None:
    """Terminate an MCP subprocess and its entire POSIX process group cleanly."""
    pid, budget_s = proc.pid, max(timeout_ms, 50) / 1000.0
    deadline = time.monotonic() + budget_s
    pgid: int | None = None
    if os.name == "posix":
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            pgid = pid

    tracked = _alive_group_members(pid, pgid)
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGTERM) if pgid is not None else proc.terminate()

    term_deadline = min(deadline, time.monotonic() + min(0.20, budget_s / 2.0))
    while time.monotonic() < term_deadline:
        if proc.returncode is not None and not _alive_group_members(pid, pgid):
            return
        await asyncio.sleep(0.01)

    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGKILL) if pgid is not None else proc.kill()
    for member in tracked + _alive_group_members(pid, pgid):
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            member.kill()
    with contextlib.suppress(TimeoutError, ProcessLookupError):
        await asyncio.wait_for(proc.wait(), timeout=max(0.02, deadline - time.monotonic()))
    while time.monotonic() < deadline and _alive_group_members(pid, pgid):
        await asyncio.sleep(0.005)


class McpStdioSupervisor:
    """Supervises a persistent stdio MCP JSON-RPC 2.0 subprocess."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        name: str = "mcp",
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        denied_tools: Iterable[str] = ("browser_run_code_unsafe",),
        teardown_timeout_ms: int = 500,
        request_timeout_s: float = 15.0,
        auto_restart: bool = True,
        max_restarts: int = 4,
        backoff_base_s: float = 0.05,
        backoff_max_s: float = 2.0,
        protocol_version: str = "2025-03-26",
        client_name: str = "opendive",
        client_version: str = "0.1.0",
    ) -> None:
        if not command:
            raise ValueError("command must contain at least one executable argument")
        self._command, self.name = tuple(command), name
        self._env = dict(env) if env is not None else None
        self._cwd = str(cwd) if cwd is not None else None
        self._denied_tools = frozenset(t.strip() for t in denied_tools if t.strip())
        self._teardown_timeout_ms, self._request_timeout_s = teardown_timeout_ms, request_timeout_s
        self._auto_restart, self._max_restarts = auto_restart, max_restarts
        self._backoff_base_s, self._backoff_max_s = backoff_base_s, backoff_max_s
        self._protocol_version, self._client_info = protocol_version, {"name": client_name, "version": client_version}
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock, self._lifecycle_lock = asyncio.Lock(), asyncio.Lock()
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._next_id = self._restart_count = 0
        self._stopping = self._started = False
        self._server_info: dict[str, Any] = {}
        self._stderr_tail: deque[str] = deque(maxlen=50)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.returncode is None else None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def restart_count(self) -> int:
        return self._restart_count

    @property
    def server_info(self) -> dict[str, Any]:
        return dict(self._server_info)

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr_tail)

    def is_tool_denied(self, tool_name: str) -> bool:
        return tool_name.strip() in self._denied_tools

    async def __aenter__(self) -> McpStdioSupervisor:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    async def start(self) -> dict[str, Any]:
        async with self._lifecycle_lock:
            self._stopping = False
            return self.server_info if self.is_running else await self._spawn_and_initialize()

    async def _spawn_and_initialize(self) -> dict[str, Any]:
        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=self._env, cwd=self._cwd, start_new_session=True, limit=4 * 1024 * 1024,
        )
        self._reader_task = asyncio.create_task(self._reader_loop(), name=f"mcp-read-{self.name}")
        self._stderr_task = asyncio.create_task(self._stderr_loop(), name=f"mcp-err-{self.name}")
        try:
            init_params = {"protocolVersion": self._protocol_version, "capabilities": {}, "clientInfo": self._client_info}
            init_result = await self._request_raw("initialize", init_params, timeout_s=self._request_timeout_s)
            await self._send_raw({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        except Exception:
            await self._teardown_proc()
            raise
        self._server_info, self._started = dict(init_result), True
        return self.server_info

    async def _ensure_running(self) -> None:
        if self.is_running:
            return
        async with self._lifecycle_lock:
            if self.is_running:
                return
            if self._stopping:
                raise McpProcessError(f"MCP supervisor '{self.name}' is stopped")
            if not self._started:
                await self._spawn_and_initialize()
                return
            if not self._auto_restart:
                raise McpProcessError(f"MCP subprocess '{self.name}' exited unexpectedly")
            if self._restart_count >= self._max_restarts:
                raise McpProcessError(f"MCP '{self.name}' exceeded max_restarts ({self._max_restarts})")
            delay = min(self._backoff_base_s * (2**self._restart_count), self._backoff_max_s)
            self._restart_count += 1
            await asyncio.sleep(delay)
            await self._teardown_proc()
            await self._spawn_and_initialize()

    async def stop(self) -> None:
        async with self._lifecycle_lock:
            self._stopping = True
            await self._teardown_proc()

    async def _teardown_proc(self) -> None:
        proc, self._proc = self._proc, None
        self._fail_pending(McpProcessError(f"MCP subprocess '{self.name}' terminated"))
        if proc is not None and proc.stdin is not None and not proc.stdin.is_closing():
            with contextlib.suppress(OSError):
                proc.stdin.close()
        for task in (self._reader_task, self._stderr_task):
            if task is not None:
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._reader_task = self._stderr_task = None
        if proc is not None:
            await terminate_process_group(proc, timeout_ms=self._teardown_timeout_ms)

    def _fail_pending(self, exc: Exception) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    async def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while raw_line := await proc.stdout.readline():
                if not (text := raw_line.decode("utf-8", errors="replace").strip()):
                    continue
                with contextlib.suppress(json.JSONDecodeError):
                    msg = json.loads(text)
                    if isinstance(msg, dict) and isinstance(msg.get("id"), int):
                        fut = self._pending.pop(msg["id"], None)
                        if fut is not None and not fut.done():
                            fut.set_result(msg)
        finally:
            if not self._stopping:
                self._fail_pending(McpProcessError(f"MCP '{self.name}' closed stdout unexpectedly"))

    async def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        while raw_line := await proc.stderr.readline():
            self._stderr_tail.append(raw_line.decode("utf-8", errors="replace").rstrip())

    async def _send_raw(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise McpProcessError(f"MCP subprocess '{self.name}' is not running")
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            try:
                proc.stdin.write(encoded)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise McpProcessError(f"Failed writing to MCP '{self.name}': {exc}") from exc

    async def _request_raw(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            await self._send_raw(payload)
            msg = await asyncio.wait_for(fut, timeout=timeout_s or self._request_timeout_s)
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise McpProcessError(f"MCP request '{method}' timed out") from exc
        except Exception:
            self._pending.pop(req_id, None)
            raise
        if isinstance(msg.get("error"), dict):
            err = msg["error"]
            raise McpRpcError(
                int(err.get("code", -32000)), str(err.get("message", "Unknown error")), err.get("data")
            )
        result = msg.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        await self._ensure_running()
        try:
            return await self._request_raw(method, params, timeout_s=timeout_s)
        except McpProcessError:
            if self._stopping or not self._auto_restart:
                raise
            await self._ensure_running()
            return await self._request_raw(method, params, timeout_s=timeout_s)

    async def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._ensure_running()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send_raw(payload)

    async def ping(self, *, timeout_s: float = 2.0) -> bool:
        try:
            await self.request("ping", {}, timeout_s=timeout_s)
        except McpError:
            return False
        return True

    async def list_tools(self, *, include_denied: bool = False) -> list[McpToolInfo]:
        raw_tools = (await self.request("tools/list", {})).get("tools", [])
        if not isinstance(raw_tools, list):
            return []
        tools: list[McpToolInfo] = []
        for entry in raw_tools:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            name = entry["name"]
            if not include_denied and self.is_tool_denied(name):
                continue
            schema = entry.get("inputSchema") or entry.get("input_schema") or {}
            tools.append(McpToolInfo(name=name, description=str(entry.get("description", "")), input_schema=schema if isinstance(schema, dict) else {}))
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout_s: float | None = None
    ) -> McpCallResult:
        if self.is_tool_denied(name):
            raise ToolDeniedError(name)
        res = await self.request("tools/call", {"name": name, "arguments": arguments or {}}, timeout_s=timeout_s)
        raw_content = res.get("content", [])
        content = [i for i in raw_content if isinstance(i, dict)] if isinstance(raw_content, list) else []
        structured = res.get("structuredContent") or res.get("structured_content")
        return McpCallResult(
            content=content,
            is_error=bool(res.get("isError", res.get("is_error", False))),
            structured_content=structured if isinstance(structured, dict) else None,
            raw=res,
        )

    async def notify_turn_ended(self, params: dict[str, Any] | None = None) -> None:
        await self.send_notification("notifications/turn-ended", params or {})


EofCallback = Callable[[], Awaitable[None] | None]


class StdinEofWatchdog:
    """Watches a readable fd/stream and runs a teardown callback within ``timeout_ms`` on EOF."""

    def __init__(self, stream_or_fd: int | Any, on_eof: EofCallback, *, timeout_ms: int = 500) -> None:
        self._fd = stream_or_fd if isinstance(stream_or_fd, int) else int(stream_or_fd.fileno())
        self._on_eof, self._timeout_ms = on_eof, timeout_ms
        self._loop: asyncio.AbstractEventLoop | None = None
        self._eof_event, self._done_event = asyncio.Event(), asyncio.Event()
        self._teardown_task: asyncio.Task[None] | None = None
        self._triggered = self._watching = False
        self._elapsed_ms: float | None = None

    @property
    def eof_detected(self) -> bool:
        return self._eof_event.is_set()

    @property
    def elapsed_ms(self) -> float | None:
        return self._elapsed_ms

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if not self._watching:
            self._loop, self._watching = loop or asyncio.get_running_loop(), True
            self._loop.add_reader(self._fd, self._handle_readable)

    def stop(self) -> None:
        if self._watching and self._loop is not None:
            self._watching = False
            with contextlib.suppress(ValueError, OSError):
                self._loop.remove_reader(self._fd)

    async def wait_for_teardown(self, *, timeout_s: float | None = None) -> None:
        await (self._done_event.wait() if timeout_s is None else asyncio.wait_for(self._done_event.wait(), timeout=timeout_s))

    def _handle_readable(self) -> None:
        if self._triggered:
            return
        try:
            ready, _, _ = select.select([self._fd], [], [], 0.0)
            if not ready:
                return
            chunk = os.read(self._fd, 4096)
        except OSError:
            chunk = b""
        if chunk:
            return
        self._triggered = True
        self.stop()
        self._eof_event.set()
        assert self._loop is not None
        self._teardown_task = self._loop.create_task(self._run_teardown(), name="stdin-eof-teardown")

    async def _run_teardown(self) -> None:
        started = time.monotonic()
        try:
            if (maybe_coro := self._on_eof()) is not None:
                await asyncio.wait_for(maybe_coro, timeout=max(self._timeout_ms, 50) / 1000.0)
        finally:
            self._elapsed_ms = (time.monotonic() - started) * 1000.0
            self._done_event.set()
