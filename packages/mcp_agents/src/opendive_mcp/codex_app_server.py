"""Persistent ``codex app-server`` JSON-RPC 2.0 client (Windows 11 + macOS + Linux).

Adapted from Freefall's MIT-licensed ``providers/chatgpt.py`` and extended for
first-class Windows 11 support:
- Keeps ONE warm ``codex app-server --listen stdio://`` child process across turns,
  eliminating the 3-6 s per-step ``codex exec`` Node CLI boot overhead.
- Sends screenshots inline as ``data:image/jpeg;base64,...`` data URLs (zero temp
  files written to disk).
- Runs Codex strictly locked down: read-only sandbox, ephemeral threads, shell and
  autonomous tools disabled, trimmed environment (never leaks API keys), and
  ``CREATE_NO_WINDOW`` on Windows.
- Supports ``warm_start()`` while the user is still speaking so the first turn hits
  an already-initialized session.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import sys
import tempfile
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

_ENV_KEEP: frozenset[str] = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "LANG",
        "TERM",
        "CODEX_HOME",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
    }
)

_DISABLE_FEATURES: tuple[str, ...] = (
    "shell_tool", "unified_exec", "apps", "plugins", "browser_use",
    "computer_use", "image_generation", "multi_agent", "web_search_request", "standalone_web_search",
)

_APPROVAL_METHODS: frozenset[str] = frozenset({
    "execCommandApproval", "applyPatchApproval",
    "item/commandExecution/requestApproval", "item/fileChange/requestApproval",
})

TOOL_NAME = "opendive_actions"
TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "name": TOOL_NAME,
    "description": (
        "Return the next OpenDive desktop action JSON object (or batch of actions). "
        "OpenDive validates every action through its deterministic safety gate before executing."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "actions_json": {
                "type": "string",
                "description": "JSON object (single action) or JSON array of action objects.",
            }
        },
        "required": ["actions_json"],
        "additionalProperties": False,
    },
}


class CodexAppServerError(RuntimeError):
    """Raised when persistent ``codex app-server`` fails to start or complete a turn."""


def _trimmed_env() -> dict[str, str]:
    """Preserve OS runtime essentials and Codex login state without leaking third-party API keys."""
    out: dict[str, str] = {}
    for k, v in os.environ.items():
        if k.upper() in _ENV_KEEP or k in _ENV_KEEP:
            out[k] = v
    return out


def codex_reasoning_effort_for(model: str) -> str:
    """Return lowest supported reasoning effort (``low`` for GPT-6.3 Astra, ``none`` for Terra)."""
    return "low" if "astra" in model.strip().lower() else "none"


def build_app_server_argv(codex_bin: str) -> list[str]:
    """Build locked-down ``codex app-server --listen stdio://`` argv."""
    argv = [codex_bin]
    for feat in _DISABLE_FEATURES:
        argv.extend(["--disable", feat])
    argv.extend(["app-server", "--listen", "stdio://"])
    return argv


class CodexAppServerClient:
    """Persistent JSON-RPC 2.0 client over stdio for ``codex app-server``."""

    def __init__(self, codex_bin: str) -> None:
        self.codex_bin = codex_bin
        self._proc: asyncio.subprocess.Process | None = None
        self._empty_cwd: str | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._threads: dict[str, asyncio.Queue[dict[str, Any] | None]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=12)
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self.closed = True

    @property
    def is_ready(self) -> bool:
        return (
            not self.closed
            and self._proc is not None
            and self._proc.returncode is None
        )

    async def start(self, *, timeout_s: float = 20.0) -> None:
        """Spawn and initialize the persistent ``codex app-server`` if not already warm."""
        async with self._start_lock:
            if self.is_ready:
                return
            await self.close()
            self._empty_cwd = tempfile.mkdtemp(prefix="opendive-codex-cwd-")
            argv = build_app_server_argv(self.codex_bin)
            kwargs: dict[str, Any] = {
                "cwd": self._empty_cwd,
                "env": _trimmed_env(),
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "limit": 32 * 1024 * 1024,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = _CREATE_NO_WINDOW
            else:
                kwargs["start_new_session"] = True
            try:
                self._proc = await asyncio.create_subprocess_exec(*argv, **kwargs)
            except OSError as exc:
                raise CodexAppServerError(f"Could not start codex app-server: {exc}") from exc

            self.closed = False
            self._reader_task = asyncio.create_task(self._read_loop())
            self._stderr_task = asyncio.create_task(self._drain_stderr())

            try:
                await self.request(
                    "initialize",
                    {
                        "clientInfo": {"name": "opendive", "title": "OpenDive", "version": "0.2.0"},
                        "capabilities": {"experimentalApi": True},
                    },
                    timeout_s=timeout_s,
                )
                await self._send({"method": "initialized"})
            except Exception as exc:
                await self.close()
                raise CodexAppServerError(
                    f"codex app-server initialize failed ({exc}): {self.stderr_summary()}"
                ) from exc

    async def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while line := await self._proc.stderr.readline():
            self._stderr_tail.append(line.decode("utf-8", "replace").rstrip())

    def stderr_summary(self) -> str:
        return " | ".join(list(self._stderr_tail)[-4:])[-320:]

    async def _send(self, payload: dict[str, Any]) -> None:
        async with self._write_lock:
            if self._proc is None or self._proc.stdin is None or self._proc.stdin.is_closing():
                raise CodexAppServerError("codex app-server stdin is closed")
            raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            self._proc.stdin.write(raw)
            try:
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise CodexAppServerError("codex app-server closed stdin") from exc

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                try:
                    line = await self._proc.stdout.readline()
                except (ValueError, asyncio.LimitOverrunError):
                    continue
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "method" in msg:
                    params = msg.get("params")
                    tid = params.get("threadId") if isinstance(params, dict) else None
                    q = self._threads.get(tid) if isinstance(tid, str) else None
                    if q is not None:
                        q.put_nowait(msg)
                    elif "id" in msg:
                        await self._reply(msg, error={"code": -32601, "message": "unsupported"})
                elif "id" in msg:
                    fut = self._pending.pop(int(msg["id"]), None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        finally:
            self.closed = True
            err = CodexAppServerError(f"codex app-server stopped: {self.stderr_summary()}")
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(err)
            self._pending.clear()
            for q in self._threads.values():
                q.put_nowait(None)

    async def _reply(
        self, req: dict[str, Any], *, result: Any = None, error: dict[str, Any] | None = None
    ) -> None:
        body: dict[str, Any] = {"id": req["id"]}
        if error is not None:
            body["error"] = error
        else:
            body["result"] = result
        with contextlib.suppress(CodexAppServerError):
            await self._send(body)

    async def request(self, method: str, params: dict[str, Any], *, timeout_s: float = 30.0) -> Any:
        if self.closed:
            raise CodexAppServerError("codex app-server is not running")
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self._send({"method": method, "id": rid, "params": params})
        try:
            async with asyncio.timeout(timeout_s):
                msg = await fut
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            raise CodexAppServerError(f"codex app-server timed out on {method}") from exc
        if "error" in msg:
            err = msg["error"] if isinstance(msg["error"], dict) else {}
            raise CodexAppServerError(f"codex {method} error: {str(err.get('message', err))[:200]}")
        return msg.get("result")

    async def run_visual_turn(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        timeout_s: float = 30.0,
        extra_input_items: Sequence[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        use_action_tool: bool = True,
    ) -> str:
        """Execute one ephemeral turn with an optional inline base64 data-URL screenshot."""
        await self.start(timeout_s=min(20.0, timeout_s))
        turn_inputs: list[dict[str, Any]] = list(extra_input_items or ())
        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            turn_inputs.append({"type": "image", "url": f"data:{image_mime};base64,{b64}"})
        turn_inputs.append({"type": "text", "text": user_prompt, "text_elements": []})

        dev_instructions = (
            f"{system_prompt}\n\n"
            f"Call `{TOOL_NAME}` once with your JSON response in `actions_json`, "
            "or reply directly with the JSON object. Never run shell or file tools."
            if use_action_tool
            else f"{system_prompt}\n\nReply directly with the JSON object only. Never run shell or file tools."
        )
        thread_params: dict[str, Any] = {
            "model": model,
            "ephemeral": True,
            "sandbox": "read-only",
            "approvalPolicy": "never",
            "developerInstructions": dev_instructions,
        }
        if use_action_tool:
            thread_params["dynamicTools"] = [TOOL_SPEC]
        thread_res = await self.request("thread/start", thread_params, timeout_s=timeout_s)
        thread_obj = thread_res.get("thread") if isinstance(thread_res, dict) else None
        tid = str((thread_obj or {}).get("id") or (thread_res or {}).get("threadId") or "")
        if not tid:
            raise CodexAppServerError("codex thread/start returned no thread id")

        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._threads[tid] = q
        collected_text: list[str] = []
        completed_text = ""
        tool_json: str | None = None
        try:
            await self.request(
                "turn/start",
                {
                    "threadId": tid,
                    "reasoningEffort": reasoning_effort or codex_reasoning_effort_for(model),
                    "input": turn_inputs,
                },
                timeout_s=timeout_s,
            )
            try:
                async with asyncio.timeout(timeout_s):
                    while True:
                        msg = await q.get()
                        if msg is None:
                            break
                        method = str(msg.get("method", ""))
                        raw_params = msg.get("params")
                        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
                        if method in _APPROVAL_METHODS and "id" in msg:
                            await self._reply(msg, result={"decision": "decline"})
                            continue
                        if method == "item/tool/call" and "id" in msg:
                            name = str(params.get("tool") or params.get("name") or "")
                            args = params.get("arguments") or {}
                            if isinstance(args, str):
                                with contextlib.suppress(ValueError):
                                    args = json.loads(args)
                            if name == TOOL_NAME and isinstance(args, dict):
                                tool_json = str(args.get("actions_json") or "").strip()
                                await self._reply(msg, result={"success": True, "contentItems": [{"type": "inputText", "text": "ok"}]})
                                if tool_json:
                                    break
                            else:
                                await self._reply(msg, result={"success": False, "contentItems": [{"type": "inputText", "text": "denied"}]})
                            continue
                        if method in {"item/agentMessage/delta", "agentMessage/delta"}:
                            delta = params.get("delta")
                            if isinstance(delta, str):
                                collected_text.append(delta)
                        elif method == "item/completed":
                            item = params.get("item")
                            if isinstance(item, dict) and item.get("type") == "agentMessage":
                                txt = item.get("text")
                                if isinstance(txt, str) and txt.strip():
                                    completed_text = txt.strip()
                        elif method == "turn/completed":
                            break
            except TimeoutError as exc:
                raise CodexAppServerError(f"codex visual turn timed out after {timeout_s:.1f}s") from exc
        finally:
            self._threads.pop(tid, None)

        if tool_json:
            return tool_json
        return completed_text or "".join(collected_text).strip()

    async def close(self) -> None:
        self.closed = True
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(OSError):
                if proc.stdin and not proc.stdin.is_closing():
                    proc.stdin.close()
            try:
                async with asyncio.timeout(1.5):
                    await proc.wait()
            except (TimeoutError, ProcessLookupError, OSError):
                with contextlib.suppress(ProcessLookupError, OSError):
                    if sys.platform == "win32":
                        proc.kill()
                    else:
                        import signal

                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    await proc.wait()
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        self._reader_task = None
        self._stderr_task = None
        if self._empty_cwd:
            with contextlib.suppress(OSError):
                Path(self._empty_cwd).rmdir()
            self._empty_cwd = None


_SHARED_CLIENTS: dict[tuple[int, str], CodexAppServerClient] = {}


def get_shared_codex_client(codex_bin: str) -> CodexAppServerClient:
    """Return a per-event-loop persistent ``CodexAppServerClient``."""
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, codex_bin)
    client = _SHARED_CLIENTS.get(key)
    if client is None:
        client = CodexAppServerClient(codex_bin)
        _SHARED_CLIENTS[key] = client
    return client


async def warm_start_codex_client(codex_bin: str) -> bool:
    """Pre-warm ``codex app-server`` in the background while the user is speaking."""
    try:
        client = get_shared_codex_client(codex_bin)
        await client.start(timeout_s=15.0)
        return client.is_ready
    except Exception:
        return False


async def close_all_codex_clients() -> None:
    """Shut down all warm ``codex app-server`` child processes cleanly."""
    for key, client in list(_SHARED_CLIENTS.items()):
        _SHARED_CLIENTS.pop(key, None)
        with contextlib.suppress(Exception):
            await client.close()


__all__ = [
    "TOOL_NAME", "TOOL_SPEC", "CodexAppServerClient", "CodexAppServerError",
    "build_app_server_argv", "close_all_codex_clients", "get_shared_codex_client", "warm_start_codex_client",
]
