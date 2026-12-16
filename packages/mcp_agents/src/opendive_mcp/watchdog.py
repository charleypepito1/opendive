"""Cross-platform process-tree teardown and stdin-EOF watchdog for MCP supervisors."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import select
import signal
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Literal

import psutil

EofCallback = Callable[[], Awaitable[None] | None]


def _is_live_process(proc: psutil.Process) -> bool:
    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    return False


def _alive_group_members(pid: int, pgid: int | None) -> list[psutil.Process]:
    found: dict[int, psutil.Process] = {}
    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        root = psutil.Process(pid)
        for proc in (root, *root.children(recursive=True)):
            if _is_live_process(proc):
                found[proc.pid] = proc
    if pgid is not None and sys.platform != "win32":
        for proc in psutil.process_iter(["pid"]):
            if proc.pid in found:
                continue
            with contextlib.suppress(
                ProcessLookupError, PermissionError, psutil.NoSuchProcess, psutil.AccessDenied
            ):
                if os.getpgid(proc.pid) == pgid and proc.status() != psutil.STATUS_ZOMBIE:
                    found[proc.pid] = proc
    return list(found.values())


def _still_alive(
    tracked: Iterable[psutil.Process], pid: int, pgid: int | None
) -> list[psutil.Process]:
    alive: dict[int, psutil.Process] = {}
    for proc in (*tracked, *_alive_group_members(pid, pgid)):
        if proc.pid not in alive and _is_live_process(proc):
            alive[proc.pid] = proc
    return list(alive.values())


async def _finalize_subprocess_transport(proc: asyncio.subprocess.Process, deadline: float) -> None:
    with contextlib.suppress(TimeoutError, ProcessLookupError, OSError):
        await asyncio.wait_for(proc.wait(), timeout=max(0.02, deadline - time.monotonic()))
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        with contextlib.suppress(Exception):
            transport.close()
    await asyncio.sleep(0)


async def terminate_process_group(proc: asyncio.subprocess.Process, *, timeout_ms: int = 500) -> None:
    """Terminate an MCP subprocess and its entire process group/tree cleanly."""
    pid, budget_s = proc.pid, max(timeout_ms, 50) / 1000.0
    deadline = time.monotonic() + budget_s
    pgid: int | None = None
    if sys.platform != "win32":
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            pgid = pid

    tracked = _alive_group_members(pid, pgid)
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        if pgid is not None and sys.platform != "win32":
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
            for member in tracked:
                if member.pid != pid:
                    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                        member.terminate()

    term_deadline = min(deadline, time.monotonic() + min(0.20, budget_s / 2.0))
    while time.monotonic() < term_deadline:
        if proc.returncode is not None and not _still_alive(tracked, pid, pgid):
            await _finalize_subprocess_transport(proc, deadline)
            return
        await asyncio.sleep(0.01)

    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        if pgid is not None and sys.platform != "win32":
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    for member in _still_alive(tracked, pid, pgid):
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            member.kill()
    await _finalize_subprocess_transport(proc, deadline)
    while time.monotonic() < deadline and _still_alive(tracked, pid, pgid):
        await asyncio.sleep(0.005)


def _poll_fd_nonblocking(fd: int) -> Literal["data", "eof", "wait"]:
    """Poll a readable file descriptor without blocking ``os.close`` on Windows or POSIX."""
    if sys.platform == "win32":
        import msvcrt

        try:
            handle = msvcrt.get_osfhandle(fd)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            get_file_type = kernel32.GetFileType
            get_file_type.argtypes = [ctypes.c_void_p]
            get_file_type.restype = ctypes.c_uint32
            if get_file_type(ctypes.c_void_p(handle)) == 3:  # FILE_TYPE_PIPE
                peek_named_pipe = kernel32.PeekNamedPipe
                peek_named_pipe.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                peek_named_pipe.restype = ctypes.c_int
                avail = ctypes.c_uint32(0)
                ok = peek_named_pipe(
                    ctypes.c_void_p(handle), None, 0, None, ctypes.byref(avail), None
                )
                if ok == 0:
                    return "eof"
                if avail.value == 0:
                    return "wait"
                chunk = os.read(fd, min(int(avail.value), 4096))
                return "data" if chunk else "eof"
            chunk = os.read(fd, 4096)
            return "data" if chunk else "eof"
        except (OSError, ValueError):
            return "eof"

    try:
        ready, _, _ = select.select([fd], [], [], 0.01)
        if not ready:
            return "wait"
        chunk = os.read(fd, 4096)
    except (OSError, ValueError):
        return "eof"
    return "data" if chunk else "eof"


class StdinEofWatchdog:
    """Watches a readable fd/stream and runs a teardown callback within ``timeout_ms`` on EOF."""

    def __init__(self, stream_or_fd: int | Any, on_eof: EofCallback, *, timeout_ms: int = 500) -> None:
        self._fd = stream_or_fd if isinstance(stream_or_fd, int) else int(stream_or_fd.fileno())
        self._on_eof, self._timeout_ms = on_eof, timeout_ms
        self._loop: asyncio.AbstractEventLoop | None = None
        self._eof_event, self._done_event = asyncio.Event(), asyncio.Event()
        self._teardown_task: asyncio.Task[None] | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._using_reader = False
        self._triggered = self._watching = False
        self._elapsed_ms: float | None = None

    @property
    def eof_detected(self) -> bool:
        return self._eof_event.is_set()

    @property
    def elapsed_ms(self) -> float | None:
        return self._elapsed_ms

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if self._watching:
            return
        self._loop = loop or asyncio.get_running_loop()
        self._watching = True
        self._stop_event.clear()
        if sys.platform != "win32":
            try:
                self._loop.add_reader(self._fd, self._handle_readable)
                self._using_reader = True
                return
            except NotImplementedError:
                pass
        self._using_reader = False
        self._thread = threading.Thread(
            target=self._watch_threaded, name="mcp-stdin-eof-watchdog", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if not self._watching:
            return
        self._watching = False
        self._stop_event.set()
        if self._using_reader and self._loop is not None:
            self._using_reader = False
            with contextlib.suppress(ValueError, OSError, NotImplementedError):
                self._loop.remove_reader(self._fd)
        thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=0.1)

    async def wait_for_teardown(self, *, timeout_s: float | None = None) -> None:
        await (
            self._done_event.wait()
            if timeout_s is None
            else asyncio.wait_for(self._done_event.wait(), timeout=timeout_s)
        )

    def _watch_threaded(self) -> None:
        while self._watching and not self._stop_event.is_set() and not self._triggered:
            state = _poll_fd_nonblocking(self._fd)
            if state == "eof":
                loop = self._loop
                if (
                    self._watching
                    and not self._stop_event.is_set()
                    and loop is not None
                    and not loop.is_closed()
                ):
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(self._trigger_eof)
                return
            if state == "wait":
                self._stop_event.wait(0.005)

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
        self._trigger_eof()

    def _trigger_eof(self) -> None:
        if self._triggered:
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
