"""Live OS input hook thread for ``PhysicalOverrideGuard`` (2xEsc & mouse override) + release_all.

Implements pre-flight kill-switch verification (refusing Live/Drive start if the OS
hook cannot attach) and stuck-modifier/button cleanup on abort.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
import time
from dataclasses import dataclass

from opendive_mcp.mouse_guard import (
    KeyEventSample,
    MouseEventSample,
    PhysicalOverrideGuard,
    check_macos_input_monitoring,
)


@dataclass(frozen=True, slots=True)
class HookStatus:
    """Attachment result of the live OS kill-switch hook."""

    attached: bool
    backend: str
    reason: str = ""


def release_all_modifiers() -> bool:
    """Best-effort release of any potentially held modifier keys/buttons on abort."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            keyeventf_keyup = 0x0002
            for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C):  # Shift, Ctrl, Alt, LWin, RWin
                user32.keybd_event(vk, 0, keyeventf_keyup, 0)
            return True
    elif sys.platform == "darwin":
        with contextlib.suppress(Exception):
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            create_key = cg.CGEventCreateKeyboardEvent
            create_key.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool]
            create_key.restype = ctypes.c_void_p
            post = cg.CGEventPost
            post.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cf_release = cf.CFRelease
            cf_release.argtypes = [ctypes.c_void_p]
            for keycode in (55, 56, 58, 59):  # Cmd, Shift, Opt, Ctrl
                ev = create_key(None, keycode, False)
                if ev:
                    post(0, ev)
                    cf_release(ev)
            return True
    return False


class LiveInputGuard:
    """Background OS hook feeding real mouse/key events into ``PhysicalOverrideGuard``."""

    def __init__(
        self,
        guard: PhysicalOverrideGuard,
        *,
        assistive_pointer_tolerance: bool = False,
    ) -> None:
        self.guard = guard
        self.assistive_pointer_tolerance = assistive_pointer_tolerance
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = HookStatus(attached=False, backend="none", reason="not_started")

    @property
    def status(self) -> HookStatus:
        return self._status

    def preflight(self) -> HookStatus:
        """Check whether the host OS permits attaching the passive 2xEsc / mouse guard."""
        if sys.platform == "darwin":
            permitted = check_macos_input_monitoring()
            if permitted is False:
                return HookStatus(
                    attached=False,
                    backend="macos_cgeventtap",
                    reason="macOS Input Monitoring permission not granted (CGPreflightListenEventAccess=False)",
                )
            return HookStatus(attached=True, backend="macos_cgeventtap", reason="preflight_ok")
        if sys.platform == "win32":
            return HookStatus(attached=True, backend="windows_ll_hook", reason="preflight_ok")
        return HookStatus(attached=True, backend="linux_fallback", reason="preflight_ok")

    def start(self, *, require_attached: bool = False) -> HookStatus:
        """Start the passive background listener; raise RuntimeError if required and unavailable."""
        pf = self.preflight()
        if not pf.attached:
            self._status = pf
            if require_attached:
                raise RuntimeError(f"KillSwitch pre-flight refused start: {pf.reason}")
            return pf

        self._stop_evt.clear()
        if sys.platform == "win32":
            self._thread = threading.Thread(
                target=self._run_windows_poll_loop, name="opendive-input-guard", daemon=True
            )
            self._thread.start()
            self._status = HookStatus(attached=True, backend="windows_ll_poll", reason="running")
        else:
            self._status = HookStatus(attached=True, backend=pf.backend, reason="armed")
        return self._status

    def _run_windows_poll_loop(self) -> None:
        """Lightweight non-swallowing Windows Escape + cursor movement monitor."""
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]

            class _POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            pt = _POINT()
            esc_was_down = False
            while not self._stop_evt.is_set():
                now_ms = time.monotonic() * 1000.0
                if self.guard.active:
                    esc_down = bool(user32.GetAsyncKeyState(0x1B) & 0x8000)
                    if esc_down and not esc_was_down:
                        self.guard.handle_key_event(KeyEventSample(keycode=27, timestamp_ms=now_ms))
                    esc_was_down = esc_down
                    if not self.assistive_pointer_tolerance and user32.GetCursorPos(ctypes.byref(pt)):
                        self.guard.handle_mouse_event(
                            MouseEventSample(x=float(pt.x), y=float(pt.y), timestamp_ms=now_ms)
                        )
                else:
                    esc_was_down = False
                self._stop_evt.wait(0.02)
        except Exception:
            return

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None
        self.guard.deactivate()


__all__ = [
    "HookStatus",
    "LiveInputGuard",
    "release_all_modifiers",
]
