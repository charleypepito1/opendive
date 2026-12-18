"""Live OS input hook thread for ``PhysicalOverrideGuard`` (2xEsc & mouse override) + release_all.

Implements pre-flight kill-switch verification (refusing Live/Drive start if the OS
hook cannot attach) and stuck-modifier/button cleanup on abort.

On Windows, installs passive listen-only ``WH_MOUSE_LL`` + ``WH_KEYBOARD_LL`` hooks on a
dedicated Win32 message-loop thread so synthetic/injected pointer events (``LLMHF_INJECTED``,
``LLMHF_LOWER_IL_INJECTED``, or ``OPENDIVE_SYNTHETIC_EVENT_TAG``) re-anchor the guard instead
of falsely triggering ``mouse_override``.
"""

from __future__ import annotations

import contextlib
import ctypes
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from opendive_mcp.mouse_guard import (
    OPENDIVE_SYNTHETIC_EVENT_TAG,
    KeyEventSample,
    MouseEventSample,
    PhysicalOverrideGuard,
    check_macos_input_monitoring,
    is_windows_injected_key_flags,
    is_windows_injected_mouse_flags,
)

WH_KEYBOARD_LL: int = 13
WH_MOUSE_LL: int = 14
HC_ACTION: int = 0
WM_QUIT: int = 0x0012
WM_KEYDOWN: int = 0x0100
WM_KEYUP: int = 0x0101
WM_SYSKEYDOWN: int = 0x0104
WM_SYSKEYUP: int = 0x0105
WM_MOUSEMOVE: int = 0x0200
WM_LBUTTONUP: int = 0x0202
WM_RBUTTONUP: int = 0x0205
WM_MBUTTONUP: int = 0x0208
PM_NOREMOVE: int = 0x0000
VK_ESCAPE: int = 0x1B
_WIN_MOUSE_UP_MSGS: frozenset[int] = frozenset({WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP})
_WIN_WATCHER_VK_MAP: dict[int, str] = {
    0x1B: "esc", 0x0D: "enter", 0x09: "tab", 0x7A: "f11",
    0x21: "pageup", 0x22: "pagedown", 0xB3: "mediaplaypause", 0x46: "f",
}
_WIN_CHORD_VK_MAP: dict[int, str] = {0x4C: "l", 0x54: "t", 0x57: "w", 0x4B: "k"}

_LRESULT = ctypes.c_ssize_t
_WPARAM = ctypes.c_size_t
_LPARAM = ctypes.c_ssize_t
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", _POINT),
        ("mouseData", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", ctypes.c_uint32),
        ("scanCode", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", _WPARAM),
        ("lParam", _LPARAM),
        ("time", ctypes.c_uint32),
        ("pt", _POINT),
    ]


@dataclass(frozen=True, slots=True)
class HookStatus:
    """Attachment result of the live OS kill-switch hook."""

    attached: bool
    backend: str
    reason: str = ""


def mouse_sample_from_win32_ll(
    *,
    wparam: int,
    x: int,
    y: int,
    flags: int,
    extra_info: int,
    timestamp_ms: float,
    assistive_pointer_tolerance: bool = False,
    synthetic_tag: int = OPENDIVE_SYNTHETIC_EVENT_TAG,
) -> MouseEventSample | None:
    """Convert one ``WH_MOUSE_LL`` event into a ``MouseEventSample`` or ``None`` if ignored."""
    injected = is_windows_injected_mouse_flags(flags) or (extra_info == synthetic_tag)
    if injected:
        return MouseEventSample(
            x=float(x),
            y=float(y),
            timestamp_ms=timestamp_ms,
            is_injected=True,
            event_source_user_data=int(extra_info),
        )
    if wparam == WM_MOUSEMOVE and not assistive_pointer_tolerance:
        return MouseEventSample(
            x=float(x),
            y=float(y),
            timestamp_ms=timestamp_ms,
            is_injected=False,
            event_source_user_data=int(extra_info),
        )
    return None


def key_sample_from_win32_ll(
    *,
    wparam: int,
    vk_code: int,
    flags: int,
    timestamp_ms: float,
) -> KeyEventSample | None:
    """Convert one ``WH_KEYBOARD_LL`` Escape key-down into a ``KeyEventSample`` or ``None``."""
    if wparam not in (WM_KEYDOWN, WM_SYSKEYDOWN) or vk_code != VK_ESCAPE:
        return None
    return KeyEventSample(
        keycode=VK_ESCAPE,
        timestamp_ms=timestamp_ms,
        is_injected=is_windows_injected_key_flags(flags),
    )


def watcher_mouse_up_from_win32_ll(
    *, wparam: int, flags: int, extra_info: int, synthetic_tag: int = OPENDIVE_SYNTHETIC_EVENT_TAG,
) -> tuple[bool, bool] | None:
    """Return ``(True, injected)`` on passive mouse-button release for visual memory, else ``None``."""
    if wparam not in _WIN_MOUSE_UP_MSGS:
        return None
    return (True, is_windows_injected_mouse_flags(flags) or (extra_info == synthetic_tag))


def watcher_key_from_win32_ll(
    *, wparam: int, vk_code: int, flags: int, modifiers: frozenset[str] = frozenset(),
) -> tuple[str, bool] | None:
    """Zero-keylogging O(1) filter: return ``(token, injected)`` ONLY for allowlisted nav keys/chords."""
    if wparam not in (WM_KEYUP, WM_SYSKEYUP):
        return None
    token = _WIN_WATCHER_VK_MAP.get(vk_code)
    if token is None and (modifiers & {"ctrl", "cmd"}):
        token = _WIN_CHORD_VK_MAP.get(vk_code)
    return (token, is_windows_injected_key_flags(flags)) if token is not None else None


def _read_win32_nav_modifiers(user32: Any) -> frozenset[str]:
    mods: set[str] = set()
    with contextlib.suppress(Exception):
        if int(user32.GetAsyncKeyState(0x11)) & 0x8000:
            mods.add("ctrl")
        if int(user32.GetAsyncKeyState(0x12)) & 0x8000:
            mods.add("alt")
        if (int(user32.GetAsyncKeyState(0x5B)) & 0x8000) or (int(user32.GetAsyncKeyState(0x5C)) & 0x8000):
            mods.add("cmd")
    return frozenset(mods)


def release_all_modifiers() -> bool:
    """Best-effort release of any potentially held modifier keys/buttons on abort."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            keyeventf_keyup = 0x0002
            for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C):  # Shift, Ctrl, Alt, LWin, RWin
                user32.keybd_event(vk, 0, keyeventf_keyup, ctypes.c_size_t(OPENDIVE_SYNTHETIC_EVENT_TAG))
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
        on_watcher_mouse_up: Callable[[bool], Any] | None = None,
        on_watcher_key_event: Callable[[str, frozenset[str], bool], Any] | None = None,
    ) -> None:
        self.guard = guard
        self.assistive_pointer_tolerance = assistive_pointer_tolerance
        self.on_watcher_mouse_up = on_watcher_mouse_up
        self.on_watcher_key_event = on_watcher_key_event
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._event_q: queue.SimpleQueue[tuple[str, Any] | None] = queue.SimpleQueue()
        self._win_tid: int = 0
        self._win_hooks_attached: bool = False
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
        if self._thread is not None and self._thread.is_alive() and self._status.attached:
            return self._status

        pf = self.preflight()
        if not pf.attached:
            self._status = pf
            if require_attached:
                raise RuntimeError(f"KillSwitch pre-flight refused start: {pf.reason}")
            return pf

        self._stop_evt.clear()
        if sys.platform == "win32":
            self._win_tid = 0
            self._win_hooks_attached = False
            ready_evt = threading.Event()
            self._dispatch_thread = threading.Thread(
                target=self._run_dispatch_loop, name="opendive-input-dispatch", daemon=True
            )
            self._dispatch_thread.start()
            self._thread = threading.Thread(
                target=self._run_windows_ll_hooks,
                args=(ready_evt,),
                name="opendive-input-guard",
                daemon=True,
            )
            self._thread.start()
            ready_evt.wait(timeout=1.5)
            if self._win_hooks_attached:
                self._status = HookStatus(attached=True, backend="windows_ll_hook", reason="running")
            else:
                self._status = HookStatus(
                    attached=False,
                    backend="windows_ll_hook",
                    reason="SetWindowsHookExW(WH_MOUSE_LL/WH_KEYBOARD_LL) failed to attach",
                )
                if require_attached:
                    self.stop()
                    raise RuntimeError(f"KillSwitch hook refused start: {self._status.reason}")
        else:
            self._status = HookStatus(attached=True, backend=pf.backend, reason="armed")
        return self._status

    def _run_dispatch_loop(self) -> None:
        """Process queued hook samples off the Win32 LL hook thread to avoid hook timeouts."""
        while True:
            item = self._event_q.get()
            if item is None:
                break
            kind, sample = item
            with contextlib.suppress(Exception):
                if kind == "mouse":
                    self.guard.handle_mouse_event(sample)
                elif kind == "key":
                    self.guard.handle_key_event(sample)
                elif kind == "watcher_mouse_up" and self.on_watcher_mouse_up is not None:
                    self.on_watcher_mouse_up(bool(sample[1]) if isinstance(sample, tuple) else bool(sample))
                elif kind == "watcher_key" and self.on_watcher_key_event is not None:
                    token, mods, injected = sample
                    self.on_watcher_key_event(token, mods, injected)

    def _run_windows_ll_hooks(self, ready_evt: threading.Event) -> None:
        """Install passive Win32 ``WH_MOUSE_LL`` + ``WH_KEYBOARD_LL`` hooks on a message loop."""
        h_mouse: Any = None
        h_kbd: Any = None
        user32: Any = None
        try:
            winfunctype = getattr(ctypes, "WINFUNCTYPE", None)
            if winfunctype is None:
                ready_evt.set()
                return
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

            hook_proc_t = winfunctype(_LRESULT, ctypes.c_int, _WPARAM, _LPARAM)
            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, hook_proc_t, ctypes.c_void_p, ctypes.c_uint32]
            user32.SetWindowsHookExW.restype = ctypes.c_void_p
            user32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, _WPARAM, _LPARAM]
            user32.CallNextHookEx.restype = _LRESULT
            user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
            user32.UnhookWindowsHookEx.restype = ctypes.c_int
            user32.GetMessageW.argtypes = [ctypes.POINTER(_MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
            user32.GetMessageW.restype = ctypes.c_int
            user32.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
            user32.PeekMessageW.restype = ctypes.c_int
            user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            user32.GetAsyncKeyState.restype = ctypes.c_short
            kernel32.GetCurrentThreadId.argtypes = []
            kernel32.GetCurrentThreadId.restype = ctypes.c_uint32
            kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel32.GetModuleHandleW.restype = ctypes.c_void_p

            msg = _MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)
            self._win_tid = int(kernel32.GetCurrentThreadId())

            def _mouse_cb(n_code: int, w_param: int, l_param: int) -> int:
                if n_code == HC_ACTION and l_param and (self.guard.active or self.on_watcher_mouse_up is not None):
                    with contextlib.suppress(Exception):
                        info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                        wp, fl, ex = int(w_param), int(info.flags), int(info.dwExtraInfo)
                        if self.guard.active:
                            sample = mouse_sample_from_win32_ll(
                                wparam=wp, x=int(info.pt.x), y=int(info.pt.y), flags=fl, extra_info=ex,
                                timestamp_ms=time.monotonic() * 1000.0, assistive_pointer_tolerance=self.assistive_pointer_tolerance,
                            )
                            if sample is not None:
                                self._event_q.put(("mouse", sample))
                        if self.on_watcher_mouse_up is not None and (w_up := watcher_mouse_up_from_win32_ll(wparam=wp, flags=fl, extra_info=ex)) is not None:
                            self._event_q.put(("watcher_mouse_up", w_up[1]))
                return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

            def _kbd_cb(n_code: int, w_param: int, l_param: int) -> int:
                if n_code == HC_ACTION and l_param and (self.guard.active or self.on_watcher_key_event is not None):
                    with contextlib.suppress(Exception):
                        info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                        wp, vk, fl = int(w_param), int(info.vkCode), int(info.flags)
                        if self.guard.active:
                            sample = key_sample_from_win32_ll(wparam=wp, vk_code=vk, flags=fl, timestamp_ms=time.monotonic() * 1000.0)
                            if sample is not None:
                                self._event_q.put(("key", sample))
                        if self.on_watcher_key_event is not None and (vk in _WIN_WATCHER_VK_MAP or vk in _WIN_CHORD_VK_MAP):
                            mods = _read_win32_nav_modifiers(user32)
                            if (w_key := watcher_key_from_win32_ll(wparam=wp, vk_code=vk, flags=fl, modifiers=mods)) is not None:
                                self._event_q.put(("watcher_key", (w_key[0], mods, w_key[1])))
                return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

            mouse_proc = hook_proc_t(_mouse_cb)
            kbd_proc = hook_proc_t(_kbd_cb)

            h_mouse = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_proc, None, 0)
            if not h_mouse:
                h_mod = kernel32.GetModuleHandleW(None)
                h_mouse = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_proc, h_mod, 0)
            h_kbd = user32.SetWindowsHookExW(WH_KEYBOARD_LL, kbd_proc, None, 0)
            if not h_kbd:
                h_mod = kernel32.GetModuleHandleW(None)
                h_kbd = user32.SetWindowsHookExW(WH_KEYBOARD_LL, kbd_proc, h_mod, 0)

            self._win_hooks_attached = bool(h_mouse and h_kbd)
            ready_evt.set()
            if not (h_mouse or h_kbd):
                return

            while not self._stop_evt.is_set():
                res = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                if res <= 0:
                    break
        except Exception:
            ready_evt.set()
        finally:
            if user32 is not None:
                if h_mouse:
                    with contextlib.suppress(Exception):
                        user32.UnhookWindowsHookEx(h_mouse)
                if h_kbd:
                    with contextlib.suppress(Exception):
                        user32.UnhookWindowsHookEx(h_kbd)

    def stop(self) -> None:
        self._stop_evt.set()
        if sys.platform == "win32" and self._win_tid:
            with contextlib.suppress(Exception):
                user32 = ctypes.windll.user32  # type: ignore[attr-defined]
                user32.PostThreadMessageW.argtypes = [ctypes.c_uint32, ctypes.c_uint, _WPARAM, _LPARAM]
                user32.PostThreadMessageW.restype = ctypes.c_int
                user32.PostThreadMessageW(self._win_tid, WM_QUIT, 0, 0)
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._dispatch_thread is not None:
            self._event_q.put(None)
            if self._dispatch_thread.is_alive() and self._dispatch_thread is not threading.current_thread():
                self._dispatch_thread.join(timeout=1.0)
        self._dispatch_thread = None
        self._win_tid = 0
        self._win_hooks_attached = False
        self.guard.deactivate()


__all__ = [
    "WM_KEYUP", "WM_LBUTTONUP", "WM_MBUTTONUP", "WM_RBUTTONUP", "WM_SYSKEYUP",
    "HookStatus", "LiveInputGuard", "key_sample_from_win32_ll", "mouse_sample_from_win32_ll",
    "release_all_modifiers", "watcher_key_from_win32_ll", "watcher_mouse_up_from_win32_ll",
]
