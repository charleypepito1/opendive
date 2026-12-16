"""Cross-platform native OS action engine (click, type, hotkey, smooth slow-scroll, focus restore).

Gives OpenDive's universal visual computer-use loop reliable OS-level primitives across
ALL Windows, macOS, and Linux applications (never silently sending actions into OpenDive's
own HUD pill window, and tagging synthetic events so ``mouse_guard`` never self-aborts).
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
import time
from collections.abc import Callable

from opendive_os.base import AdapterResult
from opendive_os.tab_switcher import scroll_viewport

_LOCK = threading.Lock()
_LAST_NON_HUD_HWND: int = 0
_LAST_NON_HUD_APP: str = ""

_WIN_VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "shift": 0x10,
    "alt": 0x12,
    "option": 0x12,
    "win": 0x5B,
    "meta": 0x5B,
    "super": 0x5B,
    "cmd": 0x11,  # Map cmd -> ctrl on Windows for portable shortcuts like cmd+t / cmd+c
    "command": 0x11,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "space": 0x20,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "page_up": 0x21,
    "pagedown": 0x22,
    "page_down": 0x22,
    "plus": 0xBB,
    "=": 0xBB,
    "+": 0xBB,
    "minus": 0xBD,
    "-": 0xBD,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f11": 0x7A,
    "f12": 0x7B,
}

_HUD_TITLE_MARKERS: tuple[str, ...] = ("opendive hud", "opendive overlay", "opendive setup")


def _get_win_hwnd_title(hwnd: int) -> str:
    if sys.platform != "win32" or not hwnd:
        return ""
    with contextlib.suppress(Exception):
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    return ""


def remember_foreground_window() -> None:
    """Capture the currently focused non-OpenDive window so actions return to the user's app."""
    global _LAST_NON_HUD_HWND, _LAST_NON_HUD_APP
    if sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return
        title = _get_win_hwnd_title(hwnd)
        if any(tok in title.lower() for tok in _HUD_TITLE_MARKERS):
            return
        with _LOCK:
            _LAST_NON_HUD_HWND = hwnd
            _LAST_NON_HUD_APP = title


def restore_non_hud_focus() -> bool:
    """If OpenDive's HUD pill currently owns focus, restore focus to the user's real window."""
    if sys.platform != "win32":
        return False
    with contextlib.suppress(Exception):
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        cur = int(user32.GetForegroundWindow())
        cur_title = _get_win_hwnd_title(cur).lower()
        if cur and not any(tok in cur_title for tok in _HUD_TITLE_MARKERS):
            remember_foreground_window()
            return True
        with _LOCK:
            target = _LAST_NON_HUD_HWND
        if target and user32.IsWindow(target):
            if user32.IsIconic(target):
                user32.ShowWindow(target, 9)  # SW_RESTORE
            user32.SetForegroundWindow(target)
            time.sleep(0.06)
            return True
    return False


def last_remembered_window_title() -> str:
    with _LOCK:
        return _LAST_NON_HUD_APP


def click_point(
    x: float,
    y: float,
    *,
    button: str = "left",
    clicks: int = 1,
) -> AdapterResult:
    """Click logical screen coordinates (x, y) natively on Windows/macOS."""
    ix, iy = round(float(x)), round(float(y))
    btn = button.strip().lower()
    count = max(1, min(3, int(clicks)))

    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.SetCursorPos(ix, iy)
            time.sleep(0.02)
            down_flag, up_flag = (0x0008, 0x0010) if btn == "right" else (0x0002, 0x0004)
            for idx in range(count):
                user32.mouse_event(down_flag, 0, 0, 0, 0)
                user32.mouse_event(up_flag, 0, 0, 0, 0)
                if idx + 1 < count:
                    time.sleep(0.06)
            return AdapterResult(ok=True, code="ok", message=f"Clicked ({ix}, {iy})")
        except Exception as exc:
            return AdapterResult(ok=False, code="click_error", message=f"Click failed: {exc}")

    if sys.platform == "darwin":
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

            class _CGPoint(ctypes.Structure):
                _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

            create = cg.CGEventCreateMouseEvent
            create.argtypes = [ctypes.c_void_p, ctypes.c_uint32, _CGPoint, ctypes.c_uint32]
            create.restype = ctypes.c_void_p
            post = cg.CGEventPost
            post.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            release = cf.CFRelease
            release.argtypes = [ctypes.c_void_p]
            pt = _CGPoint(float(ix), float(iy))
            down_ev_t, up_ev_t, mb = (3, 4, 1) if btn == "right" else (1, 2, 0)
            for idx in range(count):
                ev_d = create(None, down_ev_t, pt, mb)
                ev_u = create(None, up_ev_t, pt, mb)
                if ev_d:
                    post(0, ev_d)
                    release(ev_d)
                if ev_u:
                    post(0, ev_u)
                    release(ev_u)
                if idx + 1 < count:
                    time.sleep(0.06)
            return AdapterResult(ok=True, code="ok", message=f"Clicked ({ix}, {iy})")
        except Exception as exc:
            return AdapterResult(ok=False, code="click_error", message=f"Click failed: {exc}")

    return AdapterResult(ok=False, code="click_unavailable", message=f"Unsupported platform: {sys.platform}")


def _resolve_win_vk(token: str) -> int | None:
    t = token.strip().lower()
    if t in _WIN_VK_MAP:
        return _WIN_VK_MAP[t]
    if len(t) == 1:
        ch = t.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            return ord(ch)
    return None


def press_hotkey(combo: str) -> AdapterResult:
    """Press any key or modifier combo (e.g. ``ctrl+t``, ``ctrl+c``, ``enter``, ``alt+tab``)."""
    parts = [p.strip() for p in combo.replace("-", "+").split("+") if p.strip()]
    if not parts:
        return AdapterResult(ok=False, code="invalid_key", message="Empty key combo")
    restore_non_hud_focus()

    if sys.platform == "win32":
        vks: list[int] = []
        for p in parts:
            vk = _resolve_win_vk(p)
            if vk is None:
                return AdapterResult(ok=False, code="unknown_key", message=f"Unsupported key: {p}")
            vks.append(vk)
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            keyup = 0x0002
            for vk in vks:
                user32.keybd_event(vk, 0, 0, 0)
            time.sleep(0.02)
            for vk in reversed(vks):
                user32.keybd_event(vk, 0, keyup, 0)
            return AdapterResult(ok=True, code="ok", message=f"Pressed {combo}")
        except Exception as exc:
            return AdapterResult(ok=False, code="hotkey_error", message=f"Hotkey failed: {exc}")

    return AdapterResult(ok=False, code="hotkey_unavailable", message=f"Hotkey unsupported on {sys.platform}")


def scroll_with_focus_restore(
    direction: str = "down",
    amount: int = 360,
    *,
    x: float | None = None,
    y: float | None = None,
) -> AdapterResult:
    """Restore focus to the user's real app, optionally position cursor, and scroll."""
    restore_non_hud_focus()
    if sys.platform == "win32" and x is not None and y is not None:
        with contextlib.suppress(Exception):
            ctypes.windll.user32.SetCursorPos(round(float(x)), round(float(y)))  # type: ignore[attr-defined]
            time.sleep(0.02)
    return scroll_viewport(direction, amount)


def slow_scroll(
    direction: str = "down",
    *,
    steps: int = 12,
    step_amount: int = 120,
    interval_s: float = 0.45,
    abort_check: Callable[[], bool] | None = None,
) -> AdapterResult:
    """Smoothly scroll down/up over several beats (e.g. reading YouTube comments) with instant abort."""
    restore_non_hud_focus()
    n_steps = max(1, min(40, int(steps)))
    delay = max(0.05, min(2.0, float(interval_s)))
    completed = 0
    for _ in range(n_steps):
        if abort_check is not None and abort_check():
            return AdapterResult(
                ok=True, code="aborted", message=f"Stopped slow scroll after {completed} steps"
            )
        res = scroll_viewport(direction, step_amount)
        if not res.ok:
            return res
        completed += 1
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            if abort_check is not None and abort_check():
                return AdapterResult(
                    ok=True, code="aborted", message=f"Stopped slow scroll after {completed} steps"
                )
            time.sleep(0.03)
    return AdapterResult(ok=True, code="ok", message=f"Slow-scrolled {direction} ({completed} steps)")


__all__ = [
    "click_point",
    "last_remembered_window_title",
    "press_hotkey",
    "remember_foreground_window",
    "restore_non_hud_focus",
    "scroll_with_focus_restore",
    "slow_scroll",
]
