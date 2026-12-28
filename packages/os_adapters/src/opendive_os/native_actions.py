"""Cross-platform native OS action engine (click, hotkey, smooth slow-scroll, focus restore)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
import time
from collections.abc import Callable
from ctypes.wintypes import POINT as _WinPoint
from itertools import pairwise
from typing import Any

from opendive_os import macos_input as _mi
from opendive_os import smooth_pointer as _sp
from opendive_os.base import AdapterResult
from opendive_os.tab_switcher import scroll_viewport
from opendive_os.windows_apps import ensure_windows_dpi_aware, monitor_rect_for_point

_LOCK = threading.Lock()
_LAST_NON_HUD_HWND, _LAST_NON_HUD_APP = 0, ""
_LAST_AGENT_CLICK_XY: tuple[float, float] | None = None
_UNSET = object()
_CORE_GRAPHICS_PATH = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_CORE_FOUNDATION_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_CG_MOUSE_EVENT_CLICK_STATE_FIELD = 1
_HUD_TITLE_MARKERS: tuple[str, ...] = ("opendive hud", "opendive overlay", "opendive-overlay", "opendive setup")


def _is_hud_process_or_title(name: str) -> bool:
    low = (name or "").strip().lower()
    return low == "opendive" or any(tok in low for tok in _HUD_TITLE_MARKERS)
_MACOS_AX_MSG = "macOS Accessibility permission is off - enable OpenDive in System Settings → Privacy & Security → Accessibility, then reopen OpenDive."

_WIN_VK_MAP: dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "option": 0x12, "win": 0x5B, "meta": 0x5B, "super": 0x5B, "cmd": 0x11, "command": 0x11, "enter": 0x0D, "return": 0x0D, "tab": 0x09, "space": 0x20, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "delete": 0x2E, "del": 0x2E, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "home": 0x24, "end": 0x23, "pageup": 0x21, "page_up": 0x21, "pagedown": 0x22, "page_down": 0x22, "plus": 0xBB, "=": 0xBB, "+": 0xBB, "minus": 0xBD, "-": 0xBD,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}
_MACOS_MODIFIER_FLAGS: dict[str, tuple[int, int]] = {
    "cmd": (0x00100000, 55), "command": (0x00100000, 55), "meta": (0x00100000, 55), "super": (0x00100000, 55),
    "ctrl": (0x00040000, 59), "control": (0x00040000, 59), "alt": (0x00080000, 58), "option": (0x00080000, 58), "shift": (0x00020000, 56),
}
_MACOS_KEYCODE_MAP: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "equal": 24, "+": 24, "plus": 24,
    "9": 25, "7": 26, "-": 27, "minus": 27, "8": 28, "0": 29, "]": 30, "rightbracket": 30, "rbracket": 30, "o": 31, "u": 32, "[": 33, "leftbracket": 33, "lbracket": 33, "i": 34, "p": 35, "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39, "quote": 39,
    "k": 40, ";": 41, "semicolon": 41, "\\": 42, "backslash": 42, ",": 43, "comma": 43, "/": 44, "slash": 44, "n": 45, "m": 46, ".": 47, "period": 47, "tab": 48, "space": 49, "`": 50, "grave": 50, "backspace": 51, "delete": 51, "esc": 53, "escape": 53,
    "home": 115, "pageup": 116, "page_up": 116, "del": 117, "forwarddelete": 117, "end": 119, "pagedown": 121, "page_down": 121, "left": 123, "right": 124, "down": 125, "up": 126,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
}


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

def _make_macos_event_source(cg: Any | None = None, *, tag: int = _mi.OPENDIVE_EVENT_TAG) -> Any:
    return _mi.make_macos_event_source(cg=cg, tag=tag)

def _load_macos_libs(cg: Any | None = None, cf: Any | None = None) -> tuple[Any, Any]:
    return (cg if cg is not None else ctypes.CDLL(_CORE_GRAPHICS_PATH), cf if cf is not None else ctypes.CDLL(_CORE_FOUNDATION_PATH))

def _post_tagged(ev: Any, cg: Any, post: Any, release: Any, *, prepare: Callable[[Any], None] | None = None) -> None:
    try:
        if prepare is not None:
            prepare(ev)
        _mi.stamp_macos_event(ev, cg=cg)
        post(_mi.CG_HID_EVENT_TAP, ev)
    finally:
        release(ev)

def _run_macos_action(err_code: str, label: str, fn: Callable[[], AdapterResult]) -> AdapterResult:
    if not _macos_ax_trusted():
        return AdapterResult(ok=False, code="no_permission", message=_MACOS_AX_MSG)
    try:
        return fn()
    except Exception as exc:
        return AdapterResult(ok=False, code=err_code, message=f"{label} failed: {exc}")

def _get_cursor_pos() -> tuple[float, float] | None:
    with contextlib.suppress(Exception):
        if sys.platform == "darwin":
            cg, cf = _load_macos_libs()
            if ev := _mi.bind_c_func(cg, "CGEventCreate", [ctypes.c_void_p], ctypes.c_void_p)(None):
                try:
                    pt = _mi.bind_c_func(cg, "CGEventGetLocation", [ctypes.c_void_p], _CGPoint)(ev)
                    return (float(pt.x), float(pt.y))
                finally:
                    _mi.bind_c_func(cf, "CFRelease", [ctypes.c_void_p])(ev)
        elif sys.platform == "win32":
            pt = _WinPoint()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):  # type: ignore[attr-defined]
                return (float(pt.x), float(pt.y))
    return None

def _get_main_screen_size() -> tuple[float, float] | None:
    with contextlib.suppress(Exception):
        if sys.platform == "darwin":
            cg, _ = _load_macos_libs()
            did = _mi.bind_c_func(cg, "CGMainDisplayID", [], ctypes.c_uint32)()
            return (float(_mi.bind_c_func(cg, "CGDisplayPixelsWide", [ctypes.c_uint32], ctypes.c_size_t)(did)), float(_mi.bind_c_func(cg, "CGDisplayPixelsHigh", [ctypes.c_uint32], ctypes.c_size_t)(did)))
        elif sys.platform == "win32":
            u32 = ctypes.windll.user32  # type: ignore[attr-defined]
            return (float(u32.GetSystemMetrics(0)), float(u32.GetSystemMetrics(1)))
    return None

def _resolve_safe_scroll_point(x: float | None, y: float | None, *, region: str | None = None, cursor_pos_fn: Callable[[], tuple[float, float] | None] | None = None, screen_size_fn: Callable[[], tuple[float, float] | None] | None = None, last_agent_click: tuple[float, float] | object | None = _UNSET, monitor_rect: tuple[float, float, float, float, float] | None = None) -> tuple[float, float] | None:
    """Return safe scroll coords, honoring explicit region and multi-monitor DPI-scaled bounds."""
    lac: tuple[float, float] | None = _LAST_AGENT_CLICK_XY if last_agent_click is _UNSET else last_agent_click  # type: ignore[assignment]
    mon_fn = monitor_rect_for_point if (monitor_rect is None and screen_size_fn is None and sys.platform == "win32") else None
    return _sp.resolve_scroll_target_point(x, y, region=region, cursor_pos_fn=cursor_pos_fn or _get_cursor_pos, screen_size_fn=screen_size_fn or _get_main_screen_size, last_agent_click=lac, monitor_rect=monitor_rect, monitor_rect_fn=mon_fn)

def parse_hotkey_combo(combo: str) -> list[str]:
    """Parse a hotkey string into ordered key tokens, preserving literal ``+`` and ``-`` keys."""
    raw = combo.strip()
    if not raw or raw in ("+", "-"):
        return [raw] if raw else []
    sep = "+" if "+" in raw else ("-" if "-" in raw else "")
    if not sep:
        return [raw]
    tokens, parts, idx = [], raw.split(sep), 0
    while idx < len(parts):
        if piece := parts[idx].strip():
            tokens.append(piece)
            idx += 1
        elif idx + 1 < len(parts) and not parts[idx + 1].strip():
            tokens.append(sep)
            idx += 2
        else:
            idx += 1
    return tokens

def resolve_macos_hotkey(combo: str) -> tuple[int, int] | None:
    """Resolve ``combo`` to ``(macos_keycode, cg_modifier_flags)`` or ``None`` if invalid."""
    tokens = parse_hotkey_combo(combo)
    if not tokens:
        return None
    flags, mod_keycodes, primary = 0, [], None
    for tok in tokens:
        key = tok.strip().lower()
        if key in _MACOS_MODIFIER_FLAGS:
            mask, mod_vk = _MACOS_MODIFIER_FLAGS[key]
            flags |= mask
            mod_keycodes.append(mod_vk)
        elif key in _MACOS_KEYCODE_MAP:
            primary = _MACOS_KEYCODE_MAP[key]
        else:
            return None
    return (primary, flags) if primary is not None else ((mod_keycodes[-1], flags) if mod_keycodes else None)

def _get_win_hwnd_title(hwnd: int) -> str:
    if sys.platform != "win32" or not hwnd:
        return ""
    with contextlib.suppress(Exception):
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        if (length := int(user32.GetWindowTextLengthW(hwnd))) > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value
    return ""

def remember_foreground_window() -> None:
    """Capture the currently focused non-OpenDive window so actions return to the user's app."""
    global _LAST_NON_HUD_HWND, _LAST_NON_HUD_APP
    if sys.platform == "darwin":
        with contextlib.suppress(Exception):
            from opendive_os.tab_switcher import frontmost_macos_app_name

            app_name = frontmost_macos_app_name()
            if app_name and not _is_hud_process_or_title(app_name):
                with _LOCK:
                    _LAST_NON_HUD_APP = app_name
        return
    if sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        hwnd = int(ctypes.windll.user32.GetForegroundWindow())  # type: ignore[attr-defined]
        title = _get_win_hwnd_title(hwnd)
        if hwnd and not _is_hud_process_or_title(title):
            with _LOCK:
                _LAST_NON_HUD_HWND, _LAST_NON_HUD_APP = hwnd, title

def restore_non_hud_focus(preferred_app: str | None = None) -> bool:
    """If OpenDive's HUD pill owns focus, restore focus to the user's real window."""
    global _LAST_NON_HUD_APP
    if sys.platform == "darwin":
        with contextlib.suppress(Exception):
            from opendive_os.tab_switcher import (
                activate_macos_running_app,
                frontmost_macos_app_name,
            )

            pref = (preferred_app or "").strip()
            cur = frontmost_macos_app_name()
            cur_valid = cur if (cur and not _is_hud_process_or_title(cur)) else ""
            if cur_valid:
                with _LOCK:
                    _LAST_NON_HUD_APP = cur_valid
            with _LOCK:
                remembered = _LAST_NON_HUD_APP
            if pref and not _is_hud_process_or_title(pref):
                target = pref
                with _LOCK:
                    _LAST_NON_HUD_APP = pref
            else:
                target = cur_valid or remembered
            if target:
                # Use zero-subprocess AppKit activation (never `open -b`, which defocuses Electron chat inputs).
                activate_macos_running_app(app_name=target)
                time.sleep(0.04)
                return True
        return False
    if sys.platform != "win32":
        return False
    with contextlib.suppress(Exception):
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        if (cur := int(user32.GetForegroundWindow())) and not _is_hud_process_or_title(_get_win_hwnd_title(cur)):
            remember_foreground_window()
            return True
        with _LOCK:
            target = _LAST_NON_HUD_HWND
        if target and user32.IsWindow(target):
            if user32.IsIconic(target):
                user32.ShowWindow(target, 9)
            user32.SetForegroundWindow(target)
            time.sleep(0.06)
            return True
    return False

def last_remembered_window_title() -> str:
    with _LOCK:
        return _LAST_NON_HUD_APP

def _macos_ax_trusted() -> bool:
    if sys.platform == "darwin":
        with contextlib.suppress(Exception):
            app_svc = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
            return bool(_mi.bind_c_func(app_svc, "AXIsProcessTrusted", [], ctypes.c_bool)())
    return True

def _macos_event_ctx(cg: Any | None = None, cf: Any | None = None) -> tuple[Any, Any, Any, Any]:
    lib_cg, lib_cf = _load_macos_libs(cg, cf)
    return (lib_cg, _mi.bind_c_func(lib_cg, "CGEventPost", [ctypes.c_uint32, ctypes.c_void_p]), _mi.bind_c_func(lib_cf, "CFRelease", [ctypes.c_void_p]), _make_macos_event_source(lib_cg))

def _move_pointer_macos(ix: int, iy: int, *, cg: Any | None = None, cf: Any | None = None) -> AdapterResult:
    lib_cg, post, release, src = _macos_event_ctx(cg, cf)
    if not src:
        return AdapterResult(ok=False, code="move_error", message="Failed to allocate macOS CGEventSource")
    create = _mi.bind_c_func(lib_cg, "CGEventCreateMouseEvent", [ctypes.c_void_p, ctypes.c_uint32, _CGPoint, ctypes.c_uint32], ctypes.c_void_p)
    try:
        moved = _sp.glide_cursor_macos(src=src, create_mouse=create, post_tagged=lambda ev: _post_tagged(ev, lib_cg, post, release), cg_point_cls=_CGPoint, x=float(ix), y=float(iy), start_pos=_get_cursor_pos())
        if not moved:
            return AdapterResult(ok=False, code="move_error", message="CGEventCreateMouseEvent returned NULL")
        return AdapterResult(ok=True, code="ok", message=f"Moved pointer to ({ix}, {iy})")
    finally:
        release(src)

def _click_point_macos(ix: int, iy: int, *, btn: str, count: int, cg: Any | None = None, cf: Any | None = None) -> AdapterResult:
    lib_cg, post, release, src = _macos_event_ctx(cg, cf)
    if not src:
        return AdapterResult(ok=False, code="click_error", message="Failed to allocate macOS CGEventSource")
    create = _mi.bind_c_func(lib_cg, "CGEventCreateMouseEvent", [ctypes.c_void_p, ctypes.c_uint32, _CGPoint, ctypes.c_uint32], ctypes.c_void_p)
    set_field = _mi.bind_c_func(lib_cg, "CGEventSetIntegerValueField", [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64])
    pt, (down_ev_t, up_ev_t, mb) = _CGPoint(float(ix), float(iy)), (3, 4, 1) if btn == "right" else (1, 2, 0)
    try:
        if _sp.glide_cursor_macos(src=src, create_mouse=create, post_tagged=lambda ev: _post_tagged(ev, lib_cg, post, release), cg_point_cls=_CGPoint, x=float(ix), y=float(iy), start_pos=_get_cursor_pos()):
            time.sleep(0.02)
        for idx in range(count):
            prep = (lambda ev, n=idx + 1: set_field(ev, _CG_MOUSE_EVENT_CLICK_STATE_FIELD, n)) if count > 1 else None
            for ev_t in (down_ev_t, up_ev_t):
                if ev := create(src, ev_t, pt, mb):
                    _post_tagged(ev, lib_cg, post, release, prepare=prep)
            if idx + 1 < count:
                time.sleep(0.06)
        return AdapterResult(ok=True, code="ok", message=f"Clicked ({ix}, {iy})")
    finally:
        release(src)

def _press_hotkey_macos(combo: str, *, cg: Any | None = None, cf: Any | None = None) -> AdapterResult:
    if (resolved := resolve_macos_hotkey(combo)) is None:
        return AdapterResult(ok=False, code="unknown_key", message=f"Unsupported key combo: {combo}")
    keycode, mod_flags = resolved
    lib_cg, post, release, src = _macos_event_ctx(cg, cf)
    if not src:
        return AdapterResult(ok=False, code="hotkey_error", message="Failed to allocate macOS CGEventSource")
    create_kb = _mi.bind_c_func(lib_cg, "CGEventCreateKeyboardEvent", [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_bool], ctypes.c_void_p)
    set_flags = _mi.bind_c_func(lib_cg, "CGEventSetFlags", [ctypes.c_void_p, ctypes.c_uint64])
    try:
        ev_d, ev_u = create_kb(src, keycode, True), create_kb(src, keycode, False)
        if not ev_d or not ev_u:
            for ev in (ev_d, ev_u):
                if ev:
                    release(ev)
            return AdapterResult(ok=False, code="hotkey_error", message="CGEventCreateKeyboardEvent returned NULL")
        for ev in (ev_d, ev_u):
            _post_tagged(ev, lib_cg, post, release, prepare=lambda e: set_flags(e, mod_flags))
        return AdapterResult(ok=True, code="ok", message=f"Pressed {combo}", data={"keycode": keycode, "flags": mod_flags})
    finally:
        release(src)

def _smooth_scroll_steps(total_ticks: int) -> list[int]:
    """Sample quadratic ease-in-out at sixths. Round positions so the deltas telescope exactly."""
    positions = (round(total_ticks * n / 18) for n in (0, 1, 4, 9, 14, 17, 18))
    return [b - a for a, b in pairwise(positions) if a != b]

def _ease_scroll(amount: int) -> bool:
    return abs(amount) >= 120 and os.getenv("OPENDIVE_TEST_MODE") != "1"

def _scroll_macos_tagged(direction: str = "down", amount: int = 360, *, x: float | None = None, y: float | None = None, cg: Any | None = None, cf: Any | None = None, abort_check: Callable[[], bool] | None = None) -> AdapterResult:
    sign = 1 if direction.strip().lower() == "up" else -1
    lib_cg, post, release, src = _macos_event_ctx(cg, cf)
    if not src:
        return AdapterResult(ok=False, code="scroll_error", message="Failed to allocate macOS CGEventSource")
    try:
        if x is not None and y is not None:
            create_mouse = _mi.bind_c_func(lib_cg, "CGEventCreateMouseEvent", [ctypes.c_void_p, ctypes.c_uint32, _CGPoint, ctypes.c_uint32], ctypes.c_void_p)
            if _sp.glide_cursor_macos(src=src, create_mouse=create_mouse, post_tagged=lambda ev: _post_tagged(ev, lib_cg, post, release), cg_point_cls=_CGPoint, x=float(round(x)), y=float(round(y)), start_pos=_get_cursor_pos()):
                time.sleep(0.01)
        pixels = hasattr(lib_cg, "CGEventCreateScrollWheelEvent2")
        name = "CGEventCreateScrollWheelEvent2" if pixels else "CGEventCreateScrollWheelEvent"
        args = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32] + [ctypes.c_int32] * (3 if pixels else 1)
        create_scroll = _mi.bind_c_func(lib_cg, name, args, ctypes.c_void_p)
        units = max(120, min(1400, abs(int(amount)))) if pixels else max(3, min(60, round(abs(amount) / 120) * 2))
        for idx, delta in enumerate(_smooth_scroll_steps(units) if _ease_scroll(amount) else [units]):
            if idx:
                time.sleep(0.014)
            if abort_check and abort_check():
                return AdapterResult(ok=True, code="aborted", message="Stopped scrolling")
            if not (ev := create_scroll(src, 0 if pixels else 1, 1, sign * delta, *((0, 0) if pixels else ()))):
                return AdapterResult(ok=False, code="scroll_error", message=f"{name} returned NULL")
            _post_tagged(ev, lib_cg, post, release)
        return AdapterResult(ok=True, code="ok", message=f"Scrolled {'up' if sign > 0 else 'down'}")
    finally:
        release(src)

def _win_set_cursor_tagged(x: float | None, y: float | None, *, settle_s: float = 0.0) -> None:
    if sys.platform == "win32" and x is not None and y is not None:
        _sp.glide_cursor_windows(x, y, settle_s=settle_s, dpi_fn=ensure_windows_dpi_aware, user32=ctypes.windll.user32)  # type: ignore[attr-defined]

def move_pointer(x: float, y: float) -> AdapterResult:
    """Move the native mouse cursor to logical screen coordinates (x, y) without clicking."""
    global _LAST_AGENT_CLICK_XY
    ix, iy, _LAST_AGENT_CLICK_XY = round(float(x)), round(float(y)), None
    if sys.platform == "win32":
        try:
            _win_set_cursor_tagged(ix, iy)
            return AdapterResult(ok=True, code="ok", message=f"Moved pointer to ({ix}, {iy})")
        except Exception as exc:
            return AdapterResult(ok=False, code="move_error", message=f"Move pointer failed: {exc}")
    if sys.platform == "darwin":
        return _run_macos_action("move_error", "Move pointer", lambda: _move_pointer_macos(ix, iy))
    return AdapterResult(ok=False, code="move_unavailable", message=f"Unsupported platform: {sys.platform}")

def click_point(x: float, y: float, *, button: str = "left", clicks: int = 1) -> AdapterResult:
    """Click logical screen coordinates (x, y) natively on Windows/macOS."""
    global _LAST_AGENT_CLICK_XY
    ix, iy = round(float(x)), round(float(y))
    btn, count = button.strip().lower(), max(1, min(3, int(clicks)))
    if sys.platform == "win32":
        try:
            user32, tag = ctypes.windll.user32, ctypes.c_size_t(_mi.OPENDIVE_EVENT_TAG)  # type: ignore[attr-defined]
            _win_set_cursor_tagged(ix, iy, settle_s=0.02)
            down_flag, up_flag = (0x0008, 0x0010) if btn == "right" else (0x0002, 0x0004)
            for idx in range(count):
                user32.mouse_event(down_flag, 0, 0, 0, tag)
                user32.mouse_event(up_flag, 0, 0, 0, tag)
                if idx + 1 < count:
                    time.sleep(0.06)
            _LAST_AGENT_CLICK_XY = (float(ix), float(iy))
            return AdapterResult(ok=True, code="ok", message=f"Clicked ({ix}, {iy})")
        except Exception as exc:
            return AdapterResult(ok=False, code="click_error", message=f"Click failed: {exc}")
    if sys.platform == "darwin":
        res = _run_macos_action("click_error", "Click", lambda: _click_point_macos(ix, iy, btn=btn, count=count))
        if res.ok:
            _LAST_AGENT_CLICK_XY = (float(ix), float(iy))
        return res
    return AdapterResult(ok=False, code="click_unavailable", message=f"Unsupported platform: {sys.platform}")

def drag_points(x1: float, y1: float, x2: float, y2: float, *, button: str = "left", abort_check: Callable[[], bool] | None = None) -> AdapterResult:
    """Click and smoothly drag from logical screen coordinates ``(x1, y1)`` to ``(x2, y2)``."""
    global _LAST_AGENT_CLICK_XY
    btn = button.strip().lower()
    if sys.platform == "win32":
        try:
            ok, msg = _sp.drag_between_windows(x1, y1, x2, y2, button=btn, abort_check=abort_check, dpi_fn=ensure_windows_dpi_aware, user32=ctypes.windll.user32)  # type: ignore[attr-defined]
        except Exception as exc:
            return AdapterResult(ok=False, code="drag_error", message=f"Drag failed: {exc}")
    elif sys.platform == "darwin":
        res = _run_macos_action("drag_error", "Drag", lambda: AdapterResult(ok=(r := _sp.run_macos_drag_action(x1, y1, x2, y2, btn=btn, event_ctx_fn=_macos_event_ctx, post_tagged_fn=_post_tagged, cg_point_cls=_CGPoint, cursor_pos_fn=_get_cursor_pos, abort_check=abort_check))[0], code="ok" if r[0] else "aborted", message=r[1]))
        ok, msg = res.ok, res.message
        if not res.ok and res.code != "aborted":
            return res
    else:
        return AdapterResult(ok=False, code="drag_unavailable", message=f"Unsupported platform: {sys.platform}")
    if ok:
        _LAST_AGENT_CLICK_XY = (float(round(x2)), float(round(y2)))
    return AdapterResult(ok=ok, code="ok" if ok else "aborted", message=msg)

def _resolve_win_vk(token: str) -> int | None:
    t = token.strip().lower()
    return _WIN_VK_MAP[t] if t in _WIN_VK_MAP else (ord(t.upper()) if len(t) == 1 and ("A" <= t.upper() <= "Z" or "0" <= t <= "9") else None)

def press_hotkey(combo: str) -> AdapterResult:
    """Press any key or modifier combo (e.g. ``cmd+t``, ``ctrl+c``, ``enter``, ``alt+tab``)."""
    if not (parts := parse_hotkey_combo(combo)):
        return AdapterResult(ok=False, code="invalid_key", message="Empty key combo")
    restore_non_hud_focus()
    if sys.platform == "win32":
        if bad := next((p for p in parts if _resolve_win_vk(p) is None), None):
            return AdapterResult(ok=False, code="unknown_key", message=f"Unsupported key: {bad}")
        vks = [vk for p in parts if (vk := _resolve_win_vk(p)) is not None]
        try:
            user32, tag = ctypes.windll.user32, ctypes.c_size_t(_mi.OPENDIVE_EVENT_TAG)  # type: ignore[attr-defined]
            pressed: list[int] = []
            try:
                for vk in vks:
                    user32.keybd_event(vk, 0, 0, tag)
                    pressed.append(vk)
                time.sleep(0.02)
            finally:
                for vk in reversed(pressed):
                    user32.keybd_event(vk, 0, 0x0002, tag)
            return AdapterResult(ok=True, code="ok", message=f"Pressed {combo}")
        except Exception as exc:
            return AdapterResult(ok=False, code="hotkey_error", message=f"Hotkey failed: {exc}")
    if sys.platform == "darwin":
        return _run_macos_action("hotkey_error", "Hotkey", lambda: _press_hotkey_macos(combo))
    return AdapterResult(ok=False, code="hotkey_unavailable", message=f"Hotkey unsupported on {sys.platform}")

def _scroll_wheel(direction: str, amount: int, abort_check: Callable[[], bool] | None = None) -> AdapterResult:
    if not _ease_scroll(amount):
        return scroll_viewport(direction, amount)
    # Windows accepts partial WHEEL_DELTA units. xdotool only accepts whole notches.
    win, units = sys.platform == "win32", min(3600, abs(int(amount)))
    sign = 1 if direction.strip().lower() == "up" else -1
    try:
        for idx, delta in enumerate(_smooth_scroll_steps(units if win else round(units / 120))):
            if idx:
                time.sleep(0.014)
            if abort_check and abort_check():
                return AdapterResult(ok=True, code="aborted", message="Stopped scrolling")
            if win:
                for remaining in range(delta, 0, -120):  # Chromium clamps oversized events.
                    ctypes.windll.user32.mouse_event(0x0800, 0, 0, sign * min(remaining, 120), ctypes.c_size_t(_mi.OPENDIVE_EVENT_TAG))  # type: ignore[attr-defined]
            elif not (result := scroll_viewport(direction, delta * 120)).ok:
                return result
        return AdapterResult(ok=True, code="ok", message=f"Scrolled {direction} ({round(units / 120)} ticks)")
    except Exception as exc:
        return AdapterResult(ok=False, code="scroll_error", message=f"Scroll failed: {exc}")

def scroll_with_focus_restore(direction: str = "down", amount: int = 360, *, x: float | None = None, y: float | None = None, region: str | None = None) -> AdapterResult:
    """Restore focus to the user's real app, smoothly position cursor in content area, and scroll."""
    if os.getenv("OPENDIVE_DRY_RUN") == "1":
        return AdapterResult(ok=True, code="dry_run", message=f"Would scroll {direction}")
    restore_non_hud_focus()
    sx, sy = (_resolve_safe_scroll_point(x, y, region=region) if region is not None else _resolve_safe_scroll_point(x, y)) or (None, None)
    if sys.platform == "darwin":
        return _run_macos_action("scroll_error", "Scroll", lambda: _scroll_macos_tagged(direction, amount, x=sx, y=sy))
    with contextlib.suppress(Exception):
        _win_set_cursor_tagged(sx, sy, settle_s=0.02)
    return _scroll_wheel(direction, amount)

def slow_scroll(direction: str = "down", *, steps: int = 12, step_amount: int = 120, interval_s: float = 0.45, region: str | None = None, abort_check: Callable[[], bool] | None = None) -> AdapterResult:
    """Smoothly scroll down/up over several beats with instant abort."""
    if os.getenv("OPENDIVE_DRY_RUN") == "1":
        return AdapterResult(ok=True, code="dry_run", message=f"Would slow-scroll {direction}")
    restore_non_hud_focus()
    sx, sy = (_resolve_safe_scroll_point(None, None, region=region) if region is not None else _resolve_safe_scroll_point(None, None)) or (None, None)
    with contextlib.suppress(Exception):
        _win_set_cursor_tagged(sx, sy, settle_s=0.02)
    n_steps, delay = max(1, min(40, int(steps))), max(0.05, min(2.0, float(interval_s)))
    for idx in range(n_steps):
        deadline = time.monotonic() + delay
        if abort_check is not None and abort_check():
            return AdapterResult(ok=True, code="aborted", message=f"Stopped slow scroll after {idx} steps")
        step_x, step_y = (sx, sy) if idx == 0 else (None, None)
        res = _run_macos_action("scroll_error", "Scroll", lambda px=step_x, py=step_y: _scroll_macos_tagged(direction, step_amount, x=px, y=py, abort_check=abort_check)) if sys.platform == "darwin" else _scroll_wheel(direction, step_amount, abort_check)
        if not res.ok or res.code == "aborted":
            return res
        while (remaining := deadline - time.monotonic()) > 0:
            if abort_check is not None and abort_check():
                return AdapterResult(ok=True, code="aborted", message=f"Stopped slow scroll after {idx + 1} steps")
            time.sleep(min(remaining, 0.03))
    return AdapterResult(ok=True, code="ok", message=f"Slow-scrolled {direction} ({n_steps} steps)")

__all__ = ["click_point", "drag_points", "last_remembered_window_title", "move_pointer", "parse_hotkey_combo", "press_hotkey", "remember_foreground_window", "resolve_macos_hotkey", "restore_non_hud_focus", "scroll_with_focus_restore", "slow_scroll"]
