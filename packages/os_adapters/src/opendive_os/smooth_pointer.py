"""Smooth human-like native cursor glides and safe scroll viewport targeting."""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import time
from collections.abc import Callable
from ctypes.wintypes import POINT as _WinPoint
from typing import Any

from opendive_os import macos_input as _mi
from opendive_os.windows_apps import ensure_windows_dpi_aware
from opendive_os.windows_input import _INPUT

_MIN_GLIDE_DIST_PX = 4.0
_GLIDE_MIN_S = 0.18
_GLIDE_MAX_S = 0.42
_GLIDE_HZ = 75.0
_MAX_BEND_PX = 42.0

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_ABS_VIRTUAL_MOVE = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79


def normalize_virtual_desktop_coords(
    x: float, y: float, vx: int, vy: int, vw: int, vh: int
) -> tuple[int, int]:
    """Map virtual-desktop pixels ``(x, y)`` to Win32 ``SendInput`` absolute ``[0, 65535]``."""
    span_x = max(1, int(vw) - 1)
    span_y = max(1, int(vh) - 1)
    nx = round(((float(x) - float(vx)) * 65535.0) / float(span_x))
    ny = round(((float(y) - float(vy)) * 65535.0) / float(span_y))
    return (max(0, min(65535, nx)), max(0, min(65535, ny)))


def _virtual_desktop_rect(u32: Any) -> tuple[int, int, int, int]:
    if hasattr(u32, "GetSystemMetrics"):
        vx = int(u32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
        vy = int(u32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
        vw = int(u32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        vh = int(u32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
        if vw > 0 and vh > 0:
            return (vx, vy, vw, vh)
        pw, ph = int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))
        if pw > 0 and ph > 0:
            return (0, 0, pw, ph)
    return (0, 0, 1920, 1080)


def _send_atomic_mouse_move(
    u32: Any, wx: int, wy: int, tag: int, vrect: tuple[int, int, int, int]
) -> None:
    send_input = u32.SendInput
    if hasattr(send_input, "restype"):
        send_input.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        send_input.restype = ctypes.c_uint32
    nx, ny = normalize_virtual_desktop_coords(wx, wy, *vrect)
    inp = _INPUT()
    inp.type = INPUT_MOUSE
    inp.mi.dx = nx
    inp.mi.dy = ny
    inp.mi.mouseData = 0
    inp.mi.dwFlags = MOUSEEVENTF_ABS_VIRTUAL_MOVE
    inp.mi.time = 0
    inp.mi.dwExtraInfo = tag
    if int(send_input(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))) != 1:
        raise OSError(f"SendInput move ({wx}, {wy}) failed")


def _pointer_glides_disabled() -> bool:
    return (
        os.getenv("OPENDIVE_TEST_MODE") == "1"
        or os.getenv("OPENDIVE_INSTANT_POINTER") == "1"
        or "PYTEST_CURRENT_TEST" in os.environ
    )


def compute_glide_waypoints(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    *,
    instant: bool = False,
) -> list[tuple[int, int, float]]:
    """Return ``(ix, iy, delay_s)`` waypoints along a smooth human-like Bezier ease-in-out arc."""
    tx, ty = round(float(end_x)), round(float(end_y))
    sx, sy = float(start_x), float(start_y)
    dx, dy = float(tx) - sx, float(ty) - sy
    dist = math.hypot(dx, dy)
    if instant or _pointer_glides_disabled() or dist < _MIN_GLIDE_DIST_PX:
        return [(tx, ty, 0.0)]

    duration_s = max(_GLIDE_MIN_S, min(_GLIDE_MAX_S, _GLIDE_MIN_S + dist / 3600.0))
    steps = max(12, min(34, round(duration_s * _GLIDE_HZ)))
    step_delay = duration_s / float(steps)

    # Gentle perpendicular curve so movement feels like a real hand rather than a laser line.
    bend_mag = min(_MAX_BEND_PX, max(5.0, dist * 0.055))
    bend_sign = 1.0 if dx >= 0.0 else -1.0
    nx, ny = (-dy / dist) * bend_mag * bend_sign, (dx / dist) * bend_mag * bend_sign
    cx, cy = (sx + float(tx)) * 0.5 + nx, (sy + float(ty)) * 0.5 + ny

    waypoints: list[tuple[int, int, float]] = []
    for idx in range(1, steps + 1):
        t = idx / float(steps)
        # Cubic ease-in-out: gentle takeoff, fluid cruise, crisp landing on target.
        u = 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) * 0.5
        inv = 1.0 - u
        px = inv * inv * sx + 2.0 * inv * u * cx + u * u * float(tx)
        py = inv * inv * sy + 2.0 * inv * u * cy + u * u * float(ty)
        if idx == steps:
            waypoints.append((tx, ty, step_delay))
        else:
            waypoints.append((round(px), round(py), step_delay))
    return waypoints


def glide_cursor_windows(
    x: float | None,
    y: float | None,
    *,
    settle_s: float = 0.0,
    start_pos: tuple[float, float] | None = None,
    instant: bool = False,
    dpi_fn: Callable[[], Any] | None = None,
    user32: Any | None = None,
) -> None:
    """Smoothly glide the Windows pointer to ``(x, y)`` while tagging every step for MouseGuard."""
    if x is None or y is None:
        return
    (dpi_fn or ensure_windows_dpi_aware)()
    ix, iy = round(float(x)), round(float(y))
    u32 = user32 if user32 is not None else ctypes.windll.user32  # type: ignore[attr-defined]
    tag = ctypes.c_size_t(_mi.OPENDIVE_EVENT_TAG)

    if start_pos is not None:
        sx, sy = start_pos
    else:
        cur = _WinPoint()
        if u32.GetCursorPos(ctypes.byref(cur)):
            sx, sy = float(cur.x), float(cur.y)
        else:
            sw, sh = float(u32.GetSystemMetrics(0)), float(u32.GetSystemMetrics(1))
            sx, sy = (sw * 0.5, sh * 0.5) if sw >= 320 and sh >= 240 else (float(ix), float(iy))

    waypoints = compute_glide_waypoints(sx, sy, float(ix), float(iy), instant=instant)
    use_send_input = callable(getattr(u32, "SendInput", None))
    vrect = _virtual_desktop_rect(u32) if use_send_input else (0, 0, 1920, 1080)
    last_idx = len(waypoints) - 1
    for idx, (wx, wy, delay_s) in enumerate(waypoints):
        if idx > 0 and delay_s > 0.0:
            time.sleep(delay_s)
        if use_send_input:
            _send_atomic_mouse_move(u32, wx, wy, _mi.OPENDIVE_EVENT_TAG, vrect)
        else:
            if not u32.SetCursorPos(wx, wy):
                raise OSError(f"SetCursorPos({wx}, {wy}) failed")
            if idx < last_idx:
                u32.mouse_event(MOUSEEVENTF_MOVE, 0, 0, 0, tag)

    pt = _WinPoint()
    sleep_poll = use_send_input and not _pointer_glides_disabled()
    max_polls = (15 if sleep_poll else 2) if use_send_input else 1
    for attempt in range(max_polls):
        if not u32.GetCursorPos(ctypes.byref(pt)):
            raise OSError(f"GetCursorPos failed after move to ({ix}, {iy})")
        if abs(pt.x - ix) <= 4 and abs(pt.y - iy) <= 4:
            break
        if attempt + 1 < max_polls and sleep_poll:
            time.sleep(0.002)
    if abs(pt.x - ix) > 4 or abs(pt.y - iy) > 4:
        raise OSError(f"Cursor clipped to ({pt.x}, {pt.y}) instead of ({ix}, {iy})")
    if not use_send_input:
        u32.mouse_event(MOUSEEVENTF_MOVE, 0, 0, 0, tag)
    if settle_s > 0.0:
        time.sleep(settle_s)


def drag_between_windows(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    button: str = "left",
    abort_check: Callable[[], bool] | None = None,
    dpi_fn: Callable[[], Any] | None = None,
    user32: Any | None = None,
    instant: bool = False,
) -> tuple[bool, str]:
    """Smoothly press, drag along a human-like arc, and ALWAYS release the mouse button on Windows."""
    ix1, iy1, ix2, iy2 = round(float(x1)), round(float(y1)), round(float(x2)), round(float(y2))
    u32 = user32 if user32 is not None else ctypes.windll.user32  # type: ignore[attr-defined]
    tag = ctypes.c_size_t(_mi.OPENDIVE_EVENT_TAG)
    use_send_input = callable(getattr(u32, "SendInput", None))
    vrect = _virtual_desktop_rect(u32) if use_send_input else (0, 0, 1920, 1080)
    down_flag, up_flag = (0x0008, 0x0010) if button.strip().lower() == "right" else (0x0002, 0x0004)
    glide_cursor_windows(ix1, iy1, settle_s=0.0 if _pointer_glides_disabled() else 0.02, dpi_fn=dpi_fn, user32=u32, instant=instant)
    u32.mouse_event(down_flag, 0, 0, 0, tag)
    aborted = False
    try:
        if not (instant or _pointer_glides_disabled()):
            time.sleep(0.04)
        waypoints = compute_glide_waypoints(float(ix1), float(iy1), float(ix2), float(iy2), instant=instant)
        for idx, (wx, wy, delay_s) in enumerate(waypoints):
            if abort_check is not None and abort_check():
                aborted = True
                break
            if idx > 0 and delay_s > 0.0:
                time.sleep(delay_s)
            if use_send_input:
                _send_atomic_mouse_move(u32, wx, wy, _mi.OPENDIVE_EVENT_TAG, vrect)
            else:
                if not u32.SetCursorPos(wx, wy):
                    raise OSError(f"SetCursorPos({wx}, {wy}) failed during drag")
                u32.mouse_event(MOUSEEVENTF_MOVE, 0, 0, 0, tag)
        if not aborted and not (instant or _pointer_glides_disabled()):
            time.sleep(0.04)
    finally:
        u32.mouse_event(up_flag, 0, 0, 0, tag)
    if aborted:
        return (False, "Drag aborted")
    return (True, f"Dragged ({ix1}, {iy1}) to ({ix2}, {iy2})")


def drag_between_macos(
    *,
    src: Any,
    create_mouse: Callable[..., Any],
    post_tagged: Callable[[Any], None],
    cg_point_cls: Any,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    btn: str = "left",
    start_pos: tuple[float, float] | None = None,
    abort_check: Callable[[], bool] | None = None,
    instant: bool = False,
) -> tuple[bool, str]:
    """Smoothly press, drag (kCGEventLeft/RightMouseDragged), and ALWAYS release on macOS."""
    ix1, iy1, ix2, iy2 = round(float(x1)), round(float(y1)), round(float(x2)), round(float(y2))
    down_t, drag_t, up_t, mb = (3, 7, 4, 1) if btn.strip().lower() == "right" else (1, 6, 2, 0)
    glide_cursor_macos(
        src=src, create_mouse=create_mouse, post_tagged=post_tagged, cg_point_cls=cg_point_cls,
        x=float(ix1), y=float(iy1), start_pos=start_pos, instant=instant,
    )
    if ev_down := create_mouse(src, down_t, cg_point_cls(float(ix1), float(iy1)), mb):
        post_tagged(ev_down)
    last_x, last_y, aborted = ix1, iy1, False
    try:
        if not (instant or _pointer_glides_disabled()):
            time.sleep(0.04)
        waypoints = compute_glide_waypoints(float(ix1), float(iy1), float(ix2), float(iy2), instant=instant)
        for idx, (wx, wy, delay_s) in enumerate(waypoints):
            if abort_check is not None and abort_check():
                aborted = True
                break
            if idx > 0 and delay_s > 0.0:
                time.sleep(delay_s)
            if ev_drag := create_mouse(src, drag_t, cg_point_cls(float(wx), float(wy)), mb):
                post_tagged(ev_drag)
            last_x, last_y = wx, wy
        if not aborted and not (instant or _pointer_glides_disabled()):
            time.sleep(0.04)
    finally:
        if ev_up := create_mouse(src, up_t, cg_point_cls(float(last_x), float(last_y)), mb):
            post_tagged(ev_up)
    if aborted:
        return (False, "Drag aborted")
    return (True, f"Dragged ({ix1}, {iy1}) to ({ix2}, {iy2})")


def run_macos_drag_action(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    btn: str,
    event_ctx_fn: Callable[[], tuple[Any, Any, Any, Any]],
    post_tagged_fn: Callable[[Any, Any, Any, Any], None],
    cg_point_cls: Any,
    cursor_pos_fn: Callable[[], tuple[float, float] | None],
    abort_check: Callable[[], bool] | None = None,
) -> tuple[bool, str]:
    """Allocate a tagged CGEventSource, execute a smooth macOS drag, and release the source."""
    lib_cg, post, release, src = event_ctx_fn()
    if not src:
        return (False, "Failed to allocate macOS CGEventSource")
    create = _mi.bind_c_func(
        lib_cg, "CGEventCreateMouseEvent", [ctypes.c_void_p, ctypes.c_uint32, cg_point_cls, ctypes.c_uint32], ctypes.c_void_p
    )
    try:
        return drag_between_macos(
            src=src, create_mouse=create, post_tagged=lambda ev: post_tagged_fn(ev, lib_cg, post, release),
            cg_point_cls=cg_point_cls, x1=x1, y1=y1, x2=x2, y2=y2, btn=btn, start_pos=cursor_pos_fn(),
            abort_check=abort_check,
        )
    finally:
        release(src)


def glide_cursor_macos(
    *,
    src: Any,
    create_mouse: Callable[..., Any],
    post_tagged: Callable[[Any], None],
    cg_point_cls: Any,
    x: float,
    y: float,
    start_pos: tuple[float, float] | None = None,
    instant: bool = False,
) -> bool:
    """Smoothly glide the macOS pointer to ``(x, y)`` using tagged CGEventMouseMoved events."""
    sx, sy = start_pos if start_pos is not None else (float(x), float(y))
    waypoints = compute_glide_waypoints(sx, sy, float(x), float(y), instant=instant)
    posted_any = False
    for idx, (wx, wy, delay_s) in enumerate(waypoints):
        if idx > 0 and delay_s > 0.0:
            time.sleep(delay_s)
        if ev_mv := create_mouse(src, 5, cg_point_cls(float(wx), float(wy)), 0):
            post_tagged(ev_mv)
            posted_any = True
    return posted_any


def resolve_scroll_target_point(
    x: float | None,
    y: float | None,
    *,
    region: str | None = None,
    cursor_pos_fn: Callable[[], tuple[float, float] | None],
    screen_size_fn: Callable[[], tuple[float, float] | None],
    last_agent_click: tuple[float, float] | None = None,
    monitor_rect: tuple[float, float, float, float, float] | None = None,
    monitor_rect_fn: Callable[[float, float], tuple[float, float, float, float, float] | None] | None = None,
) -> tuple[float, float] | None:
    """Return target scroll coords, honoring explicit region and multi-monitor DPI-scaled bounds."""
    if x is not None and y is not None:
        return (float(x), float(y))
    pos = cursor_pos_fn()
    rect = monitor_rect
    if rect is None and monitor_rect_fn is not None and pos is not None:
        rect = monitor_rect_fn(float(pos[0]), float(pos[1]))
    if rect is not None:
        mx, my, mw, mh, raw_scale = (float(v) for v in rect)
        scale = max(0.5, raw_scale)
    else:
        size = screen_size_fn()
        if size is None or size[0] < 320 or size[1] < 240:
            return None
        mx, my, mw, mh, scale = 0.0, 0.0, float(size[0]), float(size[1]), 1.0
    if mw < 320.0 or mh < 240.0:
        return None

    norm_region = (region or "").strip().lower()
    if norm_region in {"center", "middle"}:
        return (round(mx + mw * 0.5, 1), round(my + mh * 0.5, 1))
    if norm_region == "left":
        return (round(mx + mw * 0.25, 1), round(my + mh * 0.5, 1))
    if norm_region == "right":
        return (round(mx + mw * 0.75, 1), round(my + mh * 0.5, 1))

    if pos is None:
        return None
    cx, cy = float(pos[0]), float(pos[1])
    lx, ly = cx - mx, cy - my
    near_last_click = (
        last_agent_click is not None
        and abs(cx - last_agent_click[0]) <= 36.0 * scale
        and abs(cy - last_agent_click[1]) <= 36.0 * scale
    )
    in_chrome_or_edge = (
        ly < 150.0 * scale
        or ly > mh - 85.0 * scale
        or lx < 24.0 * scale
        or lx > mw - 24.0 * scale
    )
    in_agent_left_sidebar = near_last_click and lx < max(260.0 * scale, mw * 0.22)
    # Escape browser top-right popups/flyouts (Media Controls, extensions, downloads) and right panels.
    in_agent_top_right_flyout = near_last_click and lx > mw * 0.60 and ly < mh * 0.62
    in_agent_right_sidebar = near_last_click and lx > mw * 0.78
    in_agent_top_left_popup = near_last_click and lx < mw * 0.35 and ly < mh * 0.45
    if (
        in_chrome_or_edge
        or in_agent_left_sidebar
        or in_agent_top_right_flyout
        or in_agent_right_sidebar
        or in_agent_top_left_popup
    ):
        return (round(mx + mw * 0.5, 1), round(my + mh * 0.5, 1))
    return None


def safe_dismiss_popup_if_escaped(escaped_flyout: bool) -> None:
    """Reserved hook; hovering to page center already redirects Windows/macOS wheel events."""
    with contextlib.suppress(Exception):
        _ = escaped_flyout


__all__ = [
    "INPUT_MOUSE",
    "MOUSEEVENTF_ABSOLUTE",
    "MOUSEEVENTF_ABS_VIRTUAL_MOVE",
    "MOUSEEVENTF_MOVE",
    "MOUSEEVENTF_VIRTUALDESK",
    "compute_glide_waypoints",
    "drag_between_macos",
    "drag_between_windows",
    "glide_cursor_macos",
    "glide_cursor_windows",
    "normalize_virtual_desktop_coords",
    "resolve_scroll_target_point",
    "run_macos_drag_action",
]
