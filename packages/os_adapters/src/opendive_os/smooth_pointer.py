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

_MIN_GLIDE_DIST_PX = 4.0
_GLIDE_MIN_S = 0.18
_GLIDE_MAX_S = 0.42
_GLIDE_HZ = 75.0
_MAX_BEND_PX = 42.0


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
    last_idx = len(waypoints) - 1
    for idx, (wx, wy, delay_s) in enumerate(waypoints):
        if idx > 0 and delay_s > 0.0:
            time.sleep(delay_s)
        if not u32.SetCursorPos(wx, wy):
            raise OSError(f"SetCursorPos({wx}, {wy}) failed")
        if idx < last_idx:
            # Tagged 0-delta move re-anchors WH_MOUSE_LL MouseGuard at each intermediate glide step.
            u32.mouse_event(0x0001, 0, 0, 0, tag)

    pt = _WinPoint()
    if not u32.GetCursorPos(ctypes.byref(pt)):
        raise OSError(f"GetCursorPos failed after SetCursorPos({ix}, {iy})")
    if abs(pt.x - ix) > 4 or abs(pt.y - iy) > 4:
        raise OSError(f"Cursor clipped to ({pt.x}, {pt.y}) instead of ({ix}, {iy})")
    u32.mouse_event(0x0001, 0, 0, 0, tag)
    if settle_s > 0.0:
        time.sleep(settle_s)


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
) -> tuple[float, float] | None:
    """Return target scroll coords, honoring explicit region and escaping chrome/flyout popups."""
    if x is not None and y is not None:
        return (float(x), float(y))
    size = screen_size_fn()
    if size is None or size[0] < 320 or size[1] < 240:
        return None
    sw, sh = float(size[0]), float(size[1])

    norm_region = (region or "").strip().lower()
    if norm_region in {"center", "middle"}:
        return (round(sw * 0.5, 1), round(sh * 0.5, 1))
    if norm_region == "left":
        return (round(sw * 0.25, 1), round(sh * 0.5, 1))
    if norm_region == "right":
        return (round(sw * 0.75, 1), round(sh * 0.5, 1))

    pos = cursor_pos_fn()
    if pos is None:
        return None
    cx, cy = float(pos[0]), float(pos[1])
    near_last_click = (
        last_agent_click is not None
        and abs(cx - last_agent_click[0]) <= 36.0
        and abs(cy - last_agent_click[1]) <= 36.0
    )
    in_chrome_or_edge = cy < 150.0 or cy > sh - 85.0 or cx < 24.0 or cx > sw - 24.0
    in_agent_left_sidebar = near_last_click and cx < max(260.0, sw * 0.22)
    # Escape browser top-right popups/flyouts (Media Controls, extensions, downloads) and right panels.
    in_agent_top_right_flyout = near_last_click and cx > sw * 0.60 and cy < sh * 0.62
    in_agent_right_sidebar = near_last_click and cx > sw * 0.78
    in_agent_top_left_popup = near_last_click and cx < sw * 0.35 and cy < sh * 0.45
    if (
        in_chrome_or_edge
        or in_agent_left_sidebar
        or in_agent_top_right_flyout
        or in_agent_right_sidebar
        or in_agent_top_left_popup
    ):
        return (round(sw * 0.5, 1), round(sh * 0.5, 1))
    return None


def safe_dismiss_popup_if_escaped(escaped_flyout: bool) -> None:
    """Reserved hook; hovering to page center already redirects Windows/macOS wheel events."""
    with contextlib.suppress(Exception):
        _ = escaped_flyout


__all__ = [
    "compute_glide_waypoints",
    "glide_cursor_macos",
    "glide_cursor_windows",
    "resolve_scroll_target_point",
]
