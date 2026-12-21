"""Stateless native OS action dispatcher for ``VisualActionExecutor``."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.diag_log import log_diag
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.base import OSAdapter
from opendive_os.native_actions import (
    click_point,
    drag_points,
    move_pointer,
    press_hotkey,
    scroll_with_focus_restore,
    slow_scroll,
)
from opendive_os.tab_switcher import focus_browser_tab

_CLICK_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click"})


def _ve_fn(name: str, default: Any) -> Any:
    ve = sys.modules.get("opendive_daemon.visual_executor")
    return getattr(ve, name, default) if ve is not None else default


def execute_visual_action(
    step: VisualPlanStep,
    *,
    logical_xy: tuple[float, float] | None,
    end_xy: tuple[float, float] | None = None,
    adapter: OSAdapter | None,
    abort_check: Callable[[], bool] | None,
) -> tuple[bool, str]:
    """Execute one grounded ``VisualPlanStep`` via native OS adapters."""
    act = step.action
    if act in _CLICK_ACTIONS:
        if logical_xy is None:
            return (False, f"Vision planner omitted (x, y) for {act}")
        r = _ve_fn("click_point", click_point)(
            logical_xy[0],
            logical_xy[1],
            button="right" if act == "right_click" else "left",
            clicks=2 if act == "double_click" else 1,
        )
        return (r.ok, f"{act} {step.label or r.message}".strip())
    if act == "drag":
        if logical_xy is None or end_xy is None:
            return (False, "Vision planner omitted start (x, y) or destination (end_x, end_y) for drag")
        r = _ve_fn("drag_points", drag_points)(logical_xy[0], logical_xy[1], end_xy[0], end_xy[1], abort_check=abort_check)
        return (r.ok, f"drag {step.label or r.message}".strip() if r.ok else r.message)
    if act == "move":
        if logical_xy is None:
            return (False, "Vision planner omitted (x, y) for move")
        r = _ve_fn("move_pointer", move_pointer)(logical_xy[0], logical_xy[1])
        return (r.ok, f"move {step.label or r.message}".strip() if r.ok else r.message)
    if act == "type":
        if logical_xy is not None and not (click_res := _ve_fn("click_point", click_point)(logical_xy[0], logical_xy[1])).ok:
            return (False, click_res.message)
        if adapter is None:
            return (False, "No OSAdapter available to type text")
        text, res = step.text or "", adapter.inject_text(step.text or "")
        if res.ok and step.submit:
            _ve_fn("press_hotkey", press_hotkey)("enter")
        return (res.ok, f"Typed '{text[:40]}'" if res.ok else res.message)
    if act == "press":
        r = _ve_fn("press_hotkey", press_hotkey)(step.text or "")
        return (r.ok, r.message)
    if act == "scroll":
        r = _ve_fn("scroll_with_focus_restore", scroll_with_focus_restore)(
            step.direction or "down",
            int(step.amount or 360),
            x=logical_xy[0] if logical_xy else None,
            y=logical_xy[1] if logical_xy else None,
        )
        return (r.ok, r.message)
    if act == "slow_scroll":
        r = _ve_fn("slow_scroll", slow_scroll)(step.direction or "down", steps=int(step.amount or 12), abort_check=abort_check)
        return (r.ok, r.message)
    if act == "open_url":
        if adapter is None or not step.text:
            return (False, "Missing URL or OSAdapter")
        raw_url = step.text.strip()
        target_url = raw_url if raw_url.lower().startswith(("http://", "https://")) else f"https://{raw_url}"
        r = adapter.open_url(target_url)
        _ve_fn("log_diag", log_diag)(f"visual_open_url: ok={r.ok}")
        return (r.ok, f"Opened {target_url}" if r.ok else r.message)
    if act == "focus_tab":
        r = _ve_fn("focus_browser_tab", focus_browser_tab)(step.text or step.label)
        return (r.ok, r.message)
    if act in {"open_app", "focus_app", "window_manage"}:
        if act == "window_manage":
            return _v36.execute_window_manage_action(step.text or "minimize", step.label or "", adapter)
        return _v36.execute_app_switch_action(act, step.text or step.label or "", adapter)
    if act == "read_clipboard":
        if adapter is None:
            return (False, "No OSAdapter available to read clipboard")
        r = adapter.clipboard_read()
        return (r.ok, f"Clipboard content: {(r.message or '').strip()[:800]}" if r.ok else r.message)
    return (True, step.reasoning or act)


__all__ = ["execute_visual_action"]
