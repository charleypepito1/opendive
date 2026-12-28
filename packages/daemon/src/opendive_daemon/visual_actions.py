"""Stateless native OS action dispatcher for ``VisualActionExecutor``."""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.diag_log import log_diag
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.base import OSAdapter
from opendive_os.browser_prefs import ResolvedBrowser, resolve_effective_browser
from opendive_os.native_actions import (
    click_point,
    drag_points,
    move_pointer,
    press_hotkey,
    scroll_with_focus_restore,
    slow_scroll,
)
from opendive_os.tab_switcher import focus_browser_tab, surface_macos_browser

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
        if logical_xy is not None:
            if not (click_res := _ve_fn("click_point", click_point)(logical_xy[0], logical_xy[1])).ok:
                return (False, click_res.message)
            time.sleep(0.08)
        if adapter is None:
            return (False, "No OSAdapter available to type text")
        text = step.text or ""
        if "\n" in text:
            lines = text.replace("\r\n", "\n").split("\n")
            fast_cgevent = False
            for idx, line in enumerate(lines):
                if line:
                    if fast_cgevent and sys.platform == "darwin" and getattr(adapter, "_text_injector", "stub") is None:
                        from opendive_os.macos_input import inject_text_macos

                        res = inject_text_macos(line, skip_ax=True)
                    else:
                        res = adapter.inject_text(line)
                        if res.ok and res.data.get("tier") == "3b_cgevent":
                            fast_cgevent = True
                    if not res.ok:
                        return (False, res.message)
                if idx + 1 < len(lines):
                    _ve_fn("press_hotkey", press_hotkey)("enter")
                    time.sleep(0.015)
            if step.submit:
                _ve_fn("press_hotkey", press_hotkey)("enter")
            preview = text.replace("\n", " / ")[:48]
            return (True, f"Typed {len(lines)} lines: '{preview}'")
        res = adapter.inject_text(text)
        if res.ok and step.submit:
            time.sleep(0.08)
            _ve_fn("press_hotkey", press_hotkey)("enter")
        return (res.ok, f"Typed '{text[:40]}'" if res.ok else res.message)
    if act == "press":
        if logical_xy is not None:
            if not (click_res := _ve_fn("click_point", click_point)(logical_xy[0], logical_xy[1])).ok:
                return (False, click_res.message)
            time.sleep(0.08)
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
        if not r.ok:
            return (False, r.message)
        from opendive_router.structured_router import scrub_secrets

        clip_txt = scrub_secrets(str((r.data or {}).get("text") or "").strip())[:800]
        return (True, f"Clipboard content: {clip_txt}" if clip_txt else "Clipboard is empty")
    if act == "remember":
        note = (step.text or step.memo or step.label or "").strip()
        return (True, f"Remembered: {note[:120]}" if note else "Remembered note")
    return (True, step.reasoning or act)


async def fetch_live_browser_tab(browser_bridge: Any | None, *, safety: Any, probe: Any) -> tuple[str, str]:
    """Fetch live active browser tab ``(title, url)`` via Browser Bridge in ~10 ms (best-effort)."""
    if browser_bridge is None or not getattr(browser_bridge, "is_connected", False):
        return ("", "")
    with contextlib.suppress(Exception):
        res = await browser_bridge.call("get_active_tab", {}, timeout_s=0.20, safety=safety, probe=probe)
        if isinstance(res, dict):
            return (str(res.get("title") or "").strip(), str(res.get("url") or "").strip())
    return ("", "")


def _focus_opened_browser(adapter: OSAdapter | None, pref: ResolvedBrowser | None = None) -> None:
    chosen = pref or resolve_effective_browser()
    if sys.platform == "darwin":
        surface_macos_browser(chosen.bundle_id or None)
    elif sys.platform == "win32" and adapter is not None:
        candidates = (chosen.name, "Brave", "Chrome", "Edge", "Firefox")
        for browser in dict.fromkeys(b for b in candidates if b):
            with contextlib.suppress(Exception):
                if adapter.focus_app(browser).ok:
                    return


async def execute_open_url_turbo(
    raw_url: str, *, browser_bridge: Any | None, adapter: OSAdapter | None, safety: Any, probe: Any, steal_focus: bool = True
) -> tuple[bool, str]:
    """Open URL in the user's preferred/default browser (respecting ``steal_focus=False`` for co-work)."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return (False, "Missing URL")
    target_url = cleaned if cleaned.lower().startswith(("http://", "https://")) else f"https://{cleaned}"
    pref = resolve_effective_browser()
    if pref.source == "user_override" and sys.platform == "darwin" and pref.bundle_id:
        cmd = ["open", "-g", "-b", pref.bundle_id, target_url] if not steal_focus else ["open", "-b", pref.bundle_id, target_url]
        proc = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True, check=False, timeout=4.0,
        )
        if proc.returncode == 0:
            if steal_focus:
                await asyncio.to_thread(_focus_opened_browser, adapter, pref)
            _ve_fn("log_diag", log_diag)("visual_open_url: ok=True via=preferred_browser")
            return (True, f"Opened {target_url} in {pref.name}")
    if browser_bridge is not None and getattr(browser_bridge, "is_connected", False):
        with contextlib.suppress(Exception):
            res = await browser_bridge.call("open_url", {"url": target_url, "active": steal_focus}, timeout_s=0.75, safety=safety, probe=probe)
            if isinstance(res, dict) and res.get("ok") is not False:
                if steal_focus:
                    await asyncio.to_thread(_focus_opened_browser, adapter, pref)
                _ve_fn("log_diag", log_diag)("visual_open_url: ok=True via=browser_bridge")
                return (True, f"Opened {target_url}")
    if adapter is None:
        return (False, "Missing OSAdapter")
    r = await asyncio.to_thread(adapter.open_url, target_url)
    if r.ok and sys.platform != "darwin":
        await asyncio.to_thread(_focus_opened_browser, adapter, pref)
    _ve_fn("log_diag", log_diag)(f"visual_open_url: ok={r.ok}")
    return (r.ok, f"Opened {target_url}" if r.ok else r.message)


def build_screen_diagnosis_note(
    *, action: str, desc: str, changed: bool, goal: str, live_url: str = "", live_title: str = ""
) -> str | None:
    """Emit a situational diagnosis prompt when an action fails or lands on an unexpected page."""
    url_l, goal_l = (live_url or "").strip().lower(), (goal or "").strip().lower()
    is_search_detour = (
        action in {"type", "press", "open_url"}
        and ("google.com/search" in url_l or "search.brave.com/search" in url_l or "bing.com/search" in url_l or "duckduckgo.com/?q=" in url_l)
        and "search" not in goal_l
        and "google" not in goal_l
    )
    if is_search_detour:
        where = f"'{live_title[:60]}' ({live_url[:80]})" if live_title else live_url[:80]
        return (
            f"[SCREEN DIAGNOSIS: '{desc[:80]}' landed on a web search page {where} instead of the target site. "
            "Look at THIS screenshot first: if the target link/result is already visible on screen, CLICK it directly instead of re-typing the URL!]"
        )
    if action == "focus_app" and "already focused" in (desc or "").lower():
        return (
            f"[APP ALREADY FOCUSED: {desc[:90]}. Do NOT call focus_app again! "
            "Interact directly with the visible screen (click, zoom, type, press, scroll) or ask_user.]"
        )
    if not changed and action in {"open_url", "open_app", "focus_app", "focus_tab", "type", "press"}:
        where = f" (currently on '{live_title[:50]}' | {live_url[:60]})" if (live_title or live_url) else ""
        return (
            f"[SCREEN DIAGNOSIS: '{desc[:80]}' produced NO visual change{where}. "
            "Check WHERE you are on the current screenshot and WHY it didn't work before retrying - use a visible link/tab/shortcut on screen if available.]"
        )
    return None


__all__ = ["build_screen_diagnosis_note", "execute_open_url_turbo", "execute_visual_action", "fetch_live_browser_tab"]
