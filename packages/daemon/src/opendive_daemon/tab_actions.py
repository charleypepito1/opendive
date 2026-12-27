"""Smart browser tab switching & existing-tab reuse across MV3 bridge and OS adapters."""

from __future__ import annotations

import asyncio
import contextlib
import re
import sys
from typing import Any
from urllib.parse import urlparse

from opendive_os.tab_switcher import focus_browser_tab, step_browser_tab, surface_macos_browser
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig

_EXPLICIT_NEW_TAB_RE = re.compile(r"\b(?:new\s+tab|another\s+tab|new\s+window|in\s+a\s+new)\b", re.IGNORECASE)


def is_bare_site_open(url: str, utterance: str = "") -> str | None:
    """Return normalized host (e.g. ``youtube.com``) when opening a bare site home without asking for a new tab."""
    if _EXPLICIT_NEW_TAB_RE.search(utterance or ""):
        return None
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        return None
    host = parsed.netloc.lower().removeprefix("www.")
    return host or None


def _pick_unique_query(target: dict[str, Any], all_tabs: list[dict[str, Any]]) -> tuple[str, bool]:
    """Return ``(query, is_unique)`` so ``focus_tab(query)`` matches ``target`` even on unloaded MV3 extensions."""
    tid = target.get("id")
    for field in ("url", "title"):
        cand = str(target.get(field) or "").strip()
        if not cand:
            continue
        low = cand.lower()
        hits = [
            t for t in all_tabs
            if low in str(t.get("title") or "").lower() or low in str(t.get("url") or "").lower()
        ]
        if len(hits) == 1 and hits[0].get("id") == tid:
            return cand, True
    return str(target.get("url") or target.get("title") or "").strip(), False


async def _activate_bridge_tab(
    bridge: Any,
    target: dict[str, Any],
    all_tabs: list[dict[str, Any]],
    *,
    prefer_other: bool,
    safety: SafetyConfig,
    probe: ContextProbe | None,
    must_be_visible: bool,
    direction: str = "",
) -> tuple[bool, str] | None:
    unique_q, is_unique = _pick_unique_query(target, all_tabs)
    params: dict[str, Any] = {"query": unique_q, "prefer_other": prefer_other}
    if target.get("id") is not None:
        params["tabId"] = target["id"]
    if direction:
        params["direction"] = direction
    if is_unique or not prefer_other:
        res = await bridge.call("focus_tab", params, safety=safety, probe=probe)
        if res.get("focused"):
            # Guard against older extension builds that ignore tabId and focus the first duplicate URL tab.
            got_id = (res.get("tab") or {}).get("id") if isinstance(res.get("tab"), dict) else None
            if got_id is None or target.get("id") is None or got_id == target.get("id"):
                if must_be_visible and sys.platform == "darwin":
                    await asyncio.to_thread(surface_macos_browser)
                title = str(res.get("title") or target.get("title") or unique_q).strip()
                return (True, f"Switched to tab '{title}'")
    # Duplicate URL/title fallback when an older extension ignores tabId: use native index-based tab switching.
    if direction in {"next", "prev"}:
        step_res = await asyncio.to_thread(step_browser_tab, direction)
        if step_res.ok:
            return (True, step_res.message)
    if unique_q:
        os_res = await asyncio.to_thread(focus_browser_tab, unique_q, prefer_other=prefer_other)
        if os_res.ok:
            return (True, os_res.message)
    return None


async def switch_tab_via_bridge(
    bridge: Any,
    *,
    command: str = "",
    query: str = "",
    prefer_other: bool = False,
    safety: SafetyConfig,
    probe: ContextProbe | None,
    must_be_visible: bool = True,
) -> tuple[bool, str] | None:
    """Switch tabs accurately via MV3 ``list_tabs`` + ``focus_tab`` (never a no-op on the active tab)."""
    if bridge is None or not bridge.is_connected:
        return None
    try:
        listed = await bridge.call("list_tabs", {}, safety=safety, probe=probe)
    except Exception:
        listed = {}
    tabs = [t for t in (listed.get("tabs") or []) if isinstance(t, dict)]
    if not tabs:
        return None

    if command in {"next_tab", "prev_tab"}:
        active_tab = next((t for t in tabs if t.get("active")), None)
        win_id = active_tab.get("windowId") if active_tab is not None else None
        win_tabs = [t for t in tabs if win_id is None or t.get("windowId") == win_id] or tabs
        if len(win_tabs) < 2:
            # Fall back across all windows if current window only has 1 tab.
            win_tabs = tabs
        if len(win_tabs) < 2:
            return (False, "Only one browser tab is open")
        active_idx = next((i for i, t in enumerate(win_tabs) if t.get("active")), 0)
        delta = 1 if command == "next_tab" else -1
        target = win_tabs[(active_idx + delta) % len(win_tabs)]
        direction = "next" if command == "next_tab" else "prev"
        return await _activate_bridge_tab(
            bridge, target, tabs, prefer_other=True, safety=safety, probe=probe,
            must_be_visible=must_be_visible, direction=direction,
        )

    q = query.strip().lower()
    if not q:
        return None
    matches = [
        t for t in tabs
        if q in str(t.get("title") or "").lower() or q in str(t.get("url") or "").lower()
    ]
    if not matches:
        return None
    active_win = next((t.get("windowId") for t in tabs if t.get("active")), None)
    inactive = [t for t in matches if not t.get("active")]
    if prefer_other or (len(matches) > 1 and any(t.get("active") for t in matches)):
        if not inactive:
            return None
        same_win = [t for t in inactive if active_win is not None and t.get("windowId") == active_win]
        target = same_win[0] if same_win else inactive[0]
        return await _activate_bridge_tab(
            bridge, target, tabs, prefer_other=True, safety=safety, probe=probe, must_be_visible=must_be_visible,
        )
    target = matches[0]
    return await _activate_bridge_tab(
        bridge, target, tabs, prefer_other=False, safety=safety, probe=probe, must_be_visible=must_be_visible,
    )


async def open_or_focus_site_via_bridge(
    bridge: Any,
    *,
    url: str,
    utterance: str = "",
    safety: SafetyConfig,
    probe: ContextProbe | None,
    must_be_visible: bool = True,
) -> tuple[bool, str] | None:
    """Focus an already-open tab for bare site opens ('open youtube') instead of creating duplicates."""
    if bridge is None or not bridge.is_connected:
        return None
    host = is_bare_site_open(url, utterance)
    if host is not None:
        with contextlib.suppress(Exception):
            reused = await switch_tab_via_bridge(
                bridge, query=host, prefer_other=False, safety=safety, probe=probe, must_be_visible=must_be_visible,
            )
            if reused is not None and reused[0]:
                return reused
    await bridge.call("open_url", {"url": url}, safety=safety, probe=probe)
    if must_be_visible and sys.platform == "darwin":
        await asyncio.to_thread(surface_macos_browser)
    return (True, f"Opened {url} via Turbo Browser")


__all__ = [
    "is_bare_site_open",
    "open_or_focus_site_via_bridge",
    "switch_tab_via_bridge",
]
