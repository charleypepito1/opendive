"""Desktop AX/UIA and Playwright DOM observation helper for LiveAgentLoop."""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING, Any

from opendive_daemon.agent_backends import ObservationSnapshot
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_os.win_native_rpc import UiaNode
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe

if TYPE_CHECKING:
    from opendive_daemon.agent_loop import LiveAgentLoop

_UIA_ROLE_MAP: dict[int, str] = {
    50000: "button", 50002: "checkbox", 50003: "combobox", 50004: "textbox", 50005: "link",
    50007: "listitem", 50011: "menuitem", 50013: "radio", 50015: "slider", 50019: "tab",
}


def _uia_node_role(node: UiaNode) -> str:
    if node.control_type in _UIA_ROLE_MAP:
        return _UIA_ROLE_MAP[node.control_type]
    if node.supports_invoke:
        return "button"
    return "textbox" if (node.supports_value or node.supports_legacy_value) else "control"


def _extract_pid(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None
    for key in ("pid", "process_id", "owner_pid"):
        raw = payload.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
    return None


async def observe_desktop_snapshot(
    loop: LiveAgentLoop,
    probe: ContextProbe,
    *,
    prefer_browser: bool = False,
    mode: ev.ExecutionMode | None = None,
) -> ObservationSnapshot:
    """Capture and prune active desktop AX tree (or attached browser DOM) into ``#1..#N``."""
    t0 = time.perf_counter()
    eff_mode = mode if mode is not None else loop.config.safety.execution_mode
    if eff_mode == ev.ExecutionMode.BACKGROUND and loop.win_native_rpc is not None and not prefer_browser:
        with contextlib.suppress(Exception):
            uia_res = await asyncio.to_thread(loop.win_native_rpc.uia_snapshot, max_nodes=loop.config.mcp.max_tree_nodes)
            if uia_res.ok and uia_res.nodes:
                lines = [f"App: {probe.active_app or 'windows'}", f"Window: {probe.active_window_title or 'hwnd:' + str(uia_res.hwnd)}"]
                node_bounds: list[ev.ScreenRect] = []
                for node in uia_res.nodes:
                    label = "[REDACTED]" if node.is_password else (node.name or node.automation_id or node.id)
                    bx, by, bw, bh = node.bounds
                    if bw > 0 and bh > 0:
                        node_bounds.append(ev.ScreenRect(x=float(bx), y=float(by), width=float(bw), height=float(bh)))
                    dis = " [disabled]" if not node.is_enabled else ""
                    lines.append(f'- {_uia_node_role(node)} "{label}" [ref={node.automation_id or node.id}] bounds=({bx},{by},{bw},{bh}){dis}')
                snap = prune_ax_snapshot("\n".join(lines), max_tokens=loop.config.mcp.max_ax_tokens, max_nodes=loop.config.mcp.max_tree_nodes)
                bounds = node_bounds or [e.bounds for e in snap.elements.values() if e.bounds is not None]
                loop.last_observed_bounds = bounds
                return ObservationSnapshot(source="ax", snapshot=snap, bounds=bounds, observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=probe.active_app or None, owner_pid=None)
    use_playwright = prefer_browser or (loop._is_browser_probe(probe) and loop.config.mcp.browser_mode in {"extension", "cdp"})
    if use_playwright and (pw := await loop._ensure_playwright()) is not None:
        with contextlib.suppress(Exception):
            snap = await pw.snapshot()
            bounds = [e.bounds for e in snap.elements.values() if e.bounds is not None]
            loop.last_observed_bounds = bounds
            return ObservationSnapshot(source="dom", snapshot=snap, bounds=bounds, observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=probe.active_app or None, owner_pid=None)
    ocu = await loop._ensure_ocu()
    if ocu is not None:
        target_app = probe.active_app or ""
        target_pid: int | None = None
        if not target_app or any(tok in target_app.lower() for tok in ("opendive", "overlay")):
            with contextlib.suppress(Exception):
                open_apps = await ocu.list_apps()
                utt_l = probe.utterance.lower()
                for item in open_apps:
                    name = str(item.get("name") or item.get("app_name") or "").strip()
                    title = str(item.get("title") or "").strip()
                    if name and (name.lower() in utt_l or (title and any(w in title.lower() for w in utt_l.split() if len(w) > 3))):
                        target_app, target_pid = name, _extract_pid(item)
                        break
                if (not target_app or "opendive" in target_app.lower()) and open_apps:
                    for item in open_apps:
                        name = str(item.get("name") or item.get("app_name") or "").strip()
                        if name and "opendive" not in name.lower():
                            target_app, target_pid = name, _extract_pid(item)
                            break
        if target_app:
            with contextlib.suppress(Exception):
                state = await ocu.get_app_state(target_app)
                if target_pid is None:
                    target_pid = _extract_pid(state.raw.structured_content)
                bounds = list(state.bounds) + [e.bounds for e in state.snapshot.elements.values() if e.bounds is not None]
                loop.last_observed_bounds = bounds
                return ObservationSnapshot(source="ax", snapshot=state.snapshot, bounds=bounds, observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=target_app, owner_pid=target_pid)
    fallback_text = f"App: {probe.active_app or 'unknown'}\nWindow: {probe.active_window_title or 'unknown'}\nURL: {probe.active_url or 'none'}"
    snap = prune_ax_snapshot(fallback_text, max_tokens=loop.config.mcp.max_ax_tokens)
    return ObservationSnapshot(source="empty", snapshot=snap, bounds=[], observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=probe.active_app or None, owner_pid=None)
