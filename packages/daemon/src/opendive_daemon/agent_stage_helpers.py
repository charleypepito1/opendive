"""Stage-level helpers for ``LiveAgentLoop`` (async vision resolution & cross-app focus handoff)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from opendive_daemon import v37_runtime_wiring as _v37
from opendive_daemon.agent_backends import AgentRunResult
from opendive_mcp.foveated_escalation import EscalationDecision
from opendive_mcp.visual_planner import VisualPlannerClient
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import ExecutionMode


async def ensure_visual_planner_async(
    loop: Any,
    *,
    use_vision: bool,
    builder_fn: Callable[..., VisualPlannerClient | None],
) -> VisualPlannerClient | None:
    """Resolve and cache ``loop._visual_planner`` off the asyncio event loop."""
    if not use_vision:
        return None
    if loop._visual_planner is not None:
        return loop._visual_planner
    if loop._planner_explicit:
        return None
    v_planner = await asyncio.to_thread(builder_fn, loop.config, probe_local=True)
    if v_planner is not None:
        loop._visual_planner = v_planner
    return v_planner


async def run_direct_hit_stage_for_loop(
    loop: Any,
    utterance: str,
    probe: ContextProbe,
    *,
    use_vision: bool,
    v_planner: VisualPlannerClient | None,
    mode: ExecutionMode,
    human_approved: bool,
) -> tuple[AgentRunResult | None, EscalationDecision | None, ContextProbe]:
    """Run Direct-Hit / System-1 stage while propagating cross-app focus and clearing stale capture."""
    active_probe = probe

    def _on_focus_changed(new_probe: ContextProbe) -> None:
        nonlocal active_probe
        active_probe = new_probe
        if getattr(loop, "speculative_capture", None) is not None:
            loop.speculative_capture.clear()

    from opendive_daemon.gbuffer_live import fetch_live_dom_elements

    dom_elems = await fetch_live_dom_elements(
        getattr(loop, "browser_bridge", None),
        active_app=active_probe.active_app or "",
        safety=loop.config.safety,
        probe=active_probe,
        timeout_s=0.14,
    )
    sys1 = loop._system1_planner or (
        v_planner if (use_vision and isinstance(v_planner, VisualPlannerClient)) else None
    )
    dh_res, v37_esc = await _v37.try_direct_hit_stage(
        utterance,
        probe,
        gbuffer=loop.desktop_gbuffer,
        resolver=loop.direct_hit_resolver,
        config=loop.config,
        adapter=loop._adapter,
        win_native_rpc=loop.win_native_rpc,
        dom_elements=dom_elems,
        mode=mode,
        human_approved=human_approved,
        emit=loop._emit,
        system1_planner=sys1,
        on_focus_changed=_on_focus_changed,
    )
    return (dh_res, v37_esc, active_probe)


__all__ = ["ensure_visual_planner_async", "run_direct_hit_stage_for_loop"]
