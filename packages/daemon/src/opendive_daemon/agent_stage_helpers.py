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
    tiny_router = getattr(loop, "tiny_router", None)
    use_tiny_router = tiny_router is not None and getattr(tiny_router, "enabled", False)
    # When local tiny router is active (and no explicit System-1 planner was injected), skip redundant
    # cloud System-1 inside Direct-Hit so literal Direct-Hit (<20ms) -> local TinyRouter (~250ms, $0) -> Vision!
    sys1 = (
        loop._system1_planner
        if loop._system1_planner is not None
        else (None if use_tiny_router else (v_planner if (use_vision and isinstance(v_planner, VisualPlannerClient)) else None))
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
    if dh_res is not None:
        return (dh_res, v37_esc, active_probe)

    if use_tiny_router and tiny_router is not None:
        from opendive_daemon.fastpath_guards import (
            decompose_multi_step_plan,
            is_interactive_game_goal,
        )
        from opendive_daemon.gbuffer_live import refresh_gbuffer_for_visual_step

        if not is_interactive_game_goal(utterance) and len(decompose_multi_step_plan(utterance)) < 2:
            snap = loop.desktop_gbuffer.snapshot()
            spec = getattr(loop, "speculative_capture", None)
            if not snap.elements and spec is not None and hasattr(spec, "peek_fresh"):
                fresh = spec.peek_fresh()
                if fresh is not None and getattr(fresh, "base_img", None) is not None:
                    await refresh_gbuffer_for_visual_step(
                        gbuffer=loop.desktop_gbuffer,
                        probe=active_probe,
                        active_app=active_probe.active_app or "",
                        config=loop.config,
                        adapter=loop._adapter,
                        win_native_rpc=loop.win_native_rpc,
                        browser_bridge=getattr(loop, "browser_bridge", None),
                        image=fresh.base_img,
                        window_bounds=fresh.captured.window_bounds,
                        visual_redactor_ready=bool(getattr(loop, "visual_redactor_ready", False)),
                    )
                    snap = loop.desktop_gbuffer.snapshot()
            tr_res = await tiny_router.try_route_and_execute(
                utterance,
                active_probe,
                gbuffer=loop.desktop_gbuffer,
                snap=snap,
                config=loop.config,
                adapter=loop._adapter,
                win_native_rpc=loop.win_native_rpc,
                mode=mode,
                emit=loop._emit,
            )
            if tr_res is not None:
                return (tr_res, None, active_probe)

    return (dh_res, v37_esc, active_probe)


__all__ = ["ensure_visual_planner_async", "run_direct_hit_stage_for_loop"]
