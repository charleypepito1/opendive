"""Deterministic $0 replay executor for compiled multi-step workflows."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.agent_backends import AgentRunResult
from opendive_os import native_actions as _na
from opendive_os.base import OSAdapter
from opendive_protocol import events as _ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionTier
from opendive_router import safety_gate as _sg

if TYPE_CHECKING:
    from opendive_daemon.workflow_compiler import CompiledStep, CompiledWorkflow


def _fill_param(text: str, params: Mapping[str, str]) -> str:
    out = text
    for k, v in params.items():
        out = out.replace("{" + k + "}", v)
    return out


async def _run_compiled_step(
    step: CompiledStep, params: Mapping[str, str], *, probe: ContextProbe,
    config: OpenDiveConfig, adapter: OSAdapter | None, browser_bridge: Any | None,
) -> tuple[bool, str]:
    target = _fill_param(step.target, params)
    value = _fill_param(step.value, params)
    if _sg.is_destructive_target(target, action=step.action, submit=step.submit) or _sg.is_denied_shell_text(value):
        return (False, "blocked_by_safety_gate")

    act = step.action
    bf_cfg = _sg.blindfold_config_from_safety(config.safety)
    if act == "open_url":
        if _sg.check_blindfold(ContextProbe(utterance=target, active_url=target), bf_cfg).blocked:
            return (False, "blocked_by_blindfold")
        if browser_bridge is not None and getattr(browser_bridge, "is_connected", False):
            res = await browser_bridge.call("open_url", {"url": target}, timeout_s=1.5, safety=config.safety, probe=probe)
            if isinstance(res, dict) and res.get("ok") is not False:
                return (True, f"Opened {target}")
        if adapter is None:
            return (False, "no_adapter")
        r = await asyncio.to_thread(adapter.open_url, target)
        return (r.ok, r.message)
    if act in {"open_app", "focus_app"}:
        if _sg.check_blindfold(ContextProbe(utterance=target, active_app=target), bf_cfg).blocked:
            return (False, "blocked_by_blindfold")
        return await asyncio.to_thread(_v36.execute_app_switch_action, act, target, adapter)
    if act == "window_manage":
        return await asyncio.to_thread(_v36.execute_window_manage_action, target, value, adapter)
    if act == "press_hotkey":
        r = await asyncio.to_thread(_na.press_hotkey, target)
        return (r.ok, r.message)
    if act == "scroll":
        amt = int(value) if value.isdigit() else 360
        if browser_bridge is not None and getattr(browser_bridge, "is_connected", False):
            with contextlib.suppress(Exception):
                res = await browser_bridge.call("scroll_page", {"direction": target or "down", "amount": amt}, timeout_s=1.5, safety=config.safety, probe=probe)
                if isinstance(res, dict) and res.get("scrolled"):
                    return (True, f"Scrolled {target}")
        r = await asyncio.to_thread(_na.scroll_with_focus_restore, target or "down", amt)
        return (r.ok, r.message)
    if act == "dom_click":
        if browser_bridge is not None and getattr(browser_bridge, "is_connected", False) and target:
            with contextlib.suppress(Exception):
                res = await browser_bridge.call("click_text", {"query": target}, timeout_s=1.5, safety=config.safety, probe=probe)
                if isinstance(res, dict) and res.get("clicked"):
                    return (True, f"Clicked '{target}' via DOM")
        return (False, f"dom_click_missed:{target}")
    if act == "dom_type":
        if browser_bridge is not None and getattr(browser_bridge, "is_connected", False):
            with contextlib.suppress(Exception):
                res = await browser_bridge.type_text(value, query=target or None, submit=step.submit, probe=probe, safety=config.safety, timeout_s=2.0)
                if isinstance(res, dict) and (res.get("ok") or res.get("typed")):
                    return (True, f"Typed '{value[:32]}' via DOM")
        return (False, f"dom_type_missed:{target}")
    if act in {"click_xy", "type_xy"} and step.rel_x is not None and step.rel_y is not None:
        from opendive_mcp.vision_tier3 import capture_active_window_ram

        cap = await asyncio.to_thread(capture_active_window_ram, None)
        b = getattr(cap, "window_bounds", None)
        if b is None or b.width <= 0 or b.height <= 0:
            return (False, f"{act}_missing_bounds")
        cx, cy = b.x + step.rel_x * b.width, b.y + step.rel_y * b.height
        click_res = await asyncio.to_thread(_na.click_point, cx, cy)
        if not click_res.ok:
            return (False, click_res.message)
        if act == "click_xy":
            return (True, f"Clicked ({cx:.0f},{cy:.0f})")
        if adapter is None:
            return (False, "no_adapter")
        await asyncio.sleep(0.05)
        t_res = await asyncio.to_thread(adapter.inject_text, value)
        if not t_res.ok:
            return (False, t_res.message)
        if step.submit:
            await asyncio.sleep(0.04)
            await asyncio.to_thread(_na.press_hotkey, "enter")
        return (True, f"Typed '{value[:32]}' at ({cx:.0f},{cy:.0f})")
    return (False, f"unsupported_replay_step:{act}")


async def replay_compiled_workflow(
    workflow: CompiledWorkflow, params: Mapping[str, str], *, probe: ContextProbe,
    config: OpenDiveConfig, adapter: OSAdapter | None, browser_bridge: Any | None,
    emit: Callable[[Any], None], abort_check: Callable[[], bool] | None = None, dry_run: bool = False,
) -> AgentRunResult | None:
    """Deterministically replay a compiled workflow at $0 LLM cost; return None to fall back cleanly."""
    if _sg.check_blindfold(probe, _sg.blindfold_config_from_safety(config.safety)).blocked:
        return AgentRunResult(status="blocked", message="Blocked by sensitive_app_blindfold", tier=ExecutionTier.TIER0)
    if dry_run:
        def _fmt(s: CompiledStep) -> str:
            t, v = _fill_param(s.target, params), _fill_param(s.value, params)
            body = f"{t}, {v!r}" if (t and v) else (t or v)
            return f"{s.action}({body})"

        preview = " -> ".join(_fmt(s) for s in workflow.steps)
        return AgentRunResult(status="dry_run", message=f"[dry-run] Would replay compiled workflow: {preview}", tier=ExecutionTier.TIER0, steps_taken=len(workflow.steps))

    t0 = time.perf_counter()
    history: list[str] = []
    for idx, step in enumerate(workflow.steps, start=1):
        if abort_check is not None and abort_check():
            return AgentRunResult(status="aborted", message="Aborted by user", tier=ExecutionTier.TIER0, steps_taken=idx - 1, history=history)
        if adapter is not None:
            with contextlib.suppress(Exception):
                live_w = await asyncio.to_thread(adapter.get_active_window)
                live_p = ContextProbe(utterance=probe.utterance, active_app=live_w.app_name, active_window_title=live_w.window_title, active_url=live_w.url)
                if _sg.check_blindfold(live_p, _sg.blindfold_config_from_safety(config.safety)).blocked:
                    return AgentRunResult(status="blocked", message="Blocked by sensitive_app_blindfold", tier=ExecutionTier.TIER0, steps_taken=idx - 1, history=history)
        emit(_ev.StatusUpdateEvent(phase="acting", detail=f"Replaying step {idx}/{len(workflow.steps)} ($0)", step_index=idx, total_steps=len(workflow.steps)))
        ok, desc = await _run_compiled_step(step, params, probe=probe, config=config, adapter=adapter, browser_bridge=browser_bridge)
        if not ok:
            return None
        history.append(desc)
        if step.wait_ms > 0 and idx < len(workflow.steps):
            await asyncio.sleep(min(step.wait_ms, 500) / 1000.0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    msg = f"Replayed learned workflow ({len(workflow.steps)} steps, $0, {elapsed_ms:.0f} ms)"
    return AgentRunResult(status="ok", message=msg, tier=ExecutionTier.TIER0, steps_taken=len(workflow.steps), history=history)
