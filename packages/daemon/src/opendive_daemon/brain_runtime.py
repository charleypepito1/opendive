"""Runtime bridge connecting BrainOrchestrator + Safe Read-Only CLI to VisualActionExecutor."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from opendive_daemon import noca_controls as _nc
from opendive_daemon import safe_cli as _cli
from opendive_daemon.diag_log import log_diag
from opendive_mcp import brain_planner as _bp
from opendive_protocol import events as _ev
from opendive_protocol.config import OpenDiveConfig

MAX_ASSESSOR_VETOES = 2
MAX_REPLAN_CALLS = 2
MAX_MIDTASK_RESEARCH = 2
MAX_MIDTASK_CLI = 4


@dataclass(slots=True)
class BrainSessionState:
    """Mutable per-task Brain state (plan, research/CLI budgets, assessor & replan counters)."""

    plan: _bp.BrainTaskPlan | None = None
    assessor_vetoes: int = 0
    replan_calls: int = 0
    research_calls: int = 0
    cli_calls: int = 0
    active: bool = False
    veto_pending_action: bool = False
    last_assessor_missing: str = ""
    last_assessor_hint: str = ""
    completed_cli: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AssessDoneVerdict:
    """Outcome of Assessor verification when Hands proposes ``action='done'``."""

    veto_note: str | None = None
    unverified_message: str | None = None


def mark_post_veto_progress(state: BrainSessionState) -> None:
    """Record that Hands executed a verified desktop change after an Assessor veto."""
    if not state.veto_pending_action:
        return
    state.veto_pending_action = False
    if state.assessor_vetoes >= MAX_ASSESSOR_VETOES:
        # Grant one fresh verification check so a genuinely completed retry can pass cleanly.
        state.assessor_vetoes = max(0, MAX_ASSESSOR_VETOES - 1)


def maybe_build_brain(
    config: OpenDiveConfig, *, explicit_brain: _bp.BrainOrchestrator | None = None
) -> _bp.BrainOrchestrator | None:
    """Return explicit Brain or resolve one from configured Gemini / Codex / Claude / OpenAI providers."""
    if explicit_brain is not None:
        return explicit_brain
    ep = _bp.resolve_brain_endpoint(config)
    return _bp.BrainOrchestrator(ep, config=config) if ep is not None else None


async def run_pretask_brain(
    *,
    brain: _bp.BrainOrchestrator | None,
    goal: str,
    active_app: str,
    open_windows: Sequence[str],
    plan_tracker: _nc.MultiStepPlanTracker,
    working_memory: _nc.AgentWorkingMemory,
    emit: Callable[[Any], None],
    max_steps: int,
    state: BrainSessionState,
) -> int:
    """Run optional Brain planning + initial web research + suggested read-only CLI checks.

    Returns the adapted ``max_steps`` ceiling for the task. Skips trivial 1-click goals
    so fast commands pay zero overhead.
    """
    if brain is None or not _bp.needs_brain_planning(goal, multi_step=plan_tracker.is_multi_step):
        return max_steps

    emit(_ev.StatusUpdateEvent(phase="thinking", detail="Planning & researching approach…", step_index=1, total_steps=max_steps))
    plan = await brain.plan_task(goal, active_app=active_app, open_windows=open_windows)
    if plan is None:
        return max_steps

    state.plan = plan
    state.active = True
    log_diag(
        f"brain_plan: provider={plan.provider} model={plan.model} subtasks={len(plan.subtasks)} "
        f"research={plan.research.provider if plan.research else 'none'} cli={len(plan.suggested_cli)}"
    )

    if len(plan.subtasks) >= 2:
        plan_tracker.adopt_llm_plan(plan.subtasks, active_step=1)
    if plan.strategy:
        working_memory.add(f"Brain strategy: {plan.strategy}", source_app="brain")
    if plan.research is not None and plan.research.provider != "unavailable":
        working_memory.add(f"Web research ({plan.research.query}): {plan.research.summary[:700]}", source_app="research")

    # Run Brain-suggested read-only CLI checks in parallel with a tight 0.6s cap so startup stays snappy.
    if plan.suggested_cli:
        cli_cmds = list(plan.suggested_cli[:2])
        results = await asyncio.gather(
            *(asyncio.to_thread(_cli.run_safe_readonly_cli, cmd, timeout_s=0.6) for cmd in cli_cmds),
            return_exceptions=True,
        )
        for cmd, res in zip(cli_cmds, results, strict=False):
            state.completed_cli.append(cmd)
            if isinstance(res, _cli.SafeCliResult) and res.ok and res.output:
                working_memory.add(f"CLI `{res.command}`: {res.output[:700]}", source_app="cli")
                log_diag(f"brain_pre_cli: cmd={res.command!r} ok={res.ok} chars={len(res.output)}")

    if len(plan.subtasks) >= 2:
        return min(36, max(max_steps, len(plan.subtasks) * 5))
    return max(max_steps, 20)


async def execute_research_action(
    *,
    brain: _bp.BrainOrchestrator | None,
    query: str,
    state: BrainSessionState,
    working_memory: _nc.AgentWorkingMemory,
    history: list[str],
    step_ledger: _nc.CompactStepLedger,
    obs_id: str,
    step_index: int,
    emit: Callable[[Any], None],
    max_steps: int,
) -> str:
    """Run mid-task ``action='research'`` with a strict per-task budget."""
    clean_q = (query or "").strip()
    if not clean_q:
        desc = "Research skipped: empty query"
        history.append(desc)
        return desc
    if state.research_calls >= MAX_MIDTASK_RESEARCH:
        desc = "[RESEARCH BUDGET REACHED: use findings already in WORKING MEMORY or ask_user]"
        history.append(desc)
        return desc
    state.research_calls += 1
    emit(_ev.StatusUpdateEvent(phase="thinking", detail=f"Researching: {clean_q[:48]}…", step_index=step_index, total_steps=max_steps))
    runner = brain if brain is not None else _bp.BrainOrchestrator(None)
    res = await runner.research_how_to(clean_q)
    if brain is None:
        with contextlib.suppress(Exception):
            await runner.close()
    working_memory.add(f"Research ({res.query}): {res.summary[:700]}", source_app="research")
    desc = f"Researched '{clean_q[:60]}' via {res.provider}: {res.summary[:160]}"
    history.append(desc)
    step_ledger.record(step_index=step_index, obs_id=obs_id, action="research", label=clean_q[:60], outcome=desc, changed=True)
    log_diag(f"visual_research: provider={res.provider} chars={len(res.summary)}")
    return desc


async def execute_cli_action(
    *,
    command: str,
    state: BrainSessionState,
    working_memory: _nc.AgentWorkingMemory,
    history: list[str],
    step_ledger: _nc.CompactStepLedger,
    obs_id: str,
    step_index: int,
    emit: Callable[[Any], None],
    max_steps: int,
) -> str:
    """Run mid-task ``action='run_cli'`` strictly read-only with privacy/secrets fence."""
    clean_cmd = (command or "").strip()
    if state.cli_calls >= MAX_MIDTASK_CLI:
        desc = "[CLI BUDGET REACHED: use facts already in WORKING MEMORY or GUI actions]"
        history.append(desc)
        return desc
    state.cli_calls += 1
    emit(_ev.StatusUpdateEvent(phase="acting", detail=f"Inspecting: {clean_cmd[:48]}", step_index=step_index, total_steps=max_steps))
    res = await asyncio.to_thread(_cli.run_safe_readonly_cli, clean_cmd)
    if res.ok and res.output:
        working_memory.add(f"CLI `{res.command}`: {res.output[:800]}", source_app="cli")
    formatted = _cli.format_cli_observation(res)
    history.append(formatted[:240])
    step_ledger.record(step_index=step_index, obs_id=obs_id, action="run_cli", label=clean_cmd[:60], outcome=f"CLI {'OK' if res.ok else 'BLOCKED/ERR'}: {res.output[:140]}", changed=res.ok)
    log_diag(f"visual_cli: cmd={res.command!r} ok={res.ok} blocked={res.blocked} chars={len(res.output)}")
    return formatted


async def maybe_assess_done(
    *,
    brain: _bp.BrainOrchestrator | None,
    goal: str,
    plan_tracker: _nc.MultiStepPlanTracker,
    working_memory: _nc.AgentWorkingMemory,
    history: list[str],
    active_app: str,
    frame_bytes: bytes,
    image_mime: str,
    step_index: int,
    max_steps: int,
    state: BrainSessionState,
    emit: Callable[[Any], None],
) -> AssessDoneVerdict:
    """Independently verify completion before accepting ``done`` on multi-step goals.

    Never silently accepts ``done`` after Assessor vetoes are exhausted without a verified
    recovery action; returns ``unverified_message`` so the caller asks the user honestly.
    """
    if brain is None or not (state.active or plan_tracker.is_multi_step):
        return AssessDoneVerdict()
    if state.assessor_vetoes >= MAX_ASSESSOR_VETOES:
        reason = state.last_assessor_missing or "the requested result is not yet visible on screen"
        log_diag(f"brain_assessor: exhausted vetoes={state.assessor_vetoes} unverified={reason[:80]!r}")
        return AssessDoneVerdict(unverified_message=f"I couldn't verify completion: {reason}")
    emit(_ev.StatusUpdateEvent(phase="thinking", detail="Verifying completion…", step_index=step_index, total_steps=max_steps))
    verdict = await brain.assess_completion(
        goal,
        plan_steps=plan_tracker.steps,
        working_memory=working_memory.render_banner() or "",
        ledger_summary=history[-6:],
        active_app=active_app,
        screenshot_bytes=frame_bytes,
        image_mime=image_mime,
    )
    log_diag(f"brain_assessor: passed={verdict.passed} provider={verdict.provider} missing={verdict.missing[:80]!r}")
    if verdict.passed:
        state.veto_pending_action = False
        state.last_assessor_missing = ""
        state.last_assessor_hint = ""
        return AssessDoneVerdict()
    missing = verdict.missing or "Goal is not yet visibly complete."
    state.assessor_vetoes += 1
    state.veto_pending_action = True
    state.last_assessor_missing = missing
    state.last_assessor_hint = verdict.next_hint or ""
    if step_index >= max_steps:
        return AssessDoneVerdict(unverified_message=f"I couldn't verify completion: {missing}")
    hint = f" Next: {verdict.next_hint}" if verdict.next_hint else ""
    working_memory.add(f"Verification failed: {missing}{hint}", source_app="assessor")
    return AssessDoneVerdict(veto_note=f"[ASSESSOR VETO: {missing}{hint}]")


async def maybe_replan_stuck(
    *,
    brain: _bp.BrainOrchestrator | None,
    goal: str,
    working_memory: _nc.AgentWorkingMemory,
    history: list[str],
    active_app: str,
    frame_bytes: bytes,
    image_mime: str,
    step_index: int,
    max_steps: int,
    state: BrainSessionState,
    emit: Callable[[Any], None],
) -> str | None:
    """Ask the Brain to diagnose and prescribe a fresh strategy when Hands hits a pivot."""
    if brain is None or state.replan_calls >= MAX_REPLAN_CALLS:
        return None
    state.replan_calls += 1
    emit(_ev.StatusUpdateEvent(phase="thinking", detail="Rethinking strategy…", step_index=step_index, total_steps=max_steps))
    advice = await brain.replan_when_stuck(
        goal,
        ledger_summary=history[-6:],
        active_app=active_app,
        screenshot_bytes=frame_bytes,
        image_mime=image_mime,
    )
    if advice is None:
        return None
    if advice.research is not None and advice.research.provider != "unavailable":
        working_memory.add(f"Recovery research: {advice.research.summary[:600]}", source_app="research")
    note = f"[BRAIN REPLAN: Diagnosis={advice.diagnosis} | Strategy={advice.next_strategy}]"
    working_memory.add(f"Replan: {advice.next_strategy}", source_app="brain")
    log_diag(f"brain_replan: calls={state.replan_calls} diag={advice.diagnosis[:80]!r}")
    return note


__all__ = [
    "AssessDoneVerdict",
    "BrainSessionState",
    "execute_cli_action",
    "execute_research_action",
    "mark_post_veto_progress",
    "maybe_assess_done",
    "maybe_build_brain",
    "maybe_replan_stuck",
    "run_pretask_brain",
]
