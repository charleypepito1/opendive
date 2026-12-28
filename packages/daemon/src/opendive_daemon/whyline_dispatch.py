"""Deterministic EN / fr-CA 'why didn't it?' whyline query dispatcher."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_daemon.substrate import build_whyline_response, is_whyline_query
from opendive_daemon.verification import OutcomeCode
from opendive_protocol import events as ev
from opendive_protocol.events import DaemonState, ExecutionTier

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon


def dispatch_whyline_query(
    daemon: HeadlessDaemon, cleaned: str, *, stt_ms: float, t_route: float, started: float
) -> DispatchOutcome | None:
    """Answer deterministic EN / ``fr-CA`` 'why didn't it?' queries strictly from logged receipts."""
    if not is_whyline_query(cleaned):
        return None
    task_id = daemon._active_task_id or daemon.control_plane.active_task_id
    cp_rec = daemon.control_plane.why_didnt_it(task_id)
    if (cp_rec.outcome != "denied" or cp_rec.reason_code == "unknown") and task_id is not None:
        cp_rec = daemon.control_plane.why_didnt_it(None)
    cp_ok = cp_rec.outcome == "denied" and cp_rec.reason_code != "unknown"
    wl_rec: Any = None
    wl_log = getattr(daemon.agent_loop, "whyline_log", None) if daemon.agent_loop is not None else None
    if wl_log is not None:
        ok_outcomes = {OutcomeCode.VERIFIED_TRANSITION, OutcomeCode.ALREADY_TRUE}
        cands = ([wl_log.query_why_not(task_id)] if task_id else []) + list(reversed(wl_log.all_receipts()))
        wl_rec = next((c for c in cands if c.event_id != "wl-none" and c.outcome not in ok_outcomes and c.reason_code.value != "unknown"), None)
    chosen: Any = cp_rec if cp_ok else wl_rec
    if cp_ok and wl_rec is not None and (wl_rec.epoch, wl_rec.step_index) > (cp_rec.epoch, cp_rec.step_index):
        chosen = wl_rec
    found = chosen is not None
    qa_evt, card_evt, answer = build_whyline_response(
        query=cleaned, task_id=str(chosen.task_id) if found else (task_id or ""),
        epoch=int(chosen.epoch) if found else max(0, daemon.control_plane.current_epoch(task_id)),
        component=str(chosen.component) if found else "whyline",
        reason_code=str(getattr(chosen.reason_code, "value", chosen.reason_code)) if found else "unknown",
        evidence_fields=dict(chosen.evidence_fields) if found else {}, found=found,
    )
    router_ms, total_ms, aid = (time.perf_counter() - t_route) * 1000.0, stt_ms + (time.perf_counter() - started) * 1000.0, f"why-{uuid4().hex[:8]}"
    daemon._emit(qa_evt)
    daemon._emit(card_evt)
    if daemon.fsm.state != DaemonState.IDLE:
        daemon._emit(daemon.fsm.complete("whyline_answered"))
    daemon._emit(ev.ActionResultEvent(action_id=aid, status="ok", message=answer, tier=ExecutionTier.QA, latency_ms=max(0.0, total_ms)))
    daemon.latency_logger.log(stage="whyline_query", utterance=cleaned, tier=ExecutionTier.QA.value, total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms)
    return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.QA.value, message=answer, total_ms=total_ms)
