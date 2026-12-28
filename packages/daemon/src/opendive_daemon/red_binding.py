"""Canonical RED approval binding, rebinding, and direct post-approval execution helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from opendive_daemon.control_plane import PendingApproval
from opendive_daemon.dispatch_helpers import PendingConfirmation
from opendive_daemon.red_executor import (
    _execute_click_payload,
    _is_live_adapter,
    _resolve_approved_xy,
    _restore_target_app_focus_for_red,
    execute_pending_direct_action,
)
from opendive_mcp.planner_llm import PlannerStep
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_protocol.actions import ActionPlan, ContextProbe
from opendive_protocol.command_form import CommandForm
from opendive_protocol.events import ExecutionTier, ScreenRect


class PendingDirectAction(BaseModel):
    """Frozen, serializable payload for a RED-gated non-PlannerStep action."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["visual_step", "direct_click", "system1_action", "command_form"]
    visual_step: dict[str, Any] | None = None
    logical_xy: tuple[float, float] | None = None
    end_xy: tuple[float, float] | None = None
    click_action: str = ""
    click_x: float | None = None
    click_y: float | None = None
    label: str = ""
    element_source: str = ""
    element_ref_id: str = ""
    supports_invoke: bool = False
    system1_decision: str = ""
    action_arg: str = ""
    command_form: dict[str, Any] | None = None
    tier: ExecutionTier = ExecutionTier.TIER1_5
    target_bounds: ScreenRect | None = None


@dataclass(frozen=True, slots=True)
class BoundConfirmation(PendingConfirmation):
    """Canonically bound RED/YELLOW confirmation state synchronized with ``PendingApproval``."""

    target_bounds: ScreenRect | None
    approval_param_hash: str
    plan_json: str
    card: tuple[str, ...]
    epoch: int
    step_json: str | None
    from_agent: bool
    pending_action_json: str | None = None
    task_id: str = ""
    continuation: Any | None = None


def approval_param_hash(
    summary: str,
    bounds: ScreenRect | None,
    probe: ContextProbe,
    pending_action_json: str | None = None,
) -> str:
    """Compute canonical SHA-256 digest binding summary, bounds, window context, and optional direct action."""
    payload: dict[str, Any] = {
        "action_summary": summary,
        "target_bounds": bounds.model_dump() if bounds else None,
        "active_app": probe.active_app,
        "window_title": probe.active_window_title,
    }
    if pending_action_json is not None:
        payload["pending_action"] = pending_action_json
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def rebind_confirmation(
    pending: PendingConfirmation,
    approval: PendingApproval,
    *,
    plan: ActionPlan,
    probe: ContextProbe,
    step: Any | None = None,
    pending_action: PendingDirectAction | None = None,
) -> BoundConfirmation:
    """Synchronize ``BoundConfirmation`` and ``approval.params_hash`` after revision or hold resume."""
    target_bounds = pending.target_bounds if isinstance(pending, BoundConfirmation) else None
    from_agent = pending.from_agent if isinstance(pending, BoundConfirmation) else False
    step_json = step.model_dump_json() if isinstance(step, PlannerStep) else None
    action_json = pending_action.model_dump_json() if isinstance(pending_action, PendingDirectAction) else None
    digest = approval_param_hash(plan.summary, target_bounds, probe, action_json)
    approval.params_hash = digest
    return BoundConfirmation(
        action_id=approval.approval_id,
        plan=plan,
        decision=pending.decision,
        probe=probe,
        trigger_source=pending.trigger_source,
        stt_ms=pending.stt_ms,
        router_ms=pending.router_ms,
        target_bounds=target_bounds,
        approval_param_hash=digest,
        plan_json=plan.model_dump_json(),
        card=(approval.op, approval.target, approval.scope, approval.pending_change),
        epoch=approval.epoch,
        step_json=step_json,
        from_agent=from_agent,
        pending_action_json=action_json,
        task_id=approval.task_id,
        continuation=pending.continuation if isinstance(pending, BoundConfirmation) else None,
    )


def make_visual_pending_action(
    step: VisualPlanStep,
    *,
    logical_xy: tuple[float, float] | None,
    end_xy: tuple[float, float] | None = None,
    target_bounds: ScreenRect | None = None,
) -> PendingDirectAction:
    return PendingDirectAction(
        kind="visual_step",
        visual_step=step.model_dump(mode="json"),
        logical_xy=logical_xy,
        end_xy=end_xy,
        label=step.label or step.text or "",
        tier=ExecutionTier.TIER3A,
        target_bounds=target_bounds,
    )


def make_direct_click_pending_action(
    action: str, elem: Any | None, *, label: str, target_bounds: ScreenRect | None = None
) -> PendingDirectAction | None:
    if elem is None:
        return None
    cx, cy = elem.center
    return PendingDirectAction(
        kind="direct_click",
        click_action=action,
        click_x=float(cx),
        click_y=float(cy),
        label=label,
        element_source=str(getattr(elem, "source", "") or ""),
        element_ref_id=str(getattr(elem, "ref_id", "") or ""),
        supports_invoke=bool(getattr(elem, "supports_invoke", False)),
        tier=ExecutionTier.TIER1_5,
        target_bounds=target_bounds,
    )


def make_system1_pending_action(
    dec: Any, snap: Any, *, target_bounds: ScreenRect | None = None
) -> PendingDirectAction:
    cx: float | None = None
    cy: float | None = None
    src = ""
    ref_id = ""
    supports_invoke = False
    if dec.decision == "click_element" and getattr(dec, "element_id", None):
        el = next((e for e in getattr(snap, "elements", ()) if e.id == dec.element_id), None)
        if el is not None:
            cx, cy = float(el.center[0]), float(el.center[1])
            src = str(el.source or "")
            ref_id = str(el.ref_id or "")
            supports_invoke = bool(el.supports_invoke)
    if cx is None and target_bounds is not None:
        cx = target_bounds.x + target_bounds.width / 2.0
        cy = target_bounds.y + target_bounds.height / 2.0
    return PendingDirectAction(
        kind="system1_action",
        system1_decision=str(dec.decision),
        action_arg=str(getattr(dec, "action_arg", "") or ""),
        label=str(getattr(dec, "label", "") or getattr(dec, "action_arg", "") or ""),
        click_action="click" if dec.decision == "click_element" else "",
        click_x=cx,
        click_y=cy,
        element_source=src,
        element_ref_id=ref_id,
        supports_invoke=supports_invoke,
        tier=ExecutionTier.TIER1_5,
        target_bounds=target_bounds,
    )


def make_command_form_pending_action(form: CommandForm) -> PendingDirectAction:
    return PendingDirectAction(
        kind="command_form",
        command_form=form.model_dump(mode="json"),
        label=form.target or form.summary,
        tier=ExecutionTier.TIER1_5,
    )


__all__ = [
    "BoundConfirmation",
    "PendingDirectAction",
    "_execute_click_payload",
    "_is_live_adapter",
    "_resolve_approved_xy",
    "_restore_target_app_focus_for_red",
    "approval_param_hash",
    "execute_pending_direct_action",
    "make_command_form_pending_action",
    "make_direct_click_pending_action",
    "make_system1_pending_action",
    "make_visual_pending_action",
    "rebind_confirmation",
]
