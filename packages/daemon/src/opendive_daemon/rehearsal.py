"""Offline app-owned typed first-run rehearsal (zero-download, zero-network, deterministic)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from opendive_daemon.control_plane import ControlPlane
from opendive_protocol.events import RiskTier

_SET_FIELD_RE = re.compile(
    r"^\s*(?:set|update|write)\s+(?P<field>recipient|subject|notes|status)\s*(?:to|=|:)\s*(?P<value>.+?)\s*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class FixtureDocument:
    """Deterministic app-owned local fixture document for zero-risk rehearsal."""

    doc_id: str = "opendive-rehearsal-doc-v1"
    title: str = "OpenDive First-Run Rehearsal"
    fields: dict[str, str] = field(
        default_factory=lambda: {
            "recipient": "team@example.local",
            "subject": "Quarterly Sync Draft",
            "notes": "",
            "status": "draft",
        }
    )
    revision: int = 0

    def observe(self) -> dict[str, Any]:
        return {"doc_id": self.doc_id, "title": self.title, "revision": self.revision, "fields": dict(self.fields)}

    def apply(self, field_name: str, value: str) -> dict[str, Any]:
        self.fields[field_name] = value
        self.revision += 1
        return self.observe()

    def verify(self, field_name: str, expected: str) -> tuple[bool, str]:
        actual = self.fields.get(field_name)
        if actual == expected:
            return (True, f"verified {field_name}={actual!r} (rev={self.revision})")
        return (False, f"readback_mismatch: expected {expected!r}, got {actual!r}")


@dataclass(frozen=True, slots=True)
class RehearsalStepResult:
    """Structured record of one rehearsal phase executed against ``FixtureDocument``."""

    name: str
    phase_trace: tuple[str, ...]
    ok: bool
    detail: str
    reason_code: str
    readback: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "phase_trace": list(self.phase_trace), "ok": self.ok,
            "detail": self.detail, "reason_code": self.reason_code, "readback": dict(self.readback),
        }


@dataclass(frozen=True, slots=True)
class RehearsalReport:
    """Structured result of ``run_offline_rehearsal`` with step traces and Whyline receipts."""

    ok: bool
    steps: list[RehearsalStepResult]
    receipts: list[dict[str, Any]]
    fixture_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "steps": [s.to_dict() for s in self.steps],
            "receipts": list(self.receipts), "fixture_state": dict(self.fixture_state),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def format_text(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"OpenDive Offline Rehearsal: {status} ({len(self.steps)} steps, {len(self.receipts)} receipts)"]
        for idx, step in enumerate(self.steps, start=1):
            mark = "OK" if step.ok else "FAIL"
            lines.append(f"  {idx}. [{mark}] {step.name} ({' -> '.join(step.phase_trace)}): {step.detail}")
        return "\n".join(lines)


def _run_green_update(
    cp: ControlPlane, doc: FixtureDocument, task_id: str, field_name: str, value: str, *, step_idx: int
) -> RehearsalStepResult:
    _ = doc.observe()
    dec = cp.gate.authorize(
        task_id, cp.current_epoch(task_id), op="set_field", target=field_name, risk=RiskTier.GREEN, step_index=step_idx
    )
    if not dec.allowed:
        return RehearsalStepResult(
            name=f"green_update:{field_name}", phase_trace=("observe", "propose", "authorize"),
            ok=False, detail=f"Gate denied: {dec.reason_code}", reason_code=dec.reason_code, readback=doc.observe(),
        )
    after = doc.apply(field_name, value)
    verified, msg = doc.verify(field_name, value)
    cp.record_completed_step(task_id, f"set:{field_name}={value}")
    return RehearsalStepResult(
        name=f"green_update:{field_name}", phase_trace=("observe", "propose", "authorize", "apply", "verify"),
        ok=verified, detail=msg, reason_code="allowed" if verified else "readback_mismatch", readback=after,
    )


def _run_hold_soft_takeover(cp: ControlPlane, doc: FixtureDocument, task_id: str) -> RehearsalStepResult:
    before = doc.observe()
    planned: list[tuple[str, str]] = [("subject", "Q4 Launch Ready"), ("notes", "Reviewed in rehearsal")]
    snap = cp.latch_hold(
        "mouse_override", completed_steps=cp.completed_steps(task_id),
        remaining_steps=planned, last_observation=before, task_id=task_id,
    )
    blocked = cp.gate.authorize(task_id, snap.epoch, op="set_field", target="subject", step_index=2)
    doc.apply("subject", "Q4 Launch Ready")  # User manually completed step 1 during HOLD.
    reobserved = doc.observe()

    def _step_satisfied(step: Any, obs: Mapping[str, Any]) -> bool:
        fname, expected = step
        return bool(obs.get("fields", {}).get(fname) == expected)

    resumed = cp.compute_soft_takeover_resume(
        reobserved, _step_satisfied, task_id=task_id, expected_epoch=snap.epoch
    )
    applied_ok = blocked.reason_code == "held_by_user" and len(resumed.skipped_steps) == 1
    for fname, val in resumed.next_steps:
        dec = cp.gate.authorize(task_id, resumed.epoch, op="set_field", target=fname, step_index=3)
        if not dec.allowed:
            applied_ok = False
            break
        doc.apply(fname, val)
        v_ok, _ = doc.verify(fname, val)
        applied_ok = applied_ok and v_ok
    v_subj, _ = doc.verify("subject", "Q4 Launch Ready")
    v_notes, _ = doc.verify("notes", "Reviewed in rehearsal")
    ok = applied_ok and v_subj and v_notes
    return RehearsalStepResult(
        name="hold_soft_takeover",
        phase_trace=("observe", "propose", "hold", "reobserve", "authorize", "apply", "verify"),
        ok=ok,
        detail=f"blocked={blocked.reason_code}, skipped={len(resumed.skipped_steps)}, ran={len(resumed.next_steps)}",
        reason_code="allowed" if ok else "readback_mismatch",
        readback=doc.observe(),
    )


def _run_red_approval(cp: ControlPlane, doc: FixtureDocument, task_id: str) -> RehearsalStepResult:
    _ = doc.observe()
    ep = cp.current_epoch(task_id)
    unapproved = cp.gate.authorize(
        task_id, ep, op="publish_document", target="status", risk=RiskTier.RED, requires_approval=True, step_index=4
    )
    approval = cp.issue_approval(
        task_id=task_id, op="publish_document", target="status", risk=RiskTier.RED,
        scope=doc.doc_id, pending_change="Set status to published", verified_evidence=f"rev={doc.revision}",
        ttl_ms=30_000,
    )
    approved = cp.gate.authorize(
        task_id, approval.epoch, op="publish_document", target="status", risk=RiskTier.RED,
        approval_id=approval.approval_id, requires_approval=True, step_index=4,
    )
    replay = cp.gate.authorize(
        task_id, approval.epoch, op="publish_document", target="status", risk=RiskTier.RED,
        approval_id=approval.approval_id, requires_approval=True, step_index=4,
    )
    if not approved.allowed:
        return RehearsalStepResult(
            name="red_approval_and_replay_guard", phase_trace=("observe", "propose", "authorize"),
            ok=False, detail=f"RED approval denied: {approved.reason_code}",
            reason_code=approved.reason_code, readback=doc.observe(),
        )
    after = doc.apply("status", "published")
    verified, msg = doc.verify("status", "published")
    ok = (
        unapproved.reason_code == "approval_required"
        and approved.allowed
        and replay.reason_code == "approval_already_redeemed"
        and verified
    )
    return RehearsalStepResult(
        name="red_approval_and_replay_guard", phase_trace=("observe", "propose", "authorize", "apply", "verify"),
        ok=ok, detail=f"{msg}; unapproved={unapproved.reason_code}; replay={replay.reason_code}",
        reason_code="allowed" if ok else "readback_mismatch", readback=after,
    )


def run_offline_rehearsal(commands: Sequence[str] | None = None) -> RehearsalReport:
    """Execute a zero-download, zero-network typed rehearsal against a local fixture document."""
    clock = [1_700_000_000_000]

    def _tick_clock() -> int:
        clock[0] += 10
        return clock[0]

    cp = ControlPlane(clock_ms=_tick_clock)
    doc = FixtureDocument()
    ep = cp.begin_task("rehearsal-001")
    steps: list[RehearsalStepResult] = []
    if commands:
        for idx, raw in enumerate(commands, start=1):
            cmd = raw.strip()
            low = cmd.lower()
            if not cmd:
                continue
            if low in {"hold", "takeover", "soft takeover"}:
                steps.append(_run_hold_soft_takeover(cp, doc, ep.task_id))
            elif any(tok in low for tok in ("publish", "send", "delete")):
                steps.append(_run_red_approval(cp, doc, ep.task_id))
            elif (m := _SET_FIELD_RE.match(cmd)) is not None:
                steps.append(_run_green_update(cp, doc, ep.task_id, m.group("field").lower(), m.group("value"), step_idx=idx))
            else:
                steps.append(_run_green_update(cp, doc, ep.task_id, "notes", cmd, step_idx=idx))
    else:
        steps.append(_run_green_update(cp, doc, ep.task_id, "notes", "Hello OpenDive rehearsal", step_idx=1))
        steps.append(_run_hold_soft_takeover(cp, doc, ep.task_id))
        steps.append(_run_red_approval(cp, doc, ep.task_id))

    return RehearsalReport(
        ok=bool(steps) and all(s.ok for s in steps),
        steps=steps,
        receipts=[r.to_dict() for r in cp.receipts],
        fixture_state=doc.observe(),
    )


__all__ = ["FixtureDocument", "RehearsalReport", "RehearsalStepResult", "run_offline_rehearsal"]
