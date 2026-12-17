"""Centralized v3 trust & control plane: epochs, one-use approvals, latched HOLD, and ActuatorGate."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from uuid import uuid4

from opendive_protocol.events import HoldStateEvent, PlanCardEvent, RiskTier

AuditOutcome = Literal["allowed", "denied", "info"]
RevisionSlot = Literal["scope", "target", "pending_change"]
_VALID_SLOTS: frozenset[str] = frozenset({"scope", "target", "pending_change"})


def default_clock_ms() -> int:
    return int(time.time() * 1000)


def compute_params_hash(params: Mapping[str, Any] | str | None) -> str:
    raw = "" if params is None else (
        params if isinstance(params, str) else json.dumps(dict(params), sort_keys=True, separators=(",", ":"), default=str)
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class ExecutionEpoch:
    task_id: str
    epoch: int

@dataclass(frozen=True, slots=True)
class AuditReceipt:
    event_id: str
    task_id: str
    epoch: int
    step_index: int
    component: str
    outcome: AuditOutcome
    reason_code: str
    evidence_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(slots=True)
class PendingApproval:
    approval_id: str
    task_id: str
    epoch: int
    op: str
    target: str
    params_hash: str
    precondition: str
    risk: RiskTier
    expires_at_ms: int
    redeemed: bool = False
    scope: str = ""
    pending_change: str = ""
    verified_evidence: str = ""

    def to_plan_card_event(self) -> PlanCardEvent:
        return PlanCardEvent(
            task_id=self.task_id, epoch=self.epoch, approval_id=self.approval_id,
            scope=self.scope or "desktop", target=self.target,
            pending_change=self.pending_change or f"{self.op} {self.target}".strip(),
            verified_evidence=self.verified_evidence, risk=self.risk,
            expires_at_ms=self.expires_at_ms, editable_slots=["scope", "target", "pending_change"],
        )

@dataclass(slots=True)
class HoldSnapshot:
    task_id: str
    epoch: int
    reason: str
    held: bool
    completed_steps: list[Any] = field(default_factory=list)
    remaining_steps: list[Any] = field(default_factory=list)
    last_observation: dict[str, Any] = field(default_factory=dict)
    captured_at_ms: int = 0

    def to_hold_state_event(self) -> HoldStateEvent:
        next_step = str(self.remaining_steps[0]) if self.remaining_steps else ""
        return HoldStateEvent(
            held=self.held, reason=self.reason, task_id=self.task_id, epoch=self.epoch,
            completed_steps=len(self.completed_steps), next_step=next_step[:160],
        )


@dataclass(frozen=True, slots=True)
class SoftTakeoverResume:
    task_id: str
    epoch: int
    skipped_steps: list[Any]
    next_steps: list[Any]
    observation: dict[str, Any]

@dataclass(frozen=True, slots=True)
class PlanRevisionResult:
    task_id: str
    previous_epoch: int
    new_epoch: int
    invalidated_approval_id: str
    approval: PendingApproval
    plan_card: PlanCardEvent
    preserved_completed_steps: list[Any]

@dataclass(frozen=True, slots=True)
class GateDecision:
    allowed: bool
    reason_code: str
    evidence: dict[str, Any] = field(default_factory=dict)
    receipt: AuditReceipt | None = None


class ActuatorGate:
    """Single deterministic choke point authorizing side-effecting desktop/browser steps."""

    def __init__(self, control_plane: ControlPlane) -> None:
        self._cp = control_plane

    def authorize(
        self, task_id: str, epoch: int, op: str, target: str, *,
        blindfold_blocked: bool = False, approval_id: str | None = None,
        requires_approval: bool = False, risk: RiskTier = RiskTier.GREEN,
        params_hash: str | None = None, step_index: int = 0,
        now_ms: int | None = None, redeem: bool = True,
    ) -> GateDecision:
        """Enforce strict order: blindfold -> held_by_user -> epoch_stale -> approval -> allowed."""
        ev: dict[str, Any] = {"op": op, "target": target}
        with self._cp._lock:
            if blindfold_blocked:
                return self._record(task_id, epoch, step_index, False, "blindfold_blocked", ev)
            if self._cp.is_held():
                ev["hold_reason"] = self._cp.hold_snapshot.reason if self._cp.hold_snapshot else "held"
                return self._record(task_id, epoch, step_index, False, "held_by_user", ev)
            cur_epoch = self._cp.current_epoch(task_id)
            if cur_epoch != epoch:
                ev.update({"current_epoch": cur_epoch, "provided_epoch": epoch})
                return self._record(task_id, epoch, step_index, False, "epoch_stale", ev)
            needs_gate = (
                requires_approval or risk == RiskTier.RED
                or approval_id is not None or self._cp.has_pending_approval(task_id, epoch)
            )
            if needs_gate:
                deny = self._check_approval(task_id, epoch, approval_id, params_hash, now_ms, redeem, ev)
                if deny is not None:
                    return self._record(task_id, epoch, step_index, False, deny, ev)
            return self._record(task_id, epoch, step_index, True, "allowed", ev)

    def _check_approval(
        self, task_id: str, epoch: int, approval_id: str | None,
        params_hash: str | None, now_ms: int | None, redeem: bool, ev: dict[str, Any],
    ) -> str | None:
        if approval_id is None:
            return "approval_required"
        a = self._cp.get_approval(approval_id)
        ev["approval_id"] = approval_id
        if a is None:
            ev["missing"] = True
            return "approval_required"
        if a.redeemed:
            return "approval_already_redeemed"
        if a.task_id != task_id or a.epoch != epoch:
            ev.update({"approval_epoch": a.epoch, "approval_task_id": a.task_id})
            return "epoch_stale"
        now = self._cp._now(now_ms)
        if now > a.expires_at_ms:
            ev.update({"now_ms": now, "expires_at_ms": a.expires_at_ms})
            return "approval_expired"
        if params_hash is not None and a.params_hash and params_hash != a.params_hash:
            ev["params_hash_mismatch"] = True
            return "approval_required"
        if redeem:
            a.redeemed = True
        ev["redeemed"] = redeem
        return None

    def _record(
        self, task_id: str, epoch: int, step_index: int, allowed: bool, reason_code: str, ev: dict[str, Any]
    ) -> GateDecision:
        receipt = self._cp.record_receipt(
            task_id=task_id, epoch=epoch, step_index=step_index, component="ActuatorGate",
            outcome="allowed" if allowed else "denied", reason_code=reason_code, evidence_fields=ev,
        )
        return GateDecision(allowed=allowed, reason_code=reason_code, evidence=ev, receipt=receipt)


class ControlPlane:
    """Authoritative monotonic epoch, approval, latched HOLD, revision, and audit receipt store."""

    def __init__(
        self, *, clock_ms: Callable[[], int] = default_clock_ms, default_approval_ttl_ms: int = 60_000
    ) -> None:
        self._clock_ms, self._default_approval_ttl_ms = clock_ms, max(1, int(default_approval_ttl_ms))
        self._lock = threading.RLock()
        self._global_epoch = 0
        self._task_epochs: dict[str, int] = {}
        self._completed_steps: dict[str, list[Any]] = {}
        self._approvals: dict[str, PendingApproval] = {}
        self._hold: HoldSnapshot | None = None
        self._receipts: list[AuditReceipt] = []
        self.active_task_id: str | None = None
        self.gate = ActuatorGate(self)

    def _now(self, now_ms: int | None = None) -> int:
        return int(now_ms) if now_ms is not None else int(self._clock_ms())
    @property
    def global_epoch(self) -> int:
        return self._global_epoch
    @property
    def hold_snapshot(self) -> HoldSnapshot | None:
        return self._hold
    @property
    def receipts(self) -> list[AuditReceipt]:
        with self._lock:
            return list(self._receipts)

    def _advance(self, task_id: str | None, *, set_active: bool = False, reason: str = "") -> ExecutionEpoch:
        with self._lock:
            tid = task_id or self.active_task_id or f"task-{uuid4().hex[:10]}"
            self._global_epoch += 1
            self._task_epochs[tid] = self._global_epoch
            self._completed_steps.setdefault(tid, [])
            if set_active:
                self.active_task_id = tid
            if reason:
                self.record_receipt(
                    task_id=tid, epoch=self._global_epoch, step_index=len(self._completed_steps[tid]),
                    component="ControlPlane", outcome="info", reason_code="epoch_bumped", evidence_fields={"reason": reason},
                )
            return ExecutionEpoch(tid, self._global_epoch)

    def begin_task(self, task_id: str | None = None) -> ExecutionEpoch:
        return self._advance(task_id or f"task-{uuid4().hex[:10]}", set_active=True)
    def bump_epoch(self, task_id: str | None = None, *, reason: str = "") -> ExecutionEpoch:
        return self._advance(task_id, reason=reason)
    def current_epoch(self, task_id: str | None = None) -> int:
        return self._global_epoch if task_id is None else self._task_epochs.get(task_id, -1)
    def is_epoch_current(self, task_id: str, epoch: int) -> bool:
        return self._task_epochs.get(task_id) == epoch
    def record_completed_step(self, task_id: str, step: Any) -> None:
        with self._lock:
            self._completed_steps.setdefault(task_id, []).append(step)
    def completed_steps(self, task_id: str) -> list[Any]:
        with self._lock:
            return list(self._completed_steps.get(task_id, ()))
    def get_approval(self, approval_id: str) -> PendingApproval | None:
        return self._approvals.get(approval_id)
    def has_pending_approval(self, task_id: str, epoch: int) -> bool:
        return any((not a.redeemed) and a.task_id == task_id and a.epoch == epoch for a in self._approvals.values())
    def is_held(self, task_id: str | None = None) -> bool:
        return bool(self._hold and self._hold.held and (task_id is None or self._hold.task_id == task_id))

    def cancel_task(self, task_id: str | None = None, *, reason: str = "cancel") -> ExecutionEpoch:
        with self._lock:
            tid = task_id or self.active_task_id or f"task-{uuid4().hex[:10]}"
            if self._hold is not None and (task_id is None or self._hold.task_id == tid):
                self._hold.held = False
                self._hold = None
            return self._advance(tid, reason=f"cancel:{reason}")

    def issue_approval(
        self, task_id: str, op: str, target: str, *, risk: RiskTier = RiskTier.RED,
        params: Mapping[str, Any] | str | None = None, precondition: str = "",
        ttl_ms: int | None = None, scope: str = "", pending_change: str = "",
        verified_evidence: str = "", approval_id: str | None = None, now_ms: int | None = None,
    ) -> PendingApproval:
        with self._lock:
            if task_id not in self._task_epochs:
                self.begin_task(task_id)
            aid = approval_id or f"apr-{uuid4().hex[:12]}"
            eff_ttl = self._default_approval_ttl_ms if ttl_ms is None else max(0, int(ttl_ms))
            p_hash = compute_params_hash(params if params is not None else f"{op}:{target}:{pending_change}")
            approval = PendingApproval(
                aid, task_id, self._task_epochs[task_id], op, target, p_hash, precondition, risk,
                self._now(now_ms) + eff_ttl, False, scope, pending_change or f"{op} {target}".strip(), verified_evidence,
            )
            self._approvals[aid] = approval
            return approval

    def redeem_approval(
        self, approval_id: str, *, task_id: str | None = None, epoch: int | None = None, now_ms: int | None = None
    ) -> GateDecision:
        with self._lock:
            a = self._approvals.get(approval_id)
            tid = task_id or (a.task_id if a else (self.active_task_id or "unknown"))
            ep = epoch if epoch is not None else (a.epoch if a else self.current_epoch(task_id))
            return self.gate.authorize(
                tid, ep, op=a.op if a else "redeem", target=a.target if a else approval_id,
                approval_id=approval_id, requires_approval=True, risk=a.risk if a else RiskTier.RED,
                now_ms=now_ms, redeem=True,
            )

    def latch_hold(
        self, reason: str, completed_steps: Sequence[Any] = (), remaining_steps: Sequence[Any] = (),
        last_observation: Mapping[str, Any] | None = None, *,
        task_id: str | None = None, now_ms: int | None = None,
    ) -> HoldSnapshot:
        """Latch ``HOLD``, bump epoch monotonically, and preserve completed & remaining steps."""
        with self._lock:
            tid = task_id or self.active_task_id or f"task-{uuid4().hex[:10]}"
            merged = list(completed_steps) if completed_steps else list(self._completed_steps.get(tid, ()))
            self._completed_steps[tid] = list(merged)
            new_ep = self.bump_epoch(tid, reason=f"hold:{reason}")
            self._hold = HoldSnapshot(
                tid, new_ep.epoch, reason, True, list(merged), list(remaining_steps),
                dict(last_observation or {}), self._now(now_ms),
            )
            return self._hold

    def _validate_hold(self, task_id: str | None, expected_epoch: int | None) -> HoldSnapshot:
        snap = self._hold
        if snap is None or not snap.held:
            raise RuntimeError("Control plane is not held")
        if task_id is not None and snap.task_id != task_id:
            raise ValueError(f"Hold task_id mismatch: expected {snap.task_id}, got {task_id}")
        if expected_epoch is not None and snap.epoch != expected_epoch:
            raise ValueError(f"epoch_stale: expected {snap.epoch}, got {expected_epoch}")
        return snap

    def compute_soft_takeover_resume(
        self, current_observation: Mapping[str, Any], step_satisfied_fn: Callable[[Any, Mapping[str, Any]], bool],
        *, task_id: str | None = None, expected_epoch: int | None = None,
    ) -> SoftTakeoverResume:
        with self._lock:
            snap = self._validate_hold(task_id, expected_epoch)
            obs_copy = dict(current_observation)
            skipped: list[Any] = []
            next_steps: list[Any] = []
            for step in snap.remaining_steps:
                (skipped if step_satisfied_fn(step, obs_copy) else next_steps).append(step)
            self._completed_steps.setdefault(snap.task_id, []).extend(skipped)
            snap.held, self._hold = False, None
            fresh = self._advance(snap.task_id, reason="soft_takeover_resume")
            self.record_receipt(
                task_id=snap.task_id, epoch=fresh.epoch, step_index=len(self._completed_steps.get(snap.task_id, ())),
                component="ControlPlane", outcome="info", reason_code="soft_takeover_resumed",
                evidence_fields={"skipped_count": len(skipped), "remaining_count": len(next_steps)},
            )
            return SoftTakeoverResume(snap.task_id, fresh.epoch, skipped, next_steps, obs_copy)

    def cancel_hold(self, *, task_id: str | None = None, expected_epoch: int | None = None) -> HoldSnapshot | None:
        with self._lock:
            if self._hold is None:
                return None
            snap = self._validate_hold(task_id, expected_epoch)
            snap.held, self._hold = False, None
            self._advance(snap.task_id, reason="hold_cancelled")
            return snap

    def revise_plan(
        self, task_id: str, epoch: int, slot: RevisionSlot, value: str, *, now_ms: int | None = None
    ) -> PlanRevisionResult:
        if slot not in _VALID_SLOTS:
            raise ValueError(f"Unsupported revision slot: {slot!r}")
        with self._lock:
            if self._task_epochs.get(task_id) != epoch:
                raise ValueError("epoch_stale")
            matching = [a for a in self._approvals.values() if a.task_id == task_id and a.epoch == epoch and not a.redeemed]
            if not matching:
                raise LookupError(f"No pending approval for task {task_id!r} at epoch {epoch}")
            prior = matching[-1]
            rem_ttl = max(1_000, prior.expires_at_ms - self._now(now_ms))
            new_ep = self._advance(task_id, reason=f"revise_plan:{slot}")
            u_scope = value if slot == "scope" else prior.scope
            u_target = value if slot == "target" else prior.target
            u_change = value if slot == "pending_change" else prior.pending_change
            fresh = self.issue_approval(
                task_id, prior.op, u_target, risk=prior.risk,
                params={"op": prior.op, "scope": u_scope, "target": u_target, "pending_change": u_change},
                precondition=prior.precondition, ttl_ms=rem_ttl, scope=u_scope,
                pending_change=u_change, verified_evidence=prior.verified_evidence, now_ms=now_ms,
            )
            return PlanRevisionResult(
                task_id, epoch, new_ep.epoch, prior.approval_id, fresh,
                fresh.to_plan_card_event(), list(self._completed_steps.get(task_id, ())),
            )

    def record_receipt(
        self, *, task_id: str, epoch: int, step_index: int, component: str,
        outcome: AuditOutcome, reason_code: str, evidence_fields: Mapping[str, Any] | None = None,
    ) -> AuditReceipt:
        with self._lock:
            rec = AuditReceipt(
                f"rcpt-{uuid4().hex[:10]}", task_id, epoch, step_index, component,
                outcome, reason_code, dict(evidence_fields or {}),
            )
            self._receipts.append(rec)
            return rec

    def query_receipts(
        self, *, task_id: str | None = None, outcome: AuditOutcome | None = None, reason_code: str | None = None
    ) -> list[AuditReceipt]:
        with self._lock:
            return [
                r for r in self._receipts
                if (task_id is None or r.task_id == task_id) and (outcome is None or r.outcome == outcome) and (reason_code is None or r.reason_code == reason_code)
            ]

    def why_didnt_it(self, task_id: str | None = None) -> AuditReceipt:
        denials = self.query_receipts(task_id=task_id, outcome="denied")
        if denials:
            return denials[-1]
        return AuditReceipt("rcpt-unknown", task_id or self.active_task_id or "", self.current_epoch(task_id), 0, "ControlPlane", "info", "unknown", {})


__all__ = ["ActuatorGate", "AuditOutcome", "AuditReceipt", "ControlPlane", "ExecutionEpoch", "GateDecision", "HoldSnapshot", "PendingApproval", "PlanRevisionResult", "RevisionSlot", "SoftTakeoverResume", "compute_params_hash", "default_clock_ms"]
