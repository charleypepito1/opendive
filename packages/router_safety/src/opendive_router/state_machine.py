"""Deterministic OpenDive daemon finite state machine (SPEC §2.2).

Enforces every legal transition in the SPEC §2.2 state diagram and guarantees
that Red actions can NEVER reach ``EXECUTING`` via direct ``ROUTING -> EXECUTING``
or Yellow timer expiry - ONLY via explicit ``human_approved=True`` from
``AWAITING_CONFIRM``.
"""

from __future__ import annotations

from typing import Any

from opendive_protocol.events import (
    DaemonState,
    RiskTier,
    StateChangedEvent,
    TriggerSource,
)

VALID_TRANSITIONS: dict[DaemonState, frozenset[DaemonState]] = {
    DaemonState.IDLE: frozenset({DaemonState.ARMED, DaemonState.DICTATING}),
    DaemonState.ARMED: frozenset({DaemonState.IDLE, DaemonState.ROUTING}),
    DaemonState.ROUTING: frozenset(
        {DaemonState.IDLE, DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}
    ),
    DaemonState.AWAITING_CONFIRM: frozenset(
        {DaemonState.IDLE, DaemonState.EXECUTING, DaemonState.HELD}
    ),
    DaemonState.EXECUTING: frozenset(
        {DaemonState.IDLE, DaemonState.ROUTING, DaemonState.HELD}
    ),
    DaemonState.HELD: frozenset(
        {DaemonState.IDLE, DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}
    ),
    DaemonState.DICTATING: frozenset({DaemonState.IDLE}),
}

COMPLETABLE_STATES: frozenset[DaemonState] = frozenset(
    {
        DaemonState.EXECUTING,
        DaemonState.ROUTING,
        DaemonState.ARMED,
        DaemonState.DICTATING,
    }
)


class InvalidTransitionError(RuntimeError):
    """Raised when a forbidden daemon FSM transition or safety bypass is attempted."""


class DaemonStateMachine:
    """Code-owned finite state machine governing the OpenDive daemon lifecycle."""

    def __init__(self) -> None:
        self.state: DaemonState = DaemonState.IDLE
        self.active_action_id: str | None = None
        self.pending_risk: RiskTier | None = None
        self.hold_reason: str | None = None
        self._held_from_state: DaemonState | None = None
        self.task_context: dict[str, Any] = {}

    def _emit_transition(
        self,
        new_state: DaemonState,
        reason: str,
        *,
        trigger_source: TriggerSource | None = None,
    ) -> StateChangedEvent:
        previous = self.state
        if new_state not in VALID_TRANSITIONS[previous]:
            msg = f"Invalid state transition: {previous} -> {new_state}"
            raise InvalidTransitionError(msg)
        self.state = new_state
        return StateChangedEvent(
            state=new_state,
            previous_state=previous,
            reason=reason,
            trigger_source=trigger_source,
        )

    def arm(self, trigger: TriggerSource, reason: str = "") -> StateChangedEvent:
        """Transition ``IDLE -> ARMED`` on hotkey, double-clap, wake-word, or typed trigger."""
        if self.state != DaemonState.IDLE:
            msg = f"Cannot arm from state {self.state}; expected IDLE"
            raise InvalidTransitionError(msg)
        self.active_action_id = None
        self.pending_risk = None
        return self._emit_transition(
            DaemonState.ARMED,
            reason or f"armed:{trigger}",
            trigger_source=trigger,
        )

    def start_dictating(self, trigger: TriggerSource, reason: str = "") -> StateChangedEvent:
        """Transition ``IDLE -> DICTATING`` on dictation trigger."""
        if self.state != DaemonState.IDLE:
            msg = f"Cannot start dictating from state {self.state}; expected IDLE"
            raise InvalidTransitionError(msg)
        self.active_action_id = None
        self.pending_risk = None
        return self._emit_transition(
            DaemonState.DICTATING,
            reason or f"dictating:{trigger}",
            trigger_source=trigger,
        )

    def begin_routing(self, reason: str = "") -> StateChangedEvent:
        """Transition ``ARMED -> ROUTING`` after end-of-utterance or Enter."""
        if self.state != DaemonState.ARMED:
            msg = f"Cannot begin routing from state {self.state}; expected ARMED"
            raise InvalidTransitionError(msg)
        return self._emit_transition(
            DaemonState.ROUTING,
            reason or "begin_routing",
        )

    def request_confirmation(
        self,
        action_id: str,
        risk: RiskTier,
        reason: str = "",
    ) -> StateChangedEvent:
        """Transition ``ROUTING -> AWAITING_CONFIRM`` for Yellow or Red actions."""
        if self.state != DaemonState.ROUTING:
            msg = f"Cannot request confirmation from state {self.state}; expected ROUTING"
            raise InvalidTransitionError(msg)
        if not action_id.strip():
            msg = "Confirmation requires a non-empty action_id"
            raise InvalidTransitionError(msg)
        if risk == RiskTier.GREEN:
            msg = "GREEN actions do not enter AWAITING_CONFIRM; execute directly from ROUTING"
            raise InvalidTransitionError(msg)
        self.active_action_id = action_id
        self.pending_risk = risk
        return self._emit_transition(
            DaemonState.AWAITING_CONFIRM,
            reason or f"awaiting_confirm:{risk}",
        )

    def begin_executing(
        self,
        action_id: str,
        *,
        risk: RiskTier = RiskTier.GREEN,
        human_approved: bool = False,
        yellow_timer_expired: bool = False,
    ) -> StateChangedEvent:
        """Transition ``ROUTING -> EXECUTING`` (Green only) or ``AWAITING_CONFIRM -> EXECUTING``.

        Safety invariants:
        - From ``ROUTING``: strictly requires ``risk == RiskTier.GREEN``.
        - From ``AWAITING_CONFIRM``:
          - ``action_id`` must match ``self.active_action_id``.
          - If ``pending_risk == RiskTier.RED`` (or ``risk == RiskTier.RED``):
            MUST have ``human_approved=True`` and ``yellow_timer_expired=False``.
          - If ``pending_risk == RiskTier.YELLOW``: requires ``yellow_timer_expired=True``
            or ``human_approved=True``.
        """
        if not action_id.strip():
            msg = "Execution requires a non-empty action_id"
            raise InvalidTransitionError(msg)

        if self.state == DaemonState.ROUTING:
            if risk != RiskTier.GREEN:
                msg = (
                    f"Cannot execute {risk} action '{action_id}' directly from ROUTING; "
                    "must enter AWAITING_CONFIRM first"
                )
                raise InvalidTransitionError(msg)
            self.active_action_id = action_id
            self.pending_risk = None
            return self._emit_transition(
                DaemonState.EXECUTING,
                f"executing_green:{action_id}",
            )

        if self.state == DaemonState.AWAITING_CONFIRM:
            if self.active_action_id != action_id:
                msg = (
                    f"Action ID mismatch in AWAITING_CONFIRM: expected "
                    f"'{self.active_action_id}', got '{action_id}'"
                )
                raise InvalidTransitionError(msg)

            effective_risk = (
                RiskTier.RED
                if (self.pending_risk == RiskTier.RED or risk == RiskTier.RED)
                else self.pending_risk
            )

            if effective_risk == RiskTier.RED:
                if yellow_timer_expired or not human_approved:
                    msg = (
                        f"RED action '{action_id}' requires explicit human_approved=True "
                        "and cannot execute via timer expiry"
                    )
                    raise InvalidTransitionError(msg)
                reason = f"executing_red_approved:{action_id}"
            elif effective_risk == RiskTier.YELLOW:
                if not (yellow_timer_expired or human_approved):
                    msg = (
                        f"YELLOW action '{action_id}' requires yellow_timer_expired=True "
                        "or human_approved=True"
                    )
                    raise InvalidTransitionError(msg)
                reason = (
                    f"executing_yellow_approved:{action_id}"
                    if human_approved
                    else f"executing_yellow_timer_expired:{action_id}"
                )
            else:
                msg = f"Invalid pending risk '{self.pending_risk}' in AWAITING_CONFIRM"
                raise InvalidTransitionError(msg)

            self.active_action_id = action_id
            self.pending_risk = None
            return self._emit_transition(DaemonState.EXECUTING, reason)

        msg = (
            f"Cannot begin executing from state {self.state}; "
            "expected ROUTING or AWAITING_CONFIRM"
        )
        raise InvalidTransitionError(msg)

    def steer_mid_task(self, reason: str = "spoken_steer") -> StateChangedEvent:
        """Transition ``EXECUTING -> ROUTING`` while preserving ``task_context``."""
        if self.state != DaemonState.EXECUTING:
            msg = f"Cannot steer mid-task from state {self.state}; expected EXECUTING"
            raise InvalidTransitionError(msg)
        self.active_action_id = None
        self.pending_risk = None
        return self._emit_transition(DaemonState.ROUTING, reason)

    def enter_hold(self, reason: str = "mouse_override") -> StateChangedEvent:
        """Latch ``EXECUTING | AWAITING_CONFIRM -> HELD`` without wiping ``task_context``."""
        if self.state not in {DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}:
            msg = (
                f"Cannot enter HELD from state {self.state}; "
                "expected EXECUTING or AWAITING_CONFIRM"
            )
            raise InvalidTransitionError(msg)
        self._held_from_state = self.state
        self.hold_reason = reason or "held"
        return self._emit_transition(DaemonState.HELD, self.hold_reason)

    def resume_from_hold(
        self,
        *,
        explicit_user_resume: bool = False,
        action_id: str | None = None,
        risk: RiskTier | None = None,
        reason: str = "user_resume",
    ) -> StateChangedEvent:
        """Transition ``HELD -> EXECUTING`` or ``HELD -> AWAITING_CONFIRM`` on explicit resume only.

        Safety invariant: resuming from ``HELD`` is NEVER automatic and strictly requires
        ``explicit_user_resume=True``. When the next step is gated (``YELLOW`` or ``RED``),
        resuming transitions into ``AWAITING_CONFIRM`` rather than ``EXECUTING``.
        """
        if self.state != DaemonState.HELD:
            msg = f"Cannot resume from hold in state {self.state}; expected HELD"
            raise InvalidTransitionError(msg)
        if not explicit_user_resume:
            msg = "Resuming from HELD requires explicit_user_resume=True"
            raise InvalidTransitionError(msg)

        resolved_action_id = (action_id if action_id is not None else self.active_action_id) or ""
        if not resolved_action_id.strip():
            msg = "Resuming from HELD requires a non-empty action_id"
            raise InvalidTransitionError(msg)

        effective_risk = risk if risk is not None else self.pending_risk
        self.hold_reason = None
        self._held_from_state = None
        self.active_action_id = resolved_action_id

        if effective_risk in {RiskTier.RED, RiskTier.YELLOW}:
            self.pending_risk = effective_risk
            return self._emit_transition(
                DaemonState.AWAITING_CONFIRM,
                reason or f"resumed_awaiting_confirm:{effective_risk}",
            )

        self.pending_risk = None
        return self._emit_transition(
            DaemonState.EXECUTING,
            reason or f"resumed_executing:{resolved_action_id}",
        )

    def abort(self, reason: str = "abort") -> StateChangedEvent:
        """Cancel any active non-IDLE state (including ``HELD``) and reset cleanly to ``IDLE``."""
        if self.state == DaemonState.IDLE:
            msg = "Cannot abort when already in IDLE state"
            raise InvalidTransitionError(msg)
        self.active_action_id = None
        self.pending_risk = None
        self.hold_reason = None
        self._held_from_state = None
        self.task_context.clear()
        return self._emit_transition(DaemonState.IDLE, reason)

    def complete(self, reason: str = "completed") -> StateChangedEvent:
        """Transition ``EXECUTING | ROUTING | ARMED | DICTATING -> IDLE`` cleanly."""
        if self.state not in COMPLETABLE_STATES:
            msg = (
                f"Cannot complete from state {self.state}; "
                "expected EXECUTING, ROUTING, ARMED, or DICTATING"
            )
            raise InvalidTransitionError(msg)
        self.active_action_id = None
        self.pending_risk = None
        self.hold_reason = None
        self._held_from_state = None
        self.task_context.clear()
        return self._emit_transition(DaemonState.IDLE, reason)


__all__ = [
    "COMPLETABLE_STATES",
    "VALID_TRANSITIONS",
    "DaemonStateMachine",
    "InvalidTransitionError",
]
