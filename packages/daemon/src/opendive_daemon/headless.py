"""Headless OpenDive daemon orchestrator (FSM, Tier-0/System-1 routing, safety gate, dictation)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.dispatch_helpers import (
    DispatchOutcome,
    KeytermTarget,
    PendingConfirmation,
    run_live_agent_turn,
)
from opendive_daemon.headless_dispatch import (
    dispatch_fastpath,
    dispatch_systemone,
    execute_verified_plan,
    finish_routing,
    normalize_utterance_text,
    pause_for_confirmation,
)
from opendive_daemon.telemetry import LatencyLogger, LatencyRecord, current_rss_mb
from opendive_mcp.mouse_guard import PhysicalOverrideGuard
from opendive_mcp.mouse_hook import release_all_modifiers
from opendive_os import AdapterResult, AppEntry, OSAdapter
from opendive_protocol.actions import ActionPlan, ContextProbe, MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    ModeChangedEvent,
    RiskTier,
    ScreenRect,
    StateChangedEvent,
    TriggerSource,
)
from opendive_router import (
    DaemonStateMachine,
    RecentActionMemory,
    SafetyDecision,
    StructuredChatRouter,
    SystemOneClient,
    check_plan_safety,
    match_fastpath,
)

_DICTATION_STOP_PHRASES: frozenset[str] = frozenset(
    {"stop dictating", "stop dictation", "exit dictation", "end dictation"}
)


class HeadlessDaemon:
    """Headless orchestrator wiring FSM, fast-path, System-1, safety gate, OS adapter, and telemetry."""

    def __init__(
        self,
        config: OpenDiveConfig | None = None,
        *,
        macros: MacrosFile | None = None,
        adapter: OSAdapter | None = None,
        systemone_client: SystemOneClient | StructuredChatRouter | None = None,
        speech_branch: KeytermTarget | None = None,
        latency_logger: LatencyLogger | None = None,
        dry_run: bool = False,
        apps: Sequence[AppEntry] = (),
        on_event: Callable[[Any], None] | None = None,
        agent_loop: LiveAgentLoop | None = None,
        execution_mode: ExecutionMode | None = None,
        input_guard: PhysicalOverrideGuard | None = None,
    ) -> None:
        self.config = config or OpenDiveConfig()
        self.macros = macros or MacrosFile()
        self.adapter = adapter
        self.systemone_client = systemone_client
        self.speech_branch = speech_branch
        self.latency_logger = latency_logger or LatencyLogger(None)
        self.execution_mode = (
            execution_mode
            if execution_mode is not None
            else (ExecutionMode.DRY_RUN if dry_run else self.config.safety.execution_mode)
        )
        self.dry_run = dry_run or self.execution_mode == ExecutionMode.DRY_RUN
        self.apps: list[AppEntry] = list(apps)
        self.on_event = on_event
        self.agent_loop = agent_loop
        self.input_guard = input_guard
        self.fsm = DaemonStateMachine()
        self.pending_confirmation: PendingConfirmation | None = None
        self.recent_actions: list[str] = []
        self.action_memory = RecentActionMemory()
        self._armed_trigger: TriggerSource | None = None

    def set_mode(
        self,
        mode: ExecutionMode,
        *,
        scoped_app: str | None = None,
        reason: str = "user_request",
    ) -> ModeChangedEvent:
        """Switch Four-Mode Trust Ladder mode & optional Single-App scope while idle."""
        if self.fsm.state != DaemonState.IDLE:
            raise RuntimeError(f"Cannot switch execution mode while {self.fsm.state.value}")
        if mode == ExecutionMode.DRIVE and not self.config.safety.allow_drive_mode:
            raise PermissionError("Drive mode requires opt-in (allow_drive_mode=true in Settings)")
        self.execution_mode = mode
        self.dry_run = mode == ExecutionMode.DRY_RUN
        new_safety = self.config.safety.model_copy(
            update={
                "execution_mode": mode,
                "scoped_app": scoped_app if scoped_app is not None else self.config.safety.scoped_app,
            }
        )
        self.config = self.config.model_copy(update={"safety": new_safety})
        if self.agent_loop is not None:
            self.agent_loop.config = self.config
        evt = ModeChangedEvent(
            mode=self.execution_mode,
            scoped_app=self.config.safety.scoped_app,
            allow_drive_mode=self.config.safety.allow_drive_mode,
            reason=reason,
        )
        self._emit(evt)
        return evt

    def _emit(self, event: Any) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _build_probe(self, utterance: str, trigger_source: TriggerSource) -> ContextProbe:
        if self.adapter is not None:
            win = self.adapter.get_active_window()
            return ContextProbe(
                utterance=utterance,
                trigger_source=trigger_source,
                os=win.os_name,
                session_type=win.session_type,
                active_app=win.app_name,
                active_window_title=win.window_title,
                active_url=win.url,
                recent_actions=self.recent_actions[-5:],
                installed_apps_sample=[app.name for app in self.apps[:20]],
            )
        return ContextProbe(
            utterance=utterance,
            trigger_source=trigger_source,
            recent_actions=self.recent_actions[-5:],
            installed_apps_sample=[app.name for app in self.apps[:20]],
        )

    def refresh_keyterms(
        self,
        apps: Sequence[AppEntry] | None = None,
        macros: MacrosFile | None = None,
    ) -> list[str]:
        """Push installed app names/aliases and macro triggers into the speech branch."""
        if apps is not None:
            self.apps = list(apps)
        elif not self.apps and self.adapter is not None:
            self.apps = self.adapter.list_installed_apps()
        if macros is not None:
            self.macros = macros
        terms: list[str] = []
        for app in self.apps:
            terms.extend((app.name, *app.aliases))
        for macro in self.macros.macros:
            terms.extend((macro.name, *macro.triggers))
        if self.speech_branch is not None:
            self.speech_branch.set_keyterms(terms)
        return terms

    def start_dictating(self, trigger: TriggerSource = TriggerSource.HOTKEY) -> StateChangedEvent:
        """Transition ``IDLE -> DICTATING`` for continuous dictation."""
        event = self.fsm.start_dictating(trigger, reason=f"dictate:{trigger}")
        self._emit(event)
        return event

    def stop_dictating(self) -> StateChangedEvent | None:
        if self.fsm.state != DaemonState.DICTATING:
            return None
        event = self.fsm.complete("dictation_stopped")
        self._emit(event)
        return event

    def on_double_clap(self) -> StateChangedEvent | None:
        """Arm in ``IDLE``; instant abort in ``EXECUTING`` or any active non-ARMED state."""
        if self.fsm.state == DaemonState.IDLE:
            self._armed_trigger = TriggerSource.CLAP
            event = self.fsm.arm(TriggerSource.CLAP, reason="double_clap")
            self._emit(event)
            self.latency_logger.log(stage="armed_clap", tier="clap")
            return event
        if self.fsm.state == DaemonState.ARMED:
            return None
        return self.on_abort("double_clap")

    def on_abort(self, reason: str = "abort") -> StateChangedEvent | None:
        """Abort any active non-IDLE state immediately back to ``IDLE``."""
        if self.fsm.state == DaemonState.IDLE:
            return None
        self.pending_confirmation = None
        if self.input_guard is not None:
            self.input_guard.deactivate()
        release_all_modifiers()
        event = self.fsm.abort(reason)
        if hasattr(self.speech_branch, "reset"):
            self.speech_branch.reset()  # type: ignore[union-attr]
        self._emit(event)
        self.latency_logger.log(stage="aborted", utterance=reason, tier="abort")
        return event

    def handle_dictation(self, text: str, *, stt_ms: float = 0.0) -> DispatchOutcome:
        """Inject dictated text cleanly through ``OSAdapter.inject_text``."""
        cleaned = text.strip()
        if not cleaned:
            return DispatchOutcome(status="noop", state=self.fsm.state, tier="dictation")
        started = time.perf_counter()
        if self.dry_run:
            res = AdapterResult(ok=True, code="dry_run", message=f"[dry-run] dictate: {cleaned}")
        elif self.adapter is None:
            res = AdapterResult(ok=False, code="missing_adapter", message="No OSAdapter configured")
        else:
            res = self.adapter.inject_text(cleaned)
        exec_ms = (time.perf_counter() - started) * 1000.0
        total_ms = stt_ms + exec_ms
        self.latency_logger.log(
            stage="dictation",
            utterance=cleaned,
            tier=ExecutionTier.DICTATION.value,
            total_ms=total_ms,
            stt_ms=stt_ms,
            exec_ms=exec_ms,
        )
        return DispatchOutcome(
            status="dictated" if res.ok else "rejected",
            state=self.fsm.state,
            tier=ExecutionTier.DICTATION.value,
            message=res.message,
            result=res,
            total_ms=total_ms,
        )

    def _pause_for_confirmation(
        self, plan: ActionPlan, decision: SafetyDecision, probe: ContextProbe, *,
        trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float,
        target_bounds: ScreenRect | None = None,
    ) -> DispatchOutcome:
        return pause_for_confirmation(
            self, plan, decision, probe, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started, target_bounds=target_bounds,
        )

    def _run_live_agent(
        self, utterance: str, probe: ContextProbe, *, tier: ExecutionTier,
        trigger_source: TriggerSource, stt_ms: float, router_ms: float, started: float,
        human_approved: bool = False, action_id: str | None = None,
    ) -> DispatchOutcome:
        return run_live_agent_turn(
            self, utterance, probe, tier=tier, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
            human_approved=human_approved, action_id=action_id,
        )

    def _execute_verified_plan(
        self, plan: ActionPlan, *, risk: RiskTier, human_approved: bool,
        stt_ms: float, router_ms: float, started: float, stage: str, probe: ContextProbe | None = None,
    ) -> DispatchOutcome:
        return execute_verified_plan(
            self, plan, risk=risk, human_approved=human_approved, stt_ms=stt_ms,
            router_ms=router_ms, started=started, stage=stage, probe=probe,
        )

    def _finish_routing(
        self, *, status: Literal["rejected", "escalated", "aborted"], reason: str, utterance: str,
        tier: str, stt_ms: float, router_ms: float, started: float, stage: str,
        decision: SafetyDecision | None = None, plan: ActionPlan | None = None,
    ) -> DispatchOutcome:
        return finish_routing(
            self, status=status, reason=reason, utterance=utterance, tier=tier,
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage=stage, decision=decision, plan=plan,
        )

    def _dispatch_fastpath(
        self, plan: ActionPlan, probe: ContextProbe, cleaned: str,
        trigger_source: TriggerSource, stt_ms: float, t_route: float, started: float,
    ) -> DispatchOutcome:
        return dispatch_fastpath(self, plan, probe, cleaned, trigger_source, stt_ms, t_route, started)

    def _dispatch_systemone(
        self, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource,
        stt_ms: float, t_route: float, started: float,
    ) -> DispatchOutcome:
        return dispatch_systemone(self, probe, cleaned, trigger_source, stt_ms, t_route, started)

    def on_utterance(
        self, text: str, trigger_source: TriggerSource = TriggerSource.VOICE, *, stt_ms: float = 0.0,
    ) -> DispatchOutcome:
        """Route and execute (or pause for confirmation) a finalized utterance."""
        cleaned, _had_goodbye = normalize_utterance_text(text, trigger_source)
        if not cleaned:
            if self.fsm.state == DaemonState.ARMED:
                self._emit(self.fsm.complete("empty_utterance"))
            return DispatchOutcome(status="noop", state=self.fsm.state)

        if self.fsm.state == DaemonState.DICTATING:
            if cleaned.lower() in _DICTATION_STOP_PHRASES:
                self.stop_dictating()
                return DispatchOutcome(status="aborted", state=self.fsm.state, tier="dictation")
            return self.handle_dictation(cleaned, stt_ms=stt_ms)

        if self.fsm.state == DaemonState.AWAITING_CONFIRM:
            return DispatchOutcome(
                status="awaiting_confirm", state=self.fsm.state, action_id=self.fsm.active_action_id,
                message="Explicit confirmation required before accepting new utterances",
            )

        started = time.perf_counter()
        effective_source = trigger_source
        if (
            self.fsm.state == DaemonState.ARMED
            and trigger_source == TriggerSource.VOICE
            and self._armed_trigger is not None
        ):
            effective_source = self._armed_trigger
        if self.fsm.state == DaemonState.IDLE:
            self._emit(self.fsm.arm(effective_source, reason=f"utterance:{effective_source}"))
        if self.fsm.state == DaemonState.ARMED:
            self._armed_trigger = None
            self._emit(self.fsm.begin_routing("utterance_received"))
        elif self.fsm.state == DaemonState.EXECUTING:
            if self.agent_loop is not None:
                self.agent_loop.steerer.steering_history.append(cleaned)
                self.agent_loop.steerer.cancelled_event.set()
            self._emit(self.fsm.steer_mid_task("spoken_steer"))

        probe = self._build_probe(cleaned, effective_source)
        t_route = time.perf_counter()
        plan = self.action_memory.match_followup(cleaned, trigger_source=effective_source) or match_fastpath(
            cleaned, macros=self.macros, apps=self.apps,
            trigger_source=effective_source, min_score=float(self.config.router.tier0_rapidfuzz_min),
        )
        if plan is not None:
            return self._dispatch_fastpath(plan, probe, cleaned, effective_source, stt_ms, t_route, started)
        return self._dispatch_systemone(probe, cleaned, effective_source, stt_ms, t_route, started)

    def confirm_red(self, action_id: str, *, approved: bool) -> DispatchOutcome:
        """Explicit human decision gate for a pending ``RED`` action in ``AWAITING_CONFIRM``."""
        started = time.perf_counter()
        pending = self.pending_confirmation
        if self.fsm.state != DaemonState.AWAITING_CONFIRM or pending is None or pending.action_id != action_id:
            return DispatchOutcome(
                status="rejected", state=self.fsm.state, action_id=action_id,
                message="No matching pending confirmation for action_id",
            )
        self.pending_confirmation = None
        if not approved:
            self._emit(self.fsm.abort(f"red_rejected:{action_id}"))
            self.latency_logger.log(
                stage="red_rejected", utterance=pending.plan.utterance, tier=pending.plan.tier.value,
                total_ms=(time.perf_counter() - started) * 1000.0,
            )
            return DispatchOutcome(
                status="rejected", state=self.fsm.state, action_id=action_id,
                tier=pending.plan.tier.value, message="red_rejected_by_user", plan=pending.plan,
            )
        decision = check_plan_safety(pending.plan, pending.probe, self.config.safety, human_approved=True)
        if not decision.accepted:
            self._emit(self.fsm.abort(decision.reason))
            return DispatchOutcome(
                status="rejected", state=self.fsm.state, action_id=action_id,
                tier=pending.plan.tier.value, message=decision.reason, decision=decision, plan=pending.plan,
            )
        return self._execute_verified_plan(
            pending.plan, risk=RiskTier.RED, human_approved=True, stt_ms=pending.stt_ms,
            router_ms=pending.router_ms, started=started, stage="executed_red_approved", probe=pending.probe,
        )


__all__ = [
    "DispatchOutcome",
    "HeadlessDaemon",
    "KeytermTarget",
    "LatencyLogger",
    "LatencyRecord",
    "PendingConfirmation",
    "current_rss_mb",
]
