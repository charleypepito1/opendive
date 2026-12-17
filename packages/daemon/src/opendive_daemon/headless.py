"""Headless OpenDive daemon orchestrator (FSM, Tier-0/System-1 routing, safety gate, dictation)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal
from uuid import uuid4

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.cli import execute_plan
from opendive_daemon.dispatch_helpers import (
    DispatchOutcome,
    KeytermTarget,
    PendingConfirmation,
    build_escalated_plan,
    run_live_agent_turn,
)
from opendive_daemon.telemetry import LatencyLogger, LatencyRecord, current_rss_mb
from opendive_mcp.mouse_guard import PhysicalOverrideGuard
from opendive_mcp.mouse_hook import release_all_modifiers
from opendive_os import AdapterResult, AppEntry, OSAdapter
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ActionResultEvent,
    ConfirmRequestEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    ModeChangedEvent,
    RiskTier,
    ScreenRect,
    StateChangedEvent,
    StatusUpdateEvent,
    TriggerSource,
)
from opendive_router import (
    DaemonStateMachine,
    RecentActionMemory,
    SafetyDecision,
    StructuredChatRouter,
    SystemOneClient,
    SystemOneError,
    check_plan_safety,
    evaluate_systemone,
    is_destructive_utterance,
    match_fastpath,
)
from opendive_router.safety_gate import blindfold_config_from_safety, check_blindfold

_DICTATION_STOP_PHRASES: frozenset[str] = frozenset(
    {"stop dictating", "stop dictation", "exit dictation", "end dictation"}
)
_MCP_KINDS: frozenset[ActionKind] = frozenset(
    {ActionKind.MCP_DESKTOP, ActionKind.MCP_BROWSER, ActionKind.VISION_GROUND}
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
            update={"execution_mode": mode, "scoped_app": scoped_app if scoped_app is not None else self.config.safety.scoped_app}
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
        self,
        plan: ActionPlan,
        decision: SafetyDecision,
        probe: ContextProbe,
        *,
        trigger_source: TriggerSource,
        stt_ms: float,
        router_ms: float,
        started: float,
        target_bounds: ScreenRect | None = None,
    ) -> DispatchOutcome:
        risk = RiskTier.RED if decision.risk == RiskTier.RED else RiskTier.YELLOW
        self._emit(self.fsm.request_confirmation(plan.action_id, risk, reason=decision.reason))
        self.pending_confirmation = PendingConfirmation(
            plan.action_id, plan, decision, probe, trigger_source, stt_ms, router_ms
        )
        self._emit(
            ConfirmRequestEvent(
                action_id=plan.action_id,
                risk="red" if risk == RiskTier.RED else "yellow",
                title=f"Confirm {risk.value} action",
                summary=plan.summary,
                details=decision.reason,
                countdown_ms=decision.veto_countdown_ms,
                target_bounds=target_bounds,
            )
        )
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
        self.latency_logger.log(
            stage="awaiting_confirm",
            utterance=plan.utterance,
            tier=plan.tier.value,
            total_ms=total_ms,
            stt_ms=stt_ms,
            router_ms=router_ms,
        )
        return DispatchOutcome(
            status="awaiting_confirm",
            state=self.fsm.state,
            action_id=plan.action_id,
            tier=plan.tier.value,
            message=decision.reason,
            decision=decision,
            plan=plan,
            total_ms=total_ms,
        )

    def _run_live_agent(
        self,
        utterance: str,
        probe: ContextProbe,
        *,
        tier: ExecutionTier,
        trigger_source: TriggerSource,
        stt_ms: float,
        router_ms: float,
        started: float,
        human_approved: bool = False,
        action_id: str | None = None,
    ) -> DispatchOutcome:
        return run_live_agent_turn(
            self, utterance, probe, tier=tier, trigger_source=trigger_source,
            stt_ms=stt_ms, router_ms=router_ms, started=started,
            human_approved=human_approved, action_id=action_id,
        )

    def _execute_verified_plan(
        self,
        plan: ActionPlan,
        *,
        risk: RiskTier,
        human_approved: bool,
        stt_ms: float,
        router_ms: float,
        started: float,
        stage: str,
        probe: ContextProbe | None = None,
    ) -> DispatchOutcome:
        if all(step.kind in _MCP_KINDS for step in plan.steps) and self.agent_loop is not None:
            resolved_probe = probe or self._build_probe(plan.utterance, plan.trigger_source)
            return self._run_live_agent(
                plan.utterance, resolved_probe, tier=plan.tier, trigger_source=plan.trigger_source,
                stt_ms=stt_ms, router_ms=router_ms, started=started,
                human_approved=human_approved, action_id=plan.action_id,
            )
        self._emit(
            self.fsm.begin_executing(plan.action_id, risk=risk, human_approved=human_approved)
        )
        t_exec = time.perf_counter()
        if all(step.kind in _MCP_KINDS for step in plan.steps):
            res = AdapterResult(
                ok=True,
                code="dry_run" if self.dry_run else "approved_handoff",
                message=f"Approved execution: {plan.summary}",
            )
        else:
            res = execute_plan(plan, self.adapter, dry_run=self.dry_run)
        exec_ms = (time.perf_counter() - t_exec) * 1000.0
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0

        if self.fsm.state != DaemonState.EXECUTING:
            return DispatchOutcome(
                status="aborted", state=self.fsm.state, action_id=plan.action_id,
                tier=plan.tier.value, message="aborted_during_execution",
                result=res, plan=plan, total_ms=total_ms,
            )

        self.recent_actions.append(plan.summary)
        if res.ok:
            self.action_memory.record(plan)
        self._emit(self.fsm.complete("executed"))
        self._emit(
            ActionResultEvent(
                action_id=plan.action_id,
                status="ok" if res.ok else "error",
                message=res.message,
                tier=plan.tier,
                latency_ms=total_ms,
            )
        )
        self.latency_logger.log(
            stage=stage, utterance=plan.utterance, tier=plan.tier.value,
            total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms, exec_ms=exec_ms,
        )
        return DispatchOutcome(
            status="executed" if res.ok else "rejected", state=self.fsm.state,
            action_id=plan.action_id, tier=plan.tier.value,
            message=res.message, result=res, plan=plan, total_ms=total_ms,
        )

    def _finish_routing(
        self,
        *,
        status: Literal["rejected", "escalated", "aborted"],
        reason: str,
        utterance: str,
        tier: str,
        stt_ms: float,
        router_ms: float,
        started: float,
        stage: str,
        decision: SafetyDecision | None = None,
        plan: ActionPlan | None = None,
    ) -> DispatchOutcome:
        self._emit(self.fsm.complete(reason))
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
        try:
            evt_tier = ExecutionTier(tier)
        except ValueError:
            evt_tier = ExecutionTier.TIER1
        if reason == "ESCALATE_SYSTEM1":
            from opendive_daemon.local_llm_manager import diagnose_router_readiness

            readiness = diagnose_router_readiness(self.config)
            hud_msg = (
                f'Heard "{utterance}" - {readiness.title}. {readiness.action_hint}'.strip()
                if not readiness.ready
                else f'Heard "{utterance}" - add an AI router in Tray -> Setup, or try "open notepad" / "volume up"'
            )
            evt_status: Literal["ok", "cancelled", "rejected", "error"] = "rejected"
        elif status == "escalated":
            hud_msg = f'Heard "{utterance}" -> routed to {tier}'
            evt_status = "ok"
        elif status == "aborted":
            hud_msg = "Cancelled"
            evt_status = "cancelled"
        else:
            hud_msg = f'Heard "{utterance}" - {reason}'
            evt_status = "error" if stage == "error" else "rejected"
        self._emit(
            ActionResultEvent(
                action_id=plan.action_id if plan is not None else f"route-{uuid4().hex[:8]}",
                status=evt_status,
                message=hud_msg,
                tier=evt_tier,
                latency_ms=max(0.0, total_ms),
            )
        )
        self.latency_logger.log(
            stage=stage, utterance=utterance, tier=tier,
            total_ms=total_ms, stt_ms=stt_ms, router_ms=router_ms,
        )
        return DispatchOutcome(
            status=status, state=self.fsm.state,
            action_id=plan.action_id if plan is not None else None,
            tier=tier, message=reason, decision=decision, plan=plan, total_ms=total_ms,
        )

    def on_utterance(
        self,
        text: str,
        trigger_source: TriggerSource = TriggerSource.VOICE,
        *,
        stt_ms: float = 0.0,
    ) -> DispatchOutcome:
        """Route and execute (or pause for confirmation) a finalized utterance."""
        from opendive_audio.speech_branch import strip_goodbye_word

        cleaned, _had_goodbye = strip_goodbye_word(text)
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
                status="awaiting_confirm", state=self.fsm.state,
                action_id=self.fsm.active_action_id,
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

    def _dispatch_fastpath(
        self, plan: ActionPlan, probe: ContextProbe, cleaned: str,
        trigger_source: TriggerSource, stt_ms: float, t_route: float, started: float,
    ) -> DispatchOutcome:
        router_ms = (time.perf_counter() - t_route) * 1000.0
        if plan.steps and all(step.kind == ActionKind.CANCEL for step in plan.steps):
            return self._finish_routing(
                status="aborted", reason="cancelled", utterance=cleaned, tier=plan.tier.value,
                stt_ms=stt_ms, router_ms=router_ms, started=started, stage="cancelled", plan=plan,
            )
        decision = check_plan_safety(plan, probe, self.config.safety)
        if decision.blocked_by_blindfold:
            return self._finish_routing(
                status="rejected", reason=decision.reason, utterance=cleaned, tier=plan.tier.value,
                stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected",
                decision=decision, plan=plan,
            )
        if decision.risk in {RiskTier.RED, RiskTier.YELLOW}:
            return self._pause_for_confirmation(
                plan, decision, probe, trigger_source=trigger_source,
                stt_ms=stt_ms, router_ms=router_ms, started=started,
            )
        return self._execute_verified_plan(
            plan, risk=RiskTier.GREEN, human_approved=False, stt_ms=stt_ms,
            router_ms=router_ms, started=started, stage="executed",
        )

    def _dispatch_systemone(
        self, probe: ContextProbe, cleaned: str, trigger_source: TriggerSource,
        stt_ms: float, t_route: float, started: float,
    ) -> DispatchOutcome:
        explicit_trigger = trigger_source in {
            TriggerSource.HOTKEY, TriggerSource.CLAP, TriggerSource.TYPED, TriggerSource.CLI,
        }
        blindfolded = check_blindfold(probe, blindfold_config_from_safety(self.config.safety)).blocked
        if (
            explicit_trigger
            and self.config.router.skip_systemone_on_explicit_trigger
            and self.agent_loop is not None
        ):
            router_ms = (time.perf_counter() - t_route) * 1000.0
            if blindfolded:
                return self._finish_routing(
                    status="rejected", reason="sensitive_app_blindfold", utterance=cleaned,
                    tier="system1", stt_ms=stt_ms, router_ms=router_ms, started=started,
                    stage="rejected",
                )
            destructive, rule_name = is_destructive_utterance(cleaned)
            if destructive:
                red_plan = build_escalated_plan(
                    cleaned, tier=ExecutionTier.TIER2, risk=RiskTier.RED,
                    trigger_source=trigger_source,
                    summary=f"Destructive command ({rule_name}): {cleaned}",
                    requires_confirmation=True,
                )
                decision = check_plan_safety(red_plan, probe, self.config.safety)
                return self._pause_for_confirmation(
                    red_plan, decision, probe, trigger_source=trigger_source,
                    stt_ms=stt_ms, router_ms=router_ms, started=started,
                )
            lower_q = cleaned.lower()
            is_qa = lower_q.endswith("?") or lower_q.startswith(
                ("what's on", "what is on", "read the screen", "what does this say", "summarize this")
            )
            direct_tier = ExecutionTier.QA if is_qa else ExecutionTier.TIER2
            self._emit(
                StatusUpdateEvent(
                    phase="thinking",
                    detail=f"Checking {probe.active_app or 'screen'}…",
                )
            )
            return self._run_live_agent(
                cleaned, probe, tier=direct_tier, trigger_source=trigger_source,
                stt_ms=stt_ms, router_ms=router_ms, started=started,
            )
        if self.systemone_client is not None:
            try:
                outcome = self.systemone_client.route_sync(probe)
            except SystemOneError as exc:
                router_ms = (time.perf_counter() - t_route) * 1000.0
                destructive, _ = is_destructive_utterance(cleaned)
                if explicit_trigger and self.agent_loop is not None and not blindfolded and not destructive:
                    return self._run_live_agent(
                        cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source,
                        stt_ms=stt_ms, router_ms=router_ms, started=started,
                    )
                return self._finish_routing(
                    status="rejected", reason=str(exc), utterance=cleaned, tier="system1",
                    stt_ms=stt_ms, router_ms=router_ms, started=started, stage="error",
                )
            router_ms = (time.perf_counter() - t_route) * 1000.0
            decision = evaluate_systemone(outcome.result, probe, outcome.thresholds, self.config.safety)
            if decision.risk == RiskTier.RED and (decision.accepted or decision.forced_red_override):
                red_plan = build_escalated_plan(
                    cleaned, tier=decision.escalation_tier or ExecutionTier.TIER2, risk=RiskTier.RED,
                    trigger_source=trigger_source, summary=f"Destructive action: {cleaned}",
                    requires_confirmation=True,
                )
                return self._pause_for_confirmation(
                    red_plan, decision, probe, trigger_source=trigger_source,
                    stt_ms=stt_ms, router_ms=router_ms, started=started,
                )
            if not decision.accepted:
                if (
                    explicit_trigger
                    and self.agent_loop is not None
                    and not decision.blocked_by_blindfold
                    and not blindfolded
                    and decision.reason in {"low_choice_prob", "low_margin", "other_or_unclear", "low_directed_prob"}
                ):
                    return self._run_live_agent(
                        cleaned, probe, tier=decision.escalation_tier or ExecutionTier.TIER2,
                        trigger_source=trigger_source, stt_ms=stt_ms, router_ms=router_ms, started=started,
                    )
                return self._finish_routing(
                    status="rejected", reason=decision.reason, utterance=cleaned, tier="system1",
                    stt_ms=stt_ms, router_ms=router_ms, started=started, stage="rejected", decision=decision,
                )
            tier = decision.escalation_tier or ExecutionTier.TIER2
            if decision.risk == RiskTier.YELLOW:
                yellow_plan = build_escalated_plan(
                    cleaned, tier=tier, risk=RiskTier.YELLOW, trigger_source=trigger_source,
                    summary=cleaned, requires_confirmation=True, veto_countdown_ms=decision.veto_countdown_ms,
                )
                return self._pause_for_confirmation(
                    yellow_plan, decision, probe, trigger_source=trigger_source,
                    stt_ms=stt_ms, router_ms=router_ms, started=started,
                )
            if self.agent_loop is not None and tier in {
                ExecutionTier.QA, ExecutionTier.TIER2, ExecutionTier.TIER3A, ExecutionTier.TIER3B,
            }:
                return self._run_live_agent(
                    cleaned, probe, tier=tier, trigger_source=trigger_source,
                    stt_ms=stt_ms, router_ms=router_ms, started=started,
                )
            return self._finish_routing(
                status="escalated", reason=decision.reason, utterance=cleaned, tier=tier.value,
                stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated", decision=decision,
            )

        router_ms = (time.perf_counter() - t_route) * 1000.0
        destructive, rule_name = is_destructive_utterance(cleaned)
        if destructive:
            red_plan = build_escalated_plan(
                cleaned, tier=ExecutionTier.TIER2, risk=RiskTier.RED, trigger_source=trigger_source,
                summary=f"Destructive command ({rule_name}): {cleaned}", requires_confirmation=True,
            )
            decision = check_plan_safety(red_plan, probe, self.config.safety)
            return self._pause_for_confirmation(
                red_plan, decision, probe, trigger_source=trigger_source,
                stt_ms=stt_ms, router_ms=router_ms, started=started,
            )
        if explicit_trigger and self.agent_loop is not None and not blindfolded:
            return self._run_live_agent(
                cleaned, probe, tier=ExecutionTier.TIER2, trigger_source=trigger_source,
                stt_ms=stt_ms, router_ms=router_ms, started=started,
            )
        return self._finish_routing(
            status="escalated", reason="ESCALATE_SYSTEM1", utterance=cleaned, tier="system1",
            stt_ms=stt_ms, router_ms=router_ms, started=started, stage="escalated",
        )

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
