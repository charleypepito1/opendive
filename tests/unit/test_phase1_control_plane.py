"""Unit and chaos tests for Phase 1: 7-state FSM, ControlPlane, ActuatorGate, ContextBinder, and Rehearsal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pytest

from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.cli import main as cli_main
from opendive_daemon.context_binding import (
    ContextBinder,
    TriggerContextRef,
    resolve_deictic_reference,
    utterance_targets_different_app,
)
from opendive_daemon.control_plane import ControlPlane
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.rehearsal import run_offline_rehearsal
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.ocu_client import OcuActionResult
from opendive_mcp.planner_llm import PlannerStep
from opendive_mcp.supervisor import McpCallResult
from opendive_os import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionTier,
    HoldStateEvent,
    PlanCardEvent,
    ResumeHoldEvent,
    RevisePlanEvent,
    RiskTier,
    ScreenRect,
    TriggerSource,
    WsEnvelope,
)
from opendive_router.state_machine import DaemonStateMachine, InvalidTransitionError


class _MutableAdapter:
    def __init__(self, app: str = "Chrome", title: str = "PR #42", url: str | None = "https://github.com/org/repo/pull/42") -> None:
        self.app, self.title, self.url = app, title, url
        self.calls: list[tuple[str, Any]] = []

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]:
        return "darwin"

    def detect_session_type(self) -> str:
        return "aqua"

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name=self.app, window_title=self.title, url=self.url)

    def list_installed_apps(self) -> list[AppEntry]:
        return [AppEntry(name="Spotify", path="/Applications/Spotify.app"), AppEntry(name="Chrome", path="/Applications/Google Chrome.app")]

    def _rec(self, name: str, arg: Any) -> AdapterResult:
        self.calls.append((name, arg))
        return AdapterResult(ok=True, code="ok", message=f"{name}:{arg}")

    def open_app(self, app_name_or_path: str) -> AdapterResult: return self._rec("open_app", app_name_or_path)
    def focus_app(self, app_name: str) -> AdapterResult: return self._rec("focus_app", app_name)
    def open_url(self, url: str) -> AdapterResult: return self._rec("open_url", url)
    def media_control(self, command: MediaCommand) -> AdapterResult: return self._rec("media_control", command.value)
    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult: return self._rec("volume_control", (command.value, level))
    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult: return self._rec("window_manage", (command.value, target))
    def clipboard_read(self) -> AdapterResult: return AdapterResult(ok=True, code="ok", message="")
    def clipboard_write(self, text: str) -> AdapterResult: return self._rec("clipboard_write", text)
    def inject_text(self, text: str) -> AdapterResult: return self._rec("inject_text", text)


# --- 1. 7-State FSM with Latched HELD ---


def test_fsm_latched_hold_transitions_and_explicit_resume_invariants() -> None:
    fsm = DaemonStateMachine()
    with pytest.raises(InvalidTransitionError):
        fsm.enter_hold("mouse_override")

    fsm.arm(TriggerSource.HOTKEY)
    fsm.begin_routing()
    fsm.task_context["step"] = 2
    fsm.begin_executing("act-1", risk=RiskTier.GREEN)

    ev_hold = fsm.enter_hold("mouse_override")
    assert (ev_hold.previous_state, ev_hold.state) == (DaemonState.EXECUTING, DaemonState.HELD)
    assert fsm.active_action_id == "act-1"
    assert fsm.task_context == {"step": 2}

    # Never automatic: resume without explicit_user_resume=True, begin_executing, or complete MUST fail.
    with pytest.raises(InvalidTransitionError):
        fsm.resume_from_hold(explicit_user_resume=False)
    with pytest.raises(InvalidTransitionError):
        fsm.begin_executing("act-1", risk=RiskTier.GREEN)
    with pytest.raises(InvalidTransitionError):
        fsm.complete()

    ev_res = fsm.resume_from_hold(explicit_user_resume=True, reason="user_clicked_resume")
    assert (ev_res.previous_state, ev_res.state) == (DaemonState.HELD, DaemonState.EXECUTING)
    assert fsm.task_context == {"step": 2}
    assert fsm.complete().state == DaemonState.IDLE

    # AWAITING_CONFIRM -> HELD -> AWAITING_CONFIRM (gated step) -> abort to IDLE.
    fsm.arm(TriggerSource.VOICE)
    fsm.begin_routing()
    fsm.request_confirmation("act-red", RiskTier.RED)
    assert fsm.enter_hold("user_pause").state == DaemonState.HELD
    ev_gated = fsm.resume_from_hold(explicit_user_resume=True)
    assert ev_gated.state == DaemonState.AWAITING_CONFIRM and fsm.pending_risk == RiskTier.RED
    assert fsm.enter_hold("mouse_override").state == DaemonState.HELD
    assert fsm.abort("double_esc").state == DaemonState.IDLE
    assert fsm.task_context == {} and fsm.hold_reason is None


# --- 2. ControlPlane, ActuatorGate ordering, one-use approvals, & Whyline receipts ---


def test_actuator_gate_strict_priority_order_and_whyline_receipts() -> None:
    now = [10_000]
    cp = ControlPlane(clock_ms=lambda: now[0])
    assert cp.why_didnt_it("t1").reason_code == "unknown"

    ep = cp.begin_task("t1")
    apr = cp.issue_approval("t1", "click", "Delete", risk=RiskTier.RED, ttl_ms=5_000)

    # Hold + blindfold + stale epoch all simultaneously true -> blindfold wins first!
    hold_snap = cp.latch_hold("mouse_override", remaining_steps=["step2"], task_id="t1")
    d1 = cp.gate.authorize("t1", ep.epoch, "click", "Delete", blindfold_blocked=True, approval_id=apr.approval_id)
    assert (d1.allowed, d1.reason_code) == (False, "blindfold_blocked")

    # Without blindfold -> held_by_user beats epoch_stale & approval!
    d2 = cp.gate.authorize("t1", ep.epoch, "click", "Delete", approval_id=apr.approval_id)
    assert (d2.allowed, d2.reason_code) == (False, "held_by_user")

    # Release hold -> old epoch now fails with epoch_stale!
    resumed = cp.compute_soft_takeover_resume({}, lambda _s, _o: False, task_id="t1", expected_epoch=hold_snap.epoch)
    d3 = cp.gate.authorize("t1", ep.epoch, "click", "Delete", approval_id=apr.approval_id)
    assert (d3.allowed, d3.reason_code) == (False, "epoch_stale")
    assert cp.why_didnt_it("t1").reason_code == "epoch_stale"

    # Fresh epoch without approval -> approval_required.
    d4 = cp.gate.authorize("t1", resumed.epoch, "click", "Delete", risk=RiskTier.RED)
    assert (d4.allowed, d4.reason_code) == (False, "approval_required")

    # Issue fresh approval -> expires past ttl_ms.
    apr2 = cp.issue_approval("t1", "click", "Delete", risk=RiskTier.RED, ttl_ms=1_000)
    now[0] += 1_500
    d5 = cp.gate.authorize("t1", apr2.epoch, "click", "Delete", approval_id=apr2.approval_id, risk=RiskTier.RED)
    assert (d5.allowed, d5.reason_code) == (False, "approval_expired")

    # Fresh valid approval -> one-use: first allowed, second denied with approval_already_redeemed.
    apr3 = cp.issue_approval("t1", "click", "Delete", risk=RiskTier.RED, ttl_ms=5_000)
    d6 = cp.gate.authorize("t1", apr3.epoch, "click", "Delete", approval_id=apr3.approval_id, risk=RiskTier.RED)
    assert d6.allowed is True and apr3.redeemed is True
    d7 = cp.gate.authorize("t1", apr3.epoch, "click", "Delete", approval_id=apr3.approval_id, risk=RiskTier.RED)
    assert (d7.allowed, d7.reason_code) == (False, "approval_already_redeemed")
    assert cp.why_didnt_it("t1").reason_code == "approval_already_redeemed"


# --- 3. Latched HOLD Soft Takeover Re-Observe Diff & In-Place Plan Revision ---


def test_soft_takeover_reobserve_skips_manually_satisfied_steps() -> None:
    cp = ControlPlane(clock_ms=lambda: 50_000)
    ep = cp.begin_task("fill-form")
    cp.record_completed_step("fill-form", "open_form")
    snap = cp.latch_hold(
        "mouse_override",
        completed_steps=["open_form"],
        remaining_steps=[("email", "a@b.com"), ("subject", "Hello"), ("submit", True)],
        last_observation={"email": "", "subject": "", "submit": False},
        task_id="fill-form",
    )
    assert snap.epoch > ep.epoch and cp.is_held("fill-form")

    # User manually typed email and subject during HOLD!
    obs_after = {"email": "a@b.com", "subject": "Hello", "submit": False}
    resumed = cp.compute_soft_takeover_resume(
        obs_after, lambda step, obs: obs.get(step[0]) == step[1], task_id="fill-form", expected_epoch=snap.epoch
    )
    assert resumed.epoch > snap.epoch
    assert not cp.is_held("fill-form")
    assert resumed.skipped_steps == [("email", "a@b.com"), ("subject", "Hello")]
    assert resumed.next_steps == [("submit", True)]
    assert cp.completed_steps("fill-form") == ["open_form", ("email", "a@b.com"), ("subject", "Hello")]


def test_revise_plan_bumps_epoch_invalidates_prior_approval_and_preserves_steps() -> None:
    cp = ControlPlane(clock_ms=lambda: 100_000)
    ep = cp.begin_task("send-mail")
    cp.record_completed_step("send-mail", "drafted_body")
    old_apr = cp.issue_approval(
        "send-mail", "click", "Send to All", risk=RiskTier.RED,
        scope="Mail", pending_change="Send draft to all@", verified_evidence="body_verified",
    )
    rev = cp.revise_plan("send-mail", ep.epoch, "target", "Send to Bob")
    assert rev.new_epoch > rev.previous_epoch
    assert rev.invalidated_approval_id == old_apr.approval_id
    assert rev.approval.target == "Send to Bob"
    assert rev.plan_card.target == "Send to Bob"
    assert rev.plan_card.epoch == rev.new_epoch
    assert rev.preserved_completed_steps == ["drafted_body"]

    # Old approval must be rejected as epoch_stale!
    old_dec = cp.redeem_approval(old_apr.approval_id)
    assert (old_dec.allowed, old_dec.reason_code) == (False, "epoch_stale")
    new_dec = cp.redeem_approval(rev.approval.approval_id)
    assert new_dec.allowed is True


# --- 4. Trigger-Time Context Binding & Lightweight Point-and-Talk ---


def test_trigger_context_binding_and_deictic_point_and_talk() -> None:
    now = [200_000]
    adapter = _MutableAdapter(app="Chrome", title="Pull Request #42", url="https://github.com/org/repo/pull/42")
    binder = ContextBinder(clock_ms=lambda: now[0], max_age_ms=15_000)

    # Capture at trigger onset while Chrome is focused & cursor is over (640, 380).
    ref = binder.capture_at_trigger(adapter, TriggerSource.HOTKEY, pointer=(640.0, 380.0))
    assert ref.is_fresh(now[0]) is True
    assert ref.is_fresh(now[0] + 20_000) is False

    # Even if foreground switches to Finder while STT transcribes, daemon binds Chrome!
    adapter.app, adapter.title, adapter.url = "Finder", "Desktop", None
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, context_binder=binder)
    probe = daemon._build_probe("click here on this one", TriggerSource.HOTKEY)
    assert probe.active_app == "Chrome"
    assert probe.active_window_title == "Pull Request #42"
    assert daemon._last_deictic is not None and daemon._last_deictic.resolved is True
    assert (daemon._last_deictic.pointer_x, daemon._last_deictic.pointer_y) == (640.0, 380.0)

    # French fr-CA deictic phrases resolve identically.
    fr_ref = TriggerContextRef("trg-fr", now[0], TriggerSource.VOICE, app_name="Chrome", pointer_x=120.0, pointer_y=240.0)
    for phrase in ("clique ici", "ouvre celui-là", "ici"):
        res = resolve_deictic_reference(phrase, fr_ref)
        assert res.has_deictic and res.resolved and (res.pointer_x, res.pointer_y) == (120.0, 240.0)

    # Explicit app switch ("open Spotify") does NOT force the stale Chrome context.
    assert utterance_targets_different_app("open Spotify", fr_ref) is True
    assert utterance_targets_different_app("open this video", fr_ref) is False
    binder.capture_at_trigger(adapter, TriggerSource.CLAP)
    assert binder.consume_for_probe("open Spotify") is None

    # AudioPipelineRunner captures trigger context on hotkey "arm" before transcription finishes.
    adapter.app, adapter.title = "Slack", "#engineering"
    runner = AudioPipelineRunner(daemon, enable_earcons=False)
    try:
        runner.handle_voice_trigger("arm")
        pending_ref = daemon.context_binder.peek()
        assert pending_ref is not None and pending_ref.app_name == "Slack"
    finally:
        runner.stop()


# --- 5. Daemon confirm_red direct gated step, replay/expiry rejection, HOLD & RevisePlan ---


def test_daemon_confirm_red_executes_gated_step_directly_and_rejects_replay_and_expiry() -> None:
    now = [300_000]
    cp = ControlPlane(clock_ms=lambda: now[0], default_approval_ttl_ms=5_000)
    events: list[Any] = []
    run_task_calls = 0
    ocu_acts: list[tuple[str, str]] = []

    class _DirectOcu:
        async def act(self, action: str, ref: str, **_: Any) -> OcuActionResult:
            ocu_acts.append((action, ref))
            return OcuActionResult(raw=McpCallResult(content=[{"type": "text", "text": "Deleted"}]), ok=True, text="Deleted")

    class _OneShotAgentLoop:
        def __init__(self) -> None:
            self.config = OpenDiveConfig()
            self.change_gate = None

        async def observe(self, _probe: ContextProbe) -> Any:
            from opendive_daemon.agent_backends import ObservationSnapshot

            snap = prune_ax_snapshot({"role": "window", "name": "Notes", "children": [{"role": "button", "name": "Delete Account", "ref": "btn-del"}]})
            return ObservationSnapshot(source="ax", snapshot=snap)

        async def _ensure_ocu(self) -> Any:
            return _DirectOcu()

        async def _ensure_playwright(self) -> Any:
            return None

        async def run_task(self, _utterance: str, _probe: ContextProbe, **_: Any) -> AgentRunResult:
            nonlocal run_task_calls
            run_task_calls += 1
            return AgentRunResult(
                status="needs_confirmation",
                message="Confirm irreversible action: click Delete Account",
                tier=ExecutionTier.TIER2,
                history=["opened_settings"],
                pending_step=PlannerStep(action="click", target_ref="#1", reasoning="Click Delete"),
                target_bounds=ScreenRect(x=10, y=10, width=80, height=30),
            )

    daemon = HeadlessDaemon(
        OpenDiveConfig(), adapter=_MutableAdapter("Notes"), on_event=events.append,
        agent_loop=_OneShotAgentLoop(), control_plane=cp,  # type: ignore[arg-type]
    )
    paused = daemon.on_utterance("delete my account", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm" and paused.action_id is not None
    # Note: destructive utterance fast-pauses before agent_loop; now test mid-task agent RED pause directly!
    daemon.confirm_red(paused.action_id, approved=False)

    mid = daemon.on_utterance("press the red button", TriggerSource.HOTKEY)
    assert mid.status == "awaiting_confirm" and mid.action_id is not None
    assert run_task_calls == 1
    assert any(isinstance(e, PlanCardEvent) and e.approval_id == mid.action_id for e in events)

    # Approve -> executes gated step directly WITHOUT restarting run_task() from step 1!
    approved = daemon.confirm_red(mid.action_id, approved=True)
    assert approved.status == "executed"
    assert run_task_calls == 1
    assert ocu_acts == [("click", "btn-del")]

    # Replay of same approval_id MUST fail with approval_already_redeemed!
    replay = daemon.confirm_red(mid.action_id, approved=True)
    assert replay.status == "rejected" and replay.message == "approval_already_redeemed"
    assert len(ocu_acts) == 1

    # Expired approval rejection check.
    mid2 = daemon.on_utterance("press the red button again", TriggerSource.HOTKEY)
    assert mid2.action_id is not None
    now[0] += 10_000
    expired = daemon.confirm_red(mid2.action_id, approved=True)
    assert expired.status == "rejected" and expired.message == "approval_expired"
    assert daemon.fsm.state == DaemonState.IDLE


def test_daemon_mouse_takeover_hold_resume_and_revise_plan_events() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=_MutableAdapter("Mail"), dry_run=True, on_event=events.append)

    paused = daemon.on_utterance("send email to everyone", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm" and paused.action_id is not None
    plan_cards = [e for e in events if isinstance(e, PlanCardEvent)]
    assert plan_cards

    # Edit-the-Plan in-place revision bumps epoch & invalidates old approval.
    rev = daemon.revise_pending_plan(plan_cards[-1].task_id, plan_cards[-1].epoch, "target", "Bob only")
    assert rev.plan_card.target == "Bob only"
    assert daemon.confirm_red(paused.action_id, approved=True).message == "epoch_stale"

    # Mouse takeover while AWAITING_CONFIRM latches HOLD emitting HoldStateEvent(held=True).
    hold_evt = daemon.handle_mouse_takeover("mouse_override")
    assert isinstance(hold_evt, HoldStateEvent) and hold_evt.held is True
    assert daemon.fsm.state == DaemonState.HELD
    assert daemon.on_utterance("mute", TriggerSource.VOICE).message == "held_by_user"

    # Explicit user resume from HOLD lands back in AWAITING_CONFIRM with fresh PlanCardEvent.
    res = daemon.resume_from_hold(hold_evt.task_id, hold_evt.epoch, action="resume")
    assert res.status == "awaiting_confirm" and daemon.fsm.state == DaemonState.AWAITING_CONFIRM

    # Validate WS protocol serialization of ResumeHoldEvent & RevisePlanEvent.
    e1 = WsEnvelope(seq=1, timestamp_ms=10, event=ResumeHoldEvent(task_id=hold_evt.task_id, epoch=hold_evt.epoch, action="resume"))
    e2 = WsEnvelope(seq=2, timestamp_ms=11, event=RevisePlanEvent(task_id=hold_evt.task_id, epoch=rev.new_epoch, slot="target", value="Bob"))
    assert WsEnvelope.model_validate_json(e1.model_dump_json()) == e1
    assert WsEnvelope.model_validate_json(e2.model_dump_json()) == e2


# --- 6. Offline App-Owned Typed First-Run Rehearsal & CLI ---


def test_offline_rehearsal_and_cli_subcommand(capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))

    report = run_offline_rehearsal()
    assert report.ok is True
    assert len(report.steps) == 3
    assert report.fixture_state["fields"]["status"] == "published"
    assert report.fixture_state["fields"]["subject"] == "Q4 Launch Ready"
    reason_codes = {r["reason_code"] for r in report.receipts}
    assert {"held_by_user", "approval_required", "approval_already_redeemed", "allowed"}.issubset(reason_codes)

    rc = cli_main(["rehearsal", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and len(payload["steps"]) == 3
