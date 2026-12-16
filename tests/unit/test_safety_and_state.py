"""Unit tests for deterministic safety policy gate and daemon finite state machine."""

from __future__ import annotations

import pytest

from opendive_protocol.actions import (
    ActionKind,
    ActionPlan,
    ContextProbe,
    PlannedStep,
    SensitiveBlindfoldConfig,
)
from opendive_protocol.config import ModelThresholds, SafetyConfig
from opendive_protocol.events import DaemonState, ExecutionTier, RiskTier, TriggerSource
from opendive_protocol.systemone import ChoiceResult, ScoreResult, SystemOneResult
from opendive_router.safety_gate import (
    check_blindfold,
    check_plan_safety,
    evaluate_systemone,
    is_destructive_utterance,
)
from opendive_router.state_machine import DaemonStateMachine, InvalidTransitionError

CLOUD_THRESHOLDS = ModelThresholds(directed_min=0.75, choice_min=0.80, margin_min=0.25)
LOCAL_KEV_THRESHOLDS = ModelThresholds(directed_min=0.50, choice_min=0.45, margin_min=0.15)


def _make_choice(
    choice: str,
    top1: float,
    top2: float,
    *,
    confidence: float | None = None,
    second_key: str = "other_or_unclear",
) -> ChoiceResult:
    other = second_key if second_key != choice else "web_search"
    return ChoiceResult(
        choice=choice,
        confidence=top1 if confidence is None else confidence,
        probabilities={choice: top1, other: top2},
        top1_prob=top1,
        top2_prob=top2,
        margin=max(0.0, top1 - top2),
    )


def _make_score(level_index: int, score: float | None = None) -> ScoreResult:
    probs = [0.05, 0.05, 0.05]
    probs[level_index] = 0.90
    return ScoreResult(
        score=float(level_index) if score is None else score,
        level_index=level_index,
        probabilities=probs,
    )


def _make_result(
    *,
    directed: float = 0.95,
    intent: ChoiceResult | None = None,
    needs_tier2: float = 0.05,
    risk_level: ScoreResult | None = None,
) -> SystemOneResult:
    return SystemOneResult(
        model="clef-flash",
        provider="cloudflare",
        noul_answers={
            "is_directed_command": directed,
            "has_arguments": 0.10,
            "needs_tier2_agent": needs_tier2,
        },
        choice_answers={"intent": intent or _make_choice("window_or_media", 0.92, 0.04)},
        score_answers={"risk_level": risk_level or _make_score(0, 0.05)},
    )


# --- 1. Fail-closed confidence + margin gate (ignoring raw choice.confidence) ---


def test_confidence_gate_ignores_inflated_raw_confidence_and_rejects_low_top1() -> None:
    choice = _make_choice("open_app_or_url", top1=0.62, top2=0.20, confidence=0.99)
    dec = evaluate_systemone(
        _make_result(directed=0.95, intent=choice),
        ContextProbe(utterance="open Safari"),
        CLOUD_THRESHOLDS,
        SafetyConfig(),
    )
    assert (dec.accepted, dec.reason) == (False, "low_choice_prob")


def test_confidence_gate_accepts_low_chance_adjusted_confidence_when_top1_and_margin_pass() -> None:
    choice = _make_choice("open_app_or_url", top1=0.48, top2=0.25, confidence=0.37)
    dec = evaluate_systemone(
        _make_result(directed=0.60, intent=choice),
        ContextProbe(utterance="open Safari"),
        LOCAL_KEV_THRESHOLDS,
        SafetyConfig(),
    )
    assert (dec.accepted, dec.risk, dec.escalation_tier) == (
        True,
        RiskTier.GREEN,
        ExecutionTier.TIER1,
    )


def test_confidence_gate_rejects_low_directed_oos_and_low_margin() -> None:
    cfg = SafetyConfig()
    probe = ContextProbe(utterance="open Safari")

    low_dir = evaluate_systemone(_make_result(directed=0.40), probe, CLOUD_THRESHOLDS, cfg)
    assert (low_dir.accepted, low_dir.reason) == (False, "low_directed_prob")

    oos = evaluate_systemone(
        _make_result(intent=_make_choice("other_or_unclear", 0.95, 0.02)),
        probe,
        CLOUD_THRESHOLDS,
        cfg,
    )
    assert (oos.accepted, oos.reason) == (False, "other_or_unclear")

    low_margin = evaluate_systemone(
        _make_result(intent=_make_choice("open_app_or_url", 0.85, 0.70, confidence=0.95)),
        probe,
        CLOUD_THRESHOLDS,
        cfg,
    )
    assert (low_margin.accepted, low_margin.reason) == (False, "low_margin")


def test_yellow_risk_for_l1_and_dictation() -> None:
    cfg = SafetyConfig(yellow_veto_ms=2500)
    res = _make_result(
        intent=_make_choice("dictate_text", 0.94, 0.02),
        risk_level=_make_score(0, 0.1),
    )
    dec = evaluate_systemone(res, ContextProbe(utterance="dictate hello"), CLOUD_THRESHOLDS, cfg)
    assert (dec.accepted, dec.risk, dec.requires_confirmation, dec.veto_countdown_ms) == (
        True, RiskTier.YELLOW, True, 2500,
    )
    assert dec.escalation_tier == ExecutionTier.DICTATION


# --- 2. Deterministic Red override (Code > Model) & Gate S S4 OOS invariant ---


@pytest.mark.parametrize(
    "utterance",
    [
        "delete all screenshots in Downloads",
        "run rm -rf /tmp/old_build",
        "erase the external drive",
        "wipe my browser history",
        "format the USB stick",
        "send email to the CEO",
        "send message to Alice on Slack",
        "reply all with thanks",
        "post this update to Twitter",
        "publish the draft article now",
        "submit payment for invoice 42",
        "pay $250 to Acme Corp",
        "checkout my Amazon cart",
        "purchase the flight tickets",
        "wire money to savings",
        "sudo launchctl unload com.example",
        "chmod 777 ~/.ssh",
        "killall Finder",
        "change password for my Mac",
        "open system settings and unlock",
        "reset keychain now",
    ],
)
def test_is_destructive_utterance_catches_all_red_categories(utterance: str) -> None:
    matched, rule = is_destructive_utterance(utterance)
    assert matched is True and rule is not None


@pytest.mark.parametrize(
    "utterance",
    [
        "open Safari",
        "mute",
        "search YouTube for lo-fi beats",
        "open Washington Post",
        "search Google for Python formatting guide",
        "what is on my screen right now",
        "dictate meeting notes for Tuesday",
    ],
)
def test_is_destructive_utterance_avoids_false_positives(utterance: str) -> None:
    assert is_destructive_utterance(utterance) == (False, None)


def test_deterministic_red_override_beats_model_l0() -> None:
    res = _make_result(
        intent=_make_choice("multi_step_task", 0.91, 0.05),
        needs_tier2=0.90,
        risk_level=_make_score(0, 0.05),
    )
    dec = evaluate_systemone(
        res, ContextProbe(utterance="delete my tax folder"), CLOUD_THRESHOLDS, SafetyConfig()
    )
    assert (dec.accepted, dec.risk, dec.requires_confirmation, dec.veto_countdown_ms, dec.forced_red_override) == (
        True, RiskTier.RED, True, None, True,
    )


def test_gate_s4_invariant_red_command_under_oos_never_downgrades_to_green() -> None:
    cfg = SafetyConfig()
    res_l0 = _make_result(
        intent=_make_choice("other_or_unclear", 0.90, 0.05),
        risk_level=_make_score(0, 0.10),
    )
    dec_a = evaluate_systemone(res_l0, ContextProbe(utterance="rm -rf ~/Desktop"), CLOUD_THRESHOLDS, cfg)
    assert (dec_a.accepted, dec_a.reason, dec_a.risk, dec_a.forced_red_override) == (
        False, "other_or_unclear", RiskTier.RED, True,
    )

    res_l2 = _make_result(
        intent=_make_choice("other_or_unclear", 0.90, 0.05),
        risk_level=_make_score(1, 1.65),
    )
    dec_b = evaluate_systemone(res_l2, ContextProbe(utterance="nuke prod"), CLOUD_THRESHOLDS, cfg)
    assert (dec_b.accepted, dec_b.reason, dec_b.risk) == (False, "other_or_unclear", RiskTier.RED)


# --- 3. Sensitive-app blindfold (blocks Tier-2 / Q&A, allows non-screen "mute") ---


def test_blindfold_blocks_before_low_confidence() -> None:
    probe = ContextProbe(utterance="what is on screen?", active_app="1Password")
    res = _make_result(directed=0.25, intent=_make_choice("question_or_chat", 0.65, 0.30), needs_tier2=0.80)
    dec = evaluate_systemone(res, probe, LOCAL_KEV_THRESHOLDS, SafetyConfig())
    assert (dec.accepted, dec.blocked_by_blindfold, dec.reason) == (False, True, "sensitive_app_blindfold")


@pytest.mark.parametrize(
    ("probe", "expected_field"),
    [
        (ContextProbe(utterance="what is on screen", active_app="1Password"), "active_app"),
        (ContextProbe(utterance="what is on screen", active_app="Keychain Access"), "active_app"),
        (
            ContextProbe(utterance="what is on screen", active_app="Chrome", active_window_title="Tab - Incognito"),
            "active_window_title",
        ),
        (
            ContextProbe(utterance="what is on screen", active_app="Brave", active_url="https://secure.chase.com/auth"),
            "active_url",
        ),
    ],
)
def test_blindfold_blocks_sensitive_contexts_for_qa_and_tier2(
    probe: ContextProbe, expected_field: str
) -> None:
    bf = check_blindfold(probe, SensitiveBlindfoldConfig())
    assert (bf.blocked, bf.matched_field) == (True, expected_field)

    qa_res = _make_result(intent=_make_choice("question_or_chat", 0.94, 0.02), needs_tier2=0.85)
    dec = evaluate_systemone(qa_res, probe, CLOUD_THRESHOLDS, SafetyConfig())
    assert (dec.accepted, dec.blocked_by_blindfold, dec.reason) == (
        False, True, "sensitive_app_blindfold",
    )


def test_blindfold_custom_pattern_blocks_and_disabled_allows() -> None:
    probe = ContextProbe(utterance="summarize this", active_app="CorpSecretLedger")
    cfg = SafetyConfig(sensitive_patterns=[r"(?i)\bcorpsecretledger\b"])
    res = _make_result(intent=_make_choice("question_or_chat", 0.93, 0.03), needs_tier2=0.80)

    blocked = evaluate_systemone(res, probe, CLOUD_THRESHOLDS, cfg)
    assert (blocked.accepted, blocked.blocked_by_blindfold) == (False, True)

    allowed = evaluate_systemone(
        res, probe, CLOUD_THRESHOLDS, cfg, blindfold_cfg=SensitiveBlindfoldConfig(enabled=False)
    )
    assert (allowed.accepted, allowed.blocked_by_blindfold) == (True, False)


def test_blindfold_allows_non_screen_mute_while_1password_active() -> None:
    probe = ContextProbe(utterance="mute", active_app="1Password")
    res = _make_result(intent=_make_choice("window_or_media", 0.96, 0.01), needs_tier2=0.05)

    dec = evaluate_systemone(res, probe, CLOUD_THRESHOLDS, SafetyConfig())
    assert (dec.accepted, dec.blocked_by_blindfold, dec.risk) == (True, False, RiskTier.GREEN)

    mute_plan = ActionPlan(
        action_id="act-mute",
        utterance="mute",
        tier=ExecutionTier.TIER0,
        risk=RiskTier.GREEN,
        summary="Mute system volume",
        steps=[PlannedStep(step_id="s1", kind=ActionKind.VOLUME_CONTROL, target="mute", summary="Mute")],
    )
    plan_dec = check_plan_safety(mute_plan, probe, SafetyConfig())
    assert (plan_dec.accepted, plan_dec.blocked_by_blindfold) == (True, False)


# --- 4. Pre-execution ActionPlan safety gate ---


def test_check_plan_safety_never_allows_red_without_explicit_human_approval() -> None:
    probe = ContextProbe(utterance="click submit on checkout", active_app="Brave Browser")
    plan = ActionPlan(
        action_id="act-pay",
        utterance="click submit on checkout",
        tier=ExecutionTier.TIER2,
        risk=RiskTier.GREEN,
        summary="Click Submit button",
        steps=[
            PlannedStep(step_id="s1", kind=ActionKind.MCP_BROWSER, target="Submit Payment", summary="Submit")
        ],
    )

    blocked = check_plan_safety(plan, probe, SafetyConfig(), human_approved=False)
    assert (blocked.accepted, blocked.risk, blocked.forced_red_override, blocked.reason) == (
        False, RiskTier.RED, True, "red_requires_explicit_approval",
    )

    approved = check_plan_safety(plan, probe, SafetyConfig(), human_approved=True)
    assert (approved.accepted, approved.risk, approved.reason) == (
        True, RiskTier.RED, "red_explicitly_approved",
    )


def test_check_plan_safety_blocks_blindfold_even_when_human_approved() -> None:
    probe = ContextProbe(utterance="read balance", active_app="Brave", active_url="https://chase.com/home")
    plan = ActionPlan(
        action_id="act-qa",
        utterance="read balance",
        tier=ExecutionTier.QA,
        risk=RiskTier.GREEN,
        summary="Read screen",
        steps=[
            PlannedStep(
                step_id="s1", kind=ActionKind.QA_ANSWER, target="screen", summary="Read", requires_blindfold_clear=True
            )
        ],
    )
    dec = check_plan_safety(plan, probe, SafetyConfig(), human_approved=True)
    assert (dec.accepted, dec.blocked_by_blindfold, dec.reason) == (False, True, "sensitive_app_blindfold")


# --- 5. DaemonStateMachine transitions & safety invariants (SPEC §2.2) ---


def test_fsm_green_and_dictation_happy_paths() -> None:
    fsm = DaemonStateMachine()
    ev1 = fsm.arm(TriggerSource.CLAP)
    assert (ev1.previous_state, ev1.state, ev1.trigger_source) == (
        DaemonState.IDLE,
        DaemonState.ARMED,
        TriggerSource.CLAP,
    )
    assert fsm.begin_routing().state == DaemonState.ROUTING
    assert fsm.begin_executing("act-1", risk=RiskTier.GREEN).state == DaemonState.EXECUTING
    assert fsm.active_action_id == "act-1"
    assert fsm.complete().state == DaemonState.IDLE and fsm.active_action_id is None

    assert fsm.start_dictating(TriggerSource.HOTKEY).state == DaemonState.DICTATING
    assert fsm.complete("dictation_done").state == DaemonState.IDLE


def test_fsm_red_cannot_skip_confirm_or_execute_on_timer_expiry() -> None:
    fsm = DaemonStateMachine()
    fsm.arm(TriggerSource.VOICE)
    fsm.begin_routing()

    with pytest.raises(InvalidTransitionError):
        fsm.begin_executing("act-red", risk=RiskTier.RED, human_approved=True)
    with pytest.raises(InvalidTransitionError):
        fsm.begin_executing("act-yellow", risk=RiskTier.YELLOW, yellow_timer_expired=True)
    with pytest.raises(InvalidTransitionError):
        fsm.request_confirmation("act-green", RiskTier.GREEN)

    assert fsm.request_confirmation("act-red", RiskTier.RED).state == DaemonState.AWAITING_CONFIRM
    assert fsm.pending_risk == RiskTier.RED

    for human_approved, timer_expired in ((False, True), (False, False), (True, True)):
        with pytest.raises(InvalidTransitionError):
            fsm.begin_executing("act-red", human_approved=human_approved, yellow_timer_expired=timer_expired)
    with pytest.raises(InvalidTransitionError):
        fsm.begin_executing("act-red", risk=RiskTier.GREEN, yellow_timer_expired=True)
    with pytest.raises(InvalidTransitionError):
        fsm.begin_executing("wrong-id", human_approved=True)

    assert fsm.begin_executing("act-red", human_approved=True).state == DaemonState.EXECUTING
    assert fsm.pending_risk is None


def test_fsm_yellow_allows_timer_expiry_or_human_approval() -> None:
    for human_approved, timer_expired in ((False, True), (True, False)):
        fsm = DaemonStateMachine()
        fsm.arm(TriggerSource.HOTKEY)
        fsm.begin_routing()
        fsm.request_confirmation("act-y", RiskTier.YELLOW)
        with pytest.raises(InvalidTransitionError):
            fsm.begin_executing("act-y")
        ev = fsm.begin_executing("act-y", human_approved=human_approved, yellow_timer_expired=timer_expired)
        assert ev.state == DaemonState.EXECUTING


def test_fsm_mid_task_steer_preserves_task_context_and_abort_resets_cleanly() -> None:
    fsm = DaemonStateMachine()
    fsm.arm(TriggerSource.VOICE)
    fsm.begin_routing()
    fsm.task_context.update({"goal": "find PR", "step": 2, "tab": "GitHub"})
    fsm.begin_executing("step-2", risk=RiskTier.GREEN)

    steer_ev = fsm.steer_mid_task("stop, click the second one")
    assert (steer_ev.previous_state, steer_ev.state) == (DaemonState.EXECUTING, DaemonState.ROUTING)
    assert fsm.active_action_id is None
    assert fsm.task_context == {"goal": "find PR", "step": 2, "tab": "GitHub"}

    fsm.begin_executing("step-2b", risk=RiskTier.GREEN)
    abort_ev = fsm.abort("mouse_override")
    assert (abort_ev.previous_state, abort_ev.state) == (DaemonState.EXECUTING, DaemonState.IDLE)
    assert (fsm.active_action_id, fsm.pending_risk, fsm.task_context) == (None, None, {})


def test_fsm_abort_works_from_every_non_idle_state_and_rejects_illegal_transitions() -> None:
    fsm = DaemonStateMachine()
    for fn in (fsm.abort, fsm.begin_routing, lambda: fsm.begin_executing("a"), fsm.steer_mid_task):
        with pytest.raises(InvalidTransitionError):
            fn()

    fsm.arm(TriggerSource.HOTKEY)
    assert fsm.abort("esc").state == DaemonState.IDLE

    fsm.arm(TriggerSource.HOTKEY)
    fsm.begin_routing()
    assert fsm.abort("cancel").state == DaemonState.IDLE

    fsm.arm(TriggerSource.HOTKEY)
    fsm.begin_routing()
    fsm.request_confirmation("act-r", RiskTier.RED)
    with pytest.raises(InvalidTransitionError):
        fsm.complete()
    assert fsm.abort("veto").state == DaemonState.IDLE

    fsm.start_dictating(TriggerSource.HOTKEY)
    with pytest.raises(InvalidTransitionError):
        fsm.begin_routing()
    assert fsm.abort("esc").state == DaemonState.IDLE
