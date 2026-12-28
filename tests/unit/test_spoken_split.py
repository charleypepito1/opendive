"""Spoken split-screen, speech segmentation, non-overlapping crop, background focus, and fictional draft-only tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.session_triggers import (
    WatchRuleRegistry,
    extract_and_register_cowork,
    extract_cowork_and_triggers,
)
from opendive_daemon.task_continuation import is_batch_or_long_multi_step_goal
from opendive_daemon.visual_actions import execute_open_url_turbo
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.mouse_guard import PhysicalOverrideGuard
from opendive_mcp.qa_steer import crop_image_region
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    DaemonState,
    ExecutionTier,
    QaAnswerEvent,
    ScreenRect,
    TriggerSource,
)
from opendive_router.safety_gate import is_destructive_utterance


@pytest.mark.parametrize(
    "prompt",
    [
        "Put my email on the right, go through today's unread stuff, and draft replies for anything that needs one. "
        "Just leave 'em in drafts. On the left, open Wordle. And if I say clue, give me a hint. Don't give me the answer.",
        "Open my email on the right side of my screen and read through them and craft answers for them, "
        "on the left open Wordle and if I need a clue I\u2019ll say clue",
        "Open my email on the right and draft replies without sending. "
        "On the left open Wordle which I'll play and if I need a clue I'll say clue",
    ],
)
def test_spoken_split(prompt: str) -> None:
    plan = extract_cowork_and_triggers(prompt)
    assert (plan.user_region, plan.agent_region) == ("left", "right")
    assert (plan.user_target, plan.agent_target) == ("Wordle", "my email")
    assert plan.draft_only
    assert "don't give me the answer" not in plan.immediate_goal.lower()
    assert is_destructive_utterance(plan.immediate_goal)[0] is False
    rule, = plan.watch_rules
    assert rule.target_region == "left" and rule.spoiler_free
    registry = WatchRuleRegistry()
    registered = registry.register(rule)
    assert registry.match("Okay, I need a clue.") == registered
    assert registry.match("Tell Alex I need a clue.") is None


def test_reversed_split_and_unrelated_windows() -> None:
    plan = extract_cowork_and_triggers(
        "Open Gmail on the left and draft replies. On the right, open Sudoku. If I say hint, give me a clue."
    )
    assert (plan.user_region, plan.user_target, plan.agent_target) == ("right", "Sudoku", "Gmail")
    assert extract_cowork_and_triggers("Open Mail on the right and Notes on the left").user_region is None


def test_segmented_speech_across_pauses_preserves_sides_and_registers_rule_mid_execution() -> None:
    """Real SpeechBranch pauses can split the 4-sentence voiceover into 3 separate utterances."""

    class _SpeechStub:
        def __init__(self) -> None:
            self.terms: list[str] = []

        def set_keyterms(self, terms: Sequence[str]) -> None:
            self.terms = list(terms)

    class _LoopStub:
        def __init__(self) -> None:
            self.qa_calls: list[dict[str, Any]] = []

        async def run_qa(
            self,
            utterance: str,
            probe: ContextProbe,
            *,
            guide_highlight: bool = False,
            region: str | None = None,
            prefer_vision: bool = False,
            spoiler_free: bool = False,
            speaking_tts: bool = False,
        ) -> AgentRunResult:
            self.qa_calls.append({"utterance": utterance, "region": region, "spoiler_free": spoiler_free, "speaking_tts": speaking_tts})
            evt = QaAnswerEvent(query=utterance, answer="Try testing unused common consonants.", source="vision", speaking_tts=speaking_tts)
            return AgentRunResult(status="ok", message=evt.answer, tier=ExecutionTier.QA, qa_event=evt)

    guard = PhysicalOverrideGuard(on_abort=lambda _r: None)
    speech = _SpeechStub()
    daemon = HeadlessDaemon(OpenDiveConfig(), speech_branch=speech, input_guard=guard)
    loop = _LoopStub()
    daemon.agent_loop = loop  # type: ignore[assignment]

    # Segment 1: email side + draft-only instruction (batch sweep detected even without "all"/"every").
    seg1 = "Put my email on the right, go through today's unread stuff, and draft replies for anything that needs one. Just leave 'em in drafts."
    assert is_batch_or_long_multi_step_goal(seg1) is True
    assert is_destructive_utterance(seg1)[0] is False
    goal1, plan1 = extract_and_register_cowork(daemon, seg1)
    assert plan1 is not None and plan1.draft_only and "[DRAFT-ONLY MODE:" in goal1

    # Segment 2: left-side Wordle utterance arrives after a pause -> merges with Segment 1's right side.
    seg2 = "On the left, open Wordle."
    _, plan2 = extract_and_register_cowork(daemon, seg2)
    assert daemon.active_cowork is not None
    assert dict(daemon.active_cowork.sides) == {"right": "my email", "left": "Wordle"}
    assert plan2 is not None and plan2.draft_only is True

    # Simulate email drafting already running in EXECUTING when Segment 3 arrives!
    daemon.fsm.arm(TriggerSource.VOICE, reason="seg1")
    daemon.fsm.begin_routing("seg1")
    daemon.fsm.begin_executing("email-draft-batch")
    assert daemon.fsm.state == DaemonState.EXECUTING

    # Segment 3: pure conditional rule registration must NOT cancel EXECUTING and must infer left/Wordle.
    seg3 = "And if I say clue, give me a hint. Don't give me the answer."
    reg_out = daemon.on_utterance(seg3, TriggerSource.VOICE)
    assert reg_out.status == "executed" and reg_out.tier == "watch_rule"
    assert daemon.fsm.state == DaemonState.EXECUTING
    assert "clue" in speech.terms
    assert guard.ignored_zone is not None and guard.ignored_zone[0] == 0.0
    rules = daemon.watch_rules.list_rules()
    assert len(rules) == 1 and rules[0].target_region == "left" and rules[0].spoiler_free is True
    assert "don't give me the answer" in rules[0].instruction.lower()

    # Later while still EXECUTING, user says "Okay, I need a clue." -> left-only spoiler-free Q&A, no abort!
    clue_out = daemon.on_utterance("Okay, I need a clue.", TriggerSource.VOICE)
    assert clue_out.status == "executed" and clue_out.tier == "watch_rule"
    assert daemon.fsm.state == DaemonState.EXECUTING
    assert len(loop.qa_calls) == 1 and loop.qa_calls[0]["region"] == "left" and loop.qa_calls[0]["spoiler_free"] is True


def test_split_crop_has_zero_overlap_no_neighbor_inbox_bleed() -> None:
    """Exact 50/50 split prevents right-side inbox pixels (x >= 960) from bleeding into left Wordle crop."""
    full = Image.new("RGB", (1920, 1080), (18, 18, 19))  # Dark Wordle canvas on left
    # Paint a bright-red fictional inbox edge strip right on x=960..999 (where 52% = 998px used to leak!).
    inbox_strip = Image.new("RGB", (960, 1080), (245, 247, 250))
    inbox_strip.paste(Image.new("RGB", (40, 1080), (220, 20, 20)), (0, 0))
    full.paste(inbox_strip, (960, 0))

    left = crop_image_region(full, "left")
    right = crop_image_region(full, "right")
    assert left.size == (960, 1080)
    assert right.size == (960, 1080)
    assert left.getpixel((959, 500)) == (18, 18, 19)
    assert right.getpixel((0, 500)) == (220, 20, 20)


@pytest.mark.asyncio
async def test_background_open_url_respects_no_focus_steal() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _BridgeStub:
        is_connected = True

        async def call(self, method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            calls.append((method, dict(params)))
            return {"ok": True, "opened": True}

    ok, _ = await execute_open_url_turbo(
        "https://mail.example.test/inbox",
        browser_bridge=_BridgeStub(),
        adapter=None,
        safety=OpenDiveConfig().safety,
        probe=ContextProbe(utterance="open mail", active_app="Brave Browser"),
        steal_focus=False,
    )
    assert ok is True
    assert calls == [("open_url", {"url": "https://mail.example.test/inbox", "active": False})]


@pytest.mark.asyncio
async def test_fictional_email_draft_only_leaves_drafts_never_sends() -> None:
    """End-to-end fictional inbox draft-only flow: 2 replies drafted cleanly, zero sends, Send still RED."""
    frame_n = [0]

    def _capture(_rect: ScreenRect | None) -> CapturedWindow:
        v = (frame_n[0] * 55) % 240
        frame_n[0] += 1
        return CapturedWindow(
            image=Image.new("RGB", (1000, 700), (v, 60, 90)),
            window_bounds=ScreenRect(x=0.0, y=0.0, width=1000.0, height=700.0),
            backend="synthetic",
        )

    drafted_bodies: list[str] = []
    sent_clicks: list[str] = []

    def _runner(step: VisualPlanStep, **_kw: Any) -> tuple[bool, str]:
        if step.action == "type" and step.text:
            drafted_bodies.append(step.text)
        if "send" in (step.label or "").lower():
            sent_clicks.append(step.label)
        return (True, f"{step.action} {step.label}")

    class _AdapterStub:
        def __init__(self, seq: list[str]) -> None:
            self._seq, self._i = seq, 0

        def get_active_window(self) -> ActiveWindowInfo:
            app = self._seq[min(self._i, len(self._seq) - 1)]
            self._i += 1
            return ActiveWindowInfo(app_name=app, window_title=app, url="", os_name="darwin", session_type="quartz")

        def list_open_windows(self) -> list[str]:
            return list(self._seq)

    plan = extract_cowork_and_triggers(
        "Put my email on the right, go through today's unread stuff, and draft replies for anything that needs one. "
        "Just leave 'em in drafts. On the left, open Wordle. And if I say clue, give me a hint. Don't give me the answer."
    )
    goal = f"{plan.immediate_goal}\n{plan.execution_guidance}"

    fictional_steps = iter(
        [
            VisualPlanStep(action="type", x=760, y=420, label="Draft reply to Maya Chen", text="Hi Maya, Tuesday at 2pm works great for the design sync.", submit=False, is_destructive_ui=False),
            VisualPlanStep(action="type", x=760, y=460, label="Draft reply to Sam Patel", text="Hey Sam, got the Q3 budget sheet, I will review it tonight.", submit=False, is_destructive_ui=False),
            VisualPlanStep(action="done", text="Left 2 fictional replies in Drafts without sending."),
        ]
    )

    class _DraftPlanner:
        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            s = next(fictional_steps)
            return VisualPlanOutcome(step=s, provider="test", model="test", latency_ms=1.0, steps=(s,))

    ex = VisualActionExecutor(
        visual_planner=_DraftPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=_AdapterStub(["Mail", "Brave Browser", "Brave Browser", "Brave Browser"]),  # type: ignore[arg-type]
        capture_fn=_capture,
        action_runner=_runner,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await ex.run(goal, ContextProbe(utterance=goal, active_app="Mail"), max_steps=6)
    assert res.status == "ok"
    assert len(drafted_bodies) == 2
    assert sent_clicks == []

    # Any accidental submit=True on a reply draft STILL triggers hard RED confirmation (zero silent sends!).
    class _AccidentalSubmitPlanner:
        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            s = VisualPlanStep(action="type", x=760, y=420, label="Email reply to Maya Chen", text="Sending now", submit=True, is_destructive_ui=False)
            return VisualPlanOutcome(step=s, provider="test", model="test", latency_ms=1.0, steps=(s,))

    red_ex = VisualActionExecutor(
        visual_planner=_AccidentalSubmitPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=_AdapterStub(["Mail"]),  # type: ignore[arg-type]
        capture_fn=_capture,
        action_runner=_runner,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    red_res = await red_ex.run(goal, ContextProbe(utterance=goal, active_app="Mail"), max_steps=3)
    assert red_res.status == "needs_confirmation"
    assert sent_clicks == []


@pytest.mark.parametrize("joiner", [" and ", ", and ", " and open "])
def test_shared_verb_preserves_both_spoken_targets_without_ownership(joiner: str) -> None:
    plan = extract_cowork_and_triggers(
        f"Put text edit on the left{joiner}studio inbox on the right. "
        "Draft replies to both. My rate's 2,500, sharing's fine, but no paid ads. Don't send anything."
    )
    assert dict(plan.sides) == {"left": "text edit", "right": "studio inbox"}
    assert plan.draft_only
    assert plan.user_region is plan.agent_region is None


def test_shared_verb_preserves_reversed_layout_without_mail() -> None:
    plan = extract_cowork_and_triggers("Show Notes on the right and Calendar on the left.")
    assert dict(plan.sides) == {"right": "Notes", "left": "Calendar"}
    assert not plan.active
