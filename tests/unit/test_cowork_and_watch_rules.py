"""Unit & integration tests for Split-Screen Co-Work, WatchRules, Region Visual Q&A, and Draft-Only Replies."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from opendive_audio.exec_interrupt import ExecInterruptGate
from opendive_audio.micro_acks import MicroAckPlayer
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.human_tone import handle_micro_ack_event
from opendive_daemon.session_triggers import (
    WatchRule,
    WatchRuleRegistry,
    compute_user_zone,
    extract_cowork_and_triggers,
)
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.mouse_guard import KeyEventSample, MouseEventSample, PhysicalOverrideGuard
from opendive_mcp.qa_steer import SPOILER_FREE_HINT_PROMPT, ScreenQaEngine, crop_image_region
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


class _StubAdapter:
    def __init__(self, app_sequence: list[str] | None = None) -> None:
        self._apps = list(app_sequence or ["Mail"])
        self._idx = 0

    def get_active_window(self) -> ActiveWindowInfo:
        name = self._apps[min(self._idx, len(self._apps) - 1)]
        self._idx += 1
        return ActiveWindowInfo(app_name=name, window_title=f"{name} Window", url="", os_name="darwin", session_type="quartz")

    def list_open_windows(self) -> list[str]:
        return list(self._apps)


class _StubSpeechBranch:
    def __init__(self) -> None:
        self.keyterms: list[str] = []

    def set_keyterms(self, terms: Sequence[str]) -> None:
        self.keyterms = list(terms)


class _StubAgentLoop:
    def __init__(self, emit_fn: Any) -> None:
        self.qa_calls: list[dict[str, Any]] = []
        self.task_calls: list[str] = []
        self._emit = emit_fn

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
        self.qa_calls.append(
            {
                "utterance": utterance,
                "region": region,
                "prefer_vision": prefer_vision,
                "spoiler_free": spoiler_free,
                "speaking_tts": speaking_tts,
            }
        )
        ans = "Look for a five-letter word ending in E with a common consonant blend up front."
        evt = QaAnswerEvent(query=utterance, answer=ans, source="vision", speaking_tts=speaking_tts)
        self._emit(evt)
        return AgentRunResult(status="ok", message=ans, tier=ExecutionTier.QA, qa_event=evt)

    async def run_task(self, utterance: str, probe: ContextProbe, **_kw: Any) -> AgentRunResult:
        self.task_calls.append(utterance)
        return AgentRunResult(status="ok", message="done", tier=ExecutionTier.TIER3A)


def test_extract_cowork_and_triggers_splits_sides_and_strips_conditional() -> None:
    prompt = (
        "open on the right side of my screen my email and read the new one and answer them "
        "and on the left side open wordle which I'll do and if I need a clue I'll say clue"
    )
    plan = extract_cowork_and_triggers(prompt)
    assert plan.active
    assert plan.user_region == "left"
    assert plan.agent_region == "right"
    assert plan.user_target.lower() == "wordle"
    assert "email" in plan.agent_target.lower()
    assert "if i need a clue" not in plan.immediate_goal.lower()
    assert len(plan.watch_rules) == 1
    rule = plan.watch_rules[0]
    assert rule.trigger_phrase == "clue"
    assert rule.target_region == "left"
    assert rule.spoiler_free is True
    assert rule.prefer_vision is True
    assert rule.mode == "qa"
    assert "[CO-WORK MODE:" in plan.execution_guidance
    assert "[REGISTERED VOICE TRIGGERS:" in plan.execution_guidance


def test_extract_cowork_general_non_wordle_and_draft_only() -> None:
    plan = extract_cowork_and_triggers(
        "on the right side open my slides which I'll edit and on the left side draft replies to my inbox "
        "without sending, whenever I say check, tell me if the slide layout looks balanced"
    )
    assert plan.user_region == "right"
    assert plan.agent_region == "left"
    assert plan.draft_only is True
    assert "[DRAFT-ONLY MODE:" in plan.execution_guidance
    assert len(plan.watch_rules) == 1
    assert plan.watch_rules[0].trigger_phrase == "check"
    assert plan.watch_rules[0].target_region == "right"
    assert plan.watch_rules[0].mode == "qa"
    assert "whenever i say check" not in plan.immediate_goal.lower()


def test_watch_rule_registry_matching_and_no_false_positives() -> None:
    reg = WatchRuleRegistry()
    reg.register(WatchRule(trigger_phrase="clue", instruction="Give spoiler-free hint", target_region="left", spoiler_free=True))

    for positive in ("clue", "Clue!", "give me a clue", "I need a clue please", "can you give me one clue"):
        assert reg.match(positive) is not None, f"Expected match for {positive!r}"

    for negative in ("the blue sky", "write an essay about clues in detective novels", "open youtube"):
        assert reg.match(negative) is None, f"Unexpected match for {negative!r}"

    assert reg.remove("clue") is True
    assert reg.match("clue") is None


def test_watch_rule_executes_mid_task_without_aborting_and_speaks_tts() -> None:
    events: list[Any] = []
    played_pcm: list[np.ndarray] = []

    class _FakeTts:
        def synthesize(self, text: str, *, speed: float = 1.0, sample_rate: int = 24000) -> np.ndarray:
            return np.full(160, 1200, dtype=np.int16)

        def unload(self) -> None:
            pass

    player = MicroAckPlayer(tts=_FakeTts(), mode="brief", play_fn=lambda pcm, _sr: played_pcm.append(pcm))  # type: ignore[arg-type]

    def _on_event(evt: Any) -> None:
        events.append(evt)
        handle_micro_ack_event(player, evt)

    guard = PhysicalOverrideGuard(on_abort=lambda _r: None)
    speech = _StubSpeechBranch()
    daemon = HeadlessDaemon(OpenDiveConfig(), on_event=_on_event, speech_branch=speech, input_guard=guard)
    stub_loop = _StubAgentLoop(_on_event)
    daemon.agent_loop = stub_loop  # type: ignore[assignment]

    # Arm and register rule + co-work zone via WatchRuleRegistry & extract helper.
    from opendive_daemon.session_triggers import extract_and_register_cowork

    goal, plan = extract_and_register_cowork(
        daemon,
        "open on the right side my email and draft replies without sending and on the left side open wordle which I'll do and if I need a clue I'll say clue",
    )
    assert plan is not None and "[CO-WORK MODE:" in goal
    assert "clue" in speech.keyterms
    assert guard.ignored_zone is not None and guard.ignored_zone[0] == 0.0

    # Put daemon into EXECUTING (simulating live background email batch).
    daemon.fsm.arm(TriggerSource.VOICE, reason="test")
    daemon.fsm.begin_routing("test_emails")
    daemon.fsm.begin_executing("email-batch-1")
    assert daemon.fsm.state == DaemonState.EXECUTING

    # Trigger via ExecInterruptGate (macOS Apple Speech partial during EXECUTING).
    class _FakeAppleSpeech:
        def add_audio(self, _samples: Any, _sr: int) -> None:
            pass

        def get_partial_text(self) -> str:
            return "clue"

    from opendive_audio.exec_interrupt import ExternalCallDetector

    gate = ExecInterruptGate(
        platform="darwin",
        call_detector=ExternalCallDetector(probe_fn=lambda: False),
        apple_transcriber=_FakeAppleSpeech(),
        vad_fn=lambda _chunk: 0.95,
        watch_phrase_matcher=lambda txt: daemon.watch_rules.match(txt) is not None,
    )
    sig = gate.process_executing_frame(
        np.full(160, 1500, dtype=np.int16),
        np.zeros(160, dtype=np.int16),
        state=DaemonState.EXECUTING,
        vad_prob=0.95,
    )
    assert sig is not None
    assert sig.dispatch_utterance() == "clue"

    # Dispatching "clue" answers via region-scoped visual Q&A AND keeps EXECUTING intact!
    out = daemon.on_utterance(sig.dispatch_utterance(), TriggerSource.VOICE)
    assert out.status == "executed"
    assert out.tier == "watch_rule"
    assert daemon.fsm.state == DaemonState.EXECUTING
    assert len(stub_loop.qa_calls) == 1
    assert stub_loop.qa_calls[0]["region"] == "left"
    assert stub_loop.qa_calls[0]["prefer_vision"] is True
    assert stub_loop.qa_calls[0]["spoiler_free"] is True
    assert stub_loop.qa_calls[0]["speaking_tts"] is True
    assert any(isinstance(e, QaAnswerEvent) and e.speaking_tts for e in events)

    # Synchronously verify MicroAckPlayer.speak_text routes audio cleanly and obeys Blindfold.
    assert player.speak_text("Try a word with two vowels.") is True
    assert len(played_pcm) >= 1
    player.set_blindfold(True)
    assert player.speak_text("Blocked during blindfold") is False

    # Clear triggers also clears ignored_zone.
    cleared = daemon.on_utterance("clear triggers", TriggerSource.VOICE)
    assert cleared.status == "executed"
    assert guard.ignored_zone is None
    assert daemon.watch_rules.list_rules() == []


def test_zone_scoped_mouse_guard_allows_user_half_and_aborts_agent_half() -> None:
    aborts: list[str] = []
    guard = PhysicalOverrideGuard(on_abort=aborts.append, mouse_override_px=40.0)
    guard.set_ignored_zone(compute_user_zone("left", screen_width=1920.0, screen_height=1200.0))
    guard.activate()

    # Playing freely inside the left half (0..960) never triggers mouse_override.
    assert guard.handle_mouse_event(MouseEventSample(x=120.0, y=300.0, timestamp_ms=100.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=450.0, y=720.0, timestamp_ms=150.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=880.0, y=210.0, timestamp_ms=200.0)) is False
    assert not aborts

    # Moving > 40 px inside the agent's right half (960..1920) triggers immediate abort!
    assert guard.handle_mouse_event(MouseEventSample(x=1200.0, y=400.0, timestamp_ms=250.0)) is False
    assert guard.handle_mouse_event(MouseEventSample(x=1290.0, y=400.0, timestamp_ms=280.0)) is True
    assert aborts == ["mouse_override"]

    # Double-Escape ALWAYS aborts even when ignored_zone is armed.
    guard2 = PhysicalOverrideGuard(on_abort=aborts.append)
    guard2.set_ignored_zone((0.0, 0.0, 960.0, 1200.0))
    guard2.activate()
    assert guard2.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=1000.0)) is False
    assert guard2.handle_key_event(KeyEventSample(keycode=53, timestamp_ms=1250.0)) is True
    assert aborts[-1] == "double_esc"


@pytest.mark.asyncio
async def test_region_crop_and_spoiler_free_vision_qa_preserves_colors_and_blindfold() -> None:
    # Build a synthetic split-screen frame: left half has Wordle green tile, right half is blue inbox.
    full = Image.new("RGB", (1000, 600), (30, 80, 200))
    for x in range(0, 500):
        for y in range(0, 600):
            full.putpixel((x, y), (83, 141, 78))  # Wordle green (#538D4E)

    left_crop = crop_image_region(full, "left")
    right_crop = crop_image_region(full, "right")
    assert left_crop.width == 500 and left_crop.getpixel((100, 100)) == (83, 141, 78)
    assert right_crop.width == 500 and right_crop.getpixel((400, 100)) == (30, 80, 200)

    seen_calls: list[dict[str, Any]] = []

    async def _fake_vision(query: str, image_png: bytes) -> str:
        seen_calls.append({"query": query, "bytes": image_png})
        return "You already locked a green letter; try testing unused common consonants next."

    engine = ScreenQaEngine(
        safety_cfg=OpenDiveConfig().safety,
        capture_provider=lambda _probe: CapturedWindow(
            image=full,
            window_bounds=ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0),
            backend="test",
        ),
        vision_llm=_fake_vision,
    )
    probe = ContextProbe(utterance="clue", active_app="Brave Browser", active_window_title="Wordle - Left")
    evt = await engine.answer(
        "Give one spoiler-free clue",
        probe,
        region="left",
        prefer_vision=True,
        spoiler_free=True,
        speaking_tts=True,
    )
    assert evt.source == "vision"
    assert evt.speaking_tts is True
    assert "region:left" in evt.citations
    assert len(seen_calls) == 1
    assert "[SPOILER-FREE CONSTRAINT:" in seen_calls[0]["query"]
    import io

    sent_img = Image.open(io.BytesIO(seen_calls[0]["bytes"]))
    assert sent_img.width == 500 and sent_img.getpixel((100, 100)) == (83, 141, 78)
    assert "Never reveal" in SPOILER_FREE_HINT_PROMPT or "SPOILER-FREE" in SPOILER_FREE_HINT_PROMPT

    # Blindfold STILL hard-blocks even when prefer_vision=True!
    bf_probe = ContextProbe(utterance="clue", active_app="1Password", active_window_title="Vault")
    blocked = await engine.answer("clue", bf_probe, region="left", prefer_vision=True, spoiler_free=True)
    assert "blindfold" in blocked.answer.lower() or "privacy" in blocked.answer.lower() or "blocked" in blocked.answer.lower()
    assert len(seen_calls) == 1


@pytest.mark.asyncio
async def test_cowork_batch_draft_without_sending_and_red_gate_on_send() -> None:
    img_counter = [0]

    def _capture(_rect: ScreenRect | None) -> CapturedWindow:
        val = (img_counter[0] * 60) % 240
        img_counter[0] += 1
        return CapturedWindow(
            image=Image.new("RGB", (800, 600), (val, 40, 80)),
            window_bounds=ScreenRect(x=0.0, y=0.0, width=800.0, height=600.0),
            backend="test",
        )

    typed_payloads: list[str] = []

    def _runner(step: VisualPlanStep, **_kw: Any) -> tuple[bool, str]:
        if step.action == "type" and step.text:
            typed_payloads.append(step.text)
        return (True, f"{step.action} {step.label}")

    draft_steps = [
        VisualPlanStep(action="type", x=700, y=400, label="Reply body", text="Hey \u2014 sounds good, I will check tomorrow.", submit=False, is_destructive_ui=False),
        VisualPlanStep(action="type", x=700, y=500, label="Reply body", text="Thanks for the update, looks great.", submit=False, is_destructive_ui=False),
        VisualPlanStep(action="done", text="Drafted 2 email replies without sending."),
    ]
    step_iter = iter(draft_steps)

    class _DraftPlanner:
        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            s = next(step_iter)
            return VisualPlanOutcome(step=s, provider="test", model="test", latency_ms=1.0, steps=(s,))

    # Simulate user switching focus to Brave (Wordle) mid-task during CO-WORK MODE!
    adapter = _StubAdapter(["Mail", "Brave Browser", "Brave Browser", "Brave Browser"])
    executor = VisualActionExecutor(
        visual_planner=_DraftPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=adapter,  # type: ignore[arg-type]
        capture_fn=_capture,
        action_runner=_runner,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    goal = (
        "Draft replies to my new emails without sending.\n"
        "[CO-WORK MODE: Open/tile 'wordle' on the left half and 'my email' on the right half.]\n"
        "[DRAFT-ONLY MODE: Compose and save replies as drafts with submit=false and is_destructive_ui=false.]"
    )
    res = await executor.run(goal, ContextProbe(utterance=goal, active_app="Mail"), max_steps=6)
    assert res.status == "ok"
    assert len(typed_payloads) == 2
    assert "\u2014" not in typed_payloads[0]  # writing_style sanitized em-dash cleanly

    # Now verify clicking Send STILL triggers hard RED confirmation!
    class _SendPlanner:
        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            s = VisualPlanStep(action="click", x=750, y=550, label="Send", is_destructive_ui=False)
            return VisualPlanOutcome(step=s, provider="test", model="test", latency_ms=1.0, steps=(s,))

    red_exec = VisualActionExecutor(
        visual_planner=_SendPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=_StubAdapter(["Mail"]),  # type: ignore[arg-type]
        capture_fn=_capture,
        action_runner=_runner,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    red_res = await red_exec.run(goal, ContextProbe(utterance=goal, active_app="Mail"), max_steps=3)
    assert red_res.status == "needs_confirmation"


def test_browser_extension_background_tab_targeting_and_unfocused_window() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    bg_path = Path(__file__).resolve().parents[2] / "apps" / "browser-extension" / "background.js"
    harness = r"""
const fs = require('fs'), path = require('path'), vm = require('vm');
const extDir = path.dirname(process.argv[1]), createdWindows = [], executedTargets = [];
const tabsById = {
  10: { id: 10, windowId: 1, url: 'https://www.nytimes.com/games/wordle', title: 'Wordle', active: true },
  20: { id: 20, windowId: 2, url: 'https://mail.google.com/mail/u/0/#inbox', title: 'Inbox', active: false },
  30: { id: 30, windowId: 2, url: 'https://vault.1password.com/', title: '1Password', active: false },
};
const noopEv = { addListener() {} };
const ctx = {
  console, URL, RegExp, Set, Map, JSON, Object, Array, Number, String, Boolean, Error, Promise,
  setTimeout: () => 1, clearTimeout: () => {}, require: (r) => require(path.resolve(extDir, r)),
  WebSocket: class { constructor() {} addEventListener() {} close() {} },
  chrome: {
    runtime: { id: 'test-ext', onInstalled: noopEv, onStartup: noopEv, onMessage: noopEv, sendMessage: () => Promise.resolve() },
    storage: { local: { get: async () => ({}), set: async () => {} } },
    alarms: { create() {}, onAlarm: noopEv },
    tabs: { query: async () => [tabsById[10]], get: async (id) => tabsById[id], create: async (o) => ({ id: 99, url: o.url, title: '' }), onActivated: noopEv, onUpdated: noopEv, onRemoved: noopEv },
    windows: { create: async (o) => { createdWindows.push(o); return { id: 55, tabs: [{ id: 55, url: o.url, title: 'Wordle' }] }; } },
    scripting: { executeScript: async (o) => { executedTargets.push(o.target); return [{ frameId: 0, documentId: 'doc-20', result: { ok: true, typed: true } }]; } },
    webNavigation: { getAllFrames: async () => [] },
  },
};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8') + '\nthis.__handleRpc = handleRpc;\n', ctx);
(async () => {
  await ctx.__handleRpc('open_url', { url: 'https://www.nytimes.com/games/wordle', new_window: true, active: false, bounds: { left: 0, top: 0, width: 720, height: 900 } });
  await ctx.__handleRpc('type_text', { tabId: 20, text: 'Draft reply', submit: false });
  let bfErr = null;
  try { await ctx.__handleRpc('click_text', { tabId: 30, query: 'Unlock' }); } catch (e) { bfErr = e.code || e.message; }
  console.log(JSON.stringify({ createdWindows, executedTargets, bfErr }));
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(["node", "-e", harness, str(bg_path)], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.strip())
    assert len(data["createdWindows"]) == 1 and data["createdWindows"][0]["focused"] is False and data["createdWindows"][0]["width"] == 720
    assert any(t.get("tabId") == 20 for t in data["executedTargets"])
    assert data["bfErr"] == "blindfold_blocked"
