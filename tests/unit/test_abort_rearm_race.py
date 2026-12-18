"""Regression tests for abort/re-arm concurrency races, stale cancel suppression, and barge-in."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from opendive_audio.speech_branch import UtteranceResult
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.headless import HeadlessDaemon
from opendive_mcp.qa_steer import MidTaskSteerer
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import AudioConfig, OpenDiveConfig, RouterConfig
from opendive_protocol.events import (
    ActionResultEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    TriggerSource,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"


class _FakeDuplexStream:
    def __init__(self) -> None:
        self.is_running = False
        self.start_calls = 0
        self.stop_calls = 0

    def start(self) -> None:
        self.is_running = True
        self.start_calls += 1

    def stop(self) -> None:
        self.is_running = False
        self.stop_calls += 1

    def enqueue_playback(self, _pcm: Any) -> None:
        return None


class _SlowAgentLoop:
    """Minimal LiveAgentLoop stand-in that blocks on an asyncio sleep until cancelled."""

    def __init__(self, *, sleep_s: float = 5.0, unwind_delay_s: float = 0.0) -> None:
        self.sleep_s = sleep_s
        self.unwind_delay_s = unwind_delay_s
        self.steerer = MidTaskSteerer()
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.calls = 0

    async def run_task(
        self,
        utterance: str,
        probe: ContextProbe,
        *,
        mode: ExecutionMode = ExecutionMode.BACKGROUND,
        abort_check: Any = None,
        human_approved: bool = False,
    ) -> AgentRunResult:
        _ = (utterance, probe, mode, abort_check, human_approved)
        self.calls += 1
        self.started.set()
        try:
            await asyncio.sleep(self.sleep_s)
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.unwind_delay_s > 0:
                time.sleep(self.unwind_delay_s)
            raise
        return AgentRunResult(status="ok", message="done", tier=ExecutionTier.TIER2, steps_taken=1)

    async def run_qa(self, utterance: str, probe: ContextProbe, *, guide_highlight: bool = False) -> AgentRunResult:
        return await self.run_task(utterance, probe)


class _StubFinalizerWorker:
    def __init__(self, *, in_flight: bool = False) -> None:
        self.in_flight = in_flight
        self.cancel_calls = 0

    def cancel_pending(self) -> None:
        self.cancel_calls += 1

    def stop(self, timeout_s: float = 2.0) -> None:
        _ = timeout_s


class _TrackingSpeechBranch:
    def __init__(self) -> None:
        self._speech_active = True
        self.force_finalize_calls = 0
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def force_finalize(self, **_kwargs: Any) -> UtteranceResult | None:
        self.force_finalize_calls += 1
        return None


def _make_daemon(agent_loop: Any, events: list[Any]) -> HeadlessDaemon:
    cfg = OpenDiveConfig(
        audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger"),
        router=RouterConfig(skip_systemone_on_explicit_trigger=True),
    )
    return HeadlessDaemon(config=cfg, agent_loop=agent_loop, on_event=events.append)


def test_abort_cancels_slow_live_agent_task_immediately() -> None:
    events: list[Any] = []
    loop = _SlowAgentLoop(sleep_s=5.0)
    daemon = _make_daemon(loop, events)
    outcomes: list[Any] = []

    worker = threading.Thread(
        target=lambda: outcomes.append(daemon.on_utterance("scroll the page down", TriggerSource.HOTKEY)),
        daemon=True,
    )
    worker.start()
    assert loop.started.wait(timeout=2.0)
    assert daemon.fsm.state == DaemonState.EXECUTING

    t0 = time.perf_counter()
    daemon.on_abort("hotkey")
    worker.join(timeout=1.0)
    elapsed = time.perf_counter() - t0

    assert not worker.is_alive(), "Aborted task failed to unwind promptly"
    assert elapsed < 0.2, f"Expected immediate async cancellation (<0.2s), took {elapsed:.3f}s"
    assert loop.cancelled.wait(timeout=0.5)
    assert loop.steerer.cancelled_event.is_set()
    assert daemon._active_future is None
    assert daemon.fsm.state == DaemonState.IDLE
    assert len(outcomes) == 1 and outcomes[0].status == "aborted"
    # Single abort (not superseded by a re-arm) still emits ActionResultEvent for user feedback.
    assert any(
        isinstance(e, ActionResultEvent) and e.status == "cancelled" and e.message == "Aborted by user"
        for e in events
    )


def test_abort_and_immediate_rearm_keeps_mic_open_and_suppresses_stale_cancel() -> None:
    events: list[Any] = []
    # Give the aborted coroutine a small unwind delay so it exits AFTER handle_voice_trigger("arm").
    loop = _SlowAgentLoop(sleep_s=5.0, unwind_delay_s=0.05)
    daemon = _make_daemon(loop, events)
    stream = _FakeDuplexStream()
    runner = AudioPipelineRunner(daemon, stream=stream, enable_earcons=False)  # type: ignore[arg-type]
    try:
        runner.start()
        utt = UtteranceResult("click the search box", TriggerSource.HOTKEY, 25.0, 0.95, 20.0)
        fut = runner._dispatch_executor.submit(runner._dispatch_utterance, utt)
        assert loop.started.wait(timeout=2.0)
        assert daemon.fsm.state == DaemonState.EXECUTING

        # Simulate live user sequence: abort running task, close mic, and immediately re-arm.
        daemon.on_abort("hotkey")
        runner.close_mic_if_trigger_only("hotkey")
        events.clear()
        runner.handle_voice_trigger("arm")

        assert daemon.fsm.state == DaemonState.ARMED
        assert runner.mic_hardware_open is True

        # Wait for the old winding-down dispatch task to run its finally block completely.
        fut.result(timeout=2.0)

        assert runner.mic_hardware_open is True, "Old dispatch finally block stomped the newly opened mic"
        assert daemon.fsm.state == DaemonState.ARMED
        stale_cancels = [
            e for e in events if isinstance(e, ActionResultEvent) and e.status == "cancelled"
        ]
        assert not stale_cancels, f"Stale cancelled ActionResultEvent leaked over ARMED state: {stale_cancels}"
    finally:
        runner.stop()


def test_toggle_while_finalizer_in_flight_does_not_abort_transcription() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(
        config=OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger")),
        dry_run=True,
        on_event=events.append,
    )
    stream = _FakeDuplexStream()
    branch = _TrackingSpeechBranch()
    worker = _StubFinalizerWorker(in_flight=True)
    runner = AudioPipelineRunner(
        daemon,
        stream=stream,  # type: ignore[arg-type]
        speech_branch=branch,  # type: ignore[arg-type]
        finalizer_worker=worker,  # type: ignore[arg-type]
        enable_earcons=False,
    )
    try:
        runner.start()
        runner.handle_voice_trigger("arm")
        assert daemon.fsm.state == DaemonState.ARMED
        assert runner.mic_hardware_open is True

        runner.handle_voice_trigger("toggle")

        assert daemon.fsm.state == DaemonState.ARMED, "Toggle while finalizing must not abort ARMED"
        assert branch.force_finalize_calls == 0, "Toggle while finalizing must not force-finalize a stub buffer"
        assert runner.mic_hardware_open is True
        assert not any(isinstance(e, ActionResultEvent) and e.action_id == "empty-voice" for e in events)
    finally:
        runner.stop()


def test_standalone_goodbye_while_executing_aborts_cleanly() -> None:
    events: list[Any] = []
    loop = _SlowAgentLoop()
    daemon = _make_daemon(loop, events)

    for phrase in ("thank you", "thanks"):
        loop.steerer.cancelled_event.clear()
        daemon.fsm.arm(TriggerSource.HOTKEY, reason="test")
        daemon.fsm.begin_routing("test")
        daemon.fsm.begin_executing("act-live")
        assert daemon.fsm.state == DaemonState.EXECUTING

        outcome = daemon.on_utterance(phrase, TriggerSource.VOICE)
        assert outcome.status == "executed"
        assert outcome.message == "All good — stopped"
        assert daemon.fsm.state == DaemonState.IDLE
        assert loop.steerer.cancelled_event.is_set()


def test_hud_pill_ignores_stale_cancelled_result_and_index_supports_barge_in() -> None:
    index_html = (UI_ROOT / "index.html").read_text(encoding="utf-8")
    assert "bargeInPress" in index_html
    assert 'current.daemonState === "EXECUTING" || current.daemonState === "ROUTING"' in index_html
    assert 'payload === "tap" && bargeInPress' in index_html
    assert 'client.sendVoiceTrigger("cancel")' in index_html

    hud_js_path = UI_ROOT / "js" / "hud_pill.js"
    script = f"""
    const fs = require("fs");
    const vm = require("vm");
    const makeEl = () => ({{
      hidden: false, textContent: "", title: "", value: "", innerHTML: "",
      dataset: {{}}, style: {{}}, scrollTop: 0, scrollLeft: 0, scrollWidth: 0,
      width: 0, height: 0,
      classList: {{ toggle() {{}} }},
      setAttribute() {{}}, getAttribute() {{ return ""; }},
      focus() {{}}, replaceChildren() {{}},
      getContext() {{ return {{ setTransform() {{}}, clearRect() {{}}, beginPath() {{}}, lineTo() {{}}, stroke() {{}}, translate() {{}}, scale() {{}}, arc() {{}}, fill() {{}} }}; }},
    }});
    const els = new Map();
    const getEl = (sel) => {{
      const key = sel.replace(/^#/, "");
      if (!els.has(key)) els.set(key, makeEl());
      return els.get(key);
    }};
    const stage = {{ innerHTML: "", dataset: {{}}, querySelector: getEl }};
    const sandbox = {{
      window: {{
        addEventListener() {{}},
        setTimeout: (fn) => 1,
        clearTimeout() {{}},
      }},
      document: {{ hidden: true, hasFocus: () => false, addEventListener() {{}}, createElement: makeEl, createTextNode: (v) => ({{ data: v }}) }},
      navigator: {{ platform: "MacIntel", userAgent: "Mac" }},
      matchMedia: () => ({{ matches: true, addEventListener() {{}} }}),
      performance: {{ now: () => 0 }},
      devicePixelRatio: 2,
      cancelAnimationFrame() {{}},
      requestAnimationFrame() {{ return 0; }},
      globalThis: {{}},
    }};
    vm.runInNewContext(fs.readFileSync({json.dumps(str(hud_js_path))}, "utf8"), sandbox);
    const hud = sandbox.createHud(stage, {{}}, sandbox.window);

    hud.dispatchEvent({{ type: "state_changed", state: "ARMED", trigger_source: "hotkey" }});
    hud.dispatchEvent({{ type: "action_result", action_id: "old-1", status: "cancelled", message: "Aborted by user", latency_ms: 120 }});
    const afterArmedStale = {{ state: hud.getState().daemonState, pillHidden: getEl("hud-pill").hidden, resultHidden: getEl("result").hidden }};

    hud.dispatchEvent({{ type: "state_changed", state: "IDLE" }});
    hud.dispatchEvent({{ type: "action_result", action_id: "old-2", status: "cancelled", message: "Aborted by user", latency_ms: 80 }});
    const afterIdleCancel = {{ state: hud.getState().daemonState, resultHidden: getEl("result").hidden, msg: getEl("result-message").textContent }};

    console.log(JSON.stringify({{ afterArmedStale, afterIdleCancel }}));
    """
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed: {res.stderr}"
    data = json.loads(res.stdout)
    assert data["afterArmedStale"] == {"state": "ARMED", "pillHidden": False, "resultHidden": True}
    assert data["afterIdleCancel"] == {"state": "IDLE", "resultHidden": False, "msg": "Aborted by user"}


def test_hotkey_barge_in_suppresses_abort_result_even_before_mic_opens() -> None:
    events: list[Any] = []
    loop = _SlowAgentLoop(sleep_s=5.0)
    daemon = _make_daemon(loop, events)
    stream = _FakeDuplexStream()
    runner = AudioPipelineRunner(daemon, stream=stream, enable_earcons=False, async_finalize=False)  # type: ignore[arg-type]
    try:
        worker = threading.Thread(
            target=lambda: daemon.on_utterance("open youtube home", TriggerSource.HOTKEY), daemon=True,
        )
        worker.start()
        assert loop.started.wait(timeout=2.0)
        assert daemon.fsm.state == DaemonState.EXECUTING

        # Simulate Option+Space barge-in while EXECUTING: even if old task unwinds before arm completes,
        # NO "Aborted by user" ActionResultEvent is emitted and the mic opens cleanly in ARMED.
        daemon.on_abort("hotkey_barge_in")
        worker.join(timeout=1.0)
        runner.handle_voice_trigger("arm")

        assert daemon.fsm.state == DaemonState.ARMED
        assert runner.mic_hardware_open is True
        assert not [e for e in events if isinstance(e, ActionResultEvent) and e.status == "cancelled"]
    finally:
        runner.stop()
