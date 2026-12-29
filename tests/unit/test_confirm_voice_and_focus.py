"""Tests for hands-free voice confirmation during AWAITING_CONFIRM and post-click focus restoration."""

from __future__ import annotations

from typing import Any, Literal
from unittest.mock import MagicMock

import numpy as np
import pytest

from opendive_audio.speech_branch import SpeechBranch
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.red_binding import make_visual_pending_action
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os import native_actions as _na
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, ExecutionTier, StatusUpdateEvent, TriggerSource
from opendive_router.discourse_triggers import DiscourseIntent, evaluate_discourse


class _SwitchableAdapter:
    os_name: Literal["darwin"] = "darwin"

    def __init__(self, app_name: str = "Brave Browser", title: str = "YouTube") -> None:
        self.app_name = app_name
        self.title = title
        self.url: str | None = None
        self.typed: list[str] = []

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(
            os_name=self.os_name,
            session_type="aqua",
            app_name=self.app_name,
            window_title=self.title,
            url=self.url,
        )

    def inject_text(self, text: str) -> AdapterResult:
        self.typed.append(text)
        return AdapterResult(ok=True, message=f"Typed {text}")


class _FakeStream:
    def __init__(self) -> None:
        self.is_running = False
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.is_running = True
        self.starts += 1

    def stop(self) -> None:
        self.is_running = False
        self.stops += 1

    def enqueue_playback(self, _pcm: Any) -> None:
        pass


@pytest.mark.parametrize("phrase", ["Yes, do it.", "yes do it", "yes", "do it", "confirm", "go ahead", "oui"])
def test_discourse_confirm_yes_matches_spoken_phrases_with_punctuation(phrase: str) -> None:
    match = evaluate_discourse(phrase, state=DaemonState.AWAITING_CONFIRM)
    assert match.intent == DiscourseIntent.CONFIRM_YES


@pytest.mark.parametrize("phrase", ["No, cancel.", "no cancel", "no", "cancel", "stop", "non"])
def test_discourse_confirm_no_matches_spoken_phrases_with_punctuation(phrase: str) -> None:
    match = evaluate_discourse(phrase, state=DaemonState.AWAITING_CONFIRM)
    assert match.intent == DiscourseIntent.CONFIRM_NO


def test_spoken_yes_and_no_resolve_awaiting_confirm_while_unrelated_stays_locked() -> None:
    adapter = _SwitchableAdapter("Notes", "My Note")
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=adapter, dry_run=True)  # type: ignore[arg-type]

    paused = daemon.on_utterance("delete all files in Documents", TriggerSource.VOICE)
    assert paused.status == "awaiting_confirm"
    assert daemon.fsm.state == DaemonState.AWAITING_CONFIRM

    # Unrelated chatter must NEVER bypass confirmation.
    stay = daemon.on_utterance("what is the weather", TriggerSource.VOICE)
    assert stay.status == "awaiting_confirm"
    assert daemon.fsm.state == DaemonState.AWAITING_CONFIRM

    # Spoken "Yes, do it." executes the approved RED action.
    yes_out = daemon.on_utterance("Yes, do it.", TriggerSource.VOICE)
    assert yes_out.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE

    # Spoken "No, cancel." cancels cleanly.
    paused2 = daemon.on_utterance("delete all files in Documents", TriggerSource.VOICE)
    assert paused2.status == "awaiting_confirm"
    no_out = daemon.on_utterance("No, cancel.", TriggerSource.VOICE)
    assert no_out.status == "rejected"
    assert no_out.message == "red_rejected_by_user"
    assert daemon.fsm.state == DaemonState.IDLE


def test_speech_branch_and_audio_runner_listen_during_awaiting_confirm() -> None:
    events: list[Any] = []
    adapter = _SwitchableAdapter("Notes", "My Note")
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=adapter, dry_run=True, on_event=events.append)  # type: ignore[arg-type]

    fake_vad = MagicMock()
    fake_vad.process_chunk.return_value = 0.0
    sb = SpeechBranch(daemon.config.audio, vad=fake_vad)
    stream = _FakeStream()
    runner = AudioPipelineRunner(daemon, stream=stream, speech_branch=sb, enable_earcons=False)  # type: ignore[arg-type]

    paused = daemon.on_utterance("delete all files in Documents", TriggerSource.VOICE)
    assert paused.status == "awaiting_confirm"
    assert runner.sync_confirm_mic(True) is True
    assert runner.mic_hardware_open is True
    assert stream.starts == 1
    assert any(isinstance(e, StatusUpdateEvent) and e.phase == "listening" for e in events)

    # SpeechBranch must actively process frames in AWAITING_CONFIRM (push 4x160 = 640 >= 512 VAD chunk).
    frame = np.zeros(160, dtype=np.int16)
    for _ in range(4):
        sb.process_frame(frame, DaemonState.AWAITING_CONFIRM)
    assert fake_vad.process_chunk.call_count >= 1

    # Resolving confirmation closes the mic cleanly.
    daemon.on_utterance("cancel", TriggerSource.VOICE)
    assert daemon.fsm.state == DaemonState.IDLE
    assert runner.sync_confirm_mic(False) is False
    assert runner.mic_hardware_open is False
    assert stream.stops == 1


def test_mid_task_red_confirm_binds_live_app_restores_hud_focus_and_rejects_real_hijack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _SwitchableAdapter("Brave Browser", "YouTube")

    class _FakeCrossAppLoop:
        desktop_gbuffer = None
        keyframe_ring = None
        visual_redactor = None
        win_native_rpc = None
        browser_bridge = None

        async def run_task(self, *_a: Any, **_kw: Any) -> AgentRunResult:
            # Simulate multi-step task switching from Brave Browser -> Notes before hitting RED step.
            adapter.app_name = "Notes"
            adapter.title = "Steam Games"
            step = VisualPlanStep(action="type", text="Hades\nCeleste", label="Write games", is_destructive_ui=True)
            pa = make_visual_pending_action(step, logical_xy=None)
            return AgentRunResult(
                status="needs_confirmation",
                message="Confirm irreversible action: type Write games",
                tier=ExecutionTier.TIER3A,
                steps_taken=4,
                history=["Opened Steam", "Opened Notes"],
                pending_action=pa,
            )

    daemon = HeadlessDaemon(
        config=OpenDiveConfig(),
        adapter=adapter,  # type: ignore[arg-type]
        agent_loop=_FakeCrossAppLoop(),  # type: ignore[arg-type]
    )
    paused = daemon.on_utterance("open steam and list my games in notepad", TriggerSource.HOTKEY)
    assert paused.status == "awaiting_confirm"
    assert paused.action_id is not None
    # Bound probe must reflect the LIVE app (Notes), NOT stale Step-0 Brave Browser!
    assert daemon.pending_confirmation is not None
    assert daemon.pending_confirmation.probe.active_app == "Notes"

    # Simulate clicking "Yes, do it" temporarily focusing OpenDive HUD, plus macOS empty-title fallback.
    adapter.app_name = "OpenDive"
    adapter.title = ""
    restored_apps: list[str | None] = []

    def fake_restore(preferred_app: str | None = None) -> bool:
        restored_apps.append(preferred_app)
        adapter.app_name = preferred_app or "Notes"
        adapter.title = ""  # simulate macOS osascript timeout fallback returning empty title
        return True

    monkeypatch.setattr(_na, "restore_non_hud_focus", fake_restore)
    monkeypatch.setattr(_na, "press_hotkey", lambda key: AdapterResult(ok=True, message=key))
    from opendive_daemon import visual_executor as _ve

    monkeypatch.setattr(_ve, "press_hotkey", lambda key: AdapterResult(ok=True, message=key))

    approved = daemon.confirm_red(paused.action_id, approved=True)
    assert approved.status == "executed"
    assert restored_apps and restored_apps[0] == "Notes"
    assert adapter.typed == ["Hades", "Celeste"]

    # Security invariant: a genuine app hijack to Terminal STILL rejects with approval_target_changed!
    adapter.app_name = "Brave Browser"
    adapter.title = "YouTube"
    paused2 = daemon.on_utterance("open steam and list my games in notepad", TriggerSource.HOTKEY)
    assert paused2.status == "awaiting_confirm" and paused2.action_id is not None
    adapter.app_name = "Terminal"
    adapter.title = "zsh"
    hijacked = daemon.confirm_red(paused2.action_id, approved=True)
    assert hijacked.status == "rejected"
    assert hijacked.message == "approval_target_changed"


def test_macos_restore_non_hud_focus_prefers_live_app_over_stale_and_uses_fast_appkit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opendive_os import tab_switcher as _ts

    activated: list[str | None] = []
    monkeypatch.setattr(_na.sys, "platform", "darwin")
    monkeypatch.setattr(_na, "_LAST_NON_HUD_APP", "StaleOldApp")
    monkeypatch.setattr(_ts, "frontmost_macos_app_name", lambda: "Discord")
    monkeypatch.setattr(
        _ts,
        "activate_macos_running_app",
        lambda *, bundle_id=None, app_name=None: (activated.append(app_name), "com.hnc.Discord")[1],
    )
    monkeypatch.setattr(
        _ts,
        "surface_macos_app",
        lambda *_a, **_kw: pytest.fail("Should use fast activate_macos_running_app, not open -b"),
    )
    monkeypatch.setattr(_na.time, "sleep", lambda _s: None)

    assert _na.restore_non_hud_focus() is True
    assert activated == ["Discord"]
    assert _na.last_remembered_window_title() == "Discord"


def test_cancel_pending_suppresses_in_flight_confirm_stt_result() -> None:
    import threading

    from opendive_audio.finalizer_worker import SttFinalizerWorker

    started = threading.Event()
    release = threading.Event()
    delivered: list[str] = []

    worker = SttFinalizerWorker(on_utterance=lambda u: delivered.append(u.text))
    try:
        def _slow_stt() -> tuple[str, float]:
            started.set()
            release.wait(timeout=2.0)
            return ("stale confirm audio", 120.0)

        worker.submit(_slow_stt)
        assert started.wait(timeout=1.0)
        # User clicks "Yes, do it" while STT is still running -> cancel_pending MUST suppress callback!
        worker.cancel_pending()
        release.set()
        assert worker.drain(timeout_s=2.0)
        assert delivered == []
    finally:
        worker.stop(timeout_s=1.0)


