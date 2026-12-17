"""Unit tests for safe scroll viewport targeting, casual scroll phrasing, and PTT double-finalize guard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from opendive_audio.speech_branch import SpeechBranch
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.headless import HeadlessDaemon
from opendive_os import native_actions as na
from opendive_os.base import AdapterResult
from opendive_os.native_actions import (
    _resolve_safe_scroll_point,
    scroll_with_focus_restore,
    slow_scroll,
)
from opendive_protocol.actions import ActionKind
from opendive_protocol.config import AudioConfig, OpenDiveConfig
from opendive_protocol.events import DaemonState, ExecutionTier
from opendive_router import match_fastpath, match_parametric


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


class _StubFinalizerWorker:
    def __init__(self, *, in_flight: bool = False) -> None:
        self.in_flight = in_flight
        self.on_utterance: Any = None
        self.on_empty: Any = None
        self.on_error: Any = None

    def cancel_pending(self) -> None:
        return None

    def stop(self, timeout_s: float = 2.0) -> None:
        _ = timeout_s


def test_resolve_safe_scroll_point_zones_and_explicit_coords() -> None:
    size_fn = lambda: (1440.0, 900.0)  # noqa: E731

    # Top browser tab bar / chrome zone (cy < 150) -> moves to page center.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (150.0, 32.0), screen_size_fn=size_fn) == (
        720.0,
        450.0,
    )
    # Bottom Dock / taskbar zone (cy > sh - 85 = 815) -> moves to page center.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (700.0, 860.0), screen_size_fn=size_fn) == (
        720.0,
        450.0,
    )
    # Outer 24 px left/right screen edges -> moves to page center.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (10.0, 400.0), screen_size_fn=size_fn) == (
        720.0,
        450.0,
    )
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (1430.0, 400.0), screen_size_fn=size_fn) == (
        720.0,
        450.0,
    )
    # Already safely inside page content -> returns None (don't yank cursor away).
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (500.0, 400.0), screen_size_fn=size_fn) is None
    # Explicit (x, y) is always preserved unchanged even if in top bar.
    assert _resolve_safe_scroll_point(150, 32, cursor_pos_fn=lambda: (500.0, 400.0), screen_size_fn=size_fn) == (
        150.0,
        32.0,
    )
    # Invalid / tiny display dimensions return None safely.
    assert _resolve_safe_scroll_point(None, None, cursor_pos_fn=lambda: (10.0, 10.0), screen_size_fn=lambda: (200.0, 200.0)) is None


def test_scroll_helpers_apply_resolved_safe_point_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int, float | None, float | None]] = []
    monkeypatch.setattr(na.sys, "platform", "darwin")
    monkeypatch.setattr(na, "_macos_ax_trusted", lambda: True)
    monkeypatch.setattr(na, "_get_main_screen_size", lambda: (1440.0, 900.0))
    monkeypatch.setattr(na, "_get_cursor_pos", lambda: (150.0, 32.0))
    monkeypatch.setattr(
        na,
        "_scroll_macos_tagged",
        lambda direction, amount, *, x=None, y=None, **_kw: calls.append((direction, amount, x, y))
        or AdapterResult(ok=True, code="ok", message="ok"),
    )

    res = scroll_with_focus_restore("down", 360)
    assert res.ok is True
    assert calls == [("down", 360, 720.0, 450.0)]

    calls.clear()
    res_slow = slow_scroll("down", steps=3, step_amount=120, interval_s=0.05)
    assert res_slow.ok is True
    # Positioned once on step 0, then leaves cursor alone for remaining steps.
    assert calls == [
        ("down", 120, 720.0, 450.0),
        ("down", 120, None, None),
        ("down", 120, None, None),
    ]


@pytest.mark.parametrize(
    ("utterance", "expected_direction", "expected_scale"),
    [
        ("Can you scroll back up a bit more", "up", "small"),
        ("can you just scroll down a little bit", "down", "small"),
        ("can you just scroll back up a bit more", "up", "small"),
        ("scroll up just a bit", "up", "small"),
        ("go back up a bit more", "up", "small"),
        ("scroll back up a bit more", "up", "small"),
        ("scroll up a little bit", "up", "small"),
        ("scroll up a little bit more", "up", "small"),
        ("scroll down just a bit", "down", "small"),
        ("scroll down just a little", "down", "small"),
        ("scroll up a bit", "up", "small"),
        ("go back up a little bit", "up", "small"),
        ("now scroll down", "down", "default"),
        ("just scroll up a lot", "up", "large"),
    ],
)
def test_casual_scroll_phrasings_match_tier15_with_scaled_amounts(
    utterance: str,
    expected_direction: str,
    expected_scale: str,
) -> None:
    plan = match_fastpath(utterance)
    assert plan is not None, f"Expected Tier-1.5 scroll match for {utterance!r}"
    assert plan.tier == ExecutionTier.TIER1_5
    step = plan.steps[0]
    assert step.kind == ActionKind.WINDOW_MANAGE
    assert step.params["command"] == "scroll"
    assert step.params["direction"] == expected_direction

    default_amt = int(match_fastpath("scroll down").steps[0].params["amount"])  # type: ignore[union-attr,arg-type]
    amt = int(step.params["amount"])  # type: ignore[arg-type]
    if expected_scale == "small":
        assert 0 < amt < default_amt
    elif expected_scale == "large":
        assert amt > default_amt
    else:
        assert amt == default_amt


@pytest.mark.parametrize("utterance", ["go back", "just go back", "can you go back", "please go back"])
def test_bare_go_back_still_maps_to_browser_back(utterance: str) -> None:
    plan = match_parametric(utterance)
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER1_5
    assert plan.steps[0].kind == ActionKind.WINDOW_MANAGE
    assert plan.steps[0].target == "browser_back"
    assert plan.steps[0].params == {"command": "browser_back"}


def test_ptt_release_skips_double_finalize_when_finalizer_in_flight_and_speech_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(
        config=OpenDiveConfig(audio=AudioConfig(mic_privacy_mode="mic_only_on_trigger")),
        dry_run=True,
        on_event=events.append,
    )
    stream = _FakeDuplexStream()
    branch = SpeechBranch()
    worker = _StubFinalizerWorker(in_flight=True)
    force_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(branch, "force_finalize", lambda **kw: force_calls.append(kw) or None)

    runner = AudioPipelineRunner(
        daemon,
        stream=stream,  # type: ignore[arg-type]
        speech_branch=branch,
        finalizer_worker=worker,  # type: ignore[arg-type]
        enable_earcons=False,
    )
    try:
        runner.start()
        runner.handle_voice_trigger("arm")
        assert daemon.fsm.state == DaemonState.ARMED
        assert runner.mic_hardware_open is True

        # Simulate Auto-VAD already finished speech (_speech_active == False), queued async finalizer
        # (worker.in_flight == True), while _preroll still holds trailing audio frames.
        branch._speech_active = False
        branch._preroll.append(np.zeros(512, dtype=np.float32))

        runner.handle_voice_trigger("ptt_release")

        assert force_calls == [], "ptt_release must NOT call force_finalize() a second time while finalizer is in_flight"
        assert runner.mic_hardware_open is False, "ptt_release should still close the mic in mic_only_on_trigger mode"
        assert daemon.fsm.state == DaemonState.ARMED, "FSM must stay ARMED waiting for the in-flight async finalizer"
    finally:
        runner.stop()
