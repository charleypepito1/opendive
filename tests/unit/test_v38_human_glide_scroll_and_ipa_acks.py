"""Unit tests for smooth human cursor glides, popup-escaping scroll, and Misaki IPA micro-acks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from opendive_audio.feedback import KOKORO_SAMPLE_RATE, KOKORO_VOCAB, text_to_tokens
from opendive_audio.micro_acks import MicroAckPlayer, _normalize_ack_pcm
from opendive_os.native_actions import _resolve_safe_scroll_point
from opendive_os.smooth_pointer import compute_glide_waypoints
from opendive_protocol.actions import ActionKind
from opendive_router import RecentActionMemory, match_fastpath


def test_smooth_glide_waypoints_form_eased_bezier_arc_and_land_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    monkeypatch.delenv("OPENDIVE_INSTANT_POINTER", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    pts = compute_glide_waypoints(960.0, 540.0, 240.0, 180.0, instant=False)
    assert 12 <= len(pts) <= 34
    assert pts[-1][0] == 240 and pts[-1][1] == 180
    total_duration = sum(d for _, _, d in pts[1:])
    assert 0.16 <= total_duration <= 0.45

    # Midpoint deviates softly off the straight chord (human hand arc, not a rigid laser line).
    mid_x, mid_y, _ = pts[len(pts) // 2]
    dx, dy = 240.0 - 960.0, 180.0 - 540.0
    cross = abs((mid_x - 960.0) * dy - (mid_y - 540.0) * dx) / math.hypot(dx, dy)
    assert cross >= 3.0

    # Instant mode collapses directly to a single final point.
    assert compute_glide_waypoints(960.0, 540.0, 240.0, 180.0, instant=True) == [(240, 180, 0.0)]


def test_scroll_escapes_top_right_media_flyout_and_honors_explicit_regions() -> None:
    size_fn = lambda: (1920.0, 1080.0)  # noqa: E731

    # Cursor left inside Brave's top-right Media Controls popup after clicking Pause -> moves to center.
    assert _resolve_safe_scroll_point(
        None,
        None,
        cursor_pos_fn=lambda: (1640.0, 280.0),
        screen_size_fn=size_fn,
        last_agent_click=(1645.0, 275.0),
    ) == (960.0, 540.0)

    # Cursor already in middle content stays put when no explicit region is given.
    assert (
        _resolve_safe_scroll_point(
            None,
            None,
            cursor_pos_fn=lambda: (900.0, 520.0),
            screen_size_fn=size_fn,
            last_agent_click=(900.0, 520.0),
        )
        is None
    )

    # Explicit regions always glide to the requested viewport zone.
    assert _resolve_safe_scroll_point(
        None, None, region="center", cursor_pos_fn=lambda: (1640.0, 280.0), screen_size_fn=size_fn
    ) == (960.0, 540.0)
    assert _resolve_safe_scroll_point(
        None, None, region="left", cursor_pos_fn=lambda: (960.0, 540.0), screen_size_fn=size_fn
    ) == (480.0, 540.0)
    assert _resolve_safe_scroll_point(
        None, None, region="right", cursor_pos_fn=lambda: (960.0, 540.0), screen_size_fn=size_fn
    ) == (1440.0, 540.0)


def test_scroll_region_fastpath_and_recenter_followup_correction() -> None:
    direct = match_fastpath("can you scroll down in the middle of the screen")
    assert direct is not None
    assert direct.steps[0].kind == ActionKind.WINDOW_MANAGE
    assert direct.steps[0].params["command"] == "scroll"
    assert direct.steps[0].params["direction"] == "down"
    assert direct.steps[0].params["region"] == "center"

    mem = RecentActionMemory(ttl_s=15.0)
    prev = match_fastpath("can you scroll down")
    assert prev is not None
    mem.record(prev, now_s=100.0)

    # Exact real-world voice correction when scrolling got trapped in a corner popup:
    recentered = mem.match_followup(
        "you're doing it in the thing can you do it in the middle of the screen",
        now_s=104.0,
    )
    assert recentered is not None
    assert recentered.steps[0].params["command"] == "scroll"
    assert recentered.steps[0].params["direction"] == "down"
    assert recentered.steps[0].params["region"] == "center"

    # Unrelated click commands mentioning a side must NOT be hijacked as scroll follow-ups.
    assert mem.match_followup("click the button on the left", now_s=105.0) is None


def test_kokoro_ipa_phonemization_and_24k_silence_trimmed_micro_acks() -> None:
    inv = {v: k for k, v in KOKORO_VOCAB.items()}
    decoded = {
        phrase: "".join(inv[t] for t in text_to_tokens(phrase)[0].tolist()[1:-1])
        for phrase in ("Got it.", "Sure.", "Done.", "Here you go.", "Confirm?")
    }
    assert decoded["Got it."] == "\u02c8\u0261\u0251\u027e\u026at."
    assert decoded["Sure."] == "\u0283\u028a\u0279."
    assert decoded["Done."] == "d\u028cn."
    assert decoded["Here you go."] == "h\u026a\u0279 ju \u0261O."
    assert decoded["Confirm?"] == "k\u0259n\u02c8f\u025c\u0279m?"

    # Leading/trailing dead silence (400 ms each) is trimmed cleanly with smooth fades.
    sr = KOKORO_SAMPLE_RATE
    lead = np.zeros(int(sr * 0.40), dtype=np.int16)
    voice = np.full(int(sr * 0.25), 14000, dtype=np.int16)
    tail = np.zeros(int(sr * 0.45), dtype=np.int16)
    trimmed = _normalize_ack_pcm(np.concatenate([lead, voice, tail]), sample_rate=sr)
    assert int(sr * 0.26) <= trimmed.size <= int(sr * 0.34)
    assert abs(int(trimmed[0])) < 500 and abs(int(trimmed[-1])) < 500
    assert MicroAckPlayer()._sample_rate == KOKORO_SAMPLE_RATE
