"""Unit tests for pre-cached Kokoro micro-acks and calm human HUD status formatting."""

from __future__ import annotations

import numpy as np

from opendive_audio.micro_acks import MicroAckPlayer
from opendive_daemon.human_tone import (
    format_friendly_error,
    format_seeing_status,
    format_thinking_status,
    friendly_app_name,
    handle_micro_ack_event,
)
from opendive_daemon.overlay_prefs_voice import parse_overlay_pref_command
from opendive_protocol import events as ev
from opendive_protocol.overlay_prefs import OverlayPrefs


class _FakeKokoro:
    def __init__(self) -> None:
        self.synth_calls: list[str] = []
        self.unload_calls = 0

    def synthesize(self, text: str, *, speed: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
        self.synth_calls.append(text)
        return np.full(400, 12000, dtype=np.int16)

    def unload(self) -> bool:
        self.unload_calls += 1
        return True


def test_micro_acks_warm_unloads_weights_rotates_and_respects_cooldown_and_blindfold() -> None:
    now = [10.0]
    played: list[tuple[int, int]] = []
    stopped = [0]
    tts = _FakeKokoro()
    player = MicroAckPlayer(
        tts=tts,  # type: ignore[arg-type]
        mode="brief",
        cooldown_s=3.5,
        play_fn=lambda pcm, sr: played.append((int(pcm.size), sr)),
        stop_fn=lambda: stopped.__setitem__(0, stopped[0] + 1),
        clock=lambda: now[0],
    )
    count = player.warm_cache(unload_after=True)
    assert count >= 6
    assert tts.unload_calls == 1
    assert player.cached_bytes > 0 and player.cached_bytes < 200_000

    # First play succeeds; rapid repeat inside cooldown is suppressed
    first = player.play("working")
    assert first == "On it."
    assert len(played) == 1
    now[0] += 1.0
    assert player.play("working") is None

    # After cooldown, rotates to next phrase and never repeats back-to-back
    now[0] += 4.0
    second = player.play("working")
    assert second == "Got it." and second != first
    assert len(played) == 2

    # Blindfold suppresses playback
    now[0] += 5.0
    assert player.play("working", blindfold_active=True) is None

    # Mode change to text_only halts and suppresses audio
    player.set_mode("text_only")
    assert stopped[0] >= 1
    assert player.play("working") is None


def test_human_tone_formatting_and_event_bridge() -> None:
    assert friendly_app_name("GeForceNOW.exe") == "GeForce NOW"
    assert friendly_app_name("obs64.exe") == "OBS"
    assert format_thinking_status("GeForceNOW.exe", turn_index=0) == "On it · GeForce NOW"
    assert format_thinking_status("brave.exe", turn_index=1) == "Got it · Brave"
    assert format_seeing_status("obs64.exe") == "Looking at OBS"
    assert "API key" in format_friendly_error("Visual planner failed: HTTP 400 API key not valid")
    assert "unclear" in format_friendly_error("Visual planner response did not contain JSON:")

    # Voice commands for voice_acks mode
    base = OverlayPrefs()
    off = parse_overlay_pref_command("turn off voice acks", base)
    assert off is not None and off[0].voice_acks == "off"
    quiet = parse_overlay_pref_command("set voice acks to text only", base)
    assert quiet is not None and quiet[0].voice_acks == "text_only"
    on = parse_overlay_pref_command("enable brief voice acks", off[0])
    assert on is not None and on[0].voice_acks == "brief"

    # Event handler updates mode and triggers play on thinking
    tts = _FakeKokoro()
    played: list[int] = []
    player = MicroAckPlayer(tts=tts, play_fn=lambda pcm, _sr: played.append(int(pcm.size)), stop_fn=lambda: None)  # type: ignore[arg-type]
    player.warm_cache()
    handle_micro_ack_event(player, ev.StatusUpdateEvent(phase="thinking", detail="On it · Brave"))
    assert len(played) == 1
    handle_micro_ack_event(player, ev.RuntimeSettingsEvent(overlay_prefs=OverlayPrefs(voice_acks="off")))
    assert player.mode == "off"
