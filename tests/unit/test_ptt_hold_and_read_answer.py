"""Tests for PTT hold cutoff prevention and read-and-answer multi-step routing."""

from __future__ import annotations

from collections.abc import Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest

from opendive_audio.speech_branch import SpeechBranch
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.fastpath_guards import (
    decompose_multi_step_plan,
    is_multi_step_goal,
    is_screen_qa_utterance,
)
from opendive_daemon.headless import HeadlessDaemon
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, VoiceTriggerEvent


class _FakeTranscriber:
    prefer_stream_finalize = True

    def __init__(self, final_text: str = "can you read all the messages from T and answer them") -> None:
        self.final_text = final_text
        self.chunks = 0
        self.finalize_calls = 0

    def set_keyterms(self, terms: Sequence[str]) -> None:
        _ = terms

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = (chunk, sample_rate)
        self.chunks += 1

    def finalize_stream(self) -> tuple[str, float]:
        self.finalize_calls += 1
        return (self.final_text, 40.0)

    def stop(self) -> None:
        pass


def test_ptt_hold_never_cuts_off_during_long_mid_sentence_pause() -> None:
    # VAD returns speech for first 4 chunks, then 60 chunks (~2 seconds!) of silence while PTT is held.
    probs = [0.9] * 4 + [0.01] * 60
    idx = {"i": 0}
    vad = MagicMock()
    vad.process_chunk.side_effect = lambda _c: probs[min(idx["i"], len(probs) - 1)] if not idx.__setitem__("i", idx["i"] + 1) else 0.0
    tr = _FakeTranscriber()
    sb = SpeechBranch(OpenDiveConfig().audio, vad=vad, transcriber=tr, silence_chunks_for_turn_check=4, max_silence_chunks_fallback=8)

    sb.set_ptt_held(True)
    frame = np.ones(160, dtype=np.int16) * 500
    emitted_during_hold = []
    # 160 * 32 = 5120 samples = 10 VAD chunks (>= max_silence_chunks_fallback=8!)
    for _ in range(96):
        emitted_during_hold.extend(sb.process_frame(frame, DaemonState.ARMED))

    # Must NEVER auto-finalize while PTT is held!
    assert emitted_during_hold == []
    assert tr.finalize_calls == 0

    # Releasing PTT immediately finalizes the entire utterance!
    utt = sb.force_finalize()
    assert utt is not None
    assert utt.text == "can you read all the messages from T and answer them"
    assert tr.finalize_calls == 1


def test_audio_runner_handles_ptt_hold_event_and_releases_on_ptt_release() -> None:
    evt = VoiceTriggerEvent(action="ptt_hold")
    assert evt.action == "ptt_hold"

    daemon = HeadlessDaemon(config=OpenDiveConfig(), dry_run=True)
    sb = SpeechBranch(daemon.config.audio)
    runner = AudioPipelineRunner(daemon, speech_branch=sb, enable_earcons=False)
    runner.handle_voice_trigger("arm")
    assert daemon.fsm.state == DaemonState.ARMED
    assert sb._ptt_held is False

    runner.handle_voice_trigger("ptt_hold")
    assert sb._ptt_held is True

    runner.handle_voice_trigger("ptt_release")
    assert sb._ptt_held is False


@pytest.mark.parametrize(
    "utterance",
    [
        "can you read all the messages from T and answer them",
        "can you read messages from T and reply to them",
        "read message from T and respond",
        "summarize this page and put it in my notes",
    ],
)
def test_read_and_answer_commands_route_to_multi_step_agent_not_readonly_qa(utterance: str) -> None:
    assert is_screen_qa_utterance(utterance) is False
    assert is_multi_step_goal(utterance) is True
    assert len(decompose_multi_step_plan(utterance)) >= 2


def test_read_messages_from_person_also_bypasses_static_qa_while_plain_questions_stay_qa() -> None:
    assert is_screen_qa_utterance("can you read all the messages from T") is False
    assert is_screen_qa_utterance("read latest message from T") is False
    assert is_screen_qa_utterance("what is the latest message from T") is False
    assert is_screen_qa_utterance("what is on my screen?") is True
    assert is_screen_qa_utterance("summarize this page") is True
