"""Unit tests for FrameRechunker, SileroVadOnnx, SmartTurnV3, Moonshine wrapper, and SpeechBranch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opendive_audio.moonshine_stt import (
    MoonshineTranscriberWrapper,
    OptionalWakeWordDetector,
    sanitize_keyterms,
    validate_moonshine_model_dir,
)
from opendive_audio.smart_turn import (
    MAX_SAMPLES,
    N_FRAMES,
    N_MELS,
    SmartTurnV3,
    extract_whisper_log_mel,
    truncate_and_right_align,
    zero_mean_unit_var_norm,
)
from opendive_audio.speech_branch import (
    VAD_CHUNK_SAMPLES,
    VAD_INPUT_SAMPLES,
    FrameRechunker,
    SileroVadOnnx,
    SpeechBranch,
    UtteranceResult,
)
from opendive_protocol.config import AudioConfig
from opendive_protocol.events import DaemonState, TriggerSource


@dataclass
class _FakeInput:
    name: str


class _FakeSmartTurnSession:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.seen_shapes: list[tuple[int, ...]] = []

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput(name="input_features")]

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        feat = feeds["input_features"]
        self.seen_shapes.append(tuple(feat.shape))
        return [np.array([[self.prob]], dtype=np.float32)]


class _FakeSileroSession:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.calls: list[dict[str, Any]] = []

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(
            {
                "input_shape": tuple(feeds["input"].shape),
                "context_head": feeds["input"][0, :64].copy(),
                "sr": int(feeds["sr"]),
                "state_shape": tuple(feeds["state"].shape),
            }
        )
        prob = self._probs.pop(0) if self._probs else 0.0
        next_state = feeds["state"] + np.float32(1.0)
        return [np.array([[prob]], dtype=np.float32), next_state]


class _FakeMoonshineBackend:
    def __init__(self, text: str = "open Cursor") -> None:
        self.text = text
        self.started = 0
        self.stopped = 0
        self.added_samples = 0
        self.keyterms: list[str] = []

    def set_keyterms(self, terms: list[str]) -> None:
        self.keyterms = list(terms)

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def add_audio(self, samples: list[float], sample_rate: int) -> None:
        assert sample_rate == 16000
        self.added_samples += len(samples)

    def update_transcription(self) -> str:
        return self.text


class _FakeWakeWordSession:
    def __init__(self, score: float) -> None:
        self.score = score
        self.calls = 0

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput(name="audio")]

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert "audio" in feeds
        self.calls += 1
        return [np.array([[self.score]], dtype=np.float32)]


def test_frame_rechunker_160_to_512_preserves_exact_order() -> None:
    rechunker = FrameRechunker(160, 512)
    source = np.arange(160 * 16, dtype=np.int16)  # 2560 samples == 5 * 512 exact
    chunks: list[np.ndarray] = []
    for i in range(0, source.size, 160):
        chunks.extend(rechunker.push(source[i : i + 160]))
    assert len(chunks) == 5
    assert all(c.shape == (512,) for c in chunks)
    assert rechunker.pending_samples == 0
    assert np.array_equal(np.concatenate(chunks), source)


def test_silero_vad_prepends_64_sample_context_and_resets() -> None:
    sess = _FakeSileroSession([0.85, 0.25])
    vad = SileroVadOnnx(session=sess)

    c1 = np.linspace(-0.5, 0.5, VAD_CHUNK_SAMPLES, dtype=np.float32)
    c2 = np.zeros(VAD_CHUNK_SAMPLES, dtype=np.float32)

    p1 = vad.process_chunk(c1)
    p2 = vad.process_chunk(c2)

    assert p1 == pytest.approx(0.85, abs=1e-5)
    assert p2 == pytest.approx(0.25, abs=1e-5)
    assert sess.calls[0]["input_shape"] == (1, VAD_INPUT_SAMPLES)
    assert sess.calls[0]["sr"] == 16000
    assert np.all(sess.calls[0]["context_head"] == 0.0)
    assert np.allclose(sess.calls[1]["context_head"], c1[-64:])

    vad.reset()
    assert np.all(vad.state == 0.0)
    assert np.all(vad.context == 0.0)


def test_smart_turn_right_align_and_no_double_sigmoid() -> None:
    short = np.ones(1000, dtype=np.float32) * 0.5
    aligned_short = truncate_and_right_align(short)
    assert aligned_short.shape == (MAX_SAMPLES,)
    assert np.all(aligned_short[:-1000] == 0.0)
    assert np.allclose(aligned_short[-1000:], 0.5)

    long_clip = np.arange(MAX_SAMPLES + 500, dtype=np.float32)
    aligned_long = truncate_and_right_align(long_clip)
    assert np.array_equal(aligned_long, long_clip[-MAX_SAMPLES:])

    normed = zero_mean_unit_var_norm(np.sin(np.linspace(0, 20, 4000, dtype=np.float32)))
    assert abs(float(np.mean(normed))) < 1e-4
    assert abs(float(np.std(normed)) - 1.0) < 1e-3

    feats = extract_whisper_log_mel(short)
    assert feats.shape == (1, N_MELS, N_FRAMES)
    assert feats.dtype == np.float32

    # Output from ONNX is ALREADY sigmoid-activated in [0, 1]; must NOT apply sigmoid twice.
    fake_sess = _FakeSmartTurnSession(prob=0.12)
    model = SmartTurnV3(session=fake_sess)
    pred = model.predict_endpoint(short, threshold=0.5)
    assert fake_sess.seen_shapes == [(1, N_MELS, N_FRAMES)]
    assert pred.probability == pytest.approx(0.12, abs=1e-5)
    assert pred.complete is False


def test_moonshine_wrapper_validates_ort_arch_and_keyterms(tmp_path: Path) -> None:
    onnx_only = tmp_path / "onnx_only"
    onnx_only.mkdir()
    (onnx_only / "encoder.onnx").write_bytes(b"fake")
    with pytest.raises(ValueError, match=r"\.ort"):
        validate_moonshine_model_dir(onnx_only)

    ort_dir = tmp_path / "ort_ok"
    ort_dir.mkdir()
    (ort_dir / "encoder.ort").write_bytes(b"fake")
    validate_moonshine_model_dir(ort_dir)

    with pytest.raises(ValueError, match="Unsupported Moonshine arch"):
        MoonshineTranscriberWrapper(arch="medium_streaming", backend=_FakeMoonshineBackend())

    assert sanitize_keyterms(["Cursor, IDE", "Brave", "brave", "  Obsidian  "]) == [
        "Cursor IDE",
        "Brave",
        "Obsidian",
    ]

    backend = _FakeMoonshineBackend(text="open Obsidian")
    wrapper = MoonshineTranscriberWrapper(audio_cfg=AudioConfig(), backend=backend)
    assert wrapper.options == {"keyterm_boost": "2.0"}
    wrapper.set_keyterms(["Obsidian", "Brave, Browser"])
    assert backend.keyterms == ["Obsidian", "Brave Browser"]
    wrapper.add_audio(np.zeros(512, dtype=np.int16))
    text, stt_ms = wrapper.finalize_stream()
    assert text == "open Obsidian"
    assert stt_ms >= 0.0
    assert backend.started == 1
    assert backend.stopped == 1
    assert backend.added_samples == 512


def test_speech_branch_idle_blocks_stt_and_supports_optional_wakeword() -> None:
    wake_hits: list[bool] = []
    backend = _FakeMoonshineBackend(text="should not fire")
    branch = SpeechBranch(
        vad=SileroVadOnnx(session=_FakeSileroSession([0.99] * 10)),
        smart_turn=SmartTurnV3(session=_FakeSmartTurnSession(0.95)),
        transcriber=MoonshineTranscriberWrapper(backend=backend),
        wakeword=OptionalWakeWordDetector(session=_FakeWakeWordSession(0.91)),
        on_wakeword=lambda: wake_hits.append(True),
    )

    frame = np.zeros(160, dtype=np.int16)
    assert branch.process_frame(frame, DaemonState.IDLE) == []
    assert len(wake_hits) == 1
    assert backend.added_samples == 0


def test_speech_branch_armed_and_dictating_end_to_end() -> None:
    # 2 speech chunks followed by 2 silence chunks -> SmartTurn finalizes utterance.
    vad_sess = _FakeSileroSession([0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1])
    turn_sess = _FakeSmartTurnSession(0.88)
    backend = _FakeMoonshineBackend(text="open Brave")
    emitted_cb: list[UtteranceResult] = []

    branch = SpeechBranch(
        vad=SileroVadOnnx(session=vad_sess),
        smart_turn=SmartTurnV3(session=turn_sess),
        transcriber=MoonshineTranscriberWrapper(backend=backend),
        silence_chunks_for_turn_check=2,
        on_utterance=emitted_cb.append,
    )

    frame = np.ones(160, dtype=np.int16) * 100
    results: list[UtteranceResult] = []
    # 13 * 160 = 2080 samples => 4 complete 512-sample chunks (2 speech + 2 silence)
    for _ in range(13):
        results.extend(branch.process_frame(frame, DaemonState.ARMED))

    assert len(results) == 1
    assert results[0].text == "open Brave"
    assert results[0].trigger_source == TriggerSource.VOICE
    assert results[0].is_dictation is False
    assert results[0].turn_probability == pytest.approx(0.88, abs=1e-5)
    assert len(emitted_cb) == 1

    # Dictation mode tags is_dictation=True
    backend.text = "hello world"
    dict_results: list[UtteranceResult] = []
    for _ in range(10):
        dict_results.extend(branch.process_frame(frame, DaemonState.DICTATING))
    assert len(dict_results) == 1
    assert dict_results[0].text == "hello world"
    assert dict_results[0].is_dictation is True
