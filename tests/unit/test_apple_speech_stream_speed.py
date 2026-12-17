"""Focused regression tests for Apple Speech warm streaming finalize fast-path."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opendive_audio.apple_speech_stt import AppleSpeechTranscriber
from opendive_audio.finalizer_worker import (
    SttFinalizerWorker,
    UtteranceResult,
    build_detached_finalize_fn,
)


def _speech_wave(seconds: float = 0.25, sample_rate: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(seconds * sample_rate), dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _write_recording_helper(
    tmp_path: Path,
    *,
    name: str,
    cmd_log: Path,
    partial: str = "Can you go back to YouTube",
    final: str | None = "Can you go back to YouTube",
    hang_on_finalize: bool = False,
) -> Path:
    script = tmp_path / name
    script.write_text(
        f"""import json, sys, time
log_path = {str(cmd_log)!r}
print(json.dumps({{"type":"ready","authorized":True,"on_device":True,"locale":"en-US"}}), flush=True)
for raw in sys.stdin:
    if not (raw := raw.strip()):
        continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"cmd": cmd}}) + "\\n")
    if cmd == "audio" and {partial!r}:
        print(json.dumps({{"type":"partial","text":{partial!r}}}), flush=True)
    elif cmd == "finalize":
        if {hang_on_finalize!r}:
            time.sleep(5.0)
        elif {final is not None!r}:
            print(json.dumps({{"type":"final","id":msg.get("id",""),"text":{final or ""!r},"latency_ms":12.5}}), flush=True)
""",
        encoding="utf-8",
    )
    return script


class _FallbackSpy:
    def __init__(self, text: str = "whisper fallback transcript") -> None:
        self.text = text
        self.calls = 0
        self.last_debug = "ok spy_whisper"

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        _ = samples
        self.calls += 1
        return (self.text, 35.0)

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


class _BatchOnlyTranscriber:
    """Batch-style transcriber without ``prefer_stream_finalize`` (like WarmWhisperServerTranscriber)."""

    def __init__(self) -> None:
        self.stop_calls = 0
        self.transcribe_calls = 0
        self.finalize_calls = 0

    def stop(self) -> None:
        self.stop_calls += 1

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        self.transcribe_calls += 1
        return (f"batch:{samples.size}", 15.0)

    def finalize_stream(self) -> tuple[str, float]:
        self.finalize_calls += 1
        return ("stream", 5.0)


def _read_logged_cmds(cmd_log: Path) -> list[str]:
    if not cmd_log.is_file():
        return []
    return [json.loads(line)["cmd"] for line in cmd_log.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_build_detached_finalize_fn_preserves_apple_speech_stream_and_detaches_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cmd_log = tmp_path / "cmds_detach.jsonl"
    helper = _write_recording_helper(tmp_path, name="helper_detach.py", cmd_log=cmd_log)
    fb = _FallbackSpy()
    tr = AppleSpeechTranscriber(binary_path=helper, fallback=fb)
    try:
        assert AppleSpeechTranscriber.prefer_stream_finalize is True
        assert tr._finalize_timeout_s == pytest.approx(1.1)

        stop_calls = 0
        transcribe_calls = 0

        def _fail_stop() -> None:
            nonlocal stop_calls
            stop_calls += 1

        def _fail_transcribe(_samples: np.ndarray) -> tuple[str, float]:
            nonlocal transcribe_calls
            transcribe_calls += 1
            return ("should not run", 999.0)

        monkeypatch.setattr(tr, "stop", _fail_stop)
        monkeypatch.setattr(tr, "transcribe_samples", _fail_transcribe)

        chunks = [_speech_wave(0.15), _speech_wave(0.15)]
        fn = build_detached_finalize_fn(tr, chunks)

        assert fn == tr.finalize_stream
        assert stop_calls == 0
        assert transcribe_calls == 0
    finally:
        tr.close()

    batch = _BatchOnlyTranscriber()
    batch_chunks = [_speech_wave(0.1), _speech_wave(0.1)]
    batch_fn = build_detached_finalize_fn(batch, batch_chunks)
    assert batch.stop_calls == 1
    assert batch.transcribe_calls == 0
    text, ms = batch_fn()
    assert text == f"batch:{sum(c.size for c in batch_chunks)}"
    assert ms == pytest.approx(15.0)
    assert batch.transcribe_calls == 1
    assert batch.finalize_calls == 0


def test_apple_speech_finalize_stream_uses_live_session_without_restart_or_fallback(
    tmp_path: Path,
) -> None:
    cmd_log = tmp_path / "cmds_live.jsonl"
    helper = _write_recording_helper(
        tmp_path,
        name="helper_live.py",
        cmd_log=cmd_log,
        partial="go back to youtube",
        final="go back to youtube please",
    )
    fb = _FallbackSpy()
    tr = AppleSpeechTranscriber(binary_path=helper, fallback=fb)
    worker_results: list[UtteranceResult] = []
    worker = SttFinalizerWorker(on_utterance=worker_results.append)
    try:
        assert tr.ensure_started() is True
        chunk = _speech_wave(0.25)
        tr.add_audio(chunk, 16000)

        deadline = time.monotonic() + 1.0
        while not tr.get_partial_text() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert tr.get_partial_text() == "go back to youtube"

        worker.start()
        finalize_fn = build_detached_finalize_fn(tr, [chunk])
        assert worker.submit(finalize_fn) is True
        assert worker.drain(timeout_s=2.0) is True

        assert len(worker_results) == 1
        assert worker_results[0].text == "go back to youtube please"
        assert fb.calls == 0
        assert "ok apple_speech " in tr.last_debug

        cmds = _read_logged_cmds(cmd_log)
        assert cmds.count("start") == 1, f"Expected single warm stream start, got {cmds}"
        assert "cancel" not in cmds
        assert cmds[-1] == "finalize"

        # Subsequent utterance must start a fresh session cleanly after _reset_stream().
        tr.add_audio(_speech_wave(0.25), 16000)
        text2, _ms2 = tr.finalize_stream()
        assert text2 == "go back to youtube please"
        assert fb.calls == 0
        cmds_after = _read_logged_cmds(cmd_log)
        assert cmds_after.count("start") == 2
    finally:
        worker.stop()
        tr.close()


def test_apple_speech_finalize_returns_saved_partial_on_timeout_or_empty_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Helper hangs on finalize -> times out quickly, returns saved_partial with zero fallback.
    cmd_log = tmp_path / "cmds_timeout.jsonl"
    helper_hang = _write_recording_helper(
        tmp_path,
        name="helper_hang.py",
        cmd_log=cmd_log,
        partial="Can you go back to YouTube",
        hang_on_finalize=True,
    )
    fb_timeout = _FallbackSpy("should never run whisper")
    tr_timeout = AppleSpeechTranscriber(
        binary_path=helper_hang,
        fallback=fb_timeout,
        finalize_timeout_s=0.15,
    )
    try:
        tr_timeout.add_audio(_speech_wave(0.25), 16000)
        deadline = time.monotonic() + 1.0
        while not tr_timeout.get_partial_text() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert tr_timeout.get_partial_text() == "Can you go back to YouTube"

        text, ms = tr_timeout.finalize_stream()
        assert text == "Can you go back to YouTube"
        assert ms >= 0.0
        assert fb_timeout.calls == 0
        assert "ok apple_speech_partial" in tr_timeout.last_debug
        assert tr_timeout.get_partial_text() == ""
    finally:
        tr_timeout.close()

    # 2. Helper returns empty final -> also uses saved_partial and caps timeout at 0.9s.
    cmd_log_empty = tmp_path / "cmds_empty_final.jsonl"
    helper_empty_final = _write_recording_helper(
        tmp_path,
        name="helper_empty_final.py",
        cmd_log=cmd_log_empty,
        partial="scroll down a little",
        final="",
    )
    fb_empty = _FallbackSpy("should never run whisper")
    tr_empty = AppleSpeechTranscriber(
        binary_path=helper_empty_final,
        fallback=fb_empty,
        finalize_timeout_s=1.5,
    )
    seen_timeouts: list[float | None] = []
    orig_req_final: Any = tr_empty._request_final

    def _spy_request_final(timeout_s: float | None = None) -> tuple[str, float, bool]:
        seen_timeouts.append(timeout_s)
        return orig_req_final(timeout_s=timeout_s)

    monkeypatch.setattr(tr_empty, "_request_final", _spy_request_final)
    try:
        tr_empty.add_audio(_speech_wave(0.25), 16000)
        deadline = time.monotonic() + 1.0
        while not tr_empty.get_partial_text() and time.monotonic() < deadline:
            time.sleep(0.01)

        text2, _ms2 = tr_empty.finalize_stream()
        assert text2 == "scroll down a little"
        assert fb_empty.calls == 0
        assert "ok apple_speech_partial" in tr_empty.last_debug
        assert seen_timeouts == [0.9]
    finally:
        tr_empty.close()


def test_apple_speech_finalize_falls_back_when_both_final_and_partial_are_empty_or_noise(
    tmp_path: Path,
) -> None:
    # 1. Both partial and final are empty (timeout) -> must run fallback.
    cmd_log_both_empty = tmp_path / "cmds_both_empty.jsonl"
    helper_none = _write_recording_helper(
        tmp_path,
        name="helper_none.py",
        cmd_log=cmd_log_both_empty,
        partial="",
        hang_on_finalize=True,
    )
    fb_none = _FallbackSpy("whisper rescued empty stream")
    tr_none = AppleSpeechTranscriber(
        binary_path=helper_none,
        fallback=fb_none,
        finalize_timeout_s=0.15,
    )
    try:
        tr_none.add_audio(_speech_wave(0.25), 16000)
        text, _ms = tr_none.finalize_stream()
        assert text == "whisper rescued empty stream"
        assert fb_none.calls == 1
        assert tr_none.last_debug.startswith("fallback:")
    finally:
        tr_none.close()

    # 2. Noise-only partial + empty final -> must NOT return noise, must fall back.
    cmd_log_noise = tmp_path / "cmds_noise_partial.jsonl"
    helper_noise = _write_recording_helper(
        tmp_path,
        name="helper_noise_partial.py",
        cmd_log=cmd_log_noise,
        partial="[BLANK_AUDIO]",
        final="",
    )
    fb_noise = _FallbackSpy("whisper rescued noise partial")
    tr_noise = AppleSpeechTranscriber(binary_path=helper_noise, fallback=fb_noise)
    try:
        tr_noise.add_audio(_speech_wave(0.25), 16000)
        deadline = time.monotonic() + 1.0
        while not tr_noise.get_partial_text() and time.monotonic() < deadline:
            time.sleep(0.01)

        text_n, _ms_n = tr_noise.finalize_stream()
        assert text_n == "whisper rescued noise partial"
        assert fb_noise.calls == 1
    finally:
        tr_noise.close()


def test_whisper_noise_regex_and_short_keyclick_transient_drop() -> None:
    from opendive_audio.speech_branch import SpeechBranch
    from opendive_audio.whisper_stt import NOISE_ONLY_RE
    from opendive_protocol.config import AudioConfig
    from opendive_protocol.events import DaemonState

    for hallucination in ("*phone rings*", "*clicking*", "♪ music ♪", "[BLANK_AUDIO]"):
        assert NOISE_ONLY_RE.match(hallucination), f"Expected noise match for {hallucination!r}"
    assert not NOISE_ONLY_RE.match("Can you open my history")

    class _SeqVad:
        def __init__(self, probs: list[float]) -> None:
            self._probs = list(probs)
        def process_chunk(self, _chunk: np.ndarray) -> float:
            return self._probs.pop(0) if self._probs else 0.0
        def reset(self) -> None:
            pass

    finalized = 0
    class _SpyTr:
        prefer_stream_finalize = True
        def set_keyterms(self, _t: Any) -> None: pass
        def start_stream(self) -> None: pass
        def add_audio(self, _a: Any, _sr: Any = None) -> None: pass
        def stop(self) -> None: pass
        def finalize_stream(self) -> tuple[str, float]:
            nonlocal finalized
            finalized += 1
            return ("should not run", 1.0)

    # 2 voiced chunks (64 ms key-click) followed by silence -> dropped silently without calling STT!
    branch = SpeechBranch(
        AudioConfig(), vad=_SeqVad([0.9, 0.9, 0.0, 0.0, 0.0]), transcriber=_SpyTr(),  # type: ignore[arg-type]
        silence_chunks_for_turn_check=2,
    )
    frame = np.zeros(160, dtype=np.float32)
    dropped = False
    for _ in range(16):  # 16 * 160 = 2560 samples = 5 VAD chunks (2 voiced + 3 silent)
        out = branch.process_frame(frame, DaemonState.ARMED)
        assert out == []
        dropped = dropped or branch.last_dropped_transient
    assert finalized == 0
    assert dropped is True
