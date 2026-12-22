"""Regression tests for macOS 26 SpeechAnalyzer metadata, PTT streaming fast-path, and mic prewarm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from opendive_audio.apple_speech_stt import AppleSpeechTranscriber, normalize_apple_speech_locale
from opendive_audio.duplex_stream import AudioDeviceInfo, DuplexAudioStream
from opendive_audio.speech_branch import SpeechBranch
from opendive_protocol.config import AudioConfig
from opendive_protocol.events import DaemonState


def test_speech_branch_force_finalize_preserves_live_streaming_session() -> None:
    class _LeadSilenceThenSpeechVad:
        def __init__(self) -> None:
            self.n = 0

        def process_chunk(self, _chunk: np.ndarray) -> float:
            self.n += 1
            return 0.05 if self.n <= 14 else 0.90  # 14 silent chunks (>10 preroll) then voiced speech

        def reset(self) -> None:
            self.n = 0

    class _StreamingSpy:
        prefer_stream_finalize = True

        def __init__(self) -> None:
            self.stop_calls = self.start_calls = self.add_calls = self.finalize_calls = 0

        def set_keyterms(self, _t: Any) -> None:
            pass

        def start_stream(self) -> None:
            self.start_calls += 1

        def add_audio(self, _a: Any, _sr: Any = None) -> None:
            self.add_calls += 1

        def stop(self) -> None:
            self.stop_calls += 1

        def finalize_stream(self) -> tuple[str, float]:
            self.finalize_calls += 1
            return ("open discord", 95.0)

    spy = _StreamingSpy()
    branch = SpeechBranch(
        AudioConfig(), vad=_LeadSilenceThenSpeechVad(), transcriber=spy, enable_noise_escape=False,  # type: ignore[arg-type]
    )
    frame = np.full(160, 0.2, dtype=np.float32)
    for _ in range(64):  # 20 VAD chunks: 14 silent + 6 voiced (ptt_raw=20 > speech=16)
        branch.process_frame(frame, DaemonState.ARMED, raw_frame_160=frame)
    assert len(branch._ptt_raw_chunks) > len(branch._speech_chunks)
    res = branch.force_finalize()
    assert res is not None and res.text == "open discord"
    assert spy.stop_calls == 0 and spy.start_calls == 0 and spy.finalize_calls == 1


def test_apple_speech_locale_en_ca_and_engine_metadata(tmp_path: Path) -> None:
    assert normalize_apple_speech_locale("en-CA") == "en-CA"
    assert normalize_apple_speech_locale("en_ca") == "en-CA"
    assert normalize_apple_speech_locale("en-GB") == "en-GB"

    script = tmp_path / "sa_ready.py"
    script.write_text(
        'import json\nprint(json.dumps({"type":"ready","authorized":True,"on_device":True,"locale":"en-CA","engine":"speech_analyzer"}), flush=True)\n',
        encoding="utf-8",
    )
    tr = AppleSpeechTranscriber(binary_path=script, language="en-CA")
    try:
        assert tr.ensure_started() is True
        assert tr.locale == "en-CA" and tr.engine == "speech_analyzer"
        assert "engine=speech_analyzer" in tr.last_debug
    finally:
        tr.close()


def test_duplex_stream_prewarm_caches_devices_and_requeries_on_reopen() -> None:
    devs = [
        AudioDeviceInfo(0, "MacBook Pro Microphone", 1, 0, 16000.0, transport="bltn"),
        AudioDeviceInfo(1, "MacBook Pro Speakers", 0, 2, 48000.0, transport="bltn"),
    ]
    queries = 0

    def _query() -> list[AudioDeviceInfo]:
        nonlocal queries
        queries += 1
        return devs

    class _DummyHandle:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    stream = DuplexAudioStream(
        device_query=_query,
        stream_factory=lambda *_a: _DummyHandle(),
        auto_watchdog_thread=False,
    )
    assert stream.prewarm_devices() == (devs[0], devs[1])
    assert queries == 1
    stream.start()
    stream.stop()
    stream.start()
    assert queries == 1, "start() must reuse prewarmed device selection without re-querying CoreAudio"
    stream.reopen()
    assert queries == 2, "reopen() must invalidate cache and re-query devices"
    stream.stop()


def test_duplex_stream_prefers_abort_over_blocking_stop() -> None:
    devs = [
        AudioDeviceInfo(0, "MacBook Pro Microphone", 1, 0, 16000.0, transport="bltn"),
        AudioDeviceInfo(1, "MacBook Pro Speakers", 0, 2, 48000.0, transport="bltn"),
    ]
    calls: list[str] = []

    class _SoundDeviceLikeHandle:
        def start(self) -> None:
            calls.append("start")

        def abort(self) -> None:
            calls.append("abort")

        def stop(self) -> None:
            calls.append("stop")

        def close(self) -> None:
            calls.append("close")

    stream = DuplexAudioStream(
        device_query=lambda: devs,
        stream_factory=lambda *_a: _SoundDeviceLikeHandle(),
        auto_watchdog_thread=False,
    )
    stream.start()
    stream.stop()
    assert calls == ["start", "abort", "close"]
