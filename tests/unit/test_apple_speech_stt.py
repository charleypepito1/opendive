"""Unit & integration tests for Apple native on-device Speech Recognition backend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from opendive_audio import AppleSpeechTranscriber, find_apple_speech_binary
from opendive_audio.apple_speech_stt import APPLE_SPEECH_BIN_ENV, normalize_apple_speech_locale
from opendive_audio.speech_branch import SpeechBranch
from opendive_audio.warm_stt import WarmWhisperServerTranscriber
from opendive_audio.whisper_stt import WhisperCppTranscriber
from opendive_daemon import audio_bootstrap
from opendive_protocol.config import AudioConfig, OpenDiveConfig
from opendive_protocol.events import DaemonState

REPO_ROOT = Path(__file__).resolve().parents[2]
INFO_PLIST = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "Info.plist"
SIDECAR_RS = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri" / "src" / "sidecar.rs"
COMPILED_HELPER = REPO_ROOT / "apps/overlay-tauri/src-tauri/target/apple-speech/opendive-apple-speech"


def _write_fake_helper(
    tmp_path: Path, *, name: str = "fake_apple_speech.py", authorized: bool = True,
    on_device: bool = True, partial: str = "open youtube", final: str = "open youtube please",
    crash_on_audio: bool = False,
) -> Path:
    script = tmp_path / name
    script.write_text(
        f"""import json, sys
print(json.dumps({{"type":"ready","authorized":{authorized!r},"on_device":{on_device!r},"locale":"en-US"}}), flush=True)
locale = "en-US"
for raw in sys.stdin:
    if not (raw := raw.strip()): continue
    msg = json.loads(raw)
    cmd = msg.get("cmd")
    if cmd == "start": locale = msg.get("locale", "en-US")
    elif cmd == "audio":
        if {crash_on_audio!r}: sys.exit(2)
        if {partial!r}: print(json.dumps({{"type":"partial","text":{partial!r}}}), flush=True)
    elif cmd == "finalize":
        txt = {final!r}.replace("{{locale}}", locale)
        print(json.dumps({{"type":"final","id":msg.get("id",""),"text":txt,"latency_ms":18.4}}), flush=True)
""",
        encoding="utf-8",
    )
    return script


class _FallbackStub:
    def __init__(self, text: str = "whisper fallback text") -> None:
        self.text, self.calls, self.closed, self.last_debug = text, 0, False, "ok stub_whisper"

    def transcribe_samples(self, samples: np.ndarray) -> tuple[str, float]:
        _ = samples
        self.calls += 1
        return (self.text, 42.0)

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _speech_wave(seconds: float = 0.35, sample_rate: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(seconds * sample_rate), dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_locale_mapping_and_binary_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert normalize_apple_speech_locale("fr") == "fr-CA"
    assert normalize_apple_speech_locale("fr-ca") == "fr-CA"
    assert normalize_apple_speech_locale("fr_CA") == "fr-CA"
    assert normalize_apple_speech_locale("en") == "en-US"
    assert normalize_apple_speech_locale("auto") == "en-US"
    assert normalize_apple_speech_locale("") == "en-US"

    fake_bin = tmp_path / "opendive-apple-speech"
    fake_bin.write_bytes(b"bin")
    assert find_apple_speech_binary(override=fake_bin) == fake_bin
    monkeypatch.setenv(APPLE_SPEECH_BIN_ENV, str(fake_bin))
    assert find_apple_speech_binary() == fake_bin


def test_streaming_partials_keep_warm_and_speech_branch(tmp_path: Path) -> None:
    helper = _write_fake_helper(tmp_path, partial="scroll down", final="scroll down {locale}")
    fb = _FallbackStub()
    tr = AppleSpeechTranscriber(binary_path=helper, language="fr-ca", fallback=fb)
    try:
        assert tr.locale == "fr-CA" and tr.ensure_started() is True
        assert tr.authorized is True and tr.on_device is True and tr._proc is not None
        first_pid = tr._proc.pid

        tr.start_stream()
        tr.add_audio(_speech_wave(0.25), 16000)
        deadline = time.monotonic() + 1.0
        while not tr.get_partial_text() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert tr.get_partial_text() == "scroll down"

        text, ms = tr.finalize_stream()
        assert text == "scroll down fr-CA" and ms >= 0.0 and fb.calls == 0

        text2, _ = tr.transcribe_samples(_speech_wave(0.25))
        assert text2 == "scroll down fr-CA" and tr._proc is not None and tr._proc.pid == first_pid

        partials: list[str] = []
        branch = SpeechBranch(
            AudioConfig(), transcriber=tr, partial_interval_chunks=1,
            enable_noise_escape=False, on_partial=lambda txt, _ms: partials.append(txt),
        )
        frame = (np.sin(np.linspace(0, 8, 160)) * 8000).astype(np.int16)
        for _ in range(8):
            branch.process_frame(frame, DaemonState.ARMED, raw_frame_160=frame)
            time.sleep(0.01)
        assert "scroll down" in partials
        branch.reset()
    finally:
        tr.close()
    assert fb.closed is True


def test_silence_noise_filtering_and_fallback_paths(tmp_path: Path) -> None:
    noise_helper = _write_fake_helper(tmp_path, name="noise.py", partial="", final="[BLANK_AUDIO]")
    fb_noise = _FallbackStub("should not run")
    tr_noise = AppleSpeechTranscriber(binary_path=noise_helper, fallback=fb_noise)
    try:
        txt_sil, _ = tr_noise.transcribe_samples(np.zeros(4000, dtype=np.float32))
        assert txt_sil == "" and "digital_silence_mic_permission" in tr_noise.last_debug and fb_noise.calls == 0
        txt_n, _ = tr_noise.transcribe_samples(_speech_wave(0.25))
        assert txt_n == "" and "noise_filtered" in tr_noise.last_debug and fb_noise.calls == 0
    finally:
        tr_noise.close()

    unauth_fb = _FallbackStub("fallback from unauthorized")
    tr_unauth = AppleSpeechTranscriber(binary_path=_write_fake_helper(tmp_path, name="u.py", authorized=False), fallback=unauth_fb)
    try:
        tr_unauth.add_audio(_speech_wave(0.25), 16000)
        assert tr_unauth.finalize_stream()[0] == "fallback from unauthorized" and unauth_fb.calls == 1
    finally:
        tr_unauth.close()

    crash_fb = _FallbackStub("fallback after crash")
    tr_crash = AppleSpeechTranscriber(
        binary_path=_write_fake_helper(tmp_path, name="c.py", crash_on_audio=True), fallback=crash_fb, finalize_timeout_s=0.6
    )
    try:
        tr_crash.start_stream()
        tr_crash.add_audio(_speech_wave(0.25), 16000)
        assert tr_crash.finalize_stream()[0] == "fallback after crash" and crash_fb.calls == 1
    finally:
        tr_crash.close()

    empty_fb = _FallbackStub("fallback on empty")
    tr_empty = AppleSpeechTranscriber(binary_path=_write_fake_helper(tmp_path, name="e.py", partial="", final=""), fallback=empty_fb)
    try:
        assert tr_empty.transcribe_samples(_speech_wave(0.25))[0] == "fallback on empty" and empty_fb.calls == 1
    finally:
        tr_empty.close()


def test_audio_bootstrap_macos_apple_speech_priority_and_cross_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    moonshine_dir = cache_dir / "models" / "moonshine" / "small-streaming-en"
    moonshine_dir.mkdir(parents=True)
    (moonshine_dir / "encoder.ort").write_bytes(b"ort")
    srv, cli, model = tmp_path / "whisper-server", tmp_path / "whisper-cli", tmp_path / "ggml-large-v3-turbo-q5_0.bin"
    for p in (srv, cli, model):
        p.write_bytes(b"stub")

    auth_helper = _write_fake_helper(tmp_path, name="boot_auth.py", authorized=True)
    unauth_helper = _write_fake_helper(tmp_path, name="boot_unauth.py", authorized=False)

    class _FakeMoonshine:
        def __init__(self, model_dir: Path, *, audio_cfg: Any = None) -> None: _ = (model_dir, audio_cfg)
        def set_keyterms(self, terms: Any) -> None: _ = terms
        def add_audio(self, chunk: Any, sample_rate: int | None = None) -> None: _ = (chunk, sample_rate)
        def finalize_stream(self) -> tuple[str, float]: return ("", 0.0)
        def stop(self) -> None: pass
        def close(self) -> None: pass

    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(audio_bootstrap, "MoonshineTranscriberWrapper", _FakeMoonshine)
    monkeypatch.setattr(audio_bootstrap, "default_moonshine_model_dir", lambda _a: moonshine_dir)
    monkeypatch.setattr(audio_bootstrap, "default_silero_vad_path", lambda: tmp_path / "no_vad.onnx")
    monkeypatch.setattr(audio_bootstrap, "default_smart_turn_path", lambda: tmp_path / "no_turn.onnx")
    monkeypatch.setattr(audio_bootstrap, "find_whisper_server_binary", lambda: srv)
    monkeypatch.setattr(audio_bootstrap, "find_whisper_cli_and_model", lambda: (cli, model))
    monkeypatch.setattr(WarmWhisperServerTranscriber, "ensure_started", lambda self, wait_s=8.0: True)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(audio_bootstrap, "find_apple_speech_binary", lambda: auth_helper)
    for eng in ("auto", "hybrid"):
        _, branch = audio_bootstrap.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine=eng)))
        assert branch is not None and isinstance(branch.transcriber, AppleSpeechTranscriber)
        assert isinstance(branch.transcriber.fallback, WarmWhisperServerTranscriber)
        branch.transcriber.close()

    _, br_ws = audio_bootstrap.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine="whisper_server")))
    assert br_ws is not None and isinstance(br_ws.transcriber, WarmWhisperServerTranscriber)
    br_ws.transcriber.close()

    _, br_cli = audio_bootstrap.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine="whisper_cpp")))
    assert br_cli is not None and isinstance(br_cli.transcriber, WhisperCppTranscriber)
    _, br_m = audio_bootstrap.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine="moonshine")))
    assert br_m is not None and isinstance(br_m.transcriber, _FakeMoonshine)

    monkeypatch.setattr(audio_bootstrap, "find_apple_speech_binary", lambda: unauth_helper)
    _, br_unauth = audio_bootstrap.build_local_audio_components(OpenDiveConfig())
    assert br_unauth is not None and isinstance(br_unauth.transcriber, WarmWhisperServerTranscriber)
    br_unauth.transcriber.close()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(audio_bootstrap, "find_apple_speech_binary", lambda: auth_helper)
    _, br_win = audio_bootstrap.build_local_audio_components(OpenDiveConfig())
    assert br_win is not None and isinstance(br_win.transcriber, WarmWhisperServerTranscriber)
    br_win.transcriber.close()


def test_info_plist_sidecar_and_compiled_macos_helper_smoke() -> None:
    plist = INFO_PLIST.read_text(encoding="utf-8")
    assert "NSSpeechRecognitionUsageDescription" in plist
    assert "Apple on-device Speech Recognition" in plist
    sidecar = SIDECAR_RS.read_text(encoding="utf-8")
    assert "OPENDIVE_APPLE_SPEECH_BIN" in sidecar and "resolve_apple_speech_bin" in sidecar
    if sys.platform == "darwin" and COMPILED_HELPER.is_file():
        proc = subprocess.Popen(
            [str(COMPILED_HELPER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "OPENDIVE_APPLE_SPEECH_NO_PROMPT": "1"},
        )
        assert proc.stdin is not None and proc.stdout is not None
        ready = json.loads(proc.stdout.readline())
        assert ready["type"] == "ready" and isinstance(ready["authorized"], bool) and isinstance(ready["on_device"], bool)
        proc.stdin.close()
        assert proc.wait(timeout=1.0) == 0
