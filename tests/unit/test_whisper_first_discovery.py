"""Tests for Whisper-first auto-discovery, audio bootstrap priority, and friendly doctor dashboard."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from opendive_audio import warm_stt, whisper_stt
from opendive_audio.warm_stt import (
    HybridStreamingTranscriber,
    WarmWhisperServerTranscriber,
    find_whisper_server_binary,
)
from opendive_audio.whisper_stt import (
    MIN_WHISPER_MODEL_BYTES,
    WhisperCppTranscriber,
    _search_dirs,
    detect_whisper_installation,
    find_whisper_cli_and_model,
)
from opendive_daemon import audio_bootstrap
from opendive_daemon.doctor import (
    build_doctor_dashboard,
    describe_whisper_voice_status,
    format_doctor_dashboard,
    run_doctor,
)
from opendive_protocol.config import AudioConfig, OpenDiveConfig


def test_search_dirs_covers_homebrew_switchboard_and_cache_per_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_cache = tmp_path / "cache"
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(fake_cache))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))

    # macOS (.app bundle without PATH still finds Homebrew & Switchboard)
    monkeypatch.setattr(sys, "platform", "darwin")
    mac_dirs = _search_dirs()
    assert fake_cache / "models" / "whisper" in mac_dirs
    assert fake_home / "Library" / "Application Support" / "Switchboard" / "voice" in mac_dirs
    assert fake_home / ".cache" / "whisper" in mac_dirs
    assert fake_home / ".cache" / "whisper.cpp" in mac_dirs
    assert fake_home / ".local" / "share" / "whisper" in mac_dirs
    assert Path("/opt/homebrew/share/whisper.cpp") in mac_dirs
    assert Path("/opt/homebrew/share/whisper-cpp") not in mac_dirs
    assert Path("/usr/local/share/whisper.cpp") in mac_dirs
    assert Path("/opt/homebrew/bin") in mac_dirs
    assert Path("/usr/local/bin") in mac_dirs

    # Windows
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    win_dirs = _search_dirs()
    assert tmp_path / "LocalAppData" / "Switchboard" / "voice" in win_dirs
    assert tmp_path / "LocalAppData" / "whisper.cpp" in win_dirs
    assert fake_home / ".cache" / "whisper" in win_dirs
    assert fake_home / ".cache" / "whisper.cpp" in win_dirs

    # Linux
    monkeypatch.setattr(sys, "platform", "linux")
    lin_dirs = _search_dirs()
    assert fake_home / ".cache" / "whisper" in lin_dirs
    assert fake_home / ".local" / "share" / "whisper" in lin_dirs
    assert Path("/usr/local/bin") in lin_dirs
    assert Path("/usr/bin") in lin_dirs


def test_discovery_ignores_for_tests_and_tiny_fixtures_but_picks_real_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brew_share = tmp_path / "homebrew_share"
    brew_bin = tmp_path / "homebrew_bin"
    brew_share.mkdir()
    brew_bin.mkdir()

    # Homebrew-style tiny 575 KB test fixtures must NEVER be selected as real models.
    (brew_share / "for-tests-ggml-tiny.bin").write_bytes(b"x" * 588_800)
    (brew_share / "ggml-for-tests-tiny.bin").write_bytes(b"x" * 588_800)
    (brew_share / "ggml-tiny.bin").write_bytes(b"x" * 588_800)

    srv = brew_bin / ("whisper-server.exe" if sys.platform == "win32" else "whisper-server")
    cli = brew_bin / ("whisper-cli.exe" if sys.platform == "win32" else "whisper-cli")
    srv.write_bytes(b"bin")
    cli.write_bytes(b"bin")

    monkeypatch.setattr(whisper_stt, "_search_dirs", lambda: [brew_share, brew_bin])
    monkeypatch.setattr(shutil, "which", lambda _name: None)  # Simulate empty .app bundle PATH

    # Binary found even with empty PATH, but fixture models are rejected!
    assert find_whisper_server_binary() == srv
    found_cli, found_model = find_whisper_cli_and_model()
    assert found_cli == cli
    assert found_model is None

    info_missing_model = detect_whisper_installation()
    assert info_missing_model == {
        "server_binary": srv,
        "cli_binary": cli,
        "model_path": None,
        "model_name": None,
        "has_binary": True,
        "has_model": False,
        "ready": False,
    }

    # min_model_bytes=0 allows small synthetic non-test ggml-*.bin, still skips for-tests-*!
    _, small_ok = find_whisper_cli_and_model(min_model_bytes=0)
    assert small_ok == brew_share / "ggml-tiny.bin"

    # Real >= 5 MiB ggml-tiny.bin IS accepted under default min_model_bytes.
    real_tiny = brew_share / "ggml-tiny.bin"
    with real_tiny.open("wb") as fh:
        fh.truncate(MIN_WHISPER_MODEL_BYTES + 1024)
    _, found_real = find_whisper_cli_and_model()
    assert found_real == real_tiny

    # Preferred large-v3-turbo in another search dir wins over ggml-tiny.bin.
    switchboard = tmp_path / "switchboard"
    switchboard.mkdir()
    turbo = switchboard / "ggml-large-v3-turbo-q5_0.bin"
    turbo.write_bytes(b"turbo")
    monkeypatch.setattr(whisper_stt, "_search_dirs", lambda: [brew_share, switchboard, brew_bin])

    info_ready = detect_whisper_installation()
    assert info_ready["server_binary"] == srv
    assert info_ready["model_path"] == turbo
    assert info_ready["model_name"] == "ggml-large-v3-turbo-q5_0.bin"
    assert info_ready["ready"] is True

    # WarmWhisperServerTranscriber auto-discovers bilingual model and defaults language="auto".
    warm = WarmWhisperServerTranscriber()
    assert warm.server_binary == srv
    assert warm.model_path == turbo
    assert warm.language == "auto"
    warm.close()


def test_audio_bootstrap_prefers_whisper_first_over_moonshine_in_auto_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    moonshine_dir = cache_dir / "models" / "moonshine" / "small-streaming-en"
    moonshine_dir.mkdir(parents=True)
    (moonshine_dir / "encoder.ort").write_bytes(b"ort")

    srv = tmp_path / "whisper-server"
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "ggml-large-v3-turbo-q5_0.bin"
    srv.write_bytes(b"srv")
    cli.write_bytes(b"cli")
    model.write_bytes(b"turbo")

    class _FakeMoonshine:
        init_count = 0

        def __init__(self, model_dir: Path, *, audio_cfg: Any = None) -> None:
            _FakeMoonshine.init_count += 1
            self.model_dir, self.audio_cfg = model_dir, audio_cfg

        def set_keyterms(self, terms: Any) -> None: _ = terms
        def add_audio(self, chunk: Any, sample_rate: int | None = None) -> None: _ = (chunk, sample_rate)
        def get_partial_text(self) -> str: return ""
        def finalize_stream(self) -> tuple[str, float]: return ("", 0.0)
        def stop(self) -> None: pass
        def close(self) -> None: pass

    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(audio_bootstrap, "find_apple_speech_binary", lambda: None)
    monkeypatch.setattr(audio_bootstrap, "MoonshineTranscriberWrapper", _FakeMoonshine)
    monkeypatch.setattr(audio_bootstrap, "default_moonshine_model_dir", lambda _arch: moonshine_dir)
    monkeypatch.setattr(audio_bootstrap, "default_silero_vad_path", lambda: tmp_path / "missing_vad.onnx")
    monkeypatch.setattr(audio_bootstrap, "default_smart_turn_path", lambda: tmp_path / "missing_turn.onnx")

    started_calls: list[float] = []
    monkeypatch.setattr(
        WarmWhisperServerTranscriber,
        "ensure_started",
        lambda self, wait_s=8.0: (started_calls.append(wait_s) or True),
    )

    # 1. stt_engine="auto" with whisper-server + model + Moonshine -> picks WarmWhisperServer directly!
    monkeypatch.setattr(audio_bootstrap, "find_whisper_server_binary", lambda: srv)
    monkeypatch.setattr(audio_bootstrap, "find_whisper_cli_and_model", lambda: (cli, model))
    _, branch_auto = audio_bootstrap.build_local_audio_components(OpenDiveConfig())
    assert branch_auto is not None
    assert isinstance(branch_auto.transcriber, WarmWhisperServerTranscriber)
    assert branch_auto.transcriber.language == "auto"
    assert started_calls == [4.0]
    assert _FakeMoonshine.init_count == 0
    branch_auto.transcriber.close()

    # 2. stt_engine="auto" without whisper-server, with whisper-cli + model -> picks WhisperCppTranscriber!
    monkeypatch.setattr(audio_bootstrap, "find_whisper_server_binary", lambda: None)
    _, branch_cli = audio_bootstrap.build_local_audio_components(OpenDiveConfig())
    assert branch_cli is not None
    assert isinstance(branch_cli.transcriber, WhisperCppTranscriber)
    assert branch_cli.transcriber.language == "auto"
    assert _FakeMoonshine.init_count == 0

    # 3. stt_engine="auto" with no Whisper -> falls back to Moonshine!
    monkeypatch.setattr(audio_bootstrap, "find_whisper_cli_and_model", lambda: (None, None))
    _, branch_fallback = audio_bootstrap.build_local_audio_components(OpenDiveConfig())
    assert branch_fallback is not None
    assert isinstance(branch_fallback.transcriber, _FakeMoonshine)

    # 4. Explicit stt_engine="hybrid" pairs Moonshine live captions + WarmWhisperServer finalizer!
    monkeypatch.setattr(audio_bootstrap, "find_whisper_server_binary", lambda: srv)
    monkeypatch.setattr(audio_bootstrap, "find_whisper_cli_and_model", lambda: (cli, model))
    hybrid_cfg = OpenDiveConfig(audio=AudioConfig(stt_engine="hybrid"))
    _, branch_hybrid = audio_bootstrap.build_local_audio_components(hybrid_cfg)
    assert branch_hybrid is not None
    assert isinstance(branch_hybrid.transcriber, HybridStreamingTranscriber)
    assert isinstance(branch_hybrid.transcriber.streamer, _FakeMoonshine)
    assert isinstance(branch_hybrid.transcriber.finalizer, WarmWhisperServerTranscriber)
    branch_hybrid.transcriber.close()

    # 5. Explicit stt_engine="moonshine" and "whisper_cpp" honored cleanly.
    _, branch_m = audio_bootstrap.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine="moonshine")))
    assert branch_m is not None and isinstance(branch_m.transcriber, _FakeMoonshine)
    _, branch_c = audio_bootstrap.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine="whisper_cpp")))
    assert branch_c is not None and isinstance(branch_c.transcriber, WhisperCppTranscriber)


def test_doctor_dashboard_voice_states_and_recommended_pc_summary(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "yamnet_wave15600.onnx").write_bytes(b"stub")
    cfg = OpenDiveConfig()
    report = run_doctor(
        cfg,
        probe_overrides={
            "platform": "darwin",
            "arch": "arm64",
            "python_version": "3.12.8",
            "total_ram_gb": 16.0,
            "installed_packages": [("pydantic", "2.10.0", "MIT")],
            "tcc": {"accessibility": True, "screen_recording": True, "input_monitoring": True},
            "audio_devices": [{"name": "Built-in Mic", "max_input_channels": 1, "transport": "bltn", "is_default_input": True}],
            "models_dir": models_dir,
            "binaries": {"ocu": "/usr/local/bin/ocu", "npx": "/usr/local/bin/npx", "node": "/usr/local/bin/node", "llama-server": "/usr/local/bin/llama-server", "ollama": None},
            "local_llm_reachable": {"llama-server": True, "ollama": False},
        },
    )

    from opendive_daemon.stt_hardware import MODEL_LARGE_V3_TURBO, MODEL_SMALL_Q5

    # Case 1: whisper-server + model ready (on high-RAM/CUDA host recommending large-v3-turbo)
    ready_info: dict[str, Any] = {
        "server_binary": Path("/opt/homebrew/bin/whisper-server"),
        "cli_binary": Path("/opt/homebrew/bin/whisper-cli"),
        "model_path": tmp_path / "ggml-large-v3-turbo-q5_0.bin",
        "model_name": "ggml-large-v3-turbo-q5_0.bin",
        "has_binary": True,
        "has_model": True,
        "ready": True,
    }
    v_ready = describe_whisper_voice_status(ready_info, recommended_model=MODEL_LARGE_V3_TURBO)
    assert v_ready["ok"] is True
    assert "Whisper ggml-large-v3-turbo-q5_0.bin (resident whisper-server - already ready on your PC!)" in v_ready["summary"]

    # Case 2: whisper-server found, model missing (16 GB arm64 Mac -> recommends small-q5_1)
    bin_only_info: dict[str, Any] = {
        "server_binary": Path("/opt/homebrew/bin/whisper-server"),
        "cli_binary": None,
        "model_path": None,
        "model_name": None,
        "has_binary": True,
        "has_model": False,
        "ready": False,
    }
    v_bin = describe_whisper_voice_status(bin_only_info, recommended_model=MODEL_SMALL_Q5)
    assert v_bin["ok"] is False
    expected_bin = str(Path("/opt/homebrew/bin/whisper-server"))
    assert f"Found whisper-server on your PC ({expected_bin}), just needs ggml-small-q5_1.bin (~190 MB" in v_bin["summary"]
    assert v_bin["fix"] == "Run: uv run opendive doctor --fix"

    # Case 3: neither found
    none_info: dict[str, Any] = {
        "server_binary": None, "cli_binary": None, "model_path": None, "model_name": None,
        "has_binary": False, "has_model": False, "ready": False,
    }
    v_none = describe_whisper_voice_status(none_info, recommended_model=MODEL_SMALL_Q5)
    assert v_none["ok"] is False
    assert "Whisper small-q5_1 (Bilingual EN/FR) not installed yet" in v_none["summary"]
    assert v_none["fix"] == "Run: uv run opendive doctor --fix"

    # Full dashboard renders Local-First · Zero Quota recommendation ahead of optional cloud fallback
    dash_text = format_doctor_dashboard(
        cfg,
        report,
        env={"OPENAI_API_KEY": "sk-fake-test"},
        probe_local=False,
        whisper_info=bin_only_info,
    )
    assert f"[WARN] Found whisper-server on your PC ({expected_bin})" in dash_text
    assert "Fix: Run: uv run opendive doctor --fix" in dash_text
    assert "Recommended for Your PC (Local-First · Zero Quota)" in dash_text
    assert "Local First: Whisper small-q5_1 (Bilingual EN/FR)" in dash_text
    assert "Local llama-server (100% Free · Zero Quota)" in dash_text
    assert "$0 extra" not in dash_text.lower()
    assert "Already ready" in dash_text
    assert "1-click setup" in dash_text

    snap = build_doctor_dashboard(
        cfg, report, env={"OPENAI_API_KEY": "sk-fake-test"}, probe_local=False, whisper_info=ready_info
    )
    assert snap["voice_stt"]["ok"] is True
    assert "Local AI" in snap["recommended"]["already_ready"]
    assert "Voice (STT)" in snap["recommended"]["already_ready"]
    assert "Vision Brain" in snap["recommended"]["already_ready"]
    assert warm_stt.find_whisper_server_binary is not None
