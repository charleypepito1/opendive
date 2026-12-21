"""Unit tests for hardware-aware local Whisper STT model recommendation, Doctor warning, and installer."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from opendive_daemon import audio_bootstrap as ab
from opendive_daemon.doctor import build_doctor_dashboard, describe_whisper_voice_status, run_doctor
from opendive_daemon.gpu_runtime import probe_gpu_runtime
from opendive_daemon.stt_hardware import (
    MODEL_BASE_Q5,
    MODEL_LARGE_V3_TURBO,
    MODEL_SMALL_Q5,
    is_model_oversized_for_hardware,
    preferred_whisper_model_order,
    recommend_whisper_model,
)
from opendive_daemon.whisper_installer import install_whisper_cpp, probe_whisper_installation
from opendive_protocol.config import AudioConfig, OpenDiveConfig


def test_recommend_whisper_model_matches_each_hardware_tier() -> None:
    # 8 GB Apple M1 Mac -> compact fast bilingual base-q5_1 (60 MB, ~180-320 ms)
    m1_8gb = recommend_whisper_model(total_ram_gb=8.0, platform="darwin", machine="arm64")
    assert m1_8gb == MODEL_BASE_Q5
    assert is_model_oversized_for_hardware("ggml-large-v3-turbo-q5_0.bin", m1_8gb) is True
    assert is_model_oversized_for_hardware("ggml-base-q5_1.bin", m1_8gb) is False

    # 16 GB Apple Silicon -> balanced small-q5_1 (190 MB)
    m3_16gb = recommend_whisper_model(total_ram_gb=16.0, platform="darwin", machine="arm64")
    assert m3_16gb == MODEL_SMALL_Q5
    assert is_model_oversized_for_hardware("ggml-small-q5_1.bin", m3_16gb) is False
    assert is_model_oversized_for_hardware("ggml-large-v3-turbo-q5_0.bin", m3_16gb) is False

    # 24 GB Apple Silicon -> full large-v3-turbo-q5_0 (574 MB)
    m4_24gb = recommend_whisper_model(total_ram_gb=24.0, platform="darwin", machine="arm64")
    assert m4_24gb == MODEL_LARGE_V3_TURBO

    # Windows RTX CUDA GPU (>= 4 GB VRAM) -> full large-v3-turbo-q5_0 (574 MB)
    rtx_plan = probe_gpu_runtime(
        nvidia_smi_output="560.81, 7.5, NVIDIA GeForce RTX 2060, 6144\n",
        vulkan_available=True,
        platform="win32",
    )
    win_rtx = recommend_whisper_model(total_ram_gb=16.0, gpu_plan=rtx_plan, platform="win32", machine="AMD64")
    assert win_rtx == MODEL_LARGE_V3_TURBO

    # Windows CPU-only 8 GB -> compact base-q5_1 (60 MB)
    cpu_plan = probe_gpu_runtime(nvidia_smi_output="", vulkan_available=False, platform="win32")
    win_cpu = recommend_whisper_model(total_ram_gb=8.0, gpu_plan=cpu_plan, platform="win32", machine="AMD64")
    assert win_cpu == MODEL_BASE_Q5


def test_doctor_flags_oversized_large_turbo_on_8gb_mac_and_fix_installs_base_q5(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    wdir = cache_root / "models" / "whisper"
    wdir.mkdir(parents=True)
    srv = wdir / "whisper-server"
    srv.write_text("#!/bin/sh\n", encoding="utf-8")
    turbo = wdir / "ggml-large-v3-turbo-q5_0.bin"
    turbo.write_bytes(b"oversized-turbo")

    # 1. Doctor warns on 8 GB arm64 Mac when only large-v3-turbo is installed.
    cfg = OpenDiveConfig()
    report_8gb = run_doctor(
        cfg,
        probe_overrides={
            "platform": "darwin",
            "arch": "arm64",
            "python_version": "3.12.8",
            "total_ram_gb": 8.0,
            "installed_packages": [("pydantic", "2.10.0", "MIT")],
            "tcc": {"accessibility": True, "screen_recording": True, "input_monitoring": True},
            "audio_devices": [{"name": "MacBook Pro Mic", "max_input_channels": 1, "transport": "bltn", "is_default_input": True}],
            "models_dir": cache_root / "models",
            "binaries": {"ocu": "/usr/local/bin/ocu", "npx": "/usr/local/bin/npx", "node": "/usr/local/bin/node"},
            "local_llm_reachable": {"llama-server": False, "ollama": False},
        },
    )
    snap = build_doctor_dashboard(
        cfg,
        report_8gb,
        env={},
        probe_local=False,
        whisper_info={"server_binary": srv, "cli_binary": None, "model_path": turbo, "model_name": turbo.name},
    )
    assert snap["voice_stt"]["ok"] is False
    assert "too slow" in snap["voice_stt"]["summary"].lower()
    assert "ggml-base-q5_1.bin" in snap["voice_stt"]["summary"]
    assert snap["voice_stt"]["fix"] == "Run: uv run opendive doctor --fix"

    # 2. probe_whisper_installation flags needs_model_optimize=True and 60 MB download.
    probe_before = probe_whisper_installation(
        cache_dir=cache_root, check_system=False, recommended_model=MODEL_BASE_Q5
    )
    assert probe_before["ready"] is False
    assert probe_before["needs_model_optimize"] is True
    assert probe_before["download_mb"] == MODEL_BASE_Q5.size_mb

    # 3. install_whisper_cpp (doctor --fix) downloads ggml-base-q5_1.bin while reusing whisper-server.
    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, content=b"fast-base-q5-weights", request=req)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = install_whisper_cpp(
            cache_dir=cache_root,
            check_system=False,
            client=client,
            log=lambda _: None,
            recommended_model=MODEL_BASE_Q5,
        )

    assert res["ok"] is True and res["binary_reused"] is True and res["model_reused"] is False
    assert Path(res["model"]).name == MODEL_BASE_Q5.filename
    assert seen_urls == [MODEL_BASE_Q5.url]

    # 4. Once base-q5_1 is installed alongside large-v3-turbo, probe & doctor are green with zero download.
    probe_after = probe_whisper_installation(
        cache_dir=cache_root, check_system=False, recommended_model=MODEL_BASE_Q5
    )
    assert probe_after["ready"] is True
    assert probe_after["model_name"] == MODEL_BASE_Q5.filename
    assert probe_after["download_mb"] == 0

    voice_ok = describe_whisper_voice_status(
        {"server_binary": srv, "cli_binary": None, "model_path": wdir / MODEL_BASE_Q5.filename, "model_name": MODEL_BASE_Q5.filename},
        recommended_model=MODEL_BASE_Q5,
    )
    assert voice_ok["ok"] is True


def test_audio_bootstrap_prefers_base_q5_over_large_turbo_on_8gb_mac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_root = tmp_path / "cache" / "models"
    wdir = models_root / "whisper"
    wdir.mkdir(parents=True)
    srv = wdir / "whisper-server"
    srv.write_text("#!/bin/sh\n", encoding="utf-8")
    turbo = wdir / "ggml-large-v3-turbo-q5_0.bin"
    turbo.write_bytes(b"turbo")
    base_q5 = wdir / "ggml-base-q5_1.bin"
    base_q5.write_bytes(b"base-q5")

    assert preferred_whisper_model_order(MODEL_BASE_Q5)[0] == "ggml-base-q5_1.bin"
    monkeypatch.setattr(ab.sys, "platform", "darwin")
    monkeypatch.setattr(ab, "cache_models_root", lambda: models_root)
    monkeypatch.setattr(ab, "default_silero_vad_path", lambda: tmp_path / "missing_vad.onnx")
    monkeypatch.setattr(ab, "default_smart_turn_path", lambda: tmp_path / "missing_turn.onnx")
    monkeypatch.setattr(ab, "find_whisper_server_binary", lambda: srv)
    monkeypatch.setattr(ab, "find_whisper_cli_and_model", lambda: (None, turbo))
    monkeypatch.setattr(ab, "recommend_whisper_model", lambda **_: MODEL_BASE_Q5)
    monkeypatch.setattr(ab.WarmWhisperServerTranscriber, "ensure_started", lambda self, wait_s=4.0: True)

    _clap, branch = ab.build_local_audio_components(OpenDiveConfig(audio=AudioConfig(stt_engine="whisper_server")))
    assert branch is not None and isinstance(branch.transcriber, ab.WarmWhisperServerTranscriber)
    assert branch.transcriber.model_path == base_q5
