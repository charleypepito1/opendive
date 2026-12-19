"""Unit tests for Windows Whisper CUDA 12.4 auto-upgrade, Flash Attention wiring, and tighter VAD."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pytest

from opendive_audio.whisper_stt import is_whisper_cuda_binary
from opendive_daemon import audio_bootstrap as ab
from opendive_daemon import whisper_installer as wi
from opendive_daemon.gpu_runtime import probe_gpu_runtime
from opendive_protocol.config import OpenDiveConfig


def _make_cuda_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Release/whisper-server.exe", b"MZ-cuda-server")
        zf.writestr("Release/whisper-cli.exe", b"MZ-cuda-cli")
        zf.writestr("Release/ggml-cuda.dll", b"cuda-dll")
        zf.writestr("Release/cublas64_12.dll", b"cublas-dll")
    return buf.getvalue()


def test_windows_whisper_prefers_cuda_binary_and_auto_upgrades_cpu_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu_dir = tmp_path / "cpu_dir"
    cuda_dir = tmp_path / "cuda_dir"
    cpu_dir.mkdir()
    cuda_dir.mkdir()
    cpu_exe = cpu_dir / "whisper-server.exe"
    cuda_exe = cuda_dir / "whisper-server.exe"
    cpu_exe.write_bytes(b"cpu")
    cuda_exe.write_bytes(b"cuda")
    (cuda_dir / "ggml-cuda.dll").write_bytes(b"dll")

    assert is_whisper_cuda_binary(cpu_exe) is False
    assert is_whisper_cuda_binary(cuda_exe) is True

    monkeypatch.setattr(wi.sys, "platform", "win32")
    picked = wi.find_existing_whisper_binary(
        cache_dir=tmp_path / "empty_cache", extra_dirs=(cpu_dir, cuda_dir), check_system=False
    )
    assert picked == cuda_exe

    # Now simulate a Windows RTX 2060 PC with CPU-only whisper-server.exe + cached model.
    cache_root = tmp_path / "cache"
    wdir = cache_root / "models" / "whisper"
    wdir.mkdir(parents=True)
    (wdir / "whisper-server.exe").write_bytes(b"old-cpu-exe")
    (wdir / wi.DEFAULT_WHISPER_MODEL).write_bytes(b"cached-turbo-model")

    rtx_plan = probe_gpu_runtime(
        nvidia_smi_output="560.81, 7.5, NVIDIA GeForce RTX 2060, 6144\n",
        vulkan_available=True,
        platform="win32",
    )
    monkeypatch.setattr(wi, "probe_gpu_runtime", lambda: rtx_plan)

    probe = wi.probe_whisper_installation(cache_dir=cache_root, check_system=False)
    assert probe["binary_found"] is True and probe["model_found"] is True
    assert probe["cuda_ready"] is False and probe["needs_cuda_upgrade"] is True
    assert probe["ready"] is False and probe["download_mb"] == 38

    zip_bytes = _make_cuda_zip_bytes()
    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if "api.github.com" in str(req.url):
            return httpx.Response(
                200,
                json=[{
                    "tag_name": "b5907",
                    "assets": [
                        {"name": "whisper-bin-win-cuda-13.5-arm64.zip", "browser_download_url": "https://dl.test/arm64.zip"},
                        {"name": "whisper-bin-win-cuda-12.4.0-x64.zip", "browser_download_url": "https://dl.test/cuda124.zip"},
                        {"name": "whisper-bin-x64.zip", "browser_download_url": "https://dl.test/cpu.zip"},
                    ],
                }],
                request=req,
            )
        return httpx.Response(200, content=zip_bytes, request=req)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = wi.install_whisper_cpp(cache_dir=cache_root, check_system=False, client=client, log=lambda _: None)

    assert res["ok"] is True and res["already_installed"] is False
    assert res["model_reused"] is True and res["binary_reused"] is False
    assert any("cuda124.zip" in u for u in seen_urls)
    assert is_whisper_cuda_binary(wdir / "whisper-server.exe") is True


def test_audio_bootstrap_enables_cuda_flash_attn_and_tighter_vad_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wdir = tmp_path / "whisper"
    wdir.mkdir()
    srv = wdir / "whisper-server.exe"
    srv.write_bytes(b"exe")
    (wdir / "ggml-cuda.dll").write_bytes(b"cuda")
    model = wdir / "ggml-large-v3-turbo-q5_0.bin"
    model.write_bytes(b"model")

    rtx_plan = probe_gpu_runtime(
        nvidia_smi_output="560.81, 7.5, NVIDIA GeForce RTX 2060, 6144\n",
        vulkan_available=True,
        platform="win32",
    )
    monkeypatch.setattr(ab.sys, "platform", "win32")
    monkeypatch.setattr(ab, "cache_models_root", lambda: tmp_path / "empty_models")
    monkeypatch.setattr(ab, "default_silero_vad_path", lambda: tmp_path / "missing_vad.onnx")
    monkeypatch.setattr(ab, "default_smart_turn_path", lambda: tmp_path / "missing_turn.onnx")
    monkeypatch.setattr(ab, "find_whisper_server_binary", lambda: srv)
    monkeypatch.setattr(ab, "find_whisper_cli_and_model", lambda: (None, model))
    monkeypatch.setattr(ab, "probe_gpu_runtime", lambda: rtx_plan)
    monkeypatch.setattr(ab.WarmWhisperServerTranscriber, "ensure_started", lambda self, wait_s=4.0: True)

    _clap, branch = ab.build_local_audio_components(OpenDiveConfig())
    assert branch is not None and branch.transcriber is not None
    assert branch.silence_chunks_for_turn_check == 12
    assert branch.max_silence_chunks_fallback == 28
    assert isinstance(branch.transcriber, ab.WarmWhisperServerTranscriber)
    assert branch.transcriber.gpu_backend == "cuda"
    argv = branch.transcriber.build_server_argv(18999)
    assert "--flash-attn" in argv and "--no-gpu" not in argv
