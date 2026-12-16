"""Offline unit and contract tests for OpenDive's PC scanner and Setup Installer UI."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from opendive_daemon.model_catalog import (
    ModelArtifact,
    OnnxModelSpec,
    OnnxTensorSpec,
)
from opendive_daemon.setup_wizard import (
    load_user_env_file,
    run_setup_install,
    scan_pc,
    write_user_config,
)
from opendive_protocol.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = REPO_ROOT / "apps" / "overlay-tauri" / "ui"
SRC_TAURI = REPO_ROOT / "apps" / "overlay-tauri" / "src-tauri"


def test_scan_pc_reports_hardware_profiles_and_needs_setup(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cache_dir = tmp_path / "models"
    report = scan_pc(
        config_path=cfg_path,
        cache_dir=cache_dir,
        overrides={
            "total_ram_gb": 32.0,
            "gpu": {"name": "Mock RTX 4080", "vram_gb": 16.0, "vendor": "nvidia"},
            "microphones": [
                {"index": 0, "name": "AirPods Hands-Free", "is_bluetooth_hfp": True, "is_recommended": False, "is_default": False},
                {"index": 1, "name": "USB Studio Mic", "is_bluetooth_hfp": False, "is_recommended": True, "is_default": True},
            ],
        },
    )

    assert report["needs_setup"] is True
    assert report["audio_models_ready"] is False
    assert report["host"]["ram_total_gb"] == 32.0
    assert report["host"]["gpu"]["name"] == "Mock RTX 4080"
    assert report["recommendation"]["profile"] == "local_16gb"
    assert report["recommendation"]["moonshine"] == "small"
    assert report["recommended_mic"] == "USB Studio Mic"
    assert len(report["profiles"]) == 4
    rec_profiles = [p for p in report["profiles"] if p["recommended"]]
    assert len(rec_profiles) == 1 and rec_profiles[0]["id"] == "local_16gb"


def test_write_user_config_and_env_secrets_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "opendive" / "config.toml"
    custom_root = tmp_path / "R_drive" / "OpenDive"
    written = write_user_config(
        profile="free_hybrid",
        moonshine="tiny",
        input_device="CORSAIR HS80 Bluetooth",
        allow_bluetooth_hfp=True,
        provider_mode="openrouter",
        frontier_cap_usd=5.0,
        cache_root=custom_root / "models",
        config_path=cfg_path,
        secrets={
            "OPENROUTER_API_KEY": "sk-or-test-placeholder-000",
            "GEMINI_PAID_API_KEY": "gem-test-placeholder-000",
            "DISALLOWED_KEY": "ignored",
        },
    )

    assert written == cfg_path
    loaded = load_config(cfg_path)
    assert loaded.profile == "free_hybrid"
    assert loaded.audio.moonshine_arch == "tiny_streaming"
    assert loaded.audio.input_device == "CORSAIR HS80 Bluetooth"
    assert loaded.audio.reject_bluetooth_hfp is False
    assert loaded.router.provider_order == ["openrouter", "local_llama"]
    assert loaded.vision.frontier_burst_monthly_cap_usd == 5.0
    assert (cfg_path.parent / "macros.toml").is_file()

    env_file = cfg_path.parent / ".env"
    env_text = env_file.read_text(encoding="utf-8")
    assert "OPENROUTER_API_KEY=sk-or-test-placeholder-000" in env_text
    assert "GEMINI_PAID_API_KEY=gem-test-placeholder-000" in env_text
    assert f"OPENDIVE_CACHE_DIR={custom_root}" in env_text
    assert "DISALLOWED_KEY" not in env_text

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    load_user_env_file(env_file)
    assert "OPENROUTER_API_KEY" in __import__("os").environ


def test_run_setup_install_streams_progress_and_writes_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"mock-model-bytes-for-setup"
    sha = hashlib.sha256(payload).hexdigest()
    fake_artifact = ModelArtifact(
        id="mock_yamnet",
        group="yamnet",
        url="https://models.example.test/yamnet/yamnet_wave15600.onnx",
        relpath="yamnet/yamnet_wave15600.onnx",
        size_bytes=len(payload),
        sha256=sha,
        license="Apache-2.0",
        onnx_contract="yamnet_wave15600",
    )

    import opendive_daemon.setup_wizard as sw

    monkeypatch.setattr(sw, "select_artifacts", lambda **_: (fake_artifact,))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, content=payload, request=request)

    def inspector(_path: Path) -> OnnxModelSpec:
        return OnnxModelSpec(
            inputs=(OnnxTensorSpec("waveform", (15600,)),),
            outputs=(OnnxTensorSpec("scores", (1, 521)),),
        )

    events: list[dict[str, Any]] = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        summary = run_setup_install(
            profile="free_hybrid",
            moonshine="small",
            input_device="Built-in Mic",
            provider_mode="tier0_only",
            config_path=tmp_path / "cfg" / "config.toml",
            cache_dir=tmp_path / "models",
            emit_fn=events.append,
            client=client,
            inspector=inspector,
        )
    finally:
        client.close()

    assert summary["ok"] is True
    assert (tmp_path / "models" / "yamnet" / "yamnet_wave15600.onnx").read_bytes() == payload
    assert (tmp_path / "cfg" / "config.toml").is_file()
    types = [e["type"] for e in events]
    assert "stage" in types and "progress" in types and types[-1] == "done"


def test_setup_ui_and_hotkey_wiring_contracts() -> None:
    setup_html = (UI_ROOT / "setup.html").read_text(encoding="utf-8")
    setup_css = (UI_ROOT / "styles" / "setup.css").read_text(encoding="utf-8")
    setup_js = (UI_ROOT / "js" / "setup.js").read_text(encoding="utf-8")
    index_html = (UI_ROOT / "index.html").read_text(encoding="utf-8")
    setup_rs = (SRC_TAURI / "src" / "setup.rs").read_text(encoding="utf-8")
    setup_cap = json.loads((SRC_TAURI / "capabilities" / "setup.json").read_text(encoding="utf-8"))

    # Zero external CDNs in setup HTML/CSS
    assert "http://" not in setup_html and "https://" not in setup_html
    assert "http://" not in setup_css and "https://" not in setup_css

    # Hotkey & tray event listeners wired into index.html
    for evt in ("hotkey-ctrl-space", "tray-show-hud", "tray-abort", "sidecar-restarted"):
        assert evt in index_html, f"index.html missing listener for {evt}"

    # Setup UI IPC commands wired in both JS and Rust
    for cmd in ("scan_pc_setup", "test_microphone", "start_setup_install", "finish_setup_and_launch"):
        assert cmd in setup_js
    assert "setup-wizard" in setup_cap["windows"]
    assert "WebviewWindowBuilder" in setup_rs

    # Node syntax check on setup.js
    res = subprocess.run(["node", "--check", str(UI_ROOT / "js" / "setup.js")], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"node --check failed for setup.js: {res.stderr}"
