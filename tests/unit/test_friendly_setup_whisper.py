"""Unit & Node DOM tests for OpenDive's friendly Best-for-PC Setup & 1-click Whisper installer."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from opendive_daemon.model_catalog import ModelArtifact, OnnxModelSpec, OnnxTensorSpec
from opendive_daemon.setup_wizard import run_setup_install, scan_pc
from opendive_daemon.whisper_installer import (
    DEFAULT_WHISPER_MODEL,
    find_existing_whisper_model,
    install_whisper_cpp,
    is_real_ggml_model,
    probe_whisper_installation,
)
from opendive_protocol.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_DIR = REPO_ROOT / "apps" / "overlay-tauri" / "ui"


def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for k in (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GEMINI_PAID_API_KEY",
        "OPENROUTER_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)


def test_whisper_installer_skips_dummy_for_tests_and_reuses_existing_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    whisper_dir = tmp_path / "cache" / "models" / "whisper"
    whisper_dir.mkdir(parents=True)
    dummy = whisper_dir / "for-tests-ggml-tiny.bin"
    dummy.write_bytes(b"dummy")
    assert is_real_ggml_model(dummy) is False
    assert find_existing_whisper_model(cache_dir=tmp_path / "cache", check_system=False) is None

    fake_bin = tmp_path / "opt_bin" / "whisper-server"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    requests_seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requests_seen.append(str(req.url))
        return httpx.Response(200, content=b"real-ggml-turbo-weights", request=req)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = install_whisper_cpp(
            cache_dir=tmp_path / "cache", binary_override=fake_bin, check_system=False, client=client, log=lambda _: None
        )

    assert res["ok"] is True and res["already_installed"] is False
    assert res["binary"] == str(fake_bin) and res["binary_reused"] is True and res["model_reused"] is False
    expected_model = tmp_path / "cache" / "models" / "whisper" / DEFAULT_WHISPER_MODEL
    assert Path(res["model"]) == expected_model
    assert expected_model.read_bytes() == b"real-ggml-turbo-weights"
    assert len(requests_seen) == 1 and DEFAULT_WHISPER_MODEL in requests_seen[0]


def test_whisper_installer_returns_already_installed_zero_download_when_both_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    whisper_dir = tmp_path / "cache" / "models" / "whisper"
    whisper_dir.mkdir(parents=True)
    fake_bin = whisper_dir / "whisper-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    real_model = whisper_dir / DEFAULT_WHISPER_MODEL
    real_model.write_bytes(b"already-here-weights")

    def fail_if_called(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP request when already installed: {req.url}")

    with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as client:
        res = install_whisper_cpp(cache_dir=tmp_path / "cache", check_system=False, client=client, log=lambda _: None)

    assert res["ok"] is True and res["already_installed"] is True
    assert res["binary_reused"] is True and res["model_reused"] is True
    assert Path(res["binary"]) == fake_bin and Path(res["model"]) == real_model


def test_probe_whisper_installation_download_mb_tiers(tmp_path: Path) -> None:
    v_none = probe_whisper_installation(cache_dir=tmp_path, check_system=False, binary_override=None, model_override=None)
    assert v_none["recommended_engine"] == "whisper_server" and v_none["ready"] is False and v_none["download_mb"] == 610

    v_bin = probe_whisper_installation(
        cache_dir=tmp_path, check_system=False, binary_override="/opt/homebrew/bin/whisper-server",
        model_override="for-tests-ggml-tiny.bin",
    )
    assert v_bin["binary_found"] is True and v_bin["model_found"] is False
    assert v_bin["ready"] is False and v_bin["download_mb"] == 574 and "574 MB" in v_bin["status_text"]

    v_ready = probe_whisper_installation(
        cache_dir=tmp_path, check_system=False,
        binary_override="/opt/homebrew/bin/whisper-server", model_override=DEFAULT_WHISPER_MODEL,
    )
    assert v_ready["ready"] is True and v_ready["download_mb"] == 0 and "zero download" in v_ready["status_text"].lower()


def test_scan_pc_returns_friendly_voice_and_best_for_pc_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    report = scan_pc(
        config_path=tmp_path / "config.toml",
        cache_dir=tmp_path / "cache",
        overrides={
            "total_ram_gb": 16.0,
            "gpu": {"name": "Apple M3", "vram_gb": 0.0, "vendor": "apple"},
            "microphones": [{"index": 0, "name": "MacBook Pro Microphone", "is_bluetooth_hfp": False, "is_recommended": True, "is_default": True}],
            "local_runtimes": [],
            "check_system_whisper": False,
            "whisper_binary": "/opt/homebrew/bin/whisper-server",
            "whisper_model": None,
            "codex_installed": True,
            "codex_logged_in": True,
        },
    )

    voice = report["voice"]
    assert voice["recommended_engine"] == "whisper_server"
    assert voice["binary_found"] is True and voice["binary_path"] == "/opt/homebrew/bin/whisper-server"
    assert voice["model_found"] is False and voice["download_mb"] == 574

    best = report["best_for_pc"]
    assert "Whisper large-v3-turbo" in best["headline"] and "gpt-6.1-terra" in best["headline"]
    assert "Skydive" in best["rationale"] and "open YouTube" in best["rationale"]
    assert "whisper-server" in best["already_ready"] and "MacBook Pro Microphone" in best["already_ready"]
    assert any("gpt-6.1-terra" in item for item in best["already_ready"])
    assert any("574 MB" in item for item in best["needs_action"])


def test_run_setup_install_whisper_first_skips_moonshine_and_persists_stt_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_env(monkeypatch, tmp_path)
    payload = b"mock-onnx-weights"
    sha = hashlib.sha256(payload).hexdigest()
    fake_catalog = (
        ModelArtifact("silero_vad", "silero", "https://example.test/silero.onnx", "silero/silero_vad.onnx", len(payload), sha, "MIT"),
        ModelArtifact("smart_turn", "smart_turn", "https://example.test/st.onnx", "smart_turn/smart-turn-v3.2-cpu.onnx", len(payload), sha, "BSD-2-Clause", "smart_turn_v3_2"),
        ModelArtifact("yamnet", "yamnet", "https://example.test/y.onnx", "yamnet/yamnet_wave15600.onnx", len(payload), sha, "Apache-2.0", "yamnet_wave15600"),
        ModelArtifact("moonshine_small_enc", "moonshine_small", "https://example.test/ms.ort", "moonshine/small-streaming-en/encoder.ort", len(payload), sha, "MIT"),
    )

    import opendive_daemon.setup_wizard as sw

    monkeypatch.setattr(sw, "select_artifacts", lambda **_: fake_catalog)
    whisper_calls: list[dict[str, Any]] = []

    def fake_install_whisper(**kwargs: Any) -> dict[str, Any]:
        whisper_calls.append(kwargs)
        return {"ok": True, "already_installed": False, "binary": "/opt/homebrew/bin/whisper-server", "model": str(tmp_path / "cache" / "models" / "whisper" / DEFAULT_WHISPER_MODEL)}

    monkeypatch.setattr(sw, "install_whisper_cpp", fake_install_whisper)

    def inspector(path: Path) -> OnnxModelSpec:
        if "yamnet" in path.name:
            return OnnxModelSpec((OnnxTensorSpec("waveform", (15600,)),), (OnnxTensorSpec("scores", (1, 521)),))
        return OnnxModelSpec((OnnxTensorSpec("input", (1, 80, 800)),), (OnnxTensorSpec("out", (1, 1)),))

    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=payload, request=req))) as client:
        cfg1 = tmp_path / "cfg1" / "config.toml"
        res1 = run_setup_install(profile="free_hybrid", config_path=cfg1, cache_dir=tmp_path / "c1", emit_fn=lambda _: None, client=client, inspector=inspector)
        cfg2 = tmp_path / "cfg2" / "config.toml"
        res2 = run_setup_install(
            profile="free_hybrid", voice_engine="whisper_server", include_moonshine=True,
            config_path=cfg2, cache_dir=tmp_path / "c2", emit_fn=lambda _: None, client=client, inspector=inspector,
        )

    assert res1["ok"] is True and res1["voice_engine"] == "whisper_server" and res1["stt_language"] == "auto"
    assert (tmp_path / "c1" / "models" / "silero" / "silero_vad.onnx").is_file()
    assert (tmp_path / "c1" / "models" / "yamnet" / "yamnet_wave15600.onnx").is_file()
    assert not (tmp_path / "c1" / "models" / "moonshine" / "small-streaming-en" / "encoder.ort").exists()
    loaded1 = load_config(cfg1)
    assert loaded1.audio.stt_engine == "whisper_server" and loaded1.audio.stt_language == "auto"

    assert res2["ok"] is True and res2["voice_engine"] == "hybrid"
    assert (tmp_path / "c2" / "models" / "moonshine" / "small-streaming-en" / "encoder.ort").is_file()
    loaded2 = load_config(cfg2)
    assert loaded2.audio.stt_engine == "hybrid" and loaded2.audio.stt_language == "auto"
    assert len(whisper_calls) == 2


def test_setup_ui_whisper_first_banner_selector_and_adaptive_cta_in_node() -> None:
    setup_html = (UI_DIR / "setup.html").read_text(encoding="utf-8")
    setup_js = (UI_DIR / "js" / "setup.js").read_text(encoding="utf-8")
    assert "data-moonshine=" not in setup_html and "Recommended Best Setup for Your PC" in setup_html
    assert 'id="voice-engine-select"' in setup_html and 'id="chk-moonshine"' in setup_html and 'id="btn-copy-bridge-token"' in setup_html
    assert ".innerHTML" not in setup_js and "eval(" not in setup_js

    script = f"""
    const invoked = [];
    let scanPayload = null;
    const mk = (id) => ({{
      id, textContent: "", value: "", hidden: false, disabled: false, checked: false, className: "",
      style: {{}}, dataset: {{}}, children: [], evs: {{}}, classList: {{ toggle() {{}} }},
      appendChild(c) {{ this.children.push(c); return c; }}, append(...kids) {{ this.children.push(...kids); }},
      replaceChildren(...kids) {{ this.children = [...kids]; }}, addEventListener(t, fn) {{ (this.evs[t] ||= []).push(fn); }},
    }});
    const ids = [
      "error-message","error-panel","mic-select","bt-note","secrets-cloudflare","secrets-openrouter","secrets-byom",
      "byom-key-label","frontier-cap","frontier-key-wrap","groq-box","frontier-badge","btn-install","footer-summary",
      "router-grid","profile-grid","drive-chips","cache-dir-input","btn-rescan","scan-status","btn-test-mic",
      "btn-apply-dir","btn-launch","btn-copy-bridge-token","bridge-token-status","bridge-pair-badge",
      "hw-os","hw-cpu","hw-ram","hw-ram-avail","hw-gpu","hw-vram","hw-disk","hw-cache","subtitle",
      "rec-banner","best-headline","rec-rationale","already-ready-wrap","already-ready-badges","needs-action-wrap","needs-action-text",
      "voice-status-badge","voice-engine-select","voice-status-text","moonshine-opt-row","chk-moonshine",
      "router-status-badge","router-readiness-title","router-readiness-detail","router-readiness-banner",
      "chk-ocu","ocu-badge","progress-panel","progress-pct","progress-fill","progress-title","progress-detail",
    ];
    const els = Object.fromEntries(ids.map((id) => [id, mk(id)]));
    globalThis.document = {{ getElementById: (id) => els[id] || null, querySelectorAll: () => [], createElement: (t) => mk(t) }};
    const mkScan = (ready) => ({{
      needs_setup: !ready, audio_models_ready: ready,
      voice: ready
        ? {{ recommended_engine: "whisper_server", binary_found: true, model_found: true, ready: true, download_mb: 0, status_text: "Already installed — zero download" }}
        : {{ recommended_engine: "whisper_server", binary_found: true, model_found: false, ready: false, download_mb: 574, status_text: "Found whisper-server on your PC — just downloads the 574 MB model" }},
      best_for_pc: {{ headline: "Best for your PC: Whisper large-v3-turbo + ChatGPT gpt-6.1-terra via Codex ($0 extra)", rationale: "Closest to Skydive & Freefall", already_ready: ["whisper-server", "ChatGPT gpt-6.1-terra via Codex ($0 extra)", "MacBook Pro Microphone"], needs_action: ready ? [] : ["1-click download Whisper model (574 MB)"] }},
      host: {{ os_label: "macOS", cpu_cores: 8, ram_total_gb: 16, ram_available_gb: 9, gpu: {{ name: "Apple M3", vram_gb: 0 }}, disk_free_gb: 100, cache_root: "/tmp/od", models_dir: "/tmp/od/models", config_exists: ready, configured_profile: "free_hybrid", configured_stt_engine: "whisper_server", configured_frontier_cap_usd: 0 }},
      recommendation: {{ profile: "free_hybrid", moonshine: "small", rationale: "Great" }},
      profiles: [{{ id: "free_hybrid", title: "Fast Hybrid", tagline: "Fast", cost: "$0", recommended: true, total_human: "140 MiB", missing_bytes: ready ? 0 : 140000000, missing_human: ready ? "0 KiB" : "140 MiB", models_ready: ready }}],
      microphones: [{{ name: "MacBook Pro Microphone", is_recommended: true, is_bluetooth_hfp: false }}],
      recommended_mic: "MacBook Pro Microphone", drives: [],
      router_readiness: {{ ready: true, title: "Codex Ready", detail: "OK", action_hint: "" }},
      backends: {{ codex_logged_in: true, ocu_installed: true, npm_available: true }},
    }});
    scanPayload = mkScan(false);
    globalThis.window = {{ __TAURI__: {{ core: {{ async invoke(cmd, args) {{ invoked.push({{ cmd, args }}); if (cmd === "scan_pc_setup") return scanPayload; return null; }} }} }} }};

    new Function({json.dumps(setup_js)})();
    (async () => {{
      await new Promise((r) => setTimeout(r, 20));
      const partial = {{
        headline: els["best-headline"].textContent, badges: els["already-ready-badges"].children.map((c) => c.textContent),
        voiceSelect: els["voice-engine-select"].value, voiceStatus: els["voice-status-text"].textContent,
        moonshineChecked: els["chk-moonshine"].checked, cta: els["btn-install"].textContent,
      }};
      scanPayload = mkScan(true);
      els["btn-rescan"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 20));
      const allReadyCta = els["btn-install"].textContent, allReadyVoice = els["voice-status-badge"].textContent;
      els["btn-install"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 10));
      const installReq = invoked.find((x) => x.cmd === "start_setup_install").args.request;
      console.log(JSON.stringify({{ partial, allReadyCta, allReadyVoice, installReq }}));
    }})();
    """
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"node failed: {res.stderr}"
    out = json.loads(res.stdout)
    assert "Whisper large-v3-turbo" in out["partial"]["headline"] and "whisper-server" in out["partial"]["badges"]
    assert out["partial"]["voiceSelect"] == "whisper_server" and "574 MB" in out["partial"]["voiceStatus"]
    assert out["partial"]["moonshineChecked"] is False and out["partial"]["cta"] == "Download Missing Models & Launch OpenDive"
    assert out["allReadyCta"] == "All Ready — Launch OpenDive" and out["allReadyVoice"] == "Already Installed"
    assert out["installReq"]["voice_engine"] == "whisper_server" and out["installReq"]["include_moonshine"] is False
