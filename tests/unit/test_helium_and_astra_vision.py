"""Unit tests for Gemini Helium and Codex GPT-6.3 Astra vision wiring."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from opendive_daemon.user_config import write_user_config
from opendive_mcp.codex_app_server import codex_reasoning_effort_for
from opendive_mcp.fast_vision import (
    DEFAULT_GEMINI_HELIUM_MODEL,
    build_gemini_vision_payload,
    gemini_native_url,
    is_gemini_next_gen_model,
)
from opendive_mcp.temporal_vision import TemporalFrameSpec, build_multiframe_request
from opendive_mcp.visual_planner import (
    DEFAULT_CODEX_ASTRA_MODEL,
    TOP_VISION_CHOICES,
    VisionEndpoint,
    VisualPlannerClient,
    resolve_vision_planner_endpoint,
)
from opendive_protocol.config import OpenDiveConfig, VisionConfig


def _sample_jpeg(color: tuple[int, int, int] = (20, 20, 20)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color).save(buf, format="JPEG", quality=74)
    return buf.getvalue()


def test_gemini_helium_single_and_multiframe_payloads() -> None:
    assert DEFAULT_GEMINI_HELIUM_MODEL == "gemini-helium"
    assert DEFAULT_CODEX_ASTRA_MODEL == "gpt-6.3-astra"
    assert TOP_VISION_CHOICES == ("gemini:gemini-helium", "codex:gpt-6.3-astra", "codex:gpt-6.1-terra")

    assert is_gemini_next_gen_model("gemini-helium") is True
    assert is_gemini_next_gen_model("gemini-4-flash") is True
    assert is_gemini_next_gen_model("gemini-3.5-flash-lite") is True
    assert is_gemini_next_gen_model("gemini-2.5-flash-lite") is False

    single = build_gemini_vision_payload(
        "gemini-helium", "sys", "click play", _sample_jpeg(), media_resolution="medium"
    )
    gen = single["generationConfig"]
    assert gen["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert "thinkingBudget" not in gen["thinkingConfig"]
    assert "temperature" not in gen
    assert gen["mediaResolution"] == "MEDIA_RESOLUTION_MEDIUM"

    dialog = build_gemini_vision_payload(
        "gemini-helium", "sys", "click ok", _sample_jpeg(), compact_dialog=True
    )
    assert dialog["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_LOW"

    frames = [
        TemporalFrameSpec(_sample_jpeg((10, 10, 10)), 2.5, "mouse_up", "Chrome"),
        TemporalFrameSpec(_sample_jpeg((40, 40, 40)), 0.8, "browser_nav", "Chrome"),
        TemporalFrameSpec(_sample_jpeg((80, 80, 80)), 0.0, "key_esc", "Chrome", is_current=True),
    ]
    multi = build_multiframe_request(frames, "what flashed?", model="gemini-helium", provider="gemini")
    parts = multi["contents"][0]["parts"]
    assert parts[1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[3]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_LOW"}
    assert parts[5]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}
    assert multi["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert "temperature" not in multi["generationConfig"]


def test_codex_reasoning_effort_mapping() -> None:
    assert codex_reasoning_effort_for("gpt-6.3-astra") == "low"
    assert codex_reasoning_effort_for("GPT-6.3-ASTRA") == "low"
    assert codex_reasoning_effort_for("gpt-6.1-terra") == "none"


def test_resolve_vision_endpoint_helium_and_astra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("opendive_mcp.visual_planner.find_codex_binary", lambda: Path("/usr/local/bin/codex"))
    env_both = {"GEMINI_API_KEY": "gm-key"}

    ep_prefixed = resolve_vision_planner_endpoint(
        env={**env_both, "OPENDIVE_VISION_MODEL": "gemini:gemini-helium"}, probe_local=False
    )
    assert ep_prefixed is not None
    assert ep_prefixed.provider == "gemini" and ep_prefixed.model == "gemini-helium"
    assert ep_prefixed.wire_format == "gemini_native"

    ep_bare = resolve_vision_planner_endpoint(
        env={**env_both, "OPENDIVE_VISION_MODEL": "gemini-helium"}, probe_local=False
    )
    assert ep_bare is not None
    assert ep_bare.provider == "gemini" and ep_bare.model == "gemini-helium"

    ep_short = resolve_vision_planner_endpoint(
        env={**env_both, "OPENDIVE_VISION_MODEL": "helium"}, probe_local=False
    )
    assert ep_short is not None
    assert ep_short.provider == "gemini" and ep_short.model == "gemini-helium"

    ep_astra = resolve_vision_planner_endpoint(
        env={**env_both, "OPENDIVE_VISION_MODEL": "codex:gpt-6.3-astra"}, probe_local=False
    )
    assert ep_astra is not None
    assert ep_astra.provider == "chatgpt" and ep_astra.model == "gpt-6.3-astra"
    assert ep_astra.wire_format == "codex_cli"

    cfg_helium = OpenDiveConfig(vision=VisionConfig(cloud_vlm_model="gemini-helium"))
    ep_cfg_helium = resolve_vision_planner_endpoint(cfg_helium, env=env_both, probe_local=False)
    assert ep_cfg_helium is not None and ep_cfg_helium.model == "gemini-helium" and ep_cfg_helium.provider == "gemini"

    cfg_astra = OpenDiveConfig(vision=VisionConfig(cloud_vlm_model="codex:gpt-6.3-astra"))
    ep_cfg_astra = resolve_vision_planner_endpoint(cfg_astra, env=env_both, probe_local=False)
    assert ep_cfg_astra is not None and ep_cfg_astra.model == "gpt-6.3-astra" and ep_cfg_astra.provider == "chatgpt"


@pytest.mark.asyncio
async def test_visual_planner_sends_helium_minimal_and_astra_low_effort() -> None:
    seen: list[dict[str, Any]] = []

    def gem_handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"action": "done", "text": "ok"}'}]}}]},
        )

    gem_ep = VisionEndpoint("gemini", "gemini-helium", gemini_native_url("gemini-helium"), "gm-k", "gemini_native")
    gem_client = VisualPlannerClient(gem_ep, transport=httpx.MockTransport(gem_handler))
    try:
        out = await gem_client.plan_visual_step("finish", screenshot_png=_sample_jpeg(), image_mime="image/jpeg")
    finally:
        await gem_client.close()
    assert out.model == "gemini-helium" and out.step.action == "done"
    assert seen[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert "temperature" not in seen[0]["generationConfig"]

    oai_bodies: list[dict[str, Any]] = []

    def oai_handler(request: httpx.Request) -> httpx.Response:
        oai_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"action": "done", "text": "ok"}'}}]})

    oai_ep = VisionEndpoint("openai", "gpt-6.3-astra", "https://api.openai.com/v1/chat/completions", "sk-t", "openai")
    oai_client = VisualPlannerClient(oai_ep, transport=httpx.MockTransport(oai_handler))
    try:
        out2 = await oai_client.plan_visual_step("finish", screenshot_png=_sample_jpeg(), image_mime="image/jpeg")
    finally:
        await oai_client.close()
    assert out2.model == "gpt-6.3-astra" and oai_bodies[0]["reasoning_effort"] == "low"


def test_write_user_config_persists_vision_model(tmp_path: Path) -> None:
    cfg_path = write_user_config(
        config_path=tmp_path / "config.toml",
        vision_model="gemini:gemini-helium",
        secrets={"GEMINI_API_KEY": "gm-test-key"},
    )
    env_text = (cfg_path.parent / ".env").read_text(encoding="utf-8")
    assert "OPENDIVE_VISION_MODEL=gemini:gemini-helium" in env_text
    assert "GEMINI_API_KEY=gm-test-key" in env_text


def test_setup_ac_combo_mode_doctor_and_vision_choice_in_node() -> None:
    setup_js = Path("apps/overlay-tauri/ui/js/setup.js").read_text(encoding="utf-8")
    assert len(setup_js.splitlines()) <= 450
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
      "view-summary","view-workbench","mode-tag","btn-mode-toggle","btn-open-doctor","doctor-pill-count","rail-doctor-count",
      "doctor-eyebrow","doctor-issues","doctor-verified","vision-grid","vision-choice-badge","router-grid","profile-grid",
      "drive-chips","cache-dir-input","mic-select","bt-note","secrets-cloudflare","secrets-byom","byom-provider","byom-key-label",
      "byom-key","gemini-credits-note","frontier-cap","frontier-key-wrap","groq-box","frontier-badge","btn-install","btn-launch",
      "btn-rescan","btn-test-mic","btn-apply-dir","footer-summary","scan-status","subtitle","error-panel","error-message",
      "rec-banner","best-headline","rec-rationale","already-ready-wrap","already-ready-badges","needs-action-wrap","needs-action-text",
      "hw-os","hw-cpu","hw-ram","hw-ram-avail","hw-gpu","hw-vram","hw-disk","hw-cache","voice-status-badge","voice-engine-select",
      "voice-status-text","moonshine-opt-row","chk-moonshine","chk-ocu","ocu-badge","progress-panel","progress-pct","progress-fill",
      "progress-title","progress-detail","tab-overview","tab-voice","tab-brain","tab-storage","tab-browser","tab-doctor","tab-advanced",
    ];
    const els = Object.fromEntries(ids.map((id) => [id, mk(id)]));
    globalThis.document = {{ getElementById: (id) => els[id] || null, querySelectorAll: () => [], createElement: (t) => mk(t) }};
    const mkScan = (needsSetup) => ({{
      needs_setup: needsSetup, audio_models_ready: !needsSetup,
      voice: {{ recommended_engine: "whisper_server", binary_found: true, model_found: !needsSetup, ready: !needsSetup, download_mb: needsSetup ? 574 : 0 }},
      best_for_pc: {{ headline: "Best setup", rationale: "Fast + accurate", already_ready: [], needs_action: [] }},
      host: {{ os_label: "macOS", cpu_cores: 8, ram_total_gb: 8, ram_available_gb: 4, gpu: {{ name: "M1", vram_gb: 0 }}, disk_free_gb: 84, cache_root: "/tmp/od", models_dir: "/tmp/od/models", config_exists: !needsSetup, configured_profile: "free_hybrid", configured_stt_engine: "whisper_server", configured_vision_model: "", configured_frontier_cap_usd: 0 }},
      recommendation: {{ profile: "free_hybrid", moonshine: "small", rationale: "Fast" }},
      profiles: [{{ id: "free_hybrid", title: "Local-First", tagline: "Fast", cost: "Free", recommended: true, total_human: "140 MiB", missing_bytes: 0, missing_human: "0 KiB", models_ready: true }}],
      microphones: [], recommended_mic: null, drives: [],
      doctor_checks: [
        {{ name: "screen_recording", status: "warn", summary: "Permission not verified", remediation: "Open System Settings" }},
        {{ name: "audio_models", status: "ok", summary: "All verified" }},
      ],
      backends: {{ ollama_running: false, codex_logged_in: true, gemini_configured: true, ocu_installed: true, npm_available: true }},
    }});
    scanPayload = mkScan(true);
    globalThis.window = {{ __TAURI__: {{ core: {{ async invoke(cmd, args) {{ invoked.push({{ cmd, args }}); if (cmd === "scan_pc_setup") return scanPayload; return null; }} }} }} }};
    new Function({json.dumps(setup_js)})();
    (async () => {{
      await new Promise((r) => setTimeout(r, 20));
      const firstRunSummary = !els["view-summary"].hidden && els["view-workbench"].hidden;
      const docCount = els["doctor-pill-count"].textContent;
      const docIssues = els["doctor-issues"].children.length;
      const docOk = els["doctor-verified"].children.length;
      els["vision-grid"].children[0].onclick();
      els["byom-key"].value = "gm-live-key";
      els["btn-install"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 15));
      const req = invoked.find((x) => x.cmd === "start_setup_install").args.request;
      scanPayload = mkScan(false);
      els["btn-rescan"].evs.click[0]();
      await new Promise((r) => setTimeout(r, 20));
      const returningWorkbench = els["view-summary"].hidden && !els["view-workbench"].hidden;
      console.log(JSON.stringify({{ firstRunSummary, returningWorkbench, docCount, docIssues, docOk, vis: req.secrets.OPENDIVE_VISION_MODEL, gemKey: req.secrets.GEMINI_API_KEY }}));
    }})();
    """
    res = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=False)
    assert res.returncode == 0, f"node failed: {res.stderr}"
    out = json.loads(res.stdout)
    assert out["firstRunSummary"] is True and out["returningWorkbench"] is True
    assert out["docCount"] == "1" and out["docIssues"] == 1 and out["docOk"] == 1
    assert out["vis"] == "gemini:gemini-helium" and out["gemKey"] == "gm-live-key"
