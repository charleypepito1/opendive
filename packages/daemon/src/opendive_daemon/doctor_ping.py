"""Live provider connectivity, 1x1 PNG vision probe, and plain-English status dashboard."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import Mapping
from typing import Any

from opendive_audio.whisper_stt import find_whisper_cli_and_model
from opendive_daemon.doctor import DoctorReport
from opendive_daemon.local_llm_manager import diagnose_router_readiness
from opendive_mcp.byom import (
    DEFAULT_ANTHROPIC_URL,
    DEFAULT_GEMINI_URL,
    DEFAULT_OPENAI_URL,
    probe_local_runtimes,
    probe_vision_capability,
)
from opendive_mcp.visual_planner import resolve_vision_planner_endpoint
from opendive_protocol.config import OpenDiveConfig


def build_status_snapshot(
    config: OpenDiveConfig,
    report: DoctorReport,
    *,
    env: Mapping[str, str] | None = None,
    probe_local: bool = True,
) -> dict[str, Any]:
    """Build a concise 5-component readiness snapshot for humans & JSON output."""
    source = os.environ if env is None else env
    w_bin, w_model = find_whisper_cli_and_model()
    if w_bin is not None and w_model is not None:
        voice = {"ok": True, "summary": f"whisper.cpp ({w_model.name})", "fix": ""}
    else:
        voice = {
            "ok": False,
            "summary": "Moonshine fallback (lower accuracy)",
            "fix": "Run: uv run opendive doctor --fix",
        }

    audio_chk = next((c for c in report.checks if c.name == "audio_input"), None)
    configured_mic = config.audio.input_device or "System Default"
    resolved_mic_label = ""
    if probe_local:
        try:
            from opendive_audio.duplex_stream import query_audio_devices, select_pinned_devices

            in_dev, _out_dev = select_pinned_devices(
                query_audio_devices(),
                preferred_input=config.audio.input_device,
                reject_bluetooth_hfp=config.audio.reject_bluetooth_hfp,
            )
            resolved_mic_label = f" -> Active capture: '{in_dev.name}'"
        except Exception:
            resolved_mic_label = ""
    if audio_chk is not None and audio_chk.status == "ok":
        mic_summary = f"{configured_mic}{resolved_mic_label}"
        mic_ok = True
        mic_fix = "Test live recording: uv run opendive setup --test-mic"
    elif audio_chk is not None:
        mic_summary = f"{configured_mic}{resolved_mic_label} - {audio_chk.summary}"
        mic_ok = False
        mic_fix = audio_chk.remediation or "Run: uv run opendive setup --test-mic"
    else:
        mic_summary = f"{configured_mic}{resolved_mic_label}"
        mic_ok = True
        mic_fix = "Test live recording: uv run opendive setup --test-mic"

    llama_state = diagnose_router_readiness(config)
    if llama_state.ready:
        router = {"ok": True, "summary": f"{llama_state.title} - {llama_state.detail}", "fix": ""}
    elif llama_state.code == "local_llama_stopped":
        router = {
            "ok": True,
            "summary": "Kev-4B + llama-server installed (auto-starts automatically when HUD launches)",
            "fix": "",
        }
    else:
        router = {"ok": False, "summary": llama_state.title, "fix": llama_state.action_hint}

    v_ep = resolve_vision_planner_endpoint(env=source, probe_local=probe_local)
    if v_ep is not None:
        label = (
            f"ChatGPT Subscription via Codex CLI -> {v_ep.model}"
            if v_ep.wire_format == "codex_cli"
            else f"{v_ep.provider} -> {v_ep.model}"
        )
        vision = {"ok": True, "summary": label, "fix": ""}
    else:
        vision = {
            "ok": False,
            "summary": "Not wired (needed for full visual PC & browser control)",
            "fix": "Run: npm i -g @openai/codex && codex login (or add OPENAI_API_KEY / GEMINI_API_KEY)",
        }

    missing_mcp = [b for b in ("ocu", "npx", "node") if not shutil.which(b)]
    if not missing_mcp:
        desktop = {"ok": True, "summary": "ocu + npx + node ready", "fix": ""}
    else:
        desktop = {
            "ok": False,
            "summary": f"Missing: {', '.join(missing_mcp)}",
            "fix": "Run: npm i -g open-computer-use (and ensure Node.js is on PATH)",
        }

    return {
        "voice_stt": voice,
        "microphone": {"ok": mic_ok, "summary": mic_summary, "fix": mic_fix},
        "fast_router": router,
        "vision_brain": vision,
        "desktop_control": desktop,
    }


def format_status_dashboard(
    config: OpenDiveConfig,
    report: DoctorReport,
    *,
    env: Mapping[str, str] | None = None,
    probe_local: bool = True,
) -> str:
    """Render a plain-English 5-item status dashboard for ``opendive doctor``."""
    snap = build_status_snapshot(config, report, env=env, probe_local=probe_local)
    rows = [
        ("1. Voice (STT)    ", snap["voice_stt"]),
        ("2. Microphone     ", snap["microphone"]),
        ("3. Fast Router    ", snap["fast_router"]),
        ("4. Vision Brain   ", snap["vision_brain"]),
        ("5. Desktop Control", snap["desktop_control"]),
    ]
    bar = "=" * 64
    lines = [bar, "  OpenDive Status Dashboard", bar]
    for label, item in rows:
        badge = "OK  " if item["ok"] else "WARN"
        lines.append(f"  {label}: [{badge}] {item['summary']}")
        if item.get("fix"):
            prefix = "Tip" if item["ok"] else "Fix"
            lines.append(f"                      {prefix}: {item['fix']}")
    lines.append(bar)
    return "\n".join(lines)


async def run_doctor_ping(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Probe local Ollama/LM Studio/llama-server runtimes + cloud BYOM vision capability."""
    source = os.environ if env is None else env
    runtimes = probe_local_runtimes(env=source)
    local_results = [
        {
            "runtime": rt.runtime,
            "base_url": rt.base_url,
            "reachable": rt.reachable,
            "models": list(rt.models),
        }
        for rt in runtimes
    ]

    vision_probes: list[dict[str, Any]] = []
    candidates = [
        ("openai", "gpt-6.1-terra", DEFAULT_OPENAI_URL, source.get("OPENAI_API_KEY", "").strip(), "openai"),
        ("anthropic", "claude-haiku-5.5", DEFAULT_ANTHROPIC_URL, source.get("ANTHROPIC_API_KEY", "").strip(), "anthropic"),
        ("gemini", "gemini-2.5-flash", DEFAULT_GEMINI_URL, source.get("GEMINI_API_KEY", "").strip(), "openai"),
    ]
    for provider, model, url, key, wire in candidates:
        if not key:
            continue
        ok, detail = await probe_vision_capability(url=url, model=model, api_key=key, wire_format=wire)
        vision_probes.append({"provider": provider, "model": model, "vision_ok": ok, "detail": detail})

    w_bin, w_model = find_whisper_cli_and_model()
    stt_info = (
        {"engine": "whisper_cpp", "binary": str(w_bin), "model": w_model.name}
        if (w_bin is not None and w_model is not None)
        else {
            "engine": "moonshine_fallback",
            "hint": "Run `uv run opendive doctor --fix` to auto-install Switchboard-grade whisper.cpp large-v3-turbo",
        }
    )
    v_ep = resolve_vision_planner_endpoint(env=source, probe_local=True)
    vision_brain = (
        {"ready": True, "provider": v_ep.provider, "model": v_ep.model, "wire": v_ep.wire_format}
        if v_ep is not None
        else {
            "ready": False,
            "hint": "Install & sign in to Codex CLI (`npm i -g @openai/codex && codex login`) for gpt-6.1-terra via ChatGPT sub, add an API key in Setup, or run `ollama pull qwen2.5vl:7b`.",
        }
    )

    return {
        "stt_active": stt_info,
        "vision_brain": vision_brain,
        "local_runtimes": local_results,
        "vision_probes": vision_probes,
    }


def run_doctor_ping_sync(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    return asyncio.run(run_doctor_ping(env=env))


__all__ = [
    "build_status_snapshot",
    "format_status_dashboard",
    "run_doctor_ping",
    "run_doctor_ping_sync",
]
