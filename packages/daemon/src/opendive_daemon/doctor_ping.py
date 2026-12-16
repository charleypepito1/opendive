"""Live provider connectivity & 68-byte 1x1 PNG vision probe for ``opendive doctor --ping``."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any

from opendive_audio.whisper_stt import find_whisper_cli_and_model
from opendive_mcp.byom import (
    DEFAULT_ANTHROPIC_URL,
    DEFAULT_GEMINI_URL,
    DEFAULT_OPENAI_URL,
    probe_local_runtimes,
    probe_vision_capability,
)
from opendive_mcp.visual_planner import resolve_vision_planner_endpoint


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


__all__ = ["run_doctor_ping", "run_doctor_ping_sync"]
