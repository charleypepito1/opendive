"""Live provider connectivity & 68-byte 1x1 PNG vision probe for ``opendive doctor --ping``."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any

from opendive_mcp.byom import (
    DEFAULT_ANTHROPIC_URL,
    DEFAULT_GEMINI_URL,
    DEFAULT_OPENAI_URL,
    probe_local_runtimes,
    probe_vision_capability,
)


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
        ("openai", "gpt-4o-mini", DEFAULT_OPENAI_URL, source.get("OPENAI_API_KEY", "").strip(), "openai"),
        ("anthropic", "claude-3-5-haiku-latest", DEFAULT_ANTHROPIC_URL, source.get("ANTHROPIC_API_KEY", "").strip(), "anthropic"),
        ("gemini", "gemini-2.5-flash", DEFAULT_GEMINI_URL, source.get("GEMINI_API_KEY", "").strip(), "openai"),
    ]
    for provider, model, url, key, wire in candidates:
        if not key:
            continue
        ok, detail = await probe_vision_capability(url=url, model=model, api_key=key, wire_format=wire)
        vision_probes.append({"provider": provider, "model": model, "vision_ok": ok, "detail": detail})

    return {
        "local_runtimes": local_results,
        "vision_probes": vision_probes,
    }


def run_doctor_ping_sync(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    return asyncio.run(run_doctor_ping(env=env))


__all__ = ["run_doctor_ping", "run_doctor_ping_sync"]
