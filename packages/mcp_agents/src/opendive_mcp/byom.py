"""Thin-HTTP Bring-Your-Own-Model (BYOM) adapters, local runtime discovery, and VLM grounding.

Zero vendor SDK bloat (pure ``httpx``): supports OpenAI, Anthropic, Google Gemini,
Ollama (with thinking mode disabled by default for low-latency desktop turns),
LM Studio, vLLM, Groq, OpenRouter, DeepSeek, and local ``llama-server``.
"""

from __future__ import annotations

import base64
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from opendive_mcp.fast_vision import (
    SomMarker,
    build_gemini_vision_payload,
    create_pooled_async_client,
    parse_gemini_native_text,
    parse_hybrid_som_point,
)
from opendive_mcp.openrouter_routing import apply_openrouter_routing
from opendive_router.structured_router import scrub_secrets

# 68-byte valid 1x1 transparent PNG for fast vision-capability probing.
TINY_PROBE_PNG: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_LMSTUDIO_BASE = "http://127.0.0.1:1234"
DEFAULT_LLAMA_SERVER_BASE = "http://127.0.0.1:8080"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"


@dataclass(frozen=True, slots=True)
class LocalRuntimeInfo:
    """Detected local inference runtime and its currently loaded/pulled models."""

    runtime: str  # "ollama" | "lm_studio" | "llama_server"
    base_url: str
    chat_url: str
    models: tuple[str, ...]
    reachable: bool


@dataclass(frozen=True, slots=True)
class VisionGroundResult:
    """Normalized [0, 1000] coordinate prediction returned by a multimodal VLM."""

    norm_x: float
    norm_y: float
    label: str
    provider: str
    model: str
    latency_ms: float
    raw_text: str = ""
    marker_id: int | None = None


def probe_local_runtimes(
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 0.6,
    transport: httpx.BaseTransport | None = None,
) -> list[LocalRuntimeInfo]:
    """Actively probe Ollama (/api/tags), LM Studio (/v1/models), and llama-server (:8080)."""
    source = os.environ if env is None else env
    ollama_base = source.get("OLLAMA_HOST", DEFAULT_OLLAMA_BASE).strip().rstrip("/")
    if not ollama_base.startswith(("http://", "https://")):
        ollama_base = f"http://{ollama_base}"
    lm_base = source.get("LM_STUDIO_URL", DEFAULT_LMSTUDIO_BASE).strip().rstrip("/")
    llama_base = DEFAULT_LLAMA_SERVER_BASE

    specs = (
        ("ollama", ollama_base, f"{ollama_base}/api/tags", f"{ollama_base}/v1/chat/completions"),
        ("lm_studio", lm_base, f"{lm_base}/v1/models", f"{lm_base}/v1/chat/completions"),
        ("llama_server", llama_base, f"{llama_base}/v1/models", f"{llama_base}/v1/chat/completions"),
    )
    results: list[LocalRuntimeInfo] = []
    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        for name, base, probe_url, chat_url in specs:
            models: list[str] = []
            reachable = False
            try:
                resp = client.get(probe_url)
                if resp.status_code < 400:
                    reachable = True
                    data = resp.json()
                    if isinstance(data, dict):
                        if isinstance(data.get("models"), list):
                            models = [
                                str(m.get("name") or m.get("model"))
                                for m in data["models"]
                                if isinstance(m, dict) and (m.get("name") or m.get("model"))
                            ]
                        elif isinstance(data.get("data"), list):
                            models = [
                                str(m.get("id"))
                                for m in data["data"]
                                if isinstance(m, dict) and m.get("id")
                            ]
            except (httpx.HTTPError, ValueError):
                reachable = False
            results.append(
                LocalRuntimeInfo(
                    runtime=name,
                    base_url=base,
                    chat_url=chat_url,
                    models=tuple(models),
                    reachable=reachable,
                )
            )
    return results


async def probe_vision_capability(
    *,
    url: str,
    model: str,
    api_key: str | None = None,
    wire_format: str = "openai",
    timeout_s: float = 6.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bool, str]:
    """Verify whether a model accepts image inputs using a 68-byte 1x1 PNG probe."""
    b64 = base64.b64encode(TINY_PROBE_PNG).decode("ascii")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        if wire_format == "anthropic":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        elif wire_format == "gemini_native":
            headers["x-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"

    if wire_format == "gemini_native":
        payload: dict[str, Any] = build_gemini_vision_payload(
            model, "", "Reply OK", TINY_PROBE_PNG, image_mime="image/png", max_output_tokens=16
        )
    elif wire_format == "anthropic":
        payload = {
            "model": model,
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                        {"type": "text", "text": "Reply OK"},
                    ],
                }
            ],
        }
    else:
        payload = {
            "model": model,
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Reply OK"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }

    try:
        async with httpx.AsyncClient(timeout=timeout_s, transport=transport) as client:
            resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code < 400:
            return (True, f"HTTP {resp.status_code}")
        return (False, scrub_secrets(f"HTTP {resp.status_code}: {resp.text[:160]}"))
    except httpx.HTTPError as exc:
        return (False, scrub_secrets(f"{type(exc).__name__}: {exc}"))


def _parse_grounding_json(
    raw_text: str, markers: Mapping[int, SomMarker] | None = None
) -> tuple[float, float, str]:
    nx, ny, label, _ = parse_hybrid_som_point(raw_text, markers=markers)
    return (nx, ny, label)


async def call_vision_grounder(
    *,
    png_bytes: bytes,
    target_description: str,
    url: str,
    model: str,
    provider: str = "openai",
    api_key: str | None = None,
    wire_format: str = "openai",
    disable_thinking: bool = True,
    timeout_s: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
    image_mime: str = "image/png",
    som_markers: Mapping[int, SomMarker] | None = None,
    media_resolution: str = "medium",
    compact_dialog: bool = False,
) -> VisionGroundResult:
    """Send an in-memory letterboxed image to a VLM and parse normalized [0, 1000] click coordinates."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    if som_markers:
        prompt = (
            "Locate the requested UI element in this annotated screenshot. "
            'Respond ONLY with compact JSON: {"m": <marker_id>} for a numbered amber tag, '
            'or {"xy": [<0..1000>, <0..1000>]} if untagged.\n'
            f"Target: {target_description}"
        )
    else:
        prompt = (
            "Locate the exact center of the requested UI element in this 1024x1024 letterboxed "
            "screenshot. Respond ONLY with JSON: "
            '{"x": <0..1000>, "y": <0..1000>, "label": "<short element name>"}.\n'
            f"Target: {target_description}"
        )
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        if wire_format == "anthropic":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        elif wire_format == "gemini_native":
            headers["x-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"

    if wire_format == "gemini_native":
        payload: dict[str, Any] = build_gemini_vision_payload(
            model,
            "",
            prompt,
            png_bytes,
            image_mime=image_mime,
            max_output_tokens=128,
            media_resolution=media_resolution,
            compact_dialog=compact_dialog,
        )
    elif wire_format == "anthropic":
        payload = {
            "model": model,
            "max_tokens": 128,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": image_mime, "data": b64}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
    else:
        payload = {
            "model": model,
            "max_tokens": 128,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
                    ],
                }
            ],
        }
        if wire_format == "ollama" and disable_thinking:
            payload["think"] = False
        apply_openrouter_routing(payload, headers, provider=provider, model=model)

    started = time.perf_counter()
    async with create_pooled_async_client(timeout_s=timeout_s, transport=transport) as client:
        resp = await client.post(url, json=payload, headers=headers)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if resp.status_code >= 400:
        raise RuntimeError(scrub_secrets(f"VLM HTTP {resp.status_code}: {resp.text[:240]}"))
    body = resp.json()
    if wire_format == "gemini_native":
        raw_text = parse_gemini_native_text(body)
    elif wire_format == "anthropic":
        blocks = body.get("content", [])
        raw_text = "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    else:
        raw_text = str(body["choices"][0]["message"]["content"])
    nx, ny, label, marker_id = parse_hybrid_som_point(raw_text, markers=som_markers)
    return VisionGroundResult(
        norm_x=min(max(nx, 0.0), 1000.0),
        norm_y=min(max(ny, 0.0), 1000.0),
        label=label,
        provider=provider,
        model=model,
        latency_ms=elapsed_ms,
        raw_text=raw_text,
        marker_id=marker_id,
    )


async def call_text_or_vision_qa(
    *,
    system_prompt: str,
    user_prompt: str,
    url: str,
    model: str,
    api_key: str | None = None,
    wire_format: str = "openai",
    png_bytes: bytes | None = None,
    media_resolution: str = "medium",
    disable_thinking: bool = True,
    timeout_s: float = 15.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Thin-HTTP helper for ScreenQaEngine text and single-crop vision Q&A."""
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        if wire_format == "anthropic":
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        elif wire_format == "gemini_native":
            headers["x-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"

    if wire_format == "gemini_native":
        if png_bytes is not None:
            payload = build_gemini_vision_payload(
                model, system_prompt, user_prompt, png_bytes, image_mime="image/png",
                max_output_tokens=300, media_resolution=media_resolution,
            )
        else:
            gen_cfg: dict[str, Any] = {"maxOutputTokens": 300}
            if "2.5" in model.lower():
                gen_cfg.update({"temperature": 0.1, "thinkingConfig": {"thinkingBudget": 0}})
            payload = {"contents": [{"role": "user", "parts": [{"text": user_prompt}]}], "generationConfig": gen_cfg}
            if system_prompt.strip():
                payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    elif wire_format == "anthropic":
        content: Any = user_prompt
        if png_bytes is not None:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            content = [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": user_prompt},
            ]
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 300,
            "temperature": 0.1,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content}],
        }
    else:
        u_content: Any = user_prompt
        if png_bytes is not None:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            u_content = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        payload = {
            "model": model,
            "max_tokens": 300,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": u_content},
            ],
        }
        if wire_format == "ollama" and disable_thinking:
            payload["think"] = False

    async with httpx.AsyncClient(timeout=timeout_s, transport=transport) as client:
        resp = await client.post(url, json=payload, headers=headers)
    if resp.status_code >= 400:
        raise RuntimeError(scrub_secrets(f"QA LLM HTTP {resp.status_code}: {resp.text[:240]}"))
    body = resp.json()
    if wire_format == "gemini_native":
        return parse_gemini_native_text(body)
    if wire_format == "anthropic":
        blocks = body.get("content", [])
        return "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
    return str(body["choices"][0]["message"]["content"]).strip()


__all__ = [
    "DEFAULT_ANTHROPIC_URL",
    "DEFAULT_DEEPSEEK_URL",
    "DEFAULT_GEMINI_URL",
    "DEFAULT_GROQ_URL",
    "DEFAULT_LLAMA_SERVER_BASE",
    "DEFAULT_LMSTUDIO_BASE",
    "DEFAULT_OLLAMA_BASE",
    "DEFAULT_OPENAI_URL",
    "DEFAULT_OPENROUTER_URL",
    "TINY_PROBE_PNG",
    "LocalRuntimeInfo",
    "VisionGroundResult",
    "call_text_or_vision_qa",
    "call_vision_grounder",
    "probe_local_runtimes",
    "probe_vision_capability",
]
