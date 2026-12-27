"""Incremental SSE JSON step parser and real-time streaming client for VisualPlannerClient.

Fires Step 1 of a multi-step VLM action batch the exact millisecond its JSON object closes over SSE,
while Steps 2-4 are still generating - cutting Time-To-First-Action (TTFA) on an 8 GB Mac with zero GPUs.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from opendive_mcp import fast_vision as _fv
from opendive_mcp import temporal_vision as _tv
from opendive_mcp import visual_parse as _vp_parse
from opendive_mcp.fast_vision import SomMarker
from opendive_router.structured_router import scrub_secrets

MAX_STREAMED_STEPS = 4


@dataclass(frozen=True, slots=True)
class StreamedStepChunk[StepT]:
    """Single validated step yielded incrementally from an SSE planner stream."""

    step: StepT
    index: int
    provider: str
    model: str
    elapsed_ms: float


class IncrementalStepParser[StepT]:
    """Incremental parser extracting strict, validated JSON action objects as their braces close."""

    def __init__(
        self,
        *,
        step_model: type[StepT],
        som_markers: Mapping[int, SomMarker] | None = None,
        max_steps: int = MAX_STREAMED_STEPS,
    ) -> None:
        self._step_model = step_model
        self._som_markers = som_markers
        self._max_steps = max(1, int(max_steps))
        self._buf: list[str] = []
        self._in_str = False
        self._escape = False
        self._depth = 0
        self._in_obj = False
        self._saw_array = False
        self._emitted_count = 0
        self._raw_all: list[str] = []

    @property
    def emitted_count(self) -> int:
        return self._emitted_count

    @property
    def raw_text(self) -> str:
        return "".join(self._raw_all)

    def _validate_object(self, raw_obj: str) -> StepT:
        data = json.loads(
            raw_obj,
            object_pairs_hook=_vp_parse._unique_json_object,
            parse_constant=_vp_parse._reject_json_constant,
        )
        if not isinstance(data, dict):
            raise ValueError("Expected JSON action object")
        normalized = _vp_parse._normalize_step_payload(_fv.coerce_som_visual_step(data, self._som_markers))
        return self._step_model.model_validate(normalized, strict=True)  # type: ignore[attr-defined]

    def feed(self, delta: str) -> list[StepT]:
        """Feed a streamed text delta and immediately return any newly closed, validated steps."""
        if not delta:
            return []
        self._raw_all.append(delta)
        ready: list[StepT] = []
        for ch in delta:
            if not self._in_obj:
                if ch == "[" and self._emitted_count == 0:
                    self._saw_array = True
                    continue
                if ch == "{":
                    if self._emitted_count >= self._max_steps:
                        raise ValueError("Exceeded maximum of 4 compound actions")
                    self._in_obj = True
                    self._depth = 1
                    self._in_str = False
                    self._escape = False
                    self._buf = ["{"]
                continue

            self._buf.append(ch)
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
                continue

            if ch == '"':
                self._in_str = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth == 0:
                    raw_obj = "".join(self._buf)
                    self._buf = []
                    self._in_obj = False
                    step = self._validate_object(raw_obj)
                    self._emitted_count += 1
                    ready.append(step)
        return ready


def gemini_sse_url(generate_url: str) -> str:
    """Convert a Gemini ``:generateContent`` URL to ``:streamGenerateContent?alt=sse``."""
    base = generate_url.split("?", 1)[0]
    if base.endswith(":generateContent"):
        base = base[: -len(":generateContent")] + ":streamGenerateContent"
    elif not base.endswith(":streamGenerateContent"):
        base = base.rstrip("/") + ":streamGenerateContent"
    return f"{base}?alt=sse"


def _extract_gemini_sse_text(payload_str: str) -> str:
    try:
        body = json.loads(payload_str)
    except json.JSONDecodeError:
        return ""
    return _fv.parse_gemini_native_text(body, strip=False)


def _extract_openai_sse_text(payload_str: str) -> str:
    if payload_str == "[DONE]":
        return ""
    try:
        body = json.loads(payload_str)
    except json.JSONDecodeError:
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
        if isinstance(delta, dict) and isinstance(delta.get("content"), str):
            return delta["content"]
    return ""


async def stream_gemini_native_steps[StepT](
    client: httpx.AsyncClient,
    *,
    endpoint: Any,
    system_prompt: str,
    user_prompt: str,
    screenshot_bytes: bytes,
    image_mime: str,
    step_model: type[StepT],
    som_markers: Mapping[int, SomMarker] | None = None,
    media_resolution: str = "medium",
    compact_dialog: bool = False,
    temporal_frames: Sequence[Any] | None = None,
    prefer_escalation: bool = False,
    t0: float | None = None,
) -> AsyncIterator[StreamedStepChunk[StepT]]:
    """Stream Gemini native SSE chunks and yield each validated ``VisualPlanStep`` on brace close."""
    start = time.perf_counter() if t0 is None else t0
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        **({"x-goog-api-key": endpoint.api_key} if endpoint.api_key else {}),
    }
    active_model, active_url = endpoint.model, endpoint.url
    if prefer_escalation and endpoint.escalation_model and endpoint.escalation_model != endpoint.model:
        active_model = endpoint.escalation_model
        active_url = _fv.gemini_native_url(active_model)
    sse_url = gemini_sse_url(active_url)

    max_tokens = 2048 if _fv.is_gemini_next_gen_model(active_model) else 1024
    if temporal_frames is not None and len(temporal_frames) >= 2:
        payload = _tv.build_multiframe_request(
            temporal_frames, user_prompt, model=active_model, provider="gemini",
            system_prompt=system_prompt, max_output_tokens=max_tokens,
            high_res_now=(media_resolution.lower() == "high"),
            now_som_overlay_fn=lambda _raw: screenshot_bytes,
        )
    else:
        payload = _fv.build_gemini_vision_payload(
            active_model, system_prompt, user_prompt, screenshot_bytes,
            image_mime=image_mime, max_output_tokens=max_tokens,
            media_resolution=media_resolution, compact_dialog=compact_dialog, json_mode=True,
        )

    parser = IncrementalStepParser(step_model=step_model, som_markers=som_markers)
    emitted = 0
    async with client.stream("POST", sse_url, json=payload, headers=headers) as resp:
        if resp.status_code in {401, 403}:
            raw_err = (await resp.aread()).decode("utf-8", errors="ignore")[:240]
            raise PermissionError(scrub_secrets(f"Vision planner HTTP {resp.status_code}: {raw_err}"))
        if resp.status_code >= 400:
            raw_err = (await resp.aread()).decode("utf-8", errors="ignore")[:240]
            raise RuntimeError(scrub_secrets(f"Vision planner HTTP {resp.status_code}: {raw_err}"))
        if "text/event-stream" not in (resp.headers.get("content-type") or "").lower():
            body = json.loads((await resp.aread()).decode("utf-8", errors="ignore") or "{}")
            raw_text = _fv.parse_gemini_native_text(body)
            if raw_text:
                for step in _vp_parse.parse_visual_steps_json(raw_text, step_model=step_model, som_markers=som_markers):
                    yield StreamedStepChunk(
                        step=step, index=emitted, provider=endpoint.provider,
                        model=active_model, elapsed_ms=(time.perf_counter() - start) * 1000.0,
                    )
                    emitted += 1
        else:
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                delta = _extract_gemini_sse_text(data_str)
                if not delta:
                    continue
                for step in parser.feed(delta):
                    yield StreamedStepChunk(
                        step=step,
                        index=emitted,
                        provider=endpoint.provider,
                        model=active_model,
                        elapsed_ms=(time.perf_counter() - start) * 1000.0,
                    )
                    emitted += 1
    if emitted == 0:
        raise ValueError(f"Empty SSE stream from {active_model}")


async def stream_openai_compat_steps[StepT](
    client: httpx.AsyncClient,
    *,
    endpoint: Any,
    payload: dict[str, Any],
    headers: dict[str, str],
    step_model: type[StepT],
    som_markers: Mapping[int, SomMarker] | None = None,
    t0: float | None = None,
) -> AsyncIterator[StreamedStepChunk[StepT]]:
    """Stream OpenAI/OpenRouter-compatible SSE deltas and yield each step as its JSON object closes."""
    start = time.perf_counter() if t0 is None else t0
    stream_payload = {**payload, "stream": True}
    stream_headers = {**headers, "Accept": "text/event-stream"}
    parser = IncrementalStepParser(step_model=step_model, som_markers=som_markers)
    emitted = 0
    async with client.stream("POST", endpoint.url, json=stream_payload, headers=stream_headers) as resp:
        if resp.status_code >= 400:
            raw_err = (await resp.aread()).decode("utf-8", errors="ignore")[:240]
            raise RuntimeError(scrub_secrets(f"Vision planner HTTP {resp.status_code}: {raw_err}"))
        if "text/event-stream" not in (resp.headers.get("content-type") or "").lower():
            body = json.loads((await resp.aread()).decode("utf-8", errors="ignore") or "{}")
            choices = body.get("choices") or []
            raw_text = str(choices[0]["message"].get("content") or "").strip() if choices else ""
            if raw_text:
                for step in _vp_parse.parse_visual_steps_json(raw_text, step_model=step_model, som_markers=som_markers):
                    yield StreamedStepChunk(
                        step=step, index=emitted, provider=endpoint.provider,
                        model=endpoint.model, elapsed_ms=(time.perf_counter() - start) * 1000.0,
                    )
                    emitted += 1
        else:
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                delta = _extract_openai_sse_text(data_str)
                if not delta:
                    continue
                for step in parser.feed(delta):
                    yield StreamedStepChunk(
                        step=step,
                        index=emitted,
                        provider=endpoint.provider,
                        model=endpoint.model,
                        elapsed_ms=(time.perf_counter() - start) * 1000.0,
                    )
                    emitted += 1
    if emitted == 0:
        raise ValueError(f"Empty SSE stream from {endpoint.provider}/{endpoint.model}")


__all__ = [
    "MAX_STREAMED_STEPS",
    "IncrementalStepParser",
    "StreamedStepChunk",
    "gemini_sse_url",
    "stream_gemini_native_steps",
    "stream_openai_compat_steps",
]
