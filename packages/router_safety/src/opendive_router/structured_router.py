"""Universal thin-HTTP ``structured:<provider>`` Tier-1 router & offline heuristic decider.

Allows ANY standard BYOM chat endpoint (OpenAI, Anthropic, Gemini, Ollama, LM Studio,
vLLM, Groq, OpenRouter, DeepSeek) to serve as OpenDive's Tier-1 System-1 router without
requiring a specialized ``/v1/systemone`` server, backed by a strict 2.5 s timeout and
an offline deterministic ``LocalHeuristicDecider`` fallback.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx

from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import ModelThresholds
from opendive_protocol.systemone import (
    DEFAULT_INTENT_CRITERIA,
    OOS_CHOICE_KEY,
    ChoiceResult,
    ScoreResult,
    SystemOneResult,
)
from opendive_router.safety_gate import is_destructive_utterance
from opendive_router.systemone_client import SystemOneCallOutcome, SystemOneError

INTENT_CHOICES: tuple[str, ...] = tuple(DEFAULT_INTENT_CRITERIA.keys())

DEFAULT_STRUCTURED_TIMEOUT_S = 2.5
DEFAULT_THRESHOLDS = ModelThresholds(directed_min=0.70, choice_min=0.70, margin_min=0.15)

_QUESTION_START_RE = re.compile(
    r"(?i)^(?:what|whats|what's|who|where|when|why|how|which|can you see|is there|tell me|read|summarize|explain)\b"
)
_DICTATE_START_RE = re.compile(r"(?i)^(?:dictate|type this|write down|start dictating)\b")
_SEARCH_START_RE = re.compile(r"(?i)^(?:search|look up|google|find online)\b")
_SECRET_ENV_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_PAID_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "TYPESAFE_API_KEY",
    "OPENDIVE_MCP_TOKEN",
)

STRUCTURED_ROUTER_PROMPT = (
    "Classify the user's desktop command into strict JSON only (no prose/markdown):\n"
    '{"is_directed_command": 0.0-1.0, '
    '"intent": one of ' + json.dumps(list(INTENT_CHOICES)) + ", "
    '"intent_prob": 0.0-1.0, '
    '"needs_tier2_agent": 0.0-1.0, '
    '"risk_level": "green"|"yellow"|"red"}.\n'
    "Use question_or_chat for screen Q&A or general questions; multi_step_task for clicking, "
    "typing into apps, scrolling, or multi-step UI tasks; other_or_unclear for background noise."
)


_SECRET_PATTERN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-(?:ant-|proj-|or-v1-)?[0-9A-Za-z_-]{20,}|gh[pou]_[0-9A-Za-z]{20,}|gsk_[0-9A-Za-z]{20,})\b"
)


def scrub_secrets(text: str, env: Mapping[str, str] | None = None) -> str:
    """Scrub known API key env values and common provider token patterns from errors and logs."""
    if not text:
        return text
    source = os.environ if env is None else env
    cleaned = text
    for key_name in _SECRET_ENV_KEYS:
        val = source.get(key_name, "").strip()
        if len(val) >= 8 and val in cleaned:
            cleaned = cleaned.replace(val, f"[REDACTED:{key_name}]")
    return _SECRET_PATTERN_RE.sub("[REDACTED:API_KEY]", cleaned)


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Structured router response did not contain a JSON object")
    loaded = json.loads(text[start : end + 1])
    if not isinstance(loaded, dict):
        raise ValueError("Structured router JSON must be an object")
    return loaded


def _result_from_structured_payload(payload: Mapping[str, Any], probe: ContextProbe) -> SystemOneResult:
    directed = float(payload.get("is_directed_command", 0.92))
    directed = min(max(directed, 0.0), 1.0)
    raw_intent = str(payload.get("intent", "multi_step_task")).strip()
    intent_choice = raw_intent if raw_intent in INTENT_CHOICES else OOS_CHOICE_KEY
    top1 = float(payload.get("intent_prob", 0.90))
    top1 = min(max(top1, 0.0), 1.0)
    second = round(max(0.0, 1.0 - top1), 4)
    probs = {intent_choice: top1, OOS_CHOICE_KEY: second}
    if intent_choice == OOS_CHOICE_KEY:
        probs = {OOS_CHOICE_KEY: top1, "multi_step_task": second}
    needs_tier2 = float(
        payload.get("needs_tier2_agent", 0.9 if intent_choice == "multi_step_task" else 0.1)
    )
    needs_tier2 = min(max(needs_tier2, 0.0), 1.0)

    raw_risk = str(payload.get("risk_level", "green")).strip().lower()
    destructive, _ = is_destructive_utterance(probe.utterance)
    if destructive or raw_risk == "red":
        risk_idx, risk_score = 2, 2.0
    elif raw_risk == "yellow":
        risk_idx, risk_score = 1, 1.0
    else:
        risk_idx, risk_score = 0, 0.0

    return SystemOneResult(
        noul_answers={
            "is_directed_command": directed,
            "needs_tier2_agent": needs_tier2,
        },
        choice_answers={
            "intent": ChoiceResult(
                choice=intent_choice,
                probabilities=probs,
                top1_prob=top1,
                top2_prob=second,
                margin=max(0.0, top1 - second),
                confidence=top1,
            ),
        },
        score_answers={
            "risk_level": ScoreResult(
                score=risk_score,
                level_index=risk_idx,
                probabilities=[1.0 if risk_idx == i else 0.0 for i in range(3)],
            ),
        },
    )


class LocalHeuristicDecider:
    """Zero-network deterministic fallback decider when no cloud/local router responds."""

    def classify(self, probe: ContextProbe) -> SystemOneResult:
        text = probe.utterance.strip()
        destructive, _ = is_destructive_utterance(text)
        if not text:
            intent = OOS_CHOICE_KEY
            directed, top1, needs_t2 = 0.0, 0.0, 0.0
        elif _DICTATE_START_RE.search(text):
            intent, directed, top1, needs_t2 = "dictate_text", 0.95, 0.92, 0.0
        elif _QUESTION_START_RE.search(text) or text.endswith("?"):
            intent, directed, top1, needs_t2 = "question_or_chat", 0.95, 0.92, 0.2
        elif _SEARCH_START_RE.search(text):
            intent, directed, top1, needs_t2 = "web_search", 0.92, 0.88, 0.3
        else:
            intent, directed, top1, needs_t2 = "multi_step_task", 0.92, 0.90, 0.95

        risk_idx = 2 if destructive else 0
        return SystemOneResult(
            noul_answers={
                "is_directed_command": directed,
                "needs_tier2_agent": needs_t2,
            },
            choice_answers={
                "intent": ChoiceResult(
                    choice=intent,
                    probabilities={intent: top1, OOS_CHOICE_KEY: round(1.0 - top1, 4)},
                    top1_prob=top1,
                    top2_prob=round(1.0 - top1, 4),
                    margin=max(0.0, 2.0 * top1 - 1.0),
                    confidence=top1,
                ),
            },
            score_answers={
                "risk_level": ScoreResult(
                    score=float(risk_idx),
                    level_index=risk_idx,
                    probabilities=[1.0 if risk_idx == i else 0.0 for i in range(3)],
                ),
            },
        )


@dataclass(frozen=True, slots=True)
class StructuredEndpoint:
    """Standard chat-completions / Anthropic endpoint usable as a Tier-1 router."""

    provider: str
    model: str
    url: str
    api_key_env: str | None = None
    wire_format: str = "openai"  # "openai" | "anthropic" | "ollama"
    timeout_s: float = DEFAULT_STRUCTURED_TIMEOUT_S
    disable_thinking: bool = True


class StructuredChatRouter:
    """Tier-1 router using any standard BYOM LLM with automatic offline heuristic fallback."""

    def __init__(
        self,
        endpoints: Sequence[StructuredEndpoint] = (),
        *,
        env: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_heuristic_fallback: bool = True,
    ) -> None:
        self._endpoints = tuple(endpoints)
        self._env = dict(env) if env is not None else os.environ
        self._transport = transport
        self._allow_heuristic_fallback = allow_heuristic_fallback
        self._heuristic = LocalHeuristicDecider()

    @property
    def endpoints(self) -> tuple[StructuredEndpoint, ...]:
        return self._endpoints

    async def route(self, probe: ContextProbe) -> SystemOneCallOutcome:
        attempts: list[dict[str, Any]] = []
        user_msg = (
            f"Active app: {probe.active_app or 'unknown'}\n"
            f"Window: {probe.active_window_title or 'unknown'}\n"
            f"URL: {probe.active_url or 'none'}\n"
            f"Command: {probe.utterance}"
        )
        for ep in self._endpoints:
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if ep.api_key_env:
                key = self._env.get(ep.api_key_env, "").strip()
                if not key:
                    attempts.append({"provider": ep.provider, "model": ep.model, "reason": "missing_api_key"})
                    continue
                if ep.wire_format == "anthropic":
                    headers["x-api-key"] = key
                    headers["anthropic-version"] = "2023-06-01"
                else:
                    headers["Authorization"] = f"Bearer {key}"

            payload: dict[str, Any]
            if ep.wire_format == "anthropic":
                payload = {
                    "model": ep.model,
                    "max_tokens": 200,
                    "temperature": 0.0,
                    "system": STRUCTURED_ROUTER_PROMPT,
                    "messages": [{"role": "user", "content": user_msg}],
                }
            else:
                payload = {
                    "model": ep.model,
                    "temperature": 0.0,
                    "max_tokens": 200,
                    "messages": [
                        {"role": "system", "content": STRUCTURED_ROUTER_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                }
                if ep.wire_format == "ollama" and ep.disable_thinking:
                    payload["think"] = False

            started = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=ep.timeout_s, transport=self._transport) as client:
                    resp = await client.post(ep.url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                attempts.append(
                    {
                        "provider": ep.provider,
                        "model": ep.model,
                        "reason": "timeout" if isinstance(exc, httpx.TimeoutException) else "network_error",
                        "detail": scrub_secrets(str(exc), self._env),
                    }
                )
                continue

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if resp.status_code >= 400:
                attempts.append(
                    {
                        "provider": ep.provider,
                        "model": ep.model,
                        "reason": f"http_{resp.status_code}",
                        "detail": scrub_secrets(resp.text[:240], self._env),
                    }
                )
                continue

            try:
                body = resp.json()
                content = _extract_text_content(body, ep.wire_format)
                parsed = _extract_json_object(content)
                result = _result_from_structured_payload(parsed, probe)
                return SystemOneCallOutcome(
                    result=result,
                    provider=f"structured:{ep.provider}",
                    model=ep.model,
                    thresholds=DEFAULT_THRESHOLDS,
                    latency_ms=elapsed_ms,
                    attempts=attempts,
                )
            except (ValueError, KeyError, TypeError) as exc:
                attempts.append(
                    {"provider": ep.provider, "model": ep.model, "reason": "parse_error", "detail": str(exc)}
                )
                continue

        if self._allow_heuristic_fallback:
            started = time.perf_counter()
            result = self._heuristic.classify(probe)
            return SystemOneCallOutcome(
                result=result,
                provider="local_heuristic",
                model="heuristic-v1",
                thresholds=DEFAULT_THRESHOLDS,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                attempts=attempts,
            )
        raise SystemOneError(f"StructuredChatRouter failed: {attempts}")

    def route_sync(self, probe: ContextProbe) -> SystemOneCallOutcome:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.route(probe))
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.route(probe)).result()


def _extract_text_content(body: Any, wire_format: str) -> str:
    if wire_format == "anthropic" and isinstance(body, dict):
        blocks = body.get("content", [])
        if isinstance(blocks, list):
            parts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
            return "\n".join(parts)
    if isinstance(body, dict):
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message", {})
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
    raise ValueError("Missing text content in structured router response")


__all__ = [
    "DEFAULT_STRUCTURED_TIMEOUT_S",
    "LocalHeuristicDecider",
    "StructuredChatRouter",
    "StructuredEndpoint",
    "scrub_secrets",
]
