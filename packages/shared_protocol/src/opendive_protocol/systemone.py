"""Gate S (S4/S4b) verified `/v1/systemone` request builder and response normalizer.

Supports all four OpenDive System-1 providers:
- Cloudflare Workers AI (`@cf/cloudflare/clef-flash`, `@cf/cloudflare/clef-omni`)
- TypeSafe Direct (`/v1/systemone`, `jev-1.14.0`)
- OpenRouter (`/api/v1/decisions`, `typesafe/jev-1.14`)
- Local `llama-server` (`>=b11671` / `b12977`) & Ollama (`>=0.35.1`)
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, model_validator

from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import StrictProtocolModel

MAX_CHOICE_CRITERIA = 20
OOS_CHOICE_KEY = "other_or_unclear"

SystemOneProvider = Literal["direct", "cloudflare", "typesafe", "openrouter", "local_llama"]

DEFAULT_INTENT_CRITERIA: dict[str, str] = {
    "open_app_or_url": "Launch, open, or switch focus to an installed application or website",
    "web_search": "Search a website or search engine for a specific query",
    "window_or_media": (
        "Control audio volume, mute/unmute, play/pause/skip media, or manage/tile windows"
    ),
    "clipboard_action": "Copy, cut, paste, read, transform, or search clipboard contents",
    "dictate_text": "Dictate or type user-spoken text into the currently focused text field",
    "multi_step_task": (
        "Interact with UI elements, create/edit notes or files, delete files, send "
        "emails/messages, submit forms/payments, or execute multi-step workflows across "
        "apps or browser"
    ),
    "question_or_chat": (
        "Answer a question about what is on screen or general knowledge without changing UI"
    ),
    "other_or_unclear": (
        "Casual third-party background chatter, non-directed conversation, or unintelligible filler"
    ),
}

DEFAULT_RISK_CRITERIA: list[str] = [
    "Safe read-only, media control, Q&A, or app/URL launch",
    "Modifies local state or types text reversibly inside a local app",
    (
        "Sends external messages/posts, deletes files, runs mutating shell commands, "
        "submits forms/payments, or changes OS settings"
    ),
]


class NoulQuestion(StrictProtocolModel):
    """Binary probability question (`noul`) using only `type` and `instructions`."""

    type: Literal["noul"] = "noul"
    instructions: str = Field(min_length=1)
    criteria: dict[str, str] | None = None


class ChoiceQuestion(StrictProtocolModel):
    """Discrete classification question using `criteria` (<=20 keys + `other_or_unclear`)."""

    type: Literal["choice"] = "choice"
    instructions: str = Field(min_length=1)
    criteria: dict[str, str] = Field(min_length=2)

    @model_validator(mode="after")
    def _validate_choice_invariants(self) -> ChoiceQuestion:
        if len(self.criteria) > MAX_CHOICE_CRITERIA:
            msg = f"Choice question exceeds max {MAX_CHOICE_CRITERIA} criteria keys"
            raise ValueError(msg)
        if OOS_CHOICE_KEY not in self.criteria:
            msg = f"Choice question criteria must include '{OOS_CHOICE_KEY}'"
            raise ValueError(msg)
        return self


class ScoreQuestion(StrictProtocolModel):
    """Ordinal scoring question using an ordered list of `criteria`."""

    type: Literal["score"] = "score"
    instructions: str = Field(min_length=1)
    criteria: list[str] = Field(min_length=2)


class ChoiceResult(StrictProtocolModel):
    """Normalized System-1 `choice` answer with parser-derived top1/top2/margin."""

    choice: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    top1_prob: float = Field(ge=0.0, le=1.0)
    top2_prob: float = Field(ge=0.0, le=1.0)
    margin: float = Field(ge=0.0, le=1.0)


class ScoreResult(StrictProtocolModel):
    """Normalized System-1 `score` answer across dict and list probability formats."""

    score: float = Field(ge=0.0)
    level_index: int = Field(ge=0)
    probabilities: list[float] = Field(min_length=1)


class SystemOneUsage(StrictProtocolModel):
    """Token and latency telemetry reported by a System-1 provider."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)


class SystemOneResult(StrictProtocolModel):
    """Canonical normalized output from any `/v1/systemone` provider."""

    model: str = ""
    provider: str = ""
    noul_answers: dict[str, float] = Field(default_factory=dict)
    choice_answers: dict[str, ChoiceResult] = Field(default_factory=dict)
    score_answers: dict[str, ScoreResult] = Field(default_factory=dict)
    usage: SystemOneUsage = Field(default_factory=SystemOneUsage)

    @property
    def is_directed_command(self) -> float | None:
        return self.noul_answers.get("is_directed_command")

    @property
    def has_arguments(self) -> float | None:
        return self.noul_answers.get("has_arguments")

    @property
    def needs_tier2_agent(self) -> float | None:
        return self.noul_answers.get("needs_tier2_agent")

    @property
    def intent(self) -> ChoiceResult | None:
        return self.choice_answers.get("intent")

    @property
    def risk_level(self) -> ScoreResult | None:
        return self.score_answers.get("risk_level")


def default_systemone_questions() -> dict[str, NoulQuestion | ChoiceQuestion | ScoreQuestion]:
    """Return the S4b-verified 5-question OpenDive routing contract."""
    return {
        "is_directed_command": NoulQuestion(
            instructions=(
                "Is the user giving a direct command, polite request ('can you...', 'could you...', "
                "'please...'), dictation request, or question to the desktop assistant (including "
                "commands like 'dictate', 'open', 'scroll', 'search', 'delete', 'send', 'copy', "
                "or questions) rather than casual third-party conversation, quoted/reported speech "
                "('he said...', 'she told me...'), or filler?"
            ),
        ),
        "intent": ChoiceQuestion(
            instructions="Select the user's primary desktop action or intent.",
            criteria=dict(DEFAULT_INTENT_CRITERIA),
        ),
        "has_arguments": NoulQuestion(
            instructions=(
                "Does the utterance include a free-form parameter such as a search query, "
                "filename, URL, or dictated text?"
            ),
        ),
        "needs_tier2_agent": NoulQuestion(
            instructions=(
                "Does fulfilling this request require inspecting UI elements, reading "
                "page/window contents, or performing clicks/typing inside an app?"
            ),
        ),
        "risk_level": ScoreQuestion(
            instructions="Rate the destructive or external impact of executing this command.",
            criteria=list(DEFAULT_RISK_CRITERIA),
        ),
    }


def build_systemone_request(
    state: ContextProbe,
    model: str,
    provider: str = "direct",
) -> dict[str, Any]:
    """Build a verified `/v1/systemone` JSON payload using `"criteria"` exclusively.

    Cloudflare Workers AI rejects `criteria` on `noul` questions, so `criteria`
    is always omitted for `noul` when `provider == "cloudflare"` (and omitted
    by default across all providers unless explicitly supplied).
    """
    if not model.strip():
        msg = "System-1 request requires a non-empty model identifier"
        raise ValueError(msg)

    questions_payload: dict[str, dict[str, Any]] = {}
    for q_name, question in default_systemone_questions().items():
        if isinstance(question, NoulQuestion):
            q_dict: dict[str, Any] = {
                "type": "noul",
                "instructions": question.instructions,
            }
            if provider != "cloudflare" and question.criteria is not None:
                q_dict["criteria"] = dict(question.criteria)
            questions_payload[q_name] = q_dict
        elif isinstance(question, ChoiceQuestion):
            questions_payload[q_name] = {
                "type": "choice",
                "instructions": question.instructions,
                "criteria": dict(question.criteria),
            }
        else:
            questions_payload[q_name] = {
                "type": "score",
                "instructions": question.instructions,
                "criteria": list(question.criteria),
            }

    state_payload: dict[str, Any] = {
        "utterance": state.utterance,
        "trigger_source": str(state.trigger_source),
        "os": state.os,
        "session_type": state.session_type,
        "active_app": state.active_app,
        "active_window_title": state.active_window_title,
        "recent_actions": list(state.recent_actions),
    }
    if state.active_url is not None:
        state_payload["active_url"] = state.active_url

    return {
        "model": model,
        "state": state_payload,
        "questions": questions_payload,
    }


def _validate_prob(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"Invalid probability for '{label}': expected number, got {type(value).__name__}"
        raise ValueError(msg)
    prob = float(value)
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        msg = f"Probability out of [0, 1] for '{label}': {prob}"
        raise ValueError(msg)
    return prob


def _parse_choice(q_name: str, entry: dict[str, Any]) -> ChoiceResult:
    raw_probs = entry.get("probabilities")
    if not isinstance(raw_probs, dict) or not raw_probs:
        msg = f"Choice answer '{q_name}' requires a non-empty 'probabilities' mapping"
        raise ValueError(msg)

    probs: dict[str, float] = {
        str(key): _validate_prob(val, f"{q_name}.probabilities.{key}")
        for key, val in raw_probs.items()
    }
    ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    top1_key, top1_prob = ranked[0]
    top2_prob = ranked[1][1] if len(ranked) >= 2 else 0.0
    margin = max(0.0, top1_prob - top2_prob)

    raw_choice = entry.get("choice")
    choice = str(raw_choice) if raw_choice is not None else top1_key
    if choice not in probs:
        msg = f"Choice answer '{q_name}' selected '{choice}', which is not in probabilities"
        raise ValueError(msg)

    raw_conf = entry.get("confidence")
    confidence = (
        _validate_prob(raw_conf, f"{q_name}.confidence") if raw_conf is not None else top1_prob
    )
    return ChoiceResult(
        choice=choice,
        confidence=confidence,
        probabilities=probs,
        top1_prob=top1_prob,
        top2_prob=top2_prob,
        margin=margin,
    )


def _parse_score_probabilities(q_name: str, raw_probs: Any) -> list[float]:
    if isinstance(raw_probs, list):
        if not raw_probs:
            msg = f"Score answer '{q_name}' has empty probabilities list"
            raise ValueError(msg)
        return [_validate_prob(val, f"{q_name}.probabilities[{i}]") for i, val in enumerate(raw_probs)]

    if isinstance(raw_probs, dict):
        if not raw_probs:
            msg = f"Score answer '{q_name}' has empty probabilities mapping"
            raise ValueError(msg)
        indexed: list[tuple[int, float]] = []
        for raw_key, val in raw_probs.items():
            try:
                idx = int(str(raw_key))
            except ValueError as exc:
                msg = f"Score answer '{q_name}' has non-integer probability key: {raw_key!r}"
                raise ValueError(msg) from exc
            if idx < 0:
                msg = f"Score answer '{q_name}' has negative probability key: {idx}"
                raise ValueError(msg)
            indexed.append((idx, _validate_prob(val, f"{q_name}.probabilities[{idx}]")))
        indexed.sort(key=lambda pair: pair[0])
        return [prob for _, prob in indexed]

    msg = f"Score answer '{q_name}' requires 'probabilities' as dict or list"
    raise ValueError(msg)


def _parse_score(q_name: str, entry: dict[str, Any]) -> ScoreResult:
    probs = _parse_score_probabilities(q_name, entry.get("probabilities"))
    level_index = max(range(len(probs)), key=lambda idx: probs[idx])

    raw_score = entry.get("score")
    if raw_score is None:
        score = sum(idx * prob for idx, prob in enumerate(probs))
    else:
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            msg = f"Score answer '{q_name}' has invalid score value: {raw_score!r}"
            raise ValueError(msg)
        score = float(raw_score)
        if not math.isfinite(score) or score < 0.0:
            msg = f"Score answer '{q_name}' score must be finite and >= 0: {score}"
            raise ValueError(msg)

    return ScoreResult(score=score, level_index=level_index, probabilities=probs)


def _parse_usage(raw_usage: Any) -> SystemOneUsage:
    if not isinstance(raw_usage, dict):
        return SystemOneUsage()
    prompt_tokens = int(raw_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(raw_usage.get("completion_tokens", 0) or 0)
    total_tokens = int(raw_usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    raw_latency = raw_usage.get("latency_ms")
    latency_ms = (
        float(raw_latency)
        if isinstance(raw_latency, (int, float)) and not isinstance(raw_latency, bool)
        else None
    )
    return SystemOneUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )


def normalize_systemone_response(
    raw: dict[str, Any],
    *,
    provider: str = "",
) -> SystemOneResult:
    """Normalize any provider's `/v1/systemone` response into `SystemOneResult`.

    Handles:
    - Cloudflare `{"success": true, "result": {...}}` wrapper unwrapping
    - `noul` as either `{"type": "noul", "noul": float}` or scalar `float`
    - `choice` top1/top2/margin recomputation strictly from `probabilities`
    - `score.probabilities` as either `dict[str, float]` or `list[float]`
    """
    if not isinstance(raw, dict):
        msg = f"System-1 response must be a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)

    detected_provider = provider
    payload: dict[str, Any] = raw
    if "success" in raw:
        if raw.get("success") is not True:
            errors = raw.get("errors")
            msg = f"Cloudflare System-1 request failed: {errors!r}"
            raise ValueError(msg)
        inner = raw.get("result")
        if not isinstance(inner, dict):
            msg = "Cloudflare System-1 envelope missing object 'result'"
            raise ValueError(msg)
        payload = inner
        if not detected_provider:
            detected_provider = "cloudflare"

    answers = payload.get("answers")
    if not isinstance(answers, dict) or not answers:
        msg = "System-1 response missing non-empty 'answers' object"
        raise ValueError(msg)

    noul_answers: dict[str, float] = {}
    choice_answers: dict[str, ChoiceResult] = {}
    score_answers: dict[str, ScoreResult] = {}

    for q_name, entry in answers.items():
        if isinstance(entry, (int, float)) and not isinstance(entry, bool):
            noul_answers[q_name] = _validate_prob(entry, q_name)
            continue

        if not isinstance(entry, dict):
            msg = f"Unsupported answer payload for '{q_name}': {type(entry).__name__}"
            raise ValueError(msg)

        kind = entry.get("type")
        if kind == "noul" or (kind is None and "noul" in entry):
            if "noul" not in entry:
                msg = f"Noul answer '{q_name}' missing 'noul' probability"
                raise ValueError(msg)
            noul_answers[q_name] = _validate_prob(entry["noul"], q_name)
        elif kind == "choice" or (kind is None and "choice" in entry):
            choice_answers[q_name] = _parse_choice(q_name, entry)
        elif kind == "score" or (kind is None and "score" in entry):
            score_answers[q_name] = _parse_score(q_name, entry)
        else:
            msg = f"Unrecognized System-1 answer type for '{q_name}': {kind!r}"
            raise ValueError(msg)

    model_name = str(payload.get("model") or raw.get("model") or "")
    usage = _parse_usage(payload.get("usage"))
    return SystemOneResult(
        model=model_name,
        provider=detected_provider,
        noul_answers=noul_answers,
        choice_answers=choice_answers,
        score_answers=score_answers,
        usage=usage,
    )
