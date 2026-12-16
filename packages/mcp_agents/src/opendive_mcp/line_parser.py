"""Streaming line-delimited action parser (Freefall LineParser pattern) & BYOM endpoint builder."""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Mapping

from opendive_mcp.byom import (
    DEFAULT_ANTHROPIC_URL,
    DEFAULT_DEEPSEEK_URL,
    DEFAULT_GEMINI_URL,
    DEFAULT_GROQ_URL,
    DEFAULT_LMSTUDIO_BASE,
    DEFAULT_OLLAMA_BASE,
    DEFAULT_OPENAI_URL,
    DEFAULT_OPENROUTER_URL,
    LocalRuntimeInfo,
    probe_local_runtimes,
)
from opendive_mcp.planner_llm import (
    DEFAULT_LOCAL_CHAT_URL,
    PlannerProviderEndpoint,
    PlannerStep,
)
from opendive_protocol.config import OpenDiveConfig
from opendive_router.safety_gate import check_name_floor_override, is_denied_shell_text

_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s*")


def parse_dsl_line(raw_line: str) -> PlannerStep | None:
    """Parse one plain-text DSL command or JSONL object into a validated ``PlannerStep``."""
    line = raw_line.strip()
    if not line or line.startswith(("#", "//", "```")):
        return None
    if line.startswith("{") and line.endswith("}"):
        try:
            return PlannerStep.model_validate(json.loads(line))
        except Exception:
            return None

    line = _LINE_PREFIX_RE.sub("", line).strip()
    if not line:
        return None
    try:
        tokens = shlex.split(line)
    except ValueError:
        tokens = line.split()
    if not tokens:
        return None

    verb = tokens[0].lower()
    rest = tokens[1:]

    if verb in {"click", "tap", "focus"} and rest:
        target = rest[0]
        label = " ".join(rest[1:]) if len(rest) > 1 else ""
        return PlannerStep(
            action="click",
            target_ref=target,
            reasoning=label or f"click {target}",
            is_destructive_ui=check_name_floor_override(label or target),
        )

    if verb == "press" and rest:
        if rest[0].startswith("#"):
            target = rest[0]
            label = " ".join(rest[1:])
            return PlannerStep(
                action="click",
                target_ref=target,
                reasoning=label or f"press {target}",
                is_destructive_ui=check_name_floor_override(label or target),
            )
        combo = " ".join(rest)
        return PlannerStep(action="press", text=combo, reasoning=f"press {combo}")

    if verb == "type" and rest:
        if rest[0].startswith("#") and len(rest) >= 2:
            target_ref: str | None = rest[0]
            text = " ".join(rest[1:])
        else:
            target_ref = None
            text = " ".join(rest)
        return PlannerStep(
            action="type",
            target_ref=target_ref,
            text=text,
            reasoning=f"type into {target_ref or 'focused'}",
            is_destructive_ui=is_denied_shell_text(text),
        )

    if verb == "scroll":
        direction = " ".join(rest) if rest else "down"
        return PlannerStep(action="scroll", text=direction, reasoning=f"scroll {direction}")

    if verb in {"navigate", "open", "goto"} and rest:
        return PlannerStep(action="navigate", text=rest[0], reasoning=f"navigate {rest[0]}")

    if verb in {"vision", "vision_fallback", "inspect"}:
        desc = " ".join(rest) if rest else "target element"
        return PlannerStep(action="vision_fallback", text=desc, reasoning=f"vision {desc}")

    if verb in {"point", "highlight"} and rest:
        target = rest[0]
        label = " ".join(rest[1:]) if len(rest) > 1 else target
        return PlannerStep(action="ask_user", target_ref=target, text=label, reasoning=f"point {target}")

    if verb in {"ask", "ask_user", "say"}:
        msg = " ".join(rest) if rest else ""
        return PlannerStep(action="ask_user", text=msg, reasoning="ask_user")

    if verb == "done":
        msg = " ".join(rest) if rest else "Done"
        return PlannerStep(action="done", text=msg, reasoning=msg)

    return None


class LineActionParser:
    """Incremental newline-delimited parser for overlapped streaming planner dispatch."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[PlannerStep]:
        if not chunk:
            return []
        self._buf += chunk
        steps: list[PlannerStep] = []
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            step = parse_dsl_line(raw_line)
            if step is not None:
                steps.append(step)
        return steps

    def flush(self) -> list[PlannerStep]:
        if not self._buf.strip():
            self._buf = ""
            return []
        step = parse_dsl_line(self._buf)
        self._buf = ""
        return [step] if step is not None else []


def build_byom_planner_endpoints(
    config: OpenDiveConfig,
    *,
    env: Mapping[str, str] | None = None,
    runtimes: list[LocalRuntimeInfo] | None = None,
    probe_local: bool = False,
) -> list[PlannerProviderEndpoint]:
    """Build ordered thin-HTTP BYOM planner endpoints (explicit BYOM -> local -> cloud)."""
    source = os.environ if env is None else env
    endpoints: list[PlannerProviderEndpoint] = []
    seen: set[tuple[str, str]] = set()

    def _add(ep: PlannerProviderEndpoint) -> None:
        key = (ep.url, ep.model)
        if key not in seen:
            seen.add(key)
            endpoints.append(ep)

    # 1. Explicit user BYOM selection in RouterConfig.
    byom_p = (config.router.byom_provider or "").strip().lower()
    byom_m = (config.router.byom_model or "").strip()
    byom_u = (config.router.byom_base_url or "").strip().rstrip("/")
    if byom_p and byom_m:
        if byom_p == "openai":
            _add(PlannerProviderEndpoint(name="openai", kind="paid_no_training", model=byom_m, url=byom_u or DEFAULT_OPENAI_URL, api_key_env="OPENAI_API_KEY"))
        elif byom_p == "anthropic":
            _add(PlannerProviderEndpoint(name="anthropic", kind="paid_no_training", model=byom_m, url=byom_u or DEFAULT_ANTHROPIC_URL, api_key_env="ANTHROPIC_API_KEY", extra_headers={"x-opendive-wire": "anthropic"}))
        elif byom_p == "gemini":
            _add(PlannerProviderEndpoint(name="gemini", kind="paid_no_training", model=byom_m, url=byom_u or DEFAULT_GEMINI_URL, api_key_env="GEMINI_API_KEY"))
        elif byom_p == "ollama":
            base = byom_u or source.get("OLLAMA_HOST", DEFAULT_OLLAMA_BASE).strip().rstrip("/")
            url = base if base.endswith("/chat/completions") else f"{base}/v1/chat/completions"
            extra: dict[str, str] = {"x-opendive-wire": "ollama"} if config.router.ollama_disable_thinking else {}
            _add(PlannerProviderEndpoint(name="ollama", kind="local", model=byom_m, url=url, timeout_s=20.0, extra_headers=extra))
        elif byom_p in {"lm_studio", "vllm"}:
            base = byom_u or source.get("LM_STUDIO_URL", DEFAULT_LMSTUDIO_BASE).strip().rstrip("/")
            url = base if base.endswith("/chat/completions") else f"{base}/v1/chat/completions"
            _add(PlannerProviderEndpoint(name=byom_p, kind="local", model=byom_m, url=url, timeout_s=20.0))

    # 2. Local runtimes (discovered Ollama / LM Studio + llama-server).
    detected = runtimes if runtimes is not None else (probe_local_runtimes(env=source) if probe_local else [])
    for rt in detected:
        if not rt.reachable or not rt.models:
            continue
        extra_hdrs: dict[str, str] = (
            {"x-opendive-wire": "ollama"}
            if rt.runtime == "ollama" and config.router.ollama_disable_thinking
            else {}
        )
        _add(
            PlannerProviderEndpoint(
                name=rt.runtime,
                kind="local",
                model=rt.models[0],
                url=rt.chat_url,
                timeout_s=20.0,
                extra_headers=extra_hdrs,
            )
        )

    # 3. Standard env-configured cloud BYOM providers.
    if source.get("OPENAI_API_KEY", "").strip():
        _add(PlannerProviderEndpoint(name="openai", kind="paid_no_training", model="gpt-4o-mini", url=DEFAULT_OPENAI_URL, api_key_env="OPENAI_API_KEY"))
    if source.get("ANTHROPIC_API_KEY", "").strip():
        _add(PlannerProviderEndpoint(name="anthropic", kind="paid_no_training", model="claude-3-5-haiku-latest", url=DEFAULT_ANTHROPIC_URL, api_key_env="ANTHROPIC_API_KEY", extra_headers={"x-opendive-wire": "anthropic"}))
    if source.get("GEMINI_API_KEY", "").strip():
        _add(PlannerProviderEndpoint(name="gemini", kind="paid_no_training", model="gemini-2.5-flash-lite", url=DEFAULT_GEMINI_URL, api_key_env="GEMINI_API_KEY"))

    # 4. Existing OpenDive defaults (Groq 8K TPM, OpenRouter, Gemini paid, DeepSeek, then local llama-server fallback).
    # Put real instruction-following planner LLMs ahead of Kev-4B (which is a compact System-1 classifier).
    _add(PlannerProviderEndpoint(name="groq_free", kind="groq", model="llama-3.3-70b-versatile", url=DEFAULT_GROQ_URL, api_key_env="GROQ_API_KEY", tpm_limit=8000))
    _add(PlannerProviderEndpoint(name="openrouter_free", kind="openrouter_free", model="meta-llama/llama-3.3-70b-instruct:free", url=DEFAULT_OPENROUTER_URL, api_key_env="OPENROUTER_API_KEY"))
    _add(PlannerProviderEndpoint(name="gemini_paid", kind="paid_no_training", model="gemini-2.5-flash-lite", url=DEFAULT_GEMINI_URL, api_key_env="GEMINI_PAID_API_KEY"))
    _add(PlannerProviderEndpoint(name="deepseek", kind="paid_no_training", model="deepseek-chat", url=DEFAULT_DEEPSEEK_URL, api_key_env="DEEPSEEK_API_KEY"))
    _add(PlannerProviderEndpoint(name="local_llama", kind="local", model=config.router.local_model, url=DEFAULT_LOCAL_CHAT_URL, timeout_s=15.0))
    return endpoints


__all__ = [
    "LineActionParser",
    "build_byom_planner_endpoints",
    "parse_dsl_line",
]
