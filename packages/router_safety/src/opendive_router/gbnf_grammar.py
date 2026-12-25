"""Flat pre-compiled GBNF grammar builder for Layer 1 compact CommandForm (zero `tools` collision)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

MAX_TAIL_HINT_TOKENS: int = 80
COMPACT_GBNF_KEYS: tuple[str, ...] = ("a", "r", "t", "w", "m", "d", "s", "q")

_ACTION_LITERALS: tuple[str, ...] = (
    "click", "nav", "app", "focus", "tab", "close_other", "close_tab", "new_tab",
    "type", "scroll", "yt", "media", "vol", "dictate", "qa", "vis", "ask", "cancel", "noop",
)
_METHOD_LITERALS: tuple[str, ...] = (
    "bridge", "bb", "os", "vis", "v", "qa", "ctrl", "ctl",
    "browser_bridge", "os_adapter", "vision", "control",
)
_DIRECTION_LITERALS: tuple[str, ...] = ("up", "down", "left", "right", "top", "bottom")
_SAFE_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9_.:#-]{1,48}$")
_PURE_INT_RE = re.compile(r"^[0-9]{1,8}$")


def _gbnf_json_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"\\"{escaped}\\""'


def _gbnf_alt(literals: Sequence[str]) -> str:
    return " | ".join(_gbnf_json_string(v) for v in literals)


def sanitize_target_ids(target_ids: Sequence[str | int]) -> tuple[str, ...]:
    """Deduplicate and strictly allowlist visible `dom_map.js` / UIA target IDs."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in target_ids:
        if isinstance(raw, bool):
            continue
        text = str(raw).strip()
        if text and text not in seen and _SAFE_TARGET_ID_RE.fullmatch(text):
            seen.add(text)
            cleaned.append(text)
    return tuple(cleaned)


_ACTION_LITERAL_SET: frozenset[str] = frozenset(_ACTION_LITERALS)


def sanitize_allowed_actions(allowed_actions: Sequence[str] | None) -> tuple[str, ...]:
    """Return deduplicated allowlisted actions, always keeping ``vis`` for safe abstention."""
    if not allowed_actions:
        return _ACTION_LITERALS
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in allowed_actions:
        act = str(raw).strip().lower()
        if act in _ACTION_LITERAL_SET and act not in seen:
            seen.add(act)
            cleaned.append(act)
    if "vis" not in seen:
        cleaned.append("vis")
    return tuple(cleaned)


@lru_cache(maxsize=256)
def _compile_command_form_gbnf(
    sanitized_ids: tuple[str, ...],
    actions: tuple[str, ...] = _ACTION_LITERALS,
) -> str:
    if sanitized_ids:
        id_alts: list[str] = []
        for tid in sanitized_ids:
            id_alts.append(_gbnf_json_string(tid))
            if _PURE_INT_RE.fullmatch(tid):
                id_alts.append(f'"{tid}"')
        target_rule = " | ".join(id_alts)
        r_opt = '( ",\\"r\\":" target-id )?'
    else:
        target_rule = '"null"'
        r_opt = '""'

    lines = (
        'root ::= "{" "\\"a\\":" action r-opt t-opt w-opt m-opt d-opt s-opt q-opt "}"',
        f"r-opt ::= {r_opt}",
        't-opt ::= ( ",\\"t\\":" short-str )?',
        'w-opt ::= ( ",\\"w\\":" short-str )?',
        'm-opt ::= ( ",\\"m\\":" method )?',
        'd-opt ::= ( ",\\"d\\":" ( direction | short-str ) )?',
        's-opt ::= ( ",\\"s\\":" short-str )?',
        'q-opt ::= ( ",\\"q\\":" short-str )?',
        f"action ::= {_gbnf_alt(actions)}",
        f"method ::= {_gbnf_alt(_METHOD_LITERALS)}",
        f"direction ::= {_gbnf_alt(_DIRECTION_LITERALS)}",
        f"target-id ::= {target_rule}",
        'short-str ::= "\\"" [^"\\\\\\x00-\\x1f]{0,96} "\\""',
    )
    return "\n".join(lines) + "\n"


def build_command_form_gbnf(
    target_ids: Sequence[str] = (),
    *,
    allowed_actions: Sequence[str] | None = None,
) -> str:
    """Return a flat pre-compiled GBNF grammar constraining keys (a,r,t,w,m,d,s,q), actions, and IDs."""
    return _compile_command_form_gbnf(
        sanitize_target_ids(target_ids),
        sanitize_allowed_actions(allowed_actions),
    )


def build_llama_completion_grammar_payload(
    prompt: str,
    *,
    target_ids: Sequence[str] = (),
    allowed_actions: Sequence[str] | None = None,
    n_predict: int = 32,
    cache_prompt: bool = True,
    temperature: float = 0.0,
    stop: Sequence[str] = ("\n",),
    n_probs: int | None = None,
    post_sampling_probs: bool | None = None,
) -> dict[str, Any]:
    """Build a llama-server `/completion` payload with GBNF `grammar` and strictly NO `tools` key."""
    payload: dict[str, Any] = {
        "prompt": prompt,
        "grammar": build_command_form_gbnf(target_ids, allowed_actions=allowed_actions),
        "n_predict": max(1, int(n_predict)),
        "cache_prompt": bool(cache_prompt),
        "temperature": float(temperature),
        "stop": list(stop),
    }
    if n_probs is not None and int(n_probs) > 0:
        payload["n_probs"] = int(n_probs)
    if post_sampling_probs is not None:
        # False returns raw pre-grammar logits so GBNF masking cannot inflate OOD confidence.
        payload["post_sampling_probs"] = bool(post_sampling_probs)
    return payload


def append_tail_skill_hint(base_prefix: str, user_turn: str, planner_hint: str = "") -> str:
    """Append an optional <=80-token hint strictly at the tail without mutating `base_prefix`."""
    clean_hint = " ".join((planner_hint or "").split())
    if len(clean_hint.split()) > MAX_TAIL_HINT_TOKENS:
        raise ValueError(f"planner_hint exceeds {MAX_TAIL_HINT_TOKENS}-token L1 budget")
    if not clean_hint:
        return f"{base_prefix}{user_turn}"
    return f"{base_prefix}{user_turn}\n[SkillHint] {clean_hint}"


def verify_kv_prefix_preserved(base_prefix: str, full_prompt: str) -> bool:
    """Verify `full_prompt` keeps `base_prefix` bit-identical so llama-server KV cache stays hot."""
    if not base_prefix:
        return False
    base_bytes = base_prefix.encode("utf-8")
    full_bytes = full_prompt.encode("utf-8")
    return full_bytes.startswith(base_bytes) and full_prompt.startswith(base_prefix)


__all__ = [
    "COMPACT_GBNF_KEYS",
    "MAX_TAIL_HINT_TOKENS",
    "append_tail_skill_hint",
    "build_command_form_gbnf",
    "build_llama_completion_grammar_payload",
    "sanitize_allowed_actions",
    "sanitize_target_ids",
    "verify_kv_prefix_preserved",
]
