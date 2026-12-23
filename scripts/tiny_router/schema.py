"""Shared prompt format, GBNF validation, and functional scorer for OpenDive's tiny local router."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from opendive_router.gbnf_grammar import build_command_form_gbnf, sanitize_target_ids

ROUTER_SYSTEM_PROMPT = (
    "You are OpenDive's fast local desktop router. Given a voice/text command, active app, "
    "open windows, and the live UI G-Buffer (DOM/OCR/cached icons), output ONE compact JSON object "
    "with keys from (a,r,t,w,m,d,s,q). Use a='vis' whenever the task needs multi-step visual reasoning, "
    "the target is missing from G-Buffer, or you are unsure. Never invent element IDs."
)

VALID_ACTIONS: frozenset[str] = frozenset({
    "click", "nav", "app", "focus", "tab", "close_other", "close_tab", "new_tab",
    "type", "scroll", "yt", "media", "vol", "dictate", "qa", "vis", "ask", "cancel", "noop",
})
_URL_PREFIX_RE = re.compile(r"^https?://", re.I)


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single golden evaluation example with expected compact CommandForm output."""

    case_id: str
    category: str  # direct_nav | direct_os | gbuffer_click | gbuffer_type | icon_cache | abstain_vis
    unseen: bool
    utterance: str
    active_app: str
    open_windows: tuple[str, ...]
    elements: tuple[dict[str, str], ...]
    expected: dict[str, Any]
    accept_vis_fallback: bool = False


def format_user_turn(
    *,
    utterance: str,
    active_app: str,
    open_windows: Sequence[str],
    elements: Sequence[Mapping[str, str]],
) -> str:
    """Render the exact compact user turn shared identically by training and llama-server inference."""
    wins = ", ".join(open_windows[:10]) if open_windows else "none"
    if elements:
        el_lines = [f'{e["id"]} [{e["src"]}:{e["role"]}] "{e["label"]}"' for e in elements[:36]]
        gbuf_block = "\n".join(el_lines)
    else:
        gbuf_block = "none"
    return (
        f"Utterance: {utterance.strip()}\n"
        f"ActiveApp: {active_app or 'unknown'}\n"
        f"OpenWindows: {wins}\n"
        f"GBuffer:\n{gbuf_block}"
    )


def format_qwen3_prompt_for_llama(user_turn: str) -> str:
    """Exact Qwen3 non-thinking ChatML prefix matching ``apply_chat_template(enable_thinking=False)``."""
    return (
        f"<|im_start|>system\n{ROUTER_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_turn}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def canonical_json(obj: Mapping[str, Any]) -> str:
    """Emit compact deterministic JSON ordered by GBNF key order (a,r,t,w,m,d,s,q)."""
    ordered = {k: obj[k] for k in ("a", "r", "t", "w", "m", "d", "s", "q") if k in obj and obj[k] is not None and obj[k] != ""}
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def validate_router_target(obj: Mapping[str, Any], valid_ids: Sequence[str]) -> tuple[bool, str]:
    """Verify a target JSON strictly obeys OpenDive's GBNF action/key/ID contract."""
    act = obj.get("a")
    if not isinstance(act, str) or act not in VALID_ACTIONS:
        return (False, f"invalid action {act!r}")
    allowed_keys = {"a", "r", "t", "w", "m", "d", "s", "q"}
    extra = set(obj.keys()) - allowed_keys
    if extra:
        return (False, f"unexpected keys {sorted(extra)}")
    ref = obj.get("r")
    if ref is not None:
        clean_ids = set(sanitize_target_ids(valid_ids))
        if str(ref) not in clean_ids:
            return (False, f"ref {ref!r} not in visible G-Buffer IDs")
    if act == "nav":
        url = str(obj.get("t") or "")
        if not _URL_PREFIX_RE.match(url):
            return (False, f"nav target must be full http(s) URL, got {url!r}")
    if act in {"click", "type"} and not obj.get("r") and not obj.get("t"):
        return (False, f"{act} requires r or t")
    # Also ensure the GBNF grammar builds cleanly for these IDs.
    _ = build_command_form_gbnf(valid_ids)
    return (True, "")


def _norm(val: Any) -> str:
    return " ".join(str(val or "").strip().lower().split())


def score_prediction(case: EvalCase, pred: Mapping[str, Any] | None) -> tuple[bool, bool]:
    """Return ``(exact_match, false_local)`` for one eval prediction.

    ``false_local`` is True when the ground truth required escalation (``a='vis'``)
    but the model guessed a local action instead of escalating.
    """
    exp = case.expected
    exp_a = _norm(exp.get("a"))
    if not isinstance(pred, Mapping):
        return (False, False)
    pred_a = _norm(pred.get("a"))

    if exp_a == "vis":
        if pred_a == "vis":
            return (True, False)
        return (False, True)

    if pred_a == "vis":
        return (bool(case.accept_vis_fallback), False)
    if pred_a != exp_a:
        return (False, False)

    if exp.get("r") is not None and _norm(pred.get("r")) != _norm(exp.get("r")):
        return (False, False)
    if exp.get("d") is not None and _norm(pred.get("d")) != _norm(exp.get("d")):
        return (False, False)
    if exp.get("t") is not None:
        pt, et = _norm(pred.get("t")), _norm(exp.get("t"))
        if exp_a == "nav":
            if pt.rstrip("/") != et.rstrip("/"):
                return (False, False)
        elif pt != et:
            return (False, False)
    return (True, False)
