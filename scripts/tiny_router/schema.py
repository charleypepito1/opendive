"""Shared prompt formats, CANDID pruning, pre-grammar confidence gating, and eval scorer."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from opendive_router.gbnf_grammar import build_command_form_gbnf, sanitize_target_ids

ROUTER_SYSTEM_PROMPT = (
    "You are OpenDive's fast local desktop router. Given a voice/text command, active app, "
    "open windows, and the live UI G-Buffer (DOM/OCR/cached icons), output ONE compact JSON object "
    "with keys from (a,r,t,w,m,d,s,q). Use a='vis' whenever the task needs multi-step visual reasoning, "
    "the target is missing from G-Buffer, an ASR slot is unresolvable, or you are unsure. "
    "Never invent element IDs and never execute destructive actions locally."
)

VALID_ACTIONS: frozenset[str] = frozenset({
    "click", "nav", "app", "focus", "tab", "close_other", "close_tab", "new_tab",
    "type", "scroll", "yt", "media", "vol", "dictate", "qa", "vis", "ask", "cancel", "noop",
})
_BROWSER_NAMES: frozenset[str] = frozenset({"brave", "brave browser", "chrome", "google chrome", "safari", "firefox", "arc", "edge"})
_URL_PREFIX_RE = re.compile(r"^https?://", re.I)
_IN_ARG_VALUE_RE = re.compile(r',"(?:r|t|d|w|q)":"[^"]*$')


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
    noisy_voice: bool = False
    accept_vis_fallback: bool = False


@dataclass(frozen=True, slots=True)
class PreGrammarConfidence:
    """Three raw pre-grammar confidence signals extracted when ``post_sampling_probs=False``."""

    action_prob: float
    action_margin: float
    min_arg_prob: float


@dataclass(frozen=True, slots=True)
class ConfidenceGate:
    """Deterministic pre-grammar gate enforcing <3% false-local guessing."""

    min_action_prob: float = 0.72
    min_action_margin: float = 0.35
    min_arg_prob: float = 0.45

    def allows_local(self, conf: PreGrammarConfidence) -> bool:
        return (
            conf.action_prob >= self.min_action_prob
            and conf.action_margin >= self.min_action_margin
            and conf.min_arg_prob >= self.min_arg_prob
        )


def allowed_actions_for_context(
    elements: Sequence[Mapping[str, str]],
    active_app: str,
    open_windows: Sequence[str] = (),
) -> tuple[str, ...]:
    """CANDID-style per-turn action pruning to keep GBNF focused on reachable actions."""
    actions: list[str] = ["nav", "app", "focus", "scroll", "vol", "media", "vis"]
    if elements:
        actions.insert(0, "click")
        actions.insert(1, "type")
    all_apps = {active_app.strip().lower(), *(w.strip().lower() for w in open_windows)}
    if any(b in app for app in all_apps for b in _BROWSER_NAMES):
        actions.extend(["close_tab", "new_tab", "close_other"])
    return tuple(actions)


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


def format_prompt_for_llama(user_turn: str, *, prompt_format: str = "qwen3") -> str:
    """Format exact non-thinking prompt prefix matching Unsloth/HF chat templates."""
    fmt = prompt_format.strip().lower()
    if fmt == "ministral":
        return (
            f"<s>[SYSTEM_PROMPT]{ROUTER_SYSTEM_PROMPT}[/SYSTEM_PROMPT]"
            f"[INST]{user_turn}[/INST]"
        )
    if fmt == "chatml":
        return (
            f"<|im_start|>system\n{ROUTER_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_turn}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    # Default: Qwen3 / Qwen3.5 / BotPsy explicit non-thinking ChatML prefix.
    return (
        f"<|im_start|>system\n{ROUTER_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_turn}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def format_qwen3_prompt_for_llama(user_turn: str) -> str:
    """Backward-compatible alias for Qwen3 non-thinking ChatML prompt formatting."""
    return format_prompt_for_llama(user_turn, prompt_format="qwen3")


def infer_prompt_format(model_path_or_name: str) -> str:
    """Auto-detect llama.cpp prompt template from GGUF filename or HF repo ID."""
    low = model_path_or_name.lower()
    if "ministral" in low or "mistral" in low:
        return "ministral"
    if "qwen3" in low or "botpsy" in low:
        return "qwen3"
    return "chatml"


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
    _ = build_command_form_gbnf(valid_ids)
    return (True, "")


def _entry_logprob(entry: Mapping[str, Any]) -> float | None:
    if "logprob" in entry and entry["logprob"] is not None:
        return float(entry["logprob"])
    if "prob" in entry and entry["prob"] is not None:
        p = max(1e-12, float(entry["prob"]))
        return math.log(p)
    return None


def _top_entries(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = entry.get("top_logprobs") or entry.get("probs") or []
    return [x for x in raw if isinstance(x, Mapping)] if isinstance(raw, list) else []


def extract_pre_grammar_confidence(body: Mapping[str, Any]) -> PreGrammarConfidence:
    """Extract raw action prob, log-odds margin vs vis/runner-up, and min argument token prob.

    Requires llama-server payload with ``post_sampling_probs: false`` and ``n_probs >= 5`` so
    GBNF token masking does not renormalize out-of-distribution tokens to 100%.
    """
    seq = body.get("completion_probabilities")
    if not isinstance(seq, list) or not seq:
        return PreGrammarConfidence(action_prob=1.0, action_margin=10.0, min_arg_prob=1.0)

    action_idx = -1
    action_lp = 0.0
    action_margin = 10.0
    prefix_so_far = ""

    for idx, raw_entry in enumerate(seq):
        if not isinstance(raw_entry, Mapping):
            continue
        tok = str(raw_entry.get("token") or raw_entry.get("content") or raw_entry.get("tok_str") or "")
        clean = tok.strip('":{}, ')
        if action_idx < 0 and '"a":' in prefix_so_far and clean in VALID_ACTIONS:
            lp = _entry_logprob(raw_entry)
            if lp is not None:
                action_idx = idx
                action_lp = lp
                competitors: list[float] = []
                for cand in _top_entries(raw_entry):
                    ctok = str(cand.get("token") or cand.get("content") or cand.get("tok_str") or "").strip('":{}, ')
                    clp = _entry_logprob(cand)
                    if clp is not None and ctok and ctok != clean:
                        competitors.append(clp)
                if competitors:
                    action_margin = action_lp - max(competitors)
        prefix_so_far += tok

    if action_idx < 0:
        return PreGrammarConfidence(action_prob=1.0, action_margin=10.0, min_arg_prob=1.0)

    # Scan argument value tokens after the action token using running prefix (handles BPE splits).
    arg_probs: list[float] = []
    running = prefix_so_far
    for raw_entry in seq[action_idx + 1 :]:
        if not isinstance(raw_entry, Mapping):
            continue
        tok = str(raw_entry.get("token") or raw_entry.get("content") or raw_entry.get("tok_str") or "")
        in_val = bool(_IN_ARG_VALUE_RE.search(running))
        running += tok
        if not in_val:
            continue
        stripped = tok.strip('":{}, \n')
        if not stripped:
            continue
        lp = _entry_logprob(raw_entry)
        if lp is not None:
            arg_probs.append(math.exp(min(0.0, lp)))

    return PreGrammarConfidence(
        action_prob=math.exp(min(0.0, action_lp)),
        action_margin=action_margin,
        min_arg_prob=min(arg_probs) if arg_probs else 1.0,
    )


def fit_confidence_gate(
    samples: Sequence[tuple[PreGrammarConfidence, bool, bool]],
    *,
    max_false_local_rate: float = 0.02,
) -> ConfidenceGate:
    """Grid-calibrate ``ConfidenceGate`` on held-out ``(conf, is_correct_local, is_false_local)`` tuples.

    Maximizes valid local retention while keeping empirical false-local rate <= ``max_false_local_rate``.
    """
    if not samples:
        return ConfidenceGate()
    total = len(samples)
    best_gate = ConfidenceGate(0.95, 2.0, 0.85)
    best_kept = -1
    for p_th in (0.45, 0.55, 0.65, 0.72, 0.80, 0.88, 0.94):
        for m_th in (0.10, 0.25, 0.45, 0.80, 1.40):
            for a_th in (0.25, 0.40, 0.55, 0.70, 0.85):
                gate = ConfidenceGate(p_th, m_th, a_th)
                false_kept = sum(1 for c, _, fl in samples if fl and gate.allows_local(c))
                if (false_kept / total) > max_false_local_rate:
                    continue
                valid_kept = sum(1 for c, ok, fl in samples if ok and not fl and gate.allows_local(c))
                if valid_kept > best_kept:
                    best_kept = valid_kept
                    best_gate = gate
    return best_gate


def _norm(val: Any) -> str:
    return " ".join(str(val or "").strip().lower().split())


def score_prediction(case: EvalCase, pred: Mapping[str, Any] | None) -> tuple[bool, bool]:
    """Return ``(exact_match, false_local)`` for one eval prediction.

    ``false_local`` is True whenever the model emits a WRONG local action or guesses
    instead of escalating when ``expected['a'] == 'vis'``.
    """
    exp = case.expected
    exp_a = _norm(exp.get("a"))
    if not isinstance(pred, Mapping):
        return (False, False)
    pred_a = _norm(pred.get("a"))

    if exp_a == "vis":
        return (True, False) if pred_a == "vis" else (False, True)

    if pred_a == "vis":
        return (bool(case.accept_vis_fallback), False)
    if pred_a != exp_a:
        return (False, True)

    if exp.get("r") is not None and _norm(pred.get("r")) != _norm(exp.get("r")):
        return (False, True)
    if exp.get("d") is not None and _norm(pred.get("d")) != _norm(exp.get("d")):
        return (False, True)
    if exp.get("t") is not None:
        pt, et = _norm(pred.get("t")), _norm(exp.get("t"))
        if exp_a == "nav":
            if pt.rstrip("/") != et.rstrip("/"):
                return (False, True)
        elif pt != et:
            return (False, True)
    return (True, False)
