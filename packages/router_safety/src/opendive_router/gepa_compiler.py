"""Offline GEPA (Pareto-frontier) base-prompt compiler for Layer 1 CommandForm (0 runtime cost)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

DEFAULT_MAX_BASE_PROMPT_TOKENS: int = 320

GepaMutation = str | Callable[[str, Sequence["GepaEvalCase"]], str]
GepaScoreOutput = bool | float | tuple[float, float]
GepaScorer = Callable[[str, "GepaEvalCase"], GepaScoreOutput]


@dataclass(frozen=True, slots=True)
class GepaEvalCase:
    """Deterministic offline evaluation case for base-prompt compilation."""

    case_id: str
    utterance: str
    expected_action: str
    app_id: str = ""
    etld_plus_1: str = ""
    expected_target: str = ""
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class GepaCandidate:
    """Evaluated base-prompt candidate with deterministic SHA-256 digest and Pareto metrics."""

    candidate_id: str
    prompt: str
    token_count: int
    accuracy: float
    latency_tokens: float
    sha256: str
    case_scores: tuple[float, ...] = ()
    mutation_note: str = ""


@dataclass(frozen=True, slots=True)
class GepaCompileResult:
    """Output of offline GEPA compilation: selected prompt, Pareto frontier, and digest."""

    selected: GepaCandidate
    frontier: tuple[GepaCandidate, ...]
    evaluated: tuple[GepaCandidate, ...]
    rejected_over_budget: tuple[str, ...]
    digest: str


def count_prompt_tokens(prompt: str) -> int:
    """Deterministic whitespace token count enforcing the frozen L1 prefix budget."""
    return len(prompt.split())


def prompt_sha256(prompt: str) -> str:
    """Return the deterministic UTF-8 SHA-256 hex digest of a frozen prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _dominates(a: GepaCandidate, b: GepaCandidate) -> bool:
    """Return True if candidate `a` Pareto-dominates `b` (higher accuracy, lower latency_tokens)."""
    return (
        a.accuracy >= b.accuracy
        and a.latency_tokens <= b.latency_tokens
        and (a.accuracy > b.accuracy or a.latency_tokens < b.latency_tokens)
    )


def pareto_frontier(candidates: Sequence[GepaCandidate]) -> tuple[GepaCandidate, ...]:
    """Select the deterministic non-dominated Pareto frontier over (accuracy, latency_tokens)."""
    unique: list[GepaCandidate] = []
    seen_digests: set[str] = set()
    for cand in candidates:
        if cand.sha256 not in seen_digests:
            seen_digests.add(cand.sha256)
            unique.append(cand)
    nondominated = [
        cand for idx, cand in enumerate(unique)
        if not any(_dominates(other, cand) for jdx, other in enumerate(unique) if jdx != idx)
    ]
    nondominated.sort(key=lambda c: (-c.accuracy, c.latency_tokens, c.sha256))
    return tuple(nondominated)


def _evaluate_candidate(
    candidate_id: str,
    prompt: str,
    eval_cases: Sequence[GepaEvalCase],
    scorer: GepaScorer,
    *,
    mutation_note: str = "",
) -> GepaCandidate:
    tok_count = count_prompt_tokens(prompt)
    total_weight = 0.0
    weighted_acc = 0.0
    latency_sum = 0.0
    scores: list[float] = []
    for case in eval_cases:
        w = max(0.0, float(case.weight))
        raw_score = scorer(prompt, case)
        if isinstance(raw_score, tuple):
            acc_val = max(0.0, min(1.0, float(raw_score[0])))
            lat_val = max(0.0, float(raw_score[1]))
        elif isinstance(raw_score, bool):
            acc_val = 1.0 if raw_score else 0.0
            lat_val = float(tok_count)
        else:
            acc_val = max(0.0, min(1.0, float(raw_score)))
            lat_val = float(tok_count)
        scores.append(round(acc_val, 6))
        weighted_acc += acc_val * w
        total_weight += w
        latency_sum += lat_val
    accuracy = round(weighted_acc / total_weight, 6) if total_weight > 0.0 else 0.0
    avg_latency = round(latency_sum / len(eval_cases), 4)
    return GepaCandidate(
        candidate_id=candidate_id,
        prompt=prompt,
        token_count=tok_count,
        accuracy=accuracy,
        latency_tokens=avg_latency,
        sha256=prompt_sha256(prompt),
        case_scores=tuple(scores),
        mutation_note=mutation_note,
    )


def compile_gepa_base_prompt(
    seed_prompt: str,
    mutations: Sequence[GepaMutation],
    eval_cases: Sequence[GepaEvalCase],
    scorer: GepaScorer,
    *,
    max_tokens: int = DEFAULT_MAX_BASE_PROMPT_TOKENS,
) -> GepaCompileResult:
    """Compile and freeze the optimal <=320-token Layer 1 base prompt via Pareto selection."""
    if not eval_cases:
        raise ValueError("eval_cases must not be empty")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    raw_pool: list[tuple[str, str, str]] = [("cand_0_seed", seed_prompt.strip(), "seed")]
    for idx, mut in enumerate(mutations, start=1):
        rendered = mut(seed_prompt.strip(), eval_cases) if callable(mut) else str(mut)
        raw_pool.append((f"cand_{idx}", rendered.strip(), f"mutation_{idx}"))

    evaluated: list[GepaCandidate] = []
    rejected_over_budget: list[str] = []
    seen_digests: set[str] = set()
    for cid, prompt, note in raw_pool:
        if not prompt:
            rejected_over_budget.append(f"{cid}:empty")
            continue
        toks = count_prompt_tokens(prompt)
        if toks > max_tokens:
            rejected_over_budget.append(f"{cid}:{toks}>{max_tokens}")
            continue
        digest = prompt_sha256(prompt)
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        evaluated.append(_evaluate_candidate(cid, prompt, eval_cases, scorer, mutation_note=note))

    if not evaluated:
        raise ValueError(f"No prompt candidates fit within max_tokens={max_tokens}")

    frontier = pareto_frontier(evaluated)
    selected = frontier[0]
    return GepaCompileResult(
        selected=selected,
        frontier=frontier,
        evaluated=tuple(evaluated),
        rejected_over_budget=tuple(rejected_over_budget),
        digest=selected.sha256,
    )


__all__ = [
    "DEFAULT_MAX_BASE_PROMPT_TOKENS",
    "GepaCandidate",
    "GepaCompileResult",
    "GepaEvalCase",
    "GepaMutation",
    "GepaScoreOutput",
    "GepaScorer",
    "compile_gepa_base_prompt",
    "count_prompt_tokens",
    "pareto_frontier",
    "prompt_sha256",
]
