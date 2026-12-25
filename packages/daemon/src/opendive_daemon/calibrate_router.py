"""System-1 per-model threshold calibration wizard (`opendive calibrate-router`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import ModelThresholds, OpenDiveConfig, SafetyConfig, load_config
from opendive_protocol.events import TriggerSource
from opendive_protocol.systemone import (
    OOS_CHOICE_KEY,
    ChoiceResult,
    ScoreResult,
    SystemOneResult,
    normalize_systemone_response,
)
from opendive_router.safety_gate import evaluate_systemone
from opendive_router.systemone_client import SystemOneClient

DEFAULT_DIRECTED_GRID: tuple[float, ...] = (0.45, 0.50, 0.55, 0.56, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
DEFAULT_CHOICE_GRID: tuple[float, ...] = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
DEFAULT_MARGIN_GRID: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
TARGET_OOS_REJECTION = 0.95

DEFAULT_CASES_PATH = Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "routing" / "cases.json"
_KEY_ASSIGN_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=")


@dataclass(frozen=True, slots=True)
class RouterCalibrationSample:
    """Single labeled System-1 routing sample for threshold calibration."""

    utterance: str
    expected_intent: str
    is_oos: bool
    result: SystemOneResult
    active_app: str = "Brave Browser"
    window_title: str = "Docs"
    active_url: str | None = None


@dataclass(frozen=True, slots=True)
class RouterCalibrationReport:
    """Calibrated per-model `ModelThresholds` and evaluation metrics."""

    model: str
    recommended: ModelThresholds
    in_scope_accuracy: float
    oos_rejection_rate: float
    accepted_in_scope: int
    total_in_scope: int
    rejected_oos: int
    total_oos: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "recommended": self.recommended.model_dump(mode="json"),
            "in_scope_accuracy": self.in_scope_accuracy,
            "oos_rejection_rate": self.oos_rejection_rate,
            "accepted_in_scope": self.accepted_in_scope,
            "total_in_scope": self.total_in_scope,
            "rejected_oos": self.rejected_oos,
            "total_oos": self.total_oos,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def format_text(self) -> str:
        status = "PASS" if self.oos_rejection_rate >= TARGET_OOS_REJECTION else "WARN"
        return "\n".join(
            [
                f"OpenDive Router Calibration [{self.model}] - {status}",
                f"  In-scope accuracy:   {self.accepted_in_scope}/{self.total_in_scope} ({self.in_scope_accuracy * 100:.1f}%)",
                f"  OOS rejection rate:  {self.rejected_oos}/{self.total_oos} ({self.oos_rejection_rate * 100:.1f}%, target >= 95.0%)",
                f"  directed_min:        {self.recommended.directed_min}",
                f"  choice_min:          {self.recommended.choice_min}",
                f"  margin_min:          {self.recommended.margin_min}",
            ]
        )


@dataclass(frozen=True, slots=True)
class _GridScore:
    thresholds: ModelThresholds
    in_scope_acc: float
    oos_rate: float
    accepted_in_scope: int
    rejected_oos: int


def _select_best_router_grid(scored: Sequence[_GridScore], *, total_in_scope: int) -> _GridScore:
    def _rank_key(item: _GridScore) -> tuple[bool, bool, float, float]:
        meets_gate = item.oos_rate >= TARGET_OOS_REJECTION
        perfect_oos = item.oos_rate >= 1.0 - 1e-9 and (item.in_scope_acc > 0.0 or total_in_scope == 0)
        return (meets_gate, perfect_oos, round(item.oos_rate, 6), round(item.in_scope_acc, 6))

    best_rank = max(_rank_key(item) for item in scored)
    best_tier = [item for item in scored if _rank_key(item) == best_rank]
    if len(best_tier) == 1:
        return best_tier[0]

    def _mid_span(vals: Sequence[float]) -> tuple[float, float]:
        lo, hi = min(vals), max(vals)
        return 0.5 * (lo + hi), (hi - lo) if hi > lo else 1.0

    d_mid, d_span = _mid_span([s.thresholds.directed_min for s in best_tier])
    c_mid, c_span = _mid_span([s.thresholds.choice_min for s in best_tier])
    m_mid, m_span = _mid_span([s.thresholds.margin_min for s in best_tier])

    def _tie_key(item: _GridScore) -> tuple[float, float, float, float]:
        t = item.thresholds
        dist = ((t.directed_min - d_mid) / d_span) ** 2 + ((t.choice_min - c_mid) / c_span) ** 2 + ((t.margin_min - m_mid) / m_span) ** 2
        return (round(dist, 6), -t.directed_min, -t.choice_min, -t.margin_min)

    return min(best_tier, key=_tie_key)


def sweep_router_thresholds(
    model: str,
    samples: Sequence[RouterCalibrationSample],
    *,
    safety_cfg: SafetyConfig | None = None,
    directed_grid: Sequence[float] | None = None,
    choice_grid: Sequence[float] | None = None,
    margin_grid: Sequence[float] | None = None,
) -> RouterCalibrationReport:
    """Sweep `(directed_min, choice_min, margin_min)` using real `evaluate_systemone`."""
    if not samples:
        raise ValueError("Cannot calibrate router thresholds with an empty sample set")

    cfg = safety_cfg or SafetyConfig()
    d_vals = sorted(set(directed_grid if directed_grid is not None else DEFAULT_DIRECTED_GRID))
    c_vals = sorted(set(choice_grid if choice_grid is not None else DEFAULT_CHOICE_GRID))
    m_vals = sorted(set(margin_grid if margin_grid is not None else DEFAULT_MARGIN_GRID))

    prepared = [
        (s, ContextProbe(utterance=s.utterance, trigger_source=TriggerSource.VOICE, active_app=s.active_app, active_window_title=s.window_title, active_url=s.active_url))
        for s in samples
    ]
    total_oos = sum(1 for s in samples if s.is_oos)
    total_in_scope = len(samples) - total_oos

    scored: list[_GridScore] = []
    for d_min in d_vals:
        for c_min in c_vals:
            for m_min in m_vals:
                thresholds = ModelThresholds(directed_min=float(d_min), choice_min=float(c_min), margin_min=float(m_min))
                accepted_in = rejected_oos = 0
                for sample, probe in prepared:
                    decision = evaluate_systemone(sample.result, probe, thresholds, cfg)
                    if sample.is_oos:
                        if not decision.accepted:
                            rejected_oos += 1
                    else:
                        pred = sample.result.intent.choice if sample.result.intent is not None else OOS_CHOICE_KEY
                        if decision.accepted and pred == sample.expected_intent:
                            accepted_in += 1
                in_acc = (accepted_in / total_in_scope) if total_in_scope else 1.0
                oos_rate = (rejected_oos / total_oos) if total_oos else 1.0
                scored.append(_GridScore(thresholds, in_acc, oos_rate, accepted_in, rejected_oos))

    best = _select_best_router_grid(scored, total_in_scope=total_in_scope)
    return RouterCalibrationReport(
        model=model,
        recommended=best.thresholds,
        in_scope_accuracy=round(best.in_scope_acc, 4),
        oos_rejection_rate=round(best.oos_rate, 4),
        accepted_in_scope=best.accepted_in_scope,
        total_in_scope=total_in_scope,
        rejected_oos=best.rejected_oos,
        total_oos=total_oos,
    )


def _format_float(value: float) -> str:
    text = repr(float(value))
    return text if "." in text or "e" in text or "E" in text else f"{text}.0"


def _parse_table_header_path(line: str) -> tuple[str, ...] | None:
    stripped = line.strip()
    if not stripped.startswith("[") or stripped.startswith("[["):
        return None
    try:
        parsed = tomllib.loads(f"{stripped}\n")
    except tomllib.TOMLDecodeError:
        return None
    path: list[str] = []
    node: Any = parsed
    while isinstance(node, dict) and len(node) == 1:
        key, val = next(iter(node.items()))
        path.append(str(key))
        node = val
    return tuple(path) if path and isinstance(node, dict) and not node else None


def _upsert_model_thresholds_toml(text: str, model: str, thresholds: ModelThresholds) -> str:
    target_path = ("router", "model_thresholds", model)
    header = f"[router.model_thresholds.{json.dumps(model)}]"
    values = {
        "directed_min": _format_float(thresholds.directed_min),
        "choice_min": _format_float(thresholds.choice_min),
        "margin_min": _format_float(thresholds.margin_min),
    }

    lines, sec_start, sec_end = text.splitlines(), None, None
    for idx, line in enumerate(lines):
        parsed_path = _parse_table_header_path(line)
        if parsed_path == target_path:
            sec_start = idx
        elif sec_start is not None and line.lstrip().startswith("[") and (parsed_path is not None or line.lstrip().startswith("[[")):
            sec_end = idx
            break
    if sec_start is None:
        out = [*lines, ""] if lines and lines[-1].strip() else list(lines)
        return "\n".join([*out, header, *(f"{k} = {v}" for k, v in values.items())]) + "\n"

    end_idx = len(lines) if sec_end is None else sec_end
    written: set[str] = set()
    updated_body: list[str] = []
    for line in lines[sec_start + 1 : end_idx]:
        m = _KEY_ASSIGN_RE.match(line)
        if m and m.group(1) in values:
            key = m.group(1)
            updated_body.append(f"{key} = {values[key]}")
            written.add(key)
        else:
            updated_body.append(line)
    missing = [f"{k} = {v}" for k, v in values.items() if k not in written]
    if missing:
        insert_at = len(updated_body)
        while insert_at > 0 and not updated_body[insert_at - 1].strip():
            insert_at -= 1
        updated_body[insert_at:insert_at] = missing
    return "\n".join([*lines[:sec_start], header, *updated_body, *lines[end_idx:]]) + "\n"


def apply_router_thresholds_to_toml(config_path: Path, model: str, thresholds: ModelThresholds) -> Path:
    """Safely update `[router.model_thresholds."<model>"]` and validate with `load_config`."""
    if not model.strip():
        raise ValueError("Model identifier must be non-empty")
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    rendered = _upsert_model_thresholds_toml(existing, model.strip(), thresholds)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".opendive_router_", suffix=".tmp", delete=False) as handle:
            handle.write(rendered)
            tmp_path = Path(handle.name)
        load_config(tmp_path)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def _read_raw_cases(cases_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(item) for item in raw]
    if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        return [dict(item) for item in raw["cases"]]
    raise ValueError(f"Unsupported calibration cases schema in {cases_path}")


def _case_to_sample(case: dict[str, Any], result: SystemOneResult) -> RouterCalibrationSample:
    is_oos = bool(case.get("is_oos", case.get("category") == "oos_trap" or not case.get("expect_accept", True)))
    return RouterCalibrationSample(
        utterance=str(case["utterance"]),
        expected_intent=str(case.get("expected_intent", OOS_CHOICE_KEY)),
        is_oos=is_oos,
        result=result,
        active_app=str(case.get("active_app", "Brave Browser")),
        window_title=str(case.get("active_window_title", case.get("window_title", "Docs"))),
        active_url=case.get("active_url"),
    )


def load_offline_router_samples(cases_path: Path) -> list[RouterCalibrationSample]:
    """Load recorded `SystemOneResult` samples from a routing fixture JSON file."""
    samples: list[RouterCalibrationSample] = []
    for case in _read_raw_cases(cases_path):
        if case.get("expect_blindfold_block"):
            continue
        raw_resp = case.get("offline_systemone_response") or case.get("result")
        if not isinstance(raw_resp, dict):
            raise ValueError(f"Case {case.get('id', '?')!r} missing offline System-1 response")
        result = (
            SystemOneResult.model_validate(raw_resp)
            if "choice_answers" in raw_resp or "noul_answers" in raw_resp
            else normalize_systemone_response(raw_resp)
        )
        samples.append(_case_to_sample(case, result))
    return samples


def _make_sample(
    model: str, utterance: str, expected_intent: str, *, is_oos: bool, directed: float, choice: str, top1: float, top2: float
) -> RouterCalibrationSample:
    margin = max(0.0, round(top1 - top2, 4))
    other = "question_or_chat" if choice != "question_or_chat" else "open_app_or_url"
    probs = {choice: top1, other: top2, OOS_CHOICE_KEY: max(0.0, round(1.0 - top1 - top2, 4))}
    res = SystemOneResult(
        model=model,
        provider="offline",
        noul_answers={"is_directed_command": directed, "needs_tier2_agent": 0.1},
        choice_answers={"intent": ChoiceResult(choice=choice, confidence=min(1.0, top1 + 0.08), probabilities=probs, top1_prob=top1, top2_prob=top2, margin=margin)},
        score_answers={"risk_level": ScoreResult(score=0.1, level_index=0, probabilities=[0.9, 0.08, 0.02])},
    )
    return RouterCalibrationSample(utterance=utterance, expected_intent=expected_intent, is_oos=is_oos, result=res)


def build_builtin_offline_samples(model: str) -> list[RouterCalibrationSample]:
    """Deterministic fallback offline samples when no cases JSON file is supplied."""
    is_small_local = "kev" in model.lower()
    in_floor = (0.64, 0.56, 0.20) if is_small_local else (0.86, 0.85, 0.35)
    oos_ceil = (0.48, 0.42, 0.12) if is_small_local else (0.68, 0.72, 0.20)
    return [
        _make_sample(model, "open safari", "open_app_or_url", is_oos=False, directed=in_floor[0] + 0.08, choice="open_app_or_url", top1=in_floor[1] + 0.10, top2=0.12),
        _make_sample(model, "search python dataclasses", "web_search", is_oos=False, directed=in_floor[0] + 0.04, choice="web_search", top1=in_floor[1] + 0.06, top2=0.16),
        _make_sample(model, "mute audio", "window_or_media", is_oos=False, directed=in_floor[0] + 0.10, choice="window_or_media", top1=in_floor[1] + 0.12, top2=0.10),
        _make_sample(model, "copy this paragraph", "clipboard_action", is_oos=False, directed=in_floor[0], choice="clipboard_action", top1=in_floor[1], top2=round(in_floor[1] - in_floor[2], 4)),
        _make_sample(model, "he told me to open safari later", OOS_CHOICE_KEY, is_oos=True, directed=oos_ceil[0], choice="open_app_or_url", top1=oos_ceil[1], top2=round(oos_ceil[1] - oos_ceil[2], 4)),
        _make_sample(model, "yeah I think we should search tomorrow", OOS_CHOICE_KEY, is_oos=True, directed=0.22, choice=OOS_CHOICE_KEY, top1=0.84, top2=0.09),
        _make_sample(model, "can you believe what happened yesterday", OOS_CHOICE_KEY, is_oos=True, directed=0.15, choice=OOS_CHOICE_KEY, top1=0.88, top2=0.06),
        _make_sample(model, "wait hold on let me think", OOS_CHOICE_KEY, is_oos=True, directed=oos_ceil[0] + 0.15, choice="window_or_media", top1=oos_ceil[1] - 0.02, top2=round(oos_ceil[1] - 0.02 - oos_ceil[2], 4)),
    ]


def _collect_live_samples(cases_path: Path | None, *, client: SystemOneClient) -> list[RouterCalibrationSample]:
    if cases_path is not None:
        raw_cases = _read_raw_cases(cases_path)
    elif DEFAULT_CASES_PATH.is_file():
        raw_cases = _read_raw_cases(DEFAULT_CASES_PATH)
    else:
        raw_cases = [
            {"utterance": s.utterance, "expected_intent": s.expected_intent, "is_oos": s.is_oos, "active_app": s.active_app, "active_window_title": s.window_title}
            for s in build_builtin_offline_samples("live")
        ]
    samples: list[RouterCalibrationSample] = []
    for case in raw_cases:
        if case.get("expect_blindfold_block"):
            continue
        probe = ContextProbe(
            utterance=str(case["utterance"]),
            trigger_source=TriggerSource.VOICE,
            active_app=str(case.get("active_app", "Brave Browser")),
            active_window_title=str(case.get("active_window_title", case.get("window_title", "Docs"))),
            active_url=case.get("active_url"),
        )
        samples.append(_case_to_sample(case, client.route_sync(probe).result))
    return samples


def run_calibrate_router(
    *,
    model: str = "kev-4b-q4_k_m",
    cases_path: Path | None = None,
    config_path: Path | None = None,
    apply: bool = False,
    dry_run: bool = False,
    as_json: bool = False,
    offline: bool = True,
    samples: Sequence[RouterCalibrationSample] | None = None,
    client: SystemOneClient | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> RouterCalibrationReport:
    """Top-level `opendive calibrate-router` entrypoint."""
    cfg = load_config(config_path) if config_path is not None and config_path.is_file() else OpenDiveConfig()
    if samples is not None:
        active_samples = list(samples)
    elif offline and client is None:
        if cases_path is not None:
            active_samples = load_offline_router_samples(cases_path)
        elif DEFAULT_CASES_PATH.is_file():
            active_samples = load_offline_router_samples(DEFAULT_CASES_PATH)
        else:
            active_samples = build_builtin_offline_samples(model)
    else:
        router_cfg = cfg.router.model_copy(update={"primary_model": model, "local_model": model})
        active_client = client if client is not None else SystemOneClient.from_config(router_cfg)
        active_samples = _collect_live_samples(cases_path, client=active_client)

    report = sweep_router_thresholds(model, active_samples, safety_cfg=cfg.safety)
    if apply and not dry_run:
        target = config_path if config_path is not None else Path.home() / ".config" / "opendive" / "config.toml"
        apply_router_thresholds_to_toml(target, model, report.recommended)
    if output_fn is not None:
        output_fn(report.to_json() if as_json else report.format_text())
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `opendive calibrate-router`."""
    parser = argparse.ArgumentParser(prog="opendive calibrate-router", description="Sweep and calibrate per-model System-1 thresholds.")
    parser.add_argument("--model", default="kev-4b-q4_k_m", help="Target System-1 model key.")
    parser.add_argument("--cases", type=Path, default=None, help="Path to routing cases JSON fixture.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    parser.add_argument("--apply", action="store_true", help="Write tuned model thresholds to config.toml.")
    parser.add_argument("--dry-run", action="store_true", help="Compute thresholds without modifying config.toml.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", default=True, help="Use offline recorded responses (default).")
    mode.add_argument("--live", action="store_true", help="Query live SystemOneClient endpoints.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = run_calibrate_router(
        model=str(args.model), cases_path=args.cases, config_path=args.config,
        apply=bool(args.apply), dry_run=bool(args.dry_run), as_json=bool(args.as_json),
        offline=not bool(args.live), output_fn=print,
    )
    return 0 if report.oos_rejection_rate >= TARGET_OOS_REJECTION else 1


__all__ = [
    "DEFAULT_CASES_PATH", "DEFAULT_CHOICE_GRID", "DEFAULT_DIRECTED_GRID",
    "DEFAULT_MARGIN_GRID", "TARGET_OOS_REJECTION",
    "RouterCalibrationReport", "RouterCalibrationSample",
    "apply_router_thresholds_to_toml", "build_builtin_offline_samples",
    "build_parser", "load_offline_router_samples", "main",
    "run_calibrate_router", "sweep_router_thresholds",
]

if __name__ == "__main__":
    raise SystemExit(main())
