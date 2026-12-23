"""Local llama-server GBNF evaluation harness for OpenDive's tiny local router.

Measures the 3 promotion gates on the 100-case golden eval suite:
1. Local Action Precision (>= 92%)
2. False-Local Rate (< 3% - guessing instead of escalating a='vis')
3. Unseen-App Generalization (>= 88%)
Plus median/p95 latency (ms) and peak llama-server RSS (MB).

Usage:
    uv run python scripts/tiny_router/eval_router.py --model ~/.cache/opendive/models/Qwen3-0.6B-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

from opendive_router.gbnf_grammar import build_llama_completion_grammar_payload

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_router.schema import (
    EvalCase,
    format_qwen3_prompt_for_llama,
    format_user_turn,
    score_prediction,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cases.append(
            EvalCase(
                case_id=raw["id"],
                category=raw["category"],
                unseen=bool(raw.get("unseen", False)),
                utterance=raw["utterance"],
                active_app=raw["active_app"],
                open_windows=tuple(raw.get("open_windows") or ()),
                elements=tuple(raw.get("elements") or ()),
                expected=dict(raw["expected"]),
            )
        )
    return cases


def _wait_health(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"llama-server did not become healthy at {base_url} within {timeout_s}s")


def _min_action_prob(body: dict[str, Any]) -> float:
    probs = body.get("completion_probabilities")
    if not isinstance(probs, list) or not probs:
        return 1.0
    # Inspect the token right after `"a":"` to estimate action confidence.
    for idx, entry in enumerate(probs[:8]):
        tok = str(entry.get("content") or entry.get("tok_str") or "")
        if '"a"' in tok or (idx >= 2 and tok.strip('":{}, ') in {"click", "nav", "app", "focus", "type", "scroll", "vol", "media", "vis"}):
            p = entry.get("prob")
            if p is None and "logprob" in entry:
                p = math.exp(float(entry["logprob"]))
            if p is not None and idx >= 2:
                return float(p)
    return 1.0


def evaluate_model(
    model_path: Path,
    eval_path: Path,
    *,
    llama_bin: str = "llama-server",
    min_conf: float = 0.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Start an ephemeral llama-server, score all eval cases, and tear down cleanly."""
    resolved_bin = shutil.which(llama_bin) or llama_bin
    if not Path(resolved_bin).is_file():
        raise FileNotFoundError(f"llama-server binary not found: {llama_bin}")
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {model_path}")

    cases = _load_cases(eval_path)
    if limit is not None:
        cases = cases[: max(1, int(limit))]

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        resolved_bin,
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "2048",
        "-np", "2",
        "-cram", "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ps_proc = psutil.Process(proc.pid)
    peak_rss_mb = 0.0
    try:
        _wait_health(base_url)
        latencies_ms: list[float] = []
        local_total = local_ok = abstain_total = false_local = unseen_total = unseen_ok = 0
        failures: list[dict[str, Any]] = []

        with httpx.Client(timeout=15.0) as client:
            for case in cases:
                turn = format_user_turn(
                    utterance=case.utterance,
                    active_app=case.active_app,
                    open_windows=case.open_windows,
                    elements=case.elements,
                )
                prompt = format_qwen3_prompt_for_llama(turn)
                target_ids = [e["id"] for e in case.elements]
                payload = build_llama_completion_grammar_payload(prompt, target_ids=target_ids, n_predict=40, cache_prompt=True)
                if min_conf > 0.0:
                    payload["n_probs"] = 1
                t0 = time.perf_counter()
                r = client.post(f"{base_url}/completion", json=payload)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                r.raise_for_status()
                body = r.json()
                raw_txt = str(body.get("content") or "").strip()
                pred: dict[str, Any] | None = None
                try:
                    parsed = json.loads(raw_txt)
                    if isinstance(parsed, dict):
                        pred = parsed
                except json.JSONDecodeError:
                    pred = None
                if pred is not None and min_conf > 0.0 and pred.get("a") != "vis" and _min_action_prob(body) < min_conf:
                    pred = {"a": "vis"}

                ok, fl = score_prediction(case, pred)
                if case.expected.get("a") == "vis":
                    abstain_total += 1
                    false_local += int(fl)
                else:
                    local_total += 1
                    local_ok += int(ok)
                if case.unseen:
                    unseen_total += 1
                    unseen_ok += int(ok)
                if not ok:
                    failures.append({"id": case.case_id, "utt": case.utterance, "exp": case.expected, "pred": pred})
                rss_mb = ps_proc.memory_info().rss / (1024 * 1024)
                peak_rss_mb = max(peak_rss_mb, rss_mb)

        lat_sorted = sorted(latencies_ms)
        p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
        return {
            "model": model_path.name,
            "cases": len(cases),
            "local_precision_pct": round(100.0 * local_ok / max(1, local_total), 1),
            "false_local_rate_pct": round(100.0 * false_local / max(1, abstain_total), 1),
            "unseen_gen_pct": round(100.0 * unseen_ok / max(1, unseen_total), 1),
            "median_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else 0.0,
            "p95_ms": round(p95, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "sample_failures": failures[:10],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a GGUF router on OpenDive's 100-case golden suite.")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eval", type=Path, default=Path(__file__).resolve().parent / "data" / "eval_golden.jsonl")
    ap.add_argument("--min-conf", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    summary = evaluate_model(args.model, args.eval, min_conf=args.min_conf, limit=args.limit)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
