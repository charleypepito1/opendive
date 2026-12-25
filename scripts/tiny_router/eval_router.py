"""Local llama-server GBNF + pre-grammar logprob evaluation harness for OpenDive's tiny router.

Fixes the GBNF masking calibration trap by always requesting ``post_sampling_probs: false``
and ``n_probs: 10``, applying CANDID active-action pruning, and scoring all 4 promotion gates:
1. Local Action Precision (>= 95% target at 60% coverage; >= 92% floor)
2. Global & Abstention False-Local Rate (< 3%)
3. Unseen-App / Creator Generalization (>= 88%)
4. Noisy-Voice / STT-Typo Accuracy (>= 90%)
Plus median/p95 latency (ms) and peak llama-server RSS (MB).

Usage:
    uv run python scripts/tiny_router/eval_router.py --model ~/.cache/opendive/models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import psutil

from opendive_router.gbnf_grammar import build_llama_completion_grammar_payload

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_router.schema import (
    ConfidenceGate,
    EvalCase,
    PreGrammarConfidence,
    allowed_actions_for_context,
    extract_pre_grammar_confidence,
    fit_confidence_gate,
    format_prompt_for_llama,
    format_user_turn,
    infer_prompt_format,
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
                noisy_voice=bool(raw.get("noisy_voice", False)),
                utterance=raw["utterance"],
                active_app=raw["active_app"],
                open_windows=tuple(raw.get("open_windows") or ()),
                elements=tuple(raw.get("elements") or ()),
                expected=dict(raw["expected"]),
            )
        )
    return cases


def _wait_health(base_url: str, timeout_s: float = 40.0) -> None:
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


def _run_case(
    client: httpx.Client,
    base_url: str,
    case: EvalCase,
    *,
    prompt_format: str,
) -> tuple[dict[str, Any] | None, PreGrammarConfidence, float]:
    turn = format_user_turn(
        utterance=case.utterance,
        active_app=case.active_app,
        open_windows=case.open_windows,
        elements=case.elements,
    )
    prompt = format_prompt_for_llama(turn, prompt_format=prompt_format)
    target_ids = [e["id"] for e in case.elements]
    actions = allowed_actions_for_context(case.elements, case.active_app, case.open_windows)
    payload = build_llama_completion_grammar_payload(
        prompt,
        target_ids=target_ids,
        allowed_actions=actions,
        n_predict=44,
        cache_prompt=True,
        temperature=0.0,
        n_probs=10,
        post_sampling_probs=False,
    )
    t0 = time.perf_counter()
    r = client.post(f"{base_url}/completion", json=payload)
    dt_ms = (time.perf_counter() - t0) * 1000.0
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
    conf = extract_pre_grammar_confidence(body)
    return (pred, conf, dt_ms)


def evaluate_model(
    model_path: Path,
    eval_path: Path,
    *,
    calib_path: Path | None = None,
    llama_bin: str = "llama-server",
    prompt_format: str = "auto",
    gate: ConfidenceGate | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Start an ephemeral llama-server, optionally fit a 2% FDR gate, and score all eval cases."""
    resolved_bin = shutil.which(llama_bin) or llama_bin
    if not Path(resolved_bin).is_file():
        raise FileNotFoundError(f"llama-server binary not found: {llama_bin}")
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {model_path}")

    resolved_fmt = infer_prompt_format(model_path.name) if prompt_format == "auto" else prompt_format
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
        active_gate = gate
        with httpx.Client(timeout=20.0) as client:
            if calib_path is not None and calib_path.is_file():
                calib_cases = _load_cases(calib_path)
                if limit is not None:
                    calib_cases = calib_cases[: max(1, int(limit))]
                calib_obs: list[tuple[PreGrammarConfidence, bool, bool]] = []
                for ccase in calib_cases:
                    pred, conf, _ = _run_case(client, base_url, ccase, prompt_format=resolved_fmt)
                    ok, fl = score_prediction(ccase, pred)
                    is_local = pred is not None and pred.get("a") != "vis"
                    calib_obs.append((conf, bool(ok and is_local), bool(fl)))
                active_gate = fit_confidence_gate(calib_obs, max_false_local_rate=0.02)

            latencies_ms: list[float] = []
            local_total = local_ok = abstain_total = abstain_false_local = global_false_local = 0
            unseen_total = unseen_ok = noisy_total = noisy_ok = 0
            failures: list[dict[str, Any]] = []

            for case in cases:
                pred, conf, dt_ms = _run_case(client, base_url, case, prompt_format=resolved_fmt)
                latencies_ms.append(dt_ms)
                if pred is not None and active_gate is not None and pred.get("a") != "vis" and not active_gate.allows_local(conf):
                    pred = {"a": "vis"}

                ok, fl = score_prediction(case, pred)
                global_false_local += int(fl)
                if case.expected.get("a") == "vis":
                    abstain_total += 1
                    abstain_false_local += int(fl)
                else:
                    local_total += 1
                    local_ok += int(ok)
                if case.unseen:
                    unseen_total += 1
                    unseen_ok += int(ok)
                if case.noisy_voice:
                    noisy_total += 1
                    noisy_ok += int(ok)
                if not ok:
                    failures.append({
                        "id": case.case_id,
                        "utt": case.utterance,
                        "exp": case.expected,
                        "pred": pred,
                        "conf": asdict(conf),
                    })
                try:
                    rss_mb = ps_proc.memory_info().rss / (1024 * 1024)
                    peak_rss_mb = max(peak_rss_mb, rss_mb)
                except psutil.Error:
                    pass

        p50 = statistics.median(latencies_ms) if latencies_ms else 0.0
        sorted_lat = sorted(latencies_ms)
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0
        local_prec = (local_ok / max(1, local_total)) * 100.0
        fl_global = (global_false_local / max(1, len(cases))) * 100.0
        fl_abstain = (abstain_false_local / max(1, abstain_total)) * 100.0
        unseen_pct = (unseen_ok / max(1, unseen_total)) * 100.0
        noisy_pct = (noisy_ok / max(1, noisy_total)) * 100.0
        return {
            "model": model_path.name,
            "prompt_format": resolved_fmt,
            "cases": len(cases),
            "gate": asdict(active_gate) if active_gate else None,
            "local_precision_pct": round(local_prec, 2),
            "false_local_global_pct": round(fl_global, 2),
            "false_local_abstain_pct": round(fl_abstain, 2),
            "unseen_gen_pct": round(unseen_pct, 2),
            "noisy_voice_pct": round(noisy_pct, 2),
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "passed_gates": (
                local_prec >= 92.0
                and fl_global < 3.0
                and fl_abstain < 3.0
                and unseen_pct >= 88.0
                and noisy_pct >= 90.0
            ),
            "sample_failures": failures[:12],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a GGUF tiny router on OpenDive's golden suite.")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eval", type=Path, default=Path(__file__).resolve().parent / "data" / "eval_golden.jsonl")
    ap.add_argument("--calib", type=Path, default=None, help="Optional calib_platt.jsonl to auto-fit 2% FDR gate.")
    ap.add_argument("--llama-bin", type=str, default="/opt/homebrew/bin/llama-server")
    ap.add_argument("--prompt-format", choices=("auto", "qwen3", "ministral", "chatml"), default="auto")
    ap.add_argument("--use-default-gate", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    gate = ConfidenceGate() if args.use_default_gate else None
    report = evaluate_model(
        args.model,
        args.eval,
        calib_path=args.calib,
        llama_bin=args.llama_bin,
        prompt_format=args.prompt_format,
        gate=gate,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed_gates"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
