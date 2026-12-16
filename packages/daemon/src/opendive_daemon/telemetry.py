"""Structured JSONL latency, Six Clocks, and RSS telemetry logger for OpenDive."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass(frozen=True, slots=True)
class LatencyRecord:
    """Single JSONL latency, Six Clocks, and RSS telemetry entry."""

    timestamp_ms: int
    stage: str
    utterance: str
    tier: str
    total_ms: float
    stt_ms: float
    router_ms: float
    exec_ms: float
    rss_mb: float
    observation_ms: float = 0.0
    transport_ms: float = 0.0
    inference_ms: float = 0.0
    dispatch_ms: float = 0.0
    app_response_ms: float = 0.0
    feedback_ms: float = 0.0


def current_rss_mb() -> float:
    """Return current process RSS memory in MiB."""
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


class LatencyLogger:
    """Append-only structured JSONL latency logger (in-memory only when ``path is None``)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.records: list[LatencyRecord] = []

    def log(
        self,
        *,
        stage: str,
        utterance: str = "",
        tier: str = "",
        total_ms: float = 0.0,
        stt_ms: float = 0.0,
        router_ms: float = 0.0,
        exec_ms: float = 0.0,
        rss_mb: float | None = None,
        observation_ms: float = 0.0,
        transport_ms: float = 0.0,
        inference_ms: float = 0.0,
        dispatch_ms: float = 0.0,
        app_response_ms: float = 0.0,
        feedback_ms: float = 0.0,
    ) -> LatencyRecord:
        record = LatencyRecord(
            timestamp_ms=int(time.time() * 1000),
            stage=stage,
            utterance=utterance,
            tier=tier,
            total_ms=round(total_ms, 3),
            stt_ms=round(stt_ms, 3),
            router_ms=round(router_ms, 3),
            exec_ms=round(exec_ms, 3),
            rss_mb=current_rss_mb() if rss_mb is None else round(rss_mb, 2),
            observation_ms=round(observation_ms, 3),
            transport_ms=round(transport_ms, 3),
            inference_ms=round(inference_ms, 3),
            dispatch_ms=round(dispatch_ms, 3),
            app_response_ms=round(app_response_ms, 3),
            feedback_ms=round(feedback_ms, 3),
        )
        self.records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(record), separators=(",", ":")) + "\n")
                fh.flush()
        return record


def load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Read structured Six-Clocks JSONL records from a trace file for replay/bench."""
    trace_path = Path(path)
    if not trace_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw_line in trace_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            loaded = json.loads(line)
            if isinstance(loaded, dict):
                out.append(loaded)
        except json.JSONDecodeError:
            continue
    return out


def summarize_six_clocks(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute p50/p95/mean summaries across the Six Clocks from JSONL trace records."""
    clocks = (
        "total_ms",
        "observation_ms",
        "transport_ms",
        "inference_ms",
        "dispatch_ms",
        "app_response_ms",
        "feedback_ms",
    )
    summary: dict[str, Any] = {"count": len(records), "clocks": {}}
    for key in clocks:
        vals = sorted(
            float(r[key]) for r in records if isinstance(r.get(key), (int, float)) and float(r[key]) > 0.0
        )
        if not vals:
            continue
        p50 = statistics.median(vals)
        p95 = vals[min(len(vals) - 1, int(0.95 * (len(vals) - 1)))]
        summary["clocks"][key] = {
            "n": len(vals),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "mean_ms": round(statistics.fmean(vals), 2),
        }
    return summary


__all__ = [
    "LatencyLogger",
    "LatencyRecord",
    "current_rss_mb",
    "load_jsonl_records",
    "summarize_six_clocks",
]
