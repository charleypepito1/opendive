"""Structured JSONL latency, Six Clocks, and RSS telemetry logger for OpenDive.

Unobserved latency stages default to ``None`` with explicit ``"measured" | "missing"``
status markers so unmeasured stages are never confused with ``0.0 ms`` instantaneous timings.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import psutil

from opendive_router.structured_router import scrub_secrets

TimingStatus = Literal["measured", "missing"]

TIMING_STAGE_FIELDS: tuple[str, ...] = (
    "total_ms",
    "stt_ms",
    "router_ms",
    "exec_ms",
    "observation_ms",
    "transport_ms",
    "inference_ms",
    "dispatch_ms",
    "app_response_ms",
    "feedback_ms",
)


def _round_opt(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 3)


@dataclass(frozen=True, slots=True)
class LatencyRecord:
    """Single JSONL latency, Six Clocks, and RSS telemetry entry."""

    timestamp_ms: int
    stage: str
    utterance: str
    tier: str
    rss_mb: float
    total_ms: float | None = None
    stt_ms: float | None = None
    router_ms: float | None = None
    exec_ms: float | None = None
    observation_ms: float | None = None
    transport_ms: float | None = None
    inference_ms: float | None = None
    dispatch_ms: float | None = None
    app_response_ms: float | None = None
    feedback_ms: float | None = None

    def stage_status(self, stage_field: str) -> TimingStatus:
        """Return ``'measured'`` if ``stage_field`` was observed, else ``'missing'``."""
        if stage_field not in TIMING_STAGE_FIELDS:
            raise ValueError(f"Unknown timing stage field: {stage_field!r}")
        return "measured" if getattr(self, stage_field) is not None else "missing"

    @property
    def timing_status(self) -> dict[str, TimingStatus]:
        """Explicit ``measured`` vs ``missing`` status map for every latency stage."""
        return {field: ("measured" if getattr(self, field) is not None else "missing") for field in TIMING_STAGE_FIELDS}

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary with explicit ``timing_status``."""
        payload = asdict(self)
        payload["timing_status"] = self.timing_status
        return payload


def current_rss_mb() -> float:
    """Return current process RSS memory in MiB."""
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 2)


class LatencyLogger:
    """Append-only structured JSONL latency logger (in-memory only when ``path is None``)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.records: list[LatencyRecord] = []
        self._lock = threading.Lock()

    def log(
        self,
        *,
        stage: str,
        utterance: str = "",
        tier: str = "",
        total_ms: float | None = None,
        stt_ms: float | None = None,
        router_ms: float | None = None,
        exec_ms: float | None = None,
        rss_mb: float | None = None,
        observation_ms: float | None = None,
        transport_ms: float | None = None,
        inference_ms: float | None = None,
        dispatch_ms: float | None = None,
        app_response_ms: float | None = None,
        feedback_ms: float | None = None,
    ) -> LatencyRecord:
        record = LatencyRecord(
            timestamp_ms=int(time.time() * 1000),
            stage=stage,
            utterance=scrub_secrets(utterance),
            tier=tier,
            rss_mb=current_rss_mb() if rss_mb is None else round(rss_mb, 2),
            total_ms=_round_opt(total_ms),
            stt_ms=_round_opt(stt_ms),
            router_ms=_round_opt(router_ms),
            exec_ms=_round_opt(exec_ms),
            observation_ms=_round_opt(observation_ms),
            transport_ms=_round_opt(transport_ms),
            inference_ms=_round_opt(inference_ms),
            dispatch_ms=_round_opt(dispatch_ms),
            app_response_ms=_round_opt(app_response_ms),
            feedback_ms=_round_opt(feedback_ms),
        )
        with self._lock:
            self.records.append(record)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")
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


def _is_measured_clock(record: dict[str, Any], key: str) -> float | None:
    val = record.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    status_map = record.get("timing_status")
    if isinstance(status_map, dict) and key in status_map:
        return float(val) if status_map.get(key) == "measured" else None
    # Legacy JSONL trace fallback (pre-honest-None records defaulted unobserved stages to 0.0).
    return float(val) if float(val) > 0.0 else None


def summarize_six_clocks(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute honest p50/p95/mean summaries across the Six Clocks, separating missing stages."""
    clocks = (
        "total_ms",
        "observation_ms",
        "transport_ms",
        "inference_ms",
        "dispatch_ms",
        "app_response_ms",
        "feedback_ms",
    )
    summary: dict[str, Any] = {"count": len(records), "clocks": {}, "missing_clocks": []}
    for key in clocks:
        vals = sorted(v for r in records if (v := _is_measured_clock(r, key)) is not None)
        missing_n = len(records) - len(vals)
        if not vals:
            summary["missing_clocks"].append(key)
            continue
        p50 = statistics.median(vals)
        p95 = vals[min(len(vals) - 1, int(0.95 * (len(vals) - 1)))]
        summary["clocks"][key] = {
            "n": len(vals),
            "missing": missing_n,
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "mean_ms": round(statistics.fmean(vals), 2),
        }
    return summary


__all__ = [
    "TIMING_STAGE_FIELDS",
    "LatencyLogger",
    "LatencyRecord",
    "TimingStatus",
    "current_rss_mb",
    "load_jsonl_records",
    "summarize_six_clocks",
]
