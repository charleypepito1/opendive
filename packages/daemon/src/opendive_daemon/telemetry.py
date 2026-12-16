"""Structured JSONL latency and RSS telemetry logger for OpenDive."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil


@dataclass(frozen=True, slots=True)
class LatencyRecord:
    """Single JSONL latency and RSS telemetry entry."""

    timestamp_ms: int
    stage: str
    utterance: str
    tier: str
    total_ms: float
    stt_ms: float
    router_ms: float
    exec_ms: float
    rss_mb: float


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
        )
        self.records.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(record), separators=(",", ":")) + "\n")
                fh.flush()
        return record


__all__ = ["LatencyLogger", "LatencyRecord", "current_rss_mb"]
