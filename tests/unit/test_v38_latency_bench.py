"""Unit tests for the OpenDive v3.8 System-1 perception latency benchmark harness."""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
from typing import Any

import pytest

from opendive_daemon.bench import (
    dump_benchmark_json,
    format_benchmark_report,
    format_v38_bench_table,
    run_benchmark,
    run_v38_perception_benchmark,
)
from opendive_daemon.bench import main as bench_main
from opendive_daemon.bench_v38 import BENCH_STAGE_KEYS, LEGACY_BASELINE_MS


def test_v38_perception_benchmark_timings_and_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 6 System-1 perception stages run offline in RAM within latency budgets."""
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))

    # Guard against any accidental disk writes during the RAM-only benchmark.
    real_open = builtins.open

    def _no_write_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"Unexpected disk write attempted: {file!r} mode={mode!r}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _no_write_open)

    report = run_v38_perception_benchmark(iterations=10)

    assert report["mode"] == "v38_perception"
    assert report["offline"] is True
    assert report["iterations"] == 10
    assert report["elements_per_scene"] == 120
    assert 0 < report["deduped_elements"] < 120
    assert report["redacted_password_fields"] >= 2
    assert any("GeForce NOW" in s and "1920x1080" in s for s in report["scenes"])
    assert any("OBS Studio" in s and "1280x720" in s for s in report["scenes"])

    for key in BENCH_STAGE_KEYS:
        stage = report[key]
        p50, p95 = stage["p50"], stage["p95"]
        assert isinstance(p50, float) and math.isfinite(p50) and p50 >= 0.0
        assert isinstance(p95, float) and math.isfinite(p95) and p95 >= 0.0
        assert p50 <= p95
        assert stage["samples"] == 10

    assert report["direct_hit_ms"]["p50"] < 25.0
    assert report["spatial_anchor_ms"]["p50"] < 15.0
    assert report["stencil_guard_ms"]["p50"] < 15.0
    assert report["foveated_crop_ms"]["p50"] < 50.0

    assert report["verifications"]["direct_hit_status"] == "hit"
    assert report["verifications"]["spatial_anchor_label"] == "Play"
    assert report["verifications"]["foveated_crop_size"] == [448, 448]
    assert report["verifications"]["stencil_passed"] is True

    assert report["legacy_baseline_ms"] == LEGACY_BASELINE_MS == 4000.0
    assert 0.0 < report["estimated_e2e_direct_hit_ms"] < report["estimated_e2e_foveated_ms"] < LEGACY_BASELINE_MS
    assert report["speedup_vs_legacy"]["direct_hit_x"] > report["speedup_vs_legacy"]["foveated_x"] > 1.0
    assert list(tmp_path.iterdir()) == []


def test_v38_bench_table_and_cli_json_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Table formatting renders all stages + speedup; bench.py supports perception & --json."""
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))

    report = run_benchmark(iterations=5, mode="perception")
    table = format_v38_bench_table(report)
    assert format_benchmark_report(report) == table

    for key in BENCH_STAGE_KEYS:
        assert key in table
    assert "E2E Direct-Hit" in table
    assert "E2E Foveated" in table
    assert "4000 ms legacy baseline" in table
    assert "faster than" in table

    parsed = json.loads(dump_benchmark_json(report))
    assert parsed["mode"] == "v38_perception"
    assert parsed["direct_hit_ms"]["samples"] == 5

    rc = bench_main(["--perception", "--iterations", "5", "--json"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["mode"] == "v38_perception"
    assert cli_payload["verifications"]["direct_hit_status"] == "hit"
    assert list(tmp_path.iterdir()) == []
