"""Micro-benchmark harness (``opendive bench``) measuring routing, capture, bilingual STT, and cold mic open."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import platform
import statistics
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import psutil
from PIL import Image

from opendive_audio.warm_stt import (
    SherpaQwen3AsrTranscriber,
    WarmWhisperServerTranscriber,
    find_bilingual_whisper_model,
    find_whisper_server_binary,
)
from opendive_audio.whisper_stt import find_whisper_cli_and_model
from opendive_daemon.bench_v38 import (
    LEGACY_BASELINE_MS,
    format_v38_bench_table,
    run_v38_perception_benchmark,
)
from opendive_daemon.hardware_probe import probe_gpu_info
from opendive_mcp.vision_helpers import image_to_jpeg_bytes
from opendive_mcp.vision_tier3 import image_to_png_bytes, letterbox_pad_image
from opendive_mcp.visual_planner import resolve_vision_planner_endpoint
from opendive_protocol.actions import MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import TriggerSource
from opendive_router import match_fastpath

BenchMode = Literal["all", "v2", "perception"]
BenchStatus = Literal["measured", "missing"]
COLD_MIC_BUDGET_MS = 100.0


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def make_synthetic_speech_buffer(duration_s: float = 1.5, sample_rate: int = 16000) -> np.ndarray:
    """Create a deterministic speech-band float32 audio buffer for repeatable STT benchmarks."""
    n = max(int(sample_rate * 0.25), int(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    env = np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32))
    wave = 0.22 * np.sin(2.0 * np.pi * 180.0 * t) + 0.14 * np.sin(2.0 * np.pi * 540.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1200.0 * t)
    return (wave * env).astype(np.float32)


def _missing_stt_entry(*, engine: str, license_spdx: str, language: str, reason: str, model: str | None = None) -> dict[str, Any]:
    return {
        "engine": engine, "status": "missing", "p50_ms": None, "p95_ms": None, "samples": 0,
        "language": language, "license": license_spdx, "model": model, "transcript": None, "reason": reason,
    }


def _tx_available(tx: Any) -> bool:
    attr = getattr(tx, "is_available", True)
    return bool(attr()) if callable(attr) else bool(attr)


def _time_transcriber(
    tx: Any, audio: np.ndarray, *, sample_rate: int, iterations: int,
    engine: str, license_spdx: str, language: str, model: str | None,
) -> dict[str, Any]:
    times: list[float] = []
    last_text = ""
    chunk_size = max(160, sample_rate // 10)
    for _ in range(max(1, iterations)):
        if hasattr(tx, "start_stream") and hasattr(tx, "feed_chunk") and hasattr(tx, "finalize_stream"):
            tx.start_stream()
            for idx in range(0, audio.size, chunk_size):
                tx.feed_chunk(audio[idx : idx + chunk_size], sample_rate)
            t0 = time.perf_counter()
            text, reported_ms = tx.finalize_stream()
            wall_ms = (time.perf_counter() - t0) * 1000.0
        elif hasattr(tx, "transcribe_samples"):
            t0 = time.perf_counter()
            text, reported_ms = tx.transcribe_samples(audio)
            wall_ms = (time.perf_counter() - t0) * 1000.0
        else:
            return _missing_stt_entry(
                engine=engine, license_spdx=license_spdx, language=language,
                reason="unsupported_transcriber_interface", model=model,
            )
        dbg = str(getattr(tx, "last_debug", "") or "")
        if any(tok in dbg for tok in ("_err:", "spawn_failed", "startup_timeout", "exited:", "unavailable")):
            return _missing_stt_entry(
                engine=engine, license_spdx=license_spdx, language=language,
                reason=dbg or "engine_execution_failed", model=model,
            )
        last_text = str(text)
        times.append(round(float(reported_ms) if float(reported_ms) > 0.0 else wall_ms, 2))
    return {
        "engine": engine, "status": "measured", "p50_ms": round(statistics.median(times), 2),
        "p95_ms": _pct(times, 95), "samples": len(times), "language": language,
        "license": license_spdx, "model": model, "transcript": last_text, "reason": None,
    }


def _bench_one_engine(
    *, engine: str, tx: Any, owned: bool, audio: np.ndarray, sample_rate: int, iterations: int,
    allow_spawn: bool, license_spdx: str, language: str, model: str | None, missing_reason: str,
) -> dict[str, Any]:
    try:
        if not _tx_available(tx):
            return _missing_stt_entry(
                engine=engine, license_spdx=license_spdx, language=language, reason=missing_reason, model=model
            )
        if owned and not allow_spawn:
            return _missing_stt_entry(
                engine=engine, license_spdx=license_spdx, language=language,
                reason="live_stt_probe_disabled", model=model,
            )
        return _time_transcriber(
            tx, audio, sample_rate=sample_rate, iterations=iterations,
            engine=engine, license_spdx=license_spdx, language=language, model=model,
        )
    finally:
        if owned and hasattr(tx, "close"):
            with contextlib.suppress(Exception):
                tx.close()


def bench_stt_engines(
    *,
    audio: np.ndarray | None = None,
    sample_rate: int = 16000,
    iterations: int = 3,
    whisper_transcriber: Any | None = None,
    qwen3_transcriber: Any | None = None,
    allow_spawn: bool = False,
) -> dict[str, Any]:
    """Benchmark available local allowlisted bilingual STT engines with explicit ``measured | missing`` status."""
    buf = make_synthetic_speech_buffer(sample_rate=sample_rate) if audio is None else np.asarray(audio, dtype=np.float32).reshape(-1)
    iters = max(1, int(iterations))

    w_tx = whisper_transcriber if whisper_transcriber is not None else WarmWhisperServerTranscriber(language="auto")
    w_model = getattr(w_tx, "model_path", None)
    q_tx = qwen3_transcriber if qwen3_transcriber is not None else SherpaQwen3AsrTranscriber()
    q_dir = getattr(q_tx, "model_dir", None)

    return {
        "sample_rate": sample_rate,
        "audio_duration_s": round(buf.size / float(sample_rate), 2),
        "engines": {
            "whisper_server": _bench_one_engine(
                engine="whisper_server", tx=w_tx, owned=whisper_transcriber is None, audio=buf,
                sample_rate=sample_rate, iterations=iters, allow_spawn=allow_spawn, license_spdx="MIT",
                language=str(getattr(w_tx, "language", "auto")),
                model=w_model.name if w_model is not None else None,
                missing_reason="whisper_server_or_model_missing",
            ),
            "qwen3_asr": _bench_one_engine(
                engine="qwen3_asr", tx=q_tx, owned=qwen3_transcriber is None, audio=buf,
                sample_rate=sample_rate, iterations=iters, allow_spawn=allow_spawn,
                license_spdx=str(getattr(q_tx, "license_spdx", "Apache-2.0")), language="auto",
                model=q_dir.name if q_dir is not None else "qwen3-asr-0.6b-int8",
                missing_reason="sherpa_onnx_or_model_missing",
            ),
        },
    }


def bench_cold_mic_open(
    *,
    sample_rate: int = 16000,
    blocksize: int = 160,
    channels: int = 1,
    device: str | int | None = None,
    probe_hardware: bool = False,
    stream_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Measure cold mic stream open latency for ``mic_only_on_trigger`` (``measured | missing``)."""
    def _missing(reason: str) -> dict[str, Any]:
        return {"status": "missing", "open_ms": None, "budget_ms": COLD_MIC_BUDGET_MS, "within_budget": None, "reason": reason}

    if stream_factory is None and not probe_hardware:
        return _missing("hardware_probe_disabled")
    factory = stream_factory
    if factory is None:
        try:
            factory = importlib.import_module("sounddevice").InputStream
        except Exception as exc:
            return _missing(f"sounddevice_unavailable:{exc}")

    stream: Any = None
    started = time.perf_counter()
    try:
        stream = factory(samplerate=sample_rate, blocksize=blocksize, channels=channels, dtype="int16", device=device)
        if hasattr(stream, "start"):
            stream.start()
        open_ms = round((time.perf_counter() - started) * 1000.0, 2)
    except Exception as exc:
        return _missing(f"mic_open_failed:{exc}")
    finally:
        if stream is not None:
            for meth in ("stop", "close"):
                if hasattr(stream, meth):
                    with contextlib.suppress(Exception):
                        getattr(stream, meth)()

    return {
        "status": "measured", "open_ms": open_ms, "budget_ms": COLD_MIC_BUDGET_MS,
        "within_budget": open_ms < COLD_MIC_BUDGET_MS, "reason": None,
    }


def run_benchmark(
    config: OpenDiveConfig | None = None,
    *,
    iterations: int = 20,
    probe_live_stt: bool = False,
    probe_mic: bool = False,
    mode: BenchMode = "all",
) -> dict[str, Any]:
    """Measure local bilingual Tier-0 routing, JPEG vs PNG encoding, STT readiness/bench, cold mic open, and v3.8 perception."""
    if mode == "perception":
        return run_v38_perception_benchmark(iterations=max(1, int(iterations)))

    cfg = config or OpenDiveConfig()
    iters = max(3, int(iterations))
    gpu = probe_gpu_info()
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)

    sample_cmds = (
        "scroll down", "new tab", "go back", "reload page", "volume up", "open youtube",
        "ferme l'onglet", "descends d'une page", "monte le son", "ouvre youtube",
    )
    t0_times: list[float] = []
    macros = MacrosFile()
    for _ in range(iters):
        for cmd in sample_cmds:
            s = time.perf_counter()
            match_fastpath(cmd, macros=macros, apps=(), trigger_source=TriggerSource.HOTKEY)
            t0_times.append((time.perf_counter() - s) * 1000.0)

    frame = Image.new("RGB", (1920, 1080), (24, 28, 36))
    jpeg_times: list[float] = []
    png_times: list[float] = []
    jpeg_bytes = png_bytes = b""
    for _ in range(min(iters, 10)):
        t_j = time.perf_counter()
        jpeg_bytes = image_to_jpeg_bytes(frame, max_edge=cfg.vision.jpeg_max_edge, quality=cfg.vision.jpeg_quality)
        jpeg_times.append((time.perf_counter() - t_j) * 1000.0)
        t_p = time.perf_counter()
        padded, _ = letterbox_pad_image(frame, canvas_size=cfg.vision.letterbox_size)
        png_bytes = image_to_png_bytes(padded)
        png_times.append((time.perf_counter() - t_p) * 1000.0)

    w_server = find_whisper_server_binary()
    w_cli, w_model = find_whisper_cli_and_model()
    bilingual_model = find_bilingual_whisper_model() or w_model
    vision_ep = resolve_vision_planner_endpoint(cfg, probe_local=False)

    report: dict[str, Any] = {
        "hardware": {
            "os": platform.system(), "arch": platform.machine(), "ram_gb": ram_gb,
            "gpu_name": gpu.get("name"), "gpu_vram_gb": gpu.get("vram_gb"),
        },
        "tier0_ms": {"p50": round(statistics.median(t0_times), 3), "p95": _pct(t0_times, 95), "samples": len(t0_times)},
        "capture_encode": {
            "jpeg_720p_p50_ms": round(statistics.median(jpeg_times), 2), "jpeg_kb": round(len(jpeg_bytes) / 1024.0, 1),
            "png_1024_p50_ms": round(statistics.median(png_times), 2), "png_kb": round(len(png_bytes) / 1024.0, 1),
        },
        "stt_readiness": {
            "stt_engine_cfg": cfg.audio.stt_engine, "bypass_ns_for_stt": cfg.audio.bypass_ns_for_stt,
            "whisper_server_found": w_server is not None, "whisper_cli_found": w_cli is not None,
            "whisper_model_found": bilingual_model.name if bilingual_model is not None else None,
        },
        "stt_benchmarks": bench_stt_engines(iterations=min(iters, 3), allow_spawn=probe_live_stt),
        "cold_mic_open": bench_cold_mic_open(
            sample_rate=cfg.audio.sample_rate, blocksize=cfg.audio.blocksize,
            channels=cfg.audio.channels, device=cfg.audio.input_device, probe_hardware=probe_mic,
        ),
        "brain_readiness": {
            "skip_systemone_on_explicit_trigger": cfg.router.skip_systemone_on_explicit_trigger,
            "vision_provider": vision_ep.provider if vision_ep else None,
            "vision_model": vision_ep.model if vision_ep else None,
            "vision_wire_format": vision_ep.wire_format if vision_ep else None,
            "browser_bridge_port": cfg.mcp.browser_bridge_port if cfg.mcp.browser_bridge_enabled else None,
        },
    }
    if mode == "all":
        report["v38_perception"] = run_v38_perception_benchmark(iterations=min(iters, 25))
    return report


def _fmt_stt_entry(entry: dict[str, Any]) -> str:
    if entry["status"] == "measured":
        return f"measured p50={entry['p50_ms']} ms (p95={entry['p95_ms']} ms, lang={entry['language']}, {entry['license']})"
    return f"missing ({entry['reason']})"


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Render a concise plain-English latency & readiness report."""
    if report.get("mode") == "v38_perception":
        return format_v38_bench_table(report)
    hw, t0, enc = report["hardware"], report["tier0_ms"], report["capture_encode"]
    stt, br = report["stt_readiness"], report["brain_readiness"]
    stt_b = report.get("stt_benchmarks", {}).get("engines", {})
    mic = report.get("cold_mic_open", {})
    mic_str = (
        f"measured {mic['open_ms']} ms (budget < {mic['budget_ms']} ms)"
        if mic.get("status") == "measured"
        else f"missing ({mic.get('reason', 'unavailable')})"
    )
    lines = [
        "OpenDive Snappy v2 Benchmark",
        f"  Host: {hw['os']} ({hw['arch']}) · {hw['ram_gb']} GB RAM · GPU: {hw['gpu_name'] or 'none'} ({hw['gpu_vram_gb'] or 0} GB)",
        f"  Tier-0 Fast-Path: p50={t0['p50']} ms, p95={t0['p95']} ms ({t0['samples']} cmds)",
        f"  Frame Encode: JPEG 720p p50={enc['jpeg_720p_p50_ms']} ms ({enc['jpeg_kb']} KB) vs PNG 1024px p50={enc['png_1024_p50_ms']} ms ({enc['png_kb']} KB)",
        f"  Voice STT: engine={stt['stt_engine_cfg']} · bypass_ns={stt['bypass_ns_for_stt']} · whisper-server={'yes' if stt['whisper_server_found'] else 'no'} · model={stt['whisper_model_found'] or 'moonshine'}",
        f"  Bilingual STT Bench: whisper-server={_fmt_stt_entry(stt_b['whisper_server'])} · qwen3-asr={_fmt_stt_entry(stt_b['qwen3_asr'])}"
        if "whisper_server" in stt_b and "qwen3_asr" in stt_b
        else "  Bilingual STT Bench: missing (not run)",
        f"  Cold Mic Open: {mic_str}",
        f"  Vision Brain: {br['vision_provider'] or 'none'}:{br['vision_model'] or 'none'} ({br['vision_wire_format'] or '-'}) · skip_kev4b_explicit={br['skip_systemone_on_explicit_trigger']}",
        f"  Turbo Browser Bridge: ws://127.0.0.1:{br['browser_bridge_port']}/browser" if br["browser_bridge_port"] else "  Turbo Browser Bridge: disabled",
    ]
    if isinstance(report.get("v38_perception"), dict):
        lines.extend(["", format_v38_bench_table(report["v38_perception"])])
    return "\n".join(lines)


def dump_benchmark_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2)


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint supporting ``--mode perception`` and ``--json``."""
    parser = argparse.ArgumentParser(description="OpenDive latency benchmark harness")
    parser.add_argument("--mode", choices=("all", "v2", "perception"), default="all", help="Benchmark suite to run.")
    parser.add_argument("--perception", action="store_true", help="Shorthand for --mode perception.")
    parser.add_argument("--iterations", type=int, default=20, help="Benchmark iterations.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON benchmark report.")
    args = parser.parse_args(argv)
    selected_mode: BenchMode = "perception" if args.perception else args.mode
    report = run_benchmark(iterations=int(args.iterations), mode=selected_mode)
    print(dump_benchmark_json(report) if args.as_json else format_benchmark_report(report))
    return 0


__all__ = [
    "COLD_MIC_BUDGET_MS", "LEGACY_BASELINE_MS", "BenchMode", "BenchStatus",
    "bench_cold_mic_open", "bench_stt_engines", "dump_benchmark_json",
    "format_benchmark_report", "format_v38_bench_table", "main",
    "make_synthetic_speech_buffer", "run_benchmark", "run_v38_perception_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
