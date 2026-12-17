"""Micro-benchmark harness (``opendive bench``) measuring real Snappy v2 stage latencies."""

from __future__ import annotations

import json
import platform
import statistics
import time
from typing import Any

import psutil
from PIL import Image

from opendive_audio.warm_stt import find_whisper_server_binary
from opendive_audio.whisper_stt import find_whisper_cli_and_model
from opendive_daemon.hardware_probe import probe_gpu_info
from opendive_mcp.vision_helpers import image_to_jpeg_bytes
from opendive_mcp.vision_tier3 import image_to_png_bytes, letterbox_pad_image
from opendive_mcp.visual_planner import resolve_vision_planner_endpoint
from opendive_protocol.actions import MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import TriggerSource
from opendive_router import match_fastpath


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((p / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def run_benchmark(config: OpenDiveConfig | None = None, *, iterations: int = 20) -> dict[str, Any]:
    """Measure local Tier-0 routing, JPEG vs PNG encoding, hardware GPU, and runtime readiness."""
    cfg = config or OpenDiveConfig()
    iters = max(3, int(iterations))
    gpu = probe_gpu_info()
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)

    # 1. Tier-0 / 1.5 fast-path latency
    sample_cmds = ("scroll down", "new tab", "go back", "reload page", "volume up", "open youtube")
    t0_times: list[float] = []
    macros = MacrosFile()
    for _ in range(iters):
        for cmd in sample_cmds:
            s = time.perf_counter()
            match_fastpath(cmd, macros=macros, apps=(), trigger_source=TriggerSource.HOTKEY)
            t0_times.append((time.perf_counter() - s) * 1000.0)

    # 2. Image wire format benchmark (1920x1080 synthetic frame: JPEG Q80 1280px vs PNG 1024px)
    frame = Image.new("RGB", (1920, 1080), (24, 28, 36))
    jpeg_times: list[float] = []
    png_times: list[float] = []
    jpeg_bytes = b""
    png_bytes = b""
    for _ in range(min(iters, 10)):
        t_j = time.perf_counter()
        jpeg_bytes = image_to_jpeg_bytes(frame, max_edge=cfg.vision.jpeg_max_edge, quality=cfg.vision.jpeg_quality)
        jpeg_times.append((time.perf_counter() - t_j) * 1000.0)

        t_p = time.perf_counter()
        padded, _ = letterbox_pad_image(frame, canvas_size=cfg.vision.letterbox_size)
        png_bytes = image_to_png_bytes(padded)
        png_times.append((time.perf_counter() - t_p) * 1000.0)

    # 3. Voice & Vision runtime readiness
    w_server = find_whisper_server_binary()
    w_cli, w_model = find_whisper_cli_and_model()
    vision_ep = resolve_vision_planner_endpoint(cfg, probe_local=False)

    return {
        "hardware": {
            "os": platform.system(),
            "arch": platform.machine(),
            "ram_gb": ram_gb,
            "gpu_name": gpu.get("name"),
            "gpu_vram_gb": gpu.get("vram_gb"),
        },
        "tier0_ms": {
            "p50": round(statistics.median(t0_times), 3),
            "p95": _pct(t0_times, 95),
            "samples": len(t0_times),
        },
        "capture_encode": {
            "jpeg_720p_p50_ms": round(statistics.median(jpeg_times), 2),
            "jpeg_kb": round(len(jpeg_bytes) / 1024.0, 1),
            "png_1024_p50_ms": round(statistics.median(png_times), 2),
            "png_kb": round(len(png_bytes) / 1024.0, 1),
        },
        "stt_readiness": {
            "stt_engine_cfg": cfg.audio.stt_engine,
            "bypass_ns_for_stt": cfg.audio.bypass_ns_for_stt,
            "whisper_server_found": w_server is not None,
            "whisper_cli_found": w_cli is not None,
            "whisper_model_found": w_model.name if w_model is not None else None,
        },
        "brain_readiness": {
            "skip_systemone_on_explicit_trigger": cfg.router.skip_systemone_on_explicit_trigger,
            "vision_provider": vision_ep.provider if vision_ep else None,
            "vision_model": vision_ep.model if vision_ep else None,
            "vision_wire_format": vision_ep.wire_format if vision_ep else None,
            "browser_bridge_port": cfg.mcp.browser_bridge_port if cfg.mcp.browser_bridge_enabled else None,
        },
    }


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Render a concise plain-English latency & readiness report."""
    hw = report["hardware"]
    t0 = report["tier0_ms"]
    enc = report["capture_encode"]
    stt = report["stt_readiness"]
    br = report["brain_readiness"]
    lines = [
        "OpenDive Snappy v2 Benchmark",
        f"  Host: {hw['os']} ({hw['arch']}) · {hw['ram_gb']} GB RAM · GPU: {hw['gpu_name'] or 'none'} ({hw['gpu_vram_gb'] or 0} GB)",
        f"  Tier-0 Fast-Path: p50={t0['p50']} ms, p95={t0['p95']} ms ({t0['samples']} cmds)",
        f"  Frame Encode: JPEG 720p p50={enc['jpeg_720p_p50_ms']} ms ({enc['jpeg_kb']} KB) vs PNG 1024px p50={enc['png_1024_p50_ms']} ms ({enc['png_kb']} KB)",
        f"  Voice STT: engine={stt['stt_engine_cfg']} · bypass_ns={stt['bypass_ns_for_stt']} · whisper-server={'yes' if stt['whisper_server_found'] else 'no'} · model={stt['whisper_model_found'] or 'moonshine'}",
        f"  Vision Brain: {br['vision_provider'] or 'none'}:{br['vision_model'] or 'none'} ({br['vision_wire_format'] or '-'}) · skip_kev4b_explicit={br['skip_systemone_on_explicit_trigger']}",
        f"  Turbo Browser Bridge: ws://127.0.0.1:{br['browser_bridge_port']}/browser" if br["browser_bridge_port"] else "  Turbo Browser Bridge: disabled",
    ]
    return "\n".join(lines)


def dump_benchmark_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2)


__all__ = ["dump_benchmark_json", "format_benchmark_report", "run_benchmark"]
