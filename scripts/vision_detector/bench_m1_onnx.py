"""Benchmark any exported OpenDive UI detector ONNX model on Apple Silicon CoreML vs CPU.

Usage:
    uv run python scripts/vision_detector/bench_m1_onnx.py --model ~/.cache/opendive/models/opendive-ui-detector.onnx
    uv run python scripts/vision_detector/bench_m1_onnx.py --decode-bench
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image

from opendive_mcp.gbuffer_vision_onnx import (
    UI_VISUAL_CLASSES,
    OnnxVisualGBufferDetector,
    decode_detector_outputs,
    discover_ui_detector_onnx,
)


def _bench_provider(model_path: Path, *, prefer_coreml: bool, runs: int, img: Image.Image) -> dict[str, float | str | int]:
    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    det = OnnxVisualGBufferDetector(model_path, prefer_coreml=prefer_coreml)
    # Warmup
    marks = det.detect(img)
    rss_after = proc.memory_info().rss / (1024 * 1024)
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        marks = det.detect(img)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = statistics.median(times)
    p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
    return {
        "provider": det.active_provider or "unavailable",
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 1),
        "detections": len(marks),
    }


def _bench_decoder_only(runs: int) -> None:
    rng = np.random.default_rng(7)
    n_cls = len(UI_VISUAL_CLASSES)
    yolox_out = np.zeros((1, 3549, 5 + n_cls), dtype=np.float32)
    yolox_out[0, :, :4] = rng.uniform(20.0, 380.0, size=(3549, 4))
    yolox_out[0, :40, 4] = rng.uniform(0.5, 0.95, size=40)
    yolox_out[0, :40, 5:] = rng.uniform(0.0, 0.9, size=(40, n_cls))

    detr_boxes = rng.uniform(0.1, 0.9, size=(1, 300, 4)).astype(np.float32)
    detr_logits = rng.normal(-3.0, 2.0, size=(1, 300, n_cls)).astype(np.float32)

    for label, outs in (("YOLOX postprocess+NMS", (yolox_out,)), ("RF-DETR decode", (detr_boxes, detr_logits))):
        ts = []
        n_det = 0
        for _ in range(runs):
            t0 = time.perf_counter()
            res = decode_detector_outputs(outs, input_hw=(416, 416), scale=416 / 1440.0, img_wh=(1440, 900), class_names=UI_VISUAL_CLASSES)
            ts.append((time.perf_counter() - t0) * 1000.0)
            n_det = len(res)
        print(f"{label:24s} p50={statistics.median(ts):.2f} ms  dets={n_det}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark OpenDive G-Buffer ONNX visual detector on local hardware.")
    ap.add_argument("--model", type=Path, default=None, help="Path to exported .onnx UI detector")
    ap.add_argument("--runs", type=int, default=20, help="Timed iterations per execution provider")
    ap.add_argument("--decode-bench", action="store_true", help="Benchmark pure-NumPy YOLOX & RF-DETR decoding only")
    args = ap.parse_args(argv)

    if args.decode_bench:
        _bench_decoder_only(max(5, args.runs))
        return 0

    model_path = args.model or discover_ui_detector_onnx()
    if model_path is None or not model_path.is_file():
        print("No local opendive-ui-detector.onnx found. Train via scripts/vision_detector/train_ui_detector_colab.ipynb or pass --decode-bench.")
        return 1

    img = Image.new("RGB", (1440, 900), (24, 26, 30))
    print(f"Benchmarking {model_path.name} ({model_path.stat().st_size / (1024 * 1024):.1f} MB) on {sys.platform}...")
    if sys.platform == "darwin":
        res_cm = _bench_provider(model_path, prefer_coreml=True, runs=args.runs, img=img)
        print(f"  CoreML EP -> {res_cm}")
    res_cpu = _bench_provider(model_path, prefer_coreml=False, runs=args.runs, img=img)
    print(f"  CPU EP    -> {res_cpu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
