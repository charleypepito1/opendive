"""Deterministic RAM-only latency benchmark for OpenDive v3.8 System-1 perception stages."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferSnapshot, TileChurnGovernor
from opendive_daemon.direct_hit_resolver import DirectHitResolver
from opendive_mcp.foveated_escalation import DEFAULT_FOVEATED_SIZE, build_foveated_crop
from opendive_mcp.pixel_stencil_guard import verify_pre_click_stencil
from opendive_mcp.system1_grounded_planner import find_spatial_anchor_crop
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig
from opendive_protocol.events import ScreenRect

LEGACY_BASELINE_MS = 4000.0
LOCAL_CLICK_DISPATCH_ESTIMATE_MS = 12.0
FOVEATED_VLM_ESTIMATE_MS = 650.0
BENCH_STAGE_KEYS: tuple[str, ...] = (
    "gbuffer_update_ms", "tile_churn_ms", "direct_hit_ms",
    "spatial_anchor_ms", "foveated_crop_ms", "stencil_guard_ms",
)
_STAGE_NOTES: tuple[tuple[str, str], ...] = (
    ("gbuffer_update_ms", "120 UIA+OCR dedup + password redaction"),
    ("tile_churn_ms", "8x8 TileChurnGovernor frame diff"),
    ("direct_hit_ms", "DirectHitResolver ('click operator?')"),
    ("spatial_anchor_ms", "find_spatial_anchor_crop ('next to play?')"),
    ("foveated_crop_ms", "448x448 build_foveated_crop + Letterbox"),
    ("stencil_guard_ms", "64x64 verify_pre_click_stencil L1 check"),
)


@dataclass(frozen=True, slots=True)
class _BenchScene:
    name: str
    app_id: str
    window_title: str
    open_windows: tuple[str, ...]
    screen_size: tuple[int, int]
    window_bounds: ScreenRect
    uia_nodes: tuple[dict[str, Any], ...]
    ocr_elements: tuple[dict[str, Any], ...]
    before_img: Image.Image
    after_img: Image.Image
    churn_sigs: tuple[NDArray[np.int16], ...]


def _summarize_stage(times_ms: list[float]) -> dict[str, Any]:
    if not times_ms:
        return {"p50": 0.0, "p95": 0.0, "samples": 0}
    ordered = sorted(times_ms)
    idx = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    return {"p50": round(statistics.median(ordered), 3), "p95": round(ordered[idx], 3), "samples": len(ordered)}


def _make_desktop_images(width: int, height: int, *, seed: int) -> tuple[Image.Image, Image.Image]:
    """Synthesize deterministic RGB desktop frames in RAM with realistic UI bands."""
    r = np.broadcast_to(np.linspace(18, 44, height, dtype=np.uint8)[:, None], (height, width)).copy()
    g = np.broadcast_to(np.linspace(22, 58, width, dtype=np.uint8)[None, :], (height, width)).copy()
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2 + (seed % 29)).astype(np.uint8)
    rgb = np.stack((r, g, b), axis=-1)
    rgb[0:48, :, :], rgb[48:height, 0:220, :] = (32, 38, 52), (26, 30, 42)
    rgb[340:490, 620 : min(width, 1180), :] = (46, 118, 72)
    rgb[396:456, 700:860, :], rgb[396:456, 900:1060, :] = (76, 185, 62), (64, 132, 224)
    after_rgb = rgb.copy()
    after_rgb[:, ::4, 0] = np.minimum(255, after_rgb[:, ::4, 0].astype(np.uint16) + 1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB"), Image.fromarray(after_rgb, mode="RGB")


def _make_churn_signatures(seed: int) -> tuple[NDArray[np.int16], ...]:
    """Generate 8 deterministic 32x32 luma signatures with a churning media pane + occasional UI flip."""
    base = np.full((32, 32), 40 + (seed % 15), dtype=np.int16)
    sigs: list[NDArray[np.int16]] = []
    for step in range(8):
        frame = base.copy()
        frame[8:24, 12:28] = 60 + ((step * 37 + seed * 11) % 140)
        if step % 3 == 0:
            frame[0:4, 0:8] = 155 if (step % 2 == 0) else 85
        sigs.append(frame)
    return tuple(sigs)


def _build_scene(
    *, name: str, app_id: str, window_title: str, open_windows: tuple[str, ...],
    screen_size: tuple[int, int], featured_labels: tuple[str, ...], seed: int,
) -> _BenchScene:
    """Create a deterministic 120-element (60 UIA + 60 OCR) scene with overlaps and password fields."""
    width, height = screen_size
    uia_nodes: list[dict[str, Any]] = [
        {"id": f"{name}:play", "label": "Play", "role": "button", "bounds": (710, 404, 140, 44), "supports_invoke": True},
        {"id": f"{name}:operator", "label": "Operator", "role": "button", "bounds": (910, 404, 140, 44), "supports_invoke": True},
        {"id": f"{name}:pw_account", "label": "super-secret-token-1", "role": "passwordbox", "bounds": (40, 520, 170, 32), "is_password": True},
        {"id": f"{name}:pw_stream", "label": "live_stream_key_9981", "role": "passwordfield", "bounds": (40, 564, 170, 32), "is_password": True},
    ]
    for idx, label in enumerate(featured_labels):
        col, row = idx % 4, idx // 4
        uia_nodes.append({
            "id": f"{name}:feat_{idx}", "label": label, "role": "button" if idx % 2 == 0 else "tab",
            "bounds": (260 + col * 210, 84 + row * 56, 176, 38), "supports_invoke": idx % 2 == 0,
        })
    while len(uia_nodes) < 60:
        idx = len(uia_nodes)
        col, row = idx % 6, idx // 6
        x = 24 + (col * max(160, (width - 180) // 6))
        y = 64 + (row * 58) % max(120, height - 120)
        if 380 <= y <= 470 and 680 <= x <= 1080:
            y = max(64, y - 140)
        uia_nodes.append({
            "id": f"{name}:uia_{idx}", "label": f"{app_id} Control {idx}",
            "role": "menuitem" if idx % 3 == 0 else "button", "bounds": (x, y, 132, 34), "supports_invoke": idx % 2 == 0,
        })

    ocr_elements: list[dict[str, Any]] = []
    for idx in range(16):
        bx, by, bw, bh = uia_nodes[idx]["bounds"]
        ocr_elements.append({"text": uia_nodes[idx]["label"], "bounds": (bx + 2, by + 1, bw - 2, bh - 2), "confidence": 0.94})
    for idx in range(44):
        col, row = idx % 5, idx // 5
        x = 250 + (col * max(165, (width - 320) // 5))
        y = 240 + (row * 48) % max(140, height - 280)
        if 380 <= y <= 470 and 680 <= x <= 1080:
            y = min(height - 60, y + 120)
        ocr_elements.append({"text": f"Canvas Item {idx + 1}", "bounds": (x, y, 128, 28), "confidence": 0.89})

    before_img, after_img = _make_desktop_images(width, height, seed=seed)
    return _BenchScene(
        name=name, app_id=app_id, window_title=window_title, open_windows=open_windows, screen_size=screen_size,
        window_bounds=ScreenRect(x=0.0, y=0.0, width=float(width), height=float(height), display_scale=1.0),
        uia_nodes=tuple(uia_nodes), ocr_elements=tuple(ocr_elements),
        before_img=before_img, after_img=after_img, churn_sigs=_make_churn_signatures(seed),
    )


def _build_default_scenes() -> tuple[_BenchScene, _BenchScene]:
    wins = ("GeForce NOW", "OBS Studio 30.2 - Profile: Stream", "Visual Studio Code - opendive")
    return (
        _build_scene(
            name="geforce_now", app_id="GeForce NOW", window_title="GeForce NOW - Library",
            open_windows=wins, screen_size=(1920, 1080), seed=17,
            featured_labels=(
                "Library", "Games", "Settings", "Server Status", "Network Test", "Controller",
                "Cloud Sync", "Rewards", "RTX On", "FPS Overlay", "Mic Toggle", "Highlights",
            ),
        ),
        _build_scene(
            name="obs_studio", app_id="OBS Studio", window_title="OBS Studio 30.2 - Profile: Stream",
            open_windows=wins, screen_size=(1280, 720), seed=31,
            featured_labels=(
                "Start Streaming", "Start Recording", "Studio Mode", "Virtual Camera", "Audio Mixer", "Scene Transitions",
                "Game Capture", "Display Capture", "Mic/Aux", "Desktop Audio", "Stats Dock", "Replay Buffer",
            ),
        ),
    )


def run_v38_perception_benchmark(iterations: int = 25) -> dict[str, Any]:
    """Run deterministic offline RAM-only benchmarks for all v3.8 System-1 local perception stages."""
    iters = max(1, int(iterations))
    scenes = _build_default_scenes()
    resolver, safety = DirectHitResolver(), SafetyConfig()
    governor = TileChurnGovernor()
    gbuffer = DesktopGBuffer(churn_governor=governor)
    timings: dict[str, list[float]] = {k: [] for k in BENCH_STAGE_KEYS}
    last_snap: GBufferSnapshot | None = None
    last_hit_status, last_anchor_label, last_crop_size, last_stencil_passed = "miss", "", (0, 0), False

    for i in range(iters):
        scene, ts = scenes[i % len(scenes)], 1000.0 + (i * 0.033)
        probe = ContextProbe(utterance="", active_app=scene.app_id, active_window_title=scene.window_title)
        t0 = time.perf_counter()
        snap = gbuffer.update_from_sources(
            app_id=scene.app_id, window_title=scene.window_title, open_windows=scene.open_windows,
            uia_nodes=scene.uia_nodes, ocr_elements=scene.ocr_elements, now=ts,
        )
        timings["gbuffer_update_ms"].append((time.perf_counter() - t0) * 1000.0)
        last_snap = snap
        t0 = time.perf_counter()
        governor.update(scene.churn_sigs[i % len(scene.churn_sigs)], screen_size=scene.screen_size, now=ts)
        timings["tile_churn_ms"].append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        hit = resolver.resolve("Can you click operator?", snap, probe=probe, safety=safety)
        timings["direct_hit_ms"].append((time.perf_counter() - t0) * 1000.0)
        last_hit_status = hit.status
        t0 = time.perf_counter()
        anchor = find_spatial_anchor_crop("Can you click the dots next to play?", snap, probe=probe, safety=safety)
        timings["spatial_anchor_ms"].append((time.perf_counter() - t0) * 1000.0)
        last_anchor_label = anchor.anchor_label if anchor is not None else ""
        boxes = anchor.candidate_boxes if anchor is not None else ((710.0, 404.0, 140.0, 44.0),)
        t0 = time.perf_counter()
        crop_img, _xform = build_foveated_crop(
            scene.before_img, boxes, window_bounds=scene.window_bounds, crop_size=DEFAULT_FOVEATED_SIZE,
        )
        timings["foveated_crop_ms"].append((time.perf_counter() - t0) * 1000.0)
        last_crop_size = crop_img.size
        target_xy = hit.element.center if hit.element is not None else (980.0, 426.0)
        t0 = time.perf_counter()
        stencil = verify_pre_click_stencil(scene.before_img, scene.after_img, target_xy, window_bounds=scene.window_bounds)
        timings["stencil_guard_ms"].append((time.perf_counter() - t0) * 1000.0)
        last_stencil_passed = stencil.passed

    stages = {k: _summarize_stage(timings[k]) for k in BENCH_STAGE_KEYS}
    e2e_direct = round(stages["direct_hit_ms"]["p50"] + stages["stencil_guard_ms"]["p50"] + LOCAL_CLICK_DISPATCH_ESTIMATE_MS, 2)
    e2e_foveated = round(
        stages["spatial_anchor_ms"]["p50"] + stages["foveated_crop_ms"]["p50"]
        + stages["stencil_guard_ms"]["p50"] + FOVEATED_VLM_ESTIMATE_MS + LOCAL_CLICK_DISPATCH_ESTIMATE_MS,
        2,
    )
    return {
        "mode": "v38_perception", "offline": True, "iterations": iters,
        "scenes": [f"{s.app_id} ({s.screen_size[0]}x{s.screen_size[1]})" for s in scenes],
        "elements_per_scene": len(scenes[0].uia_nodes) + len(scenes[0].ocr_elements),
        "deduped_elements": len(last_snap.elements) if last_snap is not None else 0,
        "redacted_password_fields": sum(1 for el in (last_snap.elements if last_snap else ()) if el.label == "[REDACTED]"),
        **stages,
        "legacy_baseline_ms": LEGACY_BASELINE_MS,
        "estimated_e2e_direct_hit_ms": e2e_direct,
        "estimated_e2e_foveated_ms": e2e_foveated,
        "speedup_vs_legacy": {
            "direct_hit_x": round(LEGACY_BASELINE_MS / max(e2e_direct, 0.01), 1),
            "foveated_x": round(LEGACY_BASELINE_MS / max(e2e_foveated, 0.01), 1),
        },
        "assumptions": {
            "legacy_baseline_ms": LEGACY_BASELINE_MS,
            "local_click_dispatch_ms": LOCAL_CLICK_DISPATCH_ESTIMATE_MS,
            "foveated_vlm_rtt_ms": FOVEATED_VLM_ESTIMATE_MS,
        },
        "verifications": {
            "direct_hit_status": last_hit_status, "spatial_anchor_label": last_anchor_label,
            "foveated_crop_size": list(last_crop_size), "stencil_passed": last_stencil_passed,
        },
    }


def format_v38_bench_table(report: dict[str, Any]) -> str:
    """Render a crisp terminal table for ``run_v38_perception_benchmark`` output."""
    scenes_str = ", ".join(str(s) for s in report.get("scenes", ()))
    rule = "-" * 96
    lines = [
        f"OpenDive v3.8 System-1 Perception Benchmark ({report.get('iterations', 0)} iters · "
        f"{report.get('elements_per_scene', 120)} UIA+OCR elements · {scenes_str})",
        rule, f"{'Stage':<20} | {'p50 (ms)':>10} | {'p95 (ms)':>10} | {'N':>4} | Notes", rule,
    ]
    for key, note in _STAGE_NOTES:
        s = report[key]
        p50, p95, n = float(s["p50"]), float(s["p95"]), int(s.get("samples", 0))
        lines.append(
            f"{key:<20} | {(f'{p50:.3f}' if math.isfinite(p50) else 'n/a'):>10} | "
            f"{(f'{p95:.3f}' if math.isfinite(p95) else 'n/a'):>10} | {n:>4} | {note}"
        )
    sp = report["speedup_vs_legacy"]
    lines.extend([
        rule,
        f"  E2E Direct-Hit (Level 0):  {report['estimated_e2e_direct_hit_ms']:>7.2f} ms  "
        f"({sp['direct_hit_x']:>5.1f}x faster than {report['legacy_baseline_ms']:.0f} ms legacy baseline)",
        f"  E2E Foveated   (Level 1):  {report['estimated_e2e_foveated_ms']:>7.2f} ms  "
        f"({sp['foveated_x']:>5.1f}x faster than {report['legacy_baseline_ms']:.0f} ms legacy baseline)",
        f"  Scene hygiene: {report.get('deduped_elements', 0)}/{report.get('elements_per_scene', 120)} deduped · "
        f"{report.get('redacted_password_fields', 0)} password fields redacted · "
        f"direct_hit={report.get('verifications', {}).get('direct_hit_status', '-')}",
    ])
    return "\n".join(lines)


__all__ = [
    "BENCH_STAGE_KEYS", "FOVEATED_VLM_ESTIMATE_MS", "LEGACY_BASELINE_MS",
    "LOCAL_CLICK_DISPATCH_ESTIMATE_MS", "format_v38_bench_table", "run_v38_perception_benchmark",
]
