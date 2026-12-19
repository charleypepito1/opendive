"""Unit tests for v3.7 Pre-Click 64x64 Pixel Stencil Guard and 3-Level Foveated Escalation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from opendive_mcp.ax_pruner import (
    UNTRUSTED_CLOSE_TAG,
    UNTRUSTED_OPEN_TAG,
    wrap_untrusted_ui_state,
)
from opendive_mcp.foveated_escalation import (
    AX_COVERAGE_DEFICIT_THRESHOLD,
    DEFAULT_FOVEATED_SIZE,
    MAX_GBUFFER_CONTEXT_CHARS,
    build_foveated_crop,
    build_gbuffer_prompt_context,
    select_escalation_level,
)
from opendive_mcp.pixel_stencil_guard import (
    DEFAULT_MAX_L1_DRIFT,
    STENCIL_PATCH_SIZE,
    capture_patch_64,
    compare_stencil,
    is_frame_quiescent,
    verify_pre_click_stencil,
)
from opendive_mcp.vision_tier3 import (
    OutOfContentBoundsError,
    map_logical_point_to_normalized,
    unmap_normalized_point,
)
from opendive_protocol.events import ScreenPoint, ScreenRect


def _make_textured_frame(width: int, height: int) -> Image.Image:
    """Create an in-memory synthetic UI image with deterministic texture (RAM-only)."""
    xs = np.linspace(20, 210, width, dtype=np.uint8)
    ys = np.linspace(30, 190, height, dtype=np.uint8)
    grid_x, grid_y = np.meshgrid(xs, ys)
    rgb = np.stack([grid_x, grid_y, ((grid_x.astype(np.uint16) + grid_y.astype(np.uint16)) // 2).astype(np.uint8)], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


# ---------------------------------------------------------------------------
# Pre-Click 64x64 Pixel Stencil Guard & Quiescence Gate
# ---------------------------------------------------------------------------


def test_stencil_identical_frame_passes_with_zero_drift() -> None:
    frame = _make_textured_frame(800, 600)
    res = verify_pre_click_stencil(frame, frame.copy(), (400.0, 300.0))
    assert res.passed is True
    assert res.l1_drift == 0.0
    assert res.max_delta == 0.0
    assert res.patch_size == STENCIL_PATCH_SIZE
    assert res.reason == "stencil_ok"
    assert res.elapsed_ms < 5.0


def test_stencil_popup_over_click_point_triggers_veto() -> None:
    before = _make_textured_frame(800, 600)
    after = before.copy()
    draw = ImageDraw.Draw(after)
    # Render a bright modal popup directly over the target click coordinate (400, 300).
    draw.rectangle((360, 260, 460, 350), fill=(255, 255, 255))

    res = verify_pre_click_stencil(before, after, (400.0, 300.0))
    assert res.passed is False
    assert res.l1_drift > DEFAULT_MAX_L1_DRIFT
    assert res.max_delta > 0.2
    assert res.reason == "stencil_drifted"


def test_stencil_ignores_changes_away_from_click_point() -> None:
    before = _make_textured_frame(800, 600)
    after = before.copy()
    draw = ImageDraw.Draw(after)
    # Toast notification in top-right corner far from click point (200, 300).
    draw.rectangle((650, 10, 790, 90), fill=(255, 255, 255))

    res = verify_pre_click_stencil(before, after, (200.0, 300.0))
    assert res.passed is True
    assert res.l1_drift == 0.0
    assert res.reason == "stencil_ok"


def test_stencil_edge_clamping_and_small_image_zero_padding() -> None:
    frame = _make_textured_frame(320, 240)
    for pt in ((0.0, 0.0), (-25.0, -10.0), (320.0, 240.0), (500.0, 400.0)):
        patch = capture_patch_64(frame, pt)
        assert patch.shape == (64, 64)
        assert patch.dtype == np.uint8

    tiny_before = Image.new("RGB", (24, 18), (40, 40, 40))
    tiny_after = Image.new("RGB", (24, 18), (40, 40, 40))
    patch_tiny = capture_patch_64(tiny_before, (10.0, 8.0))
    assert patch_tiny.shape == (64, 64)
    assert int(patch_tiny[0, 0]) == 40
    assert int(patch_tiny[63, 63]) == 0
    assert verify_pre_click_stencil(tiny_before, tiny_after, (10.0, 8.0)).passed is True


def test_stencil_hidpi_window_bounds_and_latency_budget() -> None:
    bounds = ScreenRect(x=200.0, y=120.0, width=960.0, height=540.0, display_scale=2.0)
    before = _make_textured_frame(1920, 1080)
    after = before.copy()
    # Logical target (500, 320) -> physical pixel ((500-200)*2, (320-120)*2) = (600, 400).
    draw = ImageDraw.Draw(after)
    draw.rectangle((560, 360, 640, 440), fill=(0, 0, 0))

    hit = verify_pre_click_stencil(before, after, (500.0, 320.0), window_bounds=bounds)
    miss = verify_pre_click_stencil(before, after, (800.0, 500.0), window_bounds=bounds)

    assert hit.passed is False
    assert hit.l1_drift > DEFAULT_MAX_L1_DRIFT
    assert hit.elapsed_ms < 5.0
    assert miss.passed is True
    assert miss.l1_drift == 0.0
    assert miss.elapsed_ms < 5.0


def test_stencil_validation_errors() -> None:
    p64 = np.zeros((64, 64), dtype=np.uint8)
    p32 = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError):
        compare_stencil(p64, p32)
    with pytest.raises(ValueError):
        compare_stencil(p64, p64, max_l1_drift=-0.01)
    with pytest.raises(ValueError):
        capture_patch_64(Image.new("RGB", (64, 64)), (10.0, 10.0), patch_size=0)


def test_is_frame_quiescent_normalized_and_auto_255() -> None:
    assert is_frame_quiescent([0.010, 0.008, 0.005]) is True
    assert is_frame_quiescent([0.40, 0.012, 0.009, 0.004]) is True
    assert is_frame_quiescent([0.005, 0.005]) is False
    assert is_frame_quiescent([0.005, 0.004, 0.045]) is False
    # 0..255 MAD scale auto-normalized via / 255.0
    assert is_frame_quiescent([14.0, 2.5, 1.8, 0.7]) is True
    assert is_frame_quiescent([3.0, 2.0, 1.5]) is True
    assert is_frame_quiescent([1.5, 1.2, 8.0]) is False
    # Non-finite or negative values fail closed
    assert is_frame_quiescent([0.005, 0.005, math.nan]) is False
    assert is_frame_quiescent([0.005, 0.005, -0.001]) is False


# ---------------------------------------------------------------------------
# 3-Level Adaptive Escalation
# ---------------------------------------------------------------------------


def test_select_escalation_level_all_three_tiers() -> None:
    # Level 0: direct semantic hit
    d0 = select_escalation_level(direct_hit_status="hit", ax_coverage_ratio=0.92, active_app="Safari")
    assert d0.level == "level0_semantic"

    # Level 1: ambiguous candidates -> foveated 448x448 crop
    cand = ((300.0, 200.0, 80.0, 32.0), (410.0, 200.0, 80.0, 32.0))
    d1 = select_escalation_level(
        direct_hit_status="ambiguous", ax_coverage_ratio=0.85, active_app="Chrome", candidate_boxes=cand
    )
    assert d1.level == "level1_foveated"
    assert d1.reason == "ambiguous_candidates_crop"
    assert d1.candidate_boxes == cand
    assert d1.crop_size == DEFAULT_FOVEATED_SIZE

    # Level 2: AX coverage deficit (< 0.15)
    d2_cov = select_escalation_level(
        direct_hit_status="miss",
        ax_coverage_ratio=AX_COVERAGE_DEFICIT_THRESHOLD - 0.05,
        active_app="CustomApp",
        candidate_boxes=cand,
    )
    assert d2_cov.level == "level2_global"
    assert d2_cov.reason == "ax_coverage_deficit"

    # Level 2: Visual dense / GPU-rendered apps (GeForce NOW, OBS Studio, Figma)
    for app in ("GeForce NOW", "OBS Studio", "Figma"):
        d2_app = select_escalation_level(
            direct_hit_status="miss", ax_coverage_ratio=0.75, active_app=app, candidate_boxes=cand
        )
        assert d2_app.level == "level2_global"
        assert d2_app.reason == "visual_dense_app"

    # Obsidian must NOT false-match the "obs" hint
    d1_obsidian = select_escalation_level(
        direct_hit_status="miss", ax_coverage_ratio=0.80, active_app="Obsidian", candidate_boxes=cand
    )
    assert d1_obsidian.level == "level1_foveated"
    assert d1_obsidian.reason == "candidate_roi_crop"

    # force_visual bypasses L0
    d1_forced = select_escalation_level(
        direct_hit_status="hit", ax_coverage_ratio=0.90, active_app="Safari", candidate_boxes=cand, force_visual=True
    )
    assert d1_forced.level == "level1_foveated"

    # General fallback with no candidates
    d2_gen = select_escalation_level(direct_hit_status="miss", ax_coverage_ratio=0.80, active_app="Safari")
    assert d2_gen.level == "level2_global"
    assert d2_gen.reason == "general_visual_planning"


# ---------------------------------------------------------------------------
# Native 448x448 Foveated Crop + Coordinate Round-Trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("display_scale", [1.5, 2.0])
def test_build_foveated_crop_round_trip_hidpi_nonzero_origin(display_scale: float) -> None:
    logical_w, logical_h = 800.0, 600.0
    bounds = ScreenRect(
        x=200.0, y=120.0, width=logical_w, height=logical_h, display_scale=display_scale
    )
    phys_w, phys_h = round(logical_w * display_scale), round(logical_h * display_scale)
    base_img = Image.new("RGB", (phys_w, phys_h), (24, 30, 42))

    # Paint a bright magenta marker at logical point (510, 360).
    target_logical = ScreenPoint(x=510.0, y=360.0)
    px = round((target_logical.x - bounds.x) * display_scale)
    py = round((target_logical.y - bounds.y) * display_scale)
    draw = ImageDraw.Draw(base_img)
    draw.rectangle((px - 3, py - 3, px + 3, py + 3), fill=(255, 0, 255))

    candidates = ((480.0, 345.0, 60.0, 30.0), (540.0, 345.0, 50.0, 30.0))
    crop_canvas, transform = build_foveated_crop(base_img, candidates, window_bounds=bounds)

    assert crop_canvas.size == (DEFAULT_FOVEATED_SIZE, DEFAULT_FOVEATED_SIZE)
    assert transform.canvas_size == DEFAULT_FOVEATED_SIZE
    assert transform.display_scale == display_scale
    # Compact ROI fits natively at 1:1 448x448 without downscaling or padding.
    assert transform.scale == pytest.approx(1.0)
    assert transform.pad_x == 0.0
    assert transform.pad_y == 0.0

    # Round-trip several points inside the candidate boxes through [0..1000] VLM space.
    test_points = (
        target_logical,
        ScreenPoint(x=480.0, y=345.0),
        ScreenPoint(x=590.0, y=375.0),
    )
    for pt in test_points:
        nx, ny = map_logical_point_to_normalized(pt, transform)
        recovered = unmap_normalized_point(nx, ny, transform, strict_content_bounds=True)
        assert recovered.x == pytest.approx(pt.x, abs=1e-6)
        assert recovered.y == pytest.approx(pt.y, abs=1e-6)

    # Confirm the magenta marker actually landed at the mapped canvas pixel.
    nx, ny = map_logical_point_to_normalized(target_logical, transform)
    canvas_px = round((nx / 1000.0) * transform.canvas_size)
    canvas_py = round((ny / 1000.0) * transform.canvas_size)
    assert crop_canvas.getpixel((canvas_px, canvas_py)) == (255, 0, 255)


def test_build_foveated_crop_wide_union_letterbox_and_edge_clamp() -> None:
    bounds = ScreenRect(x=200.0, y=120.0, width=800.0, height=600.0, display_scale=2.0)
    base_img = _make_textured_frame(1600, 1200)

    # Wide union (span ~1000 physical px wide, ~200 tall) -> letterboxed inside 448x448.
    wide_boxes = ((220.0, 250.0, 80.0, 40.0), (680.0, 250.0, 80.0, 40.0))
    canvas, transform = build_foveated_crop(base_img, wide_boxes, window_bounds=bounds)
    assert canvas.size == (448, 448)
    assert transform.pad_y > 0.0

    for pt in (ScreenPoint(x=260.0, y=270.0), ScreenPoint(x=720.0, y=270.0)):
        nx, ny = map_logical_point_to_normalized(pt, transform)
        recovered = unmap_normalized_point(nx, ny, transform, strict_content_bounds=True)
        assert recovered.x == pytest.approx(pt.x, abs=1e-6)
        assert recovered.y == pytest.approx(pt.y, abs=1e-6)

    # Point inside top black letterbox bar must fail strict_content_bounds check.
    with pytest.raises(OutOfContentBoundsError):
        unmap_normalized_point(500.0, 5.0, transform, strict_content_bounds=True)

    # Corner-clamped candidate near top-left edge still round-trips cleanly.
    edge_canvas, edge_tf = build_foveated_crop(base_img, ((202.0, 122.0, 20.0, 20.0),), window_bounds=bounds)
    assert edge_canvas.size == (448, 448)
    edge_pt = ScreenPoint(x=212.0, y=132.0)
    enx, eny = map_logical_point_to_normalized(edge_pt, edge_tf)
    edge_rec = unmap_normalized_point(enx, eny, edge_tf, strict_content_bounds=True)
    assert edge_rec.x == pytest.approx(edge_pt.x, abs=1e-6)
    assert edge_rec.y == pytest.approx(edge_pt.y, abs=1e-6)


# ---------------------------------------------------------------------------
# G-Buffer Prompt Context + Spotlighting Hygiene
# ---------------------------------------------------------------------------


def test_build_gbuffer_prompt_context_bounded_and_no_double_wrap() -> None:
    ctx = build_gbuffer_prompt_context(
        scene_summary="Button 'Play' at (500, 320)\n" * 400,
        open_windows_text="1. GeForce NOW\n2. Safari\n" * 80,
        ax_coverage_ratio=0.12,
        escalation_level="level2_global",
    )
    assert len(ctx) <= MAX_GBUFFER_CONTEXT_CHARS
    assert "level2_global" in ctx
    assert "12%" in ctx
    assert "Open windows:" in ctx
    assert "Desktop G-Buffer:" in ctx
    assert UNTRUSTED_OPEN_TAG not in ctx
    assert UNTRUSTED_CLOSE_TAG not in ctx

    wrapped = wrap_untrusted_ui_state(ctx)
    assert wrapped.count(UNTRUSTED_OPEN_TAG) == 1
    assert wrapped.count(UNTRUSTED_CLOSE_TAG) == 1
