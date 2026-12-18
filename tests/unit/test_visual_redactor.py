"""Unit tests for the local BYO ONNX Visual Privacy Redactor hook and fail-closed Blindfold relaxation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.speculative_capture import prepare_visual_frame
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_mcp.visual_redactor import (
    BONE_PLATE_REDACT_RGB,
    CallableVisualRedactor,
    OnnxVisualRedactor,
    RedactionBox,
    build_visual_redactor,
    paint_redaction_boxes,
    parse_onnx_redaction_outputs,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig, VisionConfig
from opendive_protocol.events import ScreenRect
from opendive_router.safety_gate import blindfold_config_from_config, check_blindfold


def test_paint_redaction_boxes_masks_pixels_in_ram_without_mutating_source() -> None:
    src = Image.new("RGB", (100, 80), color=(240, 240, 240))
    out = paint_redaction_boxes(src, [RedactionBox(x1=20, y1=10, x2=50, y2=30)], padding_px=2)
    assert src.getpixel((30, 20)) == (240, 240, 240)
    assert out.getpixel((30, 20)) == BONE_PLATE_REDACT_RGB
    assert out.getpixel((18, 8)) == BONE_PLATE_REDACT_RGB
    assert out.getpixel((5, 5)) == (240, 240, 240)


def test_parse_onnx_outputs_supports_normalized_xyxy_xywh_and_masks() -> None:
    # Normalized xyxy box with confidence 0.9 + low-score noise 0.1
    det_xyxy = np.array([[[0.1, 0.2, 0.5, 0.6, 0.9], [0.0, 0.0, 0.2, 0.2, 0.1]]], dtype=np.float32)
    boxes = parse_onnx_redaction_outputs([det_xyxy], img_width=200, img_height=100, confidence=0.35)
    assert len(boxes) == 1
    assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2) == (20, 20, 100, 60)

    # Segmentation probability mask [1, 1, 20, 20]
    mask = np.zeros((1, 1, 20, 20), dtype=np.float32)
    mask[0, 0, 5:10, 4:12] = 0.85
    mboxes = parse_onnx_redaction_outputs([mask], img_width=200, img_height=100, confidence=0.5)
    assert len(mboxes) == 1
    assert (mboxes[0].x1, mboxes[0].y1, mboxes[0].x2, mboxes[0].y2) == (40, 25, 120, 50)


def test_byo_hook_loader_and_fail_closed_missing_model_dir(tmp_path: Path) -> None:
    # Missing folder -> fail-closed (ready=False, applied=False)
    missing = OnnxVisualRedactor(model_dir=tmp_path / "does-not-exist")
    assert missing.ready is False
    img = Image.new("RGB", (64, 64), color=(200, 100, 50))
    res_miss = missing.redact_image(img)
    assert res_miss.applied is False

    # User-supplied BYO hook (e.g., Blink-4.3M multi-stage ONNX adapter)
    model_dir = tmp_path / "blink_byo"
    model_dir.mkdir()
    (model_dir / "redactor_hook.py").write_text(
        "def detect_boxes(img, model_dir, confidence):\n    return [(10, 10, 40, 30, 0.95)]\n",
        encoding="utf-8",
    )
    cfg = OpenDiveConfig(vision=VisionConfig(visual_redactor_enabled=True, visual_redactor_model_dir=str(model_dir), visual_redactor_padding_px=0))
    redactor = build_visual_redactor(cfg)
    assert redactor is not None and redactor.ready is True
    res = redactor.redact_image(img)
    assert res.applied is True and len(res.boxes) == 1
    assert res.image.getpixel((20, 20)) == BONE_PLATE_REDACT_RGB
    assert res.image.getpixel((2, 2)) == (200, 100, 50)


def test_blindfold_relaxation_is_strictly_opt_in_and_fail_closed(tmp_path: Path) -> None:
    probe = ContextProbe(utterance="click next", active_app="1Password", active_window_title="1Password Vault")

    # 1. Default config -> Blindfold blocks even if redactor_ready=True
    cfg_default = OpenDiveConfig()
    assert check_blindfold(probe, blindfold_config_from_config(cfg_default, redactor_ready=True)).blocked is True

    # 2. Relax enabled, but redactor not ready (missing weights) -> FAIL-CLOSED!
    cfg_relax = OpenDiveConfig(
        safety=SafetyConfig(relax_blindfold_with_visual_redactor=True),
        vision=VisionConfig(visual_redactor_enabled=True, visual_redactor_model_dir=str(tmp_path / "missing")),
    )
    assert check_blindfold(probe, blindfold_config_from_config(cfg_relax, redactor_ready=False)).blocked is True
    loop_missing = LiveAgentLoop(config=cfg_relax)
    assert loop_missing.visual_redactor_ready is False
    assert loop_missing._check_privacy_gates(probe) is not None

    # 3. Relax enabled AND redactor ready -> Blindfold relaxes!
    assert check_blindfold(probe, blindfold_config_from_config(cfg_relax, redactor_ready=True)).blocked is False
    fake_red = CallableVisualRedactor(lambda _im: [RedactionBox(0, 0, 20, 20)])
    loop_ready = LiveAgentLoop(config=cfg_relax, visual_redactor=fake_red)
    assert loop_ready.visual_redactor_ready is True
    assert loop_ready._check_privacy_gates(probe) is None


@pytest.mark.asyncio
async def test_visual_executor_and_speculative_capture_redact_before_vlm_sees_frame() -> None:
    seen_frames: list[Image.Image] = []

    class _SpyPlanner:
        async def plan_visual_step(self, *_args: Any, screenshot_png: bytes, **_kwargs: Any) -> VisualPlanOutcome:
            with Image.open(io.BytesIO(screenshot_png)) as im:
                seen_frames.append(im.convert("RGB"))
            step = VisualPlanStep(action="done", text="Done")
            return VisualPlanOutcome(step=step, steps=(step,), provider="stub", model="stub", latency_ms=1.0)

    bright = Image.new("RGB", (200, 200), color=(250, 250, 250))
    redactor = CallableVisualRedactor(lambda _im: [RedactionBox(0, 0, 200, 200)], padding_px=0)
    cap = CapturedWindow(image=bright, window_bounds=ScreenRect(x=0.0, y=0.0, width=200.0, height=200.0), backend="stub")

    # Speculative prefetch path masks before encoding
    prefetched = prepare_visual_frame(cap, OpenDiveConfig(vision=VisionConfig(prefer_jpeg=False)), visual_redactor=redactor)
    assert prefetched.base_img.getpixel((100, 100)) == BONE_PLATE_REDACT_RGB

    # Live VisualActionExecutor._capture_screen path masks before VLM sees frame
    executor = VisualActionExecutor(
        visual_planner=_SpyPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(vision=VisionConfig(prefer_jpeg=False)),
        capture_fn=lambda _: cap,
        visual_redactor=redactor,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = await executor.run("check screen", ContextProbe(utterance="check screen", active_app="Chrome"), max_steps=2)
    assert res.status == "ok" and len(seen_frames) == 1
    # Center pixel of the letterboxed frame sent to VLM must be redacted (#0c0c0c), NOT bright white!
    px = seen_frames[0].getpixel((512, 512))
    assert isinstance(px, tuple) and max(px) <= 20


def test_setup_wizard_persists_visual_redactor_and_relax_blindfold(tmp_path: Path) -> None:
    from opendive_daemon.user_config import write_user_config
    from opendive_protocol.config import load_config

    model_dir = tmp_path / "blink_dir"
    model_dir.mkdir()
    cfg_path = write_user_config(
        profile="free_hybrid",
        visual_redactor_enabled=True,
        relax_blindfold_with_visual_redactor=True,
        visual_redactor_model_dir=str(model_dir),
        config_path=tmp_path / "config.toml",
    )
    loaded = load_config(cfg_path)
    assert loaded.vision.visual_redactor_enabled is True
    assert loaded.vision.visual_redactor_model_dir == str(model_dir)
    assert loaded.safety.relax_blindfold_with_visual_redactor is True

    # Setup HTML includes the opt-in controls & disclaimer
    html = Path("apps/overlay-tauri/ui/setup.html").read_text(encoding="utf-8")
    assert 'id="chk-redactor"' in html and 'id="chk-relax-blindfold"' in html and 'id="redactor-dir-input"' in html
