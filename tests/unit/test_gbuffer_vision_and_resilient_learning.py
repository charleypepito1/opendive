"""Regression tests for Intel-style G-Buffer ONNX Vision, macOS native refresh, 1-shot resilient replay, and V3/Colab kits."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.gbuffer_live import (
    find_gbuffer_anchor_at_point,
    format_gbuffer_for_vlm,
    refresh_gbuffer_for_visual_step,
)
from opendive_daemon.icon_cache import IconCacheStore
from opendive_daemon.workflow_compiler import (
    WorkflowStore,
    attach_anchors_to_last_step,
    record_visual_step_for_compiler,
)
from opendive_daemon.workflow_replay import replay_compiled_workflow
from opendive_mcp.gbuffer_vision_onnx import (
    UI_VISUAL_CLASSES,
    VisualMark,
    decode_detector_outputs,
)
from opendive_mcp.vision_tier3 import CapturedWindow, letterbox_pad_image
from opendive_mcp.visual_planner import VisualPlanStep
from opendive_os.base import AdapterResult
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_onnx_detector_decodes_both_rfdetr_and_yolox_formats() -> None:
    n_cls = len(UI_VISUAL_CLASSES)
    fs_id = UI_VISUAL_CLASSES.index("icon_fullscreen")
    tgt_id = UI_VISUAL_CLASSES.index("target_marker")

    # 1. RF-DETR end-to-end (boxes [1,Q,4] normalized cx,cy,w,h + logits [1,Q,C])
    boxes = np.zeros((1, 4, 4), dtype=np.float32)
    boxes[0, 0] = [0.5, 0.5, 0.1, 0.1]
    logits = np.full((1, 4, n_cls), -6.0, dtype=np.float32)
    logits[0, 0, tgt_id] = 4.0  # sigmoid ~0.98
    det_rf = decode_detector_outputs((boxes, logits), input_hw=(384, 384), scale=384 / 960.0, img_wh=(960, 600), class_names=UI_VISUAL_CLASSES)
    assert len(det_rf) == 1
    assert det_rf[0][4] == tgt_id and det_rf[0][5] > 0.9

    # 2. YOLOX-style single tensor [1,N,5+C] with overlapping duplicate suppressed by pure-NumPy NMS
    yx = np.zeros((1, 3, 5 + n_cls), dtype=np.float32)
    yx[0, 0, :5] = [200.0, 150.0, 28.0, 28.0, 0.95]
    yx[0, 0, 5 + fs_id] = 0.90
    yx[0, 1, :5] = [202.0, 151.0, 28.0, 28.0, 0.80]  # overlapping duplicate -> NMS drops
    yx[0, 1, 5 + fs_id] = 0.85
    yx[0, 2, :5] = [320.0, 260.0, 44.0, 44.0, 0.92]
    yx[0, 2, 5 + tgt_id] = 0.88
    det_yx = decode_detector_outputs((yx,), input_hw=(416, 416), scale=416 / 960.0, img_wh=(960, 600), class_names=UI_VISUAL_CLASSES)
    assert len(det_yx) == 2
    assert {d[4] for d in det_yx} == {fs_id, tgt_id}


@pytest.mark.asyncio
async def test_refresh_gbuffer_fuses_visual_detector_on_native_non_browser_app() -> None:
    gb = DesktopGBuffer()
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    img = Image.new("RGB", (1000, 600), (24, 28, 34))

    class _StubDetector:
        available = True

        def detect_gbuffer_dicts(self, _img: Any, *, window_bounds: Any = None) -> tuple[dict[str, Any], ...]:
            _ = window_bounds
            return (
                VisualMark(
                    mark_id="vis:target_marker:0",
                    role="target_marker",
                    label="target_marker (red, center)",
                    bounds=(480.0, 280.0, 40.0, 40.0),
                    confidence=0.94,
                    color_tag="red",
                    quadrant="center",
                ).to_gbuffer_dict(),
            )

    await refresh_gbuffer_for_visual_step(
        gbuffer=gb,
        probe=ContextProbe(utterance="click the red target", active_app="AimApp"),
        active_app="AimApp",
        config=OpenDiveConfig(),
        image=img,
        window_bounds=bounds,
        visual_detector=_StubDetector(),
    )
    snap = gb.snapshot()
    assert any(el.source == "mog" and el.role == "target_marker" for el in snap.elements)
    _, tx = letterbox_pad_image(img, canvas_size=1024, window_bounds=bounds)
    rendered = format_gbuffer_for_vlm(None, gb, transform=tx)
    assert '[vis:target_marker] "target_marker (red, center)"' in rendered
    assert find_gbuffer_anchor_at_point(gb, (500.0, 300.0)) == "target_marker (red, center)"


@pytest.mark.asyncio
async def test_resilient_one_shot_workflow_replay_relocates_moved_icon_at_zero_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=800.0, height=500.0)
    # Run 1 frame: distinctive white gear/ring icon at (160, 120)
    run1_img = Image.new("RGB", (800, 500), (24, 28, 34))
    d1 = ImageDraw.Draw(run1_img)
    d1.ellipse((142, 102, 178, 138), outline=(255, 255, 255), width=4)
    d1.rectangle((154, 114, 166, 126), fill=(240, 90, 60))

    ic_store = IconCacheStore(db_path=tmp_path / "icons.sqlite")
    saved = ic_store.save_patch(
        app_id="StudioApp",
        label="Render Gear",
        screen_img=run1_img,
        click_xy=(160.0, 120.0),
        window_bounds=(0.0, 0.0, 800.0, 500.0),
    )
    assert saved is not None

    recorded: list[dict[str, Any]] = []
    record_visual_step_for_compiler(
        recorded,
        VisualPlanStep(action="click", x=200.0, y=240.0, label="Render Gear"),
        logical_xy=(160.0, 120.0),
        cur_bounds=bounds,
    )
    attach_anchors_to_last_step(recorded, icon_id=saved.icon_id, anchor_text="")
    assert recorded[0]["icon_id"] == saved.icon_id

    wf_store = WorkflowStore(path=tmp_path / "workflows.json")
    wf = wf_store.compile_and_save("click the render gear", recorded, app_id="StudioApp")
    assert wf is not None

    # Run 2 frame: window layout shifted + flipped to Light Mode! Icon moved to (230, 155)
    run2_img = Image.new("RGB", (800, 500), (240, 242, 246))
    d2 = ImageDraw.Draw(run2_img)
    d2.ellipse((212, 137, 248, 173), outline=(20, 24, 30), width=4)
    d2.rectangle((224, 149, 236, 161), fill=(240, 90, 60))

    clicked: list[tuple[float, float]] = []
    monkeypatch.setattr(
        "opendive_mcp.vision_tier3.capture_active_window_ram",
        lambda _app=None: CapturedWindow(image=run2_img, window_bounds=bounds, backend="test"),
    )
    monkeypatch.setattr(
        "opendive_daemon.workflow_replay._na.click_point",
        lambda x, y: clicked.append((x, y)) or AdapterResult(ok=True, code="ok", message="clicked"),
    )

    hit = wf_store.match("can you click the render gear again", app_id="StudioApp")
    assert hit is not None
    res = await replay_compiled_workflow(
        hit[0], hit[1],
        probe=ContextProbe(utterance="can you click the render gear again", active_app="StudioApp"),
        config=OpenDiveConfig(),
        adapter=None,
        browser_bridge=None,
        emit=lambda _e: None,
        icon_cache=ic_store,
    )
    assert res is not None and res.status == "ok" and res.model_calls == 0
    assert len(clicked) == 1
    assert abs(clicked[0][0] - 230.0) <= 6.0 and abs(clicked[0][1] - 155.0) <= 6.0


def test_synthetic_taxonomy_v3_corpus_and_colab_notebooks_are_valid(tmp_path: Path) -> None:
    import sys
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from tiny_router.build_dataset_v3 import build_v3_splits
    from vision_detector.taxonomy import UI_VISUAL_CLASSES as TAX_CLASSES
    from vision_detector.taxonomy import generate_synthetic_coco_split, render_synthetic_ui_sample

    assert TAX_CLASSES == UI_VISUAL_CLASSES

    rng = random.Random(7)
    for kind in ("browser_media", "desktop_app", "aim_trainer", "chat_composer"):
        im, anns = render_synthetic_ui_sample(rng, scene_kind=kind)
        assert im.size == (960, 600) and len(anns) >= 5

    ann_path = generate_synthetic_coco_split(tmp_path / "coco", num_samples=6, seed=9)
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 6 and len(coco["categories"]) == len(UI_VISUAL_CLASSES)

    counts = build_v3_splits(tmp_path / "v3", seed=11, stage1_total=60, stage2_total=20, vis_train_n=40, vis_eval_n=20)
    assert counts["vis_train_added"] == 40 and counts["vis_eval_added"] == 20
    eval_rows = [json.loads(ln) for ln in (tmp_path / "v3" / "eval_golden.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    vis_clicks = [r for r in eval_rows if r.get("category") == "gbuffer_vis_click"]
    vis_red = [r for r in eval_rows if r.get("category") == "vis_abstain_red"]
    assert vis_clicks and all(r["target"]["a"] == "click" for r in vis_clicks)
    assert vis_red and all(r["target"] == {"a": "vis"} for r in vis_red)

    for nb_rel in (
        "scripts/vision_detector/train_ui_detector_colab.ipynb",
        "scripts/tiny_router/train_opendive_router_v3_colab.ipynb",
    ):
        raw = (REPO_ROOT / nb_rel).read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em-dash found in {nb_rel}"
        assert "ultralytics" not in raw.lower(), f"AGPL ultralytics found in {nb_rel}"
        nb = json.loads(raw)
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
