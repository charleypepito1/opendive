"""Unit tests for v3.5 Sprint 3B: Agent-S2 MoG icon_detect_v3 ONNX grounder & Hybrid SoM."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from opendive_daemon.mog_grounder import (
    BONE_PLATE_ICON_RGB,
    BONE_PLATE_OBSIDIAN_RGB,
    BONE_PLATE_STRUCTURAL_RGB,
    MogBox,
    MogGrounder,
    box_iou,
    decode_yolo_icon_outputs,
    merge_structural_and_icon_boxes,
    nms_boxes,
    render_mog_som_overlay,
    resolve_mog_mark,
)
from opendive_mcp.fast_vision import SomMarker, resolve_hybrid_som_action


class _FakeInput:
    def __init__(self, name: str = "images", shape: tuple[Any, ...] = (1, 3, 640, 640)) -> None:
        self.name = name
        self.shape = list(shape)


class _FakeOrtSession:
    def __init__(self, outputs: list[np.ndarray], shape: tuple[Any, ...] = (1, 3, 640, 640)) -> None:
        self._outputs = outputs
        self._shape = shape
        self.seen_tensors: list[np.ndarray] = []

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput("images", self._shape)]

    def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.seen_tensors.append(feed["images"])
        return self._outputs


def test_decode_yolo_icon_outputs_channels_first_and_row_major() -> None:
    # 1) Standard YOLOv9-E [1, 5, N] channels-first (cx, cy, w, h, conf) scaled 640x640 -> 1280x720.
    raw_cf = np.array(
        [[
            [320.0, 100.0, 500.0],  # cx
            [320.0, 160.0, 500.0],  # cy
            [64.0, 40.0, 30.0],     # w
            [64.0, 40.0, 30.0],     # h
            [0.92, 0.10, 0.65],     # conf (middle filtered out)
        ]],
        dtype=np.float32,
    )
    decoded_cf = decode_yolo_icon_outputs(
        [raw_cf], img_width=1280, img_height=720, input_width=640, input_height=640, conf_threshold=0.25,
    )
    assert len(decoded_cf) == 2
    b0 = decoded_cf[0]
    assert b0.source == "icon_onnx" and b0.label == "icon" and b0.confidence == pytest.approx(0.92)
    assert (b0.x1, b0.y1, b0.x2, b0.y2) == pytest.approx((576.0, 324.0, 704.0, 396.0))
    assert b0.center_xy == pytest.approx((640.0, 360.0))

    # 2) End-to-end [1, N, 6] row-major (x1, y1, x2, y2, conf, cls_id).
    raw_rm = np.array(
        [[
            [32.0, 64.0, 96.0, 128.0, 0.88, 0.0],
            [200.0, 200.0, 240.0, 240.0, 0.15, 0.0],
            [320.0, 160.0, 384.0, 224.0, 0.77, 2.0],
        ]],
        dtype=np.float32,
    )
    decoded_rm = decode_yolo_icon_outputs(
        raw_rm, img_width=1280, img_height=640, input_width=640, input_height=640, conf_threshold=0.25,
    )
    assert len(decoded_rm) == 2
    assert (decoded_rm[0].x1, decoded_rm[0].y1, decoded_rm[0].x2, decoded_rm[0].y2) == pytest.approx(
        (64.0, 64.0, 192.0, 128.0)
    )
    assert decoded_rm[1].label == "icon_2" and decoded_rm[1].confidence == pytest.approx(0.77)

    # 3) 2-D [N, 5] layout also decodes cleanly.
    raw_2d = np.array([[160.0, 160.0, 80.0, 80.0, 0.80]], dtype=np.float32)
    decoded_2d = decode_yolo_icon_outputs(
        raw_2d, img_width=640, img_height=640, input_width=640, input_height=640,
    )
    assert len(decoded_2d) == 1 and decoded_2d[0].center_xy == pytest.approx((160.0, 160.0))


def test_nms_boxes_pure_numpy_iou_deduplication() -> None:
    b_high = MogBox(1, 100.0, 100.0, 200.0, 200.0, "icon_onnx", "icon", 0.95)
    b_dup = MogBox(2, 108.0, 105.0, 206.0, 202.0, "icon_onnx", "icon", 0.80)
    b_far = MogBox(3, 400.0, 300.0, 460.0, 360.0, "icon_onnx", "icon", 0.70)

    assert box_iou(b_high, b_dup) > 0.70
    assert box_iou(b_high, b_far) == 0.0

    kept = nms_boxes([b_dup, b_far, b_high], iou_threshold=0.45)
    assert kept == [b_high, b_far]


def test_merge_structural_and_icon_boxes_priority_and_numbering() -> None:
    structural = [
        MogBox(9, 100.0, 100.0, 200.0, 140.0, "structural", "Send", 1.0),
        MogBox(10, 300.0, 100.0, 420.0, 140.0, "structural", "Cancel", 1.0),
    ]
    icons = [
        # Overlaps "Send" structural box with IoU > 0.50 -> must be dropped.
        MogBox(1, 102.0, 101.0, 198.0, 139.0, "icon_onnx", "icon", 0.99),
        # Unlabeled gear icon elsewhere -> must be kept.
        MogBox(2, 520.0, 40.0, 560.0, 80.0, "icon_onnx", "icon", 0.87),
        # Lower-confidence second icon -> kept after higher-confidence icon.
        MogBox(3, 600.0, 40.0, 640.0, 80.0, "icon_onnx", "icon", 0.62),
    ]
    merged = merge_structural_and_icon_boxes(structural, icons, iou_dedupe=0.50, max_marks=64)
    assert [m.mark_id for m in merged] == [1, 2, 3, 4]
    assert [m.source for m in merged] == ["structural", "structural", "icon_onnx", "icon_onnx"]
    assert merged[0].label == "Send" and merged[2].confidence == pytest.approx(0.87)

    capped = merge_structural_and_icon_boxes(structural, icons, max_marks=3)
    assert len(capped) == 3 and [m.mark_id for m in capped] == [1, 2, 3]


def test_render_mog_som_overlay_strictly_zero_blue_bone_plate() -> None:
    base = Image.new("RGB", (640, 360), (24, 24, 24))
    orig = np.asarray(base, dtype=np.uint8).copy()
    marks = (
        MogBox(1, 40.0, 40.0, 180.0, 100.0, "structural", "Search", 1.0),
        MogBox(2, 260.0, 120.0, 340.0, 200.0, "icon_onnx", "icon", 0.91),
    )
    rendered = render_mog_som_overlay(base, marks)

    # Original image must never be mutated.
    assert np.array_equal(np.asarray(base, dtype=np.uint8), orig)

    arr = np.asarray(rendered, dtype=np.uint8)
    diff_mask = np.any(arr != orig, axis=-1)
    drawn = arr[diff_mask]
    assert drawn.size > 0

    # Strictly zero blue/cyan pixels: R >= B and R >= G on EVERY drawn pixel!
    assert np.all(drawn[:, 0].astype(int) >= drawn[:, 2].astype(int))
    assert np.all(drawn[:, 0].astype(int) >= drawn[:, 1].astype(int))
    unique_drawn = {tuple(int(c) for c in px) for px in np.unique(drawn, axis=0)}
    assert BONE_PLATE_STRUCTURAL_RGB in unique_drawn
    assert BONE_PLATE_ICON_RGB in unique_drawn
    assert BONE_PLATE_OBSIDIAN_RGB in unique_drawn


def test_resolve_mog_mark_and_resolve_hybrid_som_action() -> None:
    marks = (
        MogBox(1, 10.0, 20.0, 50.0, 60.0, "structural", "Home", 1.0),
        MogBox(2, 100.0, 200.0, 180.0, 260.0, "icon_onnx", "icon", 0.93),
    )
    assert resolve_mog_mark(2, marks) == pytest.approx((140.0, 230.0))
    assert resolve_mog_mark(99, marks) is None

    # Hybrid SoM action resolves {"m": 2} -> exact center, {"xy": [400, 300]} fallback.
    assert resolve_hybrid_som_action({"m": 2}, marks) == pytest.approx((140.0, 230.0))
    assert resolve_hybrid_som_action({"m": "#1"}, marks) == pytest.approx((30.0, 40.0))
    assert resolve_hybrid_som_action({"xy": [400, 300]}, marks) == pytest.approx((400.0, 300.0))
    assert resolve_hybrid_som_action({"m": 99, "xy": [400, 300]}, marks) == pytest.approx((400.0, 300.0))
    assert resolve_hybrid_som_action({"m": 99}, marks) is None

    # Also resolves SomMarker instances cleanly.
    som = [SomMarker(id=3, label="Play", norm_x=512.5, norm_y=256.0, norm_box=(480.0, 240.0, 545.0, 272.0))]
    assert resolve_hybrid_som_action({"m": 3}, som) == pytest.approx((512.5, 256.0))


def test_mog_grounder_no_weights_fallback_and_gate_s_ort_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = Image.new("RGB", (640, 360), (20, 20, 20))
    structural = [MogBox(0, 20.0, 30.0, 120.0, 70.0, "structural", "Settings", 1.0)]

    # 1) Missing icon_detect_v3.onnx -> ready=False, graceful pass-through of structural boxes.
    grounder_missing = MogGrounder(models_dir=tmp_path)
    assert grounder_missing.ready is False
    assert grounder_missing.detect_icons(img) == []
    passed = grounder_missing.ground(img, structural)
    assert len(passed) == 1 and passed[0].mark_id == 1 and passed[0].label == "Settings"

    # 2) Injectable session runs preprocessing + YOLOv9-E decode + NMS + structural merge.
    fake_out = np.array(
        [[[400.0, 402.0], [320.0, 320.0], [40.0, 40.0], [40.0, 40.0], [0.91, 0.72]]],
        dtype=np.float32,
    )
    sess = _FakeOrtSession([fake_out])
    grounder = MogGrounder(session=sess)
    assert grounder.ready is True
    overlay, marks = grounder.ground_and_render(img, structural)
    assert len(sess.seen_tensors) == 1 and sess.seen_tensors[0].shape == (1, 3, 640, 640)
    assert len(marks) == 2
    assert marks[0].source == "structural" and marks[1].source == "icon_onnx"
    assert overlay.size == (640, 360)

    # 3) Gate S ORT session options enforced when loading from disk.
    model_file = tmp_path / "icon_detect_v3.onnx"
    model_file.write_bytes(b"fake-onnx")
    captured: dict[str, Any] = {}

    class _Opts:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None
        enable_cpu_mem_arena = True

    fake_ort = types.SimpleNamespace(
        SessionOptions=_Opts,
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="SEQUENTIAL"),
        InferenceSession=lambda path, sess_options, providers: (
            captured.update(path=path, opts=sess_options, providers=providers) or _FakeOrtSession([fake_out])
        ),
    )
    monkeypatch.setattr("opendive_daemon.mog_grounder.importlib.import_module", lambda _name: fake_ort)
    loaded = MogGrounder(models_dir=tmp_path)
    assert loaded.ready is True
    assert captured["opts"].intra_op_num_threads == 1
    assert captured["opts"].inter_op_num_threads == 1
    assert captured["opts"].enable_cpu_mem_arena is False
    assert captured["providers"] == ["CPUExecutionProvider"]
