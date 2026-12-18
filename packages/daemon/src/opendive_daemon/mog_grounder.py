"""Agent-S2 Mixture-of-Grounding (MoG) Layer 2 icon+text grounder via MIT icon_detect_v3 ONNX."""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_ICON_MODEL_FILENAME = "icon_detect_v3.onnx"
DEFAULT_INPUT_WIDTH = 640
DEFAULT_INPUT_HEIGHT = 640
ORT_CUDA_MEM_LIMIT_BYTES: int = 402_653_184  # 384 MiB cap (protects RTX 2060 6 GB VRAM)
ORT_CUDA_ARENA_STRATEGY: str = "kSameAsRequested"

# Zero-Blue Bone Plate SoM palette (strictly R >= B on every color).
BONE_PLATE_STRUCTURAL_RGB: tuple[int, int, int] = (232, 230, 227)  # #e8e6e3 bone
BONE_PLATE_ICON_RGB: tuple[int, int, int] = (224, 163, 59)  # #e0a33b amber
BONE_PLATE_OBSIDIAN_RGB: tuple[int, int, int] = (12, 12, 12)  # #0c0c0c obsidian ink/casing


@dataclass(frozen=True, slots=True)
class MogBox:
    """Unified Mixture-of-Grounding bounding box in image pixel coordinates."""

    mark_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    source: Literal["structural", "icon_onnx"]
    label: str = ""
    confidence: float = 1.0

    @property
    def center_xy(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


def default_icon_model_path(models_dir: Path | str | None = None) -> Path:
    """Resolve ``<models_dir>/icon_detect_v3.onnx`` via explicit dir, ``OPENDIVE_MODELS_DIR``, or ``OPENDIVE_CACHE_DIR``."""
    if models_dir is not None:
        return Path(models_dir).expanduser() / DEFAULT_ICON_MODEL_FILENAME
    if env_models := os.environ.get("OPENDIVE_MODELS_DIR", "").strip():
        return Path(env_models).expanduser() / DEFAULT_ICON_MODEL_FILENAME
    if env_dir := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        return Path(env_dir).expanduser() / "models" / DEFAULT_ICON_MODEL_FILENAME
    return Path.home() / ".cache" / "opendive" / "models" / DEFAULT_ICON_MODEL_FILENAME


def default_ort_cache_dir(models_dir: Path | str | None = None) -> Path:
    """Resolve ORT/CoreML cache directory under explicit dir, ``OPENDIVE_MODELS_DIR``, or ``OPENDIVE_CACHE_DIR``."""
    if models_dir is not None:
        return Path(models_dir).expanduser() / "cache"
    if env_models := os.environ.get("OPENDIVE_MODELS_DIR", "").strip():
        return Path(env_models).expanduser() / "cache"
    if env_dir := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        return Path(env_dir).expanduser() / "models" / "cache"
    return Path.home() / ".cache" / "opendive" / "models" / "cache"


def build_mog_ort_providers(
    available_providers: Sequence[str],
    *,
    cache_dir: Path | str | None = None,
    cuda_mem_limit_bytes: int = ORT_CUDA_MEM_LIMIT_BYTES,
) -> list[Any]:
    """Select hardware-safe ORT providers (CUDA 384 MiB kSameAsRequested, CoreML cached, or CPU)."""
    avail = set(available_providers)
    if "CUDAExecutionProvider" in avail:
        cuda_opts = {
            "gpu_mem_limit": int(cuda_mem_limit_bytes),
            "arena_extend_strategy": ORT_CUDA_ARENA_STRATEGY,
        }
        return [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
    if "CoreMLExecutionProvider" in avail:
        coreml_opts: dict[str, str] = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "CPUAndNeuralEngine",
        }
        if cache_dir is not None:
            coreml_opts["ModelCacheDirectory"] = str(Path(cache_dir).expanduser())
        return [("CoreMLExecutionProvider", coreml_opts), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def box_iou(a: MogBox, b: MogBox) -> float:
    """Compute intersection-over-union between two pixel-space boxes."""
    inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    if inter <= 0.0:
        return 0.0
    area = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1) + max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / (area - inter) if (area - inter) > 0.0 else 0.0


def _normalize_yolo_rows(raw: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.size == 0:
        return (np.zeros((0, 5), dtype=np.float32), False)
    if arr.ndim == 2:
        return (arr, False)
    if arr.ndim != 3:
        raise ValueError(f"Unsupported YOLO output rank {arr.ndim} with shape {arr.shape}")
    mat = arr[0]
    d1, d2 = mat.shape
    if d1 < 5 and d2 < 5:
        raise ValueError(f"YOLO output must have >= 5 features per detection, got {arr.shape}")
    if (d1 >= 5 and d2 < 5) or (d1 <= 85 and d2 > d1 and d2 > 6):
        return (mat.T, True)
    if (d1 < 5 and d2 >= 5) or (d2 in (5, 6) and d1 > 6):
        return (mat, False)
    r4 = float(np.min(mat[4])) >= -1e-3 and float(np.max(mat[4])) <= 1.0 + 1e-3
    c4 = float(np.min(mat[:, 4])) >= -1e-3 and float(np.max(mat[:, 4])) <= 1.0 + 1e-3
    return (mat.T, True) if (r4 and not c4) else (mat, False)


def decode_yolo_icon_outputs(
    outputs: Any, *, img_width: int, img_height: int,
    input_width: int = DEFAULT_INPUT_WIDTH, input_height: int = DEFAULT_INPUT_HEIGHT,
    conf_threshold: float = 0.25,
) -> list[MogBox]:
    """Decode pure-NumPy YOLOv9-E ONNX outputs (``[1, 5, N]``, ``[1, 4+C, N]``, ``[1, N, 5+]``, ``[N, 5+]``)."""
    first = outputs[0] if isinstance(outputs, (list, tuple)) and outputs else outputs
    if first is None or img_width <= 0 or img_height <= 0:
        return []
    rows, channels_first = _normalize_yolo_rows(np.asarray(first, dtype=np.float32))
    if rows.shape[0] == 0 or rows.shape[1] < 5:
        return []

    ncols, coords, is_xyxy = rows.shape[1], rows[:, :4], False
    if channels_first or ncols > 6:
        scores = rows[:, 4:]
        confs = np.max(scores, axis=1) if scores.shape[1] > 1 else scores[:, 0]
        cls_ids = np.argmax(scores, axis=1) if scores.shape[1] > 1 else np.zeros(len(rows), dtype=np.int64)
    elif ncols == 6:
        col5 = rows[:, 5]
        is_int_cls = bool(np.all((col5 >= 0.0) & (np.abs(col5 - np.round(col5)) < 1e-4)))
        if is_int_cls and bool(np.any((col5 == 0.0) | (col5 > 1.0)) or np.all(col5 == 1.0)):
            confs, cls_ids = rows[:, 4], np.round(col5).astype(np.int64)
            sample = coords[confs >= conf_threshold] if np.any(confs >= conf_threshold) else coords
            is_xyxy = bool(sample.shape[0] > 0 and np.all((sample[:, 2] > sample[:, 0]) & (sample[:, 3] > sample[:, 1])))
        else:
            confs, cls_ids = rows[:, 4] * col5, np.zeros(len(rows), dtype=np.int64)
    else:
        confs, cls_ids = rows[:, 4], np.zeros(len(rows), dtype=np.int64)

    keep = confs >= float(conf_threshold)
    if not np.any(keep):
        return []
    coords, confs, cls_ids = coords[keep], confs[keep], cls_ids[keep]
    if is_xyxy:
        x1, y1, x2, y2 = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    else:
        cx, cy, bw, bh = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
        x1, y1, x2, y2 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5

    max_coord = float(max(np.max(np.abs(x2)), np.max(np.abs(y2))))
    norm = max_coord <= 1.5 and input_width > 2 and input_height > 2
    sx = float(img_width) if norm else float(img_width) / float(max(1, input_width))
    sy = float(img_height) if norm else float(img_height) / float(max(1, input_height))
    x1, x2 = np.clip(x1 * sx, 0.0, float(img_width)), np.clip(x2 * sx, 0.0, float(img_width))
    y1, y2 = np.clip(y1 * sy, 0.0, float(img_height)), np.clip(y2 * sy, 0.0, float(img_height))
    boxes: list[MogBox] = []
    for i in range(len(confs)):
        bx1, by1, bx2, by2 = float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])
        if (bx2 - bx1) >= 1.0 and (by2 - by1) >= 1.0:
            cid = int(cls_ids[i])
            boxes.append(MogBox(
                len(boxes) + 1, bx1, by1, bx2, by2, "icon_onnx",
                "icon" if cid == 0 else f"icon_{cid}", float(confs[i]),
            ))
    return boxes


def nms_boxes(boxes: Sequence[MogBox], iou_threshold: float = 0.45) -> list[MogBox]:
    """Pure-NumPy greedy IoU non-maximum suppression sorted by descending confidence."""
    if len(boxes) <= 1:
        return list(boxes)
    coords = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes], dtype=np.float32)
    x1, y1, x2, y2 = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-np.array([b.confidence for b in boxes], dtype=np.float32), kind="mergesort")
    kept: list[MogBox] = []
    while order.size > 0:
        cur, rest = int(order[0]), order[1:]
        kept.append(boxes[cur])
        if rest.size == 0:
            break
        inter = (
            np.maximum(0.0, np.minimum(x2[cur], x2[rest]) - np.maximum(x1[cur], x1[rest]))
            * np.maximum(0.0, np.minimum(y2[cur], y2[rest]) - np.maximum(y1[cur], y1[rest]))
        )
        union = areas[cur] + areas[rest] - inter
        order = rest[np.where(union > 0.0, inter / np.maximum(union, 1e-9), 0.0) <= iou_threshold]
    return kept


def merge_structural_and_icon_boxes(
    structural_boxes: Sequence[MogBox], icon_boxes: Sequence[MogBox],
    *, iou_dedupe: float = 0.50, max_marks: int = 64,
) -> tuple[MogBox, ...]:
    """Merge DOM/UIA structural boxes with ONNX icon boxes (structural wins on IoU > ``iou_dedupe``)."""
    merged = [replace(b, source="structural") for b in structural_boxes if b.x2 > b.x1 and b.y2 > b.y1]
    for icon in sorted(icon_boxes, key=lambda b: b.confidence, reverse=True):
        if icon.x2 > icon.x1 and icon.y2 > icon.y1 and not any(box_iou(icon, m) > iou_dedupe for m in merged):
            merged.append(replace(icon, source="icon_onnx"))
    return tuple(replace(box, mark_id=i) for i, box in enumerate(merged[: max(0, int(max_marks))], start=1))


def render_mog_som_overlay(img: Image.Image, marks: Sequence[MogBox]) -> Image.Image:
    """Render crisp 0px-corner Zero-Blue Bone Plate SoM boxes and ``#1..#N`` badges onto a copy."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    img_w, img_h = out.size
    for mark in marks:
        color = BONE_PLATE_STRUCTURAL_RGB if mark.source == "structural" else BONE_PLATE_ICON_RGB
        px1, py1 = min(img_w - 1, max(0, round(mark.x1))), min(img_h - 1, max(0, round(mark.y1)))
        px2, py2 = min(img_w - 1, max(px1 + 1, round(mark.x2))), min(img_h - 1, max(py1 + 1, round(mark.y2)))
        draw.rectangle((px1, py1, px2, py2), outline=color, width=1)
        tag = f"#{mark.mark_id}"
        pill_w, pill_h = max(18, 6 * len(tag) + 6), 13
        bx1, by1 = min(max(0, px1), max(0, img_w - pill_w - 1)), min(max(0, py1), max(0, img_h - pill_h - 1))
        draw.rectangle((bx1, by1, min(img_w - 1, bx1 + pill_w), min(img_h - 1, by1 + pill_h)), fill=BONE_PLATE_OBSIDIAN_RGB, outline=color, width=1)
        draw.text((bx1 + 3, by1 + 2), tag, fill=color)
    return out


def resolve_mog_mark(mark_id: int, marks: Sequence[MogBox]) -> tuple[float, float] | None:
    """Resolve ``mark_id`` to exact center ``(cx, cy)``, or ``None`` if absent."""
    target = int(mark_id)
    return next((m.center_xy for m in marks if m.mark_id == target), None)


def _create_mog_ort_session(model_path: Path, *, cache_dir: Path | None = None) -> Any:
    """Create a Gate-S compliant ORT session (1 intra/inter thread, mem arena disabled, bounded EP)."""
    ort = importlib.import_module("onnxruntime")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 1, 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = False
    get_avail: Any = getattr(ort, "get_available_providers", None)
    raw_avail: Any = get_avail() if callable(get_avail) else ("CPUExecutionProvider",)
    available = [str(p) for p in raw_avail]
    providers = build_mog_ort_providers(available, cache_dir=cache_dir)
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)


class MogGrounder:
    """Agent-S2 Mixture-of-Grounding Layer 2 grounder with graceful no-weights fallback."""

    def __init__(
        self, *, models_dir: Path | str | None = None, model_path: Path | str | None = None,
        session: Any | None = None, conf_threshold: float = 0.25, iou_threshold: float = 0.45,
        iou_dedupe: float = 0.50, max_marks: int = 64,
        input_size: tuple[int, int] = (DEFAULT_INPUT_WIDTH, DEFAULT_INPUT_HEIGHT),
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else default_icon_model_path(models_dir)
        self._conf_threshold, self._iou_threshold = float(conf_threshold), float(iou_threshold)
        self._iou_dedupe, self._max_marks = float(iou_dedupe), max(0, int(max_marks))
        self._input_width, self._input_height = int(input_size[0]), int(input_size[1])
        self._input_name, self._session, self._ready, self._load_error = "images", None, False, None
        if session is not None:
            self._bind_session(session)
        elif self._model_path.is_file():
            try:
                self._bind_session(_create_mog_ort_session(self._model_path, cache_dir=default_ort_cache_dir(models_dir)))
            except Exception as exc:
                self._load_error = str(exc)

    def _bind_session(self, session: Any) -> None:
        inputs = list(session.get_inputs()) if hasattr(session, "get_inputs") else []
        if inputs:
            self._input_name = str(inputs[0].name)
            s = list(getattr(inputs[0], "shape", ()))
            if len(s) == 4 and isinstance(s[2], int) and isinstance(s[3], int) and s[2] > 0 and s[3] > 0:
                self._input_height, self._input_width = s[2], s[3]
        self._session, self._ready = session, True

    @property
    def ready(self) -> bool: return self._ready and self._session is not None
    @property
    def model_path(self) -> Path: return self._model_path
    @property
    def load_error(self) -> str | None: return self._load_error

    def detect_icons(
        self, img: Image.Image, *, conf_threshold: float | None = None, iou_threshold: float | None = None,
    ) -> list[MogBox]:
        """Run ``icon_detect_v3`` ONNX inference + NMS, returning ``[]`` when weights aren't loaded."""
        if not self.ready or self._session is None:
            return []
        rgb = img.convert("RGB")
        resized = rgb.resize((self._input_width, self._input_height), Image.Resampling.BILINEAR)
        tensor = np.ascontiguousarray(
            np.transpose(np.asarray(resized, dtype=np.float32) * np.float32(1.0 / 255.0), (2, 0, 1))[np.newaxis, ...],
            dtype=np.float32,
        )
        decoded = decode_yolo_icon_outputs(
            self._session.run(None, {self._input_name: tensor}),
            img_width=rgb.size[0], img_height=rgb.size[1],
            input_width=self._input_width, input_height=self._input_height,
            conf_threshold=self._conf_threshold if conf_threshold is None else conf_threshold,
        )
        return nms_boxes(decoded, iou_threshold=self._iou_threshold if iou_threshold is None else iou_threshold)

    def ground(self, img: Image.Image, structural_boxes: Sequence[MogBox] = ()) -> tuple[MogBox, ...]:
        """Return merged structural + icon marks (passing through structural boxes if not ready)."""
        return merge_structural_and_icon_boxes(
            structural_boxes, self.detect_icons(img) if self.ready else (),
            iou_dedupe=self._iou_dedupe, max_marks=self._max_marks,
        )

    def ground_and_render(
        self, img: Image.Image, structural_boxes: Sequence[MogBox] = (),
    ) -> tuple[Image.Image, tuple[MogBox, ...]]:
        """Run MoG grounding and return ``(annotated_overlay, marks)``."""
        marks = self.ground(img, structural_boxes)
        return (render_mog_som_overlay(img, marks), marks)


__all__ = [
    "BONE_PLATE_ICON_RGB", "BONE_PLATE_OBSIDIAN_RGB", "BONE_PLATE_STRUCTURAL_RGB",
    "DEFAULT_ICON_MODEL_FILENAME", "DEFAULT_INPUT_HEIGHT", "DEFAULT_INPUT_WIDTH",
    "ORT_CUDA_ARENA_STRATEGY", "ORT_CUDA_MEM_LIMIT_BYTES",
    "MogBox", "MogGrounder", "box_iou", "build_mog_ort_providers", "decode_yolo_icon_outputs",
    "default_icon_model_path", "default_ort_cache_dir", "merge_structural_and_icon_boxes",
    "nms_boxes", "render_mog_som_overlay", "resolve_mog_mark",
]
