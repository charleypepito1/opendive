"""Local ONNX Visual UI Detector for OpenDive's Intel-2021-style Desktop G-Buffer.

Runs a compact Apache-2.0 ONNX UI/icon/target detector (YOLOX-Tiny or RF-DETR-Nano) via
``onnxruntime`` (CoreML EP on Apple Silicon, DirectML/CUDA on Windows, CPU fallback) and emits
structured ``mog_marks`` with ``[0..1000]`` boxes + dominant color/quadrant tags for
``DesktopGBuffer``. Zero PyTorch, zero OpenCV, zero scipy, strictly RAM-only.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from opendive_protocol.events import ScreenRect

# Canonical 28-class universal UI & game-target visual taxonomy (shared with Colab training kit).
UI_VISUAL_CLASSES: tuple[str, ...] = (
    "icon_play", "icon_pause", "icon_fullscreen", "icon_volume", "icon_settings",
    "icon_close", "icon_back", "icon_forward", "icon_refresh", "icon_search",
    "icon_menu", "icon_home", "icon_profile", "icon_share", "icon_like",
    "icon_bookmark", "icon_download", "icon_upload", "icon_send", "icon_attach",
    "icon_mic", "icon_camera", "icon_add", "button_unlabeled", "input_box",
    "toggle_switch", "thumbnail", "target_marker",
)

_DEFAULT_DETECTOR_NAMES: tuple[str, ...] = (
    "opendive-ui-detector.onnx",
    "opendive-ui-detector-yolox.onnx",
    "opendive-ui-detector-rfdetr.onnx",
)


@dataclass(frozen=True, slots=True)
class VisualMark:
    """Single detected unlabeled visual UI element in logical window coordinates."""

    mark_id: str
    role: str
    label: str
    bounds: tuple[float, float, float, float]  # (x, y, w, h) logical coords
    confidence: float
    color_tag: str = ""
    quadrant: str = ""
    supports_invoke: bool = True

    def to_gbuffer_dict(self) -> dict[str, Any]:
        return {
            "id": self.mark_id,
            "role": self.role,
            "label": self.label,
            "bounds": self.bounds,
            "confidence": self.confidence,
            "supports_invoke": self.supports_invoke,
        }


def discover_ui_detector_onnx(models_dir: Path | None = None) -> Path | None:
    """Locate an installed local ONNX UI visual detector without touching the network."""
    env_p = os.environ.get("OPENDIVE_UI_DETECTOR_ONNX", "").strip()
    if env_p:
        cand = Path(env_p).expanduser()
        return cand if cand.is_file() else None
    if models_dir is None:
        cache_env = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
        if cache_env:
            models_dir = Path(cache_env).expanduser() / "models"
        elif os.environ.get("OPENDIVE_TEST_MODE") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
            return None
        else:
            models_dir = Path.home() / ".cache" / "opendive" / "models"
    if not models_dir.is_dir():
        return None
    for name in _DEFAULT_DETECTOR_NAMES:
        cand = models_dir / name
        if cand.is_file():
            return cand
    return None


def load_detector_class_names(model_path: Path) -> tuple[str, ...]:
    """Read optional JSON sidecar class list beside ``model_path`` or fall back to canonical 28 classes."""
    sidecar = model_path.with_suffix(".json")
    if sidecar.is_file():
        with contextlib.suppress(Exception):
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            names = raw.get("classes") if isinstance(raw, dict) else raw
            if isinstance(names, list) and all(isinstance(x, str) and x.strip() for x in names):
                return tuple(x.strip() for x in names)
    return UI_VISUAL_CLASSES


def _dominant_color_tag(rgb_patch: NDArray[np.uint8]) -> str:
    """Classify a crop's salient color in < 0.1 ms using pure NumPy (for target/button grounding)."""
    if rgb_patch.size == 0 or rgb_patch.ndim != 3:
        return ""
    flat = rgb_patch.reshape(-1, 3).astype(np.float32)
    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    # Focus on saturated foreground pixels if at least 8% of patch is colorful.
    colorful = sat >= 0.30
    if int(np.count_nonzero(colorful)) >= max(4, int(0.08 * len(flat))):
        rm, gm, bm = float(r[colorful].mean()), float(g[colorful].mean()), float(b[colorful].mean())
        if rm > gm * 1.35 and rm > bm * 1.35:
            return "orange" if gm > 120.0 and gm > bm * 1.4 else "red"
        if gm > rm * 1.25 and gm > bm * 1.25:
            return "green"
        if bm > rm * 1.25 and bm > gm * 1.15:
            return "cyan" if gm > 150.0 else "blue"
        if rm > 170.0 and gm > 160.0 and bm < 110.0:
            return "yellow"
        if rm > 120.0 and bm > 120.0 and gm < min(rm, bm) * 0.85:
            return "purple"
    lum = float((0.299 * r + 0.587 * g + 0.114 * b).mean())
    if lum >= 200.0:
        return "white"
    if lum <= 65.0:
        return "dark"
    return "gray"


def _quadrant_tag(cx: float, cy: float, w: float, h: float) -> str:
    if w <= 0.0 or h <= 0.0:
        return ""
    rx, ry = cx / w, cy / h
    v = "top" if ry < 0.33 else ("bottom" if ry > 0.67 else "mid")
    hz = "left" if rx < 0.33 else ("right" if rx > 0.67 else "center")
    return "center" if (v == "mid" and hz == "center") else f"{v}-{hz}"


def _letterbox_rgb(img: Image.Image, target_hw: tuple[int, int]) -> tuple[NDArray[np.float32], float, float, float]:
    """Resize RGB image with aspect-preserving top-left pad for YOLOX/DETR ONNX inference."""
    th, tw = target_hw
    rgb = img.convert("RGB")
    iw, ih = rgb.size
    if iw <= 0 or ih <= 0:
        return (np.zeros((1, 3, th, tw), dtype=np.float32), 1.0, 0.0, 0.0)
    scale = min(tw / iw, th / ih)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw, :] = np.asarray(resized, dtype=np.uint8)
    arr = canvas.transpose(2, 0, 1).astype(np.float32)[None, ...]
    return (arr, scale, 0.0, 0.0)


def _nms_xyxy(boxes: NDArray[np.float32], scores: NDArray[np.float32], iou_thresh: float = 0.45, max_det: int = 32) -> list[int]:
    """Pure-NumPy greedy NMS (zero cv2/torchvision)."""
    if len(scores) == 0:
        return []
    order = np.argsort(-scores)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[(inter / union) <= iou_thresh]
    return keep


def _sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(x, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def decode_detector_outputs(
    outputs: Sequence[NDArray[np.float32]],
    *,
    input_hw: tuple[int, int],
    scale: float,
    img_wh: tuple[int, int],
    class_names: Sequence[str],
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    max_det: int = 24,
) -> list[tuple[float, float, float, float, int, float]]:
    """Decode either RF-DETR/RT-DETR (2 outputs: boxes+logits) or YOLOX (1 output: [1,N,5+C]) tensors."""
    th, tw = input_hw
    iw, ih = img_wh
    n_cls = max(1, len(class_names))
    if not outputs:
        return []

    # Format A: End-to-end DETR (RF-DETR / RT-DETR) -> boxes [1, Q, 4] (cx,cy,w,h in 0..1) + logits [1, Q, C]
    if len(outputs) >= 2 and outputs[0].ndim == 3 and outputs[0].shape[-1] == 4 and outputs[1].ndim == 3:
        raw_boxes = np.asarray(outputs[0][0], dtype=np.float32)
        raw_logits = np.asarray(outputs[1][0], dtype=np.float32)
        probs = raw_logits if (raw_logits.min() >= 0.0 and raw_logits.max() <= 1.0) else _sigmoid(raw_logits)
        cls_ids = np.argmax(probs, axis=-1)
        scores = probs[np.arange(len(probs)), cls_ids]
        keep_mask = scores >= conf_thresh
        if not np.any(keep_mask):
            return []
        sel_boxes, sel_cls, sel_scores = raw_boxes[keep_mask], cls_ids[keep_mask], scores[keep_mask]
        # Convert normalized cx,cy,w,h on padded input canvas back to original pixel x1,y1,x2,y2.
        cx = sel_boxes[:, 0] * (tw if sel_boxes[:, 0].max() <= 1.5 else 1.0)
        cy = sel_boxes[:, 1] * (th if sel_boxes[:, 1].max() <= 1.5 else 1.0)
        bw = sel_boxes[:, 2] * (tw if sel_boxes[:, 2].max() <= 1.5 else 1.0)
        bh = sel_boxes[:, 3] * (th if sel_boxes[:, 3].max() <= 1.5 else 1.0)
        inv = 1.0 / max(scale, 1e-6)
        x1 = np.clip((cx - bw * 0.5) * inv, 0.0, float(iw))
        y1 = np.clip((cy - bh * 0.5) * inv, 0.0, float(ih))
        x2 = np.clip((cx + bw * 0.5) * inv, 0.0, float(iw))
        y2 = np.clip((cy + bh * 0.5) * inv, 0.0, float(ih))
        order = np.argsort(-sel_scores)[:max_det]
        return [
            (float(x1[k]), float(y1[k]), float(x2[k]), float(y2[k]), int(sel_cls[k]) % n_cls, float(sel_scores[k]))
            for k in order
            if (x2[k] - x1[k]) >= 4.0 and (y2[k] - y1[k]) >= 4.0
        ]

    # Format B: YOLOX-style single tensor [1, N, 5+C] (cx, cy, w, h, obj, cls_0..cls_C) or [1, N, 4+C]
    arr = np.asarray(outputs[0], dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 5:
        return []
    cols = arr.shape[1]
    if cols == 5 + n_cls or cols > 4 + n_cls:
        obj = arr[:, 4]
        cls_mat = arr[:, 5 : 5 + n_cls]
        cls_ids = np.argmax(cls_mat, axis=-1)
        scores = obj * cls_mat[np.arange(len(arr)), cls_ids]
    else:
        cls_mat = arr[:, 4 : 4 + n_cls]
        cls_ids = np.argmax(cls_mat, axis=-1)
        scores = cls_mat[np.arange(len(arr)), cls_ids]
    keep_mask = scores >= conf_thresh
    if not np.any(keep_mask):
        return []
    sub, sel_cls, sel_scores = arr[keep_mask], cls_ids[keep_mask], scores[keep_mask]
    inv = 1.0 / max(scale, 1e-6)
    cx, cy, bw, bh = sub[:, 0] * inv, sub[:, 1] * inv, sub[:, 2] * inv, sub[:, 3] * inv
    boxes_xyxy = np.stack([
        np.clip(cx - bw * 0.5, 0.0, float(iw)),
        np.clip(cy - bh * 0.5, 0.0, float(ih)),
        np.clip(cx + bw * 0.5, 0.0, float(iw)),
        np.clip(cy + bh * 0.5, 0.0, float(ih)),
    ], axis=-1).astype(np.float32)
    kept = _nms_xyxy(boxes_xyxy, sel_scores.astype(np.float32), iou_thresh=iou_thresh, max_det=max_det)
    return [
        (float(boxes_xyxy[k, 0]), float(boxes_xyxy[k, 1]), float(boxes_xyxy[k, 2]), float(boxes_xyxy[k, 3]), int(sel_cls[k]) % n_cls, float(sel_scores[k]))
        for k in kept
        if (boxes_xyxy[k, 2] - boxes_xyxy[k, 0]) >= 4.0 and (boxes_xyxy[k, 3] - boxes_xyxy[k, 1]) >= 4.0
    ]


class OnnxVisualGBufferDetector:
    """Lazy-loaded Apache-2.0 ONNX UI detector feeding ``DesktopGBuffer.mog_marks``."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        conf_thresh: float = 0.35,
        max_det: int = 24,
        prefer_coreml: bool = True,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path is not None else discover_ui_detector_onnx()
        self.conf_thresh = float(conf_thresh)
        self.max_det = max(1, int(max_det))
        self.prefer_coreml = bool(prefer_coreml)
        self.class_names: tuple[str, ...] = load_detector_class_names(self.model_path) if self.model_path is not None else UI_VISUAL_CLASSES
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._input_name: str = ""
        self._input_hw: tuple[int, int] = (416, 416)
        self._normalize_01: bool = False
        self._active_provider: str = ""
        self._failed: bool = False

    @property
    def available(self) -> bool:
        return bool(self.model_path is not None and self.model_path.is_file() and not self._failed)

    @property
    def active_provider(self) -> str:
        return self._active_provider

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if not self.available or self.model_path is None:
            return False
        with self._lock:
            if self._session is not None:
                return True
            if self._failed:
                return False
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                avail = set(ort.get_available_providers())
                providers: list[str] = []
                if sys.platform == "darwin" and self.prefer_coreml and "CoreMLExecutionProvider" in avail:
                    providers.append("CoreMLExecutionProvider")
                elif sys.platform == "win32":
                    for ep in ("DmlExecutionProvider", "CUDAExecutionProvider"):
                        if ep in avail:
                            providers.append(ep)
                providers.append("CPUExecutionProvider")
                try:
                    sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers)
                except Exception:
                    sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0]
                shape = inp.shape
                h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 416
                w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 416
                self._session = sess
                self._input_name = str(inp.name)
                self._input_hw = (h, w)
                # DETR models expect [0..1] normalized ImageNet RGB; YOLOX expects [0..255] float32.
                self._normalize_01 = len(sess.get_outputs()) >= 2 or "detr" in self.model_path.name.lower()
                self._active_provider = str((sess.get_providers() or ["CPUExecutionProvider"])[0])
                return True
            except Exception:
                self._failed = True
                return False

    def detect(
        self,
        image: Image.Image,
        *,
        window_bounds: ScreenRect | tuple[float, float, float, float] | None = None,
    ) -> tuple[VisualMark, ...]:
        """Run local ONNX inference on ``image`` and return ``VisualMark`` items in logical coordinates."""
        if not self._ensure_session() or self._session is None:
            return ()
        t0 = time.perf_counter()
        iw, ih = image.size
        if iw <= 4 or ih <= 4:
            return ()
        arr, scale, _, _ = _letterbox_rgb(image, self._input_hw)
        if self._normalize_01:
            arr = arr / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
            arr = (arr - mean) / std
        with contextlib.suppress(Exception):
            raw_outs = self._session.run(None, {self._input_name: arr})
            decoded = decode_detector_outputs(
                raw_outs, input_hw=self._input_hw, scale=scale, img_wh=(iw, ih),
                class_names=self.class_names, conf_thresh=self.conf_thresh, max_det=self.max_det,
            )
            if not decoded:
                return ()
            if isinstance(window_bounds, ScreenRect):
                bx, by, bw, bh = window_bounds.x, window_bounds.y, window_bounds.width, window_bounds.height
            elif isinstance(window_bounds, tuple) and len(window_bounds) == 4:
                bx, by, bw, bh = (float(window_bounds[0]), float(window_bounds[1]), float(window_bounds[2]), float(window_bounds[3]))
            else:
                bx, by, bw, bh = 0.0, 0.0, float(iw), float(ih)
            sx = bw / max(float(iw), 1.0)
            sy = bh / max(float(ih), 1.0)
            rgb_np = np.asarray(image.convert("RGB"), dtype=np.uint8)
            marks: list[VisualMark] = []
            for idx, (x1, y1, x2, y2, cls_id, score) in enumerate(decoded):
                role = self.class_names[cls_id] if 0 <= cls_id < len(self.class_names) else "button_unlabeled"
                patch = rgb_np[max(0, int(y1)) : min(ih, int(y2)), max(0, int(x1)) : min(iw, int(x2))]
                color = _dominant_color_tag(patch)
                lx, ly = bx + x1 * sx, by + y1 * sy
                lw, lh = max(4.0, (x2 - x1) * sx), max(4.0, (y2 - y1) * sy)
                quad = _quadrant_tag((x1 + x2) * 0.5, (y1 + y2) * 0.5, float(iw), float(ih))
                attrs = ", ".join(a for a in (color, quad) if a)
                lbl = f"{role} ({attrs})" if attrs else role
                marks.append(VisualMark(
                    mark_id=f"vis:{role}:{idx}",
                    role=role,
                    label=lbl,
                    bounds=(round(lx, 1), round(ly, 1), round(lw, 1), round(lh, 1)),
                    confidence=round(score, 3),
                    color_tag=color,
                    quadrant=quad,
                ))
            _ = (time.perf_counter() - t0) * 1000.0
            return tuple(marks)
        return ()

    def detect_gbuffer_dicts(
        self,
        image: Image.Image,
        *,
        window_bounds: ScreenRect | tuple[float, float, float, float] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Convenience wrapper emitting ``DesktopGBuffer.update_from_sources(..., mog_marks=...)`` dicts."""
        return tuple(m.to_gbuffer_dict() for m in self.detect(image, window_bounds=window_bounds))


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_DETECTOR: OnnxVisualGBufferDetector | None = None


def get_default_ui_detector() -> OnnxVisualGBufferDetector | None:
    """Return a shared ``OnnxVisualGBufferDetector`` if weights are installed locally."""
    global _SINGLETON_DETECTOR
    if os.environ.get("OPENDIVE_TEST_MODE") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return None
    if os.environ.get("OPENDIVE_VISUAL_GBUFFER", "1").strip().lower() in {"0", "false", "off"}:
        return None
    with _SINGLETON_LOCK:
        if _SINGLETON_DETECTOR is None:
            cand = discover_ui_detector_onnx()
            if cand is None:
                return None
            _SINGLETON_DETECTOR = OnnxVisualGBufferDetector(cand)
        return _SINGLETON_DETECTOR if _SINGLETON_DETECTOR.available else None


def prewarm_ui_detector_async() -> None:
    """Compile the CoreML/ONNX execution graph silently in a daemon thread at app startup."""
    det = get_default_ui_detector()
    if det is None or not det.available:
        return

    def _warm() -> None:
        with contextlib.suppress(Exception):
            if det._ensure_session():
                det.detect(Image.new("RGB", (64, 64), (20, 20, 20)))

    threading.Thread(target=_warm, name="opendive-onnx-prewarm", daemon=True).start()


__all__ = [
    "UI_VISUAL_CLASSES",
    "OnnxVisualGBufferDetector",
    "VisualMark",
    "decode_detector_outputs",
    "discover_ui_detector_onnx",
    "get_default_ui_detector",
    "load_detector_class_names",
    "prewarm_ui_detector_async",
]
