"""Pluggable local-only ONNX / BYO Visual Privacy Redactor (RAM-only pixel masking).

OpenDive ships zero proprietary weights. Users may optionally supply their own local
ONNX privacy redaction model (for example, a user-downloaded third-party model such as
Blink-4.3M or an Apache-2.0 detector/masker) in ``vision.visual_redactor_model_dir``
(or ``<models_dir>/visual_redactor``).

Safety & Gate S invariants:
- 100% RAM-only: unredacted frames are never written to disk.
- Fail-closed: if ``safety.relax_blindfold_with_visual_redactor`` is enabled but the
  local redactor is missing or fails to initialize, ``ready`` is ``False`` and Blindfold
  remains strictly enforced.
- ORT sessions pin ``intra_op_num_threads=1, inter_op_num_threads=1, enable_cpu_mem_arena=False``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw

from opendive_protocol.config import OpenDiveConfig

BONE_PLATE_REDACT_RGB: tuple[int, int, int] = (12, 12, 12)  # #0c0c0c
BYO_REDACTOR_DISCLAIMER = (
    "Third-party BYO visual redaction weights are supplied by the user and used at your own risk; "
    "RED action confirmations and physical kill switches remain active."
)


@dataclass(frozen=True, slots=True)
class RedactionBox:
    """Pixel-space bounding box to obscure before any cloud VLM sees a screenshot."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0
    label: str = "pii"


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Result of running local visual redaction on one in-memory frame."""

    image: Image.Image
    boxes: tuple[RedactionBox, ...] = ()
    latency_ms: float = 0.0
    applied: bool = False
    backend: str = "none"
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RedactorStatus:
    """Diagnostic summary of the local BYO visual privacy redactor."""

    enabled: bool
    ready: bool
    backend: str
    model_dir: str | None
    model_files: tuple[str, ...] = ()
    disclaimer: str = BYO_REDACTOR_DISCLAIMER
    reason: str = ""


class VisualRedactor(Protocol):
    """Protocol implemented by local RAM-only visual redactors."""

    @property
    def ready(self) -> bool: ...

    def status(self) -> RedactorStatus: ...

    def redact_image(self, img: Image.Image) -> RedactionResult: ...


def resolve_default_redactor_dir() -> Path:
    """Resolve the default local BYO visual-redactor weights directory."""
    if env_dir := os.environ.get("OPENDIVE_VISUAL_REDACTOR_DIR", "").strip():
        return Path(env_dir).expanduser()
    if cache_root := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        base = Path(cache_root).expanduser()
        return base / "visual_redactor" if base.name.lower() == "models" else base / "models" / "visual_redactor"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "opendive" / "models" / "visual_redactor"
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(local) if local else (Path.home() / "AppData" / "Local")
        return root / "opendive" / "models" / "visual_redactor"
    return Path.home() / ".cache" / "opendive" / "models" / "visual_redactor"


def paint_redaction_boxes(
    img: Image.Image,
    boxes: Sequence[RedactionBox],
    *,
    padding_px: int = 4,
    fill: tuple[int, int, int] = BONE_PLATE_REDACT_RGB,
) -> Image.Image:
    """Return an in-memory RGB copy with every box obscured in solid Bone Plate ``#0c0c0c``."""
    out = img.convert("RGB").copy()
    if not boxes:
        return out
    w, h = out.size
    pad = max(0, int(padding_px))
    draw = ImageDraw.Draw(out)
    for box in boxes:
        x1 = max(0, min(w - 1, int(box.x1) - pad))
        y1 = max(0, min(h - 1, int(box.y1) - pad))
        x2 = max(x1 + 1, min(w, int(box.x2) + pad))
        y2 = max(y1 + 1, min(h, int(box.y2) + pad))
        draw.rectangle((x1, y1, x2, y2), fill=fill)
    return out


def parse_onnx_redaction_outputs(
    outputs: Sequence[Any],
    *,
    img_width: int,
    img_height: int,
    confidence: float = 0.35,
    box_format: str = "auto",
) -> list[RedactionBox]:
    """Decode standard ONNX detector boxes or segmentation masks into pixel ``RedactionBox``es."""
    boxes: list[RedactionBox] = []
    for raw in outputs:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.size == 0:
            continue
        # Segmentation probability mask: [1, 1, H, W] or spatial [1, H, W] / [H, W] (never YOLO [1, 4+C, N] with N >> 4+C).
        h_dim, w_dim = (arr.shape[-2], arr.shape[-1]) if arr.ndim >= 2 else (0, 0)
        is_seg_mask = (
            arr.ndim in (2, 3, 4)
            and min(h_dim, w_dim) >= 16
            and (arr.ndim == 2 or arr.shape[0] == 1)
            and (arr.ndim < 4 or arr.shape[1] == 1)
            and (arr.ndim == 4 or max(h_dim, w_dim) <= min(h_dim, w_dim) * 4)
        )
        if is_seg_mask:
            mask = np.squeeze(arr)
            if mask.ndim == 2:
                ys, xs = np.where(mask >= confidence)
                if ys.size > 0 and xs.size > 0:
                    mh, mw = mask.shape
                    boxes.append(
                        RedactionBox(
                            x1=round(float(xs.min()) * img_width / mw),
                            y1=round(float(ys.min()) * img_height / mh),
                            x2=round((float(xs.max()) + 1.0) * img_width / mw),
                            y2=round((float(ys.max()) + 1.0) * img_height / mh),
                            score=float(mask[ys, xs].max()),
                            label="mask",
                        )
                    )
                continue
        # Bounding-box detector tensor: [N, 4..6], [1, N, 5+], or [1, 4+C, N]
        mat = arr[0] if arr.ndim == 3 and arr.shape[0] == 1 else arr
        if mat.ndim != 2:
            continue
        if mat.shape[0] in (4, 5, 6) and mat.shape[1] > mat.shape[0]:
            mat = mat.T
        if mat.shape[1] < 4:
            continue
        coords = mat[:, :4]
        scores = mat[:, 4] if mat.shape[1] >= 5 else np.ones((mat.shape[0],), dtype=np.float32)
        normalized = bool(np.max(np.abs(coords)) <= 1.5)
        use_xywh = box_format == "xywh"
        for idx in range(mat.shape[0]):
            sc = float(scores[idx])
            if sc < confidence:
                continue
            a, b, c, d = (float(v) for v in coords[idx])
            if normalized:
                a, b, c, d = a * img_width, b * img_height, c * img_width, d * img_height
            if use_xywh or (box_format == "auto" and (c <= a or d <= b)):
                x1, y1, x2, y2 = a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0
            else:
                x1, y1, x2, y2 = a, b, c, d
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes.append(RedactionBox(x1=round(x1), y1=round(y1), x2=round(x2), y2=round(y2), score=sc))
    return boxes


def _coerce_boxes(raw: Sequence[Any]) -> list[RedactionBox]:
    out: list[RedactionBox] = []
    for item in raw:
        if isinstance(item, RedactionBox):
            out.append(item)
        elif isinstance(item, (tuple, list)) and len(item) >= 4:
            sc = float(item[4]) if len(item) >= 5 else 1.0
            out.append(RedactionBox(int(item[0]), int(item[1]), int(item[2]), int(item[3]), score=sc))
    return out


class CallableVisualRedactor:
    """In-memory redactor backed by a Python callable (for tests or BYO ``redactor_hook.py``)."""

    def __init__(
        self,
        detect_fn: Callable[[Image.Image], Sequence[RedactionBox | tuple[int, int, int, int]]],
        *,
        padding_px: int = 4,
        backend: str = "byo_hook",
        model_dir: str | None = None,
    ) -> None:
        self._detect_fn = detect_fn
        self._padding_px = max(0, int(padding_px))
        self._backend = backend
        self._model_dir = model_dir

    @property
    def ready(self) -> bool:
        return True

    def status(self) -> RedactorStatus:
        return RedactorStatus(enabled=True, ready=True, backend=self._backend, model_dir=self._model_dir, reason="ready")

    def redact_image(self, img: Image.Image) -> RedactionResult:
        t0 = time.perf_counter()
        try:
            boxes = tuple(_coerce_boxes(self._detect_fn(img)))
            redacted = paint_redaction_boxes(img, boxes, padding_px=self._padding_px)
            return RedactionResult(
                image=redacted, boxes=boxes, latency_ms=(time.perf_counter() - t0) * 1000.0,
                applied=True, backend=self._backend,
            )
        except Exception as exc:
            return RedactionResult(
                image=img, boxes=(), latency_ms=(time.perf_counter() - t0) * 1000.0,
                applied=False, backend=self._backend, error=str(exc),
            )


class OnnxVisualRedactor:
    """Local BYO ONNX visual privacy redactor (supports ``redactor_hook.py`` or ``*.onnx``)."""

    def __init__(
        self,
        *,
        model_dir: Path | str | None = None,
        confidence: float = 0.35,
        padding_px: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser() if model_dir else resolve_default_redactor_dir()
        self.confidence = float(confidence)
        self.padding_px = max(0, int(padding_px))
        self._session: Any = None
        self._hook_fn: Callable[..., Any] | None = None
        self._meta: dict[str, Any] = {}
        self._model_files: tuple[str, ...] = ()
        self._backend = "none"
        self._reason = "not_initialized"
        self._load()

    def _load(self) -> None:
        if not self.model_dir.is_dir():
            self._reason = f"Model directory not found: {self.model_dir}"
            return
        meta_path = self.model_dir / "redactor.json"
        if meta_path.is_file():
            with contextlib.suppress(Exception):
                parsed = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    self._meta = parsed
        onnx_files = sorted(self.model_dir.glob("*.onnx"))
        self._model_files = tuple(p.name for p in onnx_files)

        hook_path = self.model_dir / "redactor_hook.py"
        if hook_path.is_file():
            try:
                spec = importlib.util.spec_from_file_location("opendive_byo_redactor_hook", hook_path)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    fn = getattr(mod, "detect_boxes", None)
                    if callable(fn):
                        self._hook_fn = fn
                        self._backend = "byo_hook"
                        self._reason = f"Loaded BYO hook from {hook_path.name}"
                        return
            except Exception as exc:
                self._reason = f"Failed loading {hook_path.name}: {exc}"
                return

        if not onnx_files:
            self._reason = f"No .onnx or redactor_hook.py found in {self.model_dir}"
            return
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            preferred = str(self._meta.get("model_file") or "").strip()
            target = (self.model_dir / preferred) if preferred and (self.model_dir / preferred).is_file() else onnx_files[0]
            self._session = ort.InferenceSession(str(target), sess_options=opts, providers=["CPUExecutionProvider"])
            self._backend = "onnx_runtime"
            self._reason = f"Loaded ONNX redactor {target.name}"
        except Exception as exc:
            self._reason = f"ONNX Runtime init failed: {exc}"

    @property
    def ready(self) -> bool:
        return self._hook_fn is not None or self._session is not None

    def status(self) -> RedactorStatus:
        return RedactorStatus(
            enabled=True, ready=self.ready, backend=self._backend, model_dir=str(self.model_dir),
            model_files=self._model_files, reason=self._reason,
        )

    def redact_image(self, img: Image.Image) -> RedactionResult:
        t0 = time.perf_counter()
        if not self.ready:
            return RedactionResult(image=img, applied=False, backend=self._backend, error=self._reason)
        try:
            if self._hook_fn is not None:
                raw_boxes = self._hook_fn(img, self.model_dir, self.confidence)
                boxes = tuple(_coerce_boxes(raw_boxes))
            else:
                boxes = tuple(self._run_onnx(img))
            redacted = paint_redaction_boxes(img, boxes, padding_px=self.padding_px)
            return RedactionResult(
                image=redacted, boxes=boxes, latency_ms=(time.perf_counter() - t0) * 1000.0,
                applied=True, backend=self._backend,
            )
        except Exception as exc:
            return RedactionResult(
                image=img, boxes=(), latency_ms=(time.perf_counter() - t0) * 1000.0,
                applied=False, backend=self._backend, error=str(exc),
            )

    def _run_onnx(self, img: Image.Image) -> list[RedactionBox]:
        assert self._session is not None
        inp = self._session.get_inputs()[0]
        shape = list(inp.shape)
        nhwc = len(shape) == 4 and shape[-1] == 3
        in_h = int(self._meta.get("input_height") or (shape[1] if nhwc else shape[2]) or 640) if len(shape) == 4 and isinstance(shape[1 if nhwc else 2], int) else int(self._meta.get("input_height") or 640)
        in_w = int(self._meta.get("input_width") or (shape[2] if nhwc else shape[3]) or 640) if len(shape) == 4 and isinstance(shape[2 if nhwc else 3], int) else int(self._meta.get("input_width") or 640)
        resized = img.convert("RGB").resize((in_w, in_h), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = arr[None, ...] if nhwc else np.transpose(arr, (2, 0, 1))[None, ...]
        outputs = self._session.run(None, {inp.name: tensor})
        return parse_onnx_redaction_outputs(
            outputs, img_width=img.width, img_height=img.height,
            confidence=self.confidence, box_format=str(self._meta.get("box_format") or "auto"),
        )


def build_visual_redactor(config: OpenDiveConfig) -> OnnxVisualRedactor | None:
    """Instantiate a local BYO visual redactor when enabled in ``VisionConfig``."""
    if not config.vision.visual_redactor_enabled:
        return None
    return OnnxVisualRedactor(
        model_dir=config.vision.visual_redactor_model_dir,
        confidence=config.vision.visual_redactor_confidence,
        padding_px=config.vision.visual_redactor_padding_px,
    )


__all__ = [
    "BONE_PLATE_REDACT_RGB",
    "BYO_REDACTOR_DISCLAIMER",
    "CallableVisualRedactor",
    "OnnxVisualRedactor",
    "RedactionBox",
    "RedactionResult",
    "RedactorStatus",
    "VisualRedactor",
    "build_visual_redactor",
    "paint_redaction_boxes",
    "parse_onnx_redaction_outputs",
    "resolve_default_redactor_dir",
]
