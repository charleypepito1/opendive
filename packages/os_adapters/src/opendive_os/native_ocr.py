"""Zero-VRAM Cross-Platform OS-Native OCR Adapter (Windows.Media.Ocr RPC + macOS Apple Vision)."""

from __future__ import annotations

import importlib
import io
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_MIN_HORIZONTAL_SPLIT_GAP_PX = 48.0


@dataclass(frozen=True, slots=True)
class OcrElement:
    text: str
    x: float
    y: float
    width: float
    height: float
    source: str = "ocr"
    confidence: float = 0.95

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width * 0.5, self.y + self.height * 0.5)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)


@dataclass(frozen=True, slots=True)
class OcrScanResult:
    ok: bool
    elements: tuple[OcrElement, ...] = ()
    lines: tuple[OcrElement, ...] = ()
    elapsed_ms: int = 0
    backend: str = ""
    bounds: tuple[int, int, int, int] | None = None
    error: str | None = None


def _coerce_element(box: Any) -> OcrElement | None:
    if isinstance(box, OcrElement):
        cleaned = box.text.strip()
        if not cleaned:
            return None
        if cleaned == box.text:
            return box
        return OcrElement(cleaned, box.x, box.y, box.width, box.height, box.source, box.confidence)
    text = str(getattr(box, "text", "")).strip()
    if not text:
        return None
    return OcrElement(
        text=text,
        x=float(getattr(box, "x", 0.0)),
        y=float(getattr(box, "y", 0.0)),
        width=float(getattr(box, "width", 0.0)),
        height=float(getattr(box, "height", 0.0)),
        source=str(getattr(box, "source", "ocr")),
        confidence=float(getattr(box, "confidence", 0.95)),
    )


def cluster_ocr_boxes(
    boxes: Sequence[Any],
    *,
    y_tolerance_px: float = 4.0,
    gap_factor: float = 2.8,
) -> tuple[OcrElement, ...]:
    """Cluster word boxes into spatial UI lines, splitting wide horizontal gaps between buttons."""
    items = [el for b in boxes if (el := _coerce_element(b)) is not None]
    if not items:
        return ()

    items.sort(key=lambda el: (el.y + el.height * 0.5, el.x))
    tol = max(0.0, float(y_tolerance_px))
    rows: list[tuple[float, list[OcrElement]]] = []
    for el in items:
        cy = el.y + el.height * 0.5
        if rows and abs(cy - rows[-1][0]) <= tol:
            row_cy, row_items = rows[-1]
            n = float(len(row_items))
            rows[-1] = ((row_cy * n + cy) / (n + 1.0), [*row_items, el])
        else:
            rows.append((cy, [el]))

    clustered: list[OcrElement] = []
    for _row_cy, row_items in rows:
        row_items.sort(key=lambda el: (el.x, el.y))
        avg_h = sum(max(0.0, el.height) for el in row_items) / float(len(row_items))
        split_gap = max(_MIN_HORIZONTAL_SPLIT_GAP_PX, avg_h * float(gap_factor))

        segments: list[list[OcrElement]] = []
        for el in row_items:
            if segments and (el.x - (segments[-1][-1].x + max(0.0, segments[-1][-1].width))) > split_gap:
                segments.append([el])
            elif segments:
                segments[-1].append(el)
            else:
                segments.append([el])

        for seg in segments:
            min_x = min(el.x for el in seg)
            min_y = min(el.y for el in seg)
            max_x = max(el.x + max(0.0, el.width) for el in seg)
            max_y = max(el.y + max(0.0, el.height) for el in seg)
            avg_conf = sum(el.confidence for el in seg) / float(len(seg))
            clustered.append(
                OcrElement(
                    text=" ".join(el.text for el in seg),
                    x=min_x,
                    y=min_y,
                    width=max(0.0, max_x - min_x),
                    height=max(0.0, max_y - min_y),
                    source=seg[0].source,
                    confidence=avg_conf,
                )
            )
    return tuple(clustered)


def _merge_lines_and_words(lines: Sequence[OcrElement], words: Sequence[OcrElement]) -> tuple[OcrElement, ...]:
    merged: list[OcrElement] = []
    seen: set[tuple[str, int, int]] = set()
    for el in (*lines, *words):
        key = (el.text.strip().lower(), round(el.x), round(el.y))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        merged.append(el)
    return tuple(merged)


def _extract_bounds_tuple(window_bounds: Any, fallback_w: int, fallback_h: int) -> tuple[float, float, float, float]:
    if window_bounds is None:
        return (0.0, 0.0, float(fallback_w), float(fallback_h))
    if isinstance(window_bounds, (tuple, list)) and len(window_bounds) == 4:
        return (float(window_bounds[0]), float(window_bounds[1]), float(window_bounds[2]), float(window_bounds[3]))
    return (
        float(getattr(window_bounds, "x", 0.0)),
        float(getattr(window_bounds, "y", 0.0)),
        float(getattr(window_bounds, "width", fallback_w)),
        float(getattr(window_bounds, "height", fallback_h)),
    )


def _scan_macos_apple_vision(image: Any, *, window_bounds: Any = None, max_words: int = 600) -> OcrScanResult:
    t0 = time.monotonic()
    try:
        vision = importlib.import_module("Vision")
        foundation = importlib.import_module("Foundation")
    except Exception as exc:
        return OcrScanResult(ok=False, backend="unavailable", error=f"apple_vision_unavailable: {exc}")

    try:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        raw_png = buf.getvalue()
        ns_data = foundation.NSData.dataWithBytes_length_(raw_png, len(raw_png))
        handler = vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
        request = vision.VNRecognizeTextRequest.alloc().init()
        if hasattr(vision, "VNRequestTextRecognitionLevelAccurate"):
            request.setRecognitionLevel_(vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(True)
        ok_req, err = handler.performRequests_error_([request], None)
        if not ok_req:
            return OcrScanResult(ok=False, elapsed_ms=int((time.monotonic() - t0) * 1000), backend="apple_vision", error=f"apple_vision_failed: {err}")

        ox, oy, ow, oh = _extract_bounds_tuple(window_bounds, int(image.width), int(image.height))
        raw_elements: list[OcrElement] = []
        for obs in request.results() or ():
            if len(raw_elements) >= max(1, int(max_words)):
                break
            cands = obs.topCandidates_(1)
            if not cands or not (text := str(cands[0].string()).strip()):
                continue
            bbox = obs.boundingBox()
            bx, by, bw, bh = float(bbox.origin.x), float(bbox.origin.y), float(bbox.size.width), float(bbox.size.height)
            raw_elements.append(
                OcrElement(
                    text=text, x=ox + bx * ow, y=oy + (1.0 - (by + bh)) * oh,
                    width=bw * ow, height=bh * oh, source="ocr", confidence=float(cands[0].confidence()),
                )
            )
        lines = cluster_ocr_boxes(raw_elements)
        return OcrScanResult(
            ok=True, elements=_merge_lines_and_words(lines, raw_elements), lines=lines,
            elapsed_ms=int((time.monotonic() - t0) * 1000), backend="apple_vision",
            bounds=(round(ox), round(oy), round(ow), round(oh)),
        )
    except Exception as exc:
        return OcrScanResult(ok=False, elapsed_ms=int((time.monotonic() - t0) * 1000), backend="unavailable", error=f"apple_vision_error: {exc}")


def scan_screen_native_ocr(
    *,
    win_native_rpc: Any | None = None,
    crop_rect: tuple[int, int, int, int] | None = None,
    hwnd: int | None = None,
    image: Any | None = None,
    window_bounds: Any | None = None,
    max_words: int = 600,
) -> OcrScanResult:
    """Scan the active screen/window via RAM-only OS-native OCR (Windows WinRT RPC or macOS Vision)."""
    if os.environ.get("OPENDIVE_TEST_MODE") == "1":
        return OcrScanResult(ok=False, backend="test_mode", error="disabled_in_test_mode")

    if win_native_rpc is not None:
        res = win_native_rpc.ocr_screen(hwnd=hwnd, crop_rect=crop_rect, max_words=max_words)
        if not res.ok:
            return OcrScanResult(
                ok=False, elapsed_ms=int(getattr(res, "elapsed_ms", 0)),
                backend=str(getattr(res, "backend", "") or "windows_media_ocr"),
                error=str(getattr(res, "error", None) or getattr(res, "reason_code", None) or "ocr_failed"),
            )
        word_els = tuple(el for w in (getattr(res, "words", ()) or ()) if (el := _coerce_element(w)) is not None)
        raw_lines = tuple(el2 for ln in (getattr(res, "lines", ()) or ()) if (el2 := _coerce_element(ln)) is not None)
        dpi = max(1.0, float(getattr(res, "dpi_scale", 1.0) or 1.0))
        lines = raw_lines if raw_lines else cluster_ocr_boxes(word_els, y_tolerance_px=4.0 * dpi)
        b = getattr(res, "bounds", None)
        bounds_t = (int(b.x), int(b.y), int(b.width), int(b.height)) if b is not None else None
        return OcrScanResult(
            ok=True, elements=_merge_lines_and_words(lines, word_els), lines=lines,
            elapsed_ms=int(getattr(res, "elapsed_ms", 0)),
            backend=str(getattr(res, "backend", "") or "windows_media_ocr"), bounds=bounds_t,
        )

    if sys.platform == "darwin" and image is not None:
        return _scan_macos_apple_vision(image, window_bounds=window_bounds, max_words=max_words)

    return OcrScanResult(ok=False, backend="unavailable", error="no_native_ocr_backend_available")


__all__ = ["OcrElement", "OcrScanResult", "cluster_ocr_boxes", "scan_screen_native_ocr"]
