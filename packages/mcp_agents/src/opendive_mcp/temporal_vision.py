"""Bilingual temporal-cue detector and tiered-resolution multi-frame vision payloads."""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from PIL import Image

DEFAULT_TEMPORAL_GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_TEMPORAL_FRAMES = 3
HISTORICAL_FALLBACK_MAX_EDGE = 768
OPENAI_HISTORICAL_MAX_WIDTH = 768
OPENAI_HISTORICAL_MAX_HEIGHT = 432
OPENAI_NOW_MAX_WIDTH = 1280
OPENAI_NOW_MAX_HEIGHT = 720
HISTORICAL_JPEG_QUALITY = 68
NOW_JPEG_QUALITY = 74

_RAW_TEMPORAL_PATTERNS: tuple[str, ...] = (
    # English (9)
    r"\bwhat\b(?:\s+\w+){0,3}\s+\bjust\s+(?:flashed|popped|appeared|happened|closed|disappeared|vanished|changed|showed|went)\b",
    r"\bwhat(?:'s|\s+has|\s+just)?\s+changed\b",
    r"\bwhat\s+was\s+(?:there|that|on\s+screen|showing)\b",
    r"\bthat\s+was\s+(?:just\s+)?(?:there|on\s+screen|open|showing)\b",
    r"\bthat\s+just\s+(?:disappeared|vanished|closed|flashed|popped|appeared)\b",
    r"\b(?:a|one|two|few)\s+(?:second|moment)s?\s+ago\b",
    r"\b(?:previous|prior|earlier)\s+(?:screen|state|view|page|modal|popup|error|toast)\b",
    r"\bgo\s+back\s+to\s+what\s+i\s+was\b",
    r"\bbefore\s+(?:it|that)\s+(?:closed|disappeared|changed|vanished|popped)\b",
    # Quebec French (fr-CA) & Franglais (9)
    r"\b(?:tant[oô]t|tout\s+[aà]\s+l'heure)\b",
    r"\b(?:y'a|il\s+y\s+a|v'?l[aà])\s+(?:une|deux|quelques|\d+)\s+secondes?\b",
    r"\b(?:qu'est-ce\s+qui|qui|c'est\s+quoi\s+qui)\s+vient\s+d[e']\s*(?:flasher|popper|appara[iî]tre|changer|fermer|dispara[iî]tre|se\s+passer|sortir)\b",
    r"\bc'[eé]tait\s+quoi\b",
    r"\b(?:qu'est-ce\s+qui|quoi\s+qui)\s+a\s+chang[eé]\b",
    r"\bqui\s+[eé]tait\s+l[aà]\b",
    r"\bqui\s+vient\s+d[e']\s*(?:dispara[iî]tre|fermer|flasher|popper|appara[iî]tre|partir)\b",
    r"\breviens?\s+[aà]\s+ce\s+que\s+j[e']\s*(?:regardais|checkais|faisais|lisais)\b",
    r"\bl'[eé]cran\s+d'avant\b",
)

TEMPORAL_CUE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE) for pat in _RAW_TEMPORAL_PATTERNS
)


@dataclass(frozen=True, slots=True)
class TemporalFrameSpec:
    """Single keyframe input for multi-frame temporal grounding (RAM-only JPEG bytes)."""

    jpeg_bytes: bytes
    age_s: float
    trigger_event: str = "state_change"
    app_id: str = ""
    window_title: str = ""
    is_current: bool = False


def match_temporal_cue(utterance: str) -> str | None:
    """Return the first matched EN/fr-CA temporal cue phrase, or None if single-frame."""
    if not utterance or not utterance.strip():
        return None
    normalized = utterance.replace("\u2019", "'").replace("\u2018", "'")
    for pattern in TEMPORAL_CUE_PATTERNS:
        if (match := pattern.search(normalized)) is not None:
            return match.group(0)
    return None


def needs_temporal_frames(utterance: str) -> bool:
    """Return True when ``utterance`` explicitly references a recent visual change."""
    return match_temporal_cue(utterance) is not None


def downscale_jpeg_bytes(
    jpeg_bytes: bytes | bytearray,
    *,
    max_width: int,
    max_height: int,
    quality: int = HISTORICAL_JPEG_QUALITY,
) -> bytes:
    """Downscale JPEG bytes strictly in RAM preserving aspect ratio (4:2:0 subsampling)."""
    if max_width < 1 or max_height < 1:
        raise ValueError("max_width and max_height must be >= 1")
    with io.BytesIO(bytes(jpeg_bytes)) as src, Image.open(src) as img:
        work = img if img.mode == "RGB" else img.convert("RGB")
        w, h = work.size
        if w > max_width or h > max_height:
            scale = min(max_width / float(w), max_height / float(h))
            work = work.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
        with io.BytesIO() as out:
            work.save(out, format="JPEG", quality=max(1, min(100, int(quality))), subsampling=2)
            return out.getvalue()


def _downscale_if_larger(jpeg_bytes: bytes, *, max_width: int, max_height: int, quality: int) -> bytes:
    with io.BytesIO(jpeg_bytes) as src, Image.open(src) as img:
        if img.width <= max_width and img.height <= max_height:
            return jpeg_bytes
    return downscale_jpeg_bytes(jpeg_bytes, max_width=max_width, max_height=max_height, quality=quality)


def _extract_raw_bytes(item: Any) -> bytes:
    raw = getattr(item, "jpeg_buf", None)
    if raw is None:
        raw = getattr(item, "jpeg_bytes", b"")
    return bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else b""


def _normalize_frames(frames: Sequence[TemporalFrameSpec | Any]) -> list[TemporalFrameSpec]:
    """Coerce ``TemporalFrameSpec`` or duck-typed ``KeyframeEntry`` into chronological ``[T-2, T-1, NOW]``."""
    if not frames:
        raise ValueError("build_multiframe_request requires at least one frame")

    if all(not isinstance(item, TemporalFrameSpec) and hasattr(item, "timestamp") for item in frames):
        ordered = sorted(frames, key=lambda item: float(getattr(item, "timestamp", 0.0)))[-MAX_TEMPORAL_FRAMES:]
        newest_ts = float(getattr(ordered[-1], "timestamp", 0.0))
        return [
            TemporalFrameSpec(
                jpeg_bytes=_extract_raw_bytes(item),
                age_s=max(0.0, newest_ts - float(getattr(item, "timestamp", newest_ts))),
                trigger_event=str(getattr(item, "trigger_event", "state_change") or "state_change"),
                app_id=str(getattr(item, "app_id", "") or ""),
                window_title=str(getattr(item, "window_title", "") or ""),
                is_current=(idx == len(ordered) - 1),
            )
            for idx, item in enumerate(ordered)
        ]

    coerced = [
        item if isinstance(item, TemporalFrameSpec) else TemporalFrameSpec(
            jpeg_bytes=_extract_raw_bytes(item),
            age_s=max(0.0, float(getattr(item, "age_s", 0.0))),
            trigger_event=str(getattr(item, "trigger_event", "state_change") or "state_change"),
            app_id=str(getattr(item, "app_id", "") or ""),
            window_title=str(getattr(item, "window_title", "") or ""),
            is_current=bool(getattr(item, "is_current", False)),
        )
        for item in frames
    ]
    coerced.sort(key=lambda spec: (1 if spec.is_current else 0, -spec.age_s))
    window = coerced[-MAX_TEMPORAL_FRAMES:]
    last_idx = len(window) - 1
    return [
        TemporalFrameSpec(
            jpeg_bytes=spec.jpeg_bytes,
            age_s=0.0 if idx == last_idx else max(0.0, spec.age_s),
            trigger_event=spec.trigger_event or "state_change",
            app_id=spec.app_id,
            window_title=spec.window_title,
            is_current=(idx == last_idx),
        )
        for idx, spec in enumerate(window)
    ]


def _frame_header(spec: TemporalFrameSpec, *, offset_from_now: int) -> str:
    app_label = spec.app_id or spec.window_title or "unknown"
    trigger = spec.trigger_event or "state_change"
    if offset_from_now == 0 or spec.is_current:
        return (
            f"[CURRENT SCREEN NOW | 0.0s | trigger={trigger} | app={app_label} "
            "| CLICKABLE SoM MARKS ON THIS FRAME ONLY]"
        )
    return (
        f"[HISTORY T-{offset_from_now} | -{spec.age_s:.1f}s | trigger={trigger} "
        f"| app={app_label} | READ-ONLY CONTEXT]"
    )


def _build_openai_payload(
    specs: Sequence[TemporalFrameSpec],
    user_prompt: str,
    *,
    model: str,
    system_prompt: str,
    max_output_tokens: int,
    now_som_overlay_fn: Callable[[bytes], bytes] | None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    last_idx = len(specs) - 1
    for idx, spec in enumerate(specs):
        offset = last_idx - idx
        content.append({"type": "input_text", "text": _frame_header(spec, offset_from_now=offset)})
        if offset == 0:
            raw_now = now_som_overlay_fn(spec.jpeg_bytes) if now_som_overlay_fn is not None else spec.jpeg_bytes
            encoded = _downscale_if_larger(
                raw_now, max_width=OPENAI_NOW_MAX_WIDTH, max_height=OPENAI_NOW_MAX_HEIGHT, quality=NOW_JPEG_QUALITY
            )
            detail = "high"
        else:
            encoded = downscale_jpeg_bytes(
                spec.jpeg_bytes,
                max_width=OPENAI_HISTORICAL_MAX_WIDTH,
                max_height=OPENAI_HISTORICAL_MAX_HEIGHT,
                quality=HISTORICAL_JPEG_QUALITY,
            )
            detail = "low"
        b64 = base64.b64encode(encoded).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}", "detail": detail})
    content.append({"type": "input_text", "text": user_prompt})
    payload: dict[str, Any] = {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": max(1, int(max_output_tokens)),
    }
    if system_prompt.strip():
        payload["instructions"] = system_prompt
    return payload


def build_multiframe_request(
    frames: Sequence[TemporalFrameSpec | Any],
    user_prompt: str,
    *,
    model: str = DEFAULT_TEMPORAL_GEMINI_MODEL,
    provider: Literal["gemini", "openai", "codex"] = "gemini",
    system_prompt: str = "",
    max_output_tokens: int = 256,
    high_res_now: bool = False,
    now_som_overlay_fn: Callable[[bytes], bytes] | None = None,
) -> dict[str, Any]:
    """Build a chronological ``[T-2, T-1, NOW]`` multimodal payload with NOW-only SoM."""
    specs = _normalize_frames(frames)
    norm_provider, low_model = provider.strip().lower(), model.strip().lower()
    if norm_provider in ("openai", "codex") or low_model.startswith("gpt-"):
        return _build_openai_payload(
            specs, user_prompt, model=model, system_prompt=system_prompt,
            max_output_tokens=max_output_tokens, now_som_overlay_fn=now_som_overlay_fn,
        )

    is_gemini_25 = "2.5" in low_model
    parts: list[dict[str, Any]] = []
    last_idx = len(specs) - 1
    now_level = "MEDIA_RESOLUTION_HIGH" if high_res_now else "MEDIA_RESOLUTION_MEDIUM"

    for idx, spec in enumerate(specs):
        offset = last_idx - idx
        parts.append({"text": _frame_header(spec, offset_from_now=offset)})
        if offset == 0:
            img_bytes = now_som_overlay_fn(spec.jpeg_bytes) if now_som_overlay_fn is not None else spec.jpeg_bytes
            res_level = now_level
        else:
            img_bytes = (
                downscale_jpeg_bytes(
                    spec.jpeg_bytes,
                    max_width=HISTORICAL_FALLBACK_MAX_EDGE,
                    max_height=HISTORICAL_FALLBACK_MAX_EDGE,
                    quality=HISTORICAL_JPEG_QUALITY,
                )
                if is_gemini_25
                else spec.jpeg_bytes
            )
            res_level = "MEDIA_RESOLUTION_LOW"
        img_part: dict[str, Any] = {
            "inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(img_bytes).decode("ascii")}
        }
        if not is_gemini_25:
            img_part["mediaResolution"] = {"level": res_level}
        parts.append(img_part)

    parts.append({"text": user_prompt})
    if is_gemini_25:
        gen_cfg: dict[str, Any] = {
            "mediaResolution": "MEDIA_RESOLUTION_MEDIUM",
            "thinkingConfig": {"thinkingBudget": 0},
            "responseMimeType": "application/json",
            "maxOutputTokens": max(1, int(max_output_tokens)),
        }
    else:
        level = "LOW" if any(k in low_model for k in ("helium", "gemini-3.6", "gemini-3.7", "gemini-3.8")) else "MINIMAL"
        gen_cfg = {
            "thinkingConfig": {"thinkingLevel": level},
            "responseMimeType": "application/json",
            "maxOutputTokens": max(1, int(max_output_tokens)),
        }

    payload: dict[str, Any] = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    return payload


def build_openai_chat_multiframe_content(
    frames: Sequence[TemporalFrameSpec | Any],
    user_prompt: str,
    *,
    now_image_bytes: bytes | None = None,
    now_image_mime: str = "image/jpeg",
) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions ``content`` blocks for chronological ``[T-2, T-1, NOW]``."""
    specs = _normalize_frames(frames)
    content: list[dict[str, Any]] = []
    last_idx = len(specs) - 1
    for idx, spec in enumerate(specs):
        offset = last_idx - idx
        content.append({"type": "text", "text": _frame_header(spec, offset_from_now=offset)})
        if offset == 0:
            if now_image_bytes is not None:
                encoded, mime = now_image_bytes, now_image_mime
            else:
                encoded = _downscale_if_larger(
                    spec.jpeg_bytes,
                    max_width=OPENAI_NOW_MAX_WIDTH,
                    max_height=OPENAI_NOW_MAX_HEIGHT,
                    quality=NOW_JPEG_QUALITY,
                )
                mime = "image/jpeg"
            detail = "high"
        else:
            encoded = downscale_jpeg_bytes(
                spec.jpeg_bytes,
                max_width=OPENAI_HISTORICAL_MAX_WIDTH,
                max_height=OPENAI_HISTORICAL_MAX_HEIGHT,
                quality=HISTORICAL_JPEG_QUALITY,
            )
            mime, detail = "image/jpeg", "low"
        b64 = base64.b64encode(encoded).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": detail}})
    content.append({"type": "text", "text": user_prompt})
    return content


def build_codex_multiframe_history_items(frames: Sequence[TemporalFrameSpec | Any]) -> list[dict[str, Any]]:
    """Build downscaled ``[T-2, T-1]`` Codex app-server input items plus a NOW header."""
    specs = _normalize_frames(frames)
    if len(specs) <= 1:
        return []
    items: list[dict[str, Any]] = []
    last_idx = len(specs) - 1
    for idx, spec in enumerate(specs[:-1]):
        offset = last_idx - idx
        items.append({"type": "text", "text": _frame_header(spec, offset_from_now=offset), "text_elements": []})
        encoded = downscale_jpeg_bytes(
            spec.jpeg_bytes,
            max_width=OPENAI_HISTORICAL_MAX_WIDTH,
            max_height=OPENAI_HISTORICAL_MAX_HEIGHT,
            quality=HISTORICAL_JPEG_QUALITY,
        )
        b64 = base64.b64encode(encoded).decode("ascii")
        items.append({"type": "image", "url": f"data:image/jpeg;base64,{b64}"})
    items.append(
        {"type": "text", "text": "[CURRENT SCREEN NOW | 0.0s | CLICKABLE TARGETS ON THIS FRAME ONLY]", "text_elements": []}
    )
    return items


__all__ = [
    "DEFAULT_TEMPORAL_GEMINI_MODEL", "HISTORICAL_FALLBACK_MAX_EDGE", "HISTORICAL_JPEG_QUALITY",
    "MAX_TEMPORAL_FRAMES", "NOW_JPEG_QUALITY", "OPENAI_HISTORICAL_MAX_HEIGHT",
    "OPENAI_HISTORICAL_MAX_WIDTH", "OPENAI_NOW_MAX_HEIGHT", "OPENAI_NOW_MAX_WIDTH",
    "TEMPORAL_CUE_PATTERNS", "TemporalFrameSpec", "build_codex_multiframe_history_items",
    "build_multiframe_request", "build_openai_chat_multiframe_content",
    "downscale_jpeg_bytes", "match_temporal_cue", "needs_temporal_frames",
]
