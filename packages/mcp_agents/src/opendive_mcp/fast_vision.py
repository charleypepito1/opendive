"""Sub-second Gemini native vision payloads, JPEG Q72-75 encoding, pooled HTTP/2 client, and Set-of-Mark."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from PIL import Image, ImageDraw

from opendive_mcp.temporal_vision import build_multiframe_request
from opendive_mcp.vision_tier3 import LetterboxTransform, map_logical_point_to_normalized
from opendive_protocol.events import ScreenPoint, ScreenRect
from opendive_router.structured_router import scrub_secrets

DEFAULT_GEMINI_FAST_MODEL = "gemini-2.5-flash-lite"
DEFAULT_GEMINI_ESCALATION_MODEL = "gemini-3-flash"
DEFAULT_GEMINI_HELIUM_MODEL = "gemini-helium"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

FAST_VISION_FULL_MAX_EDGE = 1024
FAST_VISION_DIALOG_MAX_EDGE = 768
FAST_VISION_JPEG_QUALITY_MIN = 72
FAST_VISION_JPEG_QUALITY_MAX = 75
FAST_VISION_DEFAULT_JPEG_QUALITY = 74

# Zero-blue tactile industrial Set-of-Mark palette.
SOM_BORDER_AMBER_RGB: tuple[int, int, int] = (224, 163, 59)  # #e0a33b
SOM_PILL_OBSIDIAN_RGB: tuple[int, int, int] = (12, 12, 12)  # #0c0c0c
SOM_TEXT_BONE_RGB: tuple[int, int, int] = (232, 230, 227)  # #e8e6e3

_MEDIA_RES_MAP: dict[str, str] = {
    "low": "MEDIA_RESOLUTION_LOW",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH",
}


@dataclass(frozen=True, slots=True)
class SomMarker:
    """Single numbered Set-of-Mark overlay marker mapped into [0, 1000] canvas space."""

    id: int
    label: str
    norm_x: float
    norm_y: float
    norm_box: tuple[float, float, float, float]
    ref: str = ""


def gemini_native_url(model: str, *, base_url: str = GEMINI_NATIVE_BASE_URL) -> str:
    """Build the native Gemini ``:generateContent`` endpoint URL for ``model``."""
    return f"{base_url.rstrip('/')}/{model.strip()}:generateContent"


def validate_gemini_thinking_config(gen_cfg: Mapping[str, Any]) -> None:
    """Enforce mutual exclusion between Gemini 2.5 ``thinkingBudget`` and Gemini 3 ``thinkingLevel``."""
    thinking = gen_cfg.get("thinkingConfig")
    if isinstance(thinking, Mapping) and "thinkingBudget" in thinking and "thinkingLevel" in thinking:
        raise ValueError(
            "Gemini generationConfig.thinkingConfig cannot specify both thinkingBudget and thinkingLevel"
        )


_GEMINI_NEXT_GEN_TOKENS: tuple[str, ...] = ("gemini-3", "gemini-4", "helium", "hydrogen", "carbon", "neon")


def is_gemini_next_gen_model(model: str) -> bool:
    """Return True for Gemini 3+/4/Helium thinking-level models (non-2.5)."""
    low = model.strip().lower()
    if any(legacy in low for legacy in ("2.5", "2.0", "1.5")):
        return False
    return any(tok in low for tok in _GEMINI_NEXT_GEN_TOKENS)


def build_gemini_vision_payload(
    model: str, system_prompt: str, user_prompt: str, image_bytes: bytes | None,
    *, image_mime: str = "image/jpeg", max_output_tokens: int = 160,
    media_resolution: str = "medium", compact_dialog: bool = False,
    json_mode: bool = False,
) -> dict[str, Any]:
    """Construct a native Gemini ``generateContent`` payload (multimodal or zero-image text-only turn)."""
    has_image = bool(image_bytes)
    gen_cfg: dict[str, Any] = {"maxOutputTokens": max(1, int(max_output_tokens))}
    low = model.strip().lower()
    if "2.5" in low:
        gen_cfg["temperature"] = 0.0
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
    elif is_gemini_next_gen_model(model):
        gen_cfg["maxOutputTokens"] = max(1024, int(max_output_tokens))
        # Gemini 3.6/3.7/3.8 reject 'minimal' with HTTP 400; gemini-helium is both faster (~2.1s) and smarter on 'low'.
        level = "low" if any(tok in low for tok in ("helium", "gemini-3.6", "gemini-3.7", "gemini-3.8")) else "minimal"
        gen_cfg["thinkingConfig"] = {"thinkingLevel": level}
        if has_image:
            res_key = "low" if compact_dialog else media_resolution.strip().lower()
            gen_cfg["mediaResolution"] = _MEDIA_RES_MAP.get(res_key, "MEDIA_RESOLUTION_MEDIUM")
    else:
        gen_cfg["temperature"] = 0.0
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    validate_gemini_thinking_config(gen_cfg)
    parts: list[dict[str, Any]] = []
    if has_image and image_bytes is not None:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        parts.append({"inlineData": {"mimeType": image_mime, "data": b64}})
    parts.append({"text": user_prompt})
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    return payload


def gemini_finish_reason(body: Mapping[str, Any]) -> str:
    """Extract the first candidate finishReason from a native Gemini response (for diagnostics)."""
    candidates = body.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping):
        return str(candidates[0].get("finishReason") or "UNKNOWN")
    return "NO_CANDIDATES"


def parse_gemini_native_text(body: Mapping[str, Any], *, strip: bool = True) -> str:
    """Extract concatenated non-thought candidate text parts from a native Gemini response."""
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], Mapping):
        return ""
    content = candidates[0].get("content")
    parts = content.get("parts") if isinstance(content, Mapping) else None
    if not isinstance(parts, list):
        return ""
    joined = "".join(
        part["text"]
        for part in parts
        if isinstance(part, Mapping) and not part.get("thought") and isinstance(part.get("text"), str)
    )
    return joined.strip() if strip else joined


def create_pooled_async_client(
    *, timeout_s: float, transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create a keep-alive pooled ``httpx.AsyncClient`` enabling HTTP/2 when ``h2`` is installed."""
    if transport is not None:
        return httpx.AsyncClient(timeout=timeout_s, transport=transport)
    has_h2 = importlib.util.find_spec("h2") is not None
    # Keep expiry under upstream idle close (~30-55s) so pooled HTTP/2 sockets never silently wedge.
    limits = httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=18.0)
    timeout = httpx.Timeout(connect=4.0, read=float(timeout_s), write=8.0, pool=4.0)
    return httpx.AsyncClient(timeout=timeout, http2=has_h2, limits=limits)


def encode_fast_vision_jpeg(
    image: Image.Image, *, compact_dialog: bool = False, quality: int = FAST_VISION_DEFAULT_JPEG_QUALITY,
) -> bytes:
    """Encode an image as fast-vision JPEG (1024px full window / 768px dialog, Q72-75)."""
    rgb = image.convert("RGB")
    max_edge = FAST_VISION_DIALOG_MAX_EDGE if compact_dialog else FAST_VISION_FULL_MAX_EDGE
    w, h = rgb.size
    if (longest := max(w, h)) > max_edge:
        scale = max_edge / float(longest)
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    clamped_q = max(FAST_VISION_JPEG_QUALITY_MIN, min(FAST_VISION_JPEG_QUALITY_MAX, int(quality)))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=clamped_q, optimize=True)
    return buf.getvalue()


def _extract_rect(el: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    raw = el.get("rect") or el.get("bounds") or el.get("bbox")
    if isinstance(raw, ScreenRect):
        return (float(raw.x), float(raw.y), float(raw.width), float(raw.height))
    if isinstance(raw, Mapping):
        if "width" in raw and "height" in raw:
            return (float(raw.get("x", 0.0)), float(raw.get("y", 0.0)), float(raw["width"]), float(raw["height"]))
        if "w" in raw and "h" in raw:
            return (float(raw.get("x", 0.0)), float(raw.get("y", 0.0)), float(raw["w"]), float(raw["h"]))
        if all(k in raw for k in ("left", "top", "right", "bottom")):
            left, top = float(raw["left"]), float(raw["top"])
            return (left, top, float(raw["right"]) - left, float(raw["bottom"]) - top)
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    if all(k in el for k in ("x", "y", "width", "height")):
        return (float(el["x"]), float(el["y"]), float(el["width"]), float(el["height"]))
    return None


def _element_label(el: Mapping[str, Any]) -> str:
    for key in ("label", "name", "text", "title", "aria_label", "ariaLabel"):
        if isinstance((val := el.get(key)), str) and val.strip():
            return " ".join(val.strip().split())
    return ""


def render_som_overlay(
    image: Image.Image, elements: Sequence[Mapping[str, Any]],
    *, transform: LetterboxTransform | None = None, max_markers: int = 40,
) -> tuple[Image.Image, dict[int, SomMarker]]:
    """Draw zero-blue amber/obsidian/bone Set-of-Mark tags onto a copy of ``image``."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    img_w, img_h = out.size
    markers: dict[int, SomMarker] = {}
    limit, next_id = max(0, int(max_markers)), 1
    fw, fh = float(max(1, img_w)), float(max(1, img_h))

    for el in elements:
        if next_id > limit:
            break
        if (rect := _extract_rect(el)) is None or rect[2] <= 0.0 or rect[3] <= 0.0:
            continue
        rx, ry, rw, rh = rect
        if transform is not None:
            nx0, ny0 = map_logical_point_to_normalized(ScreenPoint(x=rx, y=ry), transform)
            nx1, ny1 = map_logical_point_to_normalized(ScreenPoint(x=rx + rw, y=ry + rh), transform)
            cx, cy = map_logical_point_to_normalized(ScreenPoint(x=rx + rw / 2.0, y=ry + rh / 2.0), transform)
        else:
            nx0, ny0 = min(max((rx / fw) * 1000.0, 0.0), 1000.0), min(max((ry / fh) * 1000.0, 0.0), 1000.0)
            nx1, ny1 = min(max(((rx + rw) / fw) * 1000.0, 0.0), 1000.0), min(max(((ry + rh) / fh) * 1000.0, 0.0), 1000.0)
            cx, cy = min(max(((rx + rw / 2.0) / fw) * 1000.0, 0.0), 1000.0), min(max(((ry + rh / 2.0) / fh) * 1000.0, 0.0), 1000.0)

        x0, x1, y0, y1 = min(nx0, nx1), max(nx0, nx1), min(ny0, ny1), max(ny0, ny1)
        px0 = min(img_w - 1, max(0, round((x0 / 1000.0) * img_w)))
        py0 = min(img_h - 1, max(0, round((y0 / 1000.0) * img_h)))
        px1 = min(img_w - 1, max(px0 + 1, round((x1 / 1000.0) * img_w)))
        py1 = min(img_h - 1, max(py0 + 1, round((y1 / 1000.0) * img_h)))
        draw.rectangle((px0, py0, px1, py1), outline=SOM_BORDER_AMBER_RGB, width=1)

        tag = str(next_id)
        pill_w, pill_h = max(14, 7 * len(tag) + 6), 14
        bx0 = min(max(0, px0), max(0, img_w - pill_w - 1))
        by0 = min(max(0, py0), max(0, img_h - pill_h - 1))
        draw.rectangle(
            (bx0, by0, min(img_w - 1, bx0 + pill_w), min(img_h - 1, by0 + pill_h)),
            fill=SOM_PILL_OBSIDIAN_RGB, outline=SOM_BORDER_AMBER_RGB, width=1,
        )
        draw.text((bx0 + 3, by0 + 2), tag, fill=SOM_TEXT_BONE_RGB)
        markers[next_id] = SomMarker(
            id=next_id, label=_element_label(el) or f"element-{next_id}",
            norm_x=round(cx, 3), norm_y=round(cy, 3),
            norm_box=(round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)),
            ref=str(el.get("ref") or ""),
        )
        next_id += 1
    return (out, markers)


def parse_hybrid_som_point(
    raw_text: str, markers: Mapping[int, SomMarker] | None = None,
) -> tuple[float, float, str, int | None]:
    """Parse compact ``{"m": 14}``, ``{"xy": [x, y]}``, ``{"x": .., "y": ..}``, or ``x, y``."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start and isinstance((data := json.loads(cleaned[start : end + 1])), dict):
        if "m" in data or "marker" in data:
            mid = int(data["m"] if "m" in data else data["marker"])
            if markers is None or mid not in markers:
                raise ValueError(f"Unknown SoM marker id: {mid}")
            mk = markers[mid]
            return (mk.norm_x, mk.norm_y, mk.label, mid)
        if "xy" in data and isinstance(data["xy"], (list, tuple)) and len(data["xy"]) >= 2:
            return (float(data["xy"][0]), float(data["xy"][1]), str(data.get("label") or data.get("l") or "target"), None)
        if "x" in data and "y" in data:
            return (float(data["x"]), float(data["y"]), str(data.get("label") or "target"), None)
    if (pair := re.search(r"(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)", cleaned)) is not None:
        return (float(pair.group(1)), float(pair.group(2)), "target", None)
    raise ValueError(f"Could not parse SoM or [0,1000] coordinates from VLM output: {raw_text[:120]}")


def _mark_id_and_center(mark: Any) -> tuple[int, tuple[float, float]] | None:
    if isinstance(mark, Mapping):
        raw_id = mark.get("mark_id", mark.get("id"))
        if raw_id is None or isinstance(raw_id, bool):
            return None
        if isinstance((c := mark.get("center_xy")), (list, tuple)) and len(c) >= 2:
            return (int(raw_id), (float(c[0]), float(c[1])))
        if all(k in mark for k in ("x1", "y1", "x2", "y2")):
            return (int(raw_id), ((float(mark["x1"]) + float(mark["x2"])) * 0.5, (float(mark["y1"]) + float(mark["y2"])) * 0.5))
        if "norm_x" in mark and "norm_y" in mark:
            return (int(raw_id), (float(mark["norm_x"]), float(mark["norm_y"])))
        return None
    raw_id = getattr(mark, "mark_id", getattr(mark, "id", None))
    if raw_id is None or isinstance(raw_id, bool):
        return None
    if (c := getattr(mark, "center_xy", None)) is not None and len(c) >= 2:
        return (int(raw_id), (float(c[0]), float(c[1])))
    if all(hasattr(mark, k) for k in ("x1", "y1", "x2", "y2")):
        return (int(raw_id), ((float(mark.x1) + float(mark.x2)) * 0.5, (float(mark.y1) + float(mark.y2)) * 0.5))
    if hasattr(mark, "norm_x") and hasattr(mark, "norm_y"):
        return (int(raw_id), (float(mark.norm_x), float(mark.norm_y)))
    return None


def resolve_hybrid_som_action(
    payload: Mapping[str, Any], marks: Sequence[Any],
) -> tuple[float, float] | None:
    """Resolve ``{"m": id}`` against MoG/SoM marks, falling back to ``{"xy": [x, y]}`` or ``x/y``."""
    raw_mid = payload.get("m") if "m" in payload else payload.get("marker")
    if raw_mid is not None and not isinstance(raw_mid, bool):
        try:
            mid = int(str(raw_mid).lstrip("#").strip())
        except (TypeError, ValueError):
            mid = None
        if mid is not None:
            for mark in marks:
                if (parsed := _mark_id_and_center(mark)) is not None and parsed[0] == mid:
                    return parsed[1]
    if isinstance((xy := payload.get("xy")), (list, tuple)) and len(xy) >= 2:
        return (float(xy[0]), float(xy[1]))
    if "x" in payload and "y" in payload:
        return (float(payload["x"]), float(payload["y"]))
    return None


def coerce_som_visual_step(
    item: Mapping[str, Any], markers: Mapping[int, SomMarker] | None = None,
) -> dict[str, Any]:
    """Expand compact ``{"m": 14}`` or ``{"xy": [x, y]}`` into a ``VisualPlanStep`` dict."""
    out = dict(item)
    if "m" in out or "marker" in out:
        mid = int(out.pop("m") if "m" in out else out.pop("marker"))
        if markers is None or mid not in markers:
            raise ValueError(f"Unknown SoM marker id: {mid}")
        mk = markers[mid]
        out.setdefault("action", "click")
        out["x"], out["y"] = mk.norm_x, mk.norm_y
        out.setdefault("label", mk.label)
        out.setdefault("target_ref", mk.ref or str(mid))
    elif "xy" in out and isinstance(out["xy"], (list, tuple)) and len(out["xy"]) >= 2:
        xy = out.pop("xy")
        out.setdefault("action", "click")
        out["x"], out["y"] = float(xy[0]), float(xy[1])
        out.setdefault("label", str(out.pop("l", None) or "target"))
    if "end_xy" in out and isinstance(out["end_xy"], (list, tuple)) and len(out["end_xy"]) >= 2:
        exy = out.pop("end_xy")
        out["end_x"], out["end_y"] = float(exy[0]), float(exy[1])
    return out


def build_multiframe_vision_payload(
    frames: Sequence[Any],
    user_prompt: str,
    *,
    model: str = DEFAULT_GEMINI_FAST_MODEL,
    provider: Literal["gemini", "openai", "codex"] = "gemini",
    system_prompt: str = "",
    max_output_tokens: int = 256,
    high_res_now: bool = False,
    now_som_overlay_fn: Callable[[bytes], bytes] | None = None,
) -> dict[str, Any]:
    """Delegate multi-frame ``[T-2, T-1, NOW]`` vision payloads to ``temporal_vision``."""
    return build_multiframe_request(
        frames, user_prompt, model=model, provider=provider, system_prompt=system_prompt,
        max_output_tokens=max_output_tokens, high_res_now=high_res_now, now_som_overlay_fn=now_som_overlay_fn,
    )


async def call_fast_gemini_vision(
    *, system_prompt: str, user_prompt: str, image_bytes: bytes = b"", api_key: str,
    model: str = DEFAULT_GEMINI_FAST_MODEL, escalation_model: str | None = DEFAULT_GEMINI_ESCALATION_MODEL,
    image_mime: str = "image/jpeg", max_output_tokens: int = 160, media_resolution: str = "medium",
    compact_dialog: bool = False, timeout_s: float = 12.0,
    client: httpx.AsyncClient | None = None, transport: httpx.AsyncBaseTransport | None = None,
    temporal_frames: Sequence[Any] | None = None,
    now_som_overlay_fn: Callable[[bytes], bytes] | None = None,
) -> tuple[str, str]:
    """Call native Gemini fast vision, escalating once to ``gemini-3-flash`` on failure/empty text."""
    headers = {"Content-Type": "application/json", "Accept": "application/json", "x-goog-api-key": api_key}
    models = [model] + ([escalation_model] if escalation_model and escalation_model != model else [])
    owns_client = client is None
    http = client or create_pooled_async_client(timeout_s=timeout_s, transport=transport)
    last_err: Exception | None = None
    try:
        for active_model in models:
            if temporal_frames is not None and len(temporal_frames) >= 2:
                payload = build_multiframe_request(
                    temporal_frames, user_prompt, model=active_model, provider="gemini",
                    system_prompt=system_prompt, max_output_tokens=max_output_tokens,
                    high_res_now=(media_resolution.strip().lower() == "high"),
                    now_som_overlay_fn=now_som_overlay_fn,
                )
            else:
                payload = build_gemini_vision_payload(
                    active_model, system_prompt, user_prompt, image_bytes,
                    image_mime=image_mime, max_output_tokens=max_output_tokens,
                    media_resolution=media_resolution, compact_dialog=compact_dialog,
                )
            try:
                resp = await http.post(gemini_native_url(active_model), json=payload, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(scrub_secrets(f"Gemini HTTP {resp.status_code}: {resp.text[:240]}"))
                if text := parse_gemini_native_text(resp.json()):
                    return (text, active_model)
                last_err = ValueError(f"Empty candidate text from {active_model}")
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                last_err = exc
        raise last_err or RuntimeError("Gemini vision request failed")
    finally:
        if owns_client:
            await http.aclose()


__all__ = [
    "DEFAULT_GEMINI_ESCALATION_MODEL", "DEFAULT_GEMINI_FAST_MODEL", "DEFAULT_GEMINI_HELIUM_MODEL",
    "FAST_VISION_DEFAULT_JPEG_QUALITY",
    "FAST_VISION_DIALOG_MAX_EDGE", "FAST_VISION_FULL_MAX_EDGE", "FAST_VISION_JPEG_QUALITY_MAX",
    "FAST_VISION_JPEG_QUALITY_MIN", "GEMINI_NATIVE_BASE_URL", "SOM_BORDER_AMBER_RGB",
    "SOM_PILL_OBSIDIAN_RGB", "SOM_TEXT_BONE_RGB", "SomMarker", "build_gemini_vision_payload",
    "build_multiframe_vision_payload", "call_fast_gemini_vision", "coerce_som_visual_step",
    "create_pooled_async_client", "encode_fast_vision_jpeg", "gemini_finish_reason", "gemini_native_url",
    "is_gemini_next_gen_model", "parse_gemini_native_text",
    "parse_hybrid_som_point", "render_som_overlay", "resolve_hybrid_som_action",
    "validate_gemini_thinking_config",
]
