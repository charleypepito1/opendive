"""Circle-to-Ask: crop a user-circled screen region and emit a floating callout explanation.

Honors OpenDive's hard Blindfold privacy rule first (zero screenshot, zero LLM on sensitive
password managers, banking tabs, or private windows), crops the circled region with context
padding and an in-memory amber highlight ring, queries ``ScreenQaEngine``, and emits both an
``OverlayHighlightEvent`` callout positioned beside the circled element and a ``QaAnswerEvent``.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

from PIL import Image, ImageDraw

from opendive_mcp.qa_steer import ScreenQaEngine, check_qa_blindfold
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import SafetyConfig

_CONTEXT_PAD_PX = 72
_CALLOUT_MAX_CHARS = 180
_CALLOUT_TTL_MS = 10000


def crop_circled_region(
    screenshot_png: bytes,
    bounds: ev.ScreenRect,
    *,
    screen_size: tuple[float, float] | None = None,
    pad_px: int = _CONTEXT_PAD_PX,
) -> bytes:
    """Crop ``bounds`` with context padding and draw an amber ring around the circled target."""
    img = Image.open(io.BytesIO(screenshot_png)).convert("RGB")
    img_w, img_h = img.size
    if screen_size is not None and screen_size[0] > 0 and screen_size[1] > 0:
        sx = img_w / float(screen_size[0])
        sy = img_h / float(screen_size[1])
    else:
        sx = sy = 1.0

    bx0 = max(0, round(bounds.x * sx))
    by0 = max(0, round(bounds.y * sy))
    bx1 = min(img_w, max(bx0 + 4, round((bounds.x + bounds.width) * sx)))
    by1 = min(img_h, max(by0 + 4, round((bounds.y + bounds.height) * sy)))

    cx0 = max(0, bx0 - pad_px)
    cy0 = max(0, by0 - pad_px)
    cx1 = min(img_w, bx1 + pad_px)
    cy1 = min(img_h, by1 + pad_px)

    cropped = img.crop((cx0, cy0, cx1, cy1)).copy()
    draw = ImageDraw.Draw(cropped)
    ring_box = (bx0 - cx0, by0 - cy0, bx1 - cx0, by1 - cy0)
    draw.ellipse(ring_box, outline=(255, 177, 52), width=3)

    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def _truncate_callout(text: str) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= _CALLOUT_MAX_CHARS:
        return clean
    return clean[: _CALLOUT_MAX_CHARS - 3].rstrip() + "..."


async def handle_circle_ask(
    event: ev.CircleAskEvent,
    *,
    probe: ContextProbe,
    safety_cfg: SafetyConfig | None = None,
    capture_screen_png: Callable[[], bytes | None] | None = None,
    qa_engine: ScreenQaEngine | None = None,
    screen_size: tuple[float, float] | None = None,
    emit: Callable[[ev.ServerEvent], Any] | None = None,
) -> ev.QaAnswerEvent:
    """Handle a Circle-to-Ask query safely, emitting a floating callout right beside ``event.bounds``."""
    cfg = safety_cfg or SafetyConfig()
    bf = check_qa_blindfold(probe, cfg)
    if bf.blocked:
        target_desc = probe.active_app or probe.active_window_title or "this window"
        blocked_ans = ev.QaAnswerEvent(
            query=event.question,
            answer=f"Circle-to-Ask is blocked by the privacy blindfold while {target_desc} is active.",
            source="general",
            speaking_tts=False,
            citations=[],
        )
        if emit is not None:
            emit(blocked_ans)
        return blocked_ans

    question = (event.question or "What does this do?").strip() or "What does this do?"
    prompt = (
        f"{question}\n"
        "[CIRCLE-TO-ASK: Focus ONLY on the UI button/icon highlighted by the amber circle in this crop. "
        "Explain what it does in 1-2 short, direct sentences.]"
    )

    engine = qa_engine
    if engine is not None and capture_screen_png is not None:
        def _circled_capture(_probe: ContextProbe) -> bytes:
            raw = capture_screen_png()
            if not raw:
                return b""
            return crop_circled_region(raw, event.bounds, screen_size=screen_size)

        scoped_engine = ScreenQaEngine(
            safety_cfg=engine.safety_cfg,
            blindfold_cfg=engine.blindfold_cfg,
            ax_provider=engine.ax_provider,
            dom_provider=engine.dom_provider,
            capture_provider=_circled_capture,
            text_llm=engine.text_llm,
            vision_llm=engine.vision_llm,
            system_prompt=engine.system_prompt,
        )
        ans = await scoped_engine.answer(prompt, probe, prefer_vision=True)
    elif engine is not None:
        ans = await engine.answer(prompt, probe, prefer_vision=True)
    else:
        ans = ev.QaAnswerEvent(
            query=question,
            answer="Configure a vision model in Setup to inspect circled UI elements.",
            source="general",
            speaking_tts=False,
            citations=[],
        )

    final_ans = ev.QaAnswerEvent(
        query=question,
        answer=ans.answer,
        source=ans.source,
        speaking_tts=ans.speaking_tts,
        citations=list(ans.citations),
    )
    if emit is not None:
        emit(
            ev.OverlayHighlightEvent(
                target_id="circle-ask-callout",
                bounds=event.bounds,
                label=_truncate_callout(final_ans.answer),
                style="ring",
                ttl_ms=_CALLOUT_TTL_MS,
            )
        )
        emit(final_ans)
    return final_ans


__all__ = [
    "crop_circled_region",
    "handle_circle_ask",
]
