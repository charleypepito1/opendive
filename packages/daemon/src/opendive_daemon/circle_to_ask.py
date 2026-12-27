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
from opendive_protocol.config import OpenDiveConfig, SafetyConfig

_CONTEXT_PAD_PX = 72
_CALLOUT_MAX_CHARS = 240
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
    config: OpenDiveConfig | None = None,
    safety_cfg: SafetyConfig | None = None,
    capture_screen_png: Callable[[], bytes | None] | None = None,
    qa_engine: ScreenQaEngine | None = None,
    win_native_rpc: Any | None = None,
    screen_size: tuple[float, float] | None = None,
    emit: Callable[[ev.ServerEvent], Any] | None = None,
) -> ev.QaAnswerEvent:
    """Handle a Circle-to-Ask query safely, emitting a floating callout right beside ``event.bounds``."""
    cfg = safety_cfg or (config.safety if config is not None else SafetyConfig())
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

    def _capture_full_png() -> bytes:
        raw = capture_screen_png() if capture_screen_png is not None else None
        if raw:
            return raw
        from opendive_daemon.agent_backends import capture_active_window_ram
        from opendive_daemon.speculative_capture import capture_via_win_rpc

        cap = (capture_via_win_rpc(win_native_rpc, config) if (win_native_rpc is not None and config is not None) else None) or capture_active_window_ram(None)
        buf = io.BytesIO()
        cap.image.save(buf, format="PNG")
        return buf.getvalue()

    engine = qa_engine
    has_engine_vision = engine is not None and engine.vision_llm is not None
    try:
        if not has_engine_vision and config is not None:
            from opendive_daemon.agent_backends import (
                _resolve_vlm_for_config,
                call_text_or_vision_qa,
            )

            vlm = _resolve_vlm_for_config(config)
            if vlm is not None:
                _, model, url, key, wire = vlm

                async def _live_vision(q: str, png_bytes: bytes) -> str:
                    return await call_text_or_vision_qa(
                        system_prompt="Explain the UI button highlighted by the amber circle in 1-2 short, direct sentences.",
                        user_prompt=q,
                        url=url,
                        model=model,
                        api_key=key,
                        wire_format=wire,
                        png_bytes=png_bytes,
                        media_resolution="high",
                    )

                def _live_capture(_p: ContextProbe) -> bytes:
                    return crop_circled_region(_capture_full_png(), event.bounds, screen_size=screen_size)

                engine = ScreenQaEngine(safety_cfg=cfg, capture_provider=_live_capture, vision_llm=_live_vision)
                ans = await engine.answer(prompt, probe, prefer_vision=True)
            else:
                ans = ev.QaAnswerEvent(
                    query=question,
                    answer="Configure a vision model in Setup to inspect circled UI elements.",
                    source="general",
                    speaking_tts=False,
                    citations=[],
                )
        elif has_engine_vision and engine is not None:
            def _circled_capture(_probe: ContextProbe) -> bytes:
                return crop_circled_region(_capture_full_png(), event.bounds, screen_size=screen_size)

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
        else:
            ans = ev.QaAnswerEvent(
                query=question,
                answer="Configure a vision model in Setup to inspect circled UI elements.",
                source="general",
                speaking_tts=False,
                citations=[],
            )
    except Exception as exc:
        from opendive_router.structured_router import scrub_secrets

        ans = ev.QaAnswerEvent(
            query=question,
            answer=scrub_secrets(f"Circle-to-Ask failed: {exc}"),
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
