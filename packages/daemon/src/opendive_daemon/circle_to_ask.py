"""Circle-to-Ask: crop a user-circled screen region and emit a floating callout explanation.

Honors OpenDive's hard Blindfold privacy rule first (zero screenshot, zero LLM on sensitive
password managers, banking tabs, or private windows), crops the circled region with context
padding and an in-memory amber highlight ring, queries ``ScreenQaEngine``, and emits both an
``OverlayHighlightEvent`` callout positioned beside the circled element and a ``QaAnswerEvent``.
"""

from __future__ import annotations

import asyncio
import io
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw

from opendive_mcp.qa_steer import ScreenQaEngine, check_qa_blindfold
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig

_CONTEXT_PAD_PX = 72
_CALLOUT_MAX_CHARS = 360
_CALLOUT_TTL_MS = 14000
_DEFAULT_CIRCLE_QUESTION = "What does this do?"
_TEXT_REGION_MIN_DIM_PX = 140
_CANCEL_PHRASES = frozenset({"cancel", "never mind", "nevermind", "stop", "close", "dismiss", "abort"})
_PENDING_TTL_S = 60.0


@dataclass(slots=True)
class PendingCircleSelection:
    """Active user-circled selection waiting for a spoken question."""

    bounds: ev.ScreenRect
    probe: ContextProbe
    created_monotonic: float


class CircleListenCoordinator:
    """Bind voice listening to a circled selection so speech answers the circle, not full desktop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: PendingCircleSelection | None = None

    def start_listen(self, bounds: ev.ScreenRect, probe: ContextProbe) -> None:
        with self._lock:
            self._pending = PendingCircleSelection(bounds=bounds, probe=probe, created_monotonic=time.monotonic())

    def clear(self) -> bool:
        with self._lock:
            had, self._pending = self._pending is not None, None
            return had

    def is_listening(self) -> bool:
        with self._lock:
            if self._pending is None:
                return False
            if (time.monotonic() - self._pending.created_monotonic) > _PENDING_TTL_S:
                self._pending = None
                return False
            return True

    def consume_for_utterance(self, transcript: str) -> tuple[PendingCircleSelection | None, bool]:
        """Atomically consume pending selection; returns ``(selection, is_cancel_phrase)``."""
        with self._lock:
            pending = self._pending
            self._pending = None
        if pending is None or (time.monotonic() - pending.created_monotonic) > _PENDING_TTL_S:
            return None, False
        norm = " ".join((transcript or "").strip().lower().split()).rstrip(".!?")
        return pending, (norm in _CANCEL_PHRASES)


def _is_default_circle_question(question: str) -> bool:
    norm = " ".join((question or "").strip().lower().split()).rstrip("?.!")
    return norm in {"", "what does this do", "what is this", "explain this"}


def _build_circle_prompts(question: str) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)`` supporting buttons, icons, and selected text/policies."""
    clean_q = (question or _DEFAULT_CIRCLE_QUESTION).strip() or _DEFAULT_CIRCLE_QUESTION
    if _is_default_circle_question(clean_q):
        system_prompt = (
            "Inspect the amber-highlighted region of the screenshot (which may be a UI button, icon, "
            "text passage, table, or image). Read any visible text carefully and explain what it is or "
            "does in 1-2 short, direct sentences."
        )
        user_prompt = (
            f"{clean_q}\n"
            "[CIRCLE-TO-ASK: Focus on the UI control, text passage, or content framed in amber in this crop. "
            "Read any visible text or numbers carefully and answer directly in 1-2 short sentences.]"
        )
        return system_prompt, user_prompt
    system_prompt = (
        "Answer the user's specific question about the amber-highlighted region of their screen "
        "(selected text, policy, table, chart, or UI). Read exact numbers, dimensions, units, and "
        "conditions from the visible text, perform any comparison or arithmetic carefully, and state "
        "the direct yes/no verdict and exact difference or reason in 1-2 concise plain-text sentences (no markdown)."
    )
    user_prompt = (
        f"{clean_q}\n"
        "[CIRCLE-TO-ASK: Read the exact text, numbers, dimensions, and rules inside the amber-framed "
        "region (using nearby context if needed). Check each condition carefully, compute any numeric "
        "difference, and give a direct verdict in 1-2 short sentences.]"
    )
    return system_prompt, user_prompt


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
    # Use a rounded frame for larger text/document selections so corner words are never crossed out.
    if max(bx1 - bx0, by1 - by0) > _TEXT_REGION_MIN_DIM_PX:
        draw.rounded_rectangle(ring_box, radius=10, outline=(224, 163, 59), width=3)
    else:
        draw.ellipse(ring_box, outline=(224, 163, 59), width=3)

    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def _truncate_callout(text: str) -> str:
    clean = " ".join((text or "").split())
    clean = re.sub(r"\*\*(.+?)\*\*", r"\1", clean)
    clean = re.sub(r"`([^`]+)`", r"\1", clean)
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
    if cfg.scoped_app:
        from opendive_router.safety_gate import check_scoped_app

        scope_ok, scope_reason = check_scoped_app(probe, cfg)
        if not scope_ok:
            scoped_ans = ev.QaAnswerEvent(
                query=event.question,
                answer=f"Circle-to-Ask is scoped to {cfg.scoped_app} ({scope_reason}).",
                source="general",
                speaking_tts=False,
                citations=[],
            )
            if emit is not None:
                emit(scoped_ans)
            return scoped_ans

    question = (event.question or _DEFAULT_CIRCLE_QUESTION).strip() or _DEFAULT_CIRCLE_QUESTION
    system_prompt, prompt = _build_circle_prompts(question)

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
                        system_prompt=system_prompt,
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
                system_prompt=system_prompt,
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


def _resolve_circle_probe(adapter: Any | None, question: str, fallback: ContextProbe | None = None) -> ContextProbe:
    """Poll the live foreground window, restoring non-HUD focus if OpenDive's overlay is frontmost."""
    if adapter is not None:
        try:
            win = adapter.get_active_window()
            if "opendive" in (getattr(win, "app_name", "") or "").lower():
                from opendive_os.native_actions import restore_non_hud_focus

                preferred = fallback.active_app if fallback is not None else ""
                if restore_non_hud_focus(preferred_app=preferred or None):
                    win = adapter.get_active_window()
            return ContextProbe(
                utterance=question,
                active_app=getattr(win, "app_name", "") or "",
                active_window_title=getattr(win, "window_title", "") or "",
                active_url=getattr(win, "url", None),
            )
        except Exception:
            pass
    if fallback is not None:
        return ContextProbe(
            utterance=question,
            active_app=fallback.active_app,
            active_window_title=fallback.active_window_title,
            active_url=fallback.active_url,
        )
    return ContextProbe(utterance=question)


def run_circle_ask_from_voice(
    loop: asyncio.AbstractEventLoop,
    selection: PendingCircleSelection,
    question: str,
    *,
    config: OpenDiveConfig | None = None,
    qa_engine: ScreenQaEngine | None = None,
    win_native_rpc: Any | None = None,
    adapter: Any | None = None,
    screen_size: tuple[float, float] | None = None,
    emit: Callable[[ev.ServerEvent], Any] | None = None,
    capture_delay_s: float = 0.06,
) -> None:
    """Schedule ``handle_circle_ask`` for a spoken question after giving the overlay a beat to hide."""
    clean_q = (question or _DEFAULT_CIRCLE_QUESTION).strip() or _DEFAULT_CIRCLE_QUESTION
    event = ev.CircleAskEvent(bounds=selection.bounds, question=clean_q, mode="submit")

    async def _run() -> None:
        if emit is not None:
            emit(ev.OverlayClearEvent(target_id="circle-ask-selection"))
            emit(ev.StatusUpdateEvent(phase="thinking", detail="Inspecting selection..."))
        if capture_delay_s > 0:
            await asyncio.sleep(capture_delay_s)
        live_probe = _resolve_circle_probe(adapter, clean_q, fallback=selection.probe)
        await handle_circle_ask(
            event,
            probe=live_probe,
            config=config,
            safety_cfg=config.safety if config is not None else None,
            qa_engine=qa_engine,
            win_native_rpc=win_native_rpc,
            screen_size=screen_size,
            emit=emit,
        )

    asyncio.run_coroutine_threadsafe(_run(), loop)


async def handle_circle_ask_client_event(
    event: ev.CircleAskEvent,
    *,
    coordinator: CircleListenCoordinator,
    daemon: Any,
    audio_runner: Any | None,
    config: OpenDiveConfig,
    win_native_rpc: Any | None,
    screen_size: tuple[float, float] | None,
    emit: Callable[[ev.ServerEvent], Any],
    broadcast_runtime_settings: Callable[[], Any],
) -> None:
    """Dispatch Circle-to-Ask ``listen``, ``cancel``, or ``submit`` client events."""
    probe = _resolve_circle_probe(getattr(daemon, "adapter", None), event.question)
    if event.mode == "listen":
        coordinator.start_listen(event.bounds, probe)
        if audio_runner is not None:
            if daemon.fsm.state == ev.DaemonState.IDLE:
                await asyncio.to_thread(audio_runner.handle_voice_trigger, "arm")
            elif daemon.fsm.state == ev.DaemonState.ARMED and hasattr(audio_runner, "reset_arm_timer"):
                await asyncio.to_thread(audio_runner.reset_arm_timer)
            broadcast_runtime_settings()
        return

    had_listen = coordinator.clear()
    if had_listen and audio_runner is not None and daemon.fsm.state == ev.DaemonState.ARMED:
        await asyncio.to_thread(audio_runner.handle_voice_trigger, "cancel")
        broadcast_runtime_settings()
    if event.mode == "cancel":
        return

    emit(ev.StatusUpdateEvent(phase="thinking", detail="Inspecting selection..."))
    qa_engine = getattr(daemon.agent_loop, "_qa_engine", None) if getattr(daemon, "agent_loop", None) is not None else None
    await handle_circle_ask(
        event,
        probe=probe,
        config=config,
        safety_cfg=config.safety,
        qa_engine=qa_engine,
        win_native_rpc=win_native_rpc,
        screen_size=screen_size,
        emit=emit,
    )


def build_circle_voice_interceptor(
    *,
    coordinator: CircleListenCoordinator,
    loop: asyncio.AbstractEventLoop,
    daemon: Any,
    config: OpenDiveConfig,
    win_native_rpc: Any | None,
    screen_size_fn: Callable[[], tuple[float, float] | None],
    emit: Callable[[ev.ServerEvent], Any],
) -> Callable[[Any], bool]:
    """Return an ``AudioPipelineRunner.utterance_interceptor`` routing speech to active circle selection."""

    def _intercept(utt: Any) -> bool:
        sel, is_cancel = coordinator.consume_for_utterance(getattr(utt, "text", ""))
        if sel is None:
            return False
        if daemon.fsm.state == ev.DaemonState.ARMED:
            daemon.on_abort("circle_ask_voice")
        if is_cancel:
            emit(ev.OverlayClearEvent(target_id="circle-ask-selection"))
            return True
        qa_engine = getattr(daemon.agent_loop, "_qa_engine", None) if getattr(daemon, "agent_loop", None) is not None else None
        run_circle_ask_from_voice(
            loop,
            sel,
            getattr(utt, "text", ""),
            config=config,
            qa_engine=qa_engine,
            win_native_rpc=win_native_rpc,
            adapter=getattr(daemon, "adapter", None),
            screen_size=screen_size_fn(),
            emit=emit,
        )
        return True

    return _intercept


__all__ = [
    "CircleListenCoordinator",
    "PendingCircleSelection",
    "build_circle_voice_interceptor",
    "crop_circled_region",
    "handle_circle_ask",
    "handle_circle_ask_client_event",
    "run_circle_ask_from_voice",
]
