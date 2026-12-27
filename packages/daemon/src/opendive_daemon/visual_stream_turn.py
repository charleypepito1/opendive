"""Streaming SSE-to-early-action turn dispatcher with safe fallback to batch POST."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from typing import TYPE_CHECKING, Any

from PIL import Image

from opendive_daemon import visual_batch_runner as _vbr
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.diag_log import log_diag as _default_log_diag
from opendive_daemon.human_tone import format_friendly_error
from opendive_mcp import fast_vision as _fv
from opendive_mcp import vision_tier3 as _vt
from opendive_protocol.events import ExecutionTier, ScreenRect
from opendive_router.structured_router import scrub_secrets

if TYPE_CHECKING:
    from opendive_daemon.visual_executor import VisualActionExecutor


def _ve_log_diag(msg: str) -> None:
    ve = sys.modules.get("opendive_daemon.visual_executor")
    fn = getattr(ve, "log_diag", _default_log_diag) if ve is not None else _default_log_diag
    fn(msg)


def _should_use_sse_stream(ex: VisualActionExecutor) -> bool:
    """Use SSE early-step streaming except on Gemini thinking models where direct POST is faster & atomic."""
    if not ex._supports_stream:
        return False
    ep = getattr(ex.visual_planner, "endpoint", None)
    if ep is not None and getattr(ep, "wire_format", "") == "gemini_native":
        model = str(getattr(ep, "model", "") or "")
        if _fv.is_gemini_next_gen_model(model):
            return False
    return True


async def run_streaming_or_batch_turn(
    ex: VisualActionExecutor,
    st: _vbr.VisualRunState,
    *,
    step_idx: int,
    base_img: Image.Image,
    captured_bounds: ScreenRect,
    transform: _vt.LetterboxTransform,
    frame_bytes: bytes,
    image_mime: str,
    rendered_hist: list[str],
    live_app: str,
    live_tab: tuple[str, str],
    t_frames: list[Any],
    media_res: str | None,
    prefer_escalation: bool,
    state_token: Any,
    t_step: float,
    obs_ms: float,
    obs_mode: str = "full",
    state_delta_text: str = "",
) -> _vbr.BatchTurnOutcome | AgentRunResult:
    """Stream SSE steps directly into early execution when supported; fall back cleanly to batch POST."""
    t_inf0 = time.perf_counter()
    use_text_only = obs_mode == "text_only"
    plan_frame: bytes | None = None if use_text_only else frame_bytes
    if not use_text_only and _should_use_sse_stream(ex):
        queue: asyncio.Queue[Any] = asyncio.Queue()
        stats: dict[str, Any] = {"steps": 0, "ttfa_ms": 0.0, "provider": "", "first_act": ""}

        async def _produce() -> None:
            try:
                stream = ex._plan_step_stream(
                    st.goal, frame_bytes=frame_bytes, history=rendered_hist, active_app=live_app,
                    image_mime=image_mime, transform=transform, temporal_frames=t_frames if len(t_frames) >= 2 else None,
                    media_resolution=media_res, browser_tab=live_tab, prefer_escalation=prefer_escalation,
                )
                async for chunk in stream:
                    if stats["steps"] == 0:
                        stats["ttfa_ms"] = float(chunk.elapsed_ms)
                        stats["provider"] = str(chunk.provider)
                        stats["first_act"] = str(chunk.step.action)
                    stats["steps"] += 1
                    await queue.put(chunk)
                await queue.put(None)
            except Exception as exc:
                await queue.put(exc)

        prod_task = asyncio.create_task(_produce())
        first_item = await queue.get()
        if isinstance(first_item, Exception):
            with contextlib.suppress(Exception):
                await prod_task
        elif first_item is not None:
            _ve_log_diag(
                f"visual_step: step={step_idx} obs_ms={obs_ms:.0f} ttfa_ms={stats['ttfa_ms']:.0f} "
                f"kb={len(frame_bytes)//1024} provider={stats['provider']} act={stats['first_act']} mode=sse_stream"
            )
            replay_q: asyncio.Queue[Any] = asyncio.Queue()
            replay_q.put_nowait(first_item)

            async def _pump_rest() -> None:
                while True:
                    nxt = await queue.get()
                    await replay_q.put(nxt)
                    if nxt is None or isinstance(nxt, Exception):
                        break

            pump_task = asyncio.create_task(_pump_rest())
            try:
                turn = await _vbr.execute_visual_batch(
                    ex, st, batch=(), step_idx=step_idx, base_img=base_img,
                    captured_bounds=captured_bounds, transform=transform,
                    frame_bytes=frame_bytes, image_mime=image_mime, rendered_hist=rendered_hist,
                    state_token=state_token, t_step=t_step, obs_ms=obs_ms, inf_ms=stats["ttfa_ms"],
                    stream_queue=replay_q,
                )
            except Exception as exc:
                return AgentRunResult(status="error", message=scrub_secrets(f"Visual stream failed: {exc}"), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=st.history)
            finally:
                for task in (prod_task, pump_task):
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
            total_ms = (time.perf_counter() - t_inf0) * 1000.0
            ex.last_stream_stats = {"ttfa_ms": round(stats["ttfa_ms"], 1), "total_ms": round(total_ms, 1), "steps": float(stats["steps"])}
            return turn

    def _is_retryable_planner_error(exc: Exception) -> bool:
        if isinstance(exc, (PermissionError, asyncio.CancelledError)):
            return False
        low = str(exc).lower()
        return not any(tok in low for tok in ("blindfold", "api key", "unauthorized", "invalid api", "permission"))

    try:
        outcome = await ex._plan_step(
            st.goal, frame_bytes=plan_frame, history=rendered_hist, active_app=live_app,
            image_mime=image_mime, transform=transform, temporal_frames=t_frames if (not use_text_only and len(t_frames) >= 2) else None,
            media_resolution=media_res, browser_tab=live_tab, prefer_escalation=prefer_escalation,
            state_delta_text=state_delta_text,
        )
    except Exception as exc:
        aborted = bool(st.abort_check is not None and st.abort_check())
        if aborted or not _is_retryable_planner_error(exc):
            return AgentRunResult(status="error", message=format_friendly_error(scrub_secrets(f"Visual planner failed: {exc}")), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=st.history)
        _ve_log_diag(f"visual_step: step={step_idx} retry=1 reason={type(exc).__name__}")
        await asyncio.sleep(0.35)
        try:
            retry_frame = frame_bytes if frame_bytes else plan_frame
            outcome = await ex._plan_step(
                st.goal, frame_bytes=retry_frame, history=rendered_hist, active_app=live_app,
                image_mime=image_mime, transform=transform, temporal_frames=None,
                media_resolution=media_res, browser_tab=live_tab, prefer_escalation=True,
                state_delta_text=state_delta_text,
            )
        except Exception as retry_exc:
            return AgentRunResult(status="error", message=format_friendly_error(scrub_secrets(f"Visual planner failed: {retry_exc}")), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=st.history)
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    batch = outcome.steps if outcome.steps else (outcome.step,)
    if batch[0].plan or batch[0].plan_step is not None:
        st.plan_tracker.adopt_llm_plan(batch[0].plan, batch[0].plan_step)
    kb_sent = 0 if plan_frame is None else (len(plan_frame) // 1024)
    _ve_log_diag(f"visual_step: step={step_idx} obs_ms={obs_ms:.0f} inf_ms={inf_ms:.0f} kb={kb_sent} obs_mode={obs_mode} provider={outcome.provider} act={batch[0].action}")
    return await _vbr.execute_visual_batch(
        ex, st, batch=batch, step_idx=step_idx, base_img=base_img,
        captured_bounds=captured_bounds, transform=transform,
        frame_bytes=frame_bytes, image_mime=image_mime, rendered_hist=rendered_hist,
        state_token=state_token, t_step=t_step, obs_ms=obs_ms, inf_ms=inf_ms,
    )
