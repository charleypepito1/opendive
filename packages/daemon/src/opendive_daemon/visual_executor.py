"""Universal multimodal Vision+Native-OS task runner for ``LiveAgentLoop``."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from PIL import Image

from opendive_daemon import brain_runtime as _br
from opendive_daemon import gbuffer_live as _gl
from opendive_daemon import noca_controls as _nc
from opendive_daemon import red_binding as _rb
from opendive_daemon import stateful_vision as _sv
from opendive_daemon import task_continuation as _tc
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v37_runtime_wiring as _v37
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon import verification as _ver
from opendive_daemon import visual_actions as _va
from opendive_daemon import visual_batch_runner as _vbr
from opendive_daemon import visual_stream_turn as _vst
from opendive_daemon import writing_style as _ws
from opendive_daemon.agent_backends import AgentRunResult, ObservationSnapshot
from opendive_daemon.diag_log import log_diag
from opendive_daemon.human_tone import format_seeing_status
from opendive_daemon.speculative_capture import SpeculativeCaptureBuffer, capture_via_win_rpc
from opendive_daemon.telemetry import LatencyLogger
from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.vision_tier3 import capture_active_window_ram
from opendive_mcp.visual_planner import VisualPlannerClient, VisualPlanStep
from opendive_os import native_actions as _na
from opendive_os.base import OSAdapter
from opendive_os.tab_switcher import focus_browser_tab
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol import events as _ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect
from opendive_router import safety_gate as _sg
from opendive_router.structured_router import scrub_secrets

_execute_visual_action = _va.execute_visual_action
click_point, drag_points, move_pointer, press_hotkey, restore_non_hud_focus, scroll_with_focus_restore, slow_scroll = (
    _na.click_point, _na.drag_points, _na.move_pointer, _na.press_hotkey, _na.restore_non_hud_focus, _na.scroll_with_focus_restore, _na.slow_scroll
)

_RECROP_CLICK_ACTIONS = _vbr._RECROP_CLICK_ACTIONS
_extract_question_options = _v38.extract_question_options
_record_enter_hint_and_typed_focus = _vbr.record_enter_hint_and_typed_focus
_resolve_enter_focus_xy = _vbr.resolve_enter_focus_xy
_sanitize_step_for_reply = _vbr.sanitize_step_for_reply
_should_verify_step_action = _vbr.should_verify_step_action


def _check_run_budget(
    *, step_idx: int, model_requests_used: int, max_model_requests: int, run_started: float, wall_clock_limit_s: float, history: list[str]
) -> AgentRunResult | None:
    if max_model_requests > 0 and model_requests_used >= max_model_requests:
        return AgentRunResult(status="max_steps_exhausted", message=f"Paused after reaching the AI request budget ({model_requests_used}/{max_model_requests} calls, {step_idx - 1} steps completed)", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
    if wall_clock_limit_s > 0 and (time.monotonic() - run_started) >= wall_clock_limit_s:
        return AgentRunResult(status="max_steps_exhausted", message=f"Paused after reaching the {int(wall_clock_limit_s // 60)}-minute run limit ({step_idx - 1} steps completed)", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
    return None


class VisualActionExecutor:
    """Verified Vision+Native-OS loop with ROI ChangeGate, bounded native recrop, and epoch gates."""

    def __init__(
        self, *, visual_planner: VisualPlannerClient, config: OpenDiveConfig, adapter: OSAdapter | None = None, change_gate: _vh.ChangeGate | None = None,
        telemetry: LatencyLogger | None = None, emit: Callable[[Any], None] | None = None, outcome_ledger: _ver.OutcomeLedger | None = None,
        whyline_log: _ver.WhylineLog | None = None, epoch_guard: Callable[[], bool] | None = None, gate_check: Callable[[VisualPlanStep | None, int], Any] | None = None,
        capture_fn: Callable[[ScreenRect | None], _vt.CapturedWindow] | None = None, action_runner: Callable[..., tuple[bool, str]] | None = None,
        win_native_rpc: WinNativeRpcClient | None = None, speculative_capture: SpeculativeCaptureBuffer | None = None, visual_redactor: Any | None = None,
        keyframe_ring: Any | None = None, mog_grounder: Any | None = None, desktop_gbuffer: Any | None = None, escalation: Any | None = None,
        browser_bridge: Any | None = None, brain: Any | None = None, icon_cache: Any | None = None, workflow_store: Any | None = None, stencil_capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None, max_recrop_retries: int = 1, roi_size: int = _vh.DEFAULT_ROI_SIZE,
        batch_delay_s: float = 0.05, step_delay_s: float = 0.08,
    ) -> None:
        self.visual_planner, self.config, self.adapter, self.brain, self.icon_cache, self.workflow_store = visual_planner, config, adapter, brain, icon_cache, workflow_store
        self.change_gate, self.telemetry, self._emit = change_gate or _vh.ChangeGate(), telemetry or LatencyLogger(None), emit or (lambda _evt: None)
        self.outcome_ledger, self.whyline_log = outcome_ledger if outcome_ledger is not None else _ver.OutcomeLedger(), whyline_log if whyline_log is not None else _ver.WhylineLog()
        self.epoch_guard, self.gate_check, self.win_native_rpc, self.speculative_capture, self.visual_redactor = epoch_guard, gate_check, win_native_rpc, speculative_capture, visual_redactor
        self.keyframe_ring, self.mog_grounder, self.desktop_gbuffer, self.escalation, self.browser_bridge, self._stencil_capture_fn = keyframe_ring, mog_grounder, desktop_gbuffer, escalation, browser_bridge, stencil_capture_fn
        self.last_mog_marks: tuple[Any, ...] = ()
        self.last_temporal_frames: list[Any] = []
        self.last_stream_stats: dict[str, float] = {}
        self._run_model_requests = 0
        self._capture_fn, self._action_runner = capture_fn or capture_active_window_ram, action_runner or _va.execute_visual_action
        self.max_recrop_retries, self.roi_size, self.batch_delay_s, self.step_delay_s = max(0, int(max_recrop_retries)), max(16, int(roi_size)), max(0.0, float(batch_delay_s)), max(0.0, float(step_delay_s))
        self._supports_stream = callable(getattr(visual_planner, "plan_visual_steps_stream", None))
        self._supports_content_bounds = self._supports_temporal_frames = self._supports_media_resolution = self._supports_prefer_escalation = False
        with contextlib.suppress(TypeError, ValueError):
            fn = getattr(visual_planner, "plan_visual_step", None)
            params = inspect.signature(fn).parameters if callable(fn) else {}
            has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            self._supports_content_bounds, self._supports_temporal_frames, self._supports_media_resolution, self._supports_prefer_escalation = (
                "content_bounds" in params or has_vk, "temporal_frames" in params or has_vk, "media_resolution" in params or has_vk, "prefer_escalation" in params or has_vk,
            )

    def _active_app_name(self) -> str:
        with contextlib.suppress(Exception):
            return (self.adapter.get_active_window().app_name or "").strip() if self.adapter is not None else ""
        return ""

    def _switched_away_app(self, *, step_idx: int, expected_app: str, prev_nav_action: bool, goal: str) -> str | None:
        if "[CO-WORK MODE:" in goal or step_idx < 2 or not expected_app or prev_nav_action:
            return None
        cur_app = self._active_app_name()
        if cur_app and cur_app.lower() != expected_app.lower() and "opendive" not in cur_app.lower():
            return cur_app
        return None
    def _capture_screen(self) -> tuple[_vt.CapturedWindow, Image.Image]:
        captured = capture_via_win_rpc(self.win_native_rpc, self.config) or self._capture_fn(None)
        img = _vh.mask_outside_window(captured.image, captured.window_bounds) if self.config.safety.scoped_app else captured.image
        red = self.visual_redactor.redact_image(img) if (self.visual_redactor is not None and getattr(self.visual_redactor, "ready", False)) else None
        return (captured, red.image if (red is not None and red.applied) else img)
    def _encode_frame(self, padded: Image.Image) -> tuple[bytes, str]:
        return (_vh.image_to_jpeg_bytes(padded, max_edge=self.config.vision.jpeg_max_edge, quality=self.config.vision.jpeg_quality), "image/jpeg") if self.config.vision.prefer_jpeg else (_vt.image_to_png_bytes(padded), "image/png")

    def _record_oob(self, exc: _vt.OutOfContentBoundsError, task_id: str, epoch: int, step_idx: int, attempt: int) -> None:
        self.outcome_ledger.record(_ver.OutcomeCode.TARGET_STALE, task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", detail="out_of_content_bounds")
        self.whyline_log.record(task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", outcome=_ver.OutcomeCode.TARGET_STALE, reason_code=_ver.WhylineReasonCode.OUT_OF_CONTENT_BOUNDS, evidence_fields={"norm_x": round(exc.norm_x, 2), "norm_y": round(exc.norm_y, 2), "recrop_attempt": attempt})

    def _check_safety(self, step: VisualPlanStep, *, probe: ContextProbe, step_idx: int, mode: ExecutionMode, human_approved: bool, history: list[str], target_bounds: ScreenRect | None, logical_xy: tuple[float, float] | None = None, end_xy: tuple[float, float] | None = None) -> AgentRunResult | None:
        if (bf_msg := _v38.check_live_blindfold_and_purge(probe, config=self.config, adapter=self.adapter, keyframe_ring=self.keyframe_ring, desktop_gbuffer=self.desktop_gbuffer, visual_redactor=self.visual_redactor)[0] or _v38.check_step_target_blindfold(step, probe, self.config, self.visual_redactor, keyframe_ring=self.keyframe_ring, desktop_gbuffer=self.desktop_gbuffer)) is not None:
            return AgentRunResult(status="blocked", message=bf_msg, tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
        if step.text and _sg.is_denied_shell_text(step.text):
            return AgentRunResult(status="blocked", message=f"Blocked by DENY_TEXT safety rule: {step.text[:60]}", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history)
        needs_red = step.is_destructive_ui or _sg.is_destructive_target(step.label, step.target_ref, action=step.action, submit=step.submit) or (self.config.safety.confirm_clipboard_paste and _sg.is_clipboard_paste_action(step.action, step.text))
        if needs_red and not human_approved:
            pa = _rb.make_visual_pending_action(step, logical_xy=logical_xy, end_xy=end_xy, target_bounds=target_bounds)
            _, red_msg = _tc.format_visual_red_summary(step, active_app=probe.active_app or self._active_app_name())
            return AgentRunResult(status="needs_confirmation", message=red_msg, tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history, target_bounds=target_bounds, pending_action=pa)
        if mode == ExecutionMode.DRY_RUN:
            preview = f"[dry-run] Would {step.action} {step.label or step.text or ''}".strip()
            history.append(preview)
            return AgentRunResult(status="dry_run", message=preview, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history, target_bounds=target_bounds)
        return None

    def _record_gate_veto(self, *, status: Any, message: str, outcome: _ver.OutcomeCode, reason: _ver.WhylineReasonCode, detail: str, evidence: dict[str, Any], task_id: str, epoch: int, step_idx: int, history: list[str]) -> AgentRunResult:
        self.outcome_ledger.record(outcome, task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", detail=detail)
        receipt = self.whyline_log.record(task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", outcome=outcome, reason_code=reason, evidence_fields=evidence)
        return AgentRunResult(status=status, message=message, tier=ExecutionTier.TIER3A, steps_taken=max(0, step_idx - 1), history=history, whyline_receipt=receipt)

    def _check_control_gates(self, *, step: VisualPlanStep | None, step_idx: int, task_id: str, epoch: int, abort_check: Callable[[], bool] | None, history: list[str]) -> AgentRunResult | None:
        if abort_check is not None and abort_check():
            return AgentRunResult(status="aborted", message="Aborted by user", tier=ExecutionTier.TIER3A, steps_taken=max(0, step_idx - 1), history=history)
        if self.epoch_guard is not None and not self.epoch_guard():
            return self._record_gate_veto(status="aborted", message="Aborted: execution epoch became stale", outcome=_ver.OutcomeCode.TARGET_STALE, reason=_ver.WhylineReasonCode.EPOCH_STALE, detail="epoch_stale", evidence={"action": step.action if step is not None else "pre_step"}, task_id=task_id, epoch=epoch, step_idx=step_idx, history=history)
        if self.gate_check is None or (verdict := self.gate_check(step, step_idx)) is None or verdict is True or (isinstance(verdict, str) and verdict.lower() in {"allow", "ok", ""}):
            return None
        if hasattr(verdict, "allowed"):
            if getattr(verdict, "allowed", False):
                return None
            reason_str = str(getattr(verdict, "reason", "") or getattr(verdict, "status", "") or "vetoed").lower()
        else:
            reason_str = "vetoed" if verdict is False else str(verdict).lower()
        if "hold" in reason_str or "held" in reason_str:
            return self._record_gate_veto(status="held", message="Paused: held by user", outcome=_ver.OutcomeCode.TARGET_STALE, reason=_ver.WhylineReasonCode.HELD_BY_USER, detail="held_by_user", evidence={"gate_reason": reason_str}, task_id=task_id, epoch=epoch, step_idx=step_idx, history=history)
        is_stale = "epoch" in reason_str or "stale" in reason_str
        return self._record_gate_veto(status="aborted", message=f"Aborted by actuator gate: {reason_str}", outcome=_ver.OutcomeCode.TARGET_STALE if is_stale else _ver.OutcomeCode.NO_PERMISSION, reason=_ver.WhylineReasonCode.EPOCH_STALE if is_stale else _ver.WhylineReasonCode.UNKNOWN, detail=reason_str, evidence={"gate_reason": reason_str}, task_id=task_id, epoch=epoch, step_idx=step_idx, history=history)

    def _build_plan_kwargs(
        self, *, frame_bytes: bytes | None, history: list[str], active_app: str, image_mime: str, transform: _vt.LetterboxTransform,
        goal: str, temporal_frames: list[Any] | None = None, media_resolution: str | None = None, browser_tab: tuple[str, str] = ("", ""), prefer_escalation: bool = False, state_delta_text: str = "",
    ) -> dict[str, Any]:
        ax_ctx = _gl.format_gbuffer_for_vlm(self.adapter, self.desktop_gbuffer, self.escalation, transform=transform)
        pref_browser = _va.resolve_effective_browser().name
        header_lines = [f"Default Browser: {pref_browser}"] if pref_browser else []
        if browser_tab[0] or browser_tab[1]:
            header_lines.append(f"Live Browser Tab: {browser_tab[0][:80]} | URL: {browser_tab[1][:140]}".strip(" |"))
        if style_block := _ws.format_style_for_planner(goal=goal, active_app=active_app):
            header_lines.append(style_block)
        if state_delta_text:
            header_lines.append(state_delta_text)
        if header_lines:
            ax_ctx = "\n".join([*header_lines, ax_ctx]).strip()
        kw: dict[str, Any] = {"screenshot_png": frame_bytes, "ax_text": ax_ctx, "history": list(history), "active_app": active_app, "image_mime": image_mime}
        if self._supports_content_bounds:
            kw["content_bounds"] = _vt.content_bounds_normalized(transform)
        if media_resolution is not None and self._supports_media_resolution:
            kw["media_resolution"] = media_resolution
        if prefer_escalation and self._supports_prefer_escalation:
            kw["prefer_escalation"] = True
        if frame_bytes and temporal_frames and len(temporal_frames) >= 2:
            kw["temporal_frames" if self._supports_temporal_frames else "history"] = temporal_frames if self._supports_temporal_frames else [f"[Temporal context: {len(temporal_frames)} keyframes]", *kw["history"]]
        return kw

    def _plan_step(self, goal: str, *, frame_bytes: bytes | None, history: list[str], active_app: str, image_mime: str, transform: _vt.LetterboxTransform, temporal_frames: list[Any] | None = None, media_resolution: str | None = None, browser_tab: tuple[str, str] = ("", ""), prefer_escalation: bool = False, state_delta_text: str = "") -> Any:
        self._run_model_requests += 1
        kw = self._build_plan_kwargs(frame_bytes=frame_bytes, history=history, active_app=active_app, image_mime=image_mime, transform=transform, goal=goal, temporal_frames=temporal_frames, media_resolution=media_resolution, browser_tab=browser_tab, prefer_escalation=prefer_escalation, state_delta_text=state_delta_text)
        return self.visual_planner.plan_visual_step(goal, **kw)

    def _plan_step_stream(self, goal: str, *, frame_bytes: bytes, history: list[str], active_app: str, image_mime: str, transform: _vt.LetterboxTransform, temporal_frames: list[Any] | None = None, media_resolution: str | None = None, browser_tab: tuple[str, str] = ("", ""), prefer_escalation: bool = False) -> Any:
        self._run_model_requests += 1
        kw = self._build_plan_kwargs(frame_bytes=frame_bytes, history=history, active_app=active_app, image_mime=image_mime, transform=transform, goal=goal, temporal_frames=temporal_frames, media_resolution=media_resolution, browser_tab=browser_tab, prefer_escalation=prefer_escalation)
        return self.visual_planner.plan_visual_steps_stream(goal, **kw)

    async def _request_native_recrop(self, *, goal: str, probe: ContextProbe, base_img: Image.Image, norm_x: float, norm_y: float, transform: _vt.LetterboxTransform, history: list[str], reason_note: str, window_bounds: ScreenRect | None = None) -> tuple[VisualPlanStep, _vt.LetterboxTransform]:
        rx, ry, aligned_tx = _v38.realign_recrop_transform(base_img, norm_x, norm_y, transform, window_bounds=window_bounds, canvas_size=self.config.vision.letterbox_size)
        zoom_canvas, zoom_tx = _vt.crop_zoom_quadrant(base_img, rx, ry, aligned_tx)
        zoom_bytes, zoom_mime = self._encode_frame(_vh.annotate_letterbox_for_vlm(zoom_canvas, zoom_tx))
        outcome = await self._plan_step(goal, frame_bytes=zoom_bytes, history=[*history, reason_note], active_app=probe.active_app, image_mime=zoom_mime, transform=zoom_tx, prefer_escalation=True)
        return (outcome.steps[0] if outcome.steps else outcome.step, zoom_tx)

    def _verify_and_record(self, *, before_img: Image.Image, after_cap: _vt.CapturedWindow, after_img: Image.Image, logical_xy: tuple[float, float] | None, task_id: str, epoch: int, step_idx: int, recrop_attempt: int) -> tuple[bool, bool, str]:
        gate_dec = self.change_gate.check(after_img, focus_xy=logical_xy, roi_size=self.roi_size, window_bounds=after_cap.window_bounds)
        verif = _ver.verify_visual_transition(before_img, after_img, focus_xy=logical_xy, roi_size=self.roi_size, window_bounds=after_cap.window_bounds, global_mad_threshold=self.change_gate.diff_threshold)
        self.outcome_ledger.record(verif.outcome, task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", detail=verif.reason)
        self.whyline_log.record(task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", outcome=verif.outcome, reason_code=_ver.WhylineReasonCode.UNKNOWN if verif.changed else _ver.WhylineReasonCode.READBACK_MISMATCH, evidence_fields={"verify_reason": verif.reason, "gate_reason": gate_dec.reason, "global_mad": verif.global_mad, "roi_mad": verif.roi_mad, "roi_max_delta": verif.roi_max_delta, "roi_changed_pixels": verif.roi_changed_pixels, "recrop_attempt": recrop_attempt})
        major_jump = bool(verif.changed and (verif.global_mad >= 8.0 or verif.reason == "global_change"))
        note = f"[VERIFIED: major screen/page transition (mad={verif.global_mad:.1f})]" if major_jump else (f"[LOCAL UI CHANGE (roi_mad={verif.roi_mad:.1f}) - verify goal on current screenshot before done]" if verif.changed else "[NO visual change - click may have missed]")
        return (verif.changed, major_jump, note)

    @staticmethod
    def _record_major_click(step: VisualPlanStep, fallback_label: str, major_jump: bool, verified_major_clicks: dict[str, int], history: list[str]) -> tuple[bool, str]:
        lbl = (step.label or fallback_label).strip()
        if not (major_jump and step.action in _RECROP_CLICK_ACTIONS and lbl):
            return (False, "")
        key = f"{step.action}:{lbl.lower()}"
        verified_major_clicks[key] = verified_major_clicks.get(key, 0) + 1
        history.append(f"NOTE: Click on '{lbl}' already caused a major page jump; check if goal is now complete and emit done before repeating.")
        return (True, lbl)

    @staticmethod
    def _terminal_step_result(step: VisualPlanStep, step_idx: int, history: list[str]) -> AgentRunResult | None:
        if step.action == "done":
            return AgentRunResult(status="ok", message=step.text or step.reasoning or "Done", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history)
        if step.action == "ask_user":
            return AgentRunResult(status="ask_user", message=step.text or step.reasoning or "Needs user input", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history, question_options=_v38.extract_question_options(step))
        return None

    async def _try_recrop_after_miss(
        self, *, goal: str, probe: ContextProbe, step: VisualPlanStep, active_transform: _vt.LetterboxTransform, cur_img: Image.Image,
        cur_bounds: ScreenRect | None, step_idx: int, mode: ExecutionMode, human_approved: bool, task_id: str, epoch: int,
        recrop_attempt: int, abort_check: Callable[[], bool] | None, history: list[str], verified_major_clicks: dict[str, int],
    ) -> tuple[AgentRunResult | None, Image.Image, ScreenRect | None, bool, bool, str]:
        assert step.x is not None and step.y is not None
        if (veto := self._check_control_gates(step=step, step_idx=step_idx, task_id=task_id, epoch=epoch, abort_check=abort_check, history=history)) is not None:
            return (veto, cur_img, cur_bounds, False, False, "")
        try:
            retry_step, zoom_tx = await self._request_native_recrop(goal=goal, probe=probe, base_img=cur_img, norm_x=step.x, norm_y=step.y, transform=active_transform, history=history, reason_note="Previous click produced no visual change; zoomed 2x2 native recrop around target.", window_bounds=cur_bounds)
        except Exception as exc:
            return (AgentRunResult(status="error", message=scrub_secrets(f"Visual planner failed during recrop: {exc}"), tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history), cur_img, cur_bounds, False, False, "")
        if (term := self._terminal_step_result(retry_step, step_idx, history)) is not None:
            return (term, cur_img, cur_bounds, False, False, "")
        r_xy, r_bounds = None, None
        if retry_step.x is not None and retry_step.y is not None:
            try:
                rpt = _vt.unmap_normalized_point(retry_step.x, retry_step.y, zoom_tx, strict_content_bounds=True)
            except _vt.OutOfContentBoundsError as exc:
                self._record_oob(exc, task_id, epoch, step_idx, recrop_attempt)
                return (None, cur_img, cur_bounds, False, False, "")
            r_xy, r_bounds = (rpt.x, rpt.y), ScreenRect(x=rpt.x - 18.0, y=rpt.y - 18.0, width=36.0, height=36.0)
        for early in (self._check_safety(retry_step, probe=probe, step_idx=step_idx, mode=mode, human_approved=human_approved, history=history, target_bounds=r_bounds, logical_xy=r_xy), self._check_control_gates(step=retry_step, step_idx=step_idx, task_id=task_id, epoch=epoch, abort_check=abort_check, history=history)):
            if early is not None:
                return (early, cur_img, cur_bounds, False, False, "")
        r_ok, r_desc = await asyncio.to_thread(self._action_runner, retry_step, logical_xy=r_xy, adapter=self.adapter, abort_check=abort_check)
        history.append(f"[recrop] {r_desc}")
        if not r_ok:
            self.outcome_ledger.record(_ver.OutcomeCode.TOOL_ERROR, task_id=task_id, epoch=epoch, step_index=step_idx, component="visual_executor", detail=r_desc)
            return (AgentRunResult(status="error", message=r_desc, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history), cur_img, cur_bounds, False, False, "")
        if self.batch_delay_s > 0:
            await asyncio.sleep(self.batch_delay_s)
        retry_cap, retry_img = self._capture_screen()
        r_changed, r_major, r_note = self._verify_and_record(before_img=cur_img, after_cap=retry_cap, after_img=retry_img, logical_xy=r_xy, task_id=task_id, epoch=epoch, step_idx=step_idx, recrop_attempt=recrop_attempt)
        history[-1] = f"{history[-1]} {r_note}"
        rec_hit, rec_lbl = self._record_major_click(retry_step, step.label, r_major, verified_major_clicks, history)
        return (None, retry_img, retry_cap.window_bounds, r_changed or (retry_step.action in _nc.SELF_EVIDENT_ACTIONS), rec_hit, rec_lbl)

    async def run(
        self, goal: str, probe: ContextProbe, *, mode: ExecutionMode = ExecutionMode.BACKGROUND, max_steps: int = 8,
        observe_fn: Callable[[ContextProbe], Awaitable[ObservationSnapshot]] | None = None, abort_check: Callable[[], bool] | None = None,
        human_approved: bool = False, task_id: str | None = None, epoch: int = 0,
        continuation: _tc.VisualContinuationState | None = None, wall_clock_limit_s: float = _tc.DEFAULT_WALL_CLOCK_LIMIT_S,
    ) -> AgentRunResult:
        """Run a verified screenshot+Native-OS multi-step loop across any desktop or browser app."""
        _ = observe_fn
        resolved_task_id, step_ledger = task_id or f"vis-{uuid4().hex[:10]}", _nc.CompactStepLedger()
        history: list[str] = list(continuation.history) if continuation is not None else []
        plan_tracker = _nc.MultiStepPlanTracker(continuation.plan_steps) if (continuation is not None and continuation.plan_steps) else _nc.MultiStepPlanTracker.from_goal(goal)
        if continuation is not None and continuation.plan_steps:
            plan_tracker.current_step, plan_tracker.llm_owned = continuation.plan_current_step, continuation.plan_llm_owned
        working_memory, brain_state = _nc.AgentWorkingMemory(), _br.BrainSessionState()
        if continuation is not None:
            for saved_note in continuation.working_memory_notes:
                working_memory.add(saved_note)
            max_steps = max(max_steps, continuation.max_steps)
            wall_clock_limit_s = continuation.wall_clock_limit_s
        batch_goal = bool(continuation.batch_goal) if continuation is not None else _tc.is_batch_or_long_multi_step_goal(goal)
        run_started = (continuation.started_monotonic if (continuation is not None and continuation.started_monotonic > 0) else time.monotonic())
        self._run_model_requests = continuation.model_requests_used if continuation is not None else 0
        max_model_requests = (continuation.max_model_requests if (continuation is not None and continuation.max_model_requests > 0) else _tc.default_max_model_requests(max_steps, batch_goal=batch_goal))
        self.last_mog_marks = ()
        self.last_temporal_frames = []
        live_start = self._active_app_name()
        expected_app = (probe.active_app or "").strip() or (live_start if live_start and "opendive" not in live_start.lower() else "")
        open_wins: list[str] = []
        if self.adapter is not None and callable(lw := getattr(self.adapter, "list_open_windows", None)):
            with contextlib.suppress(Exception):
                raw_wins = lw()
                if isinstance(raw_wins, list):
                    open_wins = [str(w) for w in raw_wins[:12]]
        if continuation is None:
            max_steps = await _br.run_pretask_brain(
                brain=self.brain, goal=goal, active_app=expected_app or probe.active_app or "",
                open_windows=open_wins, plan_tracker=plan_tracker, working_memory=working_memory,
                emit=self._emit, max_steps=max_steps, state=brain_state,
            )
        restore_non_hud_focus()

        def _with_cont(res: AgentRunResult, cur_step_idx: int) -> AgentRunResult:
            res.model_calls = self._run_model_requests
            if res.status in {"needs_confirmation", "max_steps_exhausted"} and res.continuation is None:
                res.continuation = _tc.VisualContinuationState(
                    goal=goal, plan_steps=plan_tracker.steps, plan_current_step=plan_tracker.current_step,
                    plan_llm_owned=plan_tracker.llm_owned, working_memory_notes=working_memory.notes,
                    history=tuple(history[-_tc.MAX_CONTINUATION_HISTORY:]), steps_taken=max(0, cur_step_idx - 1),
                    max_steps=max_steps, model_requests_used=self._run_model_requests, max_model_requests=max_model_requests,
                    started_monotonic=run_started, wall_clock_limit_s=wall_clock_limit_s,
                    trigger_source=probe.trigger_source, batch_goal=batch_goal,
                )
            return res

        st = _vbr.VisualRunState(
            goal=goal, probe=probe, mode=mode, max_steps=max_steps, resolved_task_id=resolved_task_id,
            epoch=epoch, abort_check=abort_check, human_approved=human_approved, history=history,
            step_ledger=step_ledger, plan_tracker=plan_tracker, working_memory=working_memory,
            brain_state=brain_state, expected_app=expected_app, with_cont=_with_cont,
        )

        try:
            step_idx = (continuation.steps_taken + 1) if continuation is not None else 1
            total_turns, pivot_grants, max_pivot_grants, consecutive_pivots = 0, 0, (4 if max_steps >= 4 else 0), 0
            carried_capture: tuple[_vt.CapturedWindow, Image.Image] | None = None
            while step_idx <= max_steps and total_turns < (max_steps + max_pivot_grants):
                if (budget_stop := _check_run_budget(step_idx=step_idx, model_requests_used=self._run_model_requests, max_model_requests=max_model_requests, run_started=run_started, wall_clock_limit_s=wall_clock_limit_s, history=history)) is not None:
                    return _with_cont(budget_stop, step_idx) if wall_clock_limit_s <= 0 else budget_stop
                total_turns += 1
                if (veto := self._check_control_gates(step=None, step_idx=step_idx, task_id=resolved_task_id, epoch=epoch, abort_check=abort_check, history=history)) is not None:
                    return veto
                if (bf_msg := _v38.check_live_blindfold_and_purge(probe, config=self.config, adapter=self.adapter, keyframe_ring=self.keyframe_ring, desktop_gbuffer=self.desktop_gbuffer, visual_redactor=self.visual_redactor)[0]) is not None:
                    st.world_state.clear()
                    return AgentRunResult(status="blocked", message=bf_msg, tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                if (switched_app := self._switched_away_app(step_idx=step_idx, expected_app=st.expected_app, prev_nav_action=st.prev_nav_action, goal=goal)) is not None:
                    return AgentRunResult(status="ok", message=f"Paused - you switched to {switched_app}", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                st.prev_nav_action = False
                t_step = time.perf_counter()
                raw_hud = self._active_app_name()
                live_hud_app = raw_hud if (raw_hud and "opendive" not in raw_hud.lower()) else (st.expected_app or probe.active_app)
                hud_detail = plan_tracker.format_hud_detail(step_idx) or format_seeing_status(live_hud_app, utterance=goal, step_index=step_idx)
                self._emit(_ev.StatusUpdateEvent(phase="seeing", detail=hud_detail, step_index=step_idx, total_steps=max_steps))
                prefetched = (await self.speculative_capture.consume_fresh_async() if hasattr(self.speculative_capture, "consume_fresh_async") else self.speculative_capture.consume_fresh()) if (total_turns == 1 and self.speculative_capture is not None) else None
                if carried_capture is not None:
                    captured, base_img, carried_capture = carried_capture[0], carried_capture[1], None
                elif prefetched is not None:
                    captured, base_img = prefetched.captured, prefetched.base_img
                    self.last_mog_marks = tuple(prefetched.mog_marks) if prefetched.mog_marks else _v36.ground_and_overlay_v36(base_img, self.mog_grounder)[1]
                else:
                    captured, base_img = self._capture_screen()
                self.change_gate.check(base_img, window_bounds=captured.window_bounds)
                state_token = _nc.capture_state_token(step_index=step_idx, adapter=self.adapter, fallback_app=probe.active_app or "", desktop_gbuffer=self.desktop_gbuffer, bounds=captured.window_bounds)
                _v38.emit_action_animation(self._emit, "seeing", window_bounds=captured.window_bounds, label=probe.active_app or "screen", target_id="vis-seeing", step_index=step_idx, total_steps=max_steps)
                raw_live = state_token.active_app or ""
                live_app = raw_live if (raw_live and "opendive" not in raw_live.lower()) else (st.expected_app or (probe.active_app if "opendive" not in (probe.active_app or "").lower() else ""))
                live_tab, _ = await asyncio.gather(
                    _va.fetch_live_browser_tab(self.browser_bridge, safety=self.config.safety, probe=probe),
                    _gl.refresh_gbuffer_for_visual_step(
                        gbuffer=self.desktop_gbuffer, probe=probe, active_app=live_app or "",
                        config=self.config, adapter=self.adapter, win_native_rpc=self.win_native_rpc,
                        browser_bridge=self.browser_bridge,
                        visual_redactor_ready=bool(self.visual_redactor is not None and getattr(self.visual_redactor, "ready", False)),
                    ),
                )
                curr_snap = self.desktop_gbuffer.snapshot() if self.desktop_gbuffer is not None else None
                delta_text, delta_count = _sv.build_gbuffer_delta_text(st.world_state.prev_gbuffer_snap, curr_snap, transform=st.world_state.prev_transform)
                from opendive_daemon.fastpath_guards import is_interactive_game_goal
                obs_mode, roi_box = st.world_state.decide_mode(
                    step_idx=step_idx, active_app=live_app or "", active_url=live_tab[1] or probe.active_url or "",
                    window_bounds=captured.window_bounds, curr_snap=curr_snap, delta_count=delta_count,
                    curr_frame=base_img, prefer_escalation=(consecutive_pivots > 0 or brain_state.veto_pending_action),
                    allow_roi=not is_interactive_game_goal(goal),
                )
                if obs_mode == "text_only" and not bool(getattr(self.visual_planner, "supports_text_only_turns", False)):
                    obs_mode = "full"
                fov = _v37.prepare_foveated_step_frame(base_img, captured, self.config, escalation=self.escalation, encode_fn=self._encode_frame) if total_turns == 1 else None
                media_res: str | None = "low"
                if obs_mode == "text_only" and st.world_state.prev_transform is not None:
                    frame_bytes, image_mime, transform = b"", "image/jpeg", st.world_state.prev_transform
                elif obs_mode == "roi" and roi_box is not None:
                    frame_bytes, image_mime, transform = _sv.prepare_roi_observation(base_img, captured.window_bounds, roi_box, encode_fn=self._encode_frame)
                elif fov is not None:
                    frame_bytes, image_mime, transform, obs_mode = fov[0], fov[1], fov[2], "full"
                elif prefetched is not None:
                    frame_bytes, image_mime, transform, obs_mode = prefetched.frame_bytes, prefetched.image_mime, prefetched.transform, "full"
                else:
                    obs_mode = "full"
                    vlm_src, marks = _v36.ground_and_overlay_v36(base_img, self.mog_grounder)
                    self.last_mog_marks = marks or self.last_mog_marks
                    padded, transform = _vt.letterbox_pad_image(vlm_src, canvas_size=self.config.vision.letterbox_size, window_bounds=captured.window_bounds)
                    frame_bytes, image_mime = self._encode_frame(_vh.annotate_letterbox_for_vlm(padded, transform))
                st.world_state.commit_observation(
                    mode=obs_mode, active_app=live_app or "", active_url=live_tab[1] or probe.active_url or "",
                    window_bounds=captured.window_bounds, curr_snap=curr_snap, curr_frame=base_img, transform=transform,
                )
                t_frames = _v36.select_temporal_frames_v36(self.keyframe_ring, goal) if (total_turns == 1 and obs_mode == "full") else []
                self.last_temporal_frames = t_frames if len(t_frames) >= 2 else self.last_temporal_frames
                obs_ms = (time.perf_counter() - t_step) * 1000.0
                rendered_hist = plan_tracker.inject_into_history(step_ledger.render_history(history), working_memory=working_memory)
                if (state_banner := st.world_state.build_state_banner()) is not None:
                    rendered_hist = [state_banner, *rendered_hist]
                rendered_hist = _sv.compact_visual_history(rendered_hist)
                turn_or_err = await _vst.run_streaming_or_batch_turn(
                    self, st, step_idx=step_idx, base_img=base_img,
                    captured_bounds=captured.window_bounds, transform=transform,
                    frame_bytes=frame_bytes, image_mime=image_mime, rendered_hist=rendered_hist,
                    live_app=live_app, live_tab=live_tab, t_frames=t_frames, media_res=media_res,
                    prefer_escalation=(consecutive_pivots > 0 or brain_state.veto_pending_action),
                    state_token=state_token, t_step=t_step, obs_ms=obs_ms,
                    obs_mode=obs_mode, state_delta_text=delta_text,
                )
                if isinstance(turn_or_err, AgentRunResult):
                    turn_or_err.model_calls = self._run_model_requests
                    return turn_or_err
                turn = turn_or_err
                if turn.terminal is not None:
                    turn.terminal.model_calls = self._run_model_requests
                    if turn.terminal.status == "ok" and self.workflow_store is not None and st.recorded_steps:
                        self.workflow_store.compile_and_save(
                            goal, st.recorded_steps, app_id=probe.active_app or "", url=probe.active_url or "",
                            blindfold_active=bool(_v38.check_live_blindfold_and_purge(probe, config=self.config, adapter=self.adapter)[0]),
                        )
                    return turn.terminal
                if turn.settled_capture is not None:
                    carried_capture = turn.settled_capture
                elif self.step_delay_s > 0 and step_idx < max_steps and not turn.pivot_blocked:
                    if (st.world_state.expect_external_response or turn.acted_drag) and turn.acted_mutating:
                        # Let our own piece-drop/click animation finish BEFORE capturing the Change-Wait baseline.
                        await asyncio.sleep(max(self.step_delay_s, 0.45 if turn.acted_drag else 0.22))
                        ref_cap, ref_img = self._capture_screen()
                        cw_ok, _, cw_cap, cw_img = await _sv.wait_for_screen_response(
                            ref_img, self._capture_screen, max_wait_s=2.4 if turn.acted_drag else 1.8, abort_check=abort_check,
                        )
                        st.world_state.note_change_wait_result(changed=cw_ok)
                        carried_capture = (cw_cap, cw_img) if (cw_cap is not None and cw_img is not None) else (ref_cap, ref_img)
                    else:
                        settle = max(self.step_delay_s, 0.25) if turn.post_url_settle else (max(self.step_delay_s, 0.32) if st.prev_nav_action else (max(self.step_delay_s, 0.18) if turn.post_click_settle else self.step_delay_s))
                        await asyncio.sleep(settle)
                if turn.step_may_shift and (post_app := self._active_app_name()) and "opendive" not in post_app.lower() and (st.prev_nav_action or (turn.step_pre_app and post_app.lower() != turn.step_pre_app.lower())):
                    st.expected_app = post_app
                if turn.pivot_blocked:
                    consecutive_pivots += 1
                    if consecutive_pivots >= 3:
                        return AgentRunResult(
                            status="ask_user",
                            message="I got stuck repeating the same action - how would you like me to proceed?",
                            tier=ExecutionTier.TIER3A,
                            steps_taken=step_idx,
                            history=history,
                            question_options=("Try a different way", "I'll take over", "Cancel"),
                        )
                    if pivot_grants < max_pivot_grants:
                        pivot_grants += 1
                    else:
                        step_idx += 1
                else:
                    consecutive_pivots = 0
                    step_idx += 1

            self.outcome_ledger.record(_ver.OutcomeCode.UNKNOWN, task_id=resolved_task_id, epoch=epoch, step_index=max_steps, component="visual_executor", detail="max_steps_exhausted")
            exhausted_receipt = self.whyline_log.record(task_id=resolved_task_id, epoch=epoch, step_index=max_steps, component="visual_executor", outcome=_ver.OutcomeCode.UNKNOWN, reason_code=_ver.WhylineReasonCode.MAX_STEPS_EXHAUSTED, evidence_fields={"max_steps": max_steps, "steps_taken": max_steps})
            return _with_cont(AgentRunResult(status="max_steps_exhausted", message=f"Exhausted max visual steps ({max_steps}) without completing goal", tier=ExecutionTier.TIER3A, steps_taken=max_steps, history=history, whyline_receipt=exhausted_receipt), step_idx)
        finally:
            self._emit(_ev.OverlayClearEvent(target_id=None))


async def run_visual_task(
    goal: str, probe: ContextProbe, *, visual_planner: VisualPlannerClient, config: OpenDiveConfig, mode: ExecutionMode, max_steps: int,
    observe_fn: Callable[[ContextProbe], Awaitable[ObservationSnapshot]], adapter: OSAdapter | None, change_gate: _vh.ChangeGate,
    telemetry: LatencyLogger, emit: Callable[[Any], None], abort_check: Callable[[], bool] | None = None, human_approved: bool = False,
    outcome_ledger: _ver.OutcomeLedger | None = None, whyline_log: _ver.WhylineLog | None = None, epoch_guard: Callable[[], bool] | None = None,
    gate_check: Callable[[VisualPlanStep | None, int], Any] | None = None, win_native_rpc: WinNativeRpcClient | None = None,
    speculative_capture: SpeculativeCaptureBuffer | None = None, visual_redactor: Any | None = None, keyframe_ring: Any | None = None,
    mog_grounder: Any | None = None, desktop_gbuffer: Any | None = None, escalation: Any | None = None, browser_bridge: Any | None = None, brain: Any | None = None, icon_cache: Any | None = None, workflow_store: Any | None = None, task_id: str | None = None, epoch: int = 0,
    continuation: _tc.VisualContinuationState | None = None, wall_clock_limit_s: float = _tc.DEFAULT_WALL_CLOCK_LIMIT_S,
) -> AgentRunResult:
    """Run a universal screenshot+AX multi-step loop across any desktop or browser app."""
    return await VisualActionExecutor(
        visual_planner=visual_planner, config=config, adapter=adapter, change_gate=change_gate, telemetry=telemetry, emit=emit, outcome_ledger=outcome_ledger,
        whyline_log=whyline_log, epoch_guard=epoch_guard, gate_check=gate_check, win_native_rpc=win_native_rpc, speculative_capture=speculative_capture,
        visual_redactor=visual_redactor, keyframe_ring=keyframe_ring, mog_grounder=mog_grounder, desktop_gbuffer=desktop_gbuffer, escalation=escalation, browser_bridge=browser_bridge, brain=brain, icon_cache=icon_cache, workflow_store=workflow_store,
    ).run(goal, probe, mode=mode, max_steps=max_steps, observe_fn=observe_fn, abort_check=abort_check, human_approved=human_approved, task_id=task_id, epoch=epoch, continuation=continuation, wall_clock_limit_s=wall_clock_limit_s)


__all__ = ["VisualActionExecutor", "click_point", "drag_points", "focus_browser_tab", "log_diag", "move_pointer", "press_hotkey", "run_visual_task", "scroll_with_focus_restore", "slow_scroll"]
