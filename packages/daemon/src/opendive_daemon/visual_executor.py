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
from opendive_daemon import icon_cache as _ic
from opendive_daemon import noca_controls as _nc
from opendive_daemon import red_binding as _rb
from opendive_daemon import task_continuation as _tc
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v37_runtime_wiring as _v37
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon import verification as _ver
from opendive_daemon import visual_actions as _va
from opendive_daemon import writing_style as _ws
from opendive_daemon.agent_backends import AgentRunResult, ObservationSnapshot
from opendive_daemon.diag_log import log_diag
from opendive_daemon.human_tone import format_friendly_error, format_seeing_status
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

_POINTER_VERIFY_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click", "drag", "type"})
_RECROP_CLICK_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click"})
_NAV_ACTIONS: frozenset[str] = frozenset({"open_url", "focus_tab", "open_app", "focus_app", "window_manage"})
_FOCUS_SHIFT_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click", "drag", "press", "type", "open_url", "focus_tab", "open_app", "focus_app", "window_manage"})
_ENTER_KEYS: frozenset[str] = frozenset({"enter", "return"})
_extract_question_options = _v38.extract_question_options


def _check_run_budget(
    *, step_idx: int, model_requests_used: int, max_model_requests: int, run_started: float, wall_clock_limit_s: float, history: list[str]
) -> AgentRunResult | None:
    if max_model_requests > 0 and model_requests_used >= max_model_requests:
        return AgentRunResult(status="max_steps_exhausted", message=f"Paused after reaching the AI request budget ({model_requests_used}/{max_model_requests} calls, {step_idx - 1} steps completed)", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
    if wall_clock_limit_s > 0 and (time.monotonic() - run_started) >= wall_clock_limit_s:
        return AgentRunResult(status="max_steps_exhausted", message=f"Paused after reaching the {int(wall_clock_limit_s // 60)}-minute run limit ({step_idx - 1} steps completed)", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
    return None


def _sanitize_step_for_reply(step: VisualPlanStep, goal: str, active_app: str) -> VisualPlanStep:
    if step.action == "type" and step.text and _ws.is_reply_or_writing_context(goal, active_app, step.label):
        cleaned = _ws.sanitize_reply_text(step.text)
        if cleaned != step.text:
            return step.model_copy(update={"text": cleaned})
    return step


def _resolve_enter_focus_xy(
    step: VisualPlanStep, logical_xy: tuple[float, float] | None, typed_focus: list[tuple[float, float] | None], b_idx: int
) -> tuple[float, float] | None:
    if logical_xy is None and typed_focus[0] is not None:
        if step.action == "type":
            return typed_focus[0]
        if b_idx == 0 and step.action == "press" and (step.text or "").strip().lower() in _ENTER_KEYS:
            return typed_focus[0]
    return logical_xy


def _should_verify_step_action(step: VisualPlanStep, goal: str, has_trailing_done: bool) -> bool:
    if step.action in _POINTER_VERIFY_ACTIONS or step.action == "open_url":
        return True
    return step.action == "press" and ((step.text or "").strip().lower() in _ENTER_KEYS or "[RETRY:" in goal or has_trailing_done)


def _record_enter_hint_and_typed_focus(
    step: VisualPlanStep, logical_xy: tuple[float, float] | None, last_batch_click_xy: tuple[float, float] | None,
    typed_focus: list[tuple[float, float] | None], changed: bool, history: list[str],
) -> None:
    if not changed and ((step.action == "type" and step.submit) or (step.action == "press" and (step.text or "").strip().lower() in _ENTER_KEYS)):
        history.append("[ENTER DID NOT SUBMIT: re-click inside the search/URL input and press Enter, or click the visible Search/magnifying-glass/Go button directly!]")
    if step.action == "type":
        typed_focus[0] = logical_xy if logical_xy is not None else (last_batch_click_xy or typed_focus[0])
    elif step.action in {"click", "double_click"} and logical_xy is not None:
        typed_focus[0] = logical_xy
    elif step.action in _NAV_ACTIONS:
        typed_focus[0] = None


class VisualActionExecutor:
    """Verified Vision+Native-OS loop with ROI ChangeGate, bounded native recrop, and epoch gates."""

    def __init__(
        self, *, visual_planner: VisualPlannerClient, config: OpenDiveConfig, adapter: OSAdapter | None = None, change_gate: _vh.ChangeGate | None = None,
        telemetry: LatencyLogger | None = None, emit: Callable[[Any], None] | None = None, outcome_ledger: _ver.OutcomeLedger | None = None,
        whyline_log: _ver.WhylineLog | None = None, epoch_guard: Callable[[], bool] | None = None, gate_check: Callable[[VisualPlanStep | None, int], Any] | None = None,
        capture_fn: Callable[[ScreenRect | None], _vt.CapturedWindow] | None = None, action_runner: Callable[..., tuple[bool, str]] | None = None,
        win_native_rpc: WinNativeRpcClient | None = None, speculative_capture: SpeculativeCaptureBuffer | None = None, visual_redactor: Any | None = None,
        keyframe_ring: Any | None = None, mog_grounder: Any | None = None, desktop_gbuffer: Any | None = None, escalation: Any | None = None,
        browser_bridge: Any | None = None, brain: Any | None = None, icon_cache: Any | None = None, stencil_capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None, max_recrop_retries: int = 1, roi_size: int = _vh.DEFAULT_ROI_SIZE,
        batch_delay_s: float = 0.05, step_delay_s: float = 0.08,
    ) -> None:
        self.visual_planner, self.config, self.adapter, self.brain, self.icon_cache = visual_planner, config, adapter, brain, icon_cache
        self.change_gate, self.telemetry, self._emit = change_gate or _vh.ChangeGate(), telemetry or LatencyLogger(None), emit or (lambda _evt: None)
        self.outcome_ledger, self.whyline_log = outcome_ledger if outcome_ledger is not None else _ver.OutcomeLedger(), whyline_log if whyline_log is not None else _ver.WhylineLog()
        self.epoch_guard, self.gate_check, self.win_native_rpc, self.speculative_capture, self.visual_redactor = epoch_guard, gate_check, win_native_rpc, speculative_capture, visual_redactor
        self.keyframe_ring, self.mog_grounder, self.desktop_gbuffer, self.escalation, self.browser_bridge, self._stencil_capture_fn = keyframe_ring, mog_grounder, desktop_gbuffer, escalation, browser_bridge, stencil_capture_fn
        self.last_mog_marks, self.last_temporal_frames = (), []
        self._run_model_requests = 0
        self._capture_fn, self._action_runner = capture_fn or capture_active_window_ram, action_runner or _va.execute_visual_action
        self.max_recrop_retries, self.roi_size, self.batch_delay_s, self.step_delay_s = max(0, int(max_recrop_retries)), max(16, int(roi_size)), max(0.0, float(batch_delay_s)), max(0.0, float(step_delay_s))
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

    def _plan_step(self, goal: str, *, frame_bytes: bytes, history: list[str], active_app: str, image_mime: str, transform: _vt.LetterboxTransform, temporal_frames: list[Any] | None = None, media_resolution: str | None = None, browser_tab: tuple[str, str] = ("", ""), prefer_escalation: bool = False) -> Any:
        self._run_model_requests += 1
        ax_ctx = _gl.format_gbuffer_for_vlm(self.adapter, self.desktop_gbuffer, self.escalation, transform=transform)
        pref_browser = _va.resolve_effective_browser().name
        header_lines = [f"Default Browser: {pref_browser}"] if pref_browser else []
        if browser_tab[0] or browser_tab[1]:
            header_lines.append(f"Live Browser Tab: {browser_tab[0][:80]} | URL: {browser_tab[1][:140]}".strip(" |"))
        if style_block := _ws.format_style_for_planner(goal=goal, active_app=active_app):
            header_lines.append(style_block)
        if header_lines:
            ax_ctx = "\n".join([*header_lines, ax_ctx]).strip()
        kw: dict[str, Any] = {"screenshot_png": frame_bytes, "ax_text": ax_ctx, "history": list(history), "active_app": active_app, "image_mime": image_mime}
        if self._supports_content_bounds:
            kw["content_bounds"] = _vt.content_bounds_normalized(transform)
        if media_resolution is not None and self._supports_media_resolution:
            kw["media_resolution"] = media_resolution
        if prefer_escalation and self._supports_prefer_escalation:
            kw["prefer_escalation"] = True
        if temporal_frames and len(temporal_frames) >= 2:
            kw["temporal_frames" if self._supports_temporal_frames else "history"] = temporal_frames if self._supports_temporal_frames else [f"[Temporal context: {len(temporal_frames)} keyframes]", *kw["history"]]
        return self.visual_planner.plan_visual_step(goal, **kw)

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
        self.last_mog_marks, self.last_temporal_frames = (), []
        verified_major_clicks: dict[str, int] = {}
        last_verified_label, prev_step_was_major_click, prev_nav_action = "", False, False
        typed_focus: list[tuple[float, float] | None] = [None]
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
            if res.status == "needs_confirmation" and res.continuation is None:
                res.continuation = _tc.VisualContinuationState(
                    goal=goal, plan_steps=plan_tracker.steps, plan_current_step=plan_tracker.current_step,
                    plan_llm_owned=plan_tracker.llm_owned, working_memory_notes=working_memory.notes,
                    history=tuple(history[-_tc.MAX_CONTINUATION_HISTORY:]), steps_taken=max(0, cur_step_idx - 1),
                    max_steps=max_steps, model_requests_used=self._run_model_requests, max_model_requests=max_model_requests,
                    started_monotonic=run_started, wall_clock_limit_s=wall_clock_limit_s,
                    trigger_source=probe.trigger_source, batch_goal=batch_goal,
                )
            return res

        try:
            step_idx = (continuation.steps_taken + 1) if continuation is not None else 1
            total_turns, pivot_grants, max_pivot_grants, consecutive_pivots = 0, 0, (4 if max_steps >= 4 else 0), 0
            while step_idx <= max_steps and total_turns < (max_steps + max_pivot_grants):
                if (budget_stop := _check_run_budget(step_idx=step_idx, model_requests_used=self._run_model_requests, max_model_requests=max_model_requests, run_started=run_started, wall_clock_limit_s=wall_clock_limit_s, history=history)) is not None:
                    return budget_stop
                total_turns += 1
                pivot_blocked = False
                if (veto := self._check_control_gates(step=None, step_idx=step_idx, task_id=resolved_task_id, epoch=epoch, abort_check=abort_check, history=history)) is not None:
                    return veto
                if (bf_msg := _v38.check_live_blindfold_and_purge(probe, config=self.config, adapter=self.adapter, keyframe_ring=self.keyframe_ring, desktop_gbuffer=self.desktop_gbuffer, visual_redactor=self.visual_redactor)[0]) is not None:
                    return AgentRunResult(status="blocked", message=bf_msg, tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                if (switched_app := self._switched_away_app(step_idx=step_idx, expected_app=expected_app, prev_nav_action=prev_nav_action, goal=goal)) is not None:
                    return AgentRunResult(status="ok", message=f"Paused - you switched to {switched_app}", tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                prev_nav_action, step_pre_app, step_may_shift = False, "", False
                t_step = time.perf_counter()
                live_hud_app = self._active_app_name() or probe.active_app
                hud_detail = plan_tracker.format_hud_detail(step_idx) or format_seeing_status(live_hud_app, utterance=goal, step_index=step_idx)
                self._emit(_ev.StatusUpdateEvent(phase="seeing", detail=hud_detail, step_index=step_idx, total_steps=max_steps))
                prefetched = (await self.speculative_capture.consume_fresh_async() if hasattr(self.speculative_capture, "consume_fresh_async") else self.speculative_capture.consume_fresh()) if (total_turns == 1 and self.speculative_capture is not None) else None
                if prefetched is not None:
                    captured, base_img = prefetched.captured, prefetched.base_img
                    self.last_mog_marks = tuple(prefetched.mog_marks) if prefetched.mog_marks else _v36.ground_and_overlay_v36(base_img, self.mog_grounder)[1]
                else:
                    captured, base_img = self._capture_screen()
                self.change_gate.check(base_img, window_bounds=captured.window_bounds)
                state_token = _nc.capture_state_token(step_index=step_idx, adapter=self.adapter, fallback_app=probe.active_app or "", desktop_gbuffer=self.desktop_gbuffer, bounds=captured.window_bounds)
                _v38.emit_action_animation(self._emit, "seeing", window_bounds=captured.window_bounds, label=probe.active_app or "screen", target_id="vis-seeing", step_index=step_idx, total_steps=max_steps)
                fov = _v37.prepare_foveated_step_frame(base_img, captured, self.config, escalation=self.escalation, encode_fn=self._encode_frame) if total_turns == 1 else None
                media_res: str | None = "low"
                if fov is not None:
                    frame_bytes, image_mime, transform = fov
                elif prefetched is not None:
                    frame_bytes, image_mime, transform = prefetched.frame_bytes, prefetched.image_mime, prefetched.transform
                else:
                    vlm_src, marks = _v36.ground_and_overlay_v36(base_img, self.mog_grounder)
                    self.last_mog_marks = marks or self.last_mog_marks
                    padded, transform = _vt.letterbox_pad_image(vlm_src, canvas_size=self.config.vision.letterbox_size, window_bounds=captured.window_bounds)
                    frame_bytes, image_mime = self._encode_frame(_vh.annotate_letterbox_for_vlm(padded, transform))
                t_frames = _v36.select_temporal_frames_v36(self.keyframe_ring, goal) if total_turns == 1 else []
                self.last_temporal_frames = t_frames if len(t_frames) >= 2 else self.last_temporal_frames
                live_app = state_token.active_app or probe.active_app
                live_tab, _ = await asyncio.gather(
                    _va.fetch_live_browser_tab(self.browser_bridge, safety=self.config.safety, probe=probe),
                    _gl.refresh_gbuffer_for_visual_step(
                        gbuffer=self.desktop_gbuffer, probe=probe, active_app=live_app or "",
                        config=self.config, adapter=self.adapter, win_native_rpc=self.win_native_rpc,
                        browser_bridge=self.browser_bridge,
                        visual_redactor_ready=bool(self.visual_redactor is not None and getattr(self.visual_redactor, "ready", False)),
                    ),
                )
                obs_ms, t_inf0 = (time.perf_counter() - t_step) * 1000.0, time.perf_counter()
                try:
                    rendered_hist = plan_tracker.inject_into_history(step_ledger.render_history(history), working_memory=working_memory)
                    outcome = await self._plan_step(goal, frame_bytes=frame_bytes, history=rendered_hist, active_app=live_app, image_mime=image_mime, transform=transform, temporal_frames=t_frames if len(t_frames) >= 2 else None, media_resolution=media_res, browser_tab=live_tab, prefer_escalation=(consecutive_pivots > 0 or brain_state.veto_pending_action))
                except Exception as exc:
                    return AgentRunResult(status="error", message=format_friendly_error(scrub_secrets(f"Visual planner failed: {exc}")), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                batch = outcome.steps if outcome.steps else (outcome.step,)
                if batch[0].plan or batch[0].plan_step is not None:
                    plan_tracker.adopt_llm_plan(batch[0].plan, batch[0].plan_step)
                log_diag(f"visual_step: step={step_idx} obs_ms={obs_ms:.0f} inf_ms={inf_ms:.0f} kb={len(frame_bytes)//1024} provider={outcome.provider} act={batch[0].action}")
                recrop_used, zoom_used, cur_img, cur_bounds, post_click_settle, post_url_settle = 0, 0, base_img, captured.window_bounds, False, False
                batch_prior_actions: list[str] = []
                last_batch_click_xy: tuple[float, float] | None = None

                for b_idx, raw_step in enumerate(batch):
                    step, active_transform = raw_step, transform
                    if step.plan or step.plan_step is not None:
                        plan_tracker.adopt_llm_plan(step.plan, step.plan_step)
                    if step.memo:
                        working_memory.add(step.memo, source_app=self._active_app_name() or probe.active_app or "")
                    if (veto := self._check_control_gates(step=step, step_idx=step_idx, task_id=resolved_task_id, epoch=epoch, abort_check=abort_check, history=history)) is not None:
                        return veto
                    if step.action == "remember":
                        note_txt = (step.text or step.memo or step.label or "").strip()
                        working_memory.add(note_txt, source_app=self._active_app_name() or probe.active_app or "")
                        desc = f"Remembered: {note_txt[:120]}" if note_txt else "Remembered note"
                        history.append(desc)
                        step_ledger.record(step_index=step_idx, obs_id=state_token.state_id, action="remember", label=step.label or "memo", outcome=desc, changed=True)
                        batch_prior_actions.append("remember")
                        continue
                    if step.action == "research":
                        await _br.execute_research_action(brain=self.brain, query=step.text or step.label or goal, state=brain_state, working_memory=working_memory, history=history, step_ledger=step_ledger, obs_id=state_token.state_id, step_index=step_idx, emit=self._emit, max_steps=max_steps)
                        batch_prior_actions.append("research")
                        break
                    if step.action == "run_cli":
                        await _br.execute_cli_action(command=step.text or step.label or "", state=brain_state, working_memory=working_memory, history=history, step_ledger=step_ledger, obs_id=state_token.state_id, step_index=step_idx, emit=self._emit, max_steps=max_steps)
                        batch_prior_actions.append("run_cli")
                        break
                    if step.action == "zoom":
                        z_step, active_transform, zoom_used, z_err = await _nc.handle_zoom_action(goal=goal, step=step, zoom_used=zoom_used, base_img=cur_img, active_transform=active_transform, window_bounds=cur_bounds or captured.window_bounds, canvas_size=self.config.vision.letterbox_size, encode_fn=self._encode_frame, plan_fn=self._plan_step, history=history, rendered_history=rendered_hist, active_app=self._active_app_name() or probe.active_app)
                        if z_err is not None:
                            return AgentRunResult(status="error", message=scrub_secrets(z_err), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                        if z_step is None:
                            break
                        step = z_step
                    if step.action == "done":
                        ev_veto = (
                            plan_tracker.check_premature_batch_done(step_index=step_idx, max_steps=max_steps, prior_batch_actions=batch_prior_actions, reported_plan_step=step.plan_step)
                            or step_ledger.check_done_evidence(step_index=step_idx, max_steps=max_steps)
                        )
                        if ev_veto is None:
                            if b_idx > 0 and self.brain is not None and self.batch_delay_s > 0:
                                # Allow page/video navigation from the preceding click in this batch to finish rendering before Assessor checks.
                                await asyncio.sleep(0.55)
                                _settle_cap, cur_img = self._capture_screen()
                                cur_bounds = _settle_cap.window_bounds
                            assess_bytes, assess_mime = (self._encode_frame(cur_img) if b_idx > 0 else (frame_bytes, image_mime))
                            assess = await _br.maybe_assess_done(brain=self.brain, goal=goal, plan_tracker=plan_tracker, working_memory=working_memory, history=history, active_app=self._active_app_name() or probe.active_app or "", frame_bytes=assess_bytes, image_mime=assess_mime, step_index=step_idx, max_steps=max_steps, state=brain_state, emit=self._emit)
                            if assess.unverified_message is not None:
                                return AgentRunResult(
                                    status="ask_user",
                                    message=assess.unverified_message,
                                    tier=ExecutionTier.TIER3A,
                                    steps_taken=step_idx,
                                    history=history,
                                    question_options=("Try again", "I'll take over", "Cancel"),
                                )
                            ev_veto = assess.veto_note
                        if ev_veto is not None:
                            history.append(ev_veto)
                            break
                    if (term := self._terminal_step_result(step, step_idx, history)) is not None:
                        return term
                    if (bf_batch := _v38.check_live_blindfold_and_purge(probe, config=self.config, adapter=self.adapter, keyframe_ring=self.keyframe_ring, desktop_gbuffer=self.desktop_gbuffer, visual_redactor=self.visual_redactor)[0]) is not None:
                        return AgentRunResult(status="blocked", message=bf_batch, tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                    if step.action == "wait":
                        prev_step_was_major_click = False
                        await asyncio.sleep(0.5)
                        history.append("Waited 0.5s for UI")
                        if (wait_app := self._active_app_name()) and "opendive" not in wait_app.lower():
                            expected_app = wait_app
                        continue
                    if step.action == "scroll" and prev_step_was_major_click and max(verified_major_clicks.values(), default=0) >= 2:
                        return AgentRunResult(status="ok", message=f"Completed: {last_verified_label}", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history)
                    if step.action in _RECROP_CLICK_ACTIONS and (lbl := (step.label or "").strip()) and verified_major_clicks.get(f"{step.action}:{lbl.lower()}", 0) >= 2:
                        return AgentRunResult(status="ok", message=f"Completed: {lbl}", tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history)
                    prev_step_was_major_click = False

                    logical_xy: tuple[float, float] | None = None
                    if step.x is not None and step.y is not None:
                        try:
                            pt = _vt.unmap_normalized_point(step.x, step.y, active_transform, strict_content_bounds=True)
                            logical_xy = (pt.x, pt.y)
                        except _vt.OutOfContentBoundsError as exc:
                            min_nx, min_ny, max_nx, max_ny = _vt.content_bounds_normalized(active_transform)
                            dx_oob = max(0.0, min_nx - step.x, step.x - max_nx)
                            dy_oob = max(0.0, min_ny - step.y, step.y - max_ny)
                            if max(dx_oob, dy_oob) <= 30.0 and step.action in {"type", "click", "double_click"}:
                                cx = min(max(step.x, min_nx + 1.0), max_nx - 1.0)
                                cy = min(max(step.y, min_ny + 1.0), max_ny - 1.0)
                                pt = _vt.unmap_normalized_point(cx, cy, active_transform, strict_content_bounds=True)
                                logical_xy = (pt.x, pt.y)
                            else:
                                self._record_oob(exc, resolved_task_id, epoch, step_idx, recrop_used)
                                if recrop_used >= self.max_recrop_retries:
                                    history.append(f"Rejected out-of-content point ({exc.norm_x:.1f}, {exc.norm_y:.1f})")
                                    break
                                recrop_used += 1
                                if (veto := self._check_control_gates(step=step, step_idx=step_idx, task_id=resolved_task_id, epoch=epoch, abort_check=abort_check, history=history)) is not None:
                                    return veto
                                try:
                                    step, active_transform = await self._request_native_recrop(goal=goal, probe=probe, base_img=cur_img, norm_x=step.x, norm_y=step.y, transform=active_transform, history=history, reason_note="Previous point landed in letterbox padding; zoomed native 2x2 content quadrant.", window_bounds=cur_bounds)
                                except Exception as exc_rec:
                                    return AgentRunResult(status="error", message=scrub_secrets(f"Visual planner failed during recrop: {exc_rec}"), tier=ExecutionTier.TIER3A, steps_taken=step_idx - 1, history=history)
                                if (term := self._terminal_step_result(step, step_idx, history)) is not None:
                                    return term
                                if step.x is not None and step.y is not None:
                                    try:
                                        pt = _vt.unmap_normalized_point(step.x, step.y, active_transform, strict_content_bounds=True)
                                        logical_xy = (pt.x, pt.y)
                                    except _vt.OutOfContentBoundsError as exc2:
                                        self._record_oob(exc2, resolved_task_id, epoch, step_idx, recrop_used)
                                        history.append(f"Rejected recropped out-of-content point ({exc2.norm_x:.1f}, {exc2.norm_y:.1f})")
                                        break

                    logical_xy = _resolve_enter_focus_xy(step, logical_xy, typed_focus, b_idx)
                    step = _sanitize_step_for_reply(step, goal, probe.active_app or self._active_app_name())
                    end_xy = _v38.unmap_drag_end(step, active_transform)
                    pending_xy = logical_xy if logical_xy is not None else ((last_batch_click_xy or typed_focus[0]) if step.action in {"type", "press"} else None)
                    focus_xy = end_xy if (step.action == "drag" and end_xy is not None) else pending_xy
                    target_bounds = ScreenRect(x=focus_xy[0] - 18.0, y=focus_xy[1] - 18.0, width=36.0, height=36.0) if focus_xy is not None else None
                    _v38.emit_action_animation(self._emit, step.action, bounds=target_bounds, logical_xy=focus_xy, arrow_from=logical_xy if step.action == "drag" else None, window_bounds=cur_bounds, label=(step.text or step.label or step.action) if step.action == "window_manage" else (step.label or step.text or step.action), direction=step.direction, target_id=f"vis-{step_idx}-{b_idx}", step_index=step_idx, total_steps=max_steps, dry_run=(mode == ExecutionMode.DRY_RUN))
                    for early in (self._check_safety(step, probe=probe, step_idx=step_idx, mode=mode, human_approved=human_approved, history=history, target_bounds=target_bounds, logical_xy=pending_xy, end_xy=end_xy), self._check_control_gates(step=step, step_idx=step_idx, task_id=resolved_task_id, epoch=epoch, abort_check=abort_check, history=history)):
                        if early is not None:
                            return _with_cont(early, step_idx)

                    if (stale_msg := _nc.verify_state_token_fresh(state_token, action=step.action, adapter=self.adapter, desktop_gbuffer=self.desktop_gbuffer, prior_batch_shifted_focus=step_may_shift)) is not None:
                        history.append(stale_msg)
                        break
                    if (pivot_msg := step_ledger.check_repeated_action_pivot(step, logical_xy)) is not None:
                        self._emit(_ev.StatusUpdateEvent(phase="thinking", detail="Trying a different approach…", step_index=step_idx, total_steps=max_steps))
                        history.append(pivot_msg)
                        if (replan_note := await _br.maybe_replan_stuck(brain=self.brain, goal=goal, working_memory=working_memory, history=history, active_app=self._active_app_name() or probe.active_app or "", frame_bytes=frame_bytes, image_mime=image_mime, step_index=step_idx, max_steps=max_steps, state=brain_state, emit=self._emit)) is not None:
                            history.append(replan_note)
                        pivot_blocked = True
                        break
                    if logical_xy is not None and (sv := _v37.verify_visual_click_stencil(cur_img, logical_xy, action=step.action, window_bounds=cur_bounds, config=self.config, win_native_rpc=self.win_native_rpc, capture_fn=self._stencil_capture_fn)) is not None and not sv.passed:
                        history.append(f"[STENCIL DRIFT (l1={sv.l1_drift:.2f}): target shifted before click - re-planning]")
                        break
                    self._emit(_ev.StatusUpdateEvent(phase="acting", detail=f"{step.action.replace('_', ' ').title()} {step.label or step.text or ''}".strip(), step_index=step_idx, total_steps=max_steps))
                    if step.action in _FOCUS_SHIFT_ACTIONS and not step_may_shift:
                        step_pre_app, step_may_shift = self._active_app_name(), True
                    t_disp0 = time.perf_counter()
                    if step.action == "open_url" and self._action_runner is _va.execute_visual_action and self.browser_bridge is not None:
                        ok, desc = await _va.execute_open_url_turbo(step.text or "", browser_bridge=self.browser_bridge, adapter=self.adapter, safety=self.config.safety, probe=probe, steal_focus=(step_idx < 2 or "[CO-WORK MODE:" not in goal))
                    else:
                        run_kw: dict[str, Any] = {"logical_xy": logical_xy, "adapter": self.adapter, "abort_check": abort_check, **({"end_xy": end_xy} if step.action == "drag" else {})}
                        ok, desc = await asyncio.to_thread(self._action_runner, step, **run_kw)
                    disp_ms = (time.perf_counter() - t_disp0) * 1000.0
                    self.telemetry.log(stage="visual_step", utterance=goal, tier=ExecutionTier.TIER3A.value, total_ms=(time.perf_counter() - t_step) * 1000.0, observation_ms=obs_ms if b_idx == 0 else 0.0, inference_ms=inf_ms if b_idx == 0 else 0.0, dispatch_ms=disp_ms, exec_ms=disp_ms)
                    history.append(desc)
                    human_approved = False
                    if not ok:
                        self.outcome_ledger.record(_ver.OutcomeCode.TOOL_ERROR, task_id=resolved_task_id, epoch=epoch, step_index=step_idx, component="visual_executor", detail=desc)
                        self.whyline_log.record(task_id=resolved_task_id, epoch=epoch, step_index=step_idx, component="visual_executor", outcome=_ver.OutcomeCode.TOOL_ERROR, reason_code=_ver.WhylineReasonCode.UNKNOWN, evidence_fields={"action": step.action})
                        return AgentRunResult(status="error", message=desc, tier=ExecutionTier.TIER3A, steps_taken=step_idx, history=history)

                    step_changed, step_major = False, False
                    step_sig = _nc.action_signature(step, logical_xy)
                    has_trailing_done = b_idx + 1 < len(batch) and batch[b_idx + 1].action == "done"
                    if _should_verify_step_action(step, goal, has_trailing_done):
                        if self.batch_delay_s > 0:
                            await asyncio.sleep(max(self.batch_delay_s, 0.55) if (step.action == "open_url" or (has_trailing_done and step.action in _RECROP_CLICK_ACTIONS)) else (max(self.batch_delay_s, 0.16) if has_trailing_done else self.batch_delay_s))
                        before_click_img, before_click_bounds = cur_img, cur_bounds
                        after_cap, after_img = self._capture_screen()
                        changed, major_jump, note = self._verify_and_record(before_img=cur_img, after_cap=after_cap, after_img=after_img, logical_xy=logical_xy, task_id=resolved_task_id, epoch=epoch, step_idx=step_idx, recrop_attempt=recrop_used)
                        if changed and self.icon_cache is not None and logical_xy is not None and step.action in _RECROP_CLICK_ACTIONS:
                            _ic.maybe_learn_verified_icon_click(
                                self.icon_cache, app_id=step_pre_app or probe.active_app or "",
                                label=step.label or "", before_img=before_click_img, logical_xy=logical_xy,
                                window_bounds=(before_click_bounds.x, before_click_bounds.y, before_click_bounds.width, before_click_bounds.height) if before_click_bounds is not None else None,
                                gbuffer_elements=self.desktop_gbuffer.snapshot().elements if self.desktop_gbuffer is not None else (),
                            )
                        history[-1] = f"{history[-1]} {note}"
                        cur_img, cur_bounds = after_img, after_cap.window_bounds
                        hit_major, hit_lbl = self._record_major_click(step, "", major_jump, verified_major_clicks, history)
                        if hit_major:
                            prev_step_was_major_click, last_verified_label = True, hit_lbl
                        elif not changed and step.action in _RECROP_CLICK_ACTIONS and step.x is not None and step.y is not None and recrop_used < self.max_recrop_retries:
                            recrop_used += 1
                            early, cur_img, cur_bounds, rec_changed, rec_hit, rec_lbl = await self._try_recrop_after_miss(goal=goal, probe=probe, step=step, active_transform=active_transform, cur_img=cur_img, cur_bounds=cur_bounds, step_idx=step_idx, mode=mode, human_approved=human_approved, task_id=resolved_task_id, epoch=epoch, recrop_attempt=recrop_used, abort_check=abort_check, history=history, verified_major_clicks=verified_major_clicks)
                            if early is not None:
                                return _with_cont(early, step_idx)
                            changed = changed or rec_changed
                            if rec_hit:
                                prev_step_was_major_click, last_verified_label = True, rec_lbl
                        step_changed, step_major = changed, major_jump
                        if step.action in _RECROP_CLICK_ACTIONS:
                            post_click_settle = True
                        if has_trailing_done and (not changed or (self.brain is None and plan_tracker.is_multi_step and step.action in _RECROP_CLICK_ACTIONS and not major_jump)):
                            if changed and not major_jump:
                                history.append("[VERIFY: click caused only a small local change, not a page/video transition - inspect screen before done]")
                            step_ledger.record(step_index=step_idx, obs_id=state_token.state_id, action=step.action, label=step.label or step.text or "", outcome=history[-1], changed=step_changed, major_jump=step_major, sig=step_sig)
                            break
                    elif b_idx + 1 < len(batch) and self.batch_delay_s > 0:
                        await asyncio.sleep(max(self.batch_delay_s, 0.35) if step.action in {"focus_app", "open_app"} else self.batch_delay_s)
                    app_shifted = bool(step_may_shift and step_pre_app and (now_app := self._active_app_name()) and now_app.lower() != step_pre_app.lower())
                    if step_changed or app_shifted:
                        _br.mark_post_veto_progress(brain_state)
                    step_ledger.record(step_index=step_idx, obs_id=state_token.state_id, action=step.action, label=step.label or step.text or "", outcome=history[-1], changed=step_changed or app_shifted, major_jump=step_major, sig=step_sig)
                    post_tab = await _va.fetch_live_browser_tab(self.browser_bridge, safety=self.config.safety, probe=probe) if (step.action in {"open_url", "type", "press"} or not (step_changed or app_shifted)) else ("", "")
                    if (diag := _va.build_screen_diagnosis_note(action=step.action, desc=desc, changed=step_changed or app_shifted, goal=goal, live_url=post_tab[1], live_title=post_tab[0])) is not None:
                        history.append(diag)
                    _record_enter_hint_and_typed_focus(step, logical_xy, last_batch_click_xy, typed_focus, step_changed or app_shifted, history)
                    batch_prior_actions.append(step.action)
                    if step.action in {"click", "double_click"} and logical_xy is not None:
                        last_batch_click_xy = logical_xy
                    post_url_settle = post_url_settle or (step.action == "open_url")
                    prev_nav_action = prev_nav_action or (step.action in _NAV_ACTIONS)
                if self.step_delay_s > 0 and step_idx < max_steps and not pivot_blocked:
                    settle = max(self.step_delay_s, 0.25) if post_url_settle else (max(self.step_delay_s, 0.32) if prev_nav_action else (max(self.step_delay_s, 0.18) if post_click_settle else self.step_delay_s))
                    await asyncio.sleep(settle)
                if step_may_shift and (post_app := self._active_app_name()) and "opendive" not in post_app.lower() and (prev_nav_action or (step_pre_app and post_app.lower() != step_pre_app.lower())):
                    expected_app = post_app
                if pivot_blocked:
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
            return AgentRunResult(status="max_steps_exhausted", message=f"Exhausted max visual steps ({max_steps}) without completing goal", tier=ExecutionTier.TIER3A, steps_taken=max_steps, history=history, whyline_receipt=exhausted_receipt)
        finally:
            self._emit(_ev.OverlayClearEvent(target_id=None))


async def run_visual_task(
    goal: str, probe: ContextProbe, *, visual_planner: VisualPlannerClient, config: OpenDiveConfig, mode: ExecutionMode, max_steps: int,
    observe_fn: Callable[[ContextProbe], Awaitable[ObservationSnapshot]], adapter: OSAdapter | None, change_gate: _vh.ChangeGate,
    telemetry: LatencyLogger, emit: Callable[[Any], None], abort_check: Callable[[], bool] | None = None, human_approved: bool = False,
    outcome_ledger: _ver.OutcomeLedger | None = None, whyline_log: _ver.WhylineLog | None = None, epoch_guard: Callable[[], bool] | None = None,
    gate_check: Callable[[VisualPlanStep | None, int], Any] | None = None, win_native_rpc: WinNativeRpcClient | None = None,
    speculative_capture: SpeculativeCaptureBuffer | None = None, visual_redactor: Any | None = None, keyframe_ring: Any | None = None,
    mog_grounder: Any | None = None, desktop_gbuffer: Any | None = None, escalation: Any | None = None, browser_bridge: Any | None = None, brain: Any | None = None, icon_cache: Any | None = None, task_id: str | None = None, epoch: int = 0,
    continuation: _tc.VisualContinuationState | None = None, wall_clock_limit_s: float = _tc.DEFAULT_WALL_CLOCK_LIMIT_S,
) -> AgentRunResult:
    """Run a universal screenshot+AX multi-step loop across any desktop or browser app."""
    return await VisualActionExecutor(
        visual_planner=visual_planner, config=config, adapter=adapter, change_gate=change_gate, telemetry=telemetry, emit=emit, outcome_ledger=outcome_ledger,
        whyline_log=whyline_log, epoch_guard=epoch_guard, gate_check=gate_check, win_native_rpc=win_native_rpc, speculative_capture=speculative_capture,
        visual_redactor=visual_redactor, keyframe_ring=keyframe_ring, mog_grounder=mog_grounder, desktop_gbuffer=desktop_gbuffer, escalation=escalation, browser_bridge=browser_bridge, brain=brain, icon_cache=icon_cache,
    ).run(goal, probe, mode=mode, max_steps=max_steps, observe_fn=observe_fn, abort_check=abort_check, human_approved=human_approved, task_id=task_id, epoch=epoch, continuation=continuation, wall_clock_limit_s=wall_clock_limit_s)


__all__ = ["VisualActionExecutor", "click_point", "drag_points", "focus_browser_tab", "move_pointer", "press_hotkey", "run_visual_task", "scroll_with_focus_restore", "slow_scroll"]
