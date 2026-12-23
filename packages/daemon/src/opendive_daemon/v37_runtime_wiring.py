"""OpenDive v3.7/v3.8 System-1 Live Desktop G-Buffer, Direct-Hit, Spatial Anchor & Foveated Escalation wiring."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from PIL import Image

from opendive_daemon import desktop_gbuffer as _dg
from opendive_daemon import fastpath_guards as _fg
from opendive_daemon import red_binding as _rb
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferElement, GBufferSnapshot
from opendive_daemon.diag_log import log_diag
from opendive_daemon.direct_hit_resolver import DirectHitResolver, parse_direct_click_intent
from opendive_daemon.speculative_capture import capture_via_win_rpc
from opendive_mcp import foveated_escalation as _fe
from opendive_mcp import system1_grounded_planner as _s1
from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.codex_app_server import warm_start_codex_client
from opendive_mcp.foveated_escalation import EscalationDecision
from opendive_mcp.pixel_stencil_guard import StencilVerification, verify_pre_click_stencil
from opendive_mcp.system1_grounded_planner import System1GroundedPlanner
from opendive_mcp.visual_planner import VisualPlannerClient, resolve_vision_planner_endpoint
from opendive_os.base import OSAdapter
from opendive_os.native_actions import click_point, press_hotkey, scroll_with_focus_restore
from opendive_os.native_ocr import scan_screen_native_ocr
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect
from opendive_router import safety_gate as _sg

GBUFFER_STALE_S = 1.5
_DIRECT_CLICK_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click"})
_TERMINAL_UIA_DENIAL_CODES: frozenset[str] = frozenset({"blindfold_blocked", "no_permission", "element_disabled", "uia_timeout", "perm_denied"})
_BLOCKED_UIA_CODES: frozenset[str] = frozenset({"blindfold_blocked", "no_permission", "perm_denied"})


def _get_open_windows(adapter: OSAdapter | None) -> list[str]:
    fn = getattr(adapter, "list_open_windows", None) if adapter is not None else None
    if not callable(fn):
        return []
    with contextlib.suppress(Exception):
        wins = fn()
        if isinstance(wins, list):
            return [str(w) for w in wins if w]
    return []


def refresh_desktop_gbuffer(
    gbuffer: DesktopGBuffer, probe: ContextProbe, *, config: OpenDiveConfig, adapter: OSAdapter | None = None,
    win_native_rpc: WinNativeRpcClient | None = None, image: Image.Image | None = None,
    window_bounds: ScreenRect | None = None, dom_elements: Sequence[Any] = (), mog_marks: tuple[Any, ...] = (),
    quiescent: bool = True, visual_redactor_ready: bool = False,
) -> GBufferSnapshot:
    """Refresh ``DesktopGBuffer`` from open windows + UIA + 0-VRAM OS-native OCR in parallel."""
    bf_msg, eff_probe = _v38.check_live_blindfold_and_purge(
        probe, config=config, adapter=adapter, desktop_gbuffer=gbuffer, visual_redactor_ready=visual_redactor_ready,
    )
    if bf_msg is not None:
        return gbuffer.snapshot()
    start_gen = gbuffer.purge_generation
    open_windows = _get_open_windows(adapter)
    want_uia = win_native_rpc is not None and os.environ.get("OPENDIVE_TEST_MODE") != "1"
    want_ocr = win_native_rpc is not None or image is not None
    b_tuple = (window_bounds.x, window_bounds.y, window_bounds.width, window_bounds.height) if window_bounds is not None else None

    def _fetch_uia() -> tuple[Any, ...]:
        assert win_native_rpc is not None
        with contextlib.suppress(Exception):
            uia_res = win_native_rpc.uia_snapshot(max_nodes=config.mcp.max_tree_nodes)
            if uia_res.ok and uia_res.nodes:
                return uia_res.nodes
        return ()

    def _fetch_ocr() -> tuple[Any, ...]:
        with contextlib.suppress(Exception):
            ocr_res = scan_screen_native_ocr(win_native_rpc=win_native_rpc, image=image, window_bounds=b_tuple)
            if ocr_res.ok and ocr_res.elements:
                return ocr_res.elements
        return ()

    uia_nodes: tuple[Any, ...] = ()
    ocr_elements: tuple[Any, ...] = ()
    if want_uia and want_ocr:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_uia, f_ocr = pool.submit(_fetch_uia), pool.submit(_fetch_ocr)
            uia_nodes, ocr_elements = f_uia.result(), f_ocr.result()
    else:
        uia_nodes, ocr_elements = (_fetch_uia() if want_uia else ()), (_fetch_ocr() if want_ocr else ())
    return gbuffer.update_from_sources(
        app_id=eff_probe.active_app or "", window_title=eff_probe.active_window_title or "", open_windows=open_windows,
        uia_nodes=uia_nodes, ocr_elements=ocr_elements, dom_elements=dom_elements, mog_marks=mog_marks, quiescent=quiescent, expected_purge_gen=start_gen,
    )


def attach_gbuffer_to_ring(
    ring: Any | None, gbuffer: DesktopGBuffer, *, config: OpenDiveConfig, adapter: OSAdapter | None = None,
    win_native_rpc: WinNativeRpcClient | None = None, churn_governor: _dg.TileChurnGovernor | None = None,
) -> Callable[[], None]:
    """Subscribe ``DesktopGBuffer`` to settled keyframes with video-churn suppression."""
    if ring is None or not hasattr(ring, "add_observer"):
        return lambda: None
    governor, in_flight = churn_governor or _dg.TileChurnGovernor(), threading.Lock()

    def _on_keyframe(entry: Any) -> None:
        if os.environ.get("OPENDIVE_TEST_MODE") == "1":
            return
        sig, quiescent = getattr(entry, "sig_32", None), True
        if sig is not None:
            lb = getattr(entry, "logical_bounds", (0.0, 0.0, 1920.0, 1080.0))
            report = governor.update(sig, screen_size=(max(1, int(lb[2] or 1920)), max(1, int(lb[3] or 1080))))
            quiescent = report.quiescent
            if report.suppressed_media_only:
                return
        if not in_flight.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                raw_url = str(getattr(entry, "url", "") or getattr(entry, "etld_plus_1", "") or "").strip()
                p = ContextProbe(utterance="", active_app=str(getattr(entry, "app_id", "") or ""), active_window_title=str(getattr(entry, "window_title", "") or ""), active_url=raw_url or None)
                refresh_desktop_gbuffer(gbuffer, p, config=config, adapter=adapter, win_native_rpc=win_native_rpc, quiescent=quiescent)
            except Exception:
                pass
            finally:
                in_flight.release()

        threading.Thread(target=_worker, name="opendive-gbuffer-sync", daemon=True).start()

    ring.add_observer(_on_keyframe)
    return lambda: _safe_remove_observer(ring, _on_keyframe)


def _safe_remove_observer(ring: Any, cb: Callable[[Any], None]) -> None:
    with contextlib.suppress(Exception):
        ring.remove_observer(cb)


def _snapshot_is_fresh(snap: GBufferSnapshot, active_app: str, now: float, *, window_title: str = "") -> bool:
    if not snap.elements or snap.captured_at <= 0.0 or (now - snap.captured_at) > GBUFFER_STALE_S:
        return False
    if active_app and (not snap.app_id or active_app.lower() != snap.app_id.lower()):
        return False
    return not (window_title and snap.window_title and window_title.strip().lower() != snap.window_title.strip().lower())


def _run_direct_click(action: str, x: float, y: float, label: str, *, click_fn: Callable[..., Any] = click_point) -> tuple[bool, str]:
    res = click_fn(x, y, button="right" if action == "right_click" else "left", clicks=2 if action == "double_click" else 1)
    return (bool(res.ok), f"{action} '{label}'" if res.ok else str(res.message))


async def _try_uia_invoke_direct(
    elem: GBufferElement, *, gbuffer: DesktopGBuffer, win_native_rpc: WinNativeRpcClient,
    target_bounds: ScreenRect, emit: Callable[[Any], None] | None, t0: float, score: float,
) -> tuple[AgentRunResult | None, bool]:
    uia_res = await asyncio.to_thread(win_native_rpc.uia_act, "invoke", automation_id=elem.ref_id or None, name=elem.label or None)
    if uia_res.ok:
        _v38.emit_action_animation(emit, "direct_hit", bounds=target_bounds, label=elem.label[:48], target_id="direct-hit", direct_hit=True)
        gbuffer.invalidate()
        ms = (time.perf_counter() - t0) * 1000.0
        msg = f"Clicked '{elem.label}' via Direct-Hit UIA ({ms:.0f} ms)"
        log_diag(f"direct_hit: method=uia_invoke score={score:.2f} ms={ms:.1f}")
        return (AgentRunResult(status="ok", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=target_bounds), True)
    rc = str(getattr(uia_res, "reason_code", "") or "").strip()
    if rc.lower() in _TERMINAL_UIA_DENIAL_CODES:
        if rc.lower() == "blindfold_blocked":
            gbuffer.purge_blindfold()
        st = "blocked" if rc.lower() in _BLOCKED_UIA_CODES else "error"
        return (AgentRunResult(status=st, message=f"Direct-Hit UIA blocked ({rc}): {uia_res.error or elem.label}", tier=ExecutionTier.TIER1_5, steps_taken=0, target_bounds=target_bounds), True)
    return (None, False)


async def _execute_grounded_click(
    elem: GBufferElement, *, action: str, gbuffer: DesktopGBuffer, snap: GBufferSnapshot, active_probe: ContextProbe,
    config: OpenDiveConfig, win_native_rpc: WinNativeRpcClient | None, emit: Callable[[Any], None] | None,
    before_img: Image.Image | None, before_bounds: ScreenRect | None,
    capture_fn: Callable[[], _vt.CapturedWindow | None] | None, click_fn: Callable[..., Any], t0: float, score: float,
) -> tuple[AgentRunResult | None, EscalationDecision | None]:
    bx, by, bw, bh = elem.bounds
    target_bounds = ScreenRect(x=bx, y=by, width=max(1.0, bw), height=max(1.0, bh))
    if elem.source == "uia" and elem.supports_invoke and action == "click" and win_native_rpc is not None:
        uia_out, terminal = await _try_uia_invoke_direct(
            elem, gbuffer=gbuffer, win_native_rpc=win_native_rpc, target_bounds=target_bounds, emit=emit, t0=t0, score=score,
        )
        if terminal:
            return (uia_out, None)
    cx, cy = elem.center
    if before_img is not None:
        live_cap = capture_fn() if capture_fn is not None else capture_via_win_rpc(win_native_rpc, config)
        if live_cap is not None:
            verif = verify_pre_click_stencil(
                before_img, live_cap.image, (cx, cy), window_bounds=before_bounds or live_cap.window_bounds,
                before_bounds=before_bounds, after_bounds=live_cap.window_bounds,
            )
            if not verif.passed:
                log_diag(f"direct_hit_stencil_veto: reason={verif.reason} drift={verif.l1_drift:.3f} -> escalate")
                return (None, _fe.select_escalation_level(direct_hit_status="miss", ax_coverage_ratio=snap.ax_coverage_ratio, active_app=active_probe.active_app or "", candidate_boxes=(elem.bounds,)))
    _v38.emit_action_animation(emit, action, bounds=target_bounds, label=elem.label[:48], target_id="direct-hit", direct_hit=True)
    ok, _desc = await asyncio.to_thread(_run_direct_click, action, cx, cy, elem.label, click_fn=click_fn)
    if not ok:
        return (None, None)
    gbuffer.invalidate()
    ms = (time.perf_counter() - t0) * 1000.0
    msg = f"Clicked '{elem.label}' via Direct-Hit {elem.source.upper()} ({ms:.0f} ms)"
    log_diag(f"direct_hit: method={elem.source}_click score={score:.2f} ms={ms:.1f}")
    return (AgentRunResult(status="ok", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=target_bounds), None)


async def try_direct_hit_stage(
    utterance: str, probe: ContextProbe, *, gbuffer: DesktopGBuffer, resolver: DirectHitResolver,
    config: OpenDiveConfig, adapter: OSAdapter | None = None, win_native_rpc: WinNativeRpcClient | None = None,
    dom_elements: Sequence[Any] = (),
    mode: ExecutionMode = ExecutionMode.BACKGROUND, human_approved: bool = False, emit: Callable[[Any], None] | None = None,
    before_img: Image.Image | None = None, before_bounds: ScreenRect | None = None,
    capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None, click_fn: Callable[..., Any] = click_point,
    refresh_fn: Callable[[ContextProbe], GBufferSnapshot] | None = None,
    system1_planner: System1GroundedPlanner | VisualPlannerClient | None = None,
    on_focus_changed: Callable[[ContextProbe], None] | None = None,
) -> tuple[AgentRunResult | None, EscalationDecision | None]:
    """Run 0 ms Direct-Hit, 0 ms spatial-anchor crop, and optional 0-image System-1 G-Buffer planning."""
    t0, active_probe, snap, now = time.perf_counter(), probe, gbuffer.snapshot(), time.monotonic()
    can_refresh = refresh_fn is not None or win_native_rpc is not None or before_img is not None or bool(dom_elements)

    def _refresh(p: ContextProbe) -> GBufferSnapshot:
        return refresh_fn(p) if refresh_fn is not None else refresh_desktop_gbuffer(gbuffer, p, config=config, adapter=adapter, win_native_rpc=win_native_rpc, image=before_img, window_bounds=before_bounds, dom_elements=dom_elements)

    intent = parse_direct_click_intent(utterance)
    if intent is None:
        if can_refresh and not _snapshot_is_fresh(snap, active_probe.active_app or "", now, window_title=active_probe.active_window_title or ""):
            snap = await asyncio.to_thread(_refresh, active_probe)
        if (anchor := _s1.find_spatial_anchor_crop(utterance, snap, probe=active_probe, safety=config.safety)) is not None:
            return (None, anchor.to_escalation(snap.ax_coverage_ratio))
        if _fg.should_skip_system1(utterance, ax_coverage_ratio=snap.ax_coverage_ratio, element_count=len(snap.elements)):
            return (None, None)
        return await try_system1_grounded_stage(utterance, active_probe, gbuffer=gbuffer, snap=snap, config=config, adapter=adapter, win_native_rpc=win_native_rpc, mode=mode, human_approved=human_approved, emit=emit, before_img=before_img, before_bounds=before_bounds, capture_fn=capture_fn, click_fn=click_fn, system1_planner=system1_planner, t0=t0)

    decision = resolver.resolve(utterance, snap, probe=active_probe, safety=config.safety)
    if decision.status == "blindfold_blocked":
        gbuffer.purge_blindfold()
        return (AgentRunResult(status="blocked", message=decision.reason, tier=ExecutionTier.TIER1_5), None)

    if decision.requires_app_focus and (bf_tgt := _v38.check_live_blindfold_and_purge(ContextProbe(utterance="", active_app=decision.requires_app_focus, active_window_title=decision.requires_app_focus), config=config, desktop_gbuffer=gbuffer)[0]) is not None:
        return (AgentRunResult(status="blocked", message=bf_tgt, tier=ExecutionTier.TIER1_5), None)
    if decision.requires_app_focus and adapter is not None and mode != ExecutionMode.DRY_RUN:
        target_app = decision.requires_app_focus
        if not (await asyncio.to_thread(adapter.focus_app, target_app)).ok:
            return (None, None)
        _v38.emit_action_animation(emit, "focus", label=target_app, target_id="direct-focus")
        await asyncio.sleep(0.12)
        bf_reason, active_probe = _v38.check_live_blindfold_and_purge(probe.model_copy(update={"active_app": target_app, "active_window_title": "", "active_url": None}), config=config, adapter=adapter, desktop_gbuffer=gbuffer)
        if on_focus_changed is not None:
            on_focus_changed(active_probe)
        if bf_reason is not None:
            return (AgentRunResult(status="blocked", message=bf_reason, tier=ExecutionTier.TIER1_5), None)
        snap = await asyncio.to_thread(_refresh, active_probe)
        decision = resolver.resolve(utterance, snap, probe=active_probe, safety=config.safety)
    elif can_refresh and not _snapshot_is_fresh(snap, active_probe.active_app or "", now, window_title=active_probe.active_window_title or ""):
        snap = await asyncio.to_thread(_refresh, active_probe)
        decision = resolver.resolve(utterance, snap, probe=active_probe, safety=config.safety)

    if decision.status == "blindfold_blocked":
        gbuffer.purge_blindfold()
        return (AgentRunResult(status="blocked", message=decision.reason, tier=ExecutionTier.TIER1_5), None)
    if decision.status == "needs_confirmation" and not human_approved:
        el = decision.element
        tb = ScreenRect(x=el.bounds[0], y=el.bounds[1], width=max(1.0, el.bounds[2]), height=max(1.0, el.bounds[3])) if el is not None else None
        lbl = el.label if el is not None else intent.target_text
        pa = _rb.make_direct_click_pending_action(intent.action, el, label=lbl, target_bounds=tb)
        return (AgentRunResult(status="needs_confirmation", message=f"Confirm irreversible action: {intent.action} {lbl}", tier=ExecutionTier.TIER1_5, steps_taken=0, target_bounds=tb, pending_action=pa), None)

    approved_red = decision.status == "needs_confirmation" and human_approved
    if (decision.status != "hit" and not approved_red) or decision.element is None:
        if (anchor := _s1.find_spatial_anchor_crop(utterance, snap, probe=active_probe, safety=config.safety)) is not None:
            return (None, anchor.to_escalation(snap.ax_coverage_ratio))
        cand_boxes = tuple(c.bounds for c in decision.candidates)
        return (None, _fe.select_escalation_level(direct_hit_status=decision.status, ax_coverage_ratio=snap.ax_coverage_ratio, active_app=active_probe.active_app or "", candidate_boxes=cand_boxes))

    elem = decision.element
    bf_live, active_probe = _v38.check_live_blindfold_and_purge(active_probe, config=config, adapter=adapter, desktop_gbuffer=gbuffer)
    if bf_live is not None:
        return (AgentRunResult(status="blocked", message=bf_live, tier=ExecutionTier.TIER1_5), None)
    bx, by, bw, bh = elem.bounds
    target_bounds = ScreenRect(x=bx, y=by, width=max(1.0, bw), height=max(1.0, bh))
    if mode == ExecutionMode.DRY_RUN:
        msg = f"[dry-run] Direct-hit {intent.action} '{elem.label}' ({elem.source})"
        _v38.emit_action_animation(emit, intent.action, bounds=target_bounds, label=elem.label[:48], target_id="direct-hit", dry_run=True)
        return (AgentRunResult(status="dry_run", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=target_bounds), None)
    return await _execute_grounded_click(
        elem, action=intent.action, gbuffer=gbuffer, snap=snap, active_probe=active_probe, config=config,
        win_native_rpc=win_native_rpc, emit=emit, before_img=before_img, before_bounds=before_bounds,
        capture_fn=capture_fn, click_fn=click_fn, t0=t0, score=decision.score,
    )


async def try_system1_grounded_stage(
    utterance: str, probe: ContextProbe, *, gbuffer: DesktopGBuffer, snap: GBufferSnapshot,
    config: OpenDiveConfig, adapter: OSAdapter | None = None, win_native_rpc: WinNativeRpcClient | None = None,
    mode: ExecutionMode = ExecutionMode.BACKGROUND, human_approved: bool = False,
    emit: Callable[[Any], None] | None = None, before_img: Image.Image | None = None,
    before_bounds: ScreenRect | None = None, capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None,
    click_fn: Callable[..., Any] = click_point,
    system1_planner: System1GroundedPlanner | VisualPlannerClient | None = None, t0: float | None = None,
) -> tuple[AgentRunResult | None, EscalationDecision | None]:
    """Run 0-image text-only System-1 G-Buffer planning when a compatible planner is available."""
    if system1_planner is None or not snap.elements:
        return (None, None)
    if isinstance(system1_planner, System1GroundedPlanner):
        planner = system1_planner
    elif isinstance(system1_planner, VisualPlannerClient) and system1_planner.endpoint.wire_format != "codex_cli":
        planner = System1GroundedPlanner(system1_planner, safety=config.safety)
    else:
        return (None, None)

    started, start_gen = time.perf_counter() if t0 is None else t0, gbuffer.purge_generation
    dec = await planner.plan(utterance, snap, active_app=probe.active_app or "", open_windows=snap.open_windows, probe=probe)
    if dec is None or gbuffer.purge_generation != start_gen or gbuffer.snapshot().epoch != snap.epoch or not gbuffer.snapshot().elements:
        return (None, None)
    if (bf_msg := _v38.check_live_blindfold_and_purge(probe, config=config, adapter=adapter, desktop_gbuffer=gbuffer)[0]) is not None:
        return (AgentRunResult(status="blocked", message=bf_msg, tier=ExecutionTier.TIER1_5), None)
    if dec.decision in {"focus_app", "open_app"} and dec.action_arg and (bf_tgt := _v38.check_live_blindfold_and_purge(ContextProbe(utterance="", active_app=dec.action_arg, active_window_title=dec.action_arg), config=config, desktop_gbuffer=gbuffer)[0]) is not None:
        return (AgentRunResult(status="blocked", message=bf_tgt, tier=ExecutionTier.TIER1_5), None)
    tb = ScreenRect(x=dec.bounds[0], y=dec.bounds[1], width=max(1.0, dec.bounds[2]), height=max(1.0, dec.bounds[3])) if dec.bounds else None
    if dec.is_destructive_ui and not human_approved:
        pa = _rb.make_system1_pending_action(dec, snap, target_bounds=tb)
        return (AgentRunResult(status="needs_confirmation", message=f"Confirm irreversible action: {dec.decision} {dec.label or dec.action_arg}".strip(), tier=ExecutionTier.TIER1_5, steps_taken=0, target_bounds=tb, pending_action=pa), None)
    if mode == ExecutionMode.DRY_RUN:
        msg = f"[dry-run] System-1 {dec.decision} {dec.label or dec.action_arg}".strip()
        _v38.emit_action_animation(emit, dec.decision, bounds=tb, label=dec.label or dec.action_arg, target_id="sys1-dry", dry_run=True)
        return (AgentRunResult(status="dry_run", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=tb), None)
    if dec.decision == "crop_anchor" and dec.escalation is not None:
        return (None, dec.escalation)
    if dec.decision == "ask_user":
        from opendive_daemon.self_ui_and_teach import is_system1_inability_refusal

        if config.vision.enabled and is_system1_inability_refusal(dec.label or dec.reasoning):
            return (None, None)
        return (AgentRunResult(status="ask_user", message=dec.label or dec.reasoning or "Needs user input", tier=ExecutionTier.TIER1_5, steps_taken=0, question_options=tuple(dec.options[:4])), None)
    if dec.decision == "click_element" and dec.element_id:
        el = next((e for e in snap.elements if e.id == dec.element_id), None)
        return (None, None) if el is None else await _execute_grounded_click(
            el, action="click", gbuffer=gbuffer, snap=snap, active_probe=probe, config=config,
            win_native_rpc=win_native_rpc, emit=emit, before_img=before_img, before_bounds=before_bounds,
            capture_fn=capture_fn, click_fn=click_fn, t0=started, score=1.0,
        )
    if dec.decision in {"focus_app", "open_app"}:
        # Reject blind System-1 guessing an unrequested app (e.g. opening Safari for a YouTube goal).
        arg_tokens = [t for t in dec.action_arg.lower().split() if len(t) >= 3 and t != "app"]
        utt_low = utterance.lower()
        if arg_tokens and not any(tok in utt_low for tok in arg_tokens):
            return (None, None)
        _v38.emit_action_animation(emit, dec.decision, label=dec.action_arg, target_id="sys1-focus")
        ok, desc = await asyncio.to_thread(_v36.execute_app_switch_action, dec.decision, dec.action_arg, adapter)
    elif dec.decision == "window_manage":
        _v38.emit_action_animation(emit, "window_manage", label=dec.action_arg, target_id="sys1-win")
        ok, desc = await asyncio.to_thread(_v36.execute_window_manage_action, dec.action_arg, dec.label, adapter)
    elif dec.decision == "scroll":
        _v38.emit_action_animation(emit, "scroll", direction=dec.action_arg, label=f"Scroll {dec.action_arg}", target_id="sys1-scroll")
        r = await asyncio.to_thread(scroll_with_focus_restore, dec.action_arg, 360)
        ok, desc = bool(r.ok), str(r.message)
    elif dec.decision == "press":
        if _sg.is_denied_shell_text(dec.action_arg):
            return (AgentRunResult(status="blocked", message=f"Blocked by DENY_TEXT safety rule: {dec.action_arg[:60]}", tier=ExecutionTier.TIER1_5), None)
        if config.safety.confirm_clipboard_paste and _sg.is_clipboard_paste_action("press", dec.action_arg) and not human_approved:
            pa = _rb.make_system1_pending_action(dec, snap, target_bounds=tb)
            return (AgentRunResult(status="needs_confirmation", message=f"Confirm irreversible action: press {dec.action_arg}", tier=ExecutionTier.TIER1_5, pending_action=pa), None)
        r = await asyncio.to_thread(press_hotkey, dec.action_arg)
        ok, desc = bool(r.ok), str(r.message)
    else:
        return (None, None)
    if not ok:
        return (None, None)
    gbuffer.invalidate()
    return (AgentRunResult(status="ok", message=desc, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[desc], target_bounds=tb), None)


def verify_visual_click_stencil(
    before_img: Image.Image, logical_xy: tuple[float, float], *, action: str, window_bounds: ScreenRect | None,
    config: OpenDiveConfig, win_native_rpc: WinNativeRpcClient | None = None,
    capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None,
) -> StencilVerification | None:
    """Verify the 64x64 patch around a VLM-planned click hasn't drifted or moved while planning."""
    if action not in _DIRECT_CLICK_ACTIONS or (capture_fn is None and win_native_rpc is None):
        return None
    live_cap = capture_fn() if capture_fn is not None else capture_via_win_rpc(win_native_rpc, config)
    if live_cap is None:
        return None
    return verify_pre_click_stencil(
        before_img, live_cap.image, logical_xy, window_bounds=window_bounds or live_cap.window_bounds,
        before_bounds=window_bounds, after_bounds=live_cap.window_bounds,
    )


def format_v37_visual_context(
    adapter: OSAdapter | None, gbuffer: DesktopGBuffer | None = None, escalation: EscalationDecision | None = None,
) -> str:
    """Build combined open-windows + live Desktop G-Buffer context for visual planning."""
    open_wins = _v36.format_open_windows_context(adapter)
    if gbuffer is None or not (snap := gbuffer.snapshot()).elements:
        return open_wins
    return _fe.build_gbuffer_prompt_context(
        scene_summary=gbuffer.format_scene_summary(), open_windows_text=open_wins,
        ax_coverage_ratio=snap.ax_coverage_ratio, escalation_level=escalation.level if escalation is not None else "level2_global",
    )


def prepare_foveated_step_frame(
    base_img: Image.Image, captured: _vt.CapturedWindow, config: OpenDiveConfig, *,
    escalation: EscalationDecision | None, encode_fn: Callable[[Image.Image], tuple[bytes, str]],
) -> tuple[bytes, str, _vt.LetterboxTransform] | None:
    """Build a crisp 448x448 foveated crop frame when Level-1 escalation has candidate boxes."""
    if escalation is None or escalation.level != "level1_foveated" or not escalation.candidate_boxes:
        return None
    crop_canvas, crop_tx = _fe.build_foveated_crop(
        base_img, escalation.candidate_boxes, window_bounds=captured.window_bounds, crop_size=escalation.crop_size,
    )
    frame_bytes, image_mime = encode_fn(_vh.annotate_letterbox_for_vlm(crop_canvas, crop_tx))
    return (frame_bytes, image_mime, crop_tx)


async def warm_start_vision_client(
    config: OpenDiveConfig, existing: VisualPlannerClient | None = None,
) -> tuple[bool, VisualPlannerClient | None]:
    """Pre-warm persistent ``codex app-server`` or HTTP/2 vision keep-alive pool."""
    if not config.vision.enabled:
        return (False, existing)
    if isinstance(existing, VisualPlannerClient):
        if existing.endpoint.wire_format == "codex_cli":
            return (await warm_start_codex_client(existing.endpoint.url), existing)
        return ((await _s1.prewarm_vision_endpoint(existing)) is not None, existing)
    ep = resolve_vision_planner_endpoint(config, probe_local=False)
    if ep is None:
        return (False, existing)
    if ep.wire_format == "codex_cli":
        return (await warm_start_codex_client(ep.url), existing)
    warmed = await _s1.prewarm_vision_endpoint(ep)
    return (warmed is not None, warmed or existing)


__all__ = [
    "GBUFFER_STALE_S", "attach_gbuffer_to_ring", "format_v37_visual_context",
    "prepare_foveated_step_frame", "refresh_desktop_gbuffer", "try_direct_hit_stage",
    "try_system1_grounded_stage", "verify_visual_click_stencil", "warm_start_vision_client",
]
