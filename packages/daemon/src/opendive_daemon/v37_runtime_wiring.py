"""OpenDive v3.7 System-1 Live Desktop G-Buffer, Direct-Hit & Foveated Escalation wiring."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
from collections.abc import Callable
from typing import Any

from PIL import Image

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferSnapshot, TileChurnGovernor
from opendive_daemon.diag_log import log_diag
from opendive_daemon.direct_hit_resolver import DirectHitResolver, parse_direct_click_intent
from opendive_daemon.speculative_capture import capture_via_win_rpc
from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.foveated_escalation import (
    EscalationDecision,
    build_foveated_crop,
    build_gbuffer_prompt_context,
    select_escalation_level,
)
from opendive_mcp.pixel_stencil_guard import StencilVerification, verify_pre_click_stencil
from opendive_os.base import OSAdapter
from opendive_os.native_actions import click_point
from opendive_os.native_ocr import scan_screen_native_ocr
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol import events as _ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect
from opendive_router import safety_gate as _sg

GBUFFER_STALE_S = 1.5
_DIRECT_CLICK_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click"})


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
    gbuffer: DesktopGBuffer,
    probe: ContextProbe,
    *,
    config: OpenDiveConfig,
    adapter: OSAdapter | None = None,
    win_native_rpc: WinNativeRpcClient | None = None,
    image: Image.Image | None = None,
    window_bounds: ScreenRect | None = None,
    mog_marks: tuple[Any, ...] = (),
    quiescent: bool = True,
    visual_redactor_ready: bool = False,
) -> GBufferSnapshot:
    """Refresh ``DesktopGBuffer`` from open windows + UIA + 0-VRAM OS-native OCR (Blindfold-safe)."""
    bf = _sg.check_blindfold(
        probe, _sg.blindfold_config_from_config(config, redactor_ready=visual_redactor_ready)
    )
    if bf.blocked:
        gbuffer.purge_blindfold()
        return gbuffer.snapshot()

    open_windows = _get_open_windows(adapter)
    uia_nodes: tuple[Any, ...] = ()
    if win_native_rpc is not None and os.environ.get("OPENDIVE_TEST_MODE") != "1":
        with contextlib.suppress(Exception):
            uia_res = win_native_rpc.uia_snapshot(max_nodes=config.mcp.max_tree_nodes)
            if uia_res.ok and uia_res.nodes:
                uia_nodes = uia_res.nodes

    ocr_elements: tuple[Any, ...] = ()
    if win_native_rpc is not None or image is not None:
        with contextlib.suppress(Exception):
            b_tuple = (
                (window_bounds.x, window_bounds.y, window_bounds.width, window_bounds.height)
                if window_bounds is not None
                else None
            )
            ocr_res = scan_screen_native_ocr(
                win_native_rpc=win_native_rpc,
                image=image,
                window_bounds=b_tuple,
            )
            if ocr_res.ok and ocr_res.elements:
                ocr_elements = ocr_res.elements

    return gbuffer.update_from_sources(
        app_id=probe.active_app or "",
        window_title=probe.active_window_title or "",
        open_windows=open_windows,
        uia_nodes=uia_nodes,
        ocr_elements=ocr_elements,
        mog_marks=mog_marks,
        quiescent=quiescent,
    )


def attach_gbuffer_to_ring(
    ring: Any | None,
    gbuffer: DesktopGBuffer,
    *,
    config: OpenDiveConfig,
    adapter: OSAdapter | None = None,
    win_native_rpc: WinNativeRpcClient | None = None,
    churn_governor: TileChurnGovernor | None = None,
) -> Callable[[], None]:
    """Subscribe ``DesktopGBuffer`` to settled keyframes with video-churn suppression."""
    if ring is None or not hasattr(ring, "add_observer"):
        return lambda: None
    governor = churn_governor or TileChurnGovernor()
    in_flight = threading.Lock()

    def _on_keyframe(entry: Any) -> None:
        if os.environ.get("OPENDIVE_TEST_MODE") == "1":
            return
        sig = getattr(entry, "sig_32", None)
        quiescent = True
        if sig is not None:
            lb = getattr(entry, "logical_bounds", (0.0, 0.0, 1920.0, 1080.0))
            sw, sh = max(1, int(lb[2] or 1920)), max(1, int(lb[3] or 1080))
            report = governor.update(sig, screen_size=(sw, sh))
            quiescent = report.quiescent
            if report.suppressed_media_only:
                return
        if not in_flight.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                probe = ContextProbe(
                    utterance="",
                    active_app=str(getattr(entry, "app_id", "") or ""),
                    active_window_title=str(getattr(entry, "window_title", "") or ""),
                )
                refresh_desktop_gbuffer(
                    gbuffer, probe, config=config, adapter=adapter,
                    win_native_rpc=win_native_rpc, quiescent=quiescent,
                )
            except Exception:
                pass
            finally:
                in_flight.release()

        threading.Thread(target=_worker, name="opendive-gbuffer-sync", daemon=True).start()

    ring.add_observer(_on_keyframe)

    def _detach() -> None:
        with contextlib.suppress(Exception):
            ring.remove_observer(_on_keyframe)

    return _detach


def _snapshot_is_fresh(snap: GBufferSnapshot, active_app: str, now: float) -> bool:
    if not snap.elements or snap.captured_at <= 0.0:
        return False
    if (now - snap.captured_at) > GBUFFER_STALE_S:
        return False
    return not (active_app and snap.app_id and active_app.lower() != snap.app_id.lower())


def _run_direct_click(
    action: str, x: float, y: float, label: str, *, click_fn: Callable[..., Any] = click_point
) -> tuple[bool, str]:
    btn = "right" if action == "right_click" else "left"
    clicks = 2 if action == "double_click" else 1
    res = click_fn(x, y, button=btn, clicks=clicks)
    return (bool(res.ok), f"{action} '{label}'" if res.ok else str(res.message))


async def try_direct_hit_stage(
    utterance: str,
    probe: ContextProbe,
    *,
    gbuffer: DesktopGBuffer,
    resolver: DirectHitResolver,
    config: OpenDiveConfig,
    adapter: OSAdapter | None = None,
    win_native_rpc: WinNativeRpcClient | None = None,
    mode: ExecutionMode = ExecutionMode.BACKGROUND,
    human_approved: bool = False,
    emit: Callable[[Any], None] | None = None,
    before_img: Image.Image | None = None,
    before_bounds: ScreenRect | None = None,
    capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None,
    click_fn: Callable[..., Any] = click_point,
    refresh_fn: Callable[[ContextProbe], GBufferSnapshot] | None = None,
) -> tuple[AgentRunResult | None, EscalationDecision | None]:
    """Attempt 20-60 ms 0-VLM Direct-Hit resolution via live Desktop G-Buffer before calling VLMs."""
    t0 = time.perf_counter()
    intent = parse_direct_click_intent(utterance)
    if intent is None:
        return (None, None)

    active_probe = probe
    snap = gbuffer.snapshot()
    now = time.monotonic()

    def _refresh(p: ContextProbe) -> GBufferSnapshot:
        if refresh_fn is not None:
            return refresh_fn(p)
        return refresh_desktop_gbuffer(
            gbuffer, p, config=config, adapter=adapter, win_native_rpc=win_native_rpc,
            image=before_img, window_bounds=before_bounds,
        )

    decision = resolver.resolve(utterance, snap, probe=active_probe, safety=config.safety)
    if decision.status == "blindfold_blocked":
        gbuffer.purge_blindfold()
        return (AgentRunResult(status="blocked", message=decision.reason, tier=ExecutionTier.TIER1_5), None)

    if decision.requires_app_focus and adapter is not None and mode != ExecutionMode.DRY_RUN:
        target_app = decision.requires_app_focus
        foc = await asyncio.to_thread(adapter.focus_app, target_app)
        if foc.ok:
            await asyncio.sleep(0.12)
            new_app, new_title = target_app, ""
            with contextlib.suppress(Exception):
                win = await asyncio.to_thread(adapter.get_active_window)
                new_app = str(getattr(win, "app_name", "") or target_app)
                new_title = str(getattr(win, "window_title", "") or "")
            active_probe = probe.model_copy(update={"active_app": new_app, "active_window_title": new_title})
            snap = await asyncio.to_thread(_refresh, active_probe)
            decision = resolver.resolve(utterance, snap, probe=active_probe, safety=config.safety)
        else:
            return (None, None)
    elif not _snapshot_is_fresh(snap, active_probe.active_app or "", now):
        snap = await asyncio.to_thread(_refresh, active_probe)
        decision = resolver.resolve(utterance, snap, probe=active_probe, safety=config.safety)

    if decision.status == "blindfold_blocked":
        gbuffer.purge_blindfold()
        return (AgentRunResult(status="blocked", message=decision.reason, tier=ExecutionTier.TIER1_5), None)

    if decision.status == "needs_confirmation" and not human_approved:
        el = decision.element
        tb = ScreenRect(x=el.bounds[0], y=el.bounds[1], width=el.bounds[2], height=el.bounds[3]) if el is not None else None
        lbl = el.label if el is not None else intent.target_text
        return (
            AgentRunResult(
                status="needs_confirmation",
                message=f"Confirm irreversible action: {intent.action} {lbl}",
                tier=ExecutionTier.TIER1_5,
                steps_taken=0,
                target_bounds=tb,
            ),
            None,
        )

    if decision.status != "hit" or decision.element is None:
        cand_boxes = tuple(c.bounds for c in decision.candidates)
        esc = select_escalation_level(
            direct_hit_status=decision.status,
            ax_coverage_ratio=snap.ax_coverage_ratio,
            active_app=active_probe.active_app or "",
            candidate_boxes=cand_boxes,
        )
        return (None, esc)

    elem = decision.element
    bx, by, bw, bh = elem.bounds
    target_bounds = ScreenRect(x=bx, y=by, width=max(1.0, bw), height=max(1.0, bh))
    if mode == ExecutionMode.DRY_RUN:
        msg = f"[dry-run] Direct-hit {intent.action} '{elem.label}' ({elem.source})"
        return (AgentRunResult(status="dry_run", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=target_bounds), None)

    # Path A: Zero-mouse native UIA Invoke when backed by an invokable UIA node.
    if elem.source == "uia" and elem.supports_invoke and intent.action == "click" and win_native_rpc is not None:
        uia_res = await asyncio.to_thread(
            win_native_rpc.uia_act, "invoke",
            automation_id=elem.ref_id or None, name=elem.label or None,
        )
        if uia_res.ok:
            ms = (time.perf_counter() - t0) * 1000.0
            msg = f"Clicked '{elem.label}' via Direct-Hit UIA ({ms:.0f} ms)"
            log_diag(f"direct_hit: method=uia_invoke label={elem.label!r} score={decision.score:.2f} ms={ms:.1f}")
            return (AgentRunResult(status="ok", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=target_bounds), None)

    # Path B: Pre-Click 64x64 Pixel Stencil Guard + native pointer click.
    cx, cy = elem.center
    if before_img is not None:
        live_cap = (capture_fn() if capture_fn is not None else capture_via_win_rpc(win_native_rpc, config))
        if live_cap is not None:
            verif = verify_pre_click_stencil(before_img, live_cap.image, (cx, cy), window_bounds=before_bounds or live_cap.window_bounds)
            if not verif.passed:
                log_diag(f"direct_hit_stencil_veto: label={elem.label!r} drift={verif.l1_drift:.3f} -> escalate")
                esc = select_escalation_level(
                    direct_hit_status="miss", ax_coverage_ratio=snap.ax_coverage_ratio,
                    active_app=active_probe.active_app or "", candidate_boxes=(elem.bounds,),
                )
                return (None, esc)

    if emit is not None:
        emit(_ev.OverlayHighlightEvent(
            target_id="direct-hit", bounds=target_bounds, label=elem.label[:48],
            step_index=1, total_steps=1, style="preview", ttl_ms=180,
        ))
    ok, _desc = await asyncio.to_thread(_run_direct_click, intent.action, cx, cy, elem.label, click_fn=click_fn)
    if not ok:
        return (None, None)
    ms = (time.perf_counter() - t0) * 1000.0
    msg = f"Clicked '{elem.label}' via Direct-Hit {elem.source.upper()} ({ms:.0f} ms)"
    log_diag(f"direct_hit: method={elem.source}_click label={elem.label!r} score={decision.score:.2f} ms={ms:.1f}")
    return (AgentRunResult(status="ok", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=target_bounds), None)


def verify_visual_click_stencil(
    before_img: Image.Image,
    logical_xy: tuple[float, float],
    *,
    action: str,
    window_bounds: ScreenRect | None,
    config: OpenDiveConfig,
    win_native_rpc: WinNativeRpcClient | None = None,
    capture_fn: Callable[[], _vt.CapturedWindow | None] | None = None,
) -> StencilVerification | None:
    """Verify the 64x64 patch around a VLM-planned click hasn't drifted while planning."""
    if action not in _DIRECT_CLICK_ACTIONS:
        return None
    if capture_fn is None and win_native_rpc is None:
        return None
    live_cap = capture_fn() if capture_fn is not None else capture_via_win_rpc(win_native_rpc, config)
    if live_cap is None:
        return None
    return verify_pre_click_stencil(before_img, live_cap.image, logical_xy, window_bounds=window_bounds or live_cap.window_bounds)


def format_v37_visual_context(
    adapter: OSAdapter | None,
    gbuffer: DesktopGBuffer | None = None,
    escalation: EscalationDecision | None = None,
) -> str:
    """Build combined open-windows + live Desktop G-Buffer context for visual planning."""
    open_wins = _v36.format_open_windows_context(adapter)
    if gbuffer is None:
        return open_wins
    snap = gbuffer.snapshot()
    if not snap.elements:
        return open_wins
    return build_gbuffer_prompt_context(
        scene_summary=gbuffer.format_scene_summary(),
        open_windows_text=open_wins,
        ax_coverage_ratio=snap.ax_coverage_ratio,
        escalation_level=escalation.level if escalation is not None else "level2_global",
    )


def prepare_foveated_step_frame(
    base_img: Image.Image,
    captured: _vt.CapturedWindow,
    config: OpenDiveConfig,
    *,
    escalation: EscalationDecision | None,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
) -> tuple[bytes, str, _vt.LetterboxTransform] | None:
    """Build a crisp 448x448 foveated crop frame when Level-1 escalation has candidate boxes."""
    if escalation is None or escalation.level != "level1_foveated" or not escalation.candidate_boxes:
        return None
    crop_canvas, crop_tx = build_foveated_crop(
        base_img, escalation.candidate_boxes,
        window_bounds=captured.window_bounds, crop_size=escalation.crop_size,
    )
    frame_bytes, image_mime = encode_fn(_vh.annotate_letterbox_for_vlm(crop_canvas, crop_tx))
    return (frame_bytes, image_mime, crop_tx)


__all__ = [
    "GBUFFER_STALE_S",
    "attach_gbuffer_to_ring",
    "format_v37_visual_context",
    "prepare_foveated_step_frame",
    "refresh_desktop_gbuffer",
    "try_direct_hit_stage",
    "verify_visual_click_stencil",
]
