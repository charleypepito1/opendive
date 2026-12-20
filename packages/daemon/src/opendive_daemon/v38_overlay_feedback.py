"""OpenDive v3.8 kinetic Bone Plate overlay animations, speech-onset G-Buffer refresh, and recrop alignment."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any, Literal

from PIL import Image

from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferSnapshot
from opendive_mcp import vision_tier3 as _vt
from opendive_os.base import OSAdapter
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import OverlayHighlightEvent, ScreenPoint, ScreenRect
from opendive_router import safety_gate as _sg

HighlightStyle = Literal[
    "ring", "box", "pulse", "preview",
    "click", "double_click", "right_click", "direct_hit",
    "scroll_down", "scroll_up", "slow_scroll",
    "type", "focus", "window_manage", "seeing",
]
_DEFAULT_VIEWPORT = ScreenRect(x=0.0, y=0.0, width=1280.0, height=720.0)
_FULLFRAME_STYLES: frozenset[str] = frozenset(
    {"scroll_down", "scroll_up", "slow_scroll", "focus", "window_manage", "seeing"}
)
_DIRECT_STYLE_MAP: dict[str, HighlightStyle] = {
    "click": "click", "double_click": "double_click", "right_click": "right_click", "drag": "click",
    "direct_hit": "direct_hit", "slow_scroll": "slow_scroll", "type": "type",
    "focus": "focus", "focus_app": "focus", "open_app": "focus", "focus_tab": "focus",
    "window_manage": "window_manage", "seeing": "seeing", "move": "ring",
}


def resolve_action_animation_style(
    action: str, *, direction: str | None = None, dry_run: bool = False, direct_hit: bool = False,
) -> HighlightStyle | None:
    """Map a runtime action verb to its Zero-Blue Bone Plate kinetic overlay style."""
    if dry_run:
        return "preview"
    if direct_hit:
        return "direct_hit"
    act = (action or "").strip().lower()
    if act == "scroll":
        return "scroll_up" if (direction or "").strip().lower() == "up" else "scroll_down"
    return _DIRECT_STYLE_MAP.get(act)


def emit_action_animation(
    emit: Callable[[Any], None] | None, action: str, *, bounds: ScreenRect | None = None,
    logical_xy: tuple[float, float] | None = None, arrow_from: tuple[float, float] | None = None,
    window_bounds: ScreenRect | None = None,
    label: str = "", direction: str | None = None, target_id: str = "v38-action",
    step_index: int = 1, total_steps: int = 1, dry_run: bool = False,
    direct_hit: bool = False, ttl_ms: int | None = None,
) -> OverlayHighlightEvent | None:
    """Build and emit a kinetic ``OverlayHighlightEvent`` for a desktop action."""
    style = resolve_action_animation_style(action, direction=direction, dry_run=dry_run, direct_hit=direct_hit)
    if style is None:
        return None
    eff_bounds = bounds
    if eff_bounds is None and logical_xy is not None:
        eff_bounds = (
            ScreenRect(x=logical_xy[0] - 60.0, y=logical_xy[1] - 14.0, width=120.0, height=28.0)
            if style == "type"
            else ScreenRect(x=logical_xy[0] - 18.0, y=logical_xy[1] - 18.0, width=36.0, height=36.0)
        )
    if eff_bounds is None:
        eff_bounds = window_bounds if window_bounds is not None else (_DEFAULT_VIEWPORT if style in _FULLFRAME_STYLES else None)
        if eff_bounds is None:
            return None
    if dry_run:
        eff_label = f"[dry-run] {label or action}".strip()[:48]
    elif style == "slow_scroll":
        eff_label = f"Slow-scroll {(direction or 'down').strip().lower()}"
    else:
        eff_label = (label or action).strip()[:48]
    kw: dict[str, Any] = {
        "target_id": target_id, "bounds": eff_bounds, "label": eff_label,
        "step_index": max(1, int(step_index)), "total_steps": max(1, int(total_steps)), "style": style,
    }
    if arrow_from is not None:
        kw["arrow_from"] = ScreenPoint(x=float(arrow_from[0]), y=float(arrow_from[1]))
    if dry_run:
        kw["ttl_ms"] = 0
    elif ttl_ms is not None:
        kw["ttl_ms"] = max(0, int(ttl_ms))
    evt = OverlayHighlightEvent(**kw)
    if emit is not None:
        emit(evt)
    return evt


def start_speculative_gbuffer_refresh(
    gbuffer: DesktopGBuffer, probe: ContextProbe | None, *, config: OpenDiveConfig,
    adapter: OSAdapter | None = None, win_native_rpc: WinNativeRpcClient | None = None,
    visual_redactor_ready: bool = False, refresh_fn: Callable[[ContextProbe], GBufferSnapshot] | None = None,
    in_flight_lock: threading.Lock | None = None,
) -> threading.Thread | None:
    """Kick off a non-blocking 0-VRAM UIA+OCR G-Buffer refresh on speech/trigger onset."""
    eff_probe = probe if probe is not None else ContextProbe(utterance="")
    bf_msg, eff_probe = check_live_blindfold_and_purge(
        eff_probe, config=config, adapter=adapter, desktop_gbuffer=gbuffer, visual_redactor_ready=visual_redactor_ready,
    )
    if bf_msg is not None:
        return None
    if refresh_fn is None and win_native_rpc is None:
        return None
    if in_flight_lock is not None and not in_flight_lock.acquire(blocking=False):
        return None

    def _worker() -> None:
        try:
            if refresh_fn is not None:
                refresh_fn(eff_probe)
                return
            from opendive_daemon.v37_runtime_wiring import refresh_desktop_gbuffer

            refresh_desktop_gbuffer(
                gbuffer, eff_probe, config=config, adapter=adapter,
                win_native_rpc=win_native_rpc, visual_redactor_ready=visual_redactor_ready,
            )
        except Exception:
            pass
        finally:
            if in_flight_lock is not None:
                with contextlib.suppress(RuntimeError):
                    in_flight_lock.release()

    t = threading.Thread(target=_worker, name="opendive-speech-gbuffer", daemon=True)
    t.start()
    return t


def realign_recrop_transform(
    base_img: Image.Image, norm_x: float, norm_y: float, transform: _vt.LetterboxTransform,
    *, window_bounds: ScreenRect | None, canvas_size: int = 1024,
) -> tuple[float, float, _vt.LetterboxTransform]:
    """Reproject ``(norm_x, norm_y)`` from a foveated crop transform into ``base_img``'s full-frame space."""
    orig_w, orig_h = base_img.size
    wb = window_bounds or ScreenRect(
        x=transform.window_origin_x, y=transform.window_origin_y,
        width=orig_w / max(transform.display_scale, 1e-6),
        height=orig_h / max(transform.display_scale, 1e-6), display_scale=transform.display_scale,
    )
    if (
        transform.orig_width == orig_w and transform.orig_height == orig_h
        and abs(transform.window_origin_x - wb.x) < 1e-3 and abs(transform.window_origin_y - wb.y) < 1e-3
    ):
        return (norm_x, norm_y, transform)

    pt = _vt.unmap_normalized_point(norm_x, norm_y, transform, strict_content_bounds=False)
    cs = max(1, int(canvas_size))
    scale = min(cs / orig_w, cs / orig_h)
    new_w, new_h = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
    full_tx = _vt.LetterboxTransform(
        orig_width=orig_w, orig_height=orig_h, canvas_size=cs, scale=scale,
        pad_x=float((cs - new_w) // 2), pad_y=float((cs - new_h) // 2),
        window_origin_x=wb.x, window_origin_y=wb.y, display_scale=wb.display_scale,
    )
    full_nx, full_ny = _vt.map_logical_point_to_normalized(pt, full_tx)
    return (full_nx, full_ny, full_tx)


def check_live_blindfold_and_purge(
    probe: ContextProbe, *, config: OpenDiveConfig, adapter: Any | None = None,
    keyframe_ring: Any | None = None, desktop_gbuffer: Any | None = None,
    visual_redactor: Any | None = None, visual_redactor_ready: bool = False,
) -> tuple[str | None, ContextProbe]:
    """Re-probe live foreground window (app, title, URL), check Blindfold, and purge caches if blocked."""
    live = probe
    if adapter is not None:
        with contextlib.suppress(Exception):
            win = adapter.get_active_window()
            win_app = str(getattr(win, "app_name", "") or "")
            win_title = str(getattr(win, "window_title", "") or "")
            win_url = getattr(win, "url", None) or None
            same_app = not probe.active_app or not win_app or win_app.lower() == probe.active_app.lower()
            live = probe.model_copy(update={
                "active_app": win_app or probe.active_app,
                "active_window_title": win_title if (win_title or not same_app) else probe.active_window_title,
                "active_url": win_url if (win_url or not same_app) else probe.active_url,
            })
    redactor_ready = visual_redactor_ready or bool(visual_redactor is not None and getattr(visual_redactor, "ready", False))
    bf = _sg.check_blindfold(
        live,
        _sg.blindfold_config_from_config(config, redactor_ready=redactor_ready),
    )
    if not bf.blocked:
        return (None, live)
    if keyframe_ring is not None:
        keyframe_ring.purge_blindfold()
    if desktop_gbuffer is not None:
        desktop_gbuffer.purge_blindfold()
    return (f"sensitive_app_blindfold: {bf.reason}", live)


_TARGET_BLINDFOLD_ACTIONS: frozenset[str] = frozenset({"open_url", "open_app", "focus_app", "focus_tab"})


def check_step_target_blindfold(
    step: Any,
    probe: ContextProbe,
    config: OpenDiveConfig,
    visual_redactor: Any | None = None,
    *,
    keyframe_ring: Any | None = None,
    desktop_gbuffer: Any | None = None,
    visual_redactor_ready: bool = False,
) -> str | None:
    """Check Blindfold against target URL/app/tab before dispatching navigation visual steps."""
    act = str(getattr(step, "action", "") or "").strip().lower()
    if act not in _TARGET_BLINDFOLD_ACTIONS:
        return None
    raw_target = str(getattr(step, "text", None) or getattr(step, "label", None) or "").strip()
    if not raw_target:
        return None
    if act == "open_url":
        url = raw_target if raw_target.lower().startswith(("http://", "https://")) else f"https://{raw_target}"
        target_probe = probe.model_copy(update={"active_url": url, "active_window_title": raw_target})
    else:
        url_hint = raw_target if "." in raw_target else None
        target_probe = probe.model_copy(update={"active_app": raw_target, "active_window_title": raw_target, "active_url": url_hint})
    redactor_ready = visual_redactor_ready or bool(visual_redactor is not None and getattr(visual_redactor, "ready", False))
    bf = _sg.check_blindfold(target_probe, _sg.blindfold_config_from_config(config, redactor_ready=redactor_ready))
    if not bf.blocked:
        return None
    if keyframe_ring is not None:
        keyframe_ring.purge_blindfold()
    if desktop_gbuffer is not None:
        desktop_gbuffer.purge_blindfold()
    return f"sensitive_app_blindfold: {bf.reason}"


def extract_question_options(step: Any) -> tuple[str, ...]:
    """Extract 2-4 concise speakable options from a Vision ``ask_user`` step."""
    import re as _re

    raw = [o.strip() for o in (getattr(step, "options", None) or ()) if o and o.strip()]
    text = getattr(step, "text", None) or ""
    if not raw and text and ":" in text:
        tail = text.rsplit(":", 1)[1].strip().rstrip("?.!")
        parts = _re.split(r"\s*,\s*(?:or\s+)?|\s+or\s+", tail, flags=_re.IGNORECASE)
        parsed = [p.strip(" \"'?.!") for p in parts if p.strip(" \"'?.!")]
        raw = [f"{p[0].upper()}{p[1:]}" for p in parsed if len(p) <= 48] if len(parsed) >= 2 else []
    return tuple(raw[:4])


def unmap_drag_end(step: Any, transform: _vt.LetterboxTransform) -> tuple[float, float] | None:
    """Unmap normalized ``(end_x, end_y)`` drag destination into logical screen coordinates."""
    if getattr(step, "action", "") == "drag" and step.end_x is not None and step.end_y is not None:
        with contextlib.suppress(_vt.OutOfContentBoundsError):
            ept = _vt.unmap_normalized_point(step.end_x, step.end_y, transform, strict_content_bounds=True)
            return (ept.x, ept.y)
    return None


__all__ = [
    "HighlightStyle", "check_live_blindfold_and_purge", "check_step_target_blindfold", "emit_action_animation",
    "extract_question_options", "realign_recrop_transform", "resolve_action_animation_style",
    "start_speculative_gbuffer_refresh", "unmap_drag_end",
]
