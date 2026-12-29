"""Parallel live Desktop G-Buffer fusion (Browser DOM + Neural Engine OCR + UIA) with [0..1000] centers."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v37_runtime_wiring as _v37
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_mcp import foveated_escalation as _fe
from opendive_mcp import vision_tier3 as _vt
from opendive_os.base import OSAdapter
from opendive_os.macos_input import is_browser_process
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenPoint

_INTERACTIVE_ROLES: frozenset[str] = frozenset({
    "button", "btn", "link", "lnk", "input", "inp", "textbox", "searchbox",
    "combobox", "sel", "tab", "menuitem", "item", "checkbox", "chk", "switch", "sw",
})
_MAX_PROMPT_ELEMENTS = 40
_MAX_PROMPT_CHARS = 2400


def extract_dom_gbuffer_elements(
    snapshot: Mapping[str, Any] | None, *, active_app: str = "",
) -> tuple[dict[str, Any], ...]:
    """Normalize live Browser Bridge ``dom_snapshot`` items strictly when a browser is frontmost."""
    if not isinstance(snapshot, Mapping):
        return ()
    if active_app and not is_browser_process(active_app):
        return ()
    raw_items = snapshot.get("items") or snapshot.get("elements") or ()
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return ()
    out: list[dict[str, Any]] = []
    for item in raw_items[:120]:
        if not isinstance(item, Mapping):
            continue
        rect = item.get("rect") or item.get("bounds")
        if not isinstance(rect, Mapping):
            continue
        w, h = float(rect.get("width", rect.get("w", 0.0)) or 0.0), float(rect.get("height", rect.get("h", 0.0)) or 0.0)
        if w <= 1.0 or h <= 1.0:
            continue
        label = str(item.get("text") or item.get("label") or item.get("ariaLabel") or "").strip()
        role = str(item.get("role") or item.get("tag") or "control").strip().lower()
        if not label and role not in {"input", "textarea", "textbox", "searchbox", "select"}:
            continue
        out.append({
            "id": str(item.get("ref") or item.get("id") or ""),
            "ref_id": str(item.get("ref") or ""),
            "label": label[:96] or role,
            "role": role,
            "rect": {
                "x": float(rect.get("x", rect.get("left", 0.0)) or 0.0),
                "y": float(rect.get("y", rect.get("top", 0.0)) or 0.0),
                "width": w,
                "height": h,
            },
            "enabled": not bool(item.get("disabled", False)),
            "is_password": bool(item.get("isPassword", False)) or str(item.get("inputType", "")).lower() == "password",
            "supports_invoke": role in _INTERACTIVE_ROLES,
        })
    return tuple(out)


async def fetch_live_dom_elements(
    browser_bridge: Any | None, *, active_app: str, safety: Any, probe: ContextProbe, timeout_s: float = 0.14,
) -> tuple[dict[str, Any], ...]:
    """Best-effort fast DOM element pull (~5-15 ms) when Browser Bridge is connected to the frontmost browser."""
    if browser_bridge is None or not getattr(browser_bridge, "is_connected", False):
        return ()
    if active_app and not is_browser_process(active_app):
        return ()
    with contextlib.suppress(Exception):
        snap = await browser_bridge.dom_snapshot(probe=probe, safety=safety, timeout_s=timeout_s)
        return extract_dom_gbuffer_elements(snap, active_app=active_app)
    return ()


async def refresh_gbuffer_for_visual_step(
    *,
    gbuffer: DesktopGBuffer | None,
    probe: ContextProbe,
    active_app: str,
    config: OpenDiveConfig,
    adapter: OSAdapter | None = None,
    win_native_rpc: WinNativeRpcClient | None = None,
    browser_bridge: Any | None = None,
    image: Any | None = None,
    window_bounds: Any | None = None,
    visual_detector: Any | None = None,
    visual_redactor_ready: bool = False,
    timeout_s: float = 0.25,
) -> None:
    """Refresh ``DesktopGBuffer`` in parallel (DOM + Neural Engine OCR / UIA + ONNX visual boxes)."""
    if gbuffer is None:
        return
    in_test = os.environ.get("OPENDIVE_TEST_MODE") == "1" or "PYTEST_CURRENT_TEST" in os.environ
    want_dom = bool(browser_bridge is not None and getattr(browser_bridge, "is_connected", False) and (not active_app or is_browser_process(active_app)))
    want_rpc = bool(win_native_rpc is not None and not in_test)
    want_img = image is not None and (visual_detector is not None or not in_test)
    if not want_dom and not want_rpc and not want_img:
        return

    eff_probe = probe.model_copy(update={"active_app": active_app or probe.active_app})
    dom_elems: tuple[dict[str, Any], ...] = ()
    vis_marks: tuple[dict[str, Any], ...] = ()

    async def _run_vis_det() -> tuple[dict[str, Any], ...]:
        if image is None:
            return ()
        det = visual_detector
        if det is None:
            from opendive_mcp.gbuffer_vision_onnx import get_default_ui_detector

            det = get_default_ui_detector()
        if det is None or not getattr(det, "available", True):
            return ()
        with contextlib.suppress(Exception):
            return await asyncio.wait_for(
                asyncio.to_thread(det.detect_gbuffer_dicts, image, window_bounds=window_bounds),
                timeout=min(0.18, timeout_s),
            )
        return ()

    if want_dom and want_img:
        dom_elems, vis_marks = await asyncio.gather(
            fetch_live_dom_elements(browser_bridge, active_app=active_app, safety=config.safety, probe=eff_probe, timeout_s=min(0.14, timeout_s)),
            _run_vis_det(),
        )
    elif want_dom:
        dom_elems = await fetch_live_dom_elements(
            browser_bridge, active_app=active_app, safety=config.safety, probe=eff_probe, timeout_s=min(0.14, timeout_s),
        )
    elif want_img:
        vis_marks = await _run_vis_det()

    if want_rpc or dom_elems or vis_marks or (want_img and not in_test):
        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                asyncio.to_thread(
                    _v37.refresh_desktop_gbuffer,
                    gbuffer,
                    eff_probe,
                    config=config,
                    adapter=adapter,
                    win_native_rpc=win_native_rpc if want_rpc else None,
                    image=image if (want_img and not in_test) else None,
                    window_bounds=window_bounds if (want_img and not in_test) else None,
                    dom_elements=dom_elems,
                    mog_marks=vis_marks,
                    visual_redactor_ready=visual_redactor_ready,
                ),
                timeout=timeout_s,
            )


def find_gbuffer_anchor_at_point(
    gbuffer: DesktopGBuffer | None,
    logical_xy: tuple[float, float] | None,
    *,
    max_dist_px: float = 48.0,
) -> str:
    """Return the best G-Buffer text/DOM/visual label containing or closest to ``logical_xy``."""
    if gbuffer is None or logical_xy is None:
        return ""
    px, py = logical_xy
    best_lbl, best_rank = "", (2, 1e9)
    for el in gbuffer.snapshot().elements:
        lbl = (el.label or "").strip()
        if not lbl or lbl == "[REDACTED]" or len(lbl) > 80:
            continue
        x, y, w, h = el.bounds
        if w <= 1.0 or h <= 1.0:
            continue
        inside = (x - 4.0) <= px <= (x + w + 4.0) and (y - 4.0) <= py <= (y + h + 4.0)
        cx, cy = x + w * 0.5, y + h * 0.5
        dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        if not inside and dist > max_dist_px:
            continue
        src_pri = 0 if el.source in {"dom", "uia", "ax"} else (1 if el.source == "ocr" else 2)
        rank = (0 if inside else 1, src_pri * 100.0 + dist)
        if rank < best_rank:
            best_rank, best_lbl = rank, lbl
    return best_lbl


def format_gbuffer_for_vlm(
    adapter: OSAdapter | None,
    gbuffer: DesktopGBuffer | None = None,
    escalation: Any | None = None,
    *,
    transform: _vt.LetterboxTransform | None = None,
) -> str:
    """Build open-windows + pixel-exact ``@(nx, ny)`` G-Buffer element map for the VLM prompt."""
    if transform is None or gbuffer is None or not (snap := gbuffer.snapshot()).elements:
        return _v37.format_v37_visual_context(adapter, gbuffer, escalation)

    open_wins = _v36.format_open_windows_context(adapter)
    ranked = sorted(
        snap.elements,
        key=lambda e: (
            -int(e.source in {"dom", "uia", "ax"}),
            -int(e.role.lower() in _INTERACTIVE_ROLES or e.supports_invoke),
            round(e.bounds[1]),
            round(e.bounds[0]),
        ),
    )[:_MAX_PROMPT_ELEMENTS]

    header = f"Active app: {snap.app_id or 'unknown'} | Sources: {','.join(snap.sources_used) or 'none'} | Elements ({len(ranked)}/{len(snap.elements)}, exact [0..1000] centers):"
    lines, total_len = [header], len(header)
    for el in ranked:
        cx, cy = el.center
        # Exclude macOS global top menu bar chrome (File/Edit/View/Window/Help) from OCR hints.
        if sys.platform == "darwin" and el.source == "ocr" and cy < 28.0:
            continue
        nx, ny = _vt.map_logical_point_to_normalized(ScreenPoint(x=cx, y=cy), transform)
        if not (0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0):
            continue
        lbl = el.label.replace('"', "'")[:64]
        src_tag = "vis" if el.source == "mog" else el.source
        line = f'- [{src_tag}:{el.role}] "{lbl}" @({round(nx)}, {round(ny)})' + (" [disabled]" if not el.enabled else "")
        if total_len + len(line) + 1 > _MAX_PROMPT_CHARS:
            break
        lines.append(line)
        total_len += len(line) + 1

    return _fe.build_gbuffer_prompt_context(
        scene_summary="\n".join(lines),
        open_windows_text=open_wins,
        ax_coverage_ratio=snap.ax_coverage_ratio,
        escalation_level=escalation.level if escalation is not None else "level2_global",
    )


__all__ = [
    "extract_dom_gbuffer_elements",
    "fetch_live_dom_elements",
    "find_gbuffer_anchor_at_point",
    "format_gbuffer_for_vlm",
    "refresh_gbuffer_for_visual_step",
]
