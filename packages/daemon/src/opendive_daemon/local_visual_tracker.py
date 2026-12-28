"""Zero-LLM intra-task local visual target tracker (pure NumPy FFT ZNCC + Sobel double-angle).

After Vision locates Target #1 on a repetitive visual clicking task (e.g. moving targets,
dismissing repeated badges/popups, clicking matching icons), extracts a DPI-aware template
from the verified Step-1 click and runs a bounded local capture-match-click loop (~20 ms
match time, $0, 0 LLM calls) across the full active window while honoring Blindfold,
MouseGuard, 2xEsc, and per-click visual verification.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from opendive_daemon import icon_cache as _ic
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.diag_log import log_diag
from opendive_mcp import vision_tier3 as _vt
from opendive_os import native_actions as _na
from opendive_protocol import events as _ev
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect

if TYPE_CHECKING:
    from opendive_daemon.visual_batch_runner import VisualRunState
    from opendive_daemon.visual_executor import VisualActionExecutor

_WORK_MAX_EDGE = 960
_DEFAULT_LOGICAL_PATCH_PX = 84.0
_MIN_LOGICAL_PATCH_PX = 28.0
_MAX_LOGICAL_PATCH_PX = 160.0
_MIN_WORK_PATCH_PX = 16
_MAX_WORK_PATCH_PX = 96
_MIN_COMB_SCORE = 0.62
_HIGH_CONF_MULTI_TARGET_SCORE = 0.78
_MIN_MARGIN = 0.14
_ROI_CHANGE_MAD_MIN = 2.8
DEFAULT_MAX_LOCAL_HITS = 60

_REPEAT_GOAL_RE = re.compile(
    r"(?i)\b(?:"
    r"aim\s*trainer|aim\s*test|human\s*benchmark\s*aim|"
    r"click\s+(?:all|every|each)\b|hit\s+(?:all|every|the)\s+targets?|"
    r"keep\s+clicking\b|pop\s+(?:all|every)\b|"
    r"dismiss\s+(?:all|every)\b|close\s+(?:all|every)\s+(?:popups?|alerts?|toasts?|notifications?)"
    r")\b"
)


@dataclass(frozen=True, slots=True)
class VisualTargetTemplate:
    """DPI-normalized edge + double-angle template locked from a verified Step-1 click."""

    label: str
    app_id: str
    work_scale: float
    tpl_mag: NDArray[np.float32]
    tpl_cos2: NDArray[np.float32]
    tpl_sin2: NDArray[np.float32]
    edge_mask: NDArray[np.bool_]
    logical_size: tuple[float, float]


@dataclass(frozen=True, slots=True)
class LocalTrackMatch:
    """Full-window local target detection result in logical OS coordinates."""

    matched: bool
    center_xy: tuple[float, float]
    bounds: ScreenRect
    score: float
    margin: float
    elapsed_ms: float


def goal_implies_repeat_target(goal: str) -> bool:
    """Return True when the user's goal asks for repeated clicks on the same visual target."""
    return bool(_REPEAT_GOAL_RE.search(goal or ""))


def _to_work_gray(img: Image.Image, work_scale: float) -> NDArray[np.float32]:
    gray = img.convert("L")
    if work_scale < 0.999:
        nw = max(32, round(gray.width * work_scale))
        nh = max(32, round(gray.height * work_scale))
        gray = gray.resize((nw, nh), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


def _fft_zncc_map(haystack: NDArray[np.float32], needle: NDArray[np.float32]) -> NDArray[np.float32]:
    """O(N log N) pure-NumPy 2D ZNCC via real FFT + integral-image local variance."""
    hh, hw = haystack.shape
    nh, nw = needle.shape
    if hh < nh or hw < nw or nh < 4 or nw < 4:
        return np.empty((0, 0), dtype=np.float32)

    t = needle - float(needle.mean())
    t_norm = float(np.sqrt(np.sum(t * t)))
    if t_norm < 1e-4:
        return np.zeros((hh - nh + 1, hw - nw + 1), dtype=np.float32)
    t_unit = t / t_norm

    oh, ow = hh - nh + 1, hw - nw + 1
    fh = 1 << (hh - 1).bit_length()
    fw = 1 << (hw - 1).bit_length()

    f_h = np.fft.rfft2(haystack, s=(fh, fw))
    f_t = np.fft.rfft2(t_unit[::-1, ::-1], s=(fh, fw))
    corr_full = np.fft.irfft2(f_h * f_t, s=(fh, fw))
    corr = corr_full[nh - 1 : nh - 1 + oh, nw - 1 : nw - 1 + ow]

    ii = np.pad(haystack.astype(np.float64), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    ii2 = np.pad(haystack.astype(np.float64) ** 2, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    s = ii[nh:, nw:] - ii[:oh, nw:] - ii[nh:, :ow] + ii[:oh, :ow]
    s2 = ii2[nh:, nw:] - ii2[:oh, nw:] - ii2[nh:, :ow] + ii2[:oh, :ow]
    var = np.maximum(s2 - (s * s) / float(nh * nw), 1e-6)
    return (corr / np.sqrt(var)).astype(np.float32)


def _estimate_target_box_px(
    before_gray: NDArray[np.float32],
    after_gray: NDArray[np.float32] | None,
    cx_px: float,
    cy_px: float,
    scale_x: float,
    scale_y: float,
) -> tuple[int, int, int, int]:
    """Estimate a tight pixel crop around the clicked target using the before/after click delta."""
    h, w = before_gray.shape
    default_w = _DEFAULT_LOGICAL_PATCH_PX * scale_x
    default_h = _DEFAULT_LOGICAL_PATCH_PX * scale_y
    min_w, max_w = _MIN_LOGICAL_PATCH_PX * scale_x, _MAX_LOGICAL_PATCH_PX * scale_x
    min_h, max_h = _MIN_LOGICAL_PATCH_PX * scale_y, _MAX_LOGICAL_PATCH_PX * scale_y

    if after_gray is not None and after_gray.shape == before_gray.shape:
        rad_x = round(max_w * 0.65)
        rad_y = round(max_h * 0.65)
        x0 = max(0, round(cx_px) - rad_x)
        y0 = max(0, round(cy_px) - rad_y)
        x1 = min(w, round(cx_px) + rad_x)
        y1 = min(h, round(cy_px) + rad_y)
        diff = np.abs(before_gray[y0:y1, x0:x1] - after_gray[y0:y1, x0:x1])
        changed = diff >= 14.0
        frac = float(np.mean(changed)) if changed.size else 0.0
        # Use delta bbox only when the click changed a localized object (not the entire screen).
        if 0.015 <= frac <= 0.72:
            ys, xs = np.nonzero(changed)
            bx0, bx1 = int(xs.min()) + x0, int(xs.max()) + x0 + 1
            by0, by1 = int(ys.min()) + y0, int(ys.max()) + y0 + 1
            bw, bh = float(bx1 - bx0), float(by1 - by0)
            if min_w * 0.75 <= bw <= max_w and min_h * 0.75 <= bh <= max_h:
                box_cx, box_cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
                aspect = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
                offset_ok = abs(box_cx - cx_px) <= bw * 0.25 and abs(box_cy - cy_px) <= bh * 0.25
                if aspect <= 1.35 and offset_ok:
                    pad_x, pad_y = max(2, round(bw * 0.12)), max(2, round(bh * 0.12))
                    return (max(0, bx0 - pad_x), max(0, by0 - pad_y), min(w, bx1 + pad_x), min(h, by1 + pad_y))
                # If nearby text/subtitles also disappeared, fall back to a centered square using the tighter axis.
                side = max(min_w, min(max_w, min(bw, bh) * 1.15))
                half_s = round(side * 0.5)
                sx0 = max(0, min(w - 2 * half_s, round(cx_px) - half_s))
                sy0 = max(0, min(h - 2 * half_s, round(cy_px) - half_s))
                return (sx0, sy0, min(w, sx0 + 2 * half_s), min(h, sy0 + 2 * half_s))

    half_w = round(max(min_w, min(max_w, default_w)) * 0.5)
    half_h = round(max(min_h, min(max_h, default_h)) * 0.5)
    x0 = max(0, min(w - 2 * half_w, round(cx_px) - half_w))
    y0 = max(0, min(h - 2 * half_h, round(cy_px) - half_h))
    return (x0, y0, min(w, x0 + 2 * half_w), min(h, y0 + 2 * half_h))


def _build_template_from_box(
    b_work: NDArray[np.float32], box: tuple[int, int, int, int], *, label: str, app_id: str,
    work_scale: float, sx: float, sy: float, cx_px: float, cy_px: float,
) -> VisualTargetTemplate | None:
    wh, ww = b_work.shape
    x0, y0, x1, y1 = box
    tw, th = x1 - x0, y1 - y0
    if tw < _MIN_WORK_PATCH_PX or th < _MIN_WORK_PATCH_PX or tw > _MAX_WORK_PATCH_PX or th > _MAX_WORK_PATCH_PX:
        cw, ch = max(_MIN_WORK_PATCH_PX, min(_MAX_WORK_PATCH_PX, tw)), max(_MIN_WORK_PATCH_PX, min(_MAX_WORK_PATCH_PX, th))
        x0, y0 = max(0, min(ww - cw, round(cx_px - cw * 0.5))), max(0, min(wh - ch, round(cy_px - ch * 0.5)))
        x1, y1, tw, th = x0 + cw, y0 + ch, cw, ch
    patch = b_work[y0:y1, x0:x1]
    if patch.size == 0 or float(patch.std()) < 3.0:
        return None
    tpl_mag, tpl_cos2, tpl_sin2 = _ic._sobel_and_double_angle(patch)
    edge_mask = tpl_mag >= max(float(np.percentile(tpl_mag, 65.0)), 1e-3)
    if not np.any(edge_mask):
        return None
    return VisualTargetTemplate(label=(label or "target").strip()[:48], app_id=app_id.strip().lower(), work_scale=work_scale, tpl_mag=tpl_mag, tpl_cos2=tpl_cos2, tpl_sin2=tpl_sin2, edge_mask=edge_mask, logical_size=(float(tw) / sx, float(th) / sy))


def extract_visual_target_template(
    *, label: str, app_id: str, before_img: Image.Image, after_img: Image.Image | None,
    logical_xy: tuple[float, float], window_bounds: ScreenRect,
) -> VisualTargetTemplate | None:
    """Build a DPI-normalized Sobel + double-angle template, self-calibrating against ``after_img``."""
    fw, fh = before_img.size
    if fw < 64 or fh < 64 or window_bounds.width <= 0 or window_bounds.height <= 0:
        return None
    work_scale = min(1.0, float(_WORK_MAX_EDGE) / float(max(fw, fh)))
    b_work = _to_work_gray(before_img, work_scale)
    a_work = _to_work_gray(after_img, work_scale) if after_img is not None else None
    wh, ww = b_work.shape
    sx, sy = ww / float(window_bounds.width), wh / float(window_bounds.height)
    cx_px, cy_px = (logical_xy[0] - float(window_bounds.x)) * sx, (logical_xy[1] - float(window_bounds.y)) * sy
    if not (0.0 <= cx_px < ww and 0.0 <= cy_px < wh):
        return None

    cand_boxes: list[tuple[int, int, int, int]] = [_estimate_target_box_px(b_work, a_work, cx_px, cy_px, sx, sy)]
    if after_img is not None:
        for side_log in (68.0, 88.0, 108.0):
            hw, hh = max(8, round(side_log * sx * 0.5)), max(8, round(side_log * sy * 0.5))
            bx0, by0 = max(0, min(ww - 2 * hw, round(cx_px) - hw)), max(0, min(wh - 2 * hh, round(cy_px) - hh))
            cand_boxes.append((bx0, by0, min(ww, bx0 + 2 * hw), min(wh, by0 + 2 * hh)))
    cands = [t for box in dict.fromkeys(cand_boxes) if (t := _build_template_from_box(b_work, box, label=label, app_id=app_id, work_scale=work_scale, sx=sx, sy=sy, cx_px=cx_px, cy_px=cy_px)) is not None]
    if not cands:
        return None
    if after_img is None or len(cands) == 1:
        return cands[0]
    best_tpl, best_m = cands[0], match_visual_template(after_img, cands[0], window_bounds=window_bounds)
    for tpl in cands[1:]:
        m = match_visual_template(after_img, tpl, window_bounds=window_bounds)
        if m.score > best_m.score:
            best_tpl, best_m = tpl, m
    log_diag(f"local_track_init: ok={best_m.matched} score={best_m.score} margin={best_m.margin} ms={best_m.elapsed_ms:.1f}")
    return best_tpl


def match_visual_template(
    screen_img: Image.Image,
    template: VisualTargetTemplate,
    *,
    window_bounds: ScreenRect,
    min_score: float = _MIN_COMB_SCORE,
) -> LocalTrackMatch:
    """Locate ``template`` anywhere in ``screen_img`` at single native scale (~10-20 ms on M1)."""
    t0 = time.perf_counter()
    work = _to_work_gray(screen_img, template.work_scale)
    wh, ww = work.shape
    th, tw = template.tpl_mag.shape
    if wh < th + 4 or ww < tw + 4:
        return LocalTrackMatch(False, (0.0, 0.0), ScreenRect(x=0.0, y=0.0, width=1.0, height=1.0), 0.0, 0.0, (time.perf_counter() - t0) * 1000.0)

    roi_mag, roi_cos2, roi_sin2 = _ic._sobel_and_double_angle(work)
    coarse_roi = roi_mag[::2, ::2]
    coarse_tpl = template.tpl_mag[::2, ::2]
    cmap = _fft_zncc_map(coarse_roi, coarse_tpl)
    if cmap.size == 0:
        return LocalTrackMatch(False, (0.0, 0.0), ScreenRect(x=0.0, y=0.0, width=1.0, height=1.0), 0.0, 0.0, (time.perf_counter() - t0) * 1000.0)

    # Extract top-5 non-overlapping coarse candidates.
    cwork = cmap.copy()
    sup_r = max(3, min(coarse_tpl.shape[0], coarse_tpl.shape[1]) // 2)
    peaks: list[tuple[int, int]] = []
    for _ in range(5):
        idx = int(np.argmax(cwork))
        val = float(cwork.flat[idx])
        if val < 0.28:
            break
        py, px = divmod(idx, cwork.shape[1])
        peaks.append((py * 2, px * 2))
        cwork[max(0, py - sup_r) : py + sup_r + 1, max(0, px - sup_r) : px + sup_r + 1] = -2.0

    best_score = -1.0
    second_score = -1.0
    best_xy = (0, 0)
    sep_dist = max(8.0, float(min(tw, th)) * 0.5)

    for cy0, cx0 in peaks:
        ly0, lx0 = max(0, cy0 - 4), max(0, cx0 - 4)
        ly1, lx1 = min(wh, cy0 + th + 4), min(ww, cx0 + tw + 4)
        fmap = _ic._zncc_map_fast(roi_mag[ly0:ly1, lx0:lx1], template.tpl_mag)
        if fmap.size == 0:
            continue
        fy, fx = divmod(int(np.argmax(fmap)), fmap.shape[1])
        zncc_val = float(fmap[fy, fx])
        ay, ax = ly0 + fy, lx0 + fx
        orient = _ic._double_angle_score(
            roi_cos2[ay : ay + th, ax : ax + tw],
            roi_sin2[ay : ay + th, ax : ax + tw],
            template.tpl_cos2,
            template.tpl_sin2,
            template.edge_mask,
        )
        comb = 0.65 * zncc_val + 0.35 * orient
        if comb > best_score:
            if math.hypot(ax - best_xy[0], ay - best_xy[1]) >= sep_dist:
                second_score = max(second_score, best_score)
            best_score, best_xy = comb, (ax, ay)
        elif comb > second_score and math.hypot(ax - best_xy[0], ay - best_xy[1]) >= sep_dist:
            second_score = comb

    margin = best_score - max(0.0, second_score)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    matched = best_score >= min_score and (margin >= _MIN_MARGIN or best_score >= _HIGH_CONF_MULTI_TARGET_SCORE)

    sx = float(window_bounds.width) / float(ww)
    sy = float(window_bounds.height) / float(wh)
    bx = float(window_bounds.x) + best_xy[0] * sx
    by = float(window_bounds.y) + best_xy[1] * sy
    bw, bh = max(1.0, tw * sx), max(1.0, th * sy)
    return LocalTrackMatch(
        matched=matched,
        center_xy=(bx + bw * 0.5, by + bh * 0.5),
        bounds=ScreenRect(x=bx, y=by, width=bw, height=bh, display_scale=window_bounds.display_scale),
        score=round(best_score, 4),
        margin=round(margin, 4),
        elapsed_ms=round(elapsed_ms, 2),
    )


def _roi_changed_locally(
    before_img: Image.Image, after_img: Image.Image, xy: tuple[float, float], bounds: ScreenRect, half_logical: float = 48.0
) -> bool:
    """Fast local ROI mean-abs-diff check verifying the clicked target reacted or moved."""
    if before_img.size != after_img.size or bounds.width <= 0 or bounds.height <= 0:
        return True
    w, h = before_img.size
    sx, sy = w / float(bounds.width), h / float(bounds.height)
    cx = (xy[0] - float(bounds.x)) * sx
    cy = (xy[1] - float(bounds.y)) * sy
    rx, ry = max(8, round(half_logical * sx)), max(8, round(half_logical * sy))
    x0, y0 = max(0, round(cx) - rx), max(0, round(cy) - ry)
    x1, y1 = min(w, round(cx) + rx), min(h, round(cy) + ry)
    if x1 <= x0 or y1 <= y0:
        return True
    a = np.asarray(before_img.crop((x0, y0, x1, y1)).convert("L"), dtype=np.float32)
    b = np.asarray(after_img.crop((x0, y0, x1, y1)).convert("L"), dtype=np.float32)
    return float(np.mean(np.abs(a - b))) >= _ROI_CHANGE_MAD_MIN


async def run_local_visual_tracking_burst(
    ex: VisualActionExecutor,
    st: VisualRunState,
    template: VisualTargetTemplate,
    *,
    initial_capture: tuple[_vt.CapturedWindow, Image.Image],
    step_idx: int,
    max_hits: int = DEFAULT_MAX_LOCAL_HITS,
    paint_wait_s: float = 0.02,
    miss_recheck_s: float = 0.04,
    click_fn: Callable[..., Any] | None = None,
) -> tuple[int, tuple[_vt.CapturedWindow, Image.Image], AgentRunResult | None]:
    """Run a bounded $0 local capture-match-click burst until no targets remain or aborted."""
    hits, consecutive_misses = 0, 0
    cur_cap, cur_img = initial_capture
    t_burst = time.perf_counter()
    use_custom_runner = click_fn is None and ex._action_runner is not _na.click_point and ex._action_runner.__name__ != "execute_visual_action"

    def _do_click(cx: float, cy: float) -> tuple[bool, str]:
        if click_fn is not None:
            r = click_fn(cx, cy, button="left", clicks=1, instant=True)
            return (bool(r.ok), str(r.message)) if hasattr(r, "ok") else (bool(r[0]), str(r[1]))
        if use_custom_runner:
            from opendive_mcp.visual_planner import VisualPlanStep
            return ex._action_runner(
                VisualPlanStep(action="click", label=template.label),
                logical_xy=(cx, cy), adapter=ex.adapter, abort_check=st.abort_check,
            )
        r = _na.click_point(cx, cy, button="left", clicks=1, instant=True)
        return (bool(r.ok), str(r.message))

    while hits < max_hits:
        if (veto := ex._check_control_gates(step=None, step_idx=step_idx, task_id=st.resolved_task_id, epoch=st.epoch, abort_check=st.abort_check, history=st.history)) is not None:
            return (hits, (cur_cap, cur_img), veto)
        if (bf_msg := _v38.check_live_blindfold_and_purge(st.probe, config=ex.config, adapter=ex.adapter, keyframe_ring=ex.keyframe_ring, desktop_gbuffer=ex.desktop_gbuffer, visual_redactor=ex.visual_redactor)[0]) is not None:
            return (hits, (cur_cap, cur_img), AgentRunResult(status="blocked", message=bf_msg, tier=ExecutionTier.TIER3A, steps_taken=step_idx + hits, history=st.history))
        if (switched := ex._switched_away_app(step_idx=step_idx + 1, expected_app=st.expected_app, prev_nav_action=False, goal=st.goal)) is not None:
            return (hits, (cur_cap, cur_img), AgentRunResult(status="ok", message=f"Paused - you switched to {switched}", tier=ExecutionTier.TIER3A, steps_taken=step_idx + hits, history=st.history))

        match = await asyncio.to_thread(match_visual_template, cur_img, template, window_bounds=cur_cap.window_bounds)
        if not match.matched:
            if miss_recheck_s > 0:
                await asyncio.sleep(miss_recheck_s)
            cur_cap, cur_img = await asyncio.to_thread(ex._capture_screen)
            match = await asyncio.to_thread(match_visual_template, cur_img, template, window_bounds=cur_cap.window_bounds)
            if not match.matched:
                break

        if st.mode == ExecutionMode.DRY_RUN:
            msg = f"[dry-run] Local visual lock matched '{template.label}' at ({match.center_xy[0]:.0f}, {match.center_xy[1]:.0f})"
            return (hits, (cur_cap, cur_img), AgentRunResult(status="dry_run", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=step_idx, history=[*st.history, msg], target_bounds=match.bounds))

        cx, cy = match.center_xy
        ex._emit(_ev.OverlayHighlightEvent(target_id="local-track", bounds=match.bounds, label=f"{template.label} #{hits + 1}", style="ring", ttl_ms=260))
        if hits == 0 or (hits + 1) % 3 == 0:
            ex._emit(_ev.StatusUpdateEvent(phase="acting", detail=f"Local tracking · {hits + 1} hits · $0"))
        ok, desc = await asyncio.to_thread(_do_click, cx, cy)
        if not ok:
            log_diag(f"local_track_click_err: hits={hits} msg={desc!r}")
            break
        if paint_wait_s > 0:
            await asyncio.sleep(paint_wait_s)
        next_cap, next_img = await asyncio.to_thread(ex._capture_screen)
        changed = _roi_changed_locally(cur_img, next_img, (cx, cy), cur_cap.window_bounds, half_logical=max(template.logical_size) * 0.6)
        cur_cap, cur_img = next_cap, next_img
        if changed:
            hits += 1
            consecutive_misses = 0
        else:
            consecutive_misses += 1
            if consecutive_misses >= 2:
                break

    elapsed_ms = (time.perf_counter() - t_burst) * 1000.0
    log_diag(f"local_track_burst: hits={hits} ms={elapsed_ms:.1f}")
    if hits > 0:
        st.local_track_hits += hits
        avg_ms = elapsed_ms / float(hits)
        note = f"[LOCAL VISUAL TRACKER: clicked '{template.label}' {hits}x locally ($0, 0 LLM calls, avg {avg_ms:.0f} ms/hit); inspect current screen - emit done if finished]"
        st.history.append(note)
        st.step_ledger.record(step_index=step_idx, obs_id=f"local-{hits}", action="click", label=template.label, outcome=note, changed=True, major_jump=True)
        log_diag(f"local_track_burst: label={template.label!r} hits={hits} total_ms={elapsed_ms:.0f} avg_ms={avg_ms:.1f}")
    return (hits, (cur_cap, cur_img), None)


__all__ = [
    "DEFAULT_MAX_LOCAL_HITS",
    "LocalTrackMatch",
    "VisualTargetTemplate",
    "extract_visual_target_template",
    "goal_implies_repeat_target",
    "match_visual_template",
    "run_local_visual_tracking_burst",
]
