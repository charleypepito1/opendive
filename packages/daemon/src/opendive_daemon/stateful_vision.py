"""Stateful multi-step Vision engine: Local Change-Wait, WorldState memory, Text-First Delta & ROI crops."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from opendive_daemon.desktop_gbuffer import GBufferElement, GBufferSnapshot, TileChurnGovernor
from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_protocol.events import ScreenPoint, ScreenRect

ObservationMode = Literal["text_only", "roi", "full"]
NextObsHint = Literal["auto", "text_only", "roi", "full"]

MAX_STATE_SUMMARY_CHARS = 320
MAX_TEXT_ONLY_STREAK = 3
ROI_MAX_AREA_FRACTION = 0.45
ROI_MIN_EDGE_PX = 96
ROI_PAD_FRACTION = 0.16
ROI_CANVAS_SIZE = 640
CHANGE_WAIT_POLL_S = 0.12
CHANGE_WAIT_SETTLE_S = 0.12
CHANGE_WAIT_MAD_THRESHOLD = 1.6


def _url_origin(url: str | None) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        return f"{parts.scheme.lower()}://{parts.netloc.lower()}" if parts.netloc else raw[:80].lower()
    except Exception:
        return ""


def _same_bounds(a: ScreenRect | None, b: ScreenRect | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return (
        abs(a.x - b.x) <= 4.0
        and abs(a.y - b.y) <= 4.0
        and abs(a.width - b.width) <= 8.0
        and abs(a.height - b.height) <= 8.0
    )


def _frame_sig_32(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)


def compute_changed_roi_box(
    before_img: Image.Image | None,
    after_img: Image.Image,
    *,
    churn_governor: TileChurnGovernor | None = None,
    pad_fraction: float = ROI_PAD_FRACTION,
    max_area_fraction: float = ROI_MAX_AREA_FRACTION,
) -> tuple[int, int, int, int] | None:
    """Return a padded native-pixel bounding box ``(x0, y0, x1, y1)`` when changes are localized."""
    if before_img is None or before_img.size != after_img.size:
        return None
    w, h = after_img.size
    if w < ROI_MIN_EDGE_PX * 2 or h < ROI_MIN_EDGE_PX * 2:
        return None

    # Prefer TileChurnGovernor dirty rects when available (filters out 60 FPS media tiles).
    dirty_rects: tuple[tuple[int, int, int, int], ...] = ()
    if churn_governor is not None:
        report = churn_governor.update(_frame_sig_32(after_img), screen_size=(w, h))
        if report.quiescent or report.suppressed_media_only:
            return None
        dirty_rects = report.dirty_rects

    if dirty_rects:
        x0 = min(r[0] for r in dirty_rects)
        y0 = min(r[1] for r in dirty_rects)
        x1 = max(r[0] + r[2] for r in dirty_rects)
        y1 = max(r[1] + r[3] for r in dirty_rects)
    else:
        g0 = np.asarray(before_img.convert("L").resize((96, 60), Image.Resampling.BILINEAR), dtype=np.float32)
        g1 = np.asarray(after_img.convert("L").resize((96, 60), Image.Resampling.BILINEAR), dtype=np.float32)
        mask = np.abs(g1 - g0) >= 10.0
        ys, xs = np.nonzero(mask)
        if xs.size < 4:
            return None
        x0 = int(xs.min() * w / 96.0)
        x1 = int((xs.max() + 1) * w / 96.0)
        y0 = int(ys.min() * h / 60.0)
        y1 = int((ys.max() + 1) * h / 60.0)

    box_w, box_h = max(ROI_MIN_EDGE_PX, x1 - x0), max(ROI_MIN_EDGE_PX, y1 - y0)
    pad_x = max(40, round(box_w * pad_fraction))
    pad_y = max(40, round(box_h * pad_fraction))
    px0 = max(0, x0 - pad_x)
    py0 = max(0, y0 - pad_y)
    px1 = min(w, max(px0 + ROI_MIN_EDGE_PX, x1 + pad_x))
    py1 = min(h, max(py0 + ROI_MIN_EDGE_PX, y1 + pad_y))
    area_frac = ((px1 - px0) * (py1 - py0)) / float(max(1, w * h))
    if area_frac > max_area_fraction:
        return None
    return (px0, py0, px1, py1)


def prepare_roi_observation(
    base_img: Image.Image,
    window_bounds: ScreenRect,
    roi_box: tuple[int, int, int, int],
    *,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
    canvas_size: int = ROI_CANVAS_SIZE,
) -> tuple[bytes, str, _vt.LetterboxTransform]:
    """Crop a localized ROI in RAM and return ``(frame_bytes, mime, full_screen_aligned_transform)``."""
    img_w, img_h = base_img.size
    x0, y0, x1, y1 = roi_box
    crop = base_img.crop((x0, y0, x1, y1))
    sx = img_w / max(1.0, float(window_bounds.width))
    sy = img_h / max(1.0, float(window_bounds.height))
    roi_bounds = ScreenRect(
        x=window_bounds.x + (x0 / sx),
        y=window_bounds.y + (y0 / sy),
        width=max(1.0, (x1 - x0) / sx),
        height=max(1.0, (y1 - y0) / sy),
        display_scale=window_bounds.display_scale,
    )
    padded, roi_tx = _vt.letterbox_pad_image(crop, canvas_size=canvas_size, window_bounds=roi_bounds)
    frame_bytes, image_mime = encode_fn(_vh.annotate_letterbox_for_vlm(padded, roi_tx))
    return (frame_bytes, image_mime, roi_tx)


def _elem_sig(el: GBufferElement) -> tuple[str, str, int, int]:
    cx, cy = el.center
    return (el.role.lower(), el.label.strip().lower()[:64], round(cx / 16.0), round(cy / 16.0))


def build_gbuffer_delta_text(
    prev_snap: GBufferSnapshot | None,
    curr_snap: GBufferSnapshot | None,
    *,
    transform: _vt.LetterboxTransform | None,
    max_items: int = 24,
) -> tuple[str, int]:
    """Compute a concise text diff of added/changed G-Buffer elements with exact ``@(nx, ny)`` centers."""
    if prev_snap is None or curr_snap is None or not curr_snap.elements:
        return ("", 0)
    prev_sigs = {_elem_sig(e) for e in prev_snap.elements}
    curr_sigs = {_elem_sig(e) for e in curr_snap.elements}
    added = [e for e in curr_snap.elements if _elem_sig(e) not in prev_sigs]
    removed_count = len(prev_sigs - curr_sigs)
    if not added and removed_count == 0:
        return ("", 0)

    lines: list[str] = [f"[STATE DELTA (+{len(added)} / -{removed_count} elements):"]
    for el in added[:max_items]:
        cx, cy = el.center
        coord = ""
        if transform is not None:
            nx, ny = _vt.map_logical_point_to_normalized(ScreenPoint(x=cx, y=cy), transform)
            if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
                coord = f" @({round(nx)}, {round(ny)})"
        lbl = el.label.replace('"', "'")[:64]
        lines.append(f'- +[{el.source}:{el.role}] "{lbl}"{coord}')
    lines.append("]")
    return ("\n".join(lines), len(added) + removed_count)


async def wait_for_screen_response(
    before_img: Image.Image,
    capture_fn: Callable[[], tuple[_vt.CapturedWindow, Image.Image]],
    *,
    max_wait_s: float = 1.8,
    poll_interval_s: float = CHANGE_WAIT_POLL_S,
    settle_s: float = CHANGE_WAIT_SETTLE_S,
    mad_threshold: float = CHANGE_WAIT_MAD_THRESHOLD,
    abort_check: Callable[[], bool] | None = None,
) -> tuple[bool, float, _vt.CapturedWindow | None, Image.Image | None]:
    """Locally poll RAM screenshots until pixels change (0 cloud tokens, instant abort)."""
    t0 = time.perf_counter()
    base_thumb = _vh.ChangeGate._thumbnail(before_img)
    deadline = t0 + max(0.05, float(max_wait_s))
    last_cap: _vt.CapturedWindow | None = None
    last_img: Image.Image | None = None

    while time.perf_counter() < deadline:
        if abort_check is not None and abort_check():
            return (False, (time.perf_counter() - t0) * 1000.0, None, None)
        await asyncio.sleep(min(poll_interval_s, max(0.01, deadline - time.perf_counter())))
        if abort_check is not None and abort_check():
            return (False, (time.perf_counter() - t0) * 1000.0, None, None)
        cap, img = await asyncio.to_thread(capture_fn)
        last_cap, last_img = cap, img
        diff = float(np.mean(np.abs(_vh.ChangeGate._thumbnail(img) - base_thumb)))
        if diff >= mad_threshold:
            if settle_s > 0:
                await asyncio.sleep(settle_s)
                if abort_check is not None and abort_check():
                    return (False, (time.perf_counter() - t0) * 1000.0, None, None)
                last_cap, last_img = await asyncio.to_thread(capture_fn)
            return (True, (time.perf_counter() - t0) * 1000.0, last_cap, last_img)

    return (False, (time.perf_counter() - t0) * 1000.0, last_cap, last_img)


class WorldStateTracker:
    """RAM-only per-task visual/text world state enabling fast text-delta & ROI follow-up turns."""

    def __init__(self) -> None:
        self.state_summary: str = ""
        self.next_obs_hint: NextObsHint = "auto"
        self.expect_external_response: bool = False
        self.consecutive_wait_timeouts: int = 0
        self.anchor_app: str = ""
        self.anchor_url_origin: str = ""
        self.anchor_bounds: ScreenRect | None = None
        self.prev_gbuffer_snap: GBufferSnapshot | None = None
        self.prev_frame: Image.Image | None = None
        self.prev_transform: _vt.LetterboxTransform | None = None
        self.text_only_streak: int = 0
        self.last_step_failed_or_missed: bool = False
        self.last_step_was_action: bool = False
        self.last_action_kind: str = ""
        self.churn_governor: TileChurnGovernor = TileChurnGovernor()
        self._last_churn_frame_id: int | None = None

    def clear(self) -> None:
        """Wipe all retained frames, DOM snapshots, and state summaries (Blindfold safe)."""
        self.state_summary = ""
        self.next_obs_hint = "auto"
        self.expect_external_response = False
        self.consecutive_wait_timeouts = 0
        self.anchor_app = ""
        self.anchor_url_origin = ""
        self.anchor_bounds = None
        self.prev_gbuffer_snap = None
        self.prev_frame = None
        self.prev_transform = None
        self.text_only_streak = 0
        self.last_step_failed_or_missed = False
        self.last_step_was_action = False
        self._last_churn_frame_id = None
        self.last_action_kind = ""
        self.churn_governor.reset()

    def record_step_hints(self, state_summary: str = "", next_obs: str = "auto") -> None:
        clean = " ".join((state_summary or "").split())[:MAX_STATE_SUMMARY_CHARS]
        if clean:
            self.state_summary = clean
        if next_obs in {"auto", "text_only", "roi", "full"}:
            self.next_obs_hint = next_obs  # type: ignore[assignment]

    def note_action_outcome(self, *, changed: bool, nav_shift: bool = False, action_kind: str = "") -> None:
        self.last_step_was_action = True
        self.last_step_failed_or_missed = not changed
        if action_kind:
            self.last_action_kind = action_kind
        if nav_shift:
            self.next_obs_hint = "full"

    def note_model_wait(self) -> None:
        """Learn that this task has an asynchronous UI/opponent response after actions."""
        if self.last_step_was_action:
            self.expect_external_response = True
            self.consecutive_wait_timeouts = 0
        self.last_step_was_action = False

    def note_change_wait_result(self, *, changed: bool) -> None:
        if changed:
            self.consecutive_wait_timeouts = 0
        else:
            self.consecutive_wait_timeouts += 1
            if self.consecutive_wait_timeouts >= 2:
                self.expect_external_response = False

    def build_state_banner(self) -> str | None:
        if not self.state_summary:
            return None
        return f"[LIVE STATE: {self.state_summary}]"

    def decide_mode(
        self,
        *,
        step_idx: int,
        active_app: str,
        active_url: str,
        window_bounds: ScreenRect | None,
        curr_snap: GBufferSnapshot | None,
        delta_count: int,
        curr_frame: Image.Image,
        prefer_escalation: bool = False,
        allow_roi: bool = True,
    ) -> tuple[ObservationMode, tuple[int, int, int, int] | None]:
        """Choose ``text_only``, localized ``roi``, or ``full`` observation for this turn."""
        origin = _url_origin(active_url)
        same_context = (
            step_idx >= 2
            and bool(self.anchor_app)
            and self.anchor_app.lower() == (active_app or "").strip().lower()
            and self.anchor_url_origin == origin
            and _same_bounds(self.anchor_bounds, window_bounds)
        )
        if not same_context or prefer_escalation or self.last_step_failed_or_missed or self.next_obs_hint == "full":
            return ("full", None)

        can_text = (
            self.text_only_streak < MAX_TEXT_ONLY_STREAK
            and curr_snap is not None
            and bool(curr_snap.elements)
            and (
                (self.next_obs_hint == "text_only" and (bool(self.state_summary) or delta_count > 0))
                or (delta_count >= 1 and curr_snap.ax_coverage_ratio >= 0.35)
            )
        )
        if can_text:
            return ("text_only", None)

        if not allow_roi or self.last_action_kind == "drag":
            return ("full", None)
        roi_box = compute_changed_roi_box(self.prev_frame, curr_frame, churn_governor=self.churn_governor)
        if self.prev_frame is not None and self.prev_frame.size == curr_frame.size:
            self._last_churn_frame_id = id(curr_frame)
        if roi_box is not None and self.next_obs_hint in {"auto", "roi"}:
            return ("roi", roi_box)
        return ("full", None)

    def commit_observation(
        self,
        *,
        mode: ObservationMode,
        active_app: str,
        active_url: str,
        window_bounds: ScreenRect | None,
        curr_snap: GBufferSnapshot | None,
        curr_frame: Image.Image,
        transform: _vt.LetterboxTransform | None,
    ) -> None:
        self.anchor_app = (active_app or "").strip()
        self.anchor_url_origin = _url_origin(active_url)
        self.anchor_bounds = window_bounds
        self.prev_gbuffer_snap = curr_snap
        self.prev_frame = curr_frame
        self.prev_transform = transform
        self.next_obs_hint = "auto"
        self.last_step_failed_or_missed = False
        self.text_only_streak = (self.text_only_streak + 1) if mode == "text_only" else 0
        # Avoid feeding the same frame to churn_governor twice if decide_mode already updated it.
        if mode != "roi" and id(curr_frame) != getattr(self, "_last_churn_frame_id", None):
            self.churn_governor.update(_frame_sig_32(curr_frame), screen_size=curr_frame.size)
            self._last_churn_frame_id = id(curr_frame)


_SINGLE_MOVE_MARKERS: tuple[str, ...] = ("one move", "a move", "next move", "single move", "1 move")
_GAME_OVER_MARKERS: tuple[str, ...] = (
    "checkmate", "stalemate", "draw", "game over", "won", "lost", "victory", "defeat",
    "resign", "time out", "timeout", "finished the game", "unable", "cannot", "can't", "user switched",
)


def check_premature_game_done(
    goal: str,
    done_text: str,
    *,
    step_idx: int,
    max_steps: int,
    consecutive_vetoes: int = 0,
) -> str | None:
    """Veto premature ``done`` mid-game on continuous games ('play chess') until game over."""
    from opendive_daemon.fastpath_guards import is_interactive_game_goal

    if step_idx >= max_steps or max_steps < 6 or consecutive_vetoes >= 2:
        return None
    low_goal = (goal or "").lower()
    if not is_interactive_game_goal(low_goal) or any(m in low_goal for m in _SINGLE_MOVE_MARKERS):
        return None
    low_done = (done_text or "").lower()
    if any(m in low_done for m in _GAME_OVER_MARKERS):
        return None
    return (
        "[GAME STILL IN PROGRESS: Do NOT stop with action='done' after launching or making 1-2 moves! "
        "Keep making the next move on the board until the game actually ends (checkmate/win/loss/draw/game over) or the user stops you.]"
    )


def compact_visual_history(lines: list[str], *, max_recent: int = 6) -> list[str]:
    """Keep leading state/plan headers plus the latest ``max_recent`` action lines so prompts stay fast."""
    if len(lines) <= max_recent + 2:
        return lines
    headers: list[str] = []
    body: list[str] = []
    for line in lines:
        if line.startswith(("[LIVE STATE:", "[PLAN", "[MEMORY", "[GOAL", "[WORKING MEMORY", "[COMPACTED HISTORY")):
            headers.append(line)
        else:
            body.append(line)
    if len(body) <= max_recent:
        return headers + body
    return headers + body[-max_recent:]


__all__ = [
    "MAX_STATE_SUMMARY_CHARS",
    "MAX_TEXT_ONLY_STREAK",
    "NextObsHint",
    "ObservationMode",
    "WorldStateTracker",
    "build_gbuffer_delta_text",
    "check_premature_game_done",
    "compact_visual_history",
    "compute_changed_roi_box",
    "prepare_roi_observation",
    "wait_for_screen_response",
]
