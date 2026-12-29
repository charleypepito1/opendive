"""Speculative trigger-time screenshot prefetch buffer (RAM-only, privacy-gated)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PIL import Image

from opendive_daemon.keyframe_ring import KeyframeEntry
from opendive_daemon.mog_grounder import render_mog_som_overlay
from opendive_mcp.vision_helpers import (
    annotate_letterbox_for_vlm,
    image_to_jpeg_bytes,
    mask_outside_window,
)
from opendive_mcp.vision_tier3 import (
    CapturedWindow,
    LetterboxTransform,
    image_to_png_bytes,
    letterbox_pad_image,
)
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


@dataclass(frozen=True, slots=True)
class PrefetchedVisualFrame:
    """Pre-captured, masked, letterboxed, annotated, and encoded frame held strictly in RAM."""

    captured: CapturedWindow
    base_img: Image.Image
    transform: LetterboxTransform
    frame_bytes: bytes
    image_mime: str
    captured_at: float
    app_name: str = ""
    mog_marks: tuple[Any, ...] = ()
    dom_summary: str = ""
    from_ring: bool = False


class CapturePermissionError(RuntimeError):
    """A privacy or OS denial must never trigger a broader capture backend."""


def capture_via_win_rpc_checked(
    rpc: WinNativeRpcClient | None,
    config: OpenDiveConfig,
) -> CapturedWindow | None:
    """Return None on an unavailable RPC, but propagate explicit capture denials."""
    if rpc is None:
        return None
    try:
        res = rpc.capture_window(
            max_dim=config.vision.jpeg_max_edge,
            jpeg_quality=config.vision.jpeg_quality / 100.0,
        )
        reason = getattr(res, "reason_code", None)
        if reason in {
            "PERM_DENIED", "no_permission", "blindfold_blocked", "ram_only_required",
            "unauthorized", "forbidden_host", "macos_screen_recording_permission_off",
        }:
            raise CapturePermissionError(reason)
        if not res.ok and getattr(res, "error", None) == "macos_screen_recording_permission_off":
            raise CapturePermissionError("no_permission")
        if not res.ok or not res.jpeg_bytes:
            return None
        with Image.open(io.BytesIO(res.jpeg_bytes)) as loaded:
            rgb_img = loaded.convert("RGB")
        scale, b = max(0.1, float(res.dpi_scale or 1.0)), res.bounds
        if b is not None and b.width > 0 and rgb_img.width > 0:
            scale = rgb_img.width / float(b.width)
        bounds = (
            ScreenRect(
                x=float(b.x),
                y=float(b.y),
                width=float(b.width),
                height=float(b.height),
                display_scale=scale,
            )
            if b is not None and b.width > 0 and b.height > 0
            else ScreenRect(
                x=0.0,
                y=0.0,
                width=float(res.width or rgb_img.width),
                height=float(res.height or rgb_img.height),
                display_scale=scale,
            )
        )
        return CapturedWindow(image=rgb_img, window_bounds=bounds, backend="rust_wgc")
    except CapturePermissionError:
        raise
    except PermissionError as exc:
        raise CapturePermissionError("no_permission") from exc
    except Exception:
        return None


# Existing callers use `capture_via_win_rpc(...) or fallback()`. Denials must
# short-circuit those expressions too, even before callers adopt the explicit name.
capture_via_win_rpc = capture_via_win_rpc_checked


def _run_lazy_grounding(
    base_img: Image.Image,
    mog_grounder: Any | None,
    dom_snapshot_fn: Callable[[], str] | None,
) -> tuple[tuple[Any, ...], str]:
    marks: tuple[Any, ...] = ()
    if mog_grounder is not None:
        with contextlib.suppress(Exception):
            marks = tuple(mog_grounder.ground(base_img))
    dom_summary = ""
    if dom_snapshot_fn is not None:
        with contextlib.suppress(Exception):
            dom_summary = str(dom_snapshot_fn() or "")
    return (marks, dom_summary)


def prepare_visual_frame(
    captured: CapturedWindow,
    config: OpenDiveConfig,
    *,
    app_name: str = "",
    visual_redactor: Any | None = None,
    mog_grounder: Any | None = None,
    dom_snapshot_fn: Callable[[], str] | None = None,
    mog_marks: tuple[Any, ...] = (),
    dom_summary: str = "",
    from_ring: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> PrefetchedVisualFrame:
    """Mask, redact, optionally ground, letterbox, annotate, and encode ``captured`` in RAM."""
    base_img = (
        mask_outside_window(captured.image, captured.window_bounds)
        if config.safety.scoped_app
        else captured.image
    )
    if visual_redactor is not None and getattr(visual_redactor, "ready", False):
        red = visual_redactor.redact_image(base_img)
        if red.applied:
            base_img = red.image
    lazy_marks, lazy_dom = _run_lazy_grounding(base_img, mog_grounder, dom_snapshot_fn)
    eff_marks = lazy_marks if lazy_marks else tuple(mog_marks)
    eff_dom = lazy_dom if lazy_dom else dom_summary
    vlm_src = render_mog_som_overlay(base_img, eff_marks) if eff_marks else base_img
    padded, transform = letterbox_pad_image(
        vlm_src,
        canvas_size=config.vision.letterbox_size,
        window_bounds=captured.window_bounds,
    )
    annotated = annotate_letterbox_for_vlm(padded, transform)
    if config.vision.prefer_jpeg:
        frame_bytes = image_to_jpeg_bytes(
            annotated,
            max_edge=config.vision.jpeg_max_edge,
            quality=config.vision.jpeg_quality,
        )
        image_mime = "image/jpeg"
    else:
        frame_bytes = image_to_png_bytes(annotated)
        image_mime = "image/png"
    return PrefetchedVisualFrame(
        captured=captured,
        base_img=base_img,
        transform=transform,
        frame_bytes=frame_bytes,
        image_mime=image_mime,
        captured_at=clock(),
        app_name=app_name,
        mog_marks=eff_marks,
        dom_summary=eff_dom,
        from_ring=from_ring,
    )


def frame_from_ring_entry(
    entry: KeyframeEntry,
    config: OpenDiveConfig,
    *,
    app_name: str = "",
    visual_redactor: Any | None = None,
    mog_grounder: Any | None = None,
    dom_snapshot_fn: Callable[[], str] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> PrefetchedVisualFrame:
    """Decode a warm RAM ``KeyframeEntry`` with zero OS capture and lazy MoG/DOM grounding."""
    with Image.open(io.BytesIO(bytes(entry.jpeg_buf))) as loaded:
        rgb = loaded.convert("RGB")
    lx, ly, lw, lh = entry.logical_bounds
    eff_w = float(lw) if lw > 0.0 else float(rgb.width)
    eff_h = float(lh) if lh > 0.0 else float(rgb.height)
    scale = (float(rgb.width) / float(lw)) if lw > 0.0 and rgb.width > 0 else 1.0
    bounds = ScreenRect(x=float(lx), y=float(ly), width=eff_w, height=eff_h, display_scale=max(0.1, scale))
    captured = CapturedWindow(image=rgb, window_bounds=bounds, backend="keyframe_ring")
    prepared = prepare_visual_frame(
        captured,
        config,
        app_name=app_name or entry.app_id,
        visual_redactor=visual_redactor,
        mog_grounder=mog_grounder,
        dom_snapshot_fn=dom_snapshot_fn,
        from_ring=True,
        clock=clock,
    )
    entry.mog_marks = list(prepared.mog_marks)
    entry.dom_summary = prepared.dom_summary
    return prepared


class SpeculativeCaptureBuffer:
    """Single-slot thread-safe buffer prefetching a visual frame at trigger onset."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        keyframe_ring: Any | None = None,
        keyframe_watcher: Any | None = None,
        mog_grounder: Any | None = None,
        dom_snapshot_fn: Callable[[], str] | None = None,
    ) -> None:
        self._clock = clock
        self.keyframe_ring = keyframe_ring
        self.keyframe_watcher = keyframe_watcher
        self.mog_grounder = mog_grounder
        self.dom_snapshot_fn = dom_snapshot_fn
        self._lock = threading.Lock()
        self._generation = 0
        self._frame: PrefetchedVisualFrame | None = None
        self._denial: str | None = None
        self._done_event: threading.Event | None = None

    def _select_fresh_ring_entry(self, config: OpenDiveConfig, app_name: str) -> KeyframeEntry | None:
        if self.keyframe_ring is None:
            return None
        entry: KeyframeEntry | None = self.keyframe_ring.latest()
        if entry is None or not entry.jpeg_buf:
            return None
        watcher = self.keyframe_watcher
        watcher_pending = bool(watcher is not None and watcher.has_pending_debounce)
        if watcher_pending:
            return None
        app_matches = (not app_name) or (not entry.app_id) or (entry.app_id.lower() == app_name.lower())
        if not app_matches:
            return None
        now = self._clock()
        age = now - float(entry.timestamp)
        no_new_triggers = watcher is None or float(watcher.last_trigger_ts) <= float(entry.timestamp)
        km = config.keyframe_memory
        if age <= km.fresh_handoff_max_age_s or (no_new_triggers and age <= km.idle_handoff_max_age_s):
            return entry
        return None

    def start_prefetch(
        self,
        capture_fn: Callable[[], CapturedWindow],
        config: OpenDiveConfig,
        *,
        app_name: str = "",
        visual_redactor: Any | None = None,
    ) -> None:
        """Kick off a non-blocking background capture (or 0 ms warm ring handoff)."""
        done = threading.Event()
        ring_entry = self._select_fresh_ring_entry(config, app_name)
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._frame = None
            self._denial = None
            self._done_event = done

        def _worker() -> None:
            try:
                if ring_entry is not None:
                    prepared = frame_from_ring_entry(
                        ring_entry,
                        config,
                        app_name=app_name,
                        visual_redactor=visual_redactor,
                        mog_grounder=self.mog_grounder,
                        dom_snapshot_fn=self.dom_snapshot_fn,
                        clock=self._clock,
                    )
                else:
                    captured = capture_fn()
                    with self._lock:
                        if self._generation != gen:
                            return
                    prepared = prepare_visual_frame(
                        captured,
                        config,
                        app_name=app_name,
                        visual_redactor=visual_redactor,
                        mog_grounder=self.mog_grounder,
                        dom_snapshot_fn=self.dom_snapshot_fn,
                        from_ring=False,
                        clock=self._clock,
                    )
                    with self._lock:
                        if self._generation != gen:
                            return
                        if self.keyframe_ring is not None:
                            b = prepared.captured.window_bounds
                            with contextlib.suppress(Exception):
                                self.keyframe_ring.push_live(
                                    prepared.base_img,
                                    trigger_event="speech_onset",
                                    app_id=app_name,
                                    logical_bounds=(b.x, b.y, b.width, b.height),
                                    timestamp=prepared.captured_at,
                                )
                        self._frame = prepared
                    return
                with self._lock:
                    if self._generation != gen:
                        return
                    self._frame = prepared
            except CapturePermissionError as exc:
                with self._lock:
                    if self._generation == gen:
                        self._denial = str(exc)
            except Exception:
                pass
            finally:
                done.set()

        threading.Thread(target=_worker, name="opendive-spec-capture", daemon=True).start()

    def consume_fresh(
        self,
        *,
        max_age_s: float = 8.0,
        wait_s: float = 0.6,
    ) -> PrefetchedVisualFrame | None:
        """Wait briefly for an in-flight prefetch, then pop and return it iff still fresh."""
        with self._lock:
            done = self._done_event
        if done is not None and not done.is_set() and wait_s > 0.0:
            done.wait(timeout=wait_s)
        with self._lock:
            if self._done_event is not done:
                return None
            if self._denial is not None:
                raise CapturePermissionError(self._denial)
            frame = self._frame
            self._frame = None
            self._done_event = None
            if done is not None and not done.is_set():
                self._generation += 1
        if frame is None:
            return None
        if max_age_s <= 0.0 or (self._clock() - frame.captured_at) > max_age_s:
            return None
        return frame

    async def consume_fresh_async(
        self,
        *,
        max_age_s: float = 8.0,
        wait_s: float = 0.6,
    ) -> PrefetchedVisualFrame | None:
        """Non-blocking async wrapper around ``consume_fresh`` so callers never stall the event loop."""
        return await asyncio.to_thread(self.consume_fresh, max_age_s=max_age_s, wait_s=wait_s)

    def peek_fresh(self, *, max_age_s: float = 6.0) -> PrefetchedVisualFrame | None:
        """Non-destructively inspect the ready speculative frame if still fresh."""
        with self._lock:
            frame = self._frame
        if frame is None or max_age_s <= 0.0 or (self._clock() - frame.captured_at) > max_age_s:
            return None
        return frame

    def clear(self) -> None:
        """Discard any cached or in-flight speculative frame immediately."""
        with self._lock:
            self._generation += 1
            self._frame = None
            self._denial = None
            self._done_event = None


__all__ = [
    "CapturePermissionError",
    "PrefetchedVisualFrame",
    "SpeculativeCaptureBuffer",
    "capture_via_win_rpc",
    "capture_via_win_rpc_checked",
    "frame_from_ring_entry",
    "prepare_visual_frame",
]
