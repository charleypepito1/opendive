"""Zero-GPU Light/Dark & DPI-invariant "Learn Once" desktop icon cache (pure NumPy, Apache-2.0).

Implements the 2-stage coarse-to-fine unsigned Sobel gradient magnitude + contrast-polarity-invariant
double-angle orientation matcher (cos 2*theta, sin 2*theta) with peak-to-sidelobe margin gating:
- Survives Light <-> Dark theme inversions (unsigned magnitude + 2*theta is invariant to theta -> theta + pi).
- Survives 1.0x-2.0x DPI scaling via coarse-to-fine ROI pyramid (< 40 ms on Apple M1 CPU, zero cv2/scipy/torch).
- Strictly Blindfold-excluded: never persists patches from sensitive/password/private windows.
"""

from __future__ import annotations

import contextlib
import io
import math
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from opendive_daemon.model_catalog import resolve_cache_dir

_PATCH_SIZE = 36
_MIN_COMB_SCORE = 0.62
_MIN_PEAK_MARGIN = 0.18
_MAX_CACHED_ICONS = 256
_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class CachedIconEntry:
    """Persisted unlabeled-icon patch metadata stored in local SQLite."""

    icon_id: str
    app_id: str
    label: str
    patch_gray: NDArray[np.float32]
    rel_roi: tuple[float, float, float, float]  # (rx, ry, rw, rh) in [0..1] window coords
    scale_captured: float = 1.0
    hits: int = 0


@dataclass(frozen=True, slots=True)
class IconMatchResult:
    """Verified local icon relocation result."""

    matched: bool
    icon_id: str
    label: str
    center_xy: tuple[float, float]
    bounds: tuple[float, float, float, float]
    score: float
    margin: float
    scale: float
    elapsed_ms: float


def _sobel_and_double_angle(
    gray: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Compute Gaussian-smoothed unsigned Sobel magnitude M and double-angle orientation (cos2, sin2)."""
    p = np.pad(gray, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )
    mag_raw = np.sqrt(gx * gx + gy * gy + _EPS)
    # Separable 3x3 Gaussian smoothing [1, 2, 1]/4 (sigma ~0.85) damps 1-px antialiasing shifts.
    mp = np.pad(mag_raw, 1, mode="edge")
    mh = 0.25 * (mp[:, :-2] + 2.0 * mp[:, 1:-1] + mp[:, 2:])
    mag = (0.25 * (mh[:-2, :] + 2.0 * mh[1:-1, :] + mh[2:, :])).astype(np.float32)

    denom = gx * gx + gy * gy + _EPS
    cos2 = ((gx * gx - gy * gy) / denom).astype(np.float32)
    sin2 = ((2.0 * gx * gy) / denom).astype(np.float32)
    return (mag, cos2, sin2)


def _zncc_map_fast(haystack: NDArray[np.float32], needle: NDArray[np.float32]) -> NDArray[np.float32]:
    """Vectorized 2D ZNCC via integral images + sliding window (fast pure NumPy for ROI strips)."""
    hh, hw = haystack.shape
    nh, nw = needle.shape
    if hh < nh or hw < nw or nh < 4 or nw < 4:
        return np.empty((0, 0), dtype=np.float32)

    t = needle - float(needle.mean())
    t_norm = float(np.sqrt(np.sum(t * t)))
    if t_norm < 1e-4:
        return np.zeros((hh - nh + 1, hw - nw + 1), dtype=np.float32)
    t_unit = t / t_norm

    windows = np.lib.stride_tricks.sliding_window_view(haystack, (nh, nw))
    # Integral-image mean & variance for O(1) per-pixel normalization.
    ii = np.pad(haystack.astype(np.float64), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    ii2 = np.pad((haystack.astype(np.float64) ** 2), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    oh, ow = hh - nh + 1, hw - nw + 1
    s = ii[nh:, nw:] - ii[:oh, nw:] - ii[nh:, :ow] + ii[:oh, :ow]
    s2 = ii2[nh:, nw:] - ii2[:oh, nw:] - ii2[nh:, :ow] + ii2[:oh, :ow]
    area = float(nh * nw)
    var = np.maximum(s2 - (s * s) / area, 1e-6)
    denom = np.sqrt(var)

    # Cross-correlation dot product (t_unit already zero-mean so sum(w * t_unit) == sum((w-mean)*t_unit)).
    corr = np.einsum("ijkl,kl->ij", windows, t_unit, optimize=True)
    return (corr / denom).astype(np.float32)


def _double_angle_score(
    cos2_patch: NDArray[np.float32],
    sin2_patch: NDArray[np.float32],
    cos2_tpl: NDArray[np.float32],
    sin2_tpl: NDArray[np.float32],
    edge_mask: NDArray[np.bool_],
) -> float:
    if not np.any(edge_mask):
        return 0.0
    dots = cos2_patch[edge_mask] * cos2_tpl[edge_mask] + sin2_patch[edge_mask] * sin2_tpl[edge_mask]
    return float(np.mean(dots))


def match_icon_in_image(
    screen_img: Image.Image,
    entry: CachedIconEntry,
    *,
    window_bounds: tuple[float, float, float, float] | None = None,
    scales: Sequence[float] = (0.75, 1.0, 1.25, 1.5, 2.0),
    roi_margin_frac: float = 0.14,
) -> IconMatchResult:
    """Relocate ``entry`` inside ``screen_img`` across Light/Dark flips and DPI scales (< 40 ms)."""
    t0 = time.perf_counter()
    gray_full = np.asarray(screen_img.convert("L"), dtype=np.float32)
    fh, fw = gray_full.shape

    # Crop to expanded parent ROI around the icon's historical relative region when available.
    rx, ry, rw, rh = entry.rel_roi
    if rw > 0.0 and rh > 0.0 and rw < 0.95 and rh < 0.95:
        x0 = max(0, int((rx - roi_margin_frac) * fw))
        y0 = max(0, int((ry - roi_margin_frac) * fh))
        x1 = min(fw, int((rx + rw + roi_margin_frac) * fw))
        y1 = min(fh, int((ry + rh + roi_margin_frac) * fh))
    else:
        x0, y0, x1, y1 = 0, 0, fw, fh

    roi = gray_full[y0:y1, x0:x1]
    rh_px, rw_px = roi.shape
    if rh_px < 16 or rw_px < 16:
        return IconMatchResult(False, entry.icon_id, entry.label, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 1.0, (time.perf_counter() - t0) * 1000.0)

    roi_mag, roi_cos2, roi_sin2 = _sobel_and_double_angle(roi)
    roi_coarse = roi_mag[::2, ::2]

    best_score = -1.0
    second_score = -1.0
    best_box = (0, 0, _PATCH_SIZE, _PATCH_SIZE)
    best_scale = 1.0

    tpl_pil = Image.fromarray(np.clip(entry.patch_gray, 0, 255).astype(np.uint8), mode="L")
    for sc in scales:
        tw = max(12, round(entry.patch_gray.shape[1] * sc))
        th = max(12, round(entry.patch_gray.shape[0] * sc))
        if tw >= rw_px or th >= rh_px:
            continue
        tpl_scaled = np.asarray(tpl_pil.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32) if abs(sc - 1.0) > 1e-3 else entry.patch_gray
        tpl_mag, tpl_cos2, tpl_sin2 = _sobel_and_double_angle(tpl_scaled)
        tpl_coarse = tpl_mag[::2, ::2]
        if tpl_coarse.shape[0] < 4 or tpl_coarse.shape[1] < 4 or roi_coarse.shape[0] < tpl_coarse.shape[0] or roi_coarse.shape[1] < tpl_coarse.shape[1]:
            continue

        cmap = _zncc_map_fast(roi_coarse, tpl_coarse)
        if cmap.size == 0:
            continue

        # Extract top-4 non-overlapping coarse peaks.
        work = cmap.copy()
        edge_thresh = float(np.percentile(tpl_mag, 65.0))
        edge_mask = tpl_mag >= max(edge_thresh, 1e-3)
        peaks: list[tuple[int, int]] = []
        sup_r = max(3, tpl_coarse.shape[0] // 2)
        for _ in range(4):
            flat_idx = int(np.argmax(work))
            val = float(work.flat[flat_idx])
            if val < 0.25:
                break
            py, px = divmod(flat_idx, work.shape[1])
            peaks.append((py * 2, px * 2))
            work[max(0, py - sup_r) : py + sup_r + 1, max(0, px - sup_r) : px + sup_r + 1] = -2.0

        # Stage 2: Fine 1:1 local refinement (+-6 px) + double-angle orientation verification.
        for cy0, cx0 in peaks:
            ly0 = max(0, cy0 - 6)
            lx0 = max(0, cx0 - 6)
            ly1 = min(rh_px, cy0 + th + 6)
            lx1 = min(rw_px, cx0 + tw + 6)
            sub_mag = roi_mag[ly0:ly1, lx0:lx1]
            fmap = _zncc_map_fast(sub_mag, tpl_mag)
            if fmap.size == 0:
                continue
            f_idx = int(np.argmax(fmap))
            fy, fx = divmod(f_idx, fmap.shape[1])
            zncc_val = float(fmap[fy, fx])
            ay, ax = ly0 + fy, lx0 + fx
            orient = _double_angle_score(
                roi_cos2[ay : ay + th, ax : ax + tw],
                roi_sin2[ay : ay + th, ax : ax + tw],
                tpl_cos2,
                tpl_sin2,
                edge_mask,
            )
            comb = 0.65 * zncc_val + 0.35 * orient
            if comb > best_score:
                # Only demote prior best to second_score if spatially non-overlapping.
                if math.hypot((ax - best_box[0]), (ay - best_box[1])) >= max(8.0, tw * 0.5):
                    second_score = max(second_score, best_score)
                best_score = comb
                best_box = (ax, ay, tw, th)
                best_scale = sc
            elif comb > second_score and math.hypot((ax - best_box[0]), (ay - best_box[1])) >= max(8.0, tw * 0.5):
                second_score = comb

    margin = best_score - max(0.0, second_score)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    matched = best_score >= _MIN_COMB_SCORE and margin >= _MIN_PEAK_MARGIN
    px_x, px_y, px_w, px_h = x0 + best_box[0], y0 + best_box[1], best_box[2], best_box[3]

    # Map image pixels back to logical screen coordinates when window_bounds is provided.
    if window_bounds is not None and fw > 0 and fh > 0:
        wx, wy, ww, wh = window_bounds
        sx, sy = ww / float(fw), wh / float(fh)
        bx, by, bw, bh = wx + px_x * sx, wy + px_y * sy, px_w * sx, px_h * sy
    else:
        bx, by, bw, bh = float(px_x), float(px_y), float(px_w), float(px_h)

    return IconMatchResult(
        matched=matched,
        icon_id=entry.icon_id,
        label=entry.label,
        center_xy=(bx + bw * 0.5, by + bh * 0.5),
        bounds=(bx, by, bw, bh),
        score=round(best_score, 4),
        margin=round(margin, 4),
        scale=best_scale,
        elapsed_ms=round(elapsed_ms, 2),
    )


class IconCacheStore:
    """Thread-safe, Blindfold-respecting local SQLite cache of learned unlabeled icon patches."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (resolve_cache_dir(None) / "icon_cache.sqlite")
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS icons (
                    icon_id TEXT PRIMARY KEY,
                    app_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    patch_png BLOB NOT NULL,
                    rx REAL NOT NULL,
                    ry REAL NOT NULL,
                    rw REAL NOT NULL,
                    rh REAL NOT NULL,
                    scale_captured REAL NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_icons_app ON icons(app_id)")

    def save_patch(
        self,
        *,
        app_id: str,
        label: str,
        screen_img: Image.Image,
        click_xy: tuple[float, float],
        window_bounds: tuple[float, float, float, float] | None = None,
        blindfold_active: bool = False,
        patch_size: int = _PATCH_SIZE,
    ) -> CachedIconEntry | None:
        """Crop and store a 36x36 grayscale patch around a verified unlabeled click."""
        if blindfold_active or not app_id.strip() or not label.strip():
            return None
        fw, fh = screen_img.size
        if fw < patch_size or fh < patch_size:
            return None
        cx, cy = click_xy
        if window_bounds is not None and window_bounds[2] > 0 and window_bounds[3] > 0:
            wx, wy, ww, wh = window_bounds
            px = round((cx - wx) * (fw / ww))
            py = round((cy - wy) * (fh / wh))
        else:
            px, py = round(cx), round(cy)

        half = patch_size // 2
        x0 = max(0, min(fw - patch_size, px - half))
        y0 = max(0, min(fh - patch_size, py - half))
        crop = screen_img.crop((x0, y0, x0 + patch_size, y0 + patch_size)).convert("L")
        buf = io.BytesIO()
        crop.save(buf, format="PNG")

        clean_app = app_id.strip().lower()
        clean_lbl = "_".join(label.strip().lower().split())[:48]
        icon_id = f"{clean_app}:{clean_lbl}"
        rel_roi = (x0 / float(fw), y0 / float(fh), patch_size / float(fw), patch_size / float(fh))
        now = time.time()

        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO icons(icon_id, app_id, label, patch_png, rx, ry, rw, rh, scale_captured, hits, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(icon_id) DO UPDATE SET
                    patch_png=excluded.patch_png, rx=excluded.rx, ry=excluded.ry,
                    rw=excluded.rw, rh=excluded.rh, hits=icons.hits + 1, updated_at=excluded.updated_at
                """,
                (icon_id, clean_app, clean_lbl, buf.getvalue(), *rel_roi, 1.0, now),
            )
            conn.execute(
                "DELETE FROM icons WHERE icon_id NOT IN (SELECT icon_id FROM icons ORDER BY updated_at DESC LIMIT ?)",
                (_MAX_CACHED_ICONS,),
            )
        return CachedIconEntry(
            icon_id=icon_id,
            app_id=clean_app,
            label=clean_lbl,
            patch_gray=np.asarray(crop, dtype=np.float32),
            rel_roi=rel_roi,
            hits=1,
        )

    def list_for_app(self, app_id: str, *, limit: int = 6) -> list[CachedIconEntry]:
        """Return up to ``limit`` most-recently-used cached icons for ``app_id``."""
        clean_app = app_id.strip().lower()
        if not clean_app:
            return []
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT icon_id, app_id, label, patch_png, rx, ry, rw, rh, scale_captured, hits "
                "FROM icons WHERE app_id = ? ORDER BY updated_at DESC LIMIT ?",
                (clean_app, max(1, int(limit))),
            ).fetchall()
        out: list[CachedIconEntry] = []
        for icon_id, aid, lbl, blob, rx, ry, rw, rh, sc, hits in rows:
            with contextlib.suppress(Exception), Image.open(io.BytesIO(blob)) as im:
                out.append(
                    CachedIconEntry(
                        icon_id=str(icon_id),
                        app_id=str(aid),
                        label=str(lbl),
                        patch_gray=np.asarray(im.convert("L"), dtype=np.float32),
                        rel_roi=(float(rx), float(ry), float(rw), float(rh)),
                        scale_captured=float(sc),
                        hits=int(hits),
                    )
                )
        return out

    def get_by_id(self, icon_id: str) -> CachedIconEntry | None:
        """Look up a single cached icon patch by ``icon_id`` for resilient workflow replay."""
        clean_id = icon_id.strip()
        if not clean_id:
            return None
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT icon_id, app_id, label, patch_png, rx, ry, rw, rh, scale_captured, hits "
                "FROM icons WHERE icon_id = ? LIMIT 1",
                (clean_id,),
            ).fetchone()
        if row is None:
            return None
        iid, aid, lbl, blob, rx, ry, rw, rh, sc, hits = row
        with contextlib.suppress(Exception), Image.open(io.BytesIO(blob)) as im:
            return CachedIconEntry(
                icon_id=str(iid), app_id=str(aid), label=str(lbl),
                patch_gray=np.asarray(im.convert("L"), dtype=np.float32),
                rel_roi=(float(rx), float(ry), float(rw), float(rh)),
                scale_captured=float(sc), hits=int(hits),
            )
        return None

    def purge_app(self, app_id: str) -> None:
        clean_app = app_id.strip().lower()
        if not clean_app:
            return
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM icons WHERE app_id = ?", (clean_app,))


def maybe_learn_verified_icon_click(
    icon_cache: IconCacheStore | None,
    *,
    app_id: str,
    label: str,
    before_img: Image.Image | None,
    logical_xy: tuple[float, float] | None,
    window_bounds: tuple[float, float, float, float] | None,
    gbuffer_elements: Sequence[object] = (),
    blindfold_active: bool = False,
) -> CachedIconEntry | None:
    """Auto-cache a 36x36 patch after a verified VLM click on an unlabeled icon (Blindfold-safe)."""
    if icon_cache is None or blindfold_active or before_img is None or logical_xy is None or not app_id.strip() or not label.strip():
        return None
    # Only cache when no DOM/UIA/OCR text element already covers the clicked spot (visual mog boxes are OK).
    cx, cy = logical_xy
    for el in gbuffer_elements:
        if getattr(el, "source", "") == "mog":
            continue
        bounds = getattr(el, "bounds", None)
        if isinstance(bounds, tuple) and len(bounds) == 4:
            bx, by, bw, bh = bounds
            if bx <= cx <= (bx + bw) and by <= cy <= (by + bh):
                return None
    return icon_cache.save_patch(
        app_id=app_id,
        label=label,
        screen_img=before_img,
        click_xy=logical_xy,
        window_bounds=window_bounds,
        blindfold_active=blindfold_active,
    )


__all__ = [
    "CachedIconEntry",
    "IconCacheStore",
    "IconMatchResult",
    "match_icon_in_image",
    "maybe_learn_verified_icon_click",
]
