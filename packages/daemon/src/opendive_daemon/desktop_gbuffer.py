"""RAM-only Live Desktop G-Buffer scene graph and 8x8 Tile Churn Governor (OpenDive v3.7).

Thread-safe, spatially deduplicated, zero-disk-persistence scene graph fused across UIA,
AX, DOM, OCR, and MoG sources. All state stays in RAM and wipes on ``purge_blindfold()``.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from rapidfuzz import fuzz

ElementSource = Literal["uia", "ax", "dom", "ocr", "mog"]
SOURCE_PRIORITY: tuple[ElementSource, ...] = ("uia", "ax", "dom", "ocr", "mog")
_SOURCE_RANK: dict[str, int] = {s: len(SOURCE_PRIORITY) - i for i, s in enumerate(SOURCE_PRIORITY)}
_INTERACTIVE_ROLES: frozenset[str] = frozenset({"button", "link", "tab", "menuitem"})
_PASSWORD_ROLES: frozenset[str] = frozenset({"password", "passwordbox", "securetextfield", "passwordfield"})
_UIA_ROLE_MAP: dict[int, str] = {
    50000: "button", 50002: "checkbox", 50003: "combobox", 50004: "textbox", 50005: "link",
    50007: "listitem", 50011: "menuitem", 50013: "radio", 50015: "slider", 50019: "tab",
}
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_REDACTED = "[REDACTED]"
_PRIVATE_WINDOW_TITLE_RE = re.compile(
    r"(?i)(?:incognito|inprivate|private\s+browsing|private\s+window|"
    r"1password|bitwarden|keychain|keepass|lastpass|dashlane|proton\s*pass|password|passkey|sign[\s-]?in)"
)


def _is_private_window_title(title: str) -> bool:
    return bool(_PRIVATE_WINDOW_TITLE_RE.search(title))


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return False
    return ax1 < (bx1 + bw) and (ax1 + aw) > bx1 and ay1 < (by1 + bh) and (ay1 + ah) > by1


def _has_valid_bounds(el: GBufferElement) -> bool:
    return el.bounds[2] > 0.0 and el.bounds[3] > 0.0 and all(math.isfinite(v) for v in el.bounds)


@dataclass(frozen=True, slots=True)
class GBufferElement:
    id: str
    label: str
    role: str
    source: ElementSource
    bounds: tuple[float, float, float, float]
    app_id: str = ""
    window_title: str = ""
    enabled: bool = True
    confidence: float = 1.0
    ref_id: str = ""
    supports_invoke: bool = False
    updated_at: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        return (self.bounds[0] + self.bounds[2] * 0.5, self.bounds[1] + self.bounds[3] * 0.5)

    @property
    def area(self) -> float:
        return max(0.0, self.bounds[2]) * max(0.0, self.bounds[3])


@dataclass(frozen=True, slots=True)
class ChurnReport:
    dirty_cells: tuple[tuple[int, int], ...]
    dynamic_media_cells: tuple[tuple[int, int], ...]
    dirty_rects: tuple[tuple[int, int, int, int], ...]
    max_cell_mad: float
    quiescent: bool
    suppressed_media_only: bool


@dataclass(frozen=True, slots=True)
class GBufferSnapshot:
    epoch: int
    captured_at: float
    app_id: str
    window_title: str
    open_windows: tuple[str, ...]
    elements: tuple[GBufferElement, ...]
    ax_coverage_ratio: float
    sources_used: tuple[str, ...]
    quiescent: bool = True


@dataclass(frozen=True, slots=True)
class GBufferDiff:
    from_epoch: int
    to_epoch: int
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]


def normalize_label(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    iw, ih = min(ax1 + aw, bx1 + bw) - max(ax1, bx1), min(ay1 + ah, by1 + bh) - max(ay1, by1)
    inter = max(0.0, iw) * max(0.0, ih)
    union = aw * ah + bw * bh - inter
    return inter / union if inter > 0.0 and union > 0.0 else 0.0


def center_distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return math.hypot((a[0] + a[2] * 0.5) - (b[0] + b[2] * 0.5), (a[1] + a[3] * 0.5) - (b[1] + b[3] * 0.5))


def _merge_cells_to_rects(cells: Sequence[tuple[int, int]], screen_size: tuple[int, int]) -> tuple[tuple[int, int, int, int], ...]:
    sw, sh = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
    remaining, rects = set(cells), []
    while remaining:
        r0, c0 = min(remaining)
        stack, min_r, max_r, min_c, max_c = [(r0, c0)], r0, r0, c0, c0
        remaining.remove((r0, c0))
        while stack:
            r, c = stack.pop()
            min_r, max_r, min_c, max_c = min(min_r, r), max(max_r, r), min(min_c, c), max(max_c, c)
            for nb in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if nb in remaining:
                    remaining.remove(nb)
                    stack.append(nb)
        x0, x1, y0, y1 = round(min_c * sw / 8.0), round((max_c + 1) * sw / 8.0), round(min_r * sh / 8.0), round((max_r + 1) * sh / 8.0)
        rects.append((x0, y0, max(1, x1 - x0), max(1, y1 - y0)))
    return tuple(sorted(rects, key=lambda r: (r[1], r[0], r[2], r[3])))


class TileChurnGovernor:
    """8x8 grid churn classifier throttling 60 FPS video/media tiles to 0.5 Hz."""

    def __init__(
        self, *, churn_hz_threshold: float = 8.0, churn_window_s: float = 0.4,
        media_throttle_s: float = 2.0, quiescence_mad_threshold: float = 3.8, cell_change_mad: float = 8.0,
    ) -> None:
        self.churn_hz_threshold, self.churn_window_s = float(churn_hz_threshold), max(0.05, float(churn_window_s))
        self.media_throttle_s, self.quiescence_mad_threshold = max(0.1, float(media_throttle_s)), float(quiescence_mad_threshold)
        self.cell_change_mad = float(cell_change_mad)
        self._prev_sig: NDArray[np.int16] | None = None
        self._cell_hits: dict[tuple[int, int], deque[float]] = {}
        self._dynamic_media: set[tuple[int, int]] = set()
        self._last_emit: dict[tuple[int, int], float] = {}
        self._last_hit: dict[tuple[int, int], float] = {}

    def reset(self) -> None:
        if self._prev_sig is not None:
            self._prev_sig.fill(0)
        self._prev_sig = None
        for store in (self._cell_hits, self._dynamic_media, self._last_emit, self._last_hit):
            store.clear()

    def update(
        self, sig_32: NDArray[np.int16], *, screen_size: tuple[int, int] = (1920, 1080), now: float | None = None
    ) -> ChurnReport:
        sig = np.asarray(sig_32, dtype=np.int16)
        if sig.shape != (32, 32):
            raise ValueError(f"sig_32 must have shape (32, 32), got {sig.shape}")
        ts = time.monotonic() if now is None else float(now)
        if self._prev_sig is None:
            self._prev_sig = sig.copy()
            return ChurnReport((), (), (), 0.0, True, False)

        cells = np.abs(sig - self._prev_sig).reshape(8, 4, 8, 4).mean(axis=(1, 3))
        self._prev_sig = sig.copy()
        max_cell_mad, cutoff = float(cells.max()), ts - self.churn_window_s
        for cell, hits in list(self._cell_hits.items()):
            while hits and hits[0] < cutoff:
                hits.popleft()
            if not hits:
                del self._cell_hits[cell]
                if cell in self._dynamic_media and (ts - self._last_hit.get(cell, ts)) > self.media_throttle_s:
                    self._dynamic_media.discard(cell)

        changed = [(r, c) for r in range(8) for c in range(8) if float(cells[r, c]) >= self.cell_change_mad]
        emitted, suppressed = [], 0
        for cell in changed:
            hits = self._cell_hits.setdefault(cell, deque())
            hits.append(ts)
            self._last_hit[cell] = ts
            if len(hits) >= 2 and (len(hits) / self.churn_window_s) >= self.churn_hz_threshold:
                self._dynamic_media.add(cell)
            if cell in self._dynamic_media and (ts - self._last_emit.get(cell, -math.inf)) < self.media_throttle_s:
                suppressed += 1
            else:
                emitted.append(cell)
                self._last_emit[cell] = ts
        return ChurnReport(
            tuple(emitted), tuple(sorted(self._dynamic_media)), _merge_cells_to_rects(emitted, screen_size),
            max_cell_mad, max_cell_mad < self.quiescence_mad_threshold, bool(changed) and not emitted and suppressed > 0,
        )


def _get_field(item: Any, *names: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return next((item[n] for n in names if n in item and item[n] is not None), default)
    return next((v for n in names if (v := getattr(item, n, None)) is not None), default)


def _extract_bounds(item: Any) -> tuple[float, float, float, float]:
    raw = _get_field(item, "bounds", "rect", "bbox")
    if isinstance(raw, (tuple, list)) and len(raw) == 4:
        return (float(raw[0]), float(raw[1]), max(0.0, float(raw[2])), max(0.0, float(raw[3])))
    if isinstance(raw, Mapping):
        if all(k in raw for k in ("left", "top", "right", "bottom")):
            return (float(raw["left"]), float(raw["top"]), max(0.0, float(raw["right"]) - float(raw["left"])), max(0.0, float(raw["bottom"]) - float(raw["top"])))
        return (float(raw.get("x", raw.get("left", 0.0))), float(raw.get("y", raw.get("top", 0.0))), max(0.0, float(raw.get("width", raw.get("w", 0.0)))), max(0.0, float(raw.get("height", raw.get("h", 0.0)))))
    if raw is not None and not isinstance(raw, (int, float, str, tuple, list)) and all(hasattr(raw, k) for k in ("x", "y", "width", "height")):
        obj: Any = raw
        return (float(obj.x), float(obj.y), max(0.0, float(obj.width)), max(0.0, float(obj.height)))
    x1, y1, x2, y2 = _get_field(item, "x1"), _get_field(item, "y1"), _get_field(item, "x2"), _get_field(item, "y2")
    if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
        return (float(x1), float(y1), max(0.0, float(x2) - float(x1)), max(0.0, float(y2) - float(y1)))
    return (float(_get_field(item, "x", default=0.0)), float(_get_field(item, "y", default=0.0)), max(0.0, float(_get_field(item, "width", "w", default=0.0))), max(0.0, float(_get_field(item, "height", "h", default=0.0))))


def _normalize_element(raw: Any, source: ElementSource, idx: int, *, app_id: str, window_title: str, ts: float) -> GBufferElement:
    if isinstance(raw, GBufferElement):
        return raw
    role_val, ctrl_type = _get_field(raw, "role", "tag", default=""), _get_field(raw, "control_type")
    supports_invoke = bool(_get_field(raw, "supports_invoke", default=False))
    role = _UIA_ROLE_MAP.get(ctrl_type, "button" if supports_invoke else "control") if (not role_val and isinstance(ctrl_type, int)) else str(role_val or ("text" if source == "ocr" else "icon" if source == "mog" else "control")).strip().lower()
    is_pw = bool(_get_field(raw, "is_password", "is_password_field", default=False)) or role in _PASSWORD_ROLES or str(_get_field(raw, "input_type", "type", default="")).strip().lower() == "password"
    label = _REDACTED if is_pw else str(_get_field(raw, "label", "text", "name", "aria_label", "title", "automation_id", default="")).strip()
    bounds, raw_id = _extract_bounds(raw), _get_field(raw, "id", "ref_id", "ref", "mark_id")
    el_id = str(raw_id).strip() if (raw_id is not None and str(raw_id).strip()) else f"{source}:{normalize_label(label) or idx}:{round(bounds[0] + bounds[2] * 0.5) // 16}x{round(bounds[1] + bounds[3] * 0.5) // 16}"
    return GBufferElement(
        el_id, label, role, source, bounds,
        str(_get_field(raw, "app_id", default="") or app_id),
        str(_get_field(raw, "window_title", default="") or window_title),
        bool(_get_field(raw, "enabled", "is_enabled", default=True)),
        max(0.0, min(1.0, float(_get_field(raw, "confidence", default=1.0)))),
        "" if is_pw else str(_get_field(raw, "ref_id", "ref", "automation_id", default="")).strip(),
        supports_invoke, ts,
    )


def score_element_against_target(element: GBufferElement, target_text: str) -> float:
    """Score ``element`` against ``target_text`` using exact, boundary containment, and ``fuzz.ratio``."""
    if not element.label or element.label.strip() == _REDACTED:
        return 0.0
    norm_t, norm_l = normalize_label(target_text), normalize_label(element.label)
    if not norm_t or not norm_l:
        return 0.0
    if norm_l == norm_t:
        base = 1.0
    elif re.search(rf"(?<!\w){re.escape(norm_t)}(?!\w)", norm_l) is not None and (len(norm_l.split()) <= len(norm_t.split()) + 3 or len(norm_t) / len(norm_l) >= 0.35):
        base = 0.88 + 0.07 * min(1.0, len(norm_t) / max(len(norm_l), 1))
    else:
        base = float(fuzz.ratio(norm_t, norm_l)) / 100.0
    score = min(1.0, base + 0.04) if (base > 0.0 and (element.role.lower() in _INTERACTIVE_ROLES or element.supports_invoke)) else base
    return round(max(0.0, score - 0.30) if not element.enabled else score, 4)


def query_snapshot_candidates(
    snapshot: GBufferSnapshot, target_text: str, *, app_filter: str | None = None, limit: int = 5, include_disabled: bool = True
) -> list[tuple[GBufferElement, float]]:
    needle = re.sub(r"[^a-z0-9]+", "", (app_filter or "").lower())
    scored: list[tuple[GBufferElement, float, int, int]] = []
    for el in snapshot.elements:
        if el.label.strip() == _REDACTED or not _has_valid_bounds(el) or (not include_disabled and not el.enabled):
            continue
        if needle and not any(
            (n := re.sub(r"[^a-z0-9]+", "", s.lower())) and (needle in n or (len(n) >= 3 and n in needle))
            for s in (el.app_id, el.window_title, snapshot.app_id, snapshot.window_title)
        ):
            continue
        if (sc := score_element_against_target(el, target_text)) > 0.0:
            scored.append((el, sc, int(el.role.lower() in _INTERACTIVE_ROLES or el.supports_invoke), _SOURCE_RANK.get(el.source, 0)))
    scored.sort(key=lambda t: (-t[1], -t[2], -t[3], -t[0].confidence))
    return [(el, sc) for el, sc, _, _ in scored[: max(0, limit)]]


class DesktopGBuffer:
    """Thread-safe RAM-only live desktop scene graph fusing UIA, AX, DOM, OCR, and MoG."""

    def __init__(self, *, churn_governor: TileChurnGovernor | None = None, max_history: int = 8) -> None:
        self._lock = threading.RLock()
        self.churn_governor = churn_governor if churn_governor is not None else TileChurnGovernor()
        self._history: deque[GBufferSnapshot] = deque(maxlen=max(2, int(max_history)))
        self._epoch = 0
        self._purge_gen = 0
        self._current = GBufferSnapshot(0, 0.0, "", "", (), (), 1.0, (), True)

    @property
    def purge_generation(self) -> int:
        with self._lock:
            return self._purge_gen

    def snapshot(self) -> GBufferSnapshot:
        with self._lock:
            return self._current

    def update_from_sources(
        self, *, app_id: str = "", window_title: str = "", open_windows: Sequence[str] = (),
        uia_nodes: Sequence[Any] = (), ax_elements: Sequence[Any] = (), ocr_elements: Sequence[Any] = (),
        dom_elements: Sequence[Any] = (), mog_marks: Sequence[Any] = (), quiescent: bool = True, now: float | None = None,
        expected_purge_gen: int | None = None,
    ) -> GBufferSnapshot:
        ts = time.monotonic() if now is None else float(now)
        source_inputs: tuple[tuple[ElementSource, Sequence[Any]], ...] = (("uia", uia_nodes), ("ax", ax_elements), ("dom", dom_elements), ("ocr", ocr_elements), ("mog", mog_marks))
        normalized = {
            src: [
                el for i, raw in enumerate(items)
                if _has_valid_bounds(el := _normalize_element(raw, src, i, app_id=app_id, window_title=window_title, ts=ts))
            ]
            for src, items in source_inputs
        }
        pw_boxes = [
            el.bounds for src in ("uia", "ax", "dom") for el in normalized[src]
            if el.label == _REDACTED or el.role.lower() in _PASSWORD_ROLES
        ]
        if pw_boxes:
            for v_src in ("ocr", "mog"):
                normalized[v_src] = [
                    el for el in normalized[v_src]
                    if not any(_boxes_intersect(el.bounds, pb) for pb in pw_boxes)
                ]
        sources_used = tuple(src for src in SOURCE_PRIORITY if normalized[src])
        native, visual = normalized["uia"] + normalized["ax"] + normalized["dom"], [el for el in (normalized["ocr"] + normalized["mog"]) if el.label or el.area > 0.0]
        ax_coverage = 1.0 if not visual else 0.0 if not native else round(sum(1 for v in visual if any(bbox_iou(v.bounds, n.bounds) >= 0.35 or center_distance(v.bounds, n.bounds) <= 16.0 for n in native)) / len(visual), 4)
        kept: list[GBufferElement] = []
        for src in SOURCE_PRIORITY:
            for cand in normalized[src]:
                cn = normalize_label(cand.label)
                if not any(bbox_iou(cand.bounds, ex.bounds) >= 0.45 or (center_distance(cand.bounds, ex.bounds) <= 14.0 and (ex.label == _REDACTED or (cn and (en := normalize_label(ex.label)) and (cn == en or fuzz.ratio(cn, en) >= 75.0)))) for ex in kept):
                    kept.append(cand)
        safe_windows = tuple(w_s for w in open_windows if (w_s := str(w).strip()) and not _is_private_window_title(w_s))
        with self._lock:
            if expected_purge_gen is not None and self._purge_gen != expected_purge_gen:
                return self._current
            self._epoch += 1
            snap = GBufferSnapshot(self._epoch, ts, app_id, window_title, safe_windows, tuple(kept), ax_coverage, sources_used, quiescent)
            self._current = snap
            self._history.append(snap)
            return snap

    def invalidate(self) -> None:
        """Mark the current scene snapshot stale after an action mutates the UI."""
        with self._lock:
            self._current = GBufferSnapshot(self._epoch, 0.0, "", "", (), (), 1.0, (), True)

    def diff_since(self, prev_epoch: int) -> GBufferDiff:
        with self._lock:
            cur, prev = self._current, next((s for s in self._history if s.epoch == prev_epoch), None)
        if prev is None:
            return GBufferDiff(prev_epoch, cur.epoch, tuple(e.label for e in cur.elements if e.label), (), ())
        pm, cm = {e.id: e for e in prev.elements}, {e.id: e for e in cur.elements}
        return GBufferDiff(
            prev.epoch, cur.epoch,
            tuple(e.label for eid, e in cm.items() if eid not in pm and e.label),
            tuple(e.label for eid, e in pm.items() if eid not in cm and e.label),
            tuple(e.label for eid, e in cm.items() if eid in pm and e.label and (e.label != pm[eid].label or e.enabled != pm[eid].enabled or center_distance(e.bounds, pm[eid].bounds) > 8.0)),
        )

    def query_candidates(self, target_text: str, *, app_filter: str | None = None, limit: int = 5) -> list[tuple[GBufferElement, float]]:
        return query_snapshot_candidates(self.snapshot(), target_text, app_filter=app_filter, limit=limit)

    def format_scene_summary(self, *, max_elements: int = 45, max_chars: int = 2400) -> str:
        snap = self.snapshot()
        safe_wins = [w for w in snap.open_windows if w and not _is_private_window_title(w)]
        wins = ", ".join(safe_wins[:12]) if safe_wins else "none"
        ranked = sorted(snap.elements, key=lambda e: (-int(e.role.lower() in _INTERACTIVE_ROLES or e.supports_invoke), -_SOURCE_RANK.get(e.source, 0), round(e.bounds[1]), round(e.bounds[0])))[: max(0, max_elements)]
        header = f"Active app: {snap.app_id or 'unknown'} | Window: {snap.window_title or 'untitled'} | Epoch: {snap.epoch} | AX coverage: {snap.ax_coverage_ratio:.2f} | Quiescent: {snap.quiescent}\nOpen windows: {wins}\nElements ({len(ranked)}/{len(snap.elements)}):"
        lines, total_len = [header], len(header)
        for el in ranked:
            x, y, w, h = (round(v) for v in el.bounds)
            line = f'- [{el.source}:{el.role}] "{el.label}" [{x},{y},{w},{h}]' + (" [disabled]" if not el.enabled else "")
            if total_len + len(line) + 1 > max_chars:
                break
            lines.append(line)
            total_len += len(line) + 1
        return "\n".join(lines)[:max_chars]

    def purge_blindfold(self) -> int:
        with self._lock:
            self._purge_gen += 1
            elem_count, snap_count = sum(len(s.elements) for s in self._history), len(self._history)
            self._history.clear()
            self.churn_governor.reset()
            self._current = GBufferSnapshot(self._epoch, 0.0, "", "", (), (), 1.0, (), True)
            return elem_count if elem_count > 0 else snap_count


__all__ = [
    "SOURCE_PRIORITY", "ChurnReport", "DesktopGBuffer", "ElementSource", "GBufferDiff",
    "GBufferElement", "GBufferSnapshot", "TileChurnGovernor", "bbox_iou", "center_distance",
    "normalize_label", "query_snapshot_candidates", "score_element_against_target",
]
