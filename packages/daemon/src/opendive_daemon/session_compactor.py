"""Zero-stall background pre-compaction and semantic G-Buffer waits for long visual sessions.

1. ``BackgroundSessionCompactor``: on long multi-step visual tasks (turn >= 7), spawns a
   non-blocking background compaction pass summarizing turns ``1..W`` into a compact bullet
   digest while turns ``W+1..N`` keep executing uninterrupted, then swaps in the digest +
   verbatim delta at ``0 ms`` stall so Turn #30 stays just as fast as Turn #1.
2. ``wait_for_gbuffer_condition``: semantic UI wait (``wait_for:Save|Retry`` or
   ``wait_gone:Uploading``) polling the live RAM G-Buffer / OCR instead of blind sleeps.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from opendive_daemon.desktop_gbuffer import DesktopGBuffer, normalize_label

_SEMANTIC_WAIT_RE = re.compile(r"^(wait_for|wait_gone)\s*:\s*(.+)$", re.IGNORECASE)
_MAX_DIGEST_ITEMS = 8
_MAX_BULLET_CHARS = 96


@dataclass(frozen=True, slots=True)
class CompactionSnapshot:
    """Watermarked compacted summary covering history indices ``0..watermark``."""

    watermark: int
    summary_line: str
    created_at: float


def _deterministic_compact_history(entries: Sequence[str], *, watermark: int) -> str:
    """Zero-cost fallback compactor preserving distinct verified progress & open targets."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw in entries[:watermark]:
        clean = " ".join(str(raw or "").strip().split())
        if not clean or clean.startswith("[LIVE STATE]") or clean.startswith("[COMPACTED"):
            continue
        low = clean.lower()
        if low in seen:
            continue
        seen.add(low)
        # Prioritize verified state changes, navigations, and meaningful actions over chatter.
        if any(k in low for k in ("verified", "opened", "clicked", "typed", "focused", "dragged", "scrolled", "pressed", "done", "note:")) or len(kept) < 3:
            kept.append(clean[:_MAX_BULLET_CHARS])
    if not kept:
        kept = [str(e).strip()[:_MAX_BULLET_CHARS] for e in entries[: min(3, watermark)] if str(e).strip()]
    digest = " | ".join(kept[-_MAX_DIGEST_ITEMS:])
    return f"[COMPACTED HISTORY (steps 1..{watermark})]: {digest}"


class BackgroundSessionCompactor:
    """Watermarked zero-stall background pre-compactor for long multi-step visual loops."""

    def __init__(
        self,
        *,
        trigger_turn: int = 7,
        rollover_interval: int = 10,
        summarizer: Callable[[Sequence[str], int], Awaitable[str]] | None = None,
    ) -> None:
        self.trigger_turn = max(3, int(trigger_turn))
        self.rollover_interval = max(self.trigger_turn + 1, int(rollover_interval))
        self._summarizer = summarizer
        self._snapshot: CompactionSnapshot | None = None
        self._in_flight: asyncio.Task[None] | None = None
        self._last_scheduled_wm: int = 0

    @property
    def snapshot(self) -> CompactionSnapshot | None:
        return self._snapshot

    def maybe_schedule(self, *, step_idx: int, history: Sequence[str]) -> bool:
        """Kick off non-blocking pre-compaction at turn 7 of each 10-turn window (0 ms caller stall)."""
        n = len(history)
        if step_idx < self.trigger_turn or n < self.trigger_turn:
            return False
        if self._in_flight is not None and not self._in_flight.done():
            return False
        watermark = n
        if watermark - self._last_scheduled_wm < (self.rollover_interval - 3):
            return False
        self._last_scheduled_wm = watermark
        frozen = tuple(history[:watermark])

        async def _worker() -> None:
            text = ""
            if self._summarizer is not None:
                with contextlib.suppress(Exception):
                    text = (await self._summarizer(frozen, watermark)).strip()
            if not text:
                text = _deterministic_compact_history(frozen, watermark=watermark)
            self._snapshot = CompactionSnapshot(watermark=watermark, summary_line=text, created_at=time.monotonic())

        try:
            loop = asyncio.get_running_loop()
            self._in_flight = loop.create_task(_worker())
            return True
        except RuntimeError:
            self._snapshot = CompactionSnapshot(
                watermark=watermark,
                summary_line=_deterministic_compact_history(frozen, watermark=watermark),
                created_at=time.monotonic(),
            )
            return True

    def apply(self, history: Sequence[str], *, step_idx: int) -> list[str]:
        """Swap in ``[COMPACTED HISTORY (1..W)]`` + verbatim delta ``(W+1..N)`` with zero blocking."""
        snap = self._snapshot
        if snap is None or step_idx < self.rollover_interval or len(history) <= snap.watermark:
            return list(history)
        delta = list(history[snap.watermark :])
        return [snap.summary_line, *delta]

    def cancel(self) -> None:
        if self._in_flight is not None and not self._in_flight.done():
            self._in_flight.cancel()
        self._in_flight = None


def parse_semantic_wait_spec(raw: str | None) -> tuple[str, tuple[str, ...]] | None:
    """Parse ``wait_for:Save|Retry`` or ``wait_gone:Uploading`` into ``(mode, needles)``."""
    text = (raw or "").strip()
    if not text or (m := _SEMANTIC_WAIT_RE.match(text)) is None:
        return None
    mode = m.group(1).lower()
    needles = tuple(normalize_label(p) for p in m.group(2).split("|") if normalize_label(p))
    return (mode, needles) if needles else None


def _gbuffer_matches_any(gbuffer: DesktopGBuffer, needles: Sequence[str]) -> str | None:
    snap = gbuffer.snapshot()
    for el in snap.elements:
        lbl = normalize_label(el.label)
        if not lbl:
            continue
        for nd in needles:
            if nd in lbl:
                return el.label
    return None


async def wait_for_gbuffer_condition(
    gbuffer: DesktopGBuffer | None,
    *,
    spec_text: str,
    refresh_fn: Callable[[], Awaitable[None]] | None = None,
    timeout_s: float = 6.0,
    poll_s: float = 0.15,
    abort_check: Callable[[], bool] | None = None,
) -> tuple[bool, str]:
    """Poll live G-Buffer until ``wait_for`` appears or ``wait_gone`` disappears (bounded timeout)."""
    parsed = parse_semantic_wait_spec(spec_text)
    if parsed is None or gbuffer is None:
        return (False, "invalid_semantic_wait")
    mode, needles = parsed
    deadline = time.monotonic() + max(0.1, min(15.0, float(timeout_s)))
    while True:
        if abort_check is not None and abort_check():
            return (False, "aborted")
        if refresh_fn is not None:
            with contextlib.suppress(Exception):
                await refresh_fn()
        hit = _gbuffer_matches_any(gbuffer, needles)
        if mode == "wait_for" and hit is not None:
            return (True, f"Observed '{hit}'")
        if mode == "wait_gone" and hit is None:
            return (True, f"Condition cleared ({'|'.join(needles)})")
        if time.monotonic() >= deadline:
            return (False, f"Timed out waiting for {mode}:{'|'.join(needles)}")
        await asyncio.sleep(max(0.02, float(poll_s)))


__all__ = [
    "BackgroundSessionCompactor",
    "CompactionSnapshot",
    "parse_semantic_wait_spec",
    "wait_for_gbuffer_condition",
]
