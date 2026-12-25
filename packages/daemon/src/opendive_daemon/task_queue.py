"""Sequential multi-task queue for running a list of OpenDive tasks back-to-back."""

from __future__ import annotations

import itertools
import re
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from opendive_protocol.events import TriggerSource

MAX_QUEUE_SIZE = 25

_QUEUE_PREFIX_RE = re.compile(
    r"^(?:queue(?:\s+up)?|add\s+to\s+queue|next\s+task|after\s+this|after\s+that)\s*[:,]?\s+(.+)$",
    re.I,
)
_NUMBERED_ITEM_RE = re.compile(r"(?:^|\s)(?:task\s+)?(\d{1,2})\s*[.)\]:-]\s+", re.I)
_SEMICOLON_SPLIT_RE = re.compile(r"\s*;\s*")


@dataclass(frozen=True, slots=True)
class QueuedTask:
    """Single pending task awaiting sequential execution."""

    text: str
    trigger_source: TriggerSource = TriggerSource.TYPED


def extract_queue_prefix(text: str) -> str | None:
    """Return the task body when text explicitly requests queueing (e.g. ``queue: open Notes``)."""
    m = _QUEUE_PREFIX_RE.match((text or "").strip())
    if not m:
        return None
    body = m.group(1).strip()
    return body if len(body) >= 2 else None


def split_queued_tasks(text: str) -> tuple[str, ...]:
    """Split explicit numbered lists or semicolon-delimited batches into ordered tasks.

    Leaves ordinary single-sentence multi-step goals (e.g. ``open Steam and list my games``)
    untouched so the Brain Planner executes them as one shared-memory workflow.
    """
    raw = (text or "").strip()
    if not raw:
        return ()

    # 1. Explicit numbered list: "1. open Notes 2. open Steam 3. minimize Notes"
    matches = list(_NUMBERED_ITEM_RE.finditer(raw))
    if len(matches) >= 2:
        nums = [int(m.group(1)) for m in matches]
        if nums[0] == 1 and all(b == a + 1 for a, b in itertools.pairwise(nums)):
            parts: list[str] = []
            for idx, m in enumerate(matches):
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
                chunk = raw[m.end() : end].strip().rstrip(";,")
                if chunk:
                    parts.append(chunk)
            if len(parts) >= 2:
                return tuple(parts[:MAX_QUEUE_SIZE])

    # 2. Explicit semicolon-separated batch: "open Notes; check Steam; minimize Notes"
    if ";" in raw and "http://" not in raw.lower() and "https://" not in raw.lower():
        chunks = [c.strip() for c in _SEMICOLON_SPLIT_RE.split(raw) if len(c.strip()) >= 3]
        if len(chunks) >= 2:
            return tuple(chunks[:MAX_QUEUE_SIZE])

    return (raw,)


class TaskQueue:
    """Thread-safe FIFO task queue with batch progress tracking."""

    def __init__(self, *, max_size: int = MAX_QUEUE_SIZE) -> None:
        self._max_size = max(1, int(max_size))
        self._lock = threading.Lock()
        self._items: deque[QueuedTask] = deque()
        self._batch_total: int = 0
        self._batch_completed: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def snapshot(self) -> tuple[QueuedTask, ...]:
        with self._lock:
            return tuple(self._items)

    def enqueue(self, text: str, trigger_source: TriggerSource = TriggerSource.TYPED) -> int:
        cleaned = (text or "").strip()
        if not cleaned:
            return len(self)
        with self._lock:
            if len(self._items) >= self._max_size:
                return len(self._items)
            self._items.append(QueuedTask(text=cleaned, trigger_source=trigger_source))
            if self._batch_total == 0:
                self._batch_total = len(self._items) + 1
            else:
                self._batch_total += 1
            return len(self._items)

    def enqueue_many(self, texts: Sequence[str], trigger_source: TriggerSource = TriggerSource.TYPED) -> int:
        added = 0
        with self._lock:
            for raw in texts:
                cleaned = (raw or "").strip()
                if not cleaned or len(self._items) >= self._max_size:
                    continue
                self._items.append(QueuedTask(text=cleaned, trigger_source=trigger_source))
                added += 1
            if added:
                if self._batch_total == 0:
                    self._batch_total = added + 1
                else:
                    self._batch_total += added
        return added

    def start_batch(self, rest_texts: Sequence[str], trigger_source: TriggerSource = TriggerSource.TYPED) -> int:
        """Queue remaining items after the first item of a batch starts immediately."""
        with self._lock:
            self._batch_completed = 0
            self._batch_total = 1
            added = 0
            for raw in rest_texts:
                cleaned = (raw or "").strip()
                if not cleaned or len(self._items) >= self._max_size:
                    continue
                self._items.append(QueuedTask(text=cleaned, trigger_source=trigger_source))
                added += 1
            self._batch_total = 1 + added
            return added

    def pop_next(self) -> tuple[QueuedTask, int, int] | None:
        """Pop the next queued task along with ``(1-based index, total)`` for HUD display."""
        with self._lock:
            if not self._items:
                self._batch_total = 0
                self._batch_completed = 0
                return None
            self._batch_completed += 1
            item = self._items.popleft()
            idx = self._batch_completed + 1
            total = max(self._batch_total, idx + len(self._items))
            return (item, idx, total)

    def reset_if_empty(self) -> None:
        with self._lock:
            if not self._items:
                self._batch_total = 0
                self._batch_completed = 0

    def clear(self) -> int:
        with self._lock:
            dropped = len(self._items)
            self._items.clear()
            self._batch_total = 0
            self._batch_completed = 0
            return dropped


__all__ = [
    "MAX_QUEUE_SIZE",
    "QueuedTask",
    "TaskQueue",
    "extract_queue_prefix",
    "split_queued_tasks",
]
