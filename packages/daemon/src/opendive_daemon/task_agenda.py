"""Resumable LIFO mid-task interruption agenda (push/pause -> handle interruption -> resume).

Inspired by conversational desktop multitasking:
- Interrupting a running task ("hold on, open Calculator") pauses the active task on a LIFO
  stack, handles the interruption, and pops/resumes the paused task once the interruption finishes.
- "Scratch that" drops the current task and resumes the previous paused task.
- "Don't do the previous task" / "skip the previous task" drops the most recently paused task
  while keeping the active one.
- Hard abort ("stop", "cancel", 2x Esc) clears the entire stack cleanly.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

from opendive_protocol.events import TriggerSource

_MAX_AGENDA_DEPTH = 4
_PAUSE_AND_RUN_RE = re.compile(
    r"^(?:hold\s+on|one\s+sec(?:ond)?|quick(?:ly)?|first|wait\s+a\s+sec(?:ond)?|before\s+that|real\s+quick)"
    r"(?:[\s,]+(?:can\s+you\s+|could\s+you\s+|please\s+)?)(?P<cmd>.{3,200})$",
    re.IGNORECASE,
)
_SCRATCH_THAT_RE = re.compile(
    r"^(?:scratch\s+that|never\s*mind\s+this(?:\s+one)?|drop\s+this(?:\s+task)?|go\s+back\s+to\s+(?:the\s+)?previous(?:\s+task)?)[.!?\s]*$",
    re.IGNORECASE,
)
_DROP_PREVIOUS_RE = re.compile(
    r"^(?:don'?t\s+do\s+the\s+previous(?:\s+task)?|skip\s+the\s+previous(?:\s+task)?|forget\s+the\s+previous(?:\s+task)?|cancel\s+the\s+paused(?:\s+task)?)[.!?\s]*$",
    re.IGNORECASE,
)
_RESUME_PREVIOUS_RE = re.compile(
    r"^(?:resume(?:\s+previous(?:\s+task)?)?|continue(?:\s+(?:the\s+)?previous(?:\s+task)?)?|back\s+to\s+what\s+you\s+were\s+doing)[.!?\s]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PausedTaskItem:
    """In-memory snapshot of a task paused by a mid-run user interruption."""

    utterance: str
    trigger_source: TriggerSource
    paused_at: float
    active_app: str = ""
    note: str = ""


@dataclass(frozen=True, slots=True)
class AgendaCommand:
    """Parsed interruption-stack control intent."""

    kind: str  # pause_and_run | scratch_and_resume | drop_previous | resume_previous
    new_command: str = ""


def parse_agenda_command(text: str, *, is_executing: bool, has_paused: bool) -> AgendaCommand | None:
    """Detect zero-latency interruption-stack phrases."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return None
    if has_paused and _DROP_PREVIOUS_RE.match(cleaned):
        return AgendaCommand(kind="drop_previous")
    if has_paused and _SCRATCH_THAT_RE.match(cleaned):
        return AgendaCommand(kind="scratch_and_resume")
    if not is_executing and has_paused and _RESUME_PREVIOUS_RE.match(cleaned):
        return AgendaCommand(kind="resume_previous")
    if is_executing and (m := _PAUSE_AND_RUN_RE.match(cleaned)) is not None:
        cmd = m.group("cmd").strip(" ,.!?")
        if len(cmd) >= 3:
            return AgendaCommand(kind="pause_and_run", new_command=cmd)
    return None


class TaskAgenda:
    """Thread-safe LIFO stack of paused tasks for the current live session."""

    def __init__(self, *, max_depth: int = _MAX_AGENDA_DEPTH, ttl_s: float = 600.0) -> None:
        self._max_depth = max(1, int(max_depth))
        self._ttl_s = max(30.0, float(ttl_s))
        self._lock = threading.Lock()
        self._active_utterance: str = ""
        self._active_source: TriggerSource = TriggerSource.HOTKEY
        self._active_app: str = ""
        self._paused: list[PausedTaskItem] = []

    def _prune_locked(self) -> None:
        cutoff = time.monotonic() - self._ttl_s
        self._paused = [p for p in self._paused if p.paused_at >= cutoff]

    def set_active(self, utterance: str, trigger_source: TriggerSource, *, active_app: str = "") -> None:
        with self._lock:
            self._active_utterance = utterance.strip()
            self._active_source = trigger_source
            self._active_app = active_app.strip()

    def clear_active(self) -> None:
        with self._lock:
            self._active_utterance = ""

    def pause_active(self, *, note: str = "") -> PausedTaskItem | None:
        """Push the currently active task onto the LIFO stack."""
        with self._lock:
            self._prune_locked()
            if not self._active_utterance:
                return None
            item = PausedTaskItem(
                utterance=self._active_utterance,
                trigger_source=self._active_source,
                paused_at=time.monotonic(),
                active_app=self._active_app,
                note=note,
            )
            self._paused.append(item)
            while len(self._paused) > self._max_depth:
                self._paused.pop(0)
            self._active_utterance = ""
            return item

    def pop_paused(self) -> PausedTaskItem | None:
        """Pop the most recently paused task (LIFO)."""
        with self._lock:
            self._prune_locked()
            return self._paused.pop() if self._paused else None

    def drop_top_paused(self) -> PausedTaskItem | None:
        return self.pop_paused()

    def peek_paused(self) -> PausedTaskItem | None:
        with self._lock:
            self._prune_locked()
            return self._paused[-1] if self._paused else None

    @property
    def depth(self) -> int:
        with self._lock:
            self._prune_locked()
            return len(self._paused)

    def clear_all(self) -> int:
        with self._lock:
            n = len(self._paused)
            self._paused.clear()
            self._active_utterance = ""
            return n


__all__ = [
    "AgendaCommand",
    "PausedTaskItem",
    "TaskAgenda",
    "parse_agenda_command",
]
