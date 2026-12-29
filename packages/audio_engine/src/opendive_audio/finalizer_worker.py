"""Non-blocking background STT finalizer worker decoupled from the real-time audio pump."""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from opendive_protocol.events import TriggerSource

_GOODBYE_SUFFIX_RE = re.compile(
    r"[\s,;:-]+(?:thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thanks(?:\s+a\s+lot)?)[.!?\s]*$",
    flags=re.IGNORECASE,
)


def strip_goodbye_word(text: str) -> tuple[str, bool]:
    """Strip a trailing voice goodbye cue (``thank you`` / ``thanks``) from a command."""
    raw = text.strip()
    if not raw:
        return ("", False)
    m = _GOODBYE_SUFFIX_RE.search(raw)
    return (raw[: m.start()].strip(" ,;:-"), True) if m is not None else (raw, False)


@dataclass(frozen=True, slots=True)
class UtteranceResult:
    """Finalized utterance or dictation phrase emitted by ``SpeechBranch``."""

    text: str
    trigger_source: TriggerSource
    stt_ms: float
    turn_probability: float
    turn_latency_ms: float
    is_dictation: bool = False


@dataclass(frozen=True, slots=True)
class FinalizationJob:
    """Queued STT finalization task executed off the real-time audio pump thread."""

    job_id: int
    finalize_fn: Callable[[], tuple[str, float]]
    is_dictation: bool
    turn_probability: float
    turn_latency_ms: float
    trigger_source: TriggerSource
    enqueued_at: float
    on_utterance_extra: Callable[[UtteranceResult], None] | None = None


@dataclass(frozen=True, slots=True)
class FinalizationOutcome:
    """Completion metadata delivered when a queued finalization yields empty text or fails."""

    job_id: int
    utterance: UtteranceResult | None = None
    error: str | None = None
    queue_wait_ms: float = 0.0
    is_dictation: bool = False


def build_detached_finalize_fn(
    transcriber: Any | None, chunks: Sequence[np.ndarray]
) -> Callable[[], tuple[str, float]]:
    """Detach audio from ``transcriber`` when supported so background inference never races."""
    if transcriber is None:
        return lambda: ("", 0.0)
    if getattr(transcriber, "prefer_stream_finalize", False) and callable(
        getattr(transcriber, "finalize_stream", None)
    ):
        return transcriber.finalize_stream
    transcribe_samples: Any = getattr(transcriber, "transcribe_samples", None)
    if callable(transcribe_samples) and chunks:
        audio = np.concatenate(list(chunks))
        stop_fn = getattr(transcriber, "stop", None)
        if callable(stop_fn):
            with contextlib.suppress(Exception):
                stop_fn()

        def _run_detached() -> tuple[str, float]:
            res: Any = transcribe_samples(audio)
            return (str(res[0]), float(res[1]))

        return _run_detached
    return transcriber.finalize_stream


class SttFinalizerWorker:
    """Bounded non-blocking background thread executing ``finalize_stream()`` off the audio pump."""

    def __init__(
        self, *,
        on_utterance: Callable[[UtteranceResult], None] | None = None,
        on_empty: Callable[[FinalizationOutcome], None] | None = None,
        on_error: Callable[[Exception, FinalizationJob], None] | None = None,
        max_pending: int = 4,
    ) -> None:
        self.on_utterance, self.on_empty, self.on_error = on_utterance, on_empty, on_error
        self._max_pending = max(1, int(max_pending))
        self._cond = threading.Condition()
        self._queue: deque[FinalizationJob] = deque()
        self._thread: threading.Thread | None = None
        self._stopped = self._running_job = False
        self._next_job_id = self._dropped_count = self._completed_count = self._cancel_gen = 0

    @property
    def in_flight(self) -> bool:
        with self._cond:
            return self._running_job or bool(self._queue)

    @property
    def pending_count(self) -> int:
        with self._cond:
            return len(self._queue)

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count

    @property
    def completed_count(self) -> int:
        with self._cond:
            return self._completed_count

    def start(self) -> None:
        """Start the background finalizer worker thread if not already running."""
        with self._cond:
            self._stopped = False
            self._ensure_thread_locked()

    def _ensure_thread_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._worker_loop, name="opendive-stt-finalizer", daemon=True
        )
        self._thread.start()

    def submit(
        self,
        finalize_fn: Callable[[], tuple[str, float]],
        *,
        is_dictation: bool = False,
        turn_probability: float = 1.0,
        turn_latency_ms: float = 0.0,
        trigger_source: TriggerSource = TriggerSource.VOICE,
        on_utterance_extra: Callable[[UtteranceResult], None] | None = None,
    ) -> bool:
        """Enqueue a finalization job without blocking; drops oldest pending job if overwhelmed."""
        with self._cond:
            if self._stopped:
                return False
            if len(self._queue) >= self._max_pending:
                self._queue.popleft()
                self._dropped_count += 1
            self._next_job_id += 1
            self._queue.append(
                FinalizationJob(
                    self._next_job_id, finalize_fn, is_dictation, turn_probability,
                    turn_latency_ms, trigger_source, time.monotonic(), on_utterance_extra,
                )
            )
            self._ensure_thread_locked()
            self._cond.notify_all()
            return True

    def cancel_pending(self) -> int:
        """Drop all queued finalization jobs and suppress any currently in-flight job's callback."""
        with self._cond:
            self._cancel_gen += 1
            dropped = len(self._queue)
            self._queue.clear()
            self._dropped_count += dropped
            self._cond.notify_all()
            return dropped

    def drain(self, timeout_s: float = 5.0) -> bool:
        """Wait until all queued and active finalization jobs finish (useful for tests/teardown)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._queue or self._running_job:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def stop(self, timeout_s: float = 2.0, *, cancel_pending: bool = True) -> None:
        """Signal shutdown, optionally drop pending jobs, and join the worker thread."""
        with self._cond:
            self._stopped = True
            if cancel_pending:
                self._queue.clear()
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        with self._cond:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stopped:
                    self._cond.wait(timeout=0.5)
                if not self._queue and self._stopped:
                    return
                job = self._queue.popleft()
                job_gen = self._cancel_gen
                self._running_job = True
            queue_wait_ms = max(0.0, (time.monotonic() - job.enqueued_at) * 1000.0)
            try:
                raw_text, stt_ms = job.finalize_fn()
                with self._cond:
                    if job_gen != self._cancel_gen:
                        self._dropped_count += 1
                        continue
                cleaned, _ = strip_goodbye_word(raw_text)
                if cleaned:
                    res = UtteranceResult(
                        text=cleaned, trigger_source=job.trigger_source, stt_ms=float(stt_ms),
                        turn_probability=job.turn_probability, turn_latency_ms=job.turn_latency_ms,
                        is_dictation=job.is_dictation,
                    )
                    if job.on_utterance_extra is not None:
                        job.on_utterance_extra(res)
                    if self.on_utterance is not None:
                        self.on_utterance(res)
                elif self.on_empty is not None:
                    self.on_empty(
                        FinalizationOutcome(job_id=job.job_id, queue_wait_ms=queue_wait_ms, is_dictation=job.is_dictation)
                    )
            except Exception as exc:
                if self.on_error is not None:
                    with contextlib.suppress(Exception):
                        self.on_error(exc, job)
                elif self.on_empty is not None:
                    with contextlib.suppress(Exception):
                        self.on_empty(
                            FinalizationOutcome(
                                job_id=job.job_id, error=str(exc), queue_wait_ms=queue_wait_ms, is_dictation=job.is_dictation,
                            )
                        )
            finally:
                with self._cond:
                    self._running_job = False
                    self._completed_count += 1
                    self._cond.notify_all()


__all__ = [
    "FinalizationJob",
    "FinalizationOutcome",
    "SttFinalizerWorker",
    "UtteranceResult",
    "build_detached_finalize_fn",
    "strip_goodbye_word",
]
