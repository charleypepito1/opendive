"""Safe mid-speech speculative execution for strictly GREEN, idempotent app-open clauses.

Listens to streaming partial transcripts while the daemon is ``ARMED``. When a user says
"open Calendar and schedule..." or "switch to Spotify and play...", once the leading
idempotent ``open_app`` / ``focus_app`` clause is stable across 2 consecutive partials
(>= 220 ms), OpenDive pre-launches the app immediately in the background while the user
finishes speaking, then strips the already-executed prefix from the final utterance.

Safety invariants (Code > Model):
- NEVER executes typing, clicking, shell commands, URLs, or any YELLOW/RED actions.
- NEVER fires when Blindfold is active or when ``scoped_app`` disagrees with the target.
- Only targets apps verified in ``daemon.apps`` (exact or RapidFuzz >= 92 match).
"""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rapidfuzz import fuzz

from opendive_daemon.diag_log import log_diag
from opendive_os import AppEntry
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import DaemonState, RiskTier, TriggerSource
from opendive_router import safety_gate as _sg

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

MIN_STABLE_PARTIALS = 2
MIN_STABLE_MS = 220.0
MIN_FUZZY_SCORE = 92.0

_SPECULATIVE_LEAD_RE = re.compile(
    r"(?i)^(?P<prefix>(?:hey\s+opendive\s+|opendive\s+|please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:open|launch|switch\s+to|focus)\s+(?:the\s+)?(?P<app>[a-z0-9][a-z0-9 .+\-]{1,28}?))"
    r"\s+(?P<conj>and|then|to)\s+(?P<rest>.+)$"
)
_BLOCKED_APP_TOKENS: frozenset[str] = frozenset({
    "the", "a", "an", "it", "this", "that", "tab", "window", "link", "page", "file", "folder",
})


@dataclass(frozen=True, slots=True)
class SpeculativePrefix:
    """Validated strictly-GREEN idempotent leading clause extracted from a partial transcript."""

    app_entry: AppEntry
    matched_prefix: str
    conjunction: str


def _resolve_installed_app(query: str, apps: list[AppEntry]) -> AppEntry | None:
    norm = " ".join(query.strip().lower().split())
    if not norm or norm in _BLOCKED_APP_TOKENS:
        return None
    for app in apps:
        names = (app.name.lower(), *(a.lower() for a in app.aliases))
        if norm in names:
            return app
    best_app: AppEntry | None = None
    best_score = 0.0
    for app in apps:
        for cand in (app.name.lower(), *(a.lower() for a in app.aliases)):
            score = float(fuzz.ratio(norm, cand))
            if score > best_score:
                best_score = score
                best_app = app
    return best_app if best_score >= MIN_FUZZY_SCORE else None


def extract_speculative_prefix(partial_text: str, apps: list[AppEntry]) -> SpeculativePrefix | None:
    """Extract a strictly GREEN idempotent ``open_app`` prefix when followed by a continuation clause."""
    cleaned = " ".join((partial_text or "").strip().split())
    if not cleaned:
        return None
    m = _SPECULATIVE_LEAD_RE.match(cleaned)
    if m is None:
        return None
    rest = m.group("rest").strip()
    if len(rest) < 2:
        return None
    app = _resolve_installed_app(m.group("app"), apps)
    if app is None:
        return None
    return SpeculativePrefix(
        app_entry=app,
        matched_prefix=m.group("prefix").strip(),
        conjunction=m.group("conj").strip().lower(),
    )


class SpeculativeSpeechCoordinator:
    """Debounces partial transcripts and safely pre-launches verified GREEN apps mid-speech."""

    def __init__(
        self,
        daemon: HeadlessDaemon,
        *,
        clock: Callable[[], float] = time.monotonic,
        min_stable_ms: float = MIN_STABLE_MS,
        min_stable_partials: int = MIN_STABLE_PARTIALS,
        async_launch: bool = True,
    ) -> None:
        self._daemon = daemon
        self._clock = clock
        self._min_stable_ms = max(0.0, float(min_stable_ms))
        self._min_stable_partials = max(1, int(min_stable_partials))
        self._async_launch = async_launch
        self._lock = threading.Lock()
        self._candidate_app: str | None = None
        self._candidate_first_seen: float = 0.0
        self._candidate_hits: int = 0
        self._executed_app: str | None = None
        self._executed_prefix_norm: str | None = None

    def reset(self) -> None:
        with self._lock:
            self._candidate_app = None
            self._candidate_first_seen = 0.0
            self._candidate_hits = 0
            self._executed_app = None
            self._executed_prefix_norm = None

    @property
    def executed_app(self) -> str | None:
        with self._lock:
            return self._executed_app

    def _allowed_by_safety(self, app: AppEntry) -> bool:
        cfg = self._daemon.config
        if not getattr(cfg.audio, "speculative_speech_enabled", True):
            return False
        if self._daemon.dry_run or self._daemon.adapter is None:
            return False
        if self._daemon.fsm.state != DaemonState.ARMED:
            return False
        scoped = (cfg.safety.scoped_app or "").strip().lower()
        if scoped and scoped not in app.name.lower():
            return False
        probe = ContextProbe(
            utterance=f"open {app.name}",
            trigger_source=TriggerSource.VOICE,
            active_app=app.name,
        )
        bf_cfg = _sg.blindfold_config_from_config(cfg, redactor_ready=False)
        return not _sg.check_blindfold(probe, bf_cfg).blocked

    def observe_partial(self, partial_text: str) -> bool:
        """Inspect a streaming partial transcript; returns True when a speculative launch fires."""
        if not getattr(self._daemon.config.audio, "speculative_speech_enabled", True):
            return False
        if self._daemon.fsm.state != DaemonState.ARMED:
            return False
        parsed = extract_speculative_prefix(partial_text, self._daemon.apps)
        if parsed is None:
            return False
        if not self._allowed_by_safety(parsed.app_entry):
            return False

        now = self._clock()
        app_key = parsed.app_entry.name.lower()
        with self._lock:
            if self._executed_app is not None:
                return False
            if self._candidate_app != app_key:
                self._candidate_app = app_key
                self._candidate_first_seen = now
                self._candidate_hits = 1
                return False
            self._candidate_hits += 1
            elapsed_ms = (now - self._candidate_first_seen) * 1000.0
            if self._candidate_hits < self._min_stable_partials or elapsed_ms < self._min_stable_ms:
                return False
            self._executed_app = parsed.app_entry.name
            self._executed_prefix_norm = " ".join(parsed.matched_prefix.lower().split())

        self._fire_launch(parsed.app_entry)
        return True

    def _fire_launch(self, app: AppEntry) -> None:
        adapter = self._daemon.adapter
        if adapter is None:
            return

        def _run() -> None:
            t0 = time.perf_counter()
            with contextlib.suppress(Exception):
                res = adapter.open_app(app.name)
                if res.ok:
                    ms = (time.perf_counter() - t0) * 1000.0
                    log_diag(f"speculative_open_app: app={app.name!r} ms={ms:.1f}")
                    self._daemon._emit(
                        ev.Tier0FlashEvent(
                            command=f"open {app.name}",
                            action_summary=f"Opening {app.name} (mid-speech)",
                            latency_ms=ms,
                            risk=RiskTier.GREEN,
                        )
                    )

        if self._async_launch:
            threading.Thread(target=_run, name="opendive-speculative-open", daemon=True).start()
        else:
            _run()

    def strip_executed_prefix(self, final_utterance: str) -> str:
        """Remove an already-speculatively-executed ``open <app> and`` prefix from the final utterance."""
        with self._lock:
            executed_prefix = self._executed_prefix_norm
            executed_app = self._executed_app
            self._candidate_app = None
            self._candidate_hits = 0
            self._executed_app = None
            self._executed_prefix_norm = None

        raw = " ".join((final_utterance or "").strip().split())
        if not executed_prefix or not executed_app or not raw:
            return raw

        parsed = extract_speculative_prefix(raw, self._daemon.apps)
        if parsed is None or parsed.app_entry.name.lower() != executed_app.lower():
            return raw
        m = _SPECULATIVE_LEAD_RE.match(raw)
        if m is None:
            return raw
        remainder = m.group("rest").strip()
        return remainder or raw


__all__ = [
    "SpeculativePrefix",
    "SpeculativeSpeechCoordinator",
    "extract_speculative_prefix",
]
