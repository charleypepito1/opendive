"""Trigger-time context binding and lightweight Point-and-Talk deictic resolution."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from opendive_os import OSAdapter
from opendive_protocol.events import TriggerSource

DEFAULT_TRIGGER_MAX_AGE_MS: int = 15_000

_APP_SWITCH_RE = re.compile(
    r"^\s*(?:(?:please|can you|could you|hey opendive|s['\u2019]il te pla[iî]t)\s+)*"
    r"(?:open|launch|start|switch to|go to|focus|ouvre|lance|va sur|passe [àa])\s+"
    r"(?:the\s+|app\s+|application\s+)?([A-Za-z0-9][A-Za-z0-9 .+\-]{1,40})\s*[.!?]?\s*$",
    re.IGNORECASE,
)

# Phrases after "open ..." that refer to in-app UI items rather than switching to a different app.
_IN_APP_OPEN_NOUNS: frozenset[str] = frozenset(
    {
        "this", "that", "it", "here", "there", "this one", "that one", "this video", "that video",
        "this link", "that link", "this tab", "new tab", "a new tab", "settings", "preferences",
        "menu", "search", "comments", "link", "file", "folder", "document", "email", "message",
        "celui-là", "celui-ci", "celle-là", "celle-ci", "ici",
    }
)

_DEICTIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:this one|that one)\b", re.IGNORECASE),
    re.compile(r"\b(?:click|tap|press|type|paste|select|open|delete)\s+(?:right\s+)?(?:here|there|this|that)\b", re.IGNORECASE),
    re.compile(r"\b(?:right here|over here|right there)\b", re.IGNORECASE),
    re.compile(r"\b(?:this|that)\s+(?:button|link|video|tab|field|box|row|item|card|one)\b", re.IGNORECASE),
    re.compile(r"\b(?:celui-l[àa]|celui-ci|celle-l[àa]|celle-ci|l[àa]-dessus)\b", re.IGNORECASE),
    re.compile(r"\b(?:clique|appuie|ouvre|supprime|s[ée]lectionne)\s+(?:juste\s+)?ici\b", re.IGNORECASE),
    re.compile(r"\b(?:juste\s+ici|par\s+ici|ici)\b", re.IGNORECASE),
)


def default_clock_ms() -> int:
    """Return current wall-clock time in integer milliseconds."""
    return int(time.time() * 1000)


@dataclass(frozen=True, slots=True)
class TriggerContextRef:
    """Short-lived snapshot of the target app/window/pointer captured at trigger onset."""

    trigger_id: str
    captured_at_ms: int
    trigger_source: TriggerSource
    app_name: str = ""
    window_title: str = ""
    bundle_id: str | None = None
    pid: int | None = None
    active_url: str | None = None
    window_id: str | None = None
    tab_id: str | None = None
    pointer_x: float | None = None
    pointer_y: float | None = None
    os_name: Literal["darwin", "windows", "linux"] = "darwin"
    session_type: str = "aqua"

    def is_fresh(self, now_ms: int | None = None, max_age_ms: int = DEFAULT_TRIGGER_MAX_AGE_MS) -> bool:
        """Return True when this reference was captured within ``max_age_ms`` of ``now_ms``."""
        now = default_clock_ms() if now_ms is None else int(now_ms)
        age = now - self.captured_at_ms
        return 0 <= age <= max(0, int(max_age_ms))


@dataclass(frozen=True, slots=True)
class DeicticResolution:
    """Lightweight Point-and-Talk deictic match anchored to trigger-time pointer coordinates."""

    has_deictic: bool
    matched_phrase: str | None = None
    pointer_x: float | None = None
    pointer_y: float | None = None
    resolved: bool = False
    trigger_id: str | None = None


def utterance_targets_different_app(utterance: str, ref: TriggerContextRef) -> bool:
    """Return True when ``utterance`` explicitly switches to a different app than ``ref.app_name``."""
    match = _APP_SWITCH_RE.match(utterance.strip())
    if not match:
        return False
    target = " ".join(match.group(1).strip().lower().split())
    if not target or target in _IN_APP_OPEN_NOUNS:
        return False
    if target.startswith(("this ", "that ", "the ", "my ", "ce ", "cette ", "mon ", "ma ")):
        return False
    current = " ".join(ref.app_name.strip().lower().split())
    if not current:
        return True
    return not (target == current or target in current or current in target)


def resolve_deictic_reference(text: str, trigger_ref: TriggerContextRef | None) -> DeicticResolution:
    """Detect EN/fr-CA deictic references and attach trigger-onset ``(pointer_x, pointer_y)``."""
    cleaned = text.strip()
    matched_phrase: str | None = None
    for pat in _DEICTIC_PATTERNS:
        m = pat.search(cleaned)
        if m is not None:
            matched_phrase = m.group(0)
            break
    if matched_phrase is None:
        return DeicticResolution(has_deictic=False)
    if trigger_ref is not None and trigger_ref.pointer_x is not None and trigger_ref.pointer_y is not None:
        return DeicticResolution(
            has_deictic=True, matched_phrase=matched_phrase,
            pointer_x=trigger_ref.pointer_x, pointer_y=trigger_ref.pointer_y,
            resolved=True, trigger_id=trigger_ref.trigger_id,
        )
    return DeicticResolution(
        has_deictic=True, matched_phrase=matched_phrase, resolved=False,
        trigger_id=trigger_ref.trigger_id if trigger_ref is not None else None,
    )


class ContextBinder:
    """Captures active target identity at trigger onset and binds it when building ``ContextProbe``."""

    def __init__(
        self, *, clock_ms: Callable[[], int] = default_clock_ms, max_age_ms: int = DEFAULT_TRIGGER_MAX_AGE_MS
    ) -> None:
        self._clock_ms = clock_ms
        self._max_age_ms = max(1, int(max_age_ms))
        self._lock = threading.RLock()
        self._pending: TriggerContextRef | None = None

    def capture_at_trigger(
        self, adapter: OSAdapter | None, source: TriggerSource,
        pointer: tuple[float, float] | None = None, *,
        bundle_id: str | None = None, pid: int | None = None,
        window_id: str | None = None, tab_id: str | None = None, now_ms: int | None = None,
    ) -> TriggerContextRef:
        """Snapshot foreground app/window/URL and optional pointer coords at trigger onset."""
        captured_ms = int(now_ms) if now_ms is not None else int(self._clock_ms())
        app_name, window_title, active_url = "", "", None
        os_name: Literal["darwin", "windows", "linux"] = "darwin"
        session_type = "aqua"
        r_bundle, r_pid, r_wid, r_tid = bundle_id, pid, window_id, tab_id
        if adapter is not None:
            try:
                win = adapter.get_active_window()
                app_name, window_title, active_url = win.app_name, win.window_title, win.url
                os_name, session_type = win.os_name, win.session_type
                r_bundle = r_bundle or getattr(win, "bundle_id", None)
                r_pid = r_pid if r_pid is not None else getattr(win, "pid", None)
                r_wid = r_wid or getattr(win, "window_id", None)
                r_tid = r_tid or getattr(win, "tab_id", None)
            except Exception:
                pass
        px, py = (float(pointer[0]), float(pointer[1])) if pointer is not None else (None, None)
        ref = TriggerContextRef(
            trigger_id=f"trg-{uuid4().hex[:10]}", captured_at_ms=captured_ms, trigger_source=source,
            app_name=app_name, window_title=window_title, bundle_id=r_bundle, pid=r_pid,
            active_url=active_url, window_id=r_wid, tab_id=r_tid, pointer_x=px, pointer_y=py,
            os_name=os_name, session_type=session_type,
        )
        with self._lock:
            self._pending = ref
        return ref

    def peek(self) -> TriggerContextRef | None:
        with self._lock:
            return self._pending

    def clear(self) -> None:
        with self._lock:
            self._pending = None

    def consume_for_probe(
        self, utterance: str, *, now_ms: int | None = None, max_age_ms: int | None = None
    ) -> TriggerContextRef | None:
        """Consume the pending trigger ref if fresh and not overridden by an explicit app switch."""
        with self._lock:
            ref = self._pending
            self._pending = None
        if ref is None:
            return None
        eff_now = int(now_ms) if now_ms is not None else int(self._clock_ms())
        eff_max = self._max_age_ms if max_age_ms is None else int(max_age_ms)
        if not ref.is_fresh(eff_now, max_age_ms=eff_max):
            return None
        if utterance_targets_different_app(utterance, ref):
            return None
        return ref


__all__ = [
    "DEFAULT_TRIGGER_MAX_AGE_MS", "ContextBinder", "DeicticResolution", "TriggerContextRef",
    "default_clock_ms", "resolve_deictic_reference", "utterance_targets_different_app",
]
