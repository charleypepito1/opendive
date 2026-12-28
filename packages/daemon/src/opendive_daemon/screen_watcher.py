"""Cross-platform $0-idle Screen Watcher (local RAM pixel-diff + OS-native OCR polling).

Allows natural commands like:
- "let me know when this download finishes"
- "watch my screen until 'Build succeeded' appears"
- "when this download finishes, close the window"

Runs strictly at $0 LLM cost while waiting: checks Blindfold on every tick (never captures
or runs OCR during sensitive apps/URLs), computes a lightweight 64x36 luma MAD diff in RAM,
runs OS-native OCR only when the frame changes, and hard-blocks unattended destructive
follow-up actions (converting them to notify-only alerts).
"""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import numpy as np
from PIL import Image

from opendive_daemon.diag_log import log_diag
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_os.native_ocr import scan_screen_native_ocr
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import DaemonState, ExecutionTier, TriggerSource
from opendive_router import safety_gate as _sg

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

WatchMode = Literal["text_appear", "text_disappear", "screen_change"]

DEFAULT_POLL_INTERVAL_S = 2.5
DEFAULT_TTL_S = 1800.0
MAX_ACTIVE_WATCHES = 6
_DIFF_THRESHOLD_MAD = 1.8

_COMPLETION_PHRASES: dict[str, tuple[str, ...]] = {
    "download": ("download complete", "downloaded", "completed", "finished", "100%", "done"),
    "upload": ("upload complete", "uploaded", "completed", "finished", "100%", "done"),
    "build": ("build succeeded", "compiled successfully", "built in", "0 errors", "finished", "done"),
    "install": ("installation complete", "installed", "successfully installed", "finished", "done"),
    "render": ("render complete", "export complete", "exported", "finished", "100%", "done"),
    "export": ("export complete", "exported", "finished", "100%", "done"),
    "compile": ("compiled", "build succeeded", "finished", "done"),
    "test": ("passed", "all tests passed", "0 failed", "finished"),
    "deploy": ("deployed", "deployment complete", "live", "finished"),
    "sync": ("synced", "up to date", "sync complete", "finished"),
}

_STOP_WATCH_RE = re.compile(
    r"(?i)^(?:stop|cancel|clear|disable|remove)\s+(?:all\s+)?(?:the\s+)?(?:screen\s+)?watch(?:es|ing|er)?[.!?\s]*$"
)
_LIST_WATCH_RE = re.compile(
    r"(?i)^(?:list|show|what\s+are)\s+(?:my\s+|the\s+)?(?:active\s+)?(?:screen\s+)?watch(?:es|ers)?[.!?\s]*$"
)
_QUOTED_WATCH_RE = re.compile(
    r"(?i)(?:let\s+me\s+know|tell\s+me|notify\s+me|alert\s+me|watch(?:\s+(?:my|the)\s+screen)?(?:\s+until)?)\s+"
    r"(?:when\s+|until\s+)?['\"](?P<phrase>[^'\"]{2,80})['\"]\s*"
    r"(?:(?P<disappear>disappears?|goes?\s+away|ends?)|(?:appears?|shows?\s+up|finishes?))?"
    r"(?:(?:\s*,?\s*(?:and|then)\s+)(?P<followup>[^.!?\n]{3,120}))?[.!?\s]*$"
)
_ACTIVITY_WATCH_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:(?:let\s+me\s+know|tell\s+me|notify\s+me|alert\s+me|watch(?:\s+(?:my|the)\s+screen)?)\s+(?:when|until)\s+|when\s+)"
    r"(?:this\s+|the\s+|my\s+)?(?P<activity>download|upload|build|install(?:ation)?|render|export|compile|tests?|deploy(?:ment)?|sync)\s+"
    r"(?:is\s+)?(?:finish(?:es|ed)?|complete(?:s|d)?|done|ends?|ready)"
    r"(?:(?:\s*,?\s*(?:and|then|,)\s*)(?P<followup>[^.!?\n]{3,120}))?[.!?\s]*$"
)
_GENERIC_CHANGE_WATCH_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:let\s+me\s+know|tell\s+me|notify\s+me|alert\s+me|watch\s+(?:my|the)\s+screen)\s+"
    r"(?:when|until)\s+(?:something\s+happens|the\s+screen\s+changes|anything\s+changes)"
    r"(?:(?:\s*,?\s*(?:and|then)\s+)(?P<followup>[^.!?\n]{3,120}))?[.!?\s]*$"
)


@dataclass(frozen=True, slots=True)
class ScreenWatchSpec:
    """Declarative $0-idle local screen watch condition."""

    watch_id: str
    description: str
    mode: WatchMode
    match_phrases: tuple[str, ...] = ()
    follow_up_command: str | None = None
    blocked_destructive_followup: str | None = None
    created_at: float = 0.0
    ttl_s: float = DEFAULT_TTL_S


def _normalize_activity_key(raw: str) -> str:
    low = raw.strip().lower()
    for key in _COMPLETION_PHRASES:
        if low.startswith(key):
            return key
    return "download"


def _sanitize_followup(raw: str | None) -> tuple[str | None, str | None]:
    cleaned = " ".join((raw or "").strip(" ,.;!?").split())
    if not cleaned:
        return (None, None)
    if _sg.is_denied_shell_text(cleaned):
        return (None, cleaned)
    destructive, _rule = _sg.is_destructive_utterance(cleaned)
    if destructive:
        return (None, cleaned)
    return (cleaned, None)


def parse_screen_watch_intent(text: str, *, now: float | None = None) -> ScreenWatchSpec | None:
    """Parse a natural screen-watch utterance into a ``ScreenWatchSpec``, or None."""
    raw = " ".join((text or "").strip().split())
    if not raw or len(raw) > 260:
        return None
    ts = time.monotonic() if now is None else now
    wid = f"watch-{uuid4().hex[:8]}"

    if (m := _QUOTED_WATCH_RE.search(raw)) is not None:
        phrase = m.group("phrase").strip()
        mode: WatchMode = "text_disappear" if m.group("disappear") else "text_appear"
        followup, blocked = _sanitize_followup(m.group("followup"))
        verb = "disappears" if mode == "text_disappear" else "appears"
        return ScreenWatchSpec(
            watch_id=wid,
            description=f"Watch until '{phrase}' {verb}",
            mode=mode,
            match_phrases=(phrase.lower(),),
            follow_up_command=followup,
            blocked_destructive_followup=blocked,
            created_at=ts,
        )

    if (m := _ACTIVITY_WATCH_RE.match(raw)) is not None:
        act_raw = m.group("activity").strip()
        act_key = _normalize_activity_key(act_raw)
        followup, blocked = _sanitize_followup(m.group("followup"))
        return ScreenWatchSpec(
            watch_id=wid,
            description=f"Watch until {act_raw} finishes",
            mode="text_appear",
            match_phrases=_COMPLETION_PHRASES[act_key],
            follow_up_command=followup,
            blocked_destructive_followup=blocked,
            created_at=ts,
        )

    if (m := _GENERIC_CHANGE_WATCH_RE.match(raw)) is not None:
        followup, blocked = _sanitize_followup(m.group("followup"))
        return ScreenWatchSpec(
            watch_id=wid,
            description="Watch until the screen changes",
            mode="screen_change",
            match_phrases=(),
            follow_up_command=followup,
            blocked_destructive_followup=blocked,
            created_at=ts,
        )
    return None


def compute_frame_luma_sig(image: Image.Image) -> np.ndarray:
    """Downsample PIL image to a 64x36 float32 grayscale thumbnail for cheap RAM diffing."""
    small = image.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32)


def _default_capture_image(daemon: HeadlessDaemon) -> Image.Image | None:
    rpc = getattr(daemon.agent_loop, "win_native_rpc", None) if daemon.agent_loop is not None else None
    if rpc is not None:
        from opendive_daemon.speculative_capture import capture_via_win_rpc

        with contextlib.suppress(Exception):
            cap = capture_via_win_rpc(rpc, daemon.config)
            if cap is not None:
                return cap.image
    from opendive_mcp.vision_tier3 import capture_active_window_ram

    with contextlib.suppress(Exception):
        cap = capture_active_window_ram()
        return cap.image
    return None


def _default_ocr_text(daemon: HeadlessDaemon, image: Image.Image) -> str:
    rpc = getattr(daemon.agent_loop, "win_native_rpc", None) if daemon.agent_loop is not None else None
    with contextlib.suppress(Exception):
        res = scan_screen_native_ocr(win_native_rpc=rpc, image=image)
        if res.ok and res.elements:
            return "\n".join(el.text for el in res.elements if el.text)
    return ""


class ScreenWatcherManager:
    """Background $0-idle monitor evaluating active ``ScreenWatchSpec`` entries."""

    def __init__(
        self,
        daemon: HeadlessDaemon,
        *,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        capture_fn: Callable[[], Image.Image | None] | None = None,
        ocr_fn: Callable[[Image.Image], str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._daemon = daemon
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._capture_fn = capture_fn or (lambda: _default_capture_image(daemon))
        self._ocr_fn = ocr_fn or (lambda img: _default_ocr_text(daemon, img))
        self._clock = clock
        self._lock = threading.RLock()
        self._watches: dict[str, ScreenWatchSpec] = {}
        self._last_sig: np.ndarray | None = None
        self._last_ocr_lower: str = ""
        self._saw_text_once: set[str] = set()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def add_watch(self, spec: ScreenWatchSpec) -> ScreenWatchSpec:
        with self._lock:
            if len(self._watches) >= MAX_ACTIVE_WATCHES:
                oldest = next(iter(self._watches))
                self._watches.pop(oldest, None)
            self._watches[spec.watch_id] = spec
            self._last_sig = None
            self._ensure_thread_locked()
        return spec

    def list_watches(self) -> list[ScreenWatchSpec]:
        with self._lock:
            return list(self._watches.values())

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._watches)
            self._watches.clear()
            self._saw_text_once.clear()
            self._last_sig = None
            return count

    def stop(self) -> None:
        self._stop_evt.set()
        self.clear_all()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        self._thread = None

    def _ensure_thread_locked(self) -> None:
        if self._stop_evt.is_set():
            self._stop_evt.clear()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._loop, name="opendive-screen-watcher", daemon=True
            )
            self._thread.start()

    def _is_blindfolded(self) -> bool:
        probe = ContextProbe(utterance="screen_watch", trigger_source=TriggerSource.CLI)
        if self._daemon.adapter is not None:
            with contextlib.suppress(Exception):
                win = self._daemon.adapter.get_active_window()
                probe = ContextProbe(
                    utterance="screen_watch",
                    trigger_source=TriggerSource.CLI,
                    os=win.os_name,
                    session_type=win.session_type,
                    active_app=win.app_name,
                    active_window_title=win.window_title,
                    active_url=win.url,
                )
        bf_cfg = _sg.blindfold_config_from_config(self._daemon.config, redactor_ready=False)
        return bool(_sg.check_blindfold(probe, bf_cfg).blocked)

    def poll_once(self) -> list[ScreenWatchSpec]:
        """Run one zero-LLM poll cycle; returns any watches that triggered on this tick."""
        now = self._clock()
        with self._lock:
            if not self._watches:
                return []
            expired = [wid for wid, w in self._watches.items() if (now - w.created_at) >= w.ttl_s]
            for wid in expired:
                self._watches.pop(wid, None)
                self._saw_text_once.discard(wid)
            active = list(self._watches.values())
        if not active or self._is_blindfolded():
            return []

        image = self._capture_fn()
        if image is None:
            return []
        sig = compute_frame_luma_sig(image)
        prev_sig = self._last_sig
        changed = prev_sig is None or float(np.mean(np.abs(sig - prev_sig))) >= _DIFF_THRESHOLD_MAD
        self._last_sig = sig

        needs_ocr = any(w.mode in {"text_appear", "text_disappear"} for w in active)
        if needs_ocr and (changed or not self._last_ocr_lower):
            self._last_ocr_lower = (self._ocr_fn(image) or "").lower()

        triggered: list[ScreenWatchSpec] = []
        for watch in active:
            if watch.mode == "screen_change":
                if prev_sig is not None and changed:
                    triggered.append(watch)
            elif watch.mode == "text_appear":
                if any(p in self._last_ocr_lower for p in watch.match_phrases):
                    triggered.append(watch)
            elif watch.mode == "text_disappear":
                present = any(p in self._last_ocr_lower for p in watch.match_phrases)
                if present:
                    self._saw_text_once.add(watch.watch_id)
                elif watch.watch_id in self._saw_text_once:
                    triggered.append(watch)

        for watch in triggered:
            with self._lock:
                self._watches.pop(watch.watch_id, None)
                self._saw_text_once.discard(watch.watch_id)
            self._notify_triggered(watch)
        return triggered

    def _notify_triggered(self, watch: ScreenWatchSpec) -> None:
        log_diag(f"screen_watch_triggered: id={watch.watch_id} desc={watch.description!r}")
        summary = f"Screen Watch triggered: {watch.description}"
        if watch.blocked_destructive_followup:
            summary += f" (did not auto-run destructive action: '{watch.blocked_destructive_followup}')"
        self._daemon._emit(ev.StatusUpdateEvent(phase="watch_triggered", detail=summary))
        self._daemon._emit(
            ev.QaAnswerEvent(
                query=watch.description,
                answer=summary,
                source="vision",
                speaking_tts=bool(self._daemon.config.audio.talkback_enabled),
            )
        )
        self._daemon._emit(
            ev.ActionResultEvent(
                action_id=watch.watch_id,
                status="ok",
                message=summary,
                tier=ExecutionTier.TIER0,
                latency_ms=0.0,
                model_calls=0,
            )
        )
        if watch.follow_up_command and not self._daemon.dry_run:
            with contextlib.suppress(Exception):
                self._daemon.on_utterance(watch.follow_up_command, TriggerSource.CLI)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            with self._lock:
                has_work = bool(self._watches)
            if not has_work:
                return
            with contextlib.suppress(Exception):
                self.poll_once()
            self._stop_evt.wait(timeout=self._poll_interval_s)


def get_screen_watcher(daemon: HeadlessDaemon) -> ScreenWatcherManager:
    """Lazily attach and return the daemon's ``ScreenWatcherManager``."""
    mgr = getattr(daemon, "_screen_watcher", None)
    if not isinstance(mgr, ScreenWatcherManager):
        mgr = ScreenWatcherManager(daemon)
        daemon._screen_watcher = mgr  # type: ignore[attr-defined]
    return mgr


def try_handle_screen_watch_command(
    daemon: HeadlessDaemon, text: str, *, stt_ms: float = 0.0
) -> DispatchOutcome | None:
    """Intercept screen-watch create/list/cancel utterances in < 1 ms at $0 LLM cost."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    mgr = get_screen_watcher(daemon)

    if _STOP_WATCH_RE.match(cleaned):
        removed = mgr.clear_all()
        msg = f"Stopped {removed} screen watch(es)" if removed else "No active screen watches"
        if daemon.fsm.state == DaemonState.ARMED:
            daemon._emit(daemon.fsm.complete("watch_cleared"))
        daemon._emit(ev.ActionResultEvent(action_id=f"watch-{uuid4().hex[:8]}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="screen_watch", message=msg, total_ms=max(0.0, stt_ms))

    if _LIST_WATCH_RE.match(cleaned):
        active = mgr.list_watches()
        msg = "; ".join(w.description for w in active) if active else "No active screen watches"
        if daemon.fsm.state == DaemonState.ARMED:
            daemon._emit(daemon.fsm.complete("watch_listed"))
        daemon._emit(ev.ActionResultEvent(action_id=f"watch-{uuid4().hex[:8]}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="screen_watch", message=msg, total_ms=max(0.0, stt_ms))

    spec = parse_screen_watch_intent(cleaned)
    if spec is None:
        return None
    mgr.add_watch(spec)
    note = f" (notify-only: destructive '{spec.blocked_destructive_followup}' blocked)" if spec.blocked_destructive_followup else ""
    msg = f"Watching screen ($0 local): {spec.description}{note}"
    if daemon.fsm.state == DaemonState.ARMED:
        daemon._emit(daemon.fsm.complete("watch_registered"))
    daemon._emit(ev.ActionResultEvent(action_id=spec.watch_id, status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms), model_calls=0))
    return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="screen_watch", message=msg, total_ms=max(0.0, stt_ms))


__all__ = [
    "ScreenWatchSpec",
    "ScreenWatcherManager",
    "compute_frame_luma_sig",
    "get_screen_watcher",
    "parse_screen_watch_intent",
    "try_handle_screen_watch_command",
]
