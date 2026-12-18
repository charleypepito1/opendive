"""Event-driven keyframe watcher for OpenDive v3.6 visual memory."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image

from opendive_os.game_battery_guard import GameAndBatteryGuard

SETTLE_DEBOUNCE_MS, SECOND_BEAT_MS, MIN_CAPTURE_INTERVAL_MS = 220, 850, 500
TYPING_CADENCE_VETO_MS, SECOND_BEAT_MAD_THRESHOLD = 350, 12.0

NAV_KEYS: frozenset[str] = frozenset({
    "esc", "escape", "enter", "return", "tab", "f11", "pageup", "pagedown", "mediaplaypause",
})
MODIFIER_NAV_CHORDS: frozenset[tuple[str, str]] = frozenset({
    ("cmd", "tab"), ("alt", "tab"), ("cmd", "l"), ("ctrl", "l"), ("cmd", "t"),
    ("ctrl", "t"), ("cmd", "w"), ("ctrl", "w"), ("cmd", "k"), ("ctrl", "k"),
})
SECOND_BEAT_TRIGGERS: frozenset[str] = frozenset({"app_switch", "browser_nav", "key_enter"})
_MOD_ALIASES: dict[str, str] = {
    "cmd": "cmd", "command": "cmd", "meta": "cmd", "super": "cmd", "win": "cmd",
    "ctrl": "ctrl", "control": "ctrl", "alt": "alt", "option": "alt",
}
_NAV_TRIGGER_MAP: dict[str, str] = {"enter": "key_enter", "return": "key_enter", "esc": "key_esc", "escape": "key_esc", "tab": "key_tab"}


class KeyframeRingProtocol(Protocol):
    def push(
        self, image: Image.Image, *, trigger_event: str, app_id: str = "", window_id: str = "",
        window_title: str = "", etld_plus_1: str = "",
        logical_bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        timestamp: float | None = None, force: bool = False,
    ) -> Any: ...

    def purge_blindfold(self) -> int: ...


@dataclass(frozen=True)
class CaptureSample:
    image: Image.Image
    app_id: str = ""
    window_id: str = ""
    window_title: str = ""
    etld_plus_1: str = ""
    url: str = ""
    logical_bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def _field(obj: dict[str, Any] | Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _default_schedule(delay_s: float, fn: Callable[[], None]) -> threading.Timer:
    t = threading.Timer(delay_s, fn)
    t.daemon = True
    t.start()
    return t


def _default_cancel(handle: Any) -> None:
    if handle is not None and hasattr(handle, "cancel"):
        handle.cancel()


class FocusRoleTracker:
    """Cached focus-role and browser-privacy tracker (zero Chromium AX wake)."""

    def __init__(self, focus_role_fn: Callable[[], bool] | None = None) -> None:
        self._lock = threading.Lock()
        self._focus_role_fn = focus_role_fn
        self.is_text_input_focused = self.has_password_field = self.is_incognito = False
        self.active_etld = ""

    def update_from_browser(self, payload: dict[str, Any] | Any) -> None:
        with self._lock:
            self.is_text_input_focused = bool(_field(payload, "active_element_editable", False))
            self.has_password_field = bool(_field(payload, "has_password_field", False))
            self.is_incognito = bool(_field(payload, "is_incognito", False))
            if (etld := _field(payload, "etld_plus_1", None)) is not None:
                self.active_etld = str(etld)

    def refresh_native_focus(self) -> bool:
        if self._focus_role_fn is None:
            return self.is_text_input_focused
        try:
            focused = bool(self._focus_role_fn())
        except Exception:
            return self.is_text_input_focused
        with self._lock:
            self.is_text_input_focused = focused
        return focused


class KeyframeWatcher:
    """Event-driven two-beat settle capture scheduler with zero-keylogging veto."""

    def __init__(
        self, ring: KeyframeRingProtocol, capture_fn: Callable[[], CaptureSample | None], *,
        guard: GameAndBatteryGuard | None = None,
        blindfold_fn: Callable[[str, str, str, bool, bool], bool] | None = None,
        redactor_fn: Callable[[Image.Image], Image.Image | None] | None = None,
        focus_role_fn: Callable[[], bool] | None = None,
        status_cb: Callable[[str, str], None] | None = None,
        settle_ms: int = SETTLE_DEBOUNCE_MS, second_beat_ms: int = SECOND_BEAT_MS,
        min_capture_interval_ms: int = MIN_CAPTURE_INTERVAL_MS,
        typing_cadence_veto_ms: int = TYPING_CADENCE_VETO_MS,
        clock_fn: Callable[[], float] = time.monotonic,
        schedule_fn: Callable[[float, Callable[[], None]], Any] | None = None,
        cancel_fn: Callable[[Any], None] | None = None, enabled: bool = True,
    ) -> None:
        self._ring, self._capture_fn, self.guard = ring, capture_fn, guard
        self._blindfold_fn, self._redactor_fn, self._status_cb = blindfold_fn, redactor_fn, status_cb
        self.focus_tracker = FocusRoleTracker(focus_role_fn=focus_role_fn)
        self.settle_ms, self.second_beat_ms = int(settle_ms), int(second_beat_ms)
        self.min_capture_interval_ms, self.typing_cadence_veto_ms = int(min_capture_interval_ms), int(typing_cadence_veto_ms)
        self._clock_fn, self.enabled = clock_fn, bool(enabled)
        self._schedule_fn = schedule_fn if schedule_fn is not None else _default_schedule
        self._cancel_fn = cancel_fn if cancel_fn is not None else _default_cancel
        self._lock = threading.RLock()
        self._beat1_handle: Any = None
        self._beat2_handle: Any = None
        self._pending_trigger, self._generation = "", 0
        self._last_bare_key_ts, self._last_trigger_ts, self._last_capture_ts = -1e9, 0.0, 0.0
        self._has_captured = False

    @property
    def has_pending_debounce(self) -> bool:
        with self._lock:
            return self._beat1_handle is not None or self._beat2_handle is not None

    @property
    def last_trigger_ts(self) -> float:
        return self._last_trigger_ts

    @property
    def last_capture_ts(self) -> float:
        return self._last_capture_ts

    def _emit_status(self, status: str, detail: str = "") -> None:
        if self._status_cb is not None:
            self._status_cb(status, detail)

    def _cancel_timers_locked(self) -> None:
        for attr in ("_beat1_handle", "_beat2_handle"):
            if (handle := getattr(self, attr)) is not None:
                self._cancel_fn(handle)
                setattr(self, attr, None)
        self._pending_trigger = ""

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            self._cancel_timers_locked()

    def _purge_blindfold(self, detail: str) -> None:
        self.stop()
        self._ring.purge_blindfold()
        self._emit_status("blindfold_purged", detail)

    def _schedule_beat1(self, trigger: str) -> None:
        with self._lock:
            self._cancel_timers_locked()
            self._generation += 1
            gen = self._generation
            self._last_trigger_ts, self._pending_trigger = self._clock_fn(), trigger
            self._beat1_handle = self._schedule_fn(max(0.0, self.settle_ms / 1000.0), lambda: self._on_beat_fire(gen, trigger, False))

    def _on_beat_fire(self, gen: int, trigger: str, is_second_beat: bool) -> None:
        with self._lock:
            if gen != self._generation or not self.enabled:
                return
            if is_second_beat:
                self._beat2_handle = None
            else:
                self._beat1_handle, self._pending_trigger = None, ""
        self._execute_capture(trigger, is_second_beat=is_second_beat, generation=gen)

    def on_key_event(
        self, key_name: str, *, modifiers: frozenset[str] = frozenset(), injected: bool = False
    ) -> bool:
        """Zero-keylogging O(1) key filter: NEVER stores, logs, or transmits key identity."""
        if injected or not self.enabled:
            return False
        norm_key = key_name.strip().lower()
        norm_mods = {_MOD_ALIASES[m.strip().lower()] for m in modifiers if m.strip().lower() in _MOD_ALIASES}
        if norm_mods:
            if any((m, norm_key) in MODIFIER_NAV_CHORDS for m in norm_mods):
                self._schedule_beat1("key_chord")
                return True
            return False

        now = self._clock_fn()
        dt_ms = (now - self._last_bare_key_ts) * 1000.0
        self._last_bare_key_ts = now

        if norm_key == "f":
            if self.focus_tracker.is_text_input_focused or dt_ms < self.typing_cadence_veto_ms:
                with self._lock:
                    if self._pending_trigger == "key_f":
                        self.stop()
                return False
            self._schedule_beat1("key_f")
            return True

        if norm_key in NAV_KEYS:
            if norm_key in ("tab", "enter", "return") and dt_ms < self.typing_cadence_veto_ms:
                return False
            if norm_key in ("tab", "esc", "escape"):
                self.focus_tracker.refresh_native_focus()
            self._schedule_beat1(_NAV_TRIGGER_MAP.get(norm_key, "key_nav"))
            return True

        with self._lock:
            if self._pending_trigger == "key_f" and dt_ms < self.typing_cadence_veto_ms:
                self.stop()
        return False

    def on_mouse_up(self, *, injected: bool = False) -> bool:
        if injected or not self.enabled:
            return False
        self.focus_tracker.refresh_native_focus()
        self._schedule_beat1("mouse_up")
        return True

    def on_app_switch(self, app_id: str, window_id: str = "", window_title: str = "") -> bool:
        if not self.enabled:
            return False
        self.focus_tracker.refresh_native_focus()
        if (
            self._blindfold_fn is not None and self._redactor_fn is None
            and self._blindfold_fn(app_id, window_title, "", self.focus_tracker.is_incognito, self.focus_tracker.has_password_field)
        ):
            self._purge_blindfold(f"app_switch:{app_id}")
            return False
        self._schedule_beat1("app_switch")
        return True

    def on_browser_state_trigger(self, payload: dict[str, Any] | Any) -> bool:
        if not self.enabled:
            return False
        reason = str(_field(payload, "reason", "") or "")
        url, title = str(_field(payload, "url", "") or ""), str(_field(payload, "title", "") or "")
        is_incog, has_pw = bool(_field(payload, "is_incognito", False)), bool(_field(payload, "has_password_field", False))
        self.focus_tracker.update_from_browser(payload)
        sensitive = is_incog or has_pw or (
            self._blindfold_fn is not None and bool(self._blindfold_fn("browser", title, url, is_incog, has_pw))
        )
        if sensitive and self._redactor_fn is None:
            self._purge_blindfold("browser_blindfold")
            return False
        if reason == "focus_change":
            return False
        self._schedule_beat1("browser_nav")
        return True

    def _arm_second_beat(self, trigger: str, entry: Any, generation: int | None) -> None:
        mad = float(getattr(entry, "global_mad", 0.0)) if entry is not None else 0.0
        if trigger not in SECOND_BEAT_TRIGGERS and mad < SECOND_BEAT_MAD_THRESHOLD:
            return
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if self._beat2_handle is not None:
                self._cancel_fn(self._beat2_handle)
            gen2 = self._generation
            delay2_s = max(0.0, (self.second_beat_ms - self.settle_ms) / 1000.0)
            self._beat2_handle = self._schedule_fn(delay2_s, lambda: self._on_beat_fire(gen2, f"{trigger}:beat2", True))

    def _apply_blindfold_or_redact(self, sample: CaptureSample) -> Image.Image | None:
        is_incog, has_pw = self.focus_tracker.is_incognito, self.focus_tracker.has_password_field
        blocked = is_incog or has_pw or (
            self._blindfold_fn is not None and bool(self._blindfold_fn(sample.app_id, sample.window_title, sample.url, is_incog, has_pw))
        )
        if not blocked:
            return sample.image
        if self._redactor_fn is None:
            self._purge_blindfold("capture_blindfold")
            return None
        try:
            redacted = self._redactor_fn(sample.image)
        except Exception:
            redacted = None
        if redacted is None:
            self._purge_blindfold("redactor_failed")
            return None
        return redacted

    def _execute_capture(
        self, trigger: str, *, is_second_beat: bool = False, generation: int | None = None
    ) -> bool:
        if not self.enabled:
            return False
        if self.guard is not None and (verdict := self.guard.should_pause()).paused:
            self._emit_status(verdict.reason, verdict.detail)
            return False
        now = self._clock_fn()
        if self._has_captured and (now - self._last_capture_ts) * 1000.0 < self.min_capture_interval_ms:
            return False
        if (sample := self._capture_fn()) is None or (img := self._apply_blindfold_or_redact(sample)) is None:
            return False
        entry = self._ring.push(
            img, trigger_event=trigger, app_id=sample.app_id, window_id=sample.window_id,
            window_title=sample.window_title, etld_plus_1=sample.etld_plus_1 or self.focus_tracker.active_etld,
            logical_bounds=sample.logical_bounds, timestamp=now, force=False,
        )
        self._last_capture_ts, self._has_captured = now, True
        if not is_second_beat:
            self._arm_second_beat(trigger, entry, generation)
        return True
