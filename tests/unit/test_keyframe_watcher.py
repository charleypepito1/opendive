"""Unit tests for GameAndBatteryGuard and KeyframeWatcher (OpenDive v3.6 Sprint 1)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.keyframe_watcher import (
    SECOND_BEAT_MS,
    SETTLE_DEBOUNCE_MS,
    CaptureSample,
    KeyframeWatcher,
)
from opendive_os.game_battery_guard import (
    QUNS_BUSY,
    QUNS_RUNNING_D3D_FULL_SCREEN,
    GameAndBatteryGuard,
    MacForegroundSnapshot,
    WinForegroundSnapshot,
)


class _VirtualClock:
    def __init__(self, start: float = 10.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _VirtualScheduler:
    def __init__(self, clock: _VirtualClock) -> None:
        self.clock, self._tasks = clock, []  # type: ignore[var-annotated]

    def schedule(self, delay_s: float, fn: Callable[[], None]) -> dict[str, Any]:
        task = {"due": self.clock.now + delay_s, "fn": fn, "cancelled": False, "fired": False}
        self._tasks.append(task)
        return task

    def cancel(self, handle: Any) -> None:
        if isinstance(handle, dict):
            handle["cancelled"] = True

    def advance_ms(self, ms: float) -> int:
        target, fired = self.clock.now + ms / 1000.0, 0
        while ready := [t for t in self._tasks if not t["cancelled"] and not t["fired"] and t["due"] <= target + 1e-9]:
            nxt = min(ready, key=lambda t: t["due"])
            self.clock.now, nxt["fired"], fired = max(self.clock.now, nxt["due"]), True, fired + 1
            nxt["fn"]()
        self.clock.now = max(self.clock.now, target)
        return fired


@dataclass
class _FakeEntry:
    trigger_event: str
    app_id: str
    etld_plus_1: str
    timestamp: float
    image: Image.Image
    global_mad: float = 4.0


class _FakeRing:
    def __init__(self, next_mad: float = 4.0) -> None:
        self.entries: list[_FakeEntry] = []
        self.purge_count, self.next_mad = 0, next_mad

    def push(
        self, image: Image.Image, *, trigger_event: str, app_id: str = "", window_id: str = "",
        window_title: str = "", etld_plus_1: str = "",
        logical_bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        timestamp: float | None = None, force: bool = False,
    ) -> _FakeEntry:
        entry = _FakeEntry(trigger_event, app_id, etld_plus_1, timestamp or 0.0, image, self.next_mad)
        self.entries.append(entry)
        return entry

    def purge_blindfold(self) -> int:
        n, self.purge_count = len(self.entries), self.purge_count + 1
        self.entries.clear()
        return n


def _sample(app_id: str = "com.google.Chrome", title: str = "YouTube", url: str = "https://youtube.com/watch?v=1") -> CaptureSample:
    return CaptureSample(Image.new("RGB", (32, 32), (20, 40, 60)), app_id, "w1", title, "", url)


def _make_watcher(
    *, ring: _FakeRing | None = None, guard: GameAndBatteryGuard | None = None,
    blindfold_fn: Callable[[str, str, str, bool, bool], bool] | None = None,
    redactor_fn: Callable[[Image.Image], Image.Image | None] | None = None,
    focus_role_fn: Callable[[], bool] | None = None,
) -> tuple[KeyframeWatcher, _FakeRing, _VirtualClock, _VirtualScheduler, list[tuple[str, str]]]:
    clock = _VirtualClock(10.0)
    sched, r, statuses = _VirtualScheduler(clock), ring or _FakeRing(), []
    w = KeyframeWatcher(
        r, _sample, guard=guard, blindfold_fn=blindfold_fn, redactor_fn=redactor_fn,
        focus_role_fn=focus_role_fn, status_cb=lambda s, d: statuses.append((s, d)),
        clock_fn=clock, schedule_fn=sched.schedule, cancel_fn=sched.cancel,
    )
    return w, r, clock, sched, statuses


def test_win11_quns3_chrome_fullscreen_youtube_stays_active() -> None:
    snap = WinForegroundSnapshot(1, "C:\\Program Files\\Google\\Chrome\\chrome.exe", (0, 0, 1920, 1080), (0, 0, 1920, 1080))
    assert GameAndBatteryGuard(win_quns_fn=lambda: QUNS_RUNNING_D3D_FULL_SCREEN, win_fg_fn=lambda: snap).should_pause(platform_override="win32").paused is False


def test_win11_quns3_eldenring_pauses() -> None:
    snap = WinForegroundSnapshot(2, "eldenring.exe", (0, 0, 2560, 1440), (0, 0, 2560, 1440))
    v = GameAndBatteryGuard(win_quns_fn=lambda: QUNS_RUNNING_D3D_FULL_SCREEN, win_fg_fn=lambda: snap).should_pause(platform_override="win32")
    assert v.paused and v.reason == "paused_game" and "eldenring.exe" in v.detail


def test_win11_borderless_non_maximized_game_pauses() -> None:
    snap = WinForegroundSnapshot(3, "cyberpunk2077.exe", (0, 0, 1920, 1080), (0, 0, 1920, 1080), is_maximized=False)
    v = GameAndBatteryGuard(win_quns_fn=lambda: QUNS_BUSY, win_fg_fn=lambda: snap).should_pause(platform_override="win32")
    assert v.paused and v.reason == "paused_game" and "borderless" in v.detail


def test_win11_maximized_app_and_allowlisted_browser_do_not_pause() -> None:
    s1 = WinForegroundSnapshot(4, "notepad.exe", (0, 0, 1920, 1080), (0, 0, 1920, 1080), is_maximized=True)
    s2 = WinForegroundSnapshot(5, "firefox.exe", (0, 0, 1920, 1080), (0, 0, 1920, 1080), is_maximized=False)
    assert not GameAndBatteryGuard(win_quns_fn=lambda: QUNS_BUSY, win_fg_fn=lambda: s1).should_pause(platform_override="win32").paused
    assert not GameAndBatteryGuard(win_quns_fn=lambda: QUNS_BUSY, win_fg_fn=lambda: s2).should_pause(platform_override="win32").paused


def test_macos_game_category_pauses_and_caches_info_plist() -> None:
    calls = 0

    def fake_plist(_path: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"LSApplicationCategoryType": "public.app-category.games.action"}

    fg = MacForegroundSnapshot("com.larian.bg3", "/Applications/BG3.app", is_fullscreen=True)
    guard = GameAndBatteryGuard(mac_fg_fn=lambda: fg, mac_plist_fn=fake_plist, mac_power_fn=lambda: ("AC Power", 100))
    v1, v2 = guard.should_pause(platform_override="darwin"), guard.should_pause(platform_override="darwin")
    assert v1.paused and v1.reason == "paused_game" and v2.paused and calls == 1


def test_macos_game_mode_keys_pause_fullscreen_only() -> None:
    fs = MacForegroundSnapshot("com.studio.game", "/Apps/G.app", True, {"LSSupportsGameMode": True})
    win = MacForegroundSnapshot("com.studio.game", "/Apps/G.app", False, {"GCSupportsGameMode": True})
    assert GameAndBatteryGuard(mac_fg_fn=lambda: fs, mac_power_fn=lambda: ("AC Power", 90)).should_pause(platform_override="darwin").paused is True
    assert GameAndBatteryGuard(mac_fg_fn=lambda: win, mac_power_fn=lambda: ("AC Power", 90)).should_pause(platform_override="darwin").paused is False


@pytest.mark.parametrize("bundle_id", ["io.mpv", "com.colliderli.iina", "org.videolan.vlc"])
def test_macos_video_players_never_paused(bundle_id: str) -> None:
    fg = MacForegroundSnapshot(bundle_id, f"/Apps/{bundle_id}.app", True, {"LSApplicationCategoryType": "public.app-category.games"})
    assert GameAndBatteryGuard(mac_fg_fn=lambda: fg, mac_power_fn=lambda: ("AC Power", 80)).should_pause(platform_override="darwin").paused is False


def test_macos_low_battery_pauses_and_respects_60s_ttl() -> None:
    clock, reads, state = _VirtualClock(100.0), 0, [("Battery Power", 15)]

    def power_fn() -> tuple[str, int]:
        nonlocal reads
        reads += 1
        return state[0]

    guard = GameAndBatteryGuard(clock_fn=clock, mac_fg_fn=lambda: None, mac_power_fn=power_fn)
    v1 = guard.should_pause(platform_override="darwin")
    assert v1.paused and v1.reason == "paused_battery" and reads == 1
    clock.now += 30.0
    state[0] = ("AC Power", 80)
    assert guard.should_pause(platform_override="darwin").paused is True and reads == 1
    clock.now += 31.0
    assert guard.should_pause(platform_override="darwin").paused is False and reads == 2


def test_macos_ac_power_low_battery_stays_active() -> None:
    assert GameAndBatteryGuard(mac_fg_fn=lambda: None, mac_power_fn=lambda: ("AC Power", 15)).should_pause(platform_override="darwin").paused is False


def test_test_mode_short_circuits_live_os_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    guard = GameAndBatteryGuard()
    assert not guard.should_pause(platform_override="win32").paused and not guard.should_pause(platform_override="darwin").paused


def test_rapid_ffmpeg_typing_zero_captures_and_zero_key_storage() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    for ch in "ffmpeg":
        watcher.on_key_event(ch)
        sched.advance_ms(60)
    sched.advance_ms(1000)
    assert len(ring.entries) == 0 and all(tok not in repr(watcher.__dict__) for tok in ("ffmpeg", "'m'", "'p'", "'e'", "'g'"))


def test_isolated_bare_f_captures_after_220ms_when_not_in_text_field() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    assert watcher.on_key_event("f") is True and watcher.has_pending_debounce is True
    sched.advance_ms(SETTLE_DEBOUNCE_MS - 10)
    assert len(ring.entries) == 0
    sched.advance_ms(20)
    assert len(ring.entries) == 1 and ring.entries[0].trigger_event == "key_f"


def test_bare_f_suppressed_in_text_input_while_esc_and_enter_permitted() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher(focus_role_fn=lambda: True)
    watcher.focus_tracker.is_text_input_focused = True
    assert watcher.on_key_event("f") is False
    sched.advance_ms(500)
    assert len(ring.entries) == 0 and watcher.on_key_event("esc") is True
    sched.advance_ms(900)
    assert len(ring.entries) == 1 and ring.entries[0].trigger_event == "key_esc" and watcher.on_key_event("enter") is True
    sched.advance_ms(300)
    assert len(ring.entries) == 2 and ring.entries[1].trigger_event == "key_enter"


def test_typing_cadence_vetoes_rapid_tab_and_enter() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    watcher.on_key_event("a")
    sched.advance_ms(100)
    assert watcher.on_key_event("tab") is False
    sched.advance_ms(100)
    assert watcher.on_key_event("enter") is False
    sched.advance_ms(400)
    assert watcher.on_key_event("tab") is True
    sched.advance_ms(300)
    assert len(ring.entries) == 1 and ring.entries[0].trigger_event == "key_tab"


def test_modifier_nav_chords_pass_unconditionally() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    watcher.focus_tracker.is_text_input_focused = True
    watcher.on_key_event("x")
    sched.advance_ms(40)
    assert watcher.on_key_event("tab", modifiers=frozenset({"cmd"})) is True
    sched.advance_ms(250)
    assert len(ring.entries) == 1 and ring.entries[0].trigger_event == "key_chord"
    sched.advance_ms(600)
    assert watcher.on_key_event("l", modifiers=frozenset({"ctrl"})) is True
    sched.advance_ms(250)
    assert len(ring.entries) == 2


def test_injected_events_and_rapid_click_burst_coalescing() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    assert watcher.on_key_event("f", injected=True) is False and watcher.on_mouse_up(injected=True) is False
    for _ in range(5):
        watcher.on_mouse_up()
        sched.advance_ms(40)
    assert len(ring.entries) == 0
    sched.advance_ms(SETTLE_DEBOUNCE_MS)
    assert len(ring.entries) == 1 and ring.entries[0].trigger_event == "mouse_up"


def test_second_beat_fires_at_850ms_and_cancels_on_new_trigger() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    watcher.on_app_switch("com.apple.Safari", "w2", "Docs")
    sched.advance_ms(SETTLE_DEBOUNCE_MS + 10)
    assert len(ring.entries) == 1 and ring.entries[0].trigger_event == "app_switch"
    sched.advance_ms(SECOND_BEAT_MS - SETTLE_DEBOUNCE_MS + 10)
    assert len(ring.entries) == 2 and ring.entries[1].trigger_event == "app_switch:beat2"

    sched.advance_ms(600)
    watcher.on_browser_state_trigger({"reason": "nav_completed", "url": "https://example.com", "etld_plus_1": "example.com"})
    sched.advance_ms(SETTLE_DEBOUNCE_MS + 10)
    assert len(ring.entries) == 3 and watcher.has_pending_debounce is True
    sched.advance_ms(300)
    watcher.on_mouse_up()
    sched.advance_ms(SETTLE_DEBOUNCE_MS + 10)
    assert len(ring.entries) == 4 and ring.entries[3].trigger_event == "mouse_up"
    sched.advance_ms(1000)
    assert len(ring.entries) == 4


def test_min_capture_interval_500ms_caps_rate() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher()
    watcher.on_mouse_up()
    sched.advance_ms(330)
    watcher.on_mouse_up()
    sched.advance_ms(230)
    assert len(ring.entries) == 1
    sched.advance_ms(300)
    watcher.on_mouse_up()
    sched.advance_ms(230)
    assert len(ring.entries) == 2


def test_guard_pauses_watcher_and_emits_status() -> None:
    snap = WinForegroundSnapshot(9, "eldenring.exe", (0, 0, 1920, 1080), (0, 0, 1920, 1080))
    guard = GameAndBatteryGuard(win_quns_fn=lambda: QUNS_RUNNING_D3D_FULL_SCREEN, win_fg_fn=lambda: snap)
    orig = guard.should_pause
    guard.should_pause = lambda *, platform_override=None: orig(platform_override="win32")  # type: ignore[method-assign]
    watcher, ring, _clock, sched, statuses = _make_watcher(guard=guard)
    watcher.on_mouse_up()
    sched.advance_ms(300)
    assert len(ring.entries) == 0 and any(s == "paused_game" for s, _ in statuses)


def test_blindfold_incognito_password_and_app_switch_purge_immediately() -> None:
    watcher, ring, _clock, sched, statuses = _make_watcher(blindfold_fn=lambda app, *_: "1password" in app.lower())
    watcher.on_mouse_up()
    sched.advance_ms(250)
    assert len(ring.entries) == 1
    assert watcher.on_browser_state_trigger({"reason": "focus_change", "active_element_editable": True}) is False
    assert watcher.focus_tracker.is_text_input_focused is True and ring.purge_count == 0
    assert watcher.on_browser_state_trigger({"reason": "nav_completed", "is_incognito": True, "url": "https://secret.test"}) is False
    assert ring.purge_count == 1 and len(ring.entries) == 0 and statuses[-1][0] == "blindfold_purged"
    assert watcher.on_browser_state_trigger({"reason": "focus_change", "has_password_field": True, "is_incognito": False}) is False
    assert ring.purge_count == 2
    watcher.focus_tracker.update_from_browser({"is_incognito": False, "has_password_field": False})
    assert watcher.on_app_switch("com.1password.1password", "w9", "Vault") is False and ring.purge_count == 3


def test_byo_redactor_allows_redacted_capture_and_fails_closed_on_none() -> None:
    redacted_img = Image.new("RGB", (16, 16), (0, 0, 0))
    watcher, ring, _clock, sched, _statuses = _make_watcher(blindfold_fn=lambda *_: True, redactor_fn=lambda _img: redacted_img)
    watcher.on_mouse_up()
    sched.advance_ms(250)
    assert len(ring.entries) == 1 and ring.entries[0].image is redacted_img and ring.purge_count == 0
    watcher2, ring2, _clock2, sched2, statuses2 = _make_watcher(blindfold_fn=lambda *_: True, redactor_fn=lambda _img: None)
    watcher2.on_mouse_up()
    sched2.advance_ms(250)
    assert len(ring2.entries) == 0 and ring2.purge_count == 1 and statuses2[-1][0] == "blindfold_purged"


def test_stop_cancels_pending_timers_and_high_mad_arms_beat2() -> None:
    watcher, ring, _clock, sched, _ = _make_watcher(ring=_FakeRing(next_mad=18.5))
    watcher.on_mouse_up()
    assert watcher.has_pending_debounce is True
    watcher.stop()
    sched.advance_ms(1000)
    assert watcher.has_pending_debounce is False and len(ring.entries) == 0
    watcher.on_mouse_up()
    sched.advance_ms(SETTLE_DEBOUNCE_MS + 10)
    assert len(ring.entries) == 1 and watcher.has_pending_debounce is True
    sched.advance_ms(SECOND_BEAT_MS - SETTLE_DEBOUNCE_MS + 10)
    assert len(ring.entries) == 2 and ring.entries[1].trigger_event == "mouse_up:beat2"
