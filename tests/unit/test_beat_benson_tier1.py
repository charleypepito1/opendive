"""Isolated unit tests for Beat Benson Tier 1: Screen Watcher, Talk-Back, Speculative Speech, OpenRouter ZDR."""

from __future__ import annotations

from typing import Any, Literal

from PIL import Image

from opendive_audio.micro_acks import MicroAckPlayer
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.runtime_settings import RuntimeSettingsController
from opendive_daemon.screen_watcher import (
    ScreenWatcherManager,
    parse_screen_watch_intent,
)
from opendive_daemon.speculative_speech import (
    SpeculativeSpeechCoordinator,
    extract_speculative_prefix,
)
from opendive_daemon.talkback import TalkBackController, sanitize_for_speech
from opendive_mcp.openrouter_routing import apply_openrouter_routing
from opendive_os import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_protocol import events as ev
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, ExecutionTier, TriggerSource


class _StubAdapter:
    def __init__(self, app_name: str = "Brave", title: str = "Downloads") -> None:
        self.app_name = app_name
        self.title = title
        self.opened: list[str] = []

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]:
        return "darwin"

    def detect_session_type(self) -> str:
        return "aqua"

    def list_installed_apps(self) -> list[AppEntry]:
        return [
            AppEntry(name="Calendar", path="/System/Applications/Calendar.app", aliases=("ical",)),
            AppEntry(name="Spotify", path="/Applications/Spotify.app", aliases=()),
            AppEntry(name="1Password", path="/Applications/1Password.app", aliases=()),
        ]

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        self.opened.append(app_name_or_path)
        return AdapterResult(ok=True, code="ok", message=f"Opened {app_name_or_path}")

    def focus_app(self, app_name: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"Focused {app_name}")

    def open_url(self, url: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"Opened {url}")

    def media_control(self, command: MediaCommand) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=str(command))

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"{command}:{level}")

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"{command}:{target}")

    def clipboard_read(self) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message="")

    def clipboard_write(self, text: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=text)

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name=self.app_name, window_title=self.title)

    def inject_text(self, text: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=text)


class _SpyPlayer(MicroAckPlayer):
    def __init__(self) -> None:
        super().__init__(tts=None, mode="brief")
        self.spoken: list[str] = []
        self.stopped = 0

    def speak_text_async(self, text: str, *, blindfold_active: bool = False) -> None:
        if not blindfold_active:
            self.spoken.append(text)

    def stop(self) -> None:
        self.stopped += 1


def test_screen_watcher_triggers_on_ocr_and_blocks_blindfold_and_red() -> None:
    events: list[Any] = []
    adapter = _StubAdapter(app_name="1Password", title="Vault")
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=adapter, on_event=events.append, dry_run=True)

    # Destructive follow-up is downgraded to notify-only.
    spec = parse_screen_watch_intent("when this download finishes, delete all files")
    assert spec is not None
    assert spec.follow_up_command is None
    assert spec.blocked_destructive_followup == "delete all files"

    ocr_calls = 0
    img = Image.new("RGB", (128, 72), color=(20, 20, 20))

    def _ocr(_im: Image.Image) -> str:
        nonlocal ocr_calls
        ocr_calls += 1
        return "Installer download complete 100%"

    mgr = ScreenWatcherManager(daemon, poll_interval_s=0.05, capture_fn=lambda: img, ocr_fn=_ocr)
    mgr.add_watch(spec)

    # Blindfold active on 1Password -> ZERO captures/OCR, watch does not trigger.
    assert mgr.poll_once() == []
    assert ocr_calls == 0

    # Switch away from 1Password -> local OCR triggers watch at $0 LLM cost.
    adapter.app_name = "Brave"
    triggered = mgr.poll_once()
    assert len(triggered) == 1
    assert ocr_calls == 1
    assert any(isinstance(e, ev.QaAnswerEvent) and "did not auto-run destructive" in e.answer for e in events)
    mgr.stop()


def test_screen_watcher_voice_lifecycle() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=_StubAdapter(), on_event=events.append, dry_run=True)
    out = daemon.on_utterance("let me know when the build finishes", TriggerSource.TYPED)
    assert out.status == "executed"
    assert out.tier == "screen_watch"

    listed = daemon.on_utterance("list my watches", TriggerSource.TYPED)
    assert "build finishes" in listed.message

    stopped = daemon.on_utterance("stop watching", TriggerSource.TYPED)
    assert "Stopped 1" in stopped.message
    if (sw := getattr(daemon, "_screen_watcher", None)) is not None:
        sw.stop()


def test_talkback_controller_runtime_toggle_and_blindfold() -> None:
    spy = _SpyPlayer()
    tb = TalkBackController(spy, enabled=False)
    tb.handle_event(ev.QaAnswerEvent(query="q", answer="**Done** see https://example.com", source="vision"))
    assert spy.spoken == []

    tb.set_enabled(True)
    tb.handle_event(ev.QaAnswerEvent(query="q", answer="**Done** see https://example.com", source="vision"))
    assert spy.spoken == ["Done see a link"]

    # Blindfold mutes and stops immediately.
    tb.handle_event(ev.BlindfoldStatusEvent(active=True, app_name="1Password", window_title="Vault", matched_rule="1password", message="paused"))
    assert spy.stopped >= 1
    tb.handle_event(ev.ActionResultEvent(action_id="a1", status="ok", message="Opened Notes", tier=ExecutionTier.TIER0, latency_ms=1.0))
    assert len(spy.spoken) == 1

    # Runtime settings + voice toggle stay synced.
    out_events: list[Any] = []
    daemon = HeadlessDaemon(config=OpenDiveConfig(), on_event=out_events.append, dry_run=True)
    ctrl = RuntimeSettingsController(daemon, emit=out_events.append)
    snap = ctrl.apply_update(ev.UpdateRuntimeSettingsEvent(talkback_enabled=True))
    assert snap.talkback_enabled is True
    res = daemon.on_utterance("mute voice replies", TriggerSource.TYPED)
    assert res.status == "executed"
    assert daemon.config.audio.talkback_enabled is False
    assert sanitize_for_speech("`hello` **world**") == "hello world"


def test_speculative_speech_debounces_and_strips_prefix_safely() -> None:
    now = [10.0]
    adapter = _StubAdapter()
    events: list[Any] = []
    daemon = HeadlessDaemon(
        config=OpenDiveConfig(),
        adapter=adapter,
        apps=adapter.list_installed_apps(),
        on_event=events.append,
        dry_run=False,
    )
    daemon.fsm.arm(TriggerSource.VOICE, reason="test")
    coord = SpeculativeSpeechCoordinator(daemon, clock=lambda: now[0], min_stable_ms=220.0, async_launch=False)

    # First partial records candidate only (no misfire).
    assert coord.observe_partial("open Calendar and add") is False
    assert adapter.opened == []

    # Second partial before 220 ms still waits.
    now[0] += 0.1
    assert coord.observe_partial("open Calendar and add a") is False
    assert adapter.opened == []

    # Once stable >= 220 ms across >= 2 partials, launches once and strips prefix on final.
    now[0] += 0.2
    assert coord.observe_partial("open Calendar and add a meeting") is True
    assert adapter.opened == ["Calendar"]
    assert any(isinstance(e, ev.Tier0FlashEvent) and "mid-speech" in e.action_summary for e in events)
    assert coord.strip_executed_prefix("open Calendar and add a meeting at 3pm") == "add a meeting at 3pm"

    # Blindfolded app (1Password) is NEVER launched speculatively.
    assert extract_speculative_prefix("open 1Password and copy key", daemon.apps) is not None
    coord.reset()
    assert coord.observe_partial("open 1Password and copy") is False
    now[0] += 0.5
    assert coord.observe_partial("open 1Password and copy key") is False
    assert "1Password" not in adapter.opened
    assert daemon.fsm.state == DaemonState.ARMED


def test_openrouter_zero_retention_fast_lane_routing() -> None:
    payload: dict[str, Any] = {"model": "deepseek/deepseek-v4.1-flash", "messages": []}
    headers: dict[str, str] = {}
    apply_openrouter_routing(payload, headers, provider="openrouter", model="deepseek/deepseek-v4.1-flash", env={})
    assert payload["provider"]["data_collection"] == "deny"
    assert payload["provider"]["zdr"] is True
    assert payload["provider"]["order"] == ["Fireworks"]
    assert "HTTP-Referer" in headers and "X-Title" in headers

    # Non-OpenRouter providers are untouched.
    other_payload: dict[str, Any] = {"model": "gpt-5.4"}
    other_headers: dict[str, str] = {}
    apply_openrouter_routing(other_payload, other_headers, provider="openai", model="gpt-5.4", env={})
    assert "provider" not in other_payload
    assert other_headers == {}
