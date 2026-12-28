"""Isolated unit tests for Beat Benson Tier 2: Local Cron Scheduler and Sandboxed Mini Apps."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pytest

from opendive_daemon.cli import main as cli_main
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.mini_apps import build_builtin_mini_app, sanitize_mini_app_html
from opendive_daemon.scheduler import (
    ScheduleStore,
    WorkflowScheduler,
    parse_schedule_intent,
)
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
from opendive_protocol.events import TriggerSource


class _SchedStubAdapter:
    def __init__(self, app_name: str = "Finder") -> None:
        self.app_name = app_name
        self.opened: list[str] = []

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]:
        return "darwin"

    def detect_session_type(self) -> str:
        return "aqua"

    def list_installed_apps(self) -> list[AppEntry]:
        return [AppEntry(name="Calendar", path="/System/Applications/Calendar.app", aliases=())]

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        self.opened.append(app_name_or_path)
        return AdapterResult(ok=True, code="ok", message=f"Opened {app_name_or_path}")

    def focus_app(self, app_name: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=app_name)

    def open_url(self, url: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=url)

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
        return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name=self.app_name, window_title="Workspace")

    def inject_text(self, text: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=text)


def test_scheduler_parse_persist_fire_and_blocks_red_and_blindfold(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    store_path = tmp_path / "schedules.json"
    store = ScheduleStore(store_path)

    # Destructive commands are hard-blocked at registration.
    bad_task, bad_err = parse_schedule_intent("every day at 9am delete all files", now_epoch=now[0])
    assert bad_task is None
    assert bad_err is not None and "unattended_red_blocked" in bad_err

    shell_task, shell_err = parse_schedule_intent("in 1 minute run rm -rf /", now_epoch=now[0])
    assert shell_task is None
    assert shell_err == "blocked_shell_pattern"

    # Safe one-shot reminder persists cleanly and reloads.
    rem_task, err = parse_schedule_intent("in 10 minutes remind me to stretch", now_epoch=now[0])
    assert err is None and rem_task is not None
    store.add(rem_task)
    assert store_path.is_file()
    reloaded = ScheduleStore(store_path)
    assert len(reloaded.list_all()) == 1

    # Safe command schedule honors Blindfold at fire time.
    cmd_task, err2 = parse_schedule_intent("in 1 minute open Calendar", now_epoch=now[0])
    assert err2 is None and cmd_task is not None
    reloaded.add(cmd_task)

    events: list[Any] = []
    adapter = _SchedStubAdapter(app_name="1Password")
    daemon = HeadlessDaemon(
        config=OpenDiveConfig(),
        adapter=adapter,
        apps=adapter.list_installed_apps(),
        on_event=events.append,
        dry_run=False,
    )
    sched = WorkflowScheduler(daemon, store=reloaded, clock=lambda: now[0], tick_s=0.05)

    # Advance 2 minutes: Calendar command is due, but skipped because 1Password is active (Blindfold).
    now[0] += 120.0
    fired = sched.tick_once()
    assert len(fired) == 1
    assert adapter.opened == []

    # Advance past 10 minutes: reminder fires cleanly and emits QaAnswerEvent + ActionResultEvent.
    now[0] += 600.0
    fired2 = sched.tick_once()
    assert len(fired2) == 1
    assert any(isinstance(e, ev.QaAnswerEvent) and "stretch" in e.answer for e in events)
    sched.stop()


def test_scheduler_voice_and_cli_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path))
    events: list[Any] = []
    daemon = HeadlessDaemon(config=OpenDiveConfig(), on_event=events.append, dry_run=True)

    rejected = daemon.on_utterance("every day at 9am delete all files", TriggerSource.TYPED)
    assert rejected.status == "rejected"
    assert "safety" in rejected.message.lower()

    ok = daemon.on_utterance("in 5 minutes remind me to stand up", TriggerSource.TYPED)
    assert ok.status == "executed"
    assert ok.tier == "scheduler"

    # CLI operates strictly on isolated OPENDIVE_CACHE_DIR.
    assert cli_main(["schedules", "list"]) == 0
    assert cli_main(["schedules", "add", "every 30 minutes remind me to drink water"]) == 0
    assert cli_main(["schedules", "add", "every day at 8am delete everything"]) == 1
    assert cli_main(["schedules", "clear"]) == 0
    if (sched := getattr(daemon, "_workflow_scheduler", None)) is not None:
        sched.stop()


def test_sandboxed_mini_apps_emit_and_reject_unsafe_html() -> None:
    events: list[Any] = []
    daemon = HeadlessDaemon(config=OpenDiveConfig(), on_event=events.append, dry_run=True)

    for phrase, expected_title in (
        ("make me a pomodoro timer", "Pomodoro Timer"),
        ("make me a tip calculator", "Tip Calculator"),
        ("build a unit converter mini app", "Unit Converter"),
        ("create a countdown timer widget", "Countdown Timer"),
        ("make a quick scratchpad mini app", "Scratchpad"),
        ("make a json formatter mini app", "JSON Formatter"),
    ):
        events.clear()
        out = daemon.on_utterance(phrase, TriggerSource.TYPED)
        assert out.status == "executed"
        assert out.tier == "mini_app"
        mini_events = [e for e in events if isinstance(e, ev.MiniAppEvent)]
        assert len(mini_events) == 1
        assert mini_events[0].title == expected_title
        assert "connect-src 'none'" in mini_events[0].html
        assert sanitize_mini_app_html(mini_events[0].html) == mini_events[0].html

    assert build_builtin_mini_app("open chrome") is None

    for unsafe in (
        "<script src='https://evil.test/x.js'></script>",
        "<script>fetch('https://evil.test')</script>",
        "<script>window.__TAURI__.core.invoke('x')</script>",
        "<iframe src='about:blank'></iframe>",
        "<script>document.cookie = 'a=1'</script>",
    ):
        with pytest.raises(ValueError):
            sanitize_mini_app_html(unsafe)
