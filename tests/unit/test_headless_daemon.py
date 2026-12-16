"""Unit tests for HeadlessDaemon, AudioPipelineRunner, LatencyLogger, and CLI run --headless."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np

from opendive_audio.clap_detector import ClapEvent
from opendive_audio.speech_branch import UtteranceResult
from opendive_daemon.cli import main as cli_main
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.runner import AudioPipelineRunner, run_headless_loop
from opendive_daemon.telemetry import LatencyLogger
from opendive_os import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_protocol.actions import MacroDefinition, MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, TriggerSource


class _StubAdapter:
    def __init__(self, *, active_app: str = "Brave Browser", window_title: str = "Docs") -> None:
        self.active_app = active_app
        self.window_title = window_title
        self.calls: list[tuple[str, Any]] = []

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]:
        return "darwin"

    def detect_session_type(self) -> str:
        return "aqua"

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(
            app_name=self.active_app,
            window_title=self.window_title,
            os_name="darwin",
            session_type="aqua",
        )

    def list_installed_apps(self) -> list[AppEntry]:
        return [
            AppEntry(name="Cursor", aliases=("cursor",), path="/Applications/Cursor.app"),
            AppEntry(name="Obsidian", aliases=("obsidian",), path="/Applications/Obsidian.app"),
        ]

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        self.calls.append(("open_app", app_name_or_path))
        return AdapterResult(ok=True, code="ok", message=f"opened {app_name_or_path}")

    def focus_app(self, app_name: str) -> AdapterResult:
        self.calls.append(("focus_app", app_name))
        return AdapterResult(ok=True, code="ok", message=f"focused {app_name}")

    def open_url(self, url: str) -> AdapterResult:
        self.calls.append(("open_url", url))
        return AdapterResult(ok=True, code="ok", message=f"opened {url}")

    def media_control(self, command: MediaCommand) -> AdapterResult:
        self.calls.append(("media_control", command.value))
        return AdapterResult(ok=True, code="ok", message=f"media {command.value}")

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        self.calls.append(("volume_control", (command.value, level)))
        return AdapterResult(ok=True, code="ok", message=f"volume {command.value}")

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        self.calls.append(("window_manage", (command.value, target)))
        return AdapterResult(ok=True, code="ok", message=f"window {command.value}")

    def clipboard_read(self) -> AdapterResult:
        self.calls.append(("clipboard_read", None))
        return AdapterResult(ok=True, code="ok", message="clipboard", data={"text": "hi"})

    def clipboard_write(self, text: str) -> AdapterResult:
        self.calls.append(("clipboard_write", text))
        return AdapterResult(ok=True, code="ok", message="copied")

    def inject_text(self, text: str) -> AdapterResult:
        self.calls.append(("inject_text", text))
        return AdapterResult(ok=True, code="ok", message=f"typed {text}")


class _FakeKeytermTarget:
    def __init__(self) -> None:
        self.terms: list[str] = []
        self.reset_count = 0

    def set_keyterms(self, terms: Any) -> None:
        self.terms = list(terms)

    def reset(self) -> None:
        self.reset_count += 1


class _FakeClapDetector:
    def __init__(self, fire_on_frame: int) -> None:
        self._fire = fire_on_frame
        self._count = 0

    def process_frame(self, _frame: np.ndarray) -> ClapEvent | None:
        self._count += 1
        if self._count == self._fire:
            return ClapEvent(300.0, 100.0, 220.0, 305.0, 0.82, 0.55, 0)
        return None


class _FakeSpeechBranch:
    def __init__(self, emit_on_armed_frame: int, text: str) -> None:
        self._emit = emit_on_armed_frame
        self._armed_count = 0
        self._text = text

    def process_frame(self, _frame: np.ndarray, state: DaemonState) -> list[UtteranceResult]:
        if state != DaemonState.ARMED:
            return []
        self._armed_count += 1
        if self._armed_count == self._emit:
            return [UtteranceResult(self._text, TriggerSource.VOICE, 42.0, 0.91, 38.0)]
        return []


def test_headless_daemon_clap_tier0_keyterms_and_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "latency.jsonl"
    adapter = _StubAdapter()
    target = _FakeKeytermTarget()
    macros = MacrosFile(
        macros=[
            MacroDefinition(
                name="github",
                triggers=["open github"],
                kind="open_url",
                target="https://github.com",
            )
        ]
    )
    daemon = HeadlessDaemon(
        config=OpenDiveConfig(),
        macros=macros,
        adapter=adapter,
        speech_branch=target,
        latency_logger=LatencyLogger(log_path),
    )
    terms = daemon.refresh_keyterms()
    assert "Cursor" in terms
    assert "open github" in terms
    assert target.terms == terms

    arm_evt = daemon.on_double_clap()
    assert arm_evt is not None
    assert daemon.fsm.state == DaemonState.ARMED

    out = daemon.on_utterance("open Cursor", TriggerSource.VOICE, stt_ms=45.0)
    assert out.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE
    assert adapter.calls == [("open_app", "/Applications/Cursor.app")]

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert any(rec["stage"] == "armed_clap" for rec in lines)
    assert any(rec["stage"] == "executed" and rec["stt_ms"] == 45.0 for rec in lines)


def test_headless_daemon_red_destructive_gate_and_confirm() -> None:
    adapter = _StubAdapter()
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=adapter, dry_run=True)

    paused = daemon.on_utterance("delete all files in Documents", TriggerSource.VOICE)
    assert paused.status == "awaiting_confirm"
    assert paused.action_id is not None
    assert daemon.fsm.state == DaemonState.AWAITING_CONFIRM

    # New utterance while awaiting confirm must not bypass the Red gate
    blocked = daemon.on_utterance("mute", TriggerSource.VOICE)
    assert blocked.status == "awaiting_confirm"

    approved = daemon.confirm_red(paused.action_id, approved=True)
    assert approved.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE

    # Rejecting a Red confirmation aborts cleanly back to IDLE
    paused2 = daemon.on_utterance("send this email to everyone", TriggerSource.VOICE)
    assert paused2.action_id is not None
    rejected = daemon.confirm_red(paused2.action_id, approved=False)
    assert rejected.status == "rejected"
    assert daemon.fsm.state == DaemonState.IDLE


def test_headless_daemon_dictation_mode_and_stop_phrase() -> None:
    adapter = _StubAdapter()
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=adapter)

    daemon.start_dictating()
    assert daemon.fsm.state == DaemonState.DICTATING
    out = daemon.on_utterance("ship it today", TriggerSource.VOICE, stt_ms=30.0)
    assert out.status == "dictated"
    assert adapter.calls == [("inject_text", "ship it today")]

    stopped = daemon.on_utterance("stop dictating", TriggerSource.VOICE)
    assert stopped.status == "aborted"
    assert daemon.fsm.state == DaemonState.IDLE


def test_audio_pipeline_runner_wires_clap_to_arm_and_speech_to_tier0() -> None:
    adapter = _StubAdapter()
    daemon = HeadlessDaemon(config=OpenDiveConfig(), adapter=adapter)
    runner = AudioPipelineRunner(
        daemon,
        clap_detector=_FakeClapDetector(fire_on_frame=1),  # type: ignore[arg-type]
        speech_branch=_FakeSpeechBranch(emit_on_armed_frame=1, text="mute"),  # type: ignore[arg-type]
        enable_earcons=False,
    )
    try:
        zero = np.zeros(160, dtype=np.int16)
        runner.process_frame_pair(zero, zero)
        assert runner.frames_processed == 1
        assert adapter.calls == [("volume_control", ("mute", None))]
        assert daemon.fsm.state == DaemonState.IDLE
    finally:
        runner.stop()


def test_run_headless_loop_and_cli_no_audio_dry_run(tmp_path: Path) -> None:
    log_path = tmp_path / "run.jsonl"
    rc = run_headless_loop(
        latency_log=log_path,
        dry_run=True,
        no_audio=True,
        commands=["mute", "pause"],
        install_signal_handlers=False,
    )
    assert rc == 0
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) >= 2

    stop_evt = threading.Event()
    stop_evt.set()
    assert run_headless_loop(dry_run=True, no_audio=True, stop_event=stop_evt, install_signal_handlers=False) == 0

    # Verify CLI parser recognizes `run --headless --no-audio --dry-run`
    from opendive_daemon.cli import build_parser

    ns = build_parser().parse_args(["run", "--headless", "--no-audio", "--dry-run"])
    assert ns.command == "run"
    assert ns.headless is True
    assert ns.no_audio is True
    assert ns.dry_run is True
    assert callable(cli_main)
