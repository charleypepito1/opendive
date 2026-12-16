"""Unit tests for Tier-0 fast-path, Tier-1.5 parametric matcher, and `opendive exec` CLI."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import pytest

from opendive_daemon.cli import (
    EXIT_ESCALATE_SYSTEM1,
    EXIT_OK,
    execute_plan,
    run_exec,
)
from opendive_daemon.cli import main as cli_main
from opendive_os import (
    ActiveWindowInfo,
    AdapterResult,
    AppEntry,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_protocol.actions import (
    ActionKind,
    ActionPlan,
    MacroDefinition,
    MacrosFile,
    PlannedStep,
)
from opendive_protocol.config import load_macros
from opendive_protocol.events import ExecutionTier, RiskTier, TriggerSource
from opendive_router import match_fastpath, match_parametric, match_tier0

REPO_ROOT = Path(__file__).resolve().parents[2]
MACROS_EXAMPLE_PATH = REPO_ROOT / "macros.example.toml"


class FakeOSAdapter:
    """In-memory OSAdapter stub that records calls with zero host mutations."""

    os_name: Literal["darwin", "windows", "linux"] = "darwin"

    def __init__(self, apps: list[AppEntry] | None = None) -> None:
        self.apps: list[AppEntry] = apps or []
        self.calls: list[tuple[str, object]] = []

    def detect_session_type(self) -> str:
        return "aqua"

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(
            os_name=self.os_name,
            session_type="aqua",
            app_name="Terminal",
            window_title="zsh",
        )

    def list_installed_apps(self) -> list[AppEntry]:
        self.calls.append(("list_installed_apps", None))
        return list(self.apps)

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
        self.calls.append(("media_control", command))
        return AdapterResult(ok=True, code="ok", message=f"media {command.value}")

    def volume_control(self, command: VolumeCommand, level: int | None = None) -> AdapterResult:
        self.calls.append(("volume_control", (command, level)))
        return AdapterResult(ok=True, code="ok", message=f"volume {command.value} {level}")

    def window_manage(self, command: WindowCommand, target: str | None = None) -> AdapterResult:
        self.calls.append(("window_manage", (command, target)))
        return AdapterResult(ok=True, code="ok", message=f"window {command.value}")

    def clipboard_read(self) -> AdapterResult:
        self.calls.append(("clipboard_read", None))
        return AdapterResult(ok=True, code="ok", message="clipboard read", data={"text": "hello"})

    def clipboard_write(self, text: str) -> AdapterResult:
        self.calls.append(("clipboard_write", text))
        return AdapterResult(ok=True, code="ok", message="clipboard write")

    def inject_text(self, text: str) -> AdapterResult:
        self.calls.append(("inject_text", text))
        return AdapterResult(ok=True, code="ok", message=f"injected {len(text)} chars")


def test_open_twitter_under_5ms_via_macros_example() -> None:
    macros = load_macros(MACROS_EXAMPLE_PATH)
    t0 = time.perf_counter()
    plan = match_fastpath("open Twitter", macros=macros)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert plan is not None
    assert elapsed_ms < 5.0
    assert plan.tier == ExecutionTier.TIER0
    assert plan.risk == RiskTier.GREEN
    assert len(plan.steps) == 1
    assert plan.steps[0].kind == ActionKind.OPEN_URL
    assert plan.steps[0].target == "https://x.com"


def test_search_youtube_for_lofi_under_5ms() -> None:
    macros = load_macros(MACROS_EXAMPLE_PATH)
    t0 = time.perf_counter()
    plan = match_fastpath("search YouTube for lo-fi", macros=macros)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert plan is not None
    assert elapsed_ms < 5.0
    assert plan.tier == ExecutionTier.TIER1_5
    assert plan.risk == RiskTier.GREEN
    assert len(plan.steps) == 1
    step = plan.steps[0]
    assert step.kind == ActionKind.WEB_SEARCH
    assert step.target == "https://www.youtube.com/results?search_query=lo-fi"
    assert step.params["site"] == "youtube"
    assert step.params["query"] == "lo-fi"


@pytest.mark.parametrize(
    ("utterance", "expected_tier", "expected_kind", "expected_cmd", "expected_level"),
    [
        ("mute", ExecutionTier.TIER0, ActionKind.VOLUME_CONTROL, "mute", None),
        ("unmute", ExecutionTier.TIER0, ActionKind.VOLUME_CONTROL, "unmute", None),
        ("pause", ExecutionTier.TIER0, ActionKind.MEDIA_CONTROL, "pause", None),
        ("pause the music", ExecutionTier.TIER0, ActionKind.MEDIA_CONTROL, "pause", None),
        ("play", ExecutionTier.TIER0, ActionKind.MEDIA_CONTROL, "play", None),
        ("resume", ExecutionTier.TIER0, ActionKind.MEDIA_CONTROL, "play", None),
        ("next track", ExecutionTier.TIER0, ActionKind.MEDIA_CONTROL, "next", None),
        ("prev track", ExecutionTier.TIER0, ActionKind.MEDIA_CONTROL, "previous", None),
        ("volume up", ExecutionTier.TIER0, ActionKind.VOLUME_CONTROL, "up", None),
        ("turn volume down", ExecutionTier.TIER0, ActionKind.VOLUME_CONTROL, "down", None),
        ("set volume to 45%", ExecutionTier.TIER1_5, ActionKind.VOLUME_CONTROL, "set", 45),
        ("set volume to 180%", ExecutionTier.TIER1_5, ActionKind.VOLUME_CONTROL, "set", 100),
    ],
)
def test_media_and_volume_commands(
    utterance: str,
    expected_tier: ExecutionTier,
    expected_kind: ActionKind,
    expected_cmd: str,
    expected_level: int | None,
) -> None:
    plan = match_fastpath(utterance)
    assert plan is not None
    assert plan.tier == expected_tier
    assert plan.risk == RiskTier.GREEN
    step = plan.steps[0]
    assert step.kind == expected_kind
    assert step.params["command"] == expected_cmd
    if expected_level is not None:
        assert step.params["level"] == expected_level


@pytest.mark.parametrize("utterance", ["stop", "cancel", "abort", "never mind"])
def test_cancel_commands(utterance: str) -> None:
    plan = match_tier0(utterance)
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER0
    assert plan.risk == RiskTier.GREEN
    assert plan.steps[0].kind == ActionKind.CANCEL


def test_dictate_preserves_conjunctions_and_question_mark() -> None:
    plan = match_tier0("dictate hello world and how are you?")
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER0
    assert plan.risk == RiskTier.YELLOW
    step = plan.steps[0]
    assert step.kind == ActionKind.DICTATE_TEXT
    assert step.params["text"] == "hello world and how are you?"


def test_open_and_focus_brave_via_rapidfuzz_app_entry() -> None:
    apps = [
        AppEntry(
            name="Brave Browser",
            path="/Applications/Brave Browser.app",
            bundle_id="com.brave.Browser",
            aliases=("brave",),
        ),
        AppEntry(name="Firefox", path="/Applications/Firefox.app"),
    ]
    # Test fuzzy WRatio >= 88 even without aliases.
    apps_no_alias = [
        AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app"),
        AppEntry(name="Firefox", path="/Applications/Firefox.app"),
    ]

    open_plan = match_tier0("open Brave", apps=apps_no_alias)
    assert open_plan is not None
    assert open_plan.tier == ExecutionTier.TIER0
    assert open_plan.steps[0].kind == ActionKind.OPEN_APP
    assert open_plan.steps[0].target == "Brave Browser"
    assert float(open_plan.steps[0].params["match_score"]) >= 88.0

    focus_plan = match_tier0("switch to Brave", apps=apps)
    assert focus_plan is not None
    assert focus_plan.steps[0].kind == ActionKind.FOCUS_WINDOW
    assert focus_plan.steps[0].target == "Brave Browser"

    # Single-char built-in shortcut must NOT fuzzy-match Firefox.
    x_plan = match_tier0("open X", apps=apps_no_alias)
    assert x_plan is not None
    assert x_plan.steps[0].kind == ActionKind.OPEN_URL
    assert x_plan.steps[0].target == "https://x.com"


@pytest.mark.parametrize(
    "utterance",
    [
        "open Brave and send an email",
        "search YouTube for lo-fi and click the first video",
        "what is on my screen?",
        "open nonexistent-gibberish-app-xyz",
        "delete all files in Downloads",
        "open GitHub then reply to that thread",
        "can you open Terminal",
        "submit the form",
    ],
)
def test_negative_escalation_guards_return_none(utterance: str) -> None:
    macros = load_macros(MACROS_EXAMPLE_PATH)
    apps = [
        AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app"),
        AppEntry(name="Safari", path="/Applications/Safari.app"),
        AppEntry(name="Terminal", path="/System/Applications/Utilities/Terminal.app"),
    ]
    assert match_fastpath(utterance, macros=macros, apps=apps) is None


def test_user_template_macro_with_and_without_for() -> None:
    macros = MacrosFile(
        macros=[
            MacroDefinition(
                name="search_crates",
                triggers=["crates"],
                kind="open_url_template",
                target="https://crates.io/search?q={query}",
            )
        ]
    )
    p1 = match_parametric("crates tokio runtime", macros=macros)
    p2 = match_parametric("crates for tokio runtime", macros=macros)

    for plan in (p1, p2):
        assert plan is not None
        assert plan.tier == ExecutionTier.TIER1_5
        assert plan.steps[0].kind == ActionKind.WEB_SEARCH
        assert plan.steps[0].target == "https://crates.io/search?q=tokio+runtime"
        assert plan.steps[0].params["query"] == "tokio runtime"


def test_builtin_parametric_search_without_macros_file() -> None:
    plan = match_parametric("search reddit for mechanical keyboards", macros=None)
    assert plan is not None
    assert plan.tier == ExecutionTier.TIER1_5
    assert plan.steps[0].kind == ActionKind.WEB_SEARCH
    assert plan.steps[0].target == "https://www.reddit.com/search/?q=mechanical+keyboards"


def test_execute_plan_dispatches_all_supported_kinds() -> None:
    adapter = FakeOSAdapter()

    cases: list[tuple[PlannedStep, str]] = [
        (PlannedStep(step_id="s1", kind=ActionKind.OPEN_APP, target="Brave Browser", summary="Open"), "open_app"),
        (PlannedStep(step_id="s1", kind=ActionKind.FOCUS_WINDOW, target="Brave Browser", summary="Focus"), "focus_app"),
        (PlannedStep(step_id="s1", kind=ActionKind.OPEN_URL, target="https://x.com", summary="URL"), "open_url"),
        (PlannedStep(step_id="s1", kind=ActionKind.WEB_SEARCH, target="https://github.com/search?q=a", summary="Search"), "open_url"),
        (PlannedStep(step_id="s1", kind=ActionKind.MEDIA_CONTROL, target="play_pause", params={"command": "play_pause"}, summary="Media"), "media_control"),
        (PlannedStep(step_id="s1", kind=ActionKind.VOLUME_CONTROL, target="45", params={"command": "set", "level": 45}, summary="Vol"), "volume_control"),
        (PlannedStep(step_id="s1", kind=ActionKind.WINDOW_MANAGE, target="tile_left", params={"command": "tile_left"}, summary="Win"), "window_manage"),
        (PlannedStep(step_id="s1", kind=ActionKind.CLIPBOARD, target="read", params={"command": "read"}, summary="ClipR"), "clipboard_read"),
        (PlannedStep(step_id="s1", kind=ActionKind.CLIPBOARD, target="write", params={"command": "write", "text": "abc"}, summary="ClipW"), "clipboard_write"),
        (PlannedStep(step_id="s1", kind=ActionKind.DICTATE_TEXT, target="focused_field", params={"text": "hi"}, summary="Dict"), "inject_text"),
    ]

    for step, expected_call in cases:
        plan = ActionPlan(
            action_id="test-1",
            utterance="test",
            tier=ExecutionTier.TIER0,
            risk=RiskTier.GREEN,
            summary=step.summary,
            steps=[step],
            trigger_source=TriggerSource.CLI,
        )
        res = execute_plan(plan, adapter, dry_run=False)
        assert res.ok is True
        assert adapter.calls[-1][0] == expected_call

    cancel_plan = ActionPlan(
        action_id="test-cancel",
        utterance="cancel",
        tier=ExecutionTier.TIER0,
        risk=RiskTier.GREEN,
        summary="Cancel",
        steps=[PlannedStep(step_id="s1", kind=ActionKind.CANCEL, target="active_task", summary="Cancel")],
    )
    cancel_res = execute_plan(cancel_plan, adapter, dry_run=False)
    assert cancel_res.ok is True
    assert cancel_res.code == "cancelled"


def test_cli_exec_dry_run_json_and_escalation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    custom_macros = tmp_path / "macros.toml"
    custom_macros.write_text(
        'version = 1\n\n[[macros]]\nname = "open_obsidian"\n'
        'triggers = ["open obsidian"]\nkind = "open_app"\n'
        'target = "Obsidian"\nrisk = "green"\n',
        encoding="utf-8",
    )

    rc = cli_main(["exec", "open obsidian", "--dry-run", "--json", "--macros", str(custom_macros)])
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["dry_run"] is True
    assert payload["result"]["code"] == "dry_run"
    assert payload["plan"]["steps"][0]["kind"] == "open_app"
    assert payload["plan"]["steps"][0]["target"] == "Obsidian"

    # Escalation returns exit code 2 and prints ESCALATE_SYSTEM1.
    rc_esc = cli_main(["exec", "open Brave and send an email", "--dry-run", "--macros", str(custom_macros)])
    assert rc_esc == EXIT_ESCALATE_SYSTEM1
    assert capsys.readouterr().out.strip() == "ESCALATE_SYSTEM1"

    # Missing macros path falls back cleanly without crashing.
    missing_macros = tmp_path / "does_not_exist.toml"
    code, out = run_exec(
        "search YouTube for lo-fi",
        dry_run=True,
        as_json=True,
        macros_path=missing_macros,
    )
    assert code == EXIT_OK
    parsed = json.loads(out)
    assert parsed["plan"]["steps"][0]["target"] == "https://www.youtube.com/results?search_query=lo-fi"


def test_cli_run_exec_with_mocked_adapter_lazy_app_scan(tmp_path: Path) -> None:
    empty_macros = tmp_path / "empty_macros.toml"
    empty_macros.write_text("version = 1\n", encoding="utf-8")

    fake_adapter = FakeOSAdapter(
        apps=[AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app")]
    )

    # Macro/exact command skips list_installed_apps() scan.
    code_mute, _ = run_exec("mute", dry_run=False, macros_path=empty_macros, adapter=fake_adapter)
    assert code_mute == EXIT_OK
    assert [name for name, _ in fake_adapter.calls] == ["volume_control"]

    # App launch triggers list_installed_apps() and executes open_app via adapter.
    fake_adapter.calls.clear()
    code_open, out_open = run_exec(
        "open Brave",
        dry_run=False,
        as_json=True,
        macros_path=empty_macros,
        adapter=fake_adapter,
    )
    assert code_open == EXIT_OK
    assert [name for name, _ in fake_adapter.calls] == ["list_installed_apps", "open_app"]
    parsed = json.loads(out_open)
    assert parsed["plan"]["steps"][0]["target"] == "Brave Browser"
