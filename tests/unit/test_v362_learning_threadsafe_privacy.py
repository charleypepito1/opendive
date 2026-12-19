"""Regression tests for v3.6.2 critical learning fixes: thread-safe SQLite and fail-closed privacy."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.learning_runtime import LearningRuntime
from opendive_daemon.shadow_replay import record_shadow_episode
from opendive_daemon.triage_gate import (
    TriageInput,
    TriageVerdict,
    is_sensitive_app_or_title,
    is_sensitive_utterance,
    triage_episode,
)
from opendive_daemon.v36_runtime_wiring import build_turn_outcome_from_dispatch
from opendive_os.base import ActiveWindowInfo, AdapterResult, AppEntry
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_protocol.events import ScreenRect, TriggerSource


class _StubAdapter:
    def __init__(self, active: ActiveWindowInfo) -> None:
        self._active = active
        self.typed_texts: list[str] = []

    @property
    def os_name(self) -> Literal["darwin", "windows", "linux"]:
        return "darwin"

    def detect_session_type(self) -> str:
        return "aqua"

    def get_active_window(self) -> ActiveWindowInfo:
        return self._active

    def list_installed_apps(self) -> list[AppEntry]:
        return [AppEntry(name="Cursor", aliases=("cursor",), path="/Applications/Cursor.app")]

    def open_app(self, app_name_or_path: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"opened {app_name_or_path}")

    def open_url(self, url: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"opened {url}")

    def focus_app(self, app_name: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"focused {app_name}")

    def scroll(self, direction: str, amount: int) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"scrolled {direction} {amount}")

    def inject_text(self, text: str) -> AdapterResult:
        self.typed_texts.append(text)
        return AdapterResult(ok=True, code="ok", message="typed")

    def press_hotkey(self, keys: list[str]) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message="+".join(keys))

    def volume_control(self, command: Any, level: int | None = None) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"vol {command} {level}")

    def media_control(self, command: Any) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"media {command}")

    def get_active_window_bounds(self) -> ScreenRect | None:
        return None


def _win(app_name: str, window_title: str, url: str = "") -> ActiveWindowInfo:
    return ActiveWindowInfo(app_name=app_name, window_title=window_title, url=url, os_name="darwin", session_type="aqua")


def _shadow_rows(rt: LearningRuntime) -> list[str]:
    with rt.store._lock:
        rows = rt.store._conn.execute("SELECT user_utterance FROM shadow_episodes").fetchall()
    return [str(r["user_utterance"]) for r in rows]


def _bandit_count(rt: LearningRuntime) -> int:
    with rt.store._lock:
        row = rt.store._conn.execute("SELECT COUNT(*) AS n FROM bandit_arms").fetchone()
    return int(row["n"]) if row is not None else 0


@pytest.mark.asyncio
async def test_typed_command_across_worker_thread_does_not_fail_sqlite_affinity(tmp_path: Path) -> None:
    """Reproduces the v3.6.1 bug where LearningRuntime created on main thread crashed in asyncio.to_thread."""
    adapter: Any = _StubAdapter(_win("Notes", "Scratchpad"))
    with LearningRuntime(tmp_path / "skills") as lr:
        daemon = HeadlessDaemon(
            config=OpenDiveConfig(),
            adapter=adapter,
            learning_runtime=lr,
            dry_run=False,
        )
        # Runner dispatches TypedCommandEvent via asyncio.to_thread(daemon.on_utterance, ...)
        out = await asyncio.to_thread(daemon.on_utterance, "pause", TriggerSource.TYPED)
        assert out.status == "executed"
        assert _bandit_count(lr) == 1
        assert _shadow_rows(lr) == ["pause"]


@pytest.mark.asyncio
async def test_typed_free_text_and_sensitive_contexts_are_never_saved_to_learner_history(tmp_path: Path) -> None:
    """Typed text payloads, secret-bearing utterances, blindfold apps, and private windows must leave 0 SQLite rows."""
    cases = [
        (_win("Notes", "Scratchpad"), "type fake secret test 12345"),
        (_win("Notes", "Scratchpad"), "enter my password hunter2"),
        (_win("Notes", "Scratchpad"), "open sk-proj-abcdef1234567890abcdef"),
        (_win("1Password", "Vault"), "pause"),
        (_win("Brave Browser", "Incognito - Docs", "https://example.com"), "pause"),
        (_win("Safari", "Private Browsing"), "pause"),
        (_win("Chrome", "Chase Online", "https://chase.com/home"), "pause"),
        (_win("Chrome", "Custom Secret Portal", "https://internal.corp"), "pause"),
    ]
    cfg = OpenDiveConfig(safety=SafetyConfig(sensitive_patterns=[r"(?i)custom\s+secret\s+portal"]))
    for idx, (win, utterance) in enumerate(cases):
        adapter: Any = _StubAdapter(win)
        with LearningRuntime(tmp_path / f"skills_{idx}") as lr:
            daemon = HeadlessDaemon(config=cfg, adapter=adapter, learning_runtime=lr, dry_run=False)
            out = await asyncio.to_thread(daemon.on_utterance, utterance, TriggerSource.TYPED)
            assert out.status != "error"
            assert _shadow_rows(lr) == [], f"Leaked utterance for case {idx}: {utterance!r}"
            assert _bandit_count(lr) == 0, f"Bandit updated for sensitive case {idx}: {win}"


def test_triage_and_shadow_replay_drop_sensitive_apps_titles_and_utterances(tmp_path: Path) -> None:
    assert is_sensitive_app_or_title("1Password", "") is True
    assert is_sensitive_app_or_title("Chrome", "Sign in - Google") is True
    assert is_sensitive_app_or_title("Chrome", "YouTube - Music") is False

    assert is_sensitive_utterance("type hello world") is True
    assert is_sensitive_utterance("paste my key") is True
    assert is_sensitive_utterance("click password reset") is True
    assert is_sensitive_utterance("send to test@example.com") is True
    assert is_sensitive_utterance("scroll down") is False

    d_app = triage_episode(TriageInput(app_id="Keychain Access", user_utterance="scroll down"))
    assert d_app.verdict == TriageVerdict.SECURITY_HARD_DROP
    d_utt = triage_episode(TriageInput(app_id="Chrome", user_utterance="type fake_test_token"))
    assert d_utt.verdict == TriageVerdict.SECURITY_HARD_DROP

    with LearningRuntime(tmp_path / "direct") as lr:
        assert record_shadow_episode(
            lr.store, episode_id="e1", app_id="1Password", user_utterance="scroll down", verified_cmd={"tier": "HOTKEY"}
        ) is False
        assert record_shadow_episode(
            lr.store, episode_id="e2", app_id="Notes", user_utterance="type my fake text", verified_cmd={"tier": "HOTKEY"}
        ) is False
        assert _shadow_rows(lr) == []

    probe = ContextProbe(utterance="scroll down", active_app="Bitwarden", active_window_title="Vault", active_url=None)
    to = build_turn_outcome_from_dispatch(SimpleNamespace(status="executed", message="ok", tier="tier0", total_ms=2.0), probe)
    assert to.blindfold_active is True
    assert to.window_title == "Vault"
