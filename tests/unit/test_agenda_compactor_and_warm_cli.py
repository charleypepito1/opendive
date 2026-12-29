"""Unit tests for resumable interruption agenda, background pre-compaction, semantic waits, warm CLI providers, and V2 real-world detector notebook."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.session_compactor import (
    BackgroundSessionCompactor,
    parse_semantic_wait_spec,
    wait_for_gbuffer_condition,
)
from opendive_daemon.task_agenda import TaskAgenda, parse_agenda_command
from opendive_mcp.qa_steer import MidTaskSteerer
from opendive_mcp.warm_cli_providers import (
    ProviderAccountProfile,
    ProviderAccountStore,
    WarmCliProviderSession,
    build_trimmed_cli_env,
)
from opendive_os.base import (
    ActiveWindowInfo,
    AdapterResult,
    MediaCommand,
    VolumeCommand,
    WindowCommand,
)
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionTier, TriggerSource

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeAdapter:
    os_name = "darwin"

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def _rec(self, kind: str, arg: Any, msg: str) -> AdapterResult:
        self.calls.append((kind, arg))
        return AdapterResult(ok=True, code="ok", message=msg)

    def detect_session_type(self) -> str: return "aqua"
    def list_installed_apps(self) -> list[Any]: return []
    def get_active_window(self) -> ActiveWindowInfo: return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name="Notes")
    def open_app(self, name: str) -> AdapterResult: return self._rec("open_app", name, name)
    def focus_app(self, name: str) -> AdapterResult: return self._rec("focus_app", name, name)
    def open_url(self, url: str) -> AdapterResult: return self._rec("open_url", url, url)
    def media_control(self, cmd: MediaCommand) -> AdapterResult: return self._rec("media", cmd, cmd.value)
    def volume_control(self, cmd: VolumeCommand, level: int | None = None) -> AdapterResult: return self._rec("vol", cmd, cmd.value)
    def window_manage(self, cmd: WindowCommand, target: str | None = None) -> AdapterResult: return self._rec("win", cmd, cmd.value)
    def clipboard_read(self) -> AdapterResult: return AdapterResult(ok=True, code="ok", message="")
    def clipboard_write(self, text: str) -> AdapterResult: return AdapterResult(ok=True, code="ok", message=text)
    def inject_text(self, text: str) -> AdapterResult: return AdapterResult(ok=True, code="ok", message=text)


class _SpyAgent:
    def __init__(self) -> None:
        self.steerer = MidTaskSteerer()
        self.goals: list[str] = []

    async def run_task(self, utt: str, _probe: ContextProbe, **_kw: Any) -> AgentRunResult:
        self.goals.append(utt)
        return AgentRunResult(status="ok", message=f"ran:{utt}", tier=ExecutionTier.TIER2, steps_taken=1)


def test_task_agenda_pause_interrupt_auto_resume_and_drop() -> None:
    ag = TaskAgenda()
    assert parse_agenda_command("hold on, open Calculator", is_executing=True, has_paused=False) is not None
    assert parse_agenda_command("scratch that", is_executing=True, has_paused=True) is not None
    assert parse_agenda_command("don't do the previous task", is_executing=False, has_paused=True) is not None

    adapter = _FakeAdapter()
    agent = _SpyAgent()
    daemon = HeadlessDaemon(OpenDiveConfig(), adapter=adapter, agent_loop=agent)  # type: ignore[arg-type]

    # Simulate Task A currently EXECUTING
    daemon.task_agenda.set_active("draw a house in paint", TriggerSource.HOTKEY, active_app="Paint")
    daemon.fsm.arm(TriggerSource.HOTKEY, reason="t1")
    daemon.fsm.begin_routing("t1")
    daemon.fsm.begin_executing("act-house")

    # User interrupts with "hold on, mute" -> pauses Task A, executes mute, and auto-resumes Task A!
    out = daemon.on_utterance("hold on, mute", TriggerSource.HOTKEY)
    assert out.status == "executed"
    assert ("vol", VolumeCommand.MUTE) in adapter.calls
    assert "draw a house in paint" in agent.goals

    # Test "don't do the previous task" drops paused item cleanly
    daemon.task_agenda.set_active("task one", TriggerSource.VOICE)
    daemon.task_agenda.pause_active()
    assert daemon.task_agenda.depth == 1
    out_drop = daemon.on_utterance("don't do the previous task", TriggerSource.VOICE)
    assert out_drop.status == "executed" and out_drop.tier == "agenda"
    assert daemon.task_agenda.depth == 0
    _ = ag


@pytest.mark.asyncio
async def test_background_session_compactor_and_semantic_gbuffer_waits() -> None:
    comp = BackgroundSessionCompactor(trigger_turn=7, rollover_interval=10)
    hist = [f"Clicked button {i} [VERIFIED]" for i in range(1, 11)]
    assert comp.maybe_schedule(step_idx=7, history=hist[:7]) is True
    await asyncio.sleep(0.02)
    assert comp.snapshot is not None and comp.snapshot.watermark == 7
    # Before rollover (step 8) history stays verbatim; at step 10 it swaps in compacted 1..7 + delta 8..10.
    assert len(comp.apply(hist[:8], step_idx=8)) == 8
    rolled = comp.apply(hist, step_idx=10)
    assert rolled[0].startswith("[COMPACTED HISTORY (steps 1..7)]")
    assert rolled[1:] == hist[7:]
    comp.cancel()

    # Semantic waits: wait_for & wait_gone
    assert parse_semantic_wait_spec("wait_for:Save|Retry") == ("wait_for", ("save", "retry"))
    gb = DesktopGBuffer()
    gb.update_from_sources(app_id="App", ocr_elements=[{"label": "Uploading", "role": "text", "bounds": (10, 10, 90, 24)}])
    ticks = [0]

    async def _flip_save() -> None:
        ticks[0] += 1
        if ticks[0] >= 2:
            gb.update_from_sources(app_id="App", ocr_elements=[{"label": "Save", "role": "button", "bounds": (10, 10, 80, 28)}])

    ok_for, msg_for = await wait_for_gbuffer_condition(gb, spec_text="wait_for:Save|Retry", refresh_fn=_flip_save, timeout_s=1.0, poll_s=0.02)
    assert ok_for is True and "Save" in msg_for

    ok_gone, _ = await wait_for_gbuffer_condition(gb, spec_text="wait_gone:Uploading", timeout_s=0.5, poll_s=0.02)
    assert ok_gone is True


@pytest.mark.asyncio
async def test_warm_cli_provider_session_and_multi_account_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-should-not-leak")
    env = build_trimmed_cli_env("antigravity", cli_home=str(tmp_path / "agy_ultra"))
    assert "GEMINI_API_KEY" not in env
    assert env["GEMINI_CLI_HOME"] == str(tmp_path / "agy_ultra")

    store = ProviderAccountStore(path=tmp_path / "accounts.json")
    store.upsert(ProviderAccountProfile(account_id="agy-pro", provider="antigravity", label="Pro", cli_home="~/.gemini-pro"))
    store.upsert(ProviderAccountProfile(account_id="agy-ultra", provider="antigravity", label="Ultra", cli_home="~/.gemini-ultra"), activate=True)
    reloaded = ProviderAccountStore(path=tmp_path / "accounts.json")
    active = reloaded.active()
    assert active is not None and active.account_id == "agy-ultra"
    assert reloaded.switch_active("agy-pro").account_id == "agy-pro"

    # Real warm persistent stdio subprocess (2 turns on SAME PID, then zero-orphan close)
    echo_code = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    obj = json.loads(line)\n"
        "    p = obj.get('params', {}).get('prompt', '')\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': obj.get('id'), 'result': {'text': f'ack:{p}'}}), flush=True)\n"
    )
    sess = WarmCliProviderSession("antigravity", command=(sys.executable, "-c", echo_code))
    try:
        assert await sess.warm_start() is True
        pid1 = sess._proc.pid if sess._proc is not None else -1
        r1, _ = await sess.send_turn("first")
        r2, _ = await sess.send_turn("second")
        pid2 = sess._proc.pid if sess._proc is not None else -2
        assert r1 == "ack:first" and r2 == "ack:second" and pid1 == pid2 > 0
    finally:
        await sess.close()
    assert sess.is_alive is False


def test_real_world_detector_v2_notebook_valid_and_permissive() -> None:
    nb_path = REPO_ROOT / "scripts/vision_detector/train_ui_detector_v2_real_colab.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw
    assert "ultralytics" not in raw.lower()
    nb = json.loads(raw)
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
