"""Unit tests for NOCA-grade Brain Planner, Web Research, Safe CLI, Upgraded Hands, and Task Queue."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.safe_cli import (
    is_sensitive_path,
    list_steam_games_fast,
    run_safe_readonly_cli,
    validate_readonly_argv,
)
from opendive_daemon.task_queue import extract_queue_prefix, split_queued_tasks
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import brain_planner as bp
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import (
    DEFAULT_CODEX_VISION_MODEL,
    VisionEndpoint,
    VisualPlanOutcome,
    VisualPlanStep,
    resolve_vision_planner_endpoint,
)
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState, ExecutionMode, ScreenRect, TriggerSource


def test_brain_endpoint_skips_short_placeholder_and_uses_codex_astra(monkeypatch: Any, tmp_path: Path) -> None:
    fake_codex = tmp_path / "codex"
    fake_codex.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(bp, "find_codex_binary", lambda: fake_codex)

    ep_placeholder = bp.resolve_brain_endpoint(env={"GEMINI_PAID_API_KEY": "short123"})
    assert ep_placeholder is not None
    assert ep_placeholder.provider == "chatgpt"
    assert ep_placeholder.model == "gpt-6.3-astra"
    assert ep_placeholder.wire_format == "codex_cli"

    ep_valid_gem = bp.resolve_brain_endpoint(env={"GEMINI_PAID_API_KEY": "AIzaSyRealLongValidKey123456"})
    assert ep_valid_gem is not None
    assert ep_valid_gem.provider == "gemini"
    assert ep_valid_gem.model == "gemini-3.5-flash"
    assert ep_valid_gem.wire_format == "gemini_native"

    assert DEFAULT_CODEX_VISION_MODEL == "gpt-6.3-astra"
    monkeypatch.setattr("opendive_mcp.visual_planner.find_codex_binary", lambda: fake_codex)
    hands_ep = resolve_vision_planner_endpoint(env={}, probe_local=False)
    assert hands_ep is not None and hands_ep.model == "gpt-6.3-astra"

    # When provider_order prefers gemini AND key is valid (>=20 chars), Hands picks gemini-helium over codex
    cfg_gem = OpenDiveConfig()
    cfg_gem = cfg_gem.model_copy(update={"router": cfg_gem.router.model_copy(update={"provider_order": ["gemini", "local_llama"]})})
    hands_gem = resolve_vision_planner_endpoint(cfg_gem, env={"GEMINI_PAID_API_KEY": "AIzaSyRealLongValidKey123456"}, probe_local=False)
    assert hands_gem is not None and hands_gem.provider == "gemini" and hands_gem.model == "gemini-helium"
    # Short placeholder Gemini key cleanly falls back to Codex gpt-6.3-astra
    hands_fallback = resolve_vision_planner_endpoint(cfg_gem, env={"GEMINI_PAID_API_KEY": "short123"}, probe_local=False)
    assert hands_fallback is not None and hands_fallback.provider == "chatgpt" and hands_fallback.model == "gpt-6.3-astra"

    # General structural complexity detection (zero hardcoded app names)
    assert bp.needs_brain_planning("open Parsec and connect to my PC")
    assert bp.needs_brain_planning("research how to export in DaVinci Resolve and do it")
    # Quick 2-step familiar tasks skip extra pre-task Brain delay so Hands starts immediately
    assert not bp.needs_brain_planning("open Discord and send hi to T")
    assert not bp.needs_brain_planning("open AnyDesk")
    assert not bp.needs_brain_planning("scroll down")


def test_brain_research_gemini_grounding_and_ddg_fallback() -> None:
    seen_urls: list[str] = []

    def _gem_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        assert body["tools"] == [{"google_search": {}}]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Open AnyDesk, type the 9-digit address in Remote Desk, press Enter."}]},
                        "groundingMetadata": {"groundingChunks": [{"web": {"title": "AnyDesk Docs"}}]},
                    }
                ]
            },
        )

    orch = bp.BrainOrchestrator(
        VisionEndpoint("gemini", "gemini-helium", "https://example.test/gem", "AIzaSyRealValidGeminiKey999", "gemini_native"),
        env={"GEMINI_PAID_API_KEY": "AIzaSyRealValidGeminiKey999"},
        transport=httpx.MockTransport(_gem_handler),
    )
    res = asyncio.run(orch.research_how_to("connect to remote computer in AnyDesk", os_name="darwin"))
    asyncio.run(orch.close())
    assert res.provider == "gemini_search"
    assert "Remote Desk" in res.summary
    assert res.sources == ("AnyDesk Docs",)
    assert seen_urls

    # Keyless DuckDuckGo fallback when no valid Gemini key is configured
    ddg_html = (
        '<html><body><a class="result__a" href="https://support.anydesk.com">AnyDesk Connect</a>'
        '<a class="result__snippet">Enter the remote AnyDesk ID in the Remote Desk field and click Connect.</a></body></html>'
    )
    orch_ddg = bp.BrainOrchestrator(
        None,
        env={},
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=ddg_html)),
    )
    res_ddg = asyncio.run(orch_ddg.research_how_to("connect AnyDesk", os_name="darwin"))
    asyncio.run(orch_ddg.close())
    assert res_ddg.provider == "duckduckgo"
    assert "AnyDesk ID" in res_ddg.summary


def test_safe_readonly_cli_allows_safe_and_blocks_dangerous_or_secrets(tmp_path: Path, monkeypatch: Any) -> None:
    # Safe commands pass validation and execute
    argv, err = validate_readonly_argv("which ls")
    assert argv == ["which", "ls"] and err == ""
    argv_help, err_help = validate_readonly_argv("anydesk --help")
    assert argv_help == ["anydesk", "--help"] and err_help == ""

    sample = tmp_path / "hello.txt"
    sample.write_text("Balatro\nHades\n", encoding="utf-8")
    res_ok = run_safe_readonly_cli(f"head -n 5 {sample}")
    assert res_ok.ok and "Balatro" in res_ok.output

    # Virtual Steam manifest reader works cleanly in 5ms
    steam_dir = tmp_path / "steamapps"
    steam_dir.mkdir()
    (steam_dir / "appmanifest_2379780.acf").write_text('"AppState"\n{\n\t"name"\t\t"Balatro"\n}\n', encoding="utf-8")
    (steam_dir / "appmanifest_228980.acf").write_text('"AppState"\n{\n\t"name"\t\t"Steamworks Common Redistributables"\n}\n', encoding="utf-8")
    monkeypatch.setattr("opendive_daemon.safe_cli._steam_library_dirs", lambda: [steam_dir])
    steam_res = list_steam_games_fast()
    assert steam_res.ok and "Balatro" in steam_res.output and "Redistributables" not in steam_res.output

    # Dangerous commands, shell metachars, mutating subcommands, and secrets MUST be blocked
    blocked_cmds = [
        "rm -rf /tmp/foo",
        "ls /tmp | cat",
        "ls /tmp && id",
        "ls /tmp > /tmp/out",
        "python3 -c 'print(1)'",
        "defaults write com.apple.dock autohide -bool true",
        "git push origin main",
        "find /tmp -delete",
        "cat ~/.config/opendive/secrets.env",
        "cat ~/.ssh/id_ed25519",
        "cat /Users/charley/.secrets/keys.json",
        "head /tmp/.env",
    ]
    for bad in blocked_cmds:
        r = run_safe_readonly_cli(bad)
        assert not r.ok and r.blocked, f"Expected BLOCKED for {bad!r}, got {r}"

    assert is_sensitive_path("~/.ssh/id_rsa")
    assert is_sensitive_path("/Users/charley/project/.switchboard-private/foo.txt")
    assert not is_sensitive_path(str(sample))


def test_visual_executor_brain_plan_cli_research_and_assessor_veto(tmp_path: Path, monkeypatch: Any) -> None:
    steam_dir = tmp_path / "steamapps"
    steam_dir.mkdir()
    (steam_dir / "appmanifest_100.acf").write_text('"AppState" { "name" "Stardew Valley" }', encoding="utf-8")
    monkeypatch.setattr("opendive_daemon.safe_cli._steam_library_dirs", lambda: [steam_dir])

    class _FakeBrain:
        def __init__(self) -> None:
            self.assess_calls = 0
            self.plan_calls = 0

        async def plan_task(self, goal: str, **_kw: Any) -> bp.BrainTaskPlan:
            self.plan_calls += 1
            return bp.BrainTaskPlan(
                subtasks=("Inspect Steam games via CLI", "Open Notes and write them"),
                strategy="Use opendive:steam-games CLI first so you do not scroll Steam.",
                suggested_cli=("opendive:steam-games",),
                research=bp.ResearchResult(query=goal, summary="Steam lists installed games in appmanifest_*.acf", provider="gemini_search"),
                provider="gemini",
                model="gemini-helium",
            )

        async def research_how_to(self, query: str, **_kw: Any) -> bp.ResearchResult:
            return bp.ResearchResult(query=query, summary="Press Cmd+N in Notes to create a new note.", provider="gemini_search")

        async def assess_completion(self, _goal: str, **_kw: Any) -> bp.AssessorVerdict:
            self.assess_calls += 1
            if self.assess_calls == 1:
                return bp.AssessorVerdict(passed=False, missing="Notes still empty", next_hint="Write Stardew Valley into Notes", provider="gemini", model="gemini-helium")
            return bp.AssessorVerdict(passed=True, provider="gemini", model="gemini-helium")

        async def replan_when_stuck(self, _goal: str, **_kw: Any) -> bp.ReplanAdvice | None:
            return None

    seen_histories: list[list[str]] = []

    class _FakeHands:
        def __init__(self) -> None:
            self.turn = 0

        async def plan_visual_step(self, _goal: str, *, history: list[str], **_kw: Any) -> VisualPlanOutcome:
            self.turn += 1
            seen_histories.append(list(history))
            if self.turn == 1:
                step = VisualPlanStep(action="research", text="macOS Notes shortcut new note", label="Notes shortcut")
            elif self.turn == 2:
                step = VisualPlanStep(action="run_cli", text="opendive:steam-games", label="List Steam")
            elif self.turn == 3:
                step = VisualPlanStep(action="done", text="Done early", plan_step=2)
            else:
                step = VisualPlanStep(action="done", text="Wrote Stardew Valley into Notes", plan_step=2)
            return VisualPlanOutcome(step=step, steps=(step,), provider="chatgpt", model="gpt-6.3-astra", latency_ms=10.0)

    def _capture(_rect: Any) -> CapturedWindow:
        return CapturedWindow(image=Image.new("RGB", (640, 480), color=(24, 24, 24)), window_bounds=ScreenRect(x=0, y=0, width=640, height=480), backend="stub")

    brain = _FakeBrain()
    hands = _FakeHands()
    ex = VisualActionExecutor(
        visual_planner=hands,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        brain=brain,
        capture_fn=_capture,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run(
            "open Steam and check my games and put them in Notes",
            ContextProbe(utterance="open Steam and check my games and put them in Notes", active_app="Finder"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=8,
        )
    )
    assert res.status == "ok"
    assert brain.plan_calls == 1
    assert brain.assess_calls == 2
    assert any("Stardew Valley" in line for line in seen_histories[0])
    assert any("ASSESSOR VETO" in line for line in seen_histories[-1])


def test_task_queue_splitting_sequential_drain_and_abort() -> None:
    assert split_queued_tasks("1. open Notes 2. open Steam 3. minimize Notes") == (
        "open Notes",
        "open Steam",
        "minimize Notes",
    )
    assert split_queued_tasks("open Notes; check Steam; minimize Notes") == (
        "open Notes",
        "check Steam",
        "minimize Notes",
    )
    # Single-sentence multi-step goal stays one shared-memory Brain task
    assert split_queued_tasks("open Steam and list my games in Notes") == ("open Steam and list my games in Notes",)
    assert split_queued_tasks("open https://example.com/?a=1;b=2") == ("open https://example.com/?a=1;b=2",)
    assert extract_queue_prefix("queue: open Discord") == "open Discord"
    assert extract_queue_prefix("after this, mute volume") == "mute volume"
    assert extract_queue_prefix("click the second button") is None

    events: list[Any] = []
    daemon = HeadlessDaemon(dry_run=True, on_event=events.append)
    out = daemon.on_utterance("1. scroll down 2. scroll up 3. mute", TriggerSource.TYPED)
    assert out.status == "executed"
    assert daemon.fsm.state == DaemonState.IDLE
    assert len(daemon.task_queue) == 0
    queue_statuses = [e.detail for e in events if isinstance(e, ev.StatusUpdateEvent) and e.detail.startswith("Queue ")]
    assert any("Queue 1/3" in s for s in queue_statuses)
    assert any("Queue 2/3" in s for s in queue_statuses)
    assert any("Queue 3/3" in s for s in queue_statuses)

    # Queueing while EXECUTING appends without aborting, and on_abort clears the queue
    daemon.fsm.arm(TriggerSource.TYPED, reason="t")
    daemon.fsm.begin_routing("t")
    daemon.fsm.begin_executing("t-1")
    q_out = daemon.on_utterance("queue: scroll down", TriggerSource.TYPED)
    assert q_out.tier == "queue" and len(daemon.task_queue) == 1
    daemon.on_abort("user_stop")
    assert len(daemon.task_queue) == 0
    assert daemon.fsm.state == DaemonState.IDLE


def test_discord_electron_ax_blackhole_falls_back_to_cgevent_and_red_batch_preserves_click_xy() -> None:
    from opendive_os.macos_input import FocusedAXContext, inject_text_macos

    class _DiscordSlateAX:
        def __init__(self) -> None:
            self.set_calls = 0

        def is_trusted(self) -> bool:
            return True

        def get_focused_context(self) -> FocusedAXContext:
            return FocusedAXContext(element=object(), pid=4242, role="AXTextArea", electron_enabled=True)

        def is_attribute_settable(self, element: Any, attr_name: str) -> bool:
            _ = (element, attr_name)
            return True

        def get_string_attribute(self, element: Any, attr_name: str) -> str | None:
            _ = (element, attr_name)
            return None  # Slate.js / contenteditable exposes no string AXValue

        def set_string_attribute(self, element: Any, attr_name: str, value: str) -> bool:
            _ = (element, attr_name, value)
            self.set_calls += 1
            return True

        def release_element(self, element: Any) -> None:
            _ = element

    class _RecCG:
        def __init__(self) -> None:
            self.sent: list[str] = []

        def send_unicode_chunks(self, chunks: Any, *, chunk_delay_s: float = 0.0) -> bool:
            _ = chunk_delay_s
            self.sent.extend(s for s, _ in chunks)
            return True

    ax, cg = _DiscordSlateAX(), _RecCG()
    res = inject_text_macos("hey T!", ax_backend=ax, cgevent_backend=cg, chunk_delay_s=0.0)
    assert res.ok and res.data["tier"] == "3b_cgevent"
    assert "".join(cg.sent) == "hey T!"
    assert ax.set_calls == 0

    # Compound batch [click(x, y), type(submit=True, x=None, y=None)] preserves click (x, y) in RED PendingDirectAction
    class _BatchHands:
        async def plan_visual_step(self, _goal: str, **_kw: Any) -> VisualPlanOutcome:
            s1 = VisualPlanStep(action="click", x=500.0, y=750.0, label="Message input")
            s2 = VisualPlanStep(action="type", text="hey T!", submit=True, label="Send message", is_destructive_ui=True)
            return VisualPlanOutcome(step=s1, steps=(s1, s2), provider="gemini", model="gemini-helium", latency_ms=10.0)

    def _capture(_rect: Any) -> CapturedWindow:
        return CapturedWindow(image=Image.new("RGB", (640, 480), color=(24, 24, 24)), window_bounds=ScreenRect(x=0, y=0, width=640, height=480), backend="stub")

    ex = VisualActionExecutor(
        visual_planner=_BatchHands(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=_capture,
        action_runner=lambda _s, **_kw: (True, "clicked"),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    run_res = asyncio.run(
        ex.run(
            "send hey T",
            ContextProbe(utterance="send hey T", active_app="Discord"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=4,
        )
    )
    assert run_res.status == "needs_confirmation"
    assert run_res.pending_action is not None
    assert run_res.pending_action.logical_xy is not None


def test_assessor_veto_escalates_preserves_history_and_never_falsely_returns_ok() -> None:
    from opendive_daemon.noca_controls import CompactStepLedger

    # Regression: CompactStepLedger.render_history() MUST preserve [ASSESSOR VETO: ...] beyond step 3
    ledger = CompactStepLedger()
    hist: list[str] = []
    for i in range(1, 6):
        msg = f"Clicked item {i}"
        hist.append(msg)
        ledger.record(step_index=i, obs_id=f"obs-{i}-g0", action="click", label=f"item {i}", outcome=msg, changed=True)
    hist.append("[ASSESSOR VETO: The video is not open yet. Next: Click the video thumbnail]")
    rendered = ledger.render_history(hist)
    assert any("[ASSESSOR VETO:" in line for line in rendered)

    # Regression: Repeatedly ignoring Assessor vetoes MUST escalate to Helium and fail honestly (ask_user, NEVER ok)
    class _AlwaysRejectAssessor:
        def __init__(self) -> None:
            self.assess_calls = 0

        async def plan_task(self, _goal: str, **_kw: Any) -> bp.BrainTaskPlan:
            return bp.BrainTaskPlan(
                subtasks=("Open YouTube", "Open the latest video"),
                strategy="Open history and click the first video.",
                provider="gemini",
                model="gemini-3.5-flash",
            )

        async def assess_completion(self, _goal: str, **_kw: Any) -> bp.AssessorVerdict:
            self.assess_calls += 1
            return bp.AssessorVerdict(
                passed=False,
                missing="Video is still not playing on screen",
                next_hint="Click the first video thumbnail",
                provider="gemini",
                model="gemini-3.5-flash",
            )

    seen_escalations: list[bool] = []
    seen_histories: list[list[str]] = []

    class _StubbornDoneHands:
        async def plan_visual_step(
            self, _goal: str, *, history: list[str], prefer_escalation: bool = False, **_kw: Any
        ) -> VisualPlanOutcome:
            seen_escalations.append(prefer_escalation)
            seen_histories.append(list(history))
            step = VisualPlanStep(action="done", text="Done", plan_step=2)
            return VisualPlanOutcome(step=step, steps=(step,), provider="gemini", model="gemini-3.5-flash-lite", latency_ms=10.0)

    emitted: list[Any] = []

    def _capture(_rect: Any) -> CapturedWindow:
        return CapturedWindow(
            image=Image.new("RGB", (640, 480), color=(24, 24, 24)),
            window_bounds=ScreenRect(x=0, y=0, width=640, height=480),
            backend="stub",
        )

    brain = _AlwaysRejectAssessor()
    ex = VisualActionExecutor(
        visual_planner=_StubbornDoneHands(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        brain=brain,
        capture_fn=_capture,
        emit=emitted.append,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = asyncio.run(
        ex.run(
            "open YouTube and open my latest watched video",
            ContextProbe(utterance="open YouTube and open my latest watched video", active_app="Brave Browser"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=8,
        )
    )
    assert res.status == "ask_user"
    assert "Video is still not playing" in res.message
    assert brain.assess_calls == 2
    assert seen_escalations[0] is False
    assert seen_escalations[1] is True
    assert any("Video is still not playing" in line for line in seen_histories[1])

    # Every seeing overlay highlight reuses stable target_id="vis-seeing" (no stacked vis-see-1/2/3 cues)
    seeing_ids = {
        e.target_id
        for e in emitted
        if isinstance(e, ev.OverlayHighlightEvent) and e.style == "seeing"
    }
    assert seeing_ids == {"vis-seeing"}


