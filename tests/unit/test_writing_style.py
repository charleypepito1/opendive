"""Unit tests for personal writing-style rules, anti-slop sanitization, and edit-to-learn voice memory."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from PIL import Image

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.cli import main as cli_main
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.red_binding import BoundConfirmation
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_daemon.writing_style import (
    add_style_example,
    format_style_for_planner,
    learn_from_reply_edit,
    load_writing_style,
    sanitize_reply_text,
)
from opendive_daemon.writing_style_trainer import (
    analyze_messages_into_style,
    parse_pasted_messages,
    reset_writing_style,
)
from opendive_mcp.vision_tier3 import CapturedWindow
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os.base import ActiveWindowInfo, AdapterResult
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect, TriggerSource


class _StubAdapter:
    def __init__(self, app: str = "Discord", title: str = "DM - T") -> None:
        self.app = app
        self.title = title

    def get_active_window(self) -> ActiveWindowInfo:
        return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name=self.app, window_title=self.title, url=None)

    def focus_app(self, app_name: str) -> AdapterResult:
        return AdapterResult(ok=True, code="ok", message=f"Focused {app_name}")

    def list_open_windows(self) -> list[str]:
        return [self.app]


def _make_cap() -> CapturedWindow:
    return CapturedWindow(
        image=Image.new("RGB", (640, 400), (20, 20, 20)),
        window_bounds=ScreenRect(x=0.0, y=0.0, width=640.0, height=400.0),
        backend="stub",
    )


def test_sanitize_reply_text_strips_em_dashes_and_ai_slop_but_keeps_urls() -> None:
    slop = "I hope this email finds you well. Sounds good \u2014 let's meet 2\u20133 PM!"
    cleaned = sanitize_reply_text(slop)
    assert "\u2014" not in cleaned
    assert "\u2013" not in cleaned
    assert "hope this email" not in cleaned.lower()
    assert "2-3 PM!" in cleaned
    assert cleaned == "Sounds good, let's meet 2-3 PM!"

    # Never touch URLs or commands.
    url = "https://example.com/a\u2014b"
    assert sanitize_reply_text(url) == url


def test_style_prompt_only_injected_for_writing_and_includes_user_examples(
    tmp_path: Path, monkeypatch: Any
) -> None:
    style_path = tmp_path / "writing_style.toml"
    monkeypatch.setenv("OPENDIVE_WRITING_STYLE_PATH", str(style_path))

    add_style_example("yo sounds good ill be there at 9", channel="chat", context="in Discord", path=style_path)
    add_style_example("Hey Alex, looks good for Friday, see you then.", channel="email", context="in Mail", path=style_path)

    # Zero overhead on non-writing goals.
    assert format_style_for_planner(goal="open YouTube and play lofi", active_app="Brave Browser") == ""

    mail_prompt = format_style_for_planner(goal="answer my new email from Alex", active_app="Mail")
    assert "USER WRITING STYLE (email)" in mail_prompt
    assert "NEVER use em-dashes" in mail_prompt
    assert "Hey Alex, looks good for Friday, see you then." in mail_prompt

    chat_prompt = format_style_for_planner(goal="reply to T on Discord", active_app="Discord")
    assert "USER WRITING STYLE (chat)" in chat_prompt
    assert "yo sounds good ill be there at 9" in chat_prompt


def test_visual_executor_enforces_anti_slop_before_red_card(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("OPENDIVE_WRITING_STYLE_PATH", str(tmp_path / "writing_style.toml"))
    seen_ax: list[str] = []

    class _SloppyPlanner:
        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            seen_ax.append(str(kw.get("ax_text", "")))
            step = VisualPlanStep(
                action="type",
                x=500.0,
                y=800.0,
                text="Certainly! I will be there \u2014 around 9 PM.",
                label="Message #general",
                submit=True,
                is_destructive_ui=True,
            )
            return VisualPlanOutcome(step=step, provider="stub", model="stub", latency_ms=2.0)

    exe = VisualActionExecutor(
        visual_planner=_SloppyPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        adapter=_StubAdapter("Discord", "DM - T"),  # type: ignore[arg-type]
        capture_fn=lambda _b=None: _make_cap(),
        batch_delay_s=0.0,
        step_delay_s=0.0,
    )
    res = asyncio.run(
        exe.run(
            "answer the message from T",
            ContextProbe(utterance="answer the message from T", active_app="Discord"),
            mode=ExecutionMode.BACKGROUND,
            max_steps=4,
        )
    )
    assert res.status == "needs_confirmation"
    assert "\u2014" not in res.message
    assert "Certainly" not in res.message
    assert "I will be there, around 9 PM." in res.message
    assert res.pending_action is not None
    assert res.pending_action.visual_step is not None
    assert res.pending_action.visual_step["text"] == "I will be there, around 9 PM."
    assert any("USER WRITING STYLE (chat)" in ax for ax in seen_ax)


def test_revise_permission_card_updates_sent_text_and_learns_voice(
    tmp_path: Path, monkeypatch: Any
) -> None:
    style_path = tmp_path / "writing_style.toml"
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_WRITING_STYLE_PATH", str(style_path))

    adapter = _StubAdapter(app="Discord", title="DM - T")
    sent_texts: list[str] = []

    class _DraftPlanner:
        async def plan_visual_step(self, goal: str, **kw: Any) -> VisualPlanOutcome:
            step = VisualPlanStep(
                action="type",
                x=500.0,
                y=820.0,
                text="Hello T, I will be ready at 9 PM.",
                label="Message T",
                submit=True,
                is_destructive_ui=True,
            )
            return VisualPlanOutcome(step=step, provider="stub", model="stub", latency_ms=2.0)

    from opendive_daemon import visual_executor as _ve

    monkeypatch.setattr(_ve, "_execute_visual_action", lambda step, **kw: (sent_texts.append(step.text or "") or True, f"Sent '{step.text}'"))
    monkeypatch.setattr(_ve, "capture_active_window_ram", lambda _b=None: _make_cap())
    monkeypatch.setattr(_ve, "restore_non_hud_focus", lambda *a, **k: True)

    cfg = OpenDiveConfig()
    loop = LiveAgentLoop(cfg, visual_planner=_DraftPlanner(), adapter=adapter)  # type: ignore[arg-type]
    daemon = HeadlessDaemon(config=cfg, adapter=adapter, agent_loop=loop)  # type: ignore[arg-type]
    daemon.fsm.arm(TriggerSource.VOICE)
    daemon.fsm.begin_routing("answer T on Discord")
    probe = ContextProbe(utterance="answer T on Discord", trigger_source=TriggerSource.VOICE, active_app="Discord", active_window_title="DM - T")
    out = daemon._run_live_agent("answer T on Discord", probe, tier=ExecutionTier.TIER3A, trigger_source=TriggerSource.VOICE, stt_ms=5.0, router_ms=5.0, started=0.0)
    assert out.status == "awaiting_confirm"
    assert isinstance(daemon.pending_confirmation, BoundConfirmation)

    # User clicks Edit and rewrites the draft in their own voice!
    rev = daemon.revise_pending_plan(
        daemon.pending_confirmation.task_id,
        daemon.pending_confirmation.epoch,
        "pending_change",
        'Send message: "yo im down for 9"',
    )
    # Approving sends the REVISED text, not the old AI draft!
    final_out = daemon.confirm_red(rev.approval.approval_id, approved=True)
    assert final_out.status == "executed"
    assert sent_texts == ["yo im down for 9"]

    # And OpenDive automatically learned this example into writing_style.toml!
    learned = load_writing_style(style_path)
    assert any(ex.channel == "chat" and ex.reply == "yo im down for 9" for ex in learned.examples)


def test_blindfold_prevents_learning_and_voice_and_cli_style_commands_work(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    style_path = tmp_path / "writing_style.toml"
    monkeypatch.setenv("OPENDIVE_TEST_MODE", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENDIVE_WRITING_STYLE_PATH", str(style_path))

    assert learn_from_reply_edit("secret bank note", active_app="1Password", blindfolded=True, path=style_path) is False
    assert not style_path.exists()

    daemon = HeadlessDaemon(config=OpenDiveConfig())
    out = daemon.on_utterance("remember my email style: super short, direct, no formal sign-off", TriggerSource.TYPED)
    assert out.status == "executed"
    assert "super short" in load_writing_style(style_path).email_style

    rc = cli_main(["style", "--add-example", "sounds good, see you tomorrow", "--channel", "email", "--ban", "per my last email"])
    assert rc == 0
    prof = load_writing_style(style_path)
    assert any(ex.reply == "sounds good, see you tomorrow" for ex in prof.examples)
    assert "per my last email" in prof.banned_phrases
    assert "Writing style file:" in capsys.readouterr().out


def test_per_user_15_message_trainer_adapts_to_any_user_and_resets(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    import io
    import json

    # Verify parsing caps at 15 messages and strips timestamps/prefixes.
    raw_20 = "\n".join(f"[9:{i:02d} PM] You: yo message number {i}" for i in range(1, 21))
    parsed = parse_pasted_messages(raw_20)
    assert len(parsed) == 15
    assert parsed[0] == "yo message number 1"

    # User A (casual lowercase bilingual EN/FR) vs User B (formal English email) in separate homes.
    user_a = tmp_path / "user_a.toml"
    res_a = analyze_messages_into_style(
        "\n".join([
            "yo sounds good see u at 9",
            "ouais parfait merci bcp",
            "haha yeah im down",
            "salut on se parle demain",
            "cool got it thanks",
        ]),
        channel="auto",
        path=user_a,
    )
    assert res_a["trained_count"] == 5
    assert "lowercase" in res_a["voice_summary"]
    assert "bilingual" in res_a["voice_summary"]

    user_b = tmp_path / "user_b.toml"
    res_b = analyze_messages_into_style(
        "\n\n".join([
            "Hi Sam, thanks for sending the slides over before the review meeting tomorrow afternoon. Everything on page four looks solid.",
            "Hello Jordan, please confirm whether the budget numbers for Q3 are final before we send the deck to finance.",
        ]),
        channel="auto",
        sign_off_email="- Jordan",
        path=user_b,
    )
    assert res_b["detected_channel"] == "email"
    assert "standard capitalization" in res_b["voice_summary"]
    assert load_writing_style(user_b).sign_off_email == "- Jordan"

    # Verify Tauri stdin JSON contract + reset cleanly.
    monkeypatch.setenv("OPENDIVE_WRITING_STYLE_PATH", str(user_a))
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"messages_text": "hey\nsounds good\nsee ya", "channel": "chat", "replace_examples": True})))
    assert cli_main(["style", "--train-json-stdin"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["ok"] is True
    assert out_json["trained_count"] == 3
    assert out_json["examples_count"] == 3

    reset_res = reset_writing_style(user_a)
    assert reset_res["examples_count"] == 0
    assert reset_res["sign_off_email"] == ""

