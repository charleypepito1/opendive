"""Unit tests for cross-platform default browser detection and user correction persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_os import browser_prefs as bp
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


def test_cross_platform_os_default_browser_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bp, "resolve_default_browser_bundle_id", lambda home=None: "com.brave.browser")
    mac = bp.detect_os_default_browser(platform="darwin")
    assert mac.name == "Brave Browser" and mac.bundle_id == "com.brave.Browser" and mac.source == "os_default"

    monkeypatch.setattr(bp, "_detect_windows_default_browser", lambda: bp.match_browser_spec("ChromeHTML"))
    win = bp.detect_os_default_browser(platform="win32")
    assert win.name == "Google Chrome" and win.source == "os_default"

    monkeypatch.setattr(bp, "_detect_linux_default_browser", lambda: bp.match_browser_spec("firefox.desktop"))
    lin = bp.detect_os_default_browser(platform="linux")
    assert lin.name == "Firefox" and lin.source == "os_default"


def test_save_override_and_clear_reverts_to_os_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefs_path = tmp_path / "user_prefs.json"
    monkeypatch.setattr(bp, "resolve_default_browser_bundle_id", lambda home=None: "com.apple.Safari")

    # Starts on OS default (Safari).
    initial = bp.resolve_effective_browser(prefs_path=prefs_path, platform="darwin")
    assert initial.name == "Safari" and initial.source == "os_default"

    # User corrects to Brave -> saved as user_override.
    saved = bp.save_preferred_browser("brave", prefs_path=prefs_path)
    assert saved.name == "Brave Browser" and saved.bundle_id == "com.brave.Browser" and saved.source == "user_override"
    resolved = bp.resolve_effective_browser(prefs_path=prefs_path, platform="darwin")
    assert resolved == saved

    # Reset clears override and returns OS default again.
    reverted = bp.clear_preferred_browser(prefs_path=prefs_path, platform="darwin")
    assert reverted.name == "Safari" and reverted.source == "os_default"


def test_parse_browser_preference_utterances_and_no_false_positives() -> None:
    for phrase, expected in (
        ("not Safari, use Brave", "Brave Browser"),
        ("use Chrome instead", "Google Chrome"),
        ("no, use Firefox", "Firefox"),
        ("always use Arc", "Arc"),
        ("switch my default browser to Microsoft Edge", "Microsoft Edge"),
        ("open links in Brave from now on", "Brave Browser"),
        ("utilise Brave à la place", "Brave Browser"),
    ):
        parsed = bp.parse_browser_preference_utterance(phrase)
        assert parsed is not None and parsed[0] == "set" and parsed[1] is not None
        assert parsed[1].name == expected, f"Failed on {phrase!r}"

    assert bp.parse_browser_preference_utterance("use my system default browser") == ("reset", None)
    assert bp.parse_browser_preference_utterance("reset my browser preference") == ("reset", None)

    # Normal one-off commands must NOT be treated as permanent browser preference changes.
    for normal in ("open Chrome", "click Play on Brave", "open youtube history", "focus Safari"):
        assert bp.parse_browser_preference_utterance(normal) is None, f"False positive on {normal!r}"


def test_daemon_saves_browser_correction_and_visual_planner_receives_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENDIVE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr("opendive_daemon.self_ui_and_teach.surface_macos_browser", lambda _bid=None: None)

    daemon = HeadlessDaemon(OpenDiveConfig(), config_path=tmp_path / "config.toml")
    out = daemon.on_utterance("not Safari, use Brave")
    assert out.status == "executed"
    assert "Brave Browser" in out.message
    assert bp.resolve_effective_browser(prefs_path=tmp_path / "user_prefs.json").name == "Brave Browser"


@pytest.mark.asyncio
async def test_visual_executor_injects_effective_browser_into_planner_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENDIVE_CONFIG_DIR", str(tmp_path))
    bp.save_preferred_browser("Arc", prefs_path=tmp_path / "user_prefs.json")

    seen_ax: list[str] = []

    class _CaptureAxPlanner:
        async def plan_visual_step(self, _goal: str, **kwargs: Any) -> VisualPlanOutcome:
            seen_ax.append(str(kwargs.get("ax_text") or ""))
            step = VisualPlanStep(action="done", text="ok")
            return VisualPlanOutcome(step=step, steps=(step,), provider="test", model="test", latency_ms=1.0)

    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    frame = Image.new("RGB", (1000, 600), (20, 20, 20))
    res = await VisualActionExecutor(
        visual_planner=_CaptureAxPlanner(),  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: _vt.CapturedWindow(image=frame, window_bounds=bounds, backend="test"),
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("open github", ContextProbe(utterance="open github", active_app="Finder"), max_steps=2)

    assert res.status == "ok"
    assert any("Default Browser: Arc" in ax for ax in seen_ax)
