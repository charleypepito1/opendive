"""Regression tests for pre-retry screen diagnosis, Browser Bridge turbo open_url, and pivot budget."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

from opendive_daemon.visual_executor import VisualActionExecutor
from opendive_mcp import vision_tier3 as _vt
from opendive_mcp.visual_planner import VisualPlanOutcome, VisualPlanStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ScreenRect


class _SpyPlanner:
    def __init__(self, batches: list[tuple[VisualPlanStep, ...]]) -> None:
        self._batches = list(batches)
        self.histories: list[list[str]] = []
        self.ax_texts: list[str] = []

    async def plan_visual_step(self, _goal: str, **kwargs: Any) -> VisualPlanOutcome:
        self.histories.append(list(kwargs.get("history") or []))
        self.ax_texts.append(str(kwargs.get("ax_text") or ""))
        steps = self._batches.pop(0) if self._batches else (VisualPlanStep(action="done", text="done"),)
        return VisualPlanOutcome(step=steps[0], steps=steps, provider="test", model="test", latency_ms=1.0)


class _FakeBrowserBridge:
    is_connected = True

    def __init__(self, tab_seq: list[tuple[str, str]]) -> None:
        self._tabs = list(tab_seq)
        self.opened_urls: list[str] = []

    async def call(self, method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if method == "get_active_tab":
            title, url = self._tabs.pop(0) if len(self._tabs) > 1 else self._tabs[0]
            return {"title": title, "url": url}
        if method == "open_url":
            self.opened_urls.append(str(params.get("url") or ""))
            return {"ok": True}
        return {"ok": True}


@pytest.mark.asyncio
async def test_visual_executor_uses_browser_bridge_for_open_url_and_injects_live_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.visual_actions.surface_macos_browser", lambda *_a, **_kw: None)
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    f1 = Image.new("RGB", (1000, 600), (20, 20, 20))
    f2 = Image.new("RGB", (1000, 600), (200, 200, 200))
    frames = [f1, f2, f2]
    bridge = _FakeBrowserBridge(
        [
            ("New Tab", "brave://newtab"),
            ("Watch History - YouTube", "https://www.youtube.com/feed/history"),
            ("Watch History - YouTube", "https://www.youtube.com/feed/history"),
        ]
    )
    planner = _SpyPlanner(
        [
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            (VisualPlanStep(action="done", text="On YouTube History"),),
        ]
    )
    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        browser_bridge=bridge,
        capture_fn=lambda _: _vt.CapturedWindow(image=frames.pop(0) if frames else f2, window_bounds=bounds, backend="test"),
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("open youtube history", ContextProbe(utterance="open youtube history", active_app="Brave Browser"), max_steps=4)

    assert res.status == "ok" and res.message == "On YouTube History"
    assert bridge.opened_urls == ["https://www.youtube.com/feed/history"]
    assert any("https://www.youtube.com/feed/history" in ax for ax in planner.ax_texts)


@pytest.mark.asyncio
async def test_google_search_detour_emits_screen_diagnosis_before_retry() -> None:
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    f_start = Image.new("RGB", (1000, 600), (30, 30, 30))
    f_google = Image.new("RGB", (1000, 600), (240, 240, 240))
    f_yt = Image.new("RGB", (1000, 600), (80, 20, 20))
    frames = [f_start, f_google, f_google, f_yt]
    bridge = _FakeBrowserBridge(
        [
            ("New Tab", "brave://newtab"),
            ("youtube feed history - Google Search", "https://www.google.com/search?q=youtube+feed+history"),
            ("youtube feed history - Google Search", "https://www.google.com/search?q=youtube+feed+history"),
            ("Watch History - YouTube", "https://www.youtube.com/feed/history"),
        ]
    )
    planner = _SpyPlanner(
        [
            (VisualPlanStep(action="type", text="youtube feed history", submit=True, label="Address bar"),),
            (
                VisualPlanStep(action="click", x=300.0, y=280.0, label="Watch History - YouTube result"),
                VisualPlanStep(action="done", text="Clicked YouTube Watch History from search"),
            ),
        ]
    )
    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        browser_bridge=bridge,
        capture_fn=lambda _: _vt.CapturedWindow(image=frames.pop(0) if frames else f_yt, window_bounds=bounds, backend="test"),
        action_runner=lambda step, **_: (True, f"{step.action} {step.text or step.label}"),
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("open youtube history", ContextProbe(utterance="open youtube history", active_app="Brave Browser"), max_steps=4)

    assert res.status == "ok" and res.message == "Clicked YouTube Watch History from search"
    assert any("SCREEN DIAGNOSIS" in h and "google.com/search" in h for h in planner.histories[1])


@pytest.mark.asyncio
async def test_blocked_strategy_pivot_does_not_burn_max_steps_budget() -> None:
    """With max_steps=4, 2 open_url attempts + 1 blocked pivot turn still leaves 2 full execution steps to finish."""
    bounds = ScreenRect(x=0.0, y=0.0, width=1000.0, height=600.0)
    unchanged = Image.new("RGB", (1000, 600), (25, 25, 30))
    loaded = Image.new("RGB", (1000, 600), (210, 210, 210))
    playing = Image.new("RGB", (1000, 600), (180, 60, 40))
    frames = [unchanged, unchanged, unchanged, unchanged, unchanged, unchanged, loaded, playing]
    planner = _SpyPlanner(
        [
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            # Turn 3: blocked repeat -> pivot_blocked=True -> must NOT consume step_idx 3!
            (VisualPlanStep(action="open_url", text="https://www.youtube.com/feed/history"),),
            # Turn 4 (step_idx=3): pivots to focus_app
            (VisualPlanStep(action="focus_app", text="Brave Browser", label="Brave Browser"),),
            # Turn 5 (step_idx=4 <= max_steps=4!): clicks video and finishes instead of hitting max_steps_exhausted!
            (
                VisualPlanStep(action="click", x=300.0, y=300.0, label="Latest video"),
                VisualPlanStep(action="done", text="Recovered within step budget"),
            ),
        ]
    )
    res = await VisualActionExecutor(
        visual_planner=planner,  # type: ignore[arg-type]
        config=OpenDiveConfig(),
        capture_fn=lambda _: _vt.CapturedWindow(image=frames.pop(0) if frames else loaded, window_bounds=bounds, backend="test"),
        action_runner=lambda step, **_: (True, f"{step.action} {step.text or step.label}"),
        max_recrop_retries=0,
        batch_delay_s=0.0,
        step_delay_s=0.0,
    ).run("open youtube", ContextProbe(utterance="open youtube", active_app="Finder"), max_steps=4)

    assert res.status == "ok" and res.message == "Recovered within step budget"


def test_surface_macos_browser_uses_zero_tcc_appkit_and_resolved_mixed_case_bundle_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import sys

    from opendive_os import macos_apps as ma
    from opendive_os import tab_switcher as ts

    activated: list[tuple[str | None, str | None]] = []
    spawned: list[list[str]] = []

    def _fake_activate(*, bundle_id: str | None = None, app_name: str | None = None) -> str | None:
        activated.append((bundle_id, app_name))
        return "com.brave.Browser"

    def _fake_run(argv: list[str], **_kw: Any) -> Any:
        spawned.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ma, "activate_macos_running_app", _fake_activate)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    ts.surface_macos_browser("com.brave.browser")
    assert activated[0] == ("com.brave.browser", None)
    assert spawned == [["open", "-b", "com.brave.Browser"]]
    assert not any(cmd[0] == "osascript" for cmd in spawned)


def test_macos_get_active_window_falls_back_to_zero_tcc_frontmost_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from opendive_os import macos as mac_mod

    adapter = mac_mod.MacOSAdapter()
    monkeypatch.setattr(
        adapter,
        "_run",
        lambda _argv, timeout=1.0: (subprocess.CompletedProcess(["osascript"], 1, "", "denied"), None),
    )
    monkeypatch.setattr(mac_mod, "frontmost_macos_app_name", lambda: "Brave Browser")

    info = adapter.get_active_window()
    assert info.app_name == "Brave Browser"


def test_natural_spoken_multi_step_and_web_nav_skip_blind_system1() -> None:
    from opendive_daemon.fastpath_guards import (
        decompose_multi_step_plan,
        is_multi_step_goal,
        should_skip_system1,
    )

    assert is_multi_step_goal("open youtube, my history, and the latest video I watched") is True
    assert len(decompose_multi_step_plan("open youtube, my history, and the latest video I watched")) == 3
    assert is_multi_step_goal("open youtube and then the latest video") is True
    assert should_skip_system1("open my youtube watch history", ax_coverage_ratio=1.0, element_count=50) is True
    assert should_skip_system1("play the latest video on youtube", ax_coverage_ratio=1.0, element_count=50) is True
    # Single-step non-web commands still allowed in System-1
    assert is_multi_step_goal("search cats and dogs") is False
    assert is_multi_step_goal("open Barnes and Noble") is False
    assert should_skip_system1("click Play", ax_coverage_ratio=1.0, element_count=50) is False


@pytest.mark.asyncio
async def test_system1_rejects_hallucinated_unrequested_safari_open_app() -> None:
    from opendive_daemon.desktop_gbuffer import DesktopGBuffer
    from opendive_daemon.v37_runtime_wiring import try_system1_grounded_stage
    from opendive_mcp.system1_grounded_planner import GroundedDecision
    from opendive_os.native_ocr import OcrElement

    gbuffer = DesktopGBuffer()
    snap = gbuffer.update_from_sources(
        app_id="Dashboard",
        window_title="Dashboard",
        open_windows=["Dashboard", "Brave Browser"],
        ocr_elements=(OcrElement(text="Chat", x=20.0, y=20.0, width=60.0, height=20.0, confidence=0.99),),
    )

    class _HallucinatingSys1:
        async def plan(self, *_a: Any, **_kw: Any) -> GroundedDecision:
            return GroundedDecision(decision="open_app", action_arg="Safari", label="Safari")

    opened: list[str] = []

    class _SpyAdapter:
        def open_app(self, name: str) -> Any:
            opened.append(name)
            return type("R", (), {"ok": True, "message": f"Opened {name}"})()

        def get_active_window(self) -> Any:
            return type("W", (), {"app_name": "Dashboard", "window_title": "Dashboard", "url": None})()

    # Must reject unrequested 'Safari' when user asked about YouTube history -> hands off to Vision!
    res, esc = await try_system1_grounded_stage(
        "open my youtube history",
        ContextProbe(utterance="open my youtube history", active_app="Dashboard"),
        gbuffer=gbuffer,
        snap=snap,
        config=OpenDiveConfig(),
        adapter=_SpyAdapter(),  # type: ignore[arg-type]
        system1_planner=_HallucinatingSys1(),  # type: ignore[arg-type]
    )
    assert res is None and esc is None
    assert opened == []
