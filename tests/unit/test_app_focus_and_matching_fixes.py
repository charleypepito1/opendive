"""Regression tests for wrong-app fuzzy launches (Maps/Home) and repeated focus_app loops."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal, cast

from opendive_daemon.noca_controls import CompactStepLedger, action_signature
from opendive_daemon.v36_runtime_wiring import execute_app_switch_action
from opendive_daemon.visual_actions import build_screen_diagnosis_note
from opendive_os.app_index import AppIndex
from opendive_os.base import ActiveWindowInfo, AdapterResult, AppEntry
from opendive_os.macos_apps import _app_name_word_match


def test_app_index_rejects_unrelated_short_fuzzy_launches() -> None:
    apps = [
        AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app", aliases=("brave",)),
        AppEntry(name="Safari", path="/System/Applications/Safari.app"),
        AppEntry(name="Spotify", path="/Applications/Spotify.app"),
        AppEntry(name="Maps", path="/System/Applications/Maps.app"),
        AppEntry(name="Home", path="/System/Applications/Home.app"),
        AppEntry(name="Time Machine", path="/System/Applications/Time Machine.app"),
        AppEntry(name="Screenshot", path="/System/Applications/Utilities/Screenshot.app"),
        AppEntry(name="App Store", path="/System/Applications/App Store.app"),
    ]
    idx = AppIndex(apps)

    # Unrelated strings must NEVER launch Maps, Home, Time Machine, or Screenshot.
    assert idx.match("Chrome", min_score=76.0) is None
    assert idx.match("Google Maps", min_score=76.0) is None
    assert idx.match("mac", min_score=76.0) is None
    assert idx.match("Screen", min_score=76.0) is None
    assert idx.match("App", min_score=76.0) is None

    # Legitimate exact names, aliases, and close typos still match.
    assert idx.match("Brave", min_score=88.0) is not None
    assert idx.match("Maps", min_score=88.0) is not None
    m_typo = idx.match("Spottify", min_score=80.0)
    assert m_typo is not None and m_typo.entry.name == "Spotify"


def test_macos_running_app_word_match_rejects_substrings() -> None:
    assert _app_name_word_match("brave", "brave browser") is True
    assert _app_name_word_match("google maps", "maps") is False
    assert _app_name_word_match("activity monitor", "tv") is False
    assert _app_name_word_match("whatsapp", "app") is False
    assert _app_name_word_match("chrome", "home") is False


def test_focus_app_short_circuits_when_already_frontmost_and_blocks_loops() -> None:
    class _FrontAdapter:
        os_name: Literal["darwin"] = "darwin"

        def __init__(self) -> None:
            self.focus_calls = 0
            self.open_calls = 0

        def get_active_window(self) -> ActiveWindowInfo:
            return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name="Brave Browser")

        def focus_app(self, app_name: str) -> AdapterResult:
            self.focus_calls += 1
            return AdapterResult(ok=True, message=f"Focused {app_name}")

        def open_app(self, app_name_or_path: str) -> AdapterResult:
            self.open_calls += 1
            return AdapterResult(ok=True, message=f"Opened {app_name_or_path}")

    adapter = _FrontAdapter()
    ok, msg = execute_app_switch_action("focus_app", "Brave", adapter)
    assert ok is True
    assert "already focused" in msg.lower()
    assert adapter.focus_calls == 0
    assert adapter.open_calls == 0

    diag = build_screen_diagnosis_note(action="focus_app", desc=msg, changed=False, goal="Click target")
    assert diag is not None
    assert "APP ALREADY FOCUSED" in diag
    assert "Do NOT call focus_app again" in diag

    # Ledger canonicalizes "Brave" and "Brave Browser" and blocks the 2nd redundant focus immediately.
    ledger = CompactStepLedger()
    s1 = SimpleNamespace(action="focus_app", text="Brave", label="Brave")
    s2 = SimpleNamespace(action="focus_app", text="Brave Browser", label="Brave Browser")
    assert action_signature(s1) == action_signature(s2) == "focus_app:brave"
    assert ledger.check_repeated_action_pivot(s1) is None
    ledger.record(step_index=1, obs_id="s1", action="focus_app", label="Brave", outcome=msg, changed=False, sig=action_signature(s1))
    pivot = ledger.check_repeated_action_pivot(s2)
    assert pivot is not None
    assert "Do NOT call focus_app" in pivot


def test_visual_planner_fast_cloud_timeout_and_short_keepalive() -> None:
    from opendive_mcp.fast_vision import create_pooled_async_client
    from opendive_mcp.visual_planner import VisualPlannerClient
    from opendive_mcp.visual_schema import VisionEndpoint

    gem = VisionEndpoint("gemini", "gemini-helium", "https://example.test/v1", "k", "gemini_native")
    oll = VisionEndpoint("ollama", "qwen3-vl", "http://127.0.0.1:11434/v1/chat/completions", None, "ollama")
    assert VisualPlannerClient(gem).timeout_s == 14.0
    assert VisualPlannerClient(oll).timeout_s == 35.0
    client = create_pooled_async_client(timeout_s=14.0)
    assert client.timeout.connect == 4.0
    assert client.timeout.read == 14.0


def test_open_windows_marks_frontmost_and_gbuffer_filters_macos_menubar() -> None:
    import sys

    from PIL import Image, ImageDraw

    from opendive_daemon.desktop_gbuffer import DesktopGBuffer
    from opendive_daemon.gbuffer_live import format_gbuffer_for_vlm
    from opendive_daemon.local_visual_tracker import (
        extract_visual_target_template,
        match_visual_template,
    )
    from opendive_daemon.v36_runtime_wiring import format_open_windows_context
    from opendive_mcp.vision_tier3 import letterbox_pad_image
    from opendive_protocol.events import ScreenRect

    class _WinAdapter:
        def get_active_window(self) -> ActiveWindowInfo:
            return ActiveWindowInfo(os_name="darwin", session_type="aqua", app_name="Brave Browser")

        def list_open_windows(self) -> list[str]:
            return ["Brave Browser", "Terminal"]

    ctx = format_open_windows_context(_WinAdapter())
    assert "Brave Browser [FRONTMOST - ALREADY FOCUSED]" in ctx

    gb = DesktopGBuffer()
    gb.update_from_sources(
        app_id="Brave Browser",
        open_windows=["Brave Browser"],
        ocr_elements=(
            {"id": "o1", "label": "Window", "role": "text", "rect": {"x": 280, "y": 4, "width": 50, "height": 16}},
            {"id": "o2", "label": "Remaining 30", "role": "text", "rect": {"x": 660, "y": 140, "width": 120, "height": 28}},
        ),
    )
    img = Image.new("RGB", (1440, 900), (43, 135, 209))
    _, tx = letterbox_pad_image(img, canvas_size=1024, window_bounds=ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0))
    rendered = format_gbuffer_for_vlm(cast(Any, _WinAdapter()), gb, transform=tx)
    assert "Remaining 30" in rendered
    if sys.platform == "darwin":
        assert '"Window"' not in rendered

    # Self-calibrating tracker locks onto Target #2 even when start-screen title text disappears around Target #1.
    bounds = ScreenRect(x=0.0, y=0.0, width=1440.0, height=900.0)
    before = Image.new("RGB", (1440, 900), (43, 135, 209))
    d1 = ImageDraw.Draw(before)
    d1.rectangle((560, 310, 880, 355), fill=(255, 255, 255))  # Start-screen title above target
    d1.rectangle((520, 515, 920, 545), fill=(240, 240, 240))  # Start-screen subtitle below target
    for r, col in ((40, (255, 255, 255)), (27, (43, 135, 209)), (14, (255, 255, 255))):
        d1.ellipse((720 - r, 450 - r, 720 + r, 450 + r), fill=col)

    after = Image.new("RGB", (1440, 900), (43, 135, 209))
    d2 = ImageDraw.Draw(after)
    for r, col in ((40, (255, 255, 255)), (27, (43, 135, 209)), (14, (255, 255, 255))):
        d2.ellipse((1040 - r, 580 - r, 1040 + r, 580 + r), fill=col)

    tpl = extract_visual_target_template(label="target", app_id="brave", before_img=before, after_img=after, logical_xy=(720.0, 450.0), window_bounds=bounds)
    assert tpl is not None
    m = match_visual_template(after, tpl, window_bounds=bounds)
    assert m.matched is True
    assert abs(m.center_xy[0] - 1040.0) <= 5.0
    assert abs(m.center_xy[1] - 580.0) <= 5.0
