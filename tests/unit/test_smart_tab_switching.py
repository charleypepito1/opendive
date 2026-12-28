"""Unit tests for smart tab switching, existing-tab reuse, and clarification fast-path replies."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest

from opendive_daemon.form_executor import try_execute_fastpath_via_bridge
from opendive_daemon.self_ui_and_teach import resolve_pending_question_reply
from opendive_daemon.tab_actions import (
    is_bare_site_open,
    open_or_focus_site_via_bridge,
    switch_tab_via_bridge,
)
from opendive_protocol.actions import ActionKind, ContextProbe
from opendive_protocol.config import OpenDiveConfig, SafetyConfig
from opendive_router.parametric_fastpath import match_parametric


class _FakeBridge:
    def __init__(self, tabs: list[dict[str, Any]], *, legacy_query_only: bool = False) -> None:
        self.is_connected = True
        self.tabs = [dict(t) for t in tabs]
        self.legacy_query_only = legacy_query_only
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, method: str, params: dict[str, Any] | None = None, **_kwargs: Any) -> dict[str, Any]:
        p = dict(params or {})
        self.calls.append((method, p))
        if method == "list_tabs":
            return {"tabs": [dict(t) for t in self.tabs]}
        if method == "focus_tab":
            hit = None
            if not self.legacy_query_only and isinstance(p.get("tabId"), int):
                hit = next((t for t in self.tabs if t["id"] == p["tabId"]), None)
            if hit is None:
                q = str(p.get("query") or "").strip().lower()
                hit = next((t for t in self.tabs if q in t["title"].lower() or q in t["url"].lower()), None)
            if hit is None:
                return {"focused": False}
            for t in self.tabs:
                t["active"] = (t["id"] == hit["id"])
            return {"focused": True, "title": hit["title"], "url": hit["url"], "tab": dict(hit)}
        if method == "open_url":
            new_tab = {"id": 999, "windowId": 1, "active": True, "title": "", "url": p["url"]}
            for t in self.tabs:
                t["active"] = False
            self.tabs.append(new_tab)
            return {"opened": True, "id": 999, "url": p["url"], "tab": new_tab}
        return {"ok": True}


@pytest.mark.parametrize(
    ("utterance", "expected_cmd", "expected_target", "expected_other"),
    [
        ("switch tab", "next_tab", "next_tab", False),
        ("switch tabs", "next_tab", "next_tab", False),
        ("the other tab", "next_tab", "next_tab", False),
        ("no the other tab", "next_tab", "next_tab", False),
        ("no, switch tab", "next_tab", "next_tab", False),
        ("switch to the other tab", "next_tab", "next_tab", False),
        ("previous tab", "prev_tab", "prev_tab", False),
        ("the other youtube tab", "focus_tab", "youtube", True),
        ("no the other youtube tab", "focus_tab", "youtube", True),
        ("switch to the other youtube tab", "focus_tab", "youtube", True),
        ("open the youtube tab", "focus_tab", "youtube", False),
    ],
)
def test_parametric_tab_switching_phrases(
    utterance: str, expected_cmd: str, expected_target: str, expected_other: bool
) -> None:
    plan = match_parametric(utterance)
    assert plan is not None, f"Expected deterministic fast-path plan for {utterance!r}"
    step = plan.steps[0]
    assert step.params.get("command") == expected_cmd
    assert step.target.lower() == expected_target
    assert bool(step.params.get("prefer_other", False)) is expected_other


def test_is_bare_site_open_respects_new_tab_and_deep_links() -> None:
    assert is_bare_site_open("https://www.youtube.com", "open youtube") == "youtube.com"
    assert is_bare_site_open("https://www.youtube.com/", "can you open youtube") == "youtube.com"
    assert is_bare_site_open("https://www.youtube.com", "open youtube in a new tab") is None
    assert is_bare_site_open("https://www.youtube.com/results?search_query=lofi", "search youtube for lofi") is None


@pytest.mark.asyncio
async def test_open_youtube_reuses_existing_tab_instead_of_opening_duplicate() -> None:
    bridge = _FakeBridge(
        [
            {"id": 1, "windowId": 1, "active": True, "title": "GitHub", "url": "https://github.com"},
            {"id": 2, "windowId": 1, "active": False, "title": "Lofi Beats - YouTube", "url": "https://www.youtube.com/watch?v=abc"},
        ]
    )
    res = await open_or_focus_site_via_bridge(
        bridge,
        url="https://www.youtube.com",
        utterance="open youtube",
        safety=SafetyConfig(),
        probe=ContextProbe(utterance="open youtube", active_app="Brave Browser"),
        must_be_visible=False,
    )
    assert res is not None and res[0] is True
    assert "Lofi Beats" in res[1]
    assert not any(m == "open_url" for m, _ in bridge.calls), "must reuse open YouTube tab instead of creating duplicate"
    assert bridge.tabs[1]["active"] is True


@pytest.mark.asyncio
async def test_switch_tab_and_other_youtube_tab_work_even_on_legacy_extension() -> None:
    tabs = [
        {"id": 10, "windowId": 1, "active": True, "title": "Home - YouTube", "url": "https://www.youtube.com/"},
        {"id": 11, "windowId": 1, "active": False, "title": "Chess Match - YouTube", "url": "https://www.youtube.com/watch?v=xyz"},
    ]
    bridge = _FakeBridge(tabs, legacy_query_only=True)
    probe = ContextProbe(utterance="no the other youtube tab", active_app="Brave Browser")

    # 1) "no the other youtube tab" switches away from active YouTube tab 10 -> inactive YouTube tab 11.
    res = await switch_tab_via_bridge(
        bridge, query="youtube", prefer_other=True, safety=SafetyConfig(), probe=probe, must_be_visible=False,
    )
    assert res is not None and res[0] is True
    assert "Chess Match" in res[1]
    assert bridge.tabs[1]["active"] is True

    # 2) "switch tab" (next_tab) switches cleanly from tab 11 -> tab 10.
    res2 = await switch_tab_via_bridge(
        bridge, command="next_tab", safety=SafetyConfig(), probe=probe, must_be_visible=False,
    )
    assert res2 is not None and res2[0] is True
    assert bridge.tabs[0]["active"] is True


def test_fastpath_bridge_and_clarification_reply_dispatch_switch_tab_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("opendive_daemon.tab_actions.surface_macos_browser", lambda *_a, **_kw: None)
    tabs = [
        {"id": 21, "windowId": 1, "active": True, "title": "Tab A", "url": "https://a.example.com/"},
        {"id": 22, "windowId": 1, "active": False, "title": "Tab B", "url": "https://b.example.com/"},
    ]
    bridge = _FakeBridge(tabs)
    daemon = SimpleNamespace(
        dry_run=False,
        config=OpenDiveConfig(),
        agent_loop=SimpleNamespace(browser_bridge=bridge),
    )
    plan = match_parametric("no the other tab")
    assert plan is not None and plan.steps[0].kind == ActionKind.WINDOW_MANAGE
    out = try_execute_fastpath_via_bridge(daemon, plan, ContextProbe(utterance="no the other tab"))  # type: ignore[arg-type]
    assert out is not None and out.ok is True
    assert bridge.tabs[1]["active"] is True

    # Replying "switch tab" to a pending ask_user question MUST NOT set skip_fastpath=True.
    pq = SimpleNamespace(mode="clarify", original_goal="open youtube", question="Which tab?", options=(), asked_at=time.monotonic())
    disp, next_text, skip_fp = resolve_pending_question_reply(
        daemon, pq, "switch tab", ContextProbe(utterance="switch tab"), stt_ms=0.0, started=time.perf_counter(),  # type: ignore[arg-type]
    )
    assert disp is None
    assert next_text == "switch tab"
    assert skip_fp is False
