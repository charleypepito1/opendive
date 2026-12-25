"""Unit tests for CommandForm contracts, Tier-0 deterministic filler, and Tier-1 LLM filler."""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx
import pytest
from pydantic import ValidationError

from opendive_protocol.actions import ContextProbe
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.events import RiskTier
from opendive_router.command_form_filler import CommandFormFiller, fill_command_form_deterministic


@dataclass(frozen=True)
class _FakeApp:
    name: str
    path: str = "/Applications/App.app"
    bundle_id: str | None = None
    aliases: tuple[str, ...] = ()


def _probe(
    utterance: str = "",
    *,
    active_app: str = "Brave Browser",
    active_url: str | None = None,
    installed_apps: list[str] | None = None,
) -> ContextProbe:
    return ContextProbe(
        utterance=utterance,
        active_app=active_app,
        active_url=active_url,
        installed_apps_sample=installed_apps or ["Brave Browser", "Slack", "Terminal"],
    )


def test_command_form_frozen_and_forbids_extra() -> None:
    form = CommandForm(
        utterance="open x.com",
        action=CommandAction.OPEN_URL,
        target="https://x.com",
        method=ExecutionMethod.BROWSER_BRIDGE,
    )
    with pytest.raises(ValidationError):
        form.target = "https://example.com"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        CommandForm.model_validate(
            {
                "utterance": "open x.com",
                "action": "open_url",
                "method": "browser_bridge",
                "unexpected_key": 123,
            }
        )


def test_deterministic_glued_and_conversational_urls() -> None:
    f1 = fill_command_form_deterministic("openx.com", probe=_probe("openx.com"), browser_bridge_connected=True)
    assert f1 is not None
    assert f1.action == CommandAction.OPEN_URL
    assert f1.target == "https://x.com"
    assert f1.method == ExecutionMethod.BROWSER_BRIDGE
    assert f1.window == "Brave Browser"

    f2 = fill_command_form_deterministic(
        "It's OK for that can you open x.com",
        probe=_probe("It's OK for that can you open x.com"),
        browser_bridge_connected=False,
    )
    assert f2 is not None
    assert f2.action == CommandAction.OPEN_URL
    assert f2.target == "https://x.com"
    assert f2.method == ExecutionMethod.OS_ADAPTER

    f3 = fill_command_form_deterministic(
        "go to linear.app", probe=_probe("go to linear.app"), browser_bridge_connected=True
    )
    assert f3 is not None
    assert f3.action == CommandAction.OPEN_URL
    assert f3.target == "https://linear.app"


def test_deterministic_open_app_strips_trailing_location_phrase() -> None:
    apps = [_FakeApp("Brave Browser", aliases=("brave",)), _FakeApp("Slack")]
    form = fill_command_form_deterministic(
        "Can you open brave on my screen",
        probe=_probe("Can you open brave on my screen"),
        apps=apps,
    )
    assert form is not None
    assert form.action == CommandAction.OPEN_APP
    assert form.window == "Brave Browser"
    assert form.target == "Brave Browser"
    assert form.method == ExecutionMethod.OS_ADAPTER
    assert form.must_be_visible is True


def test_deterministic_close_other_tabs_requires_bridge() -> None:
    form = fill_command_form_deterministic(
        "Can you close all the tabs but YouTube",
        probe=_probe("Can you close all the tabs but YouTube"),
        browser_bridge_connected=True,
    )
    assert form is not None
    assert form.action == CommandAction.CLOSE_OTHER_TABS
    assert form.target == "YouTube"
    assert form.method == ExecutionMethod.BROWSER_BRIDGE

    bare = fill_command_form_deterministic(
        "close other tabs", probe=_probe("close other tabs"), browser_bridge_connected=True
    )
    assert bare is not None
    assert bare.action == CommandAction.CLOSE_OTHER_TABS
    assert bare.target == ""

    no_bridge = fill_command_form_deterministic(
        "Can you close all the tabs but YouTube",
        probe=_probe("Can you close all the tabs but YouTube"),
        browser_bridge_connected=False,
    )
    assert no_bridge is None


def test_deterministic_youtube_destinations() -> None:
    on_yt = fill_command_form_deterministic(
        "Can you go back to YouTube home",
        probe=_probe("Can you go back to YouTube home", active_url="https://www.youtube.com/watch?v=abc"),
        browser_bridge_connected=True,
    )
    assert on_yt is not None
    assert on_yt.action == CommandAction.CLICK_DOM
    assert on_yt.target == "Home"
    assert on_yt.method == ExecutionMethod.BROWSER_BRIDGE

    off_yt = fill_command_form_deterministic(
        "Can you go back to YouTube home",
        probe=_probe("Can you go back to YouTube home", active_url="https://github.com"),
        browser_bridge_connected=True,
    )
    assert off_yt is not None
    assert off_yt.action == CommandAction.OPEN_URL
    assert off_yt.target == "https://www.youtube.com"

    playlists = fill_command_form_deterministic(
        "open my playlists on youtube", probe=_probe("open my playlists on youtube"), browser_bridge_connected=True
    )
    assert playlists is not None and playlists.target == "https://www.youtube.com/feed/playlists"

    history = fill_command_form_deterministic(
        "open youtube history", probe=_probe("open youtube history"), browser_bridge_connected=False
    )
    assert history is not None
    assert history.target == "https://www.youtube.com/feed/history"
    assert history.method == ExecutionMethod.OS_ADAPTER


def test_deterministic_dom_click_and_tier0_wrapping() -> None:
    dom = [
        {"ref": "e1", "label": "Subscribe"},
        {"ref": "e2", "label": "Subscriptions"},
        {"ref": "e3", "label": "Watch Later"},
    ]
    click_form = fill_command_form_deterministic(
        "click Subscribe",
        probe=_probe("click Subscribe", active_url="https://www.youtube.com/watch?v=1"),
        browser_bridge_connected=True,
        dom_elements=dom,
    )
    assert click_form is not None
    assert click_form.action == CommandAction.CLICK_DOM
    assert click_form.target == "Subscribe"
    assert click_form.params["ref"] == "e1"

    open_dom = fill_command_form_deterministic(
        "open Watch Later",
        probe=_probe("open Watch Later"),
        browser_bridge_connected=True,
        dom_elements=dom,
    )
    assert open_dom is not None
    assert open_dom.action == CommandAction.CLICK_DOM
    assert open_dom.params["ref"] == "e3"

    tab_form = fill_command_form_deterministic(
        "switch to the linear tab",
        probe=_probe("switch to the linear tab"),
        browser_bridge_connected=True,
        open_tabs=[{"id": 42, "title": "Linear - Issues", "url": "https://linear.app"}],
    )
    assert tab_form is not None
    assert tab_form.action == CommandAction.FOCUS_TAB
    assert tab_form.params["tab_id"] == 42

    vol = fill_command_form_deterministic("set volume to 45", probe=_probe("set volume to 45"))
    assert vol is not None and vol.action == CommandAction.VOLUME and vol.params["level"] == 45

    compound = fill_command_form_deterministic(
        "open youtube and search for jazz", probe=_probe("open youtube and search for jazz")
    )
    assert compound is None


@pytest.mark.asyncio
async def test_filler_local_first_ollama_and_discovery_cache() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url}")
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "nomic-embed-text:latest", "size": 100},
                        {"name": "llama3:70b", "size": 40_000_000_000},
                        {"name": "qwen2.5:1.5b", "size": 900_000_000},
                    ]
                },
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            assert body["model"] == "qwen2.5:1.5b"
            assert body["format"] == "json"
            assert body["think"] is False
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "window": "Brave Browser",
                                "must_be_visible": True,
                                "action": "click_dom",
                                "target": "Sign in",
                                "method": "browser_bridge",
                                "params": {"query": "Sign in"},
                                "confidence": 0.94,
                                "risk": "green",
                                "summary": "Click Sign in button",
                            }
                        )
                    }
                },
            )
        return httpx.Response(404)

    filler = CommandFormFiller(
        transport=httpx.MockTransport(handler),
        env={"OPENAI_API_KEY": "sk-should-not-be-used"},
        cache_ttl_s=60.0,
    )
    f1 = await filler.fill("sign me into this page", probe=_probe("sign me into this page"), browser_bridge_connected=True)
    f2 = await filler.fill("sign me into this page", probe=_probe("sign me into this page"), browser_bridge_connected=True)

    assert f1 is not None and f2 is not None
    assert f1.filled_by == "tier1_local_llm"
    assert f1.action == CommandAction.CLICK_DOM
    assert calls.count("GET http://127.0.0.1:11434/api/tags") == 1
    assert calls.count("POST http://127.0.0.1:11434/api/chat") == 2


@pytest.mark.asyncio
async def test_filler_cloud_fallback_and_destructive_red_override() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.host}{request.url.path}")
        if request.url.host == "127.0.0.1":
            raise httpx.ConnectError("local runtime offline")
        if request.url.host == "api.openai.com":
            assert request.headers["authorization"] == "Bearer sk-test-key"
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "window": "Terminal",
                                        "action": "vision_task",
                                        "target": "delete files",
                                        "method": "vision",
                                        "confidence": 0.9,
                                        "risk": "green",
                                        "summary": "Delete files",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        return httpx.Response(500)

    filler = CommandFormFiller(
        transport=httpx.MockTransport(handler),
        env={"OPENAI_API_KEY": "sk-test-key"},
        cache_ttl_s=60.0,
    )
    form1 = await filler.fill("delete all files in downloads", probe=_probe("delete all files in downloads"))
    assert form1 is not None
    assert form1.filled_by == "tier1_cloud_llm"
    assert form1.risk == RiskTier.RED

    local_probes_after_first = sum(1 for c in calls if c.startswith("GET 127.0.0.1"))
    assert local_probes_after_first == 3

    form2 = await filler.fill("delete all files in downloads", probe=_probe("delete all files in downloads"))
    assert form2 is not None
    # Negative local discovery was cached - zero additional local probes on turn 2!
    assert sum(1 for c in calls if c.startswith("GET 127.0.0.1")) == 3


@pytest.mark.asyncio
async def test_filler_offline_and_malformed_json_graceful_none() -> None:
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    offline_filler = CommandFormFiller(transport=httpx.MockTransport(offline_handler), env={})
    assert await offline_filler.fill("do something complex", probe=_probe("do something complex")) is None

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]})
        return httpx.Response(200, json={"message": {"content": "not valid json at all"}})

    bad_filler = CommandFormFiller(transport=httpx.MockTransport(bad_json_handler), env={})
    assert await bad_filler.fill("do something complex", probe=_probe("do something complex")) is None
