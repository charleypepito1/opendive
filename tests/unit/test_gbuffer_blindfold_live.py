"""Unit tests for F02: Blindfold enforcement in G-Buffer warm-start, ring sync, freshness, and Direct-Hit."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.direct_hit_resolver import DirectHitResolver
from opendive_daemon.v37_runtime_wiring import (
    _snapshot_is_fresh,
    attach_gbuffer_to_ring,
    refresh_desktop_gbuffer,
    try_direct_hit_stage,
)
from opendive_daemon.v38_overlay_feedback import start_speculative_gbuffer_refresh
from opendive_os import ActiveWindowInfo
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig


class _StubRing:
    def __init__(self) -> None:
        self.observers: list[Any] = []

    def add_observer(self, cb: Any) -> None:
        self.observers.append(cb)

    def remove_observer(self, cb: Any) -> None:
        if cb in self.observers:
            self.observers.remove(cb)


def _dummy_uia_node(name: str = "Save") -> Any:
    return SimpleNamespace(
        id="n1",
        name=name,
        automation_id="btn-save",
        control_type=50000,
        bounds=(40.0, 40.0, 90.0, 32.0),
        is_enabled=True,
        is_password=False,
        supports_invoke=False,
    )


@pytest.mark.parametrize(
    ("app_name", "title", "url"),
    [
        ("1Password", "Vault", None),
        ("Google Chrome", "Account Summary", "https://chase.com"),
    ],
)
def test_warm_start_and_refresh_block_live_blindfold_without_scraping(
    app_name: str,
    title: str,
    url: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    gbuffer = DesktopGBuffer()
    gbuffer.update_from_sources(app_id="Notepad", window_title="Notes", uia_nodes=(_dummy_uia_node(),), now=time.monotonic())
    assert len(gbuffer.snapshot().elements) == 1

    adapter = Mock()
    adapter.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", app_name, title, url=url)
    rpc = Mock()
    ocr_spy = Mock()
    refresh_spy = Mock()
    monkeypatch.setattr("opendive_daemon.v37_runtime_wiring.scan_screen_native_ocr", ocr_spy)

    # 1. Speculative warm-start with probe=None must resolve live window & purge without scraping.
    t = start_speculative_gbuffer_refresh(
        gbuffer,
        None,
        config=OpenDiveConfig(),
        adapter=adapter,
        win_native_rpc=rpc,
        refresh_fn=refresh_spy,
    )
    assert t is None
    refresh_spy.assert_not_called()
    rpc.uia_snapshot.assert_not_called()
    ocr_spy.assert_not_called()
    assert gbuffer.snapshot().elements == ()

    # 2. Direct refresh_desktop_gbuffer with empty ContextProbe also checks live window & blocks.
    snap = refresh_desktop_gbuffer(
        gbuffer,
        ContextProbe(utterance=""),
        config=OpenDiveConfig(),
        adapter=adapter,
        win_native_rpc=rpc,
    )
    rpc.uia_snapshot.assert_not_called()
    ocr_spy.assert_not_called()
    assert snap.elements == ()


def test_ring_sync_forwards_url_and_etld_to_blindfold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    for entry in (
        SimpleNamespace(app_id="Google Chrome", window_title="Summary", url="https://chase.com", etld_plus_1="chase.com"),
        SimpleNamespace(app_id="Google Chrome", window_title="Summary", url="", etld_plus_1="wellsfargo.com"),
    ):
        gbuffer = DesktopGBuffer()
        gbuffer.update_from_sources(app_id="Notepad", window_title="Notes", uia_nodes=(_dummy_uia_node(),), now=time.monotonic())
        ring = _StubRing()
        rpc = Mock()
        ocr_spy = Mock()
        monkeypatch.setattr("opendive_daemon.v37_runtime_wiring.scan_screen_native_ocr", ocr_spy)
        adapter = Mock()
        adapter.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Google Chrome", entry.window_title, url=None)

        unsub = attach_gbuffer_to_ring(ring, gbuffer, config=OpenDiveConfig(), adapter=adapter, win_native_rpc=rpc)
        try:
            assert len(ring.observers) == 1
            ring.observers[0](entry)
            # Wait briefly for worker thread to finish.
            deadline = time.monotonic() + 2.0
            while gbuffer.snapshot().elements and time.monotonic() < deadline:
                time.sleep(0.01)
            assert gbuffer.snapshot().elements == ()
            rpc.uia_snapshot.assert_not_called()
            ocr_spy.assert_not_called()
        finally:
            unsub()


def test_warm_start_populates_live_app_and_empty_app_snapshot_is_never_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENDIVE_TEST_MODE", raising=False)
    gbuffer = DesktopGBuffer()
    gbuffer.update_from_sources(app_id="", window_title="", uia_nodes=(_dummy_uia_node(),), now=100.0)
    assert _snapshot_is_fresh(gbuffer.snapshot(), "Notepad", 100.2) is False
    assert _snapshot_is_fresh(gbuffer.snapshot(), "", 100.2) is True

    adapter = Mock()
    adapter.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Notepad", "Draft.txt")
    adapter.list_open_windows.return_value = ["Draft.txt"]
    rpc = Mock()
    rpc.uia_snapshot.return_value = SimpleNamespace(ok=True, nodes=(_dummy_uia_node("Save"),))
    monkeypatch.setattr(
        "opendive_daemon.v37_runtime_wiring.scan_screen_native_ocr",
        lambda **_kw: SimpleNamespace(ok=True, elements=()),
    )
    snap = refresh_desktop_gbuffer(
        gbuffer,
        ContextProbe(utterance=""),
        config=OpenDiveConfig(),
        adapter=adapter,
        win_native_rpc=rpc,
    )
    assert snap.app_id == "Notepad"
    assert snap.window_title == "Draft.txt"


def test_direct_hit_rechecks_live_blindfold_before_click_and_purges_gbuffer() -> None:
    gbuffer = DesktopGBuffer()
    gbuffer.update_from_sources(
        app_id="Notepad",
        window_title="Untitled",
        uia_nodes=(_dummy_uia_node("Save"),),
        now=time.monotonic(),
    )
    assert len(gbuffer.snapshot().elements) == 1

    adapter = Mock()
    adapter.get_active_window.return_value = ActiveWindowInfo("darwin", "aqua", "Bitwarden", "Vault")
    click_spy = Mock()
    notepad_probe = ContextProbe(utterance="click Save", active_app="Notepad", active_window_title="Untitled")

    res, esc = asyncio.run(
        try_direct_hit_stage(
            "click Save",
            notepad_probe,
            gbuffer=gbuffer,
            resolver=DirectHitResolver(),
            config=OpenDiveConfig(),
            adapter=adapter,
            click_fn=click_spy,
        )
    )
    assert esc is None
    assert res is not None and res.status == "blocked"
    assert "blindfold" in res.message.lower()
    click_spy.assert_not_called()
    assert gbuffer.snapshot().elements == ()
