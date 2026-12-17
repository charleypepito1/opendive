"""Regression tests for glued domain fast-path ('openx.com') & BrowserBridge status/token sync."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import websockets
from websockets.typing import Origin

from opendive_daemon.browser_bridge import DEFAULT_EXTENSION_ID, BrowserBridgeServer
from opendive_router.parametric_fastpath import match_parametric


@pytest.mark.parametrize(
    ("utterance", "expected_url"),
    [
        ("openx.com", "https://x.com"),
        ("open x.com", "https://x.com"),
        ("open x", "https://x.com"),
        ("Can you open x.com?", "https://x.com"),
        ("openyoutube.com", "https://www.youtube.com"),
        ("open linear.app", "https://linear.app"),
        ("go to docs.rs", None),
        ("go to github.com/charleypepito1/opendive", "https://github.com/charleypepito1/opendive"),
    ],
)
def test_parametric_fastpath_opens_x_glued_and_generic_domains(
    utterance: str, expected_url: str | None
) -> None:
    plan = match_parametric(utterance)
    if expected_url is None:
        assert plan is None
        return
    assert plan is not None
    assert plan.steps[0].target == expected_url


@pytest.mark.asyncio
async def test_browser_bridge_fires_on_status_change_for_connect_and_disconnect(
    tmp_path: Path,
) -> None:
    seen: list[bool] = []
    bridge = BrowserBridgeServer(
        port=0,
        token_path=tmp_path / "browser_bridge_token",
        auth_timeout_s=1.0,
        on_status_change=seen.append,
    )
    port = await bridge.start()
    try:
        url = f"ws://127.0.0.1:{port}/browser"
        async with websockets.connect(
            url, origin=Origin(f"chrome-extension://{DEFAULT_EXTENSION_ID}")
        ) as ws:
            await ws.send(json.dumps({"type": "auth_hello", "token": bridge.pairing_token}))
            ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert ack["ok"] is True
            assert bridge.is_connected is True
            assert seen == [True]
        for _ in range(20):
            if seen == [True, False]:
                break
            await asyncio.sleep(0.02)
        assert seen == [True, False]
    finally:
        await bridge.stop()


def test_rust_resolve_browser_token_dir_reads_dotenv_cache_dir() -> None:
    lib_rs = (
        Path(__file__).resolve().parents[2]
        / "apps"
        / "overlay-tauri"
        / "src-tauri"
        / "src"
        / "lib.rs"
    ).read_text(encoding="utf-8")
    assert 'strip_prefix("OPENDIVE_CACHE_DIR=")' in lib_rs


def test_resolve_default_browser_bundle_id_reads_launchservices_plist(tmp_path: Path) -> None:
    import plistlib

    from opendive_os.tab_switcher import resolve_default_browser_bundle_id

    plist_file = (
        tmp_path
        / "Library"
        / "Preferences"
        / "com.apple.LaunchServices"
        / "com.apple.launchservices.secure.plist"
    )
    plist_file.parent.mkdir(parents=True)
    plist_file.write_bytes(
        plistlib.dumps(
            {
                "LSHandlers": [
                    {"LSHandlerURLScheme": "https", "LSHandlerRoleAll": "com.brave.browser"},
                    {"LSHandlerURLScheme": "http", "LSHandlerRoleAll": "com.brave.browser"},
                ]
            }
        )
    )
    assert resolve_default_browser_bundle_id(home=tmp_path) == "com.brave.browser"
    assert resolve_default_browser_bundle_id(home=tmp_path / "missing") == "com.apple.Safari"
