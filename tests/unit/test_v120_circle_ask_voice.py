"""Unit tests for Circle-to-Ask auto-listen voice coordinator and speech interception."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from opendive_daemon.circle_to_ask import (
    CircleListenCoordinator,
    build_circle_voice_interceptor,
    handle_circle_ask_client_event,
)
from opendive_mcp.qa_steer import ScreenQaEngine
from opendive_protocol import events as ev
from opendive_protocol.config import OpenDiveConfig


@pytest.mark.asyncio
async def test_circle_ask_auto_listen_coordinator_and_voice_intercept() -> None:
    """Selecting a circle arms voice listening and intercepts speech strictly for Circle-to-Ask."""
    coord = CircleListenCoordinator()
    triggers: list[str] = []
    aborts: list[str] = []
    emitted: list[ev.ServerEvent] = []
    broadcasts: list[int] = []
    asked: list[str] = []

    class _FakeFsm:
        def __init__(self) -> None:
            self.state = ev.DaemonState.IDLE

    class _FakeAudio:
        def __init__(self, fsm: _FakeFsm) -> None:
            self._fsm = fsm

        def handle_voice_trigger(self, action: str) -> None:
            triggers.append(action)
            if action == "arm":
                self._fsm.state = ev.DaemonState.ARMED
            elif action == "cancel":
                self._fsm.state = ev.DaemonState.IDLE

        def reset_arm_timer(self) -> None:
            triggers.append("reset_timer")

    fsm = _FakeFsm()
    audio = _FakeAudio(fsm)
    img = Image.new("RGB", (320, 200), color=(20, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()

    async def _fake_vision(q: str, _png: bytes) -> str:
        asked.append(q)
        return "That toggles dark mode."

    qa = ScreenQaEngine(capture_provider=lambda _p: raw_png, vision_llm=_fake_vision)
    daemon = SimpleNamespace(
        fsm=fsm,
        adapter=SimpleNamespace(get_active_window=lambda: SimpleNamespace(app_name="Brave", window_title="Docs", url="https://example.com")),
        agent_loop=SimpleNamespace(_qa_engine=qa),
        on_abort=lambda reason: (aborts.append(reason), setattr(fsm, "state", ev.DaemonState.IDLE)),
    )
    bounds = ev.ScreenRect(x=40, y=50, width=90, height=40)

    # 1) mode="listen" arms mic and registers pending bounds.
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="listen"),
        coordinator=coord, daemon=daemon, audio_runner=audio, config=OpenDiveConfig(),
        win_native_rpc=None, screen_size=(320.0, 200.0), emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    assert coord.is_listening() is True
    assert triggers == ["arm"]
    assert fsm.state == ev.DaemonState.ARMED

    # 2) Spoken utterance is intercepted for Circle-to-Ask (returns True -> never hits desktop routing).
    interceptor = build_circle_voice_interceptor(
        coordinator=coord, loop=asyncio.get_running_loop(), daemon=daemon, config=OpenDiveConfig(),
        win_native_rpc=None, screen_size_fn=lambda: (320.0, 200.0), emit=emitted.append,
    )
    assert interceptor(SimpleNamespace(text="never mind")) is True
    assert coord.is_listening() is False
    assert aborts == ["circle_ask_voice"]
    assert any(isinstance(e, ev.OverlayClearEvent) and e.target_id == "circle-ask-selection" for e in emitted)

    # 3) Once consumed, normal utterances are NOT intercepted.
    assert interceptor(SimpleNamespace(text="open spotify")) is False

    # 4) mode="listen" followed by mode="cancel" disarms the mic cleanly.
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="listen"),
        coordinator=coord, daemon=daemon, audio_runner=audio, config=OpenDiveConfig(),
        win_native_rpc=None, screen_size=(320.0, 200.0), emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    assert coord.is_listening() is True
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="cancel"),
        coordinator=coord, daemon=daemon, audio_runner=audio, config=OpenDiveConfig(),
        win_native_rpc=None, screen_size=(320.0, 200.0), emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    assert coord.is_listening() is False
    assert triggers[-1] == "cancel"
    assert fsm.state == ev.DaemonState.IDLE

    # 5) Spoken question routes into handle_circle_ask with exact circled bounds and emits callout + QaAnswerEvent.
    emitted.clear()
    await handle_circle_ask_client_event(
        ev.CircleAskEvent(bounds=bounds, mode="listen"),
        coordinator=coord, daemon=daemon, audio_runner=audio, config=OpenDiveConfig(),
        win_native_rpc=None, screen_size=(320.0, 200.0), emit=emitted.append,
        broadcast_runtime_settings=lambda: broadcasts.append(1),
    )
    fake_cap = SimpleNamespace(image=img)
    with patch("opendive_daemon.agent_backends.capture_active_window_ram", return_value=fake_cap):
        assert interceptor(SimpleNamespace(text="What does this toggle do?")) is True
        for _ in range(40):
            if any(isinstance(e, ev.QaAnswerEvent) for e in emitted):
                break
            await asyncio.sleep(0.015)
    assert any("What does this toggle do?" in q for q in asked)
    assert any(isinstance(e, ev.OverlayHighlightEvent) and e.target_id == "circle-ask-callout" and e.bounds == bounds for e in emitted)
    assert any(isinstance(e, ev.QaAnswerEvent) and e.answer == "That toggles dark mode." for e in emitted)
