"""Regression tests for VAD pre-roll, whisper.cpp STT auto-discovery, and browser tab switching."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from opendive_audio.speech_branch import SpeechBranch
from opendive_audio.whisper_stt import NOISE_ONLY_RE, find_whisper_cli_and_model
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.ocu_client import OcuStateResult
from opendive_mcp.supervisor import McpCallResult
from opendive_protocol.actions import ActionKind, ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import DaemonState
from opendive_router import match_fastpath


class _SeqVad:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def process_chunk(self, _chunk: np.ndarray) -> float:
        return self._probs.pop(0) if self._probs else 0.0


class _CaptureTranscriber:
    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []

    def set_keyterms(self, terms: Any) -> None:
        _ = terms
        return None

    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None:
        _ = sample_rate
        self.chunks.append(chunk.copy())

    def finalize_stream(self) -> tuple[str, float]:
        return ("open the youtube tab", 15.0)

    def stop(self) -> None:
        self.chunks.clear()


def test_speech_branch_flushes_preroll_before_vad_onset() -> None:
    # 3 silent pre-roll chunks (probs 0.1) followed by 1 speech chunk (0.8) + 2 silence chunks.
    vad = _SeqVad([0.1, 0.1, 0.1, 0.8, 0.0, 0.0])
    trans = _CaptureTranscriber()
    branch = SpeechBranch(
        vad=vad,  # type: ignore[arg-type]
        transcriber=trans,
        vad_threshold=0.35,
        silence_chunks_for_turn_check=2,
        preroll_chunks=10,
    )
    # Push enough 160-sample frames to emit 6 chunks of 512 samples (6*512 = 3072 -> 20 frames).
    emitted: list[Any] = []
    for i in range(20):
        frame = np.full(160, float(i + 1) * 0.01, dtype=np.float32)
        emitted.extend(branch.process_frame(frame, DaemonState.ARMED))

    assert len(emitted) == 1
    assert emitted[0].text == "open the youtube tab"
    # All 3 pre-roll chunks + 1 speech chunk + 2 trailing silence chunks = 6 chunks preserved!
    assert len(trans.chunks) == 6


def test_whisper_noise_filter_and_discovery(tmp_path: Path) -> None:
    assert NOISE_ONLY_RE.match("[BLANK_AUDIO]") is not None
    assert NOISE_ONLY_RE.match("Thank you.") is not None
    assert NOISE_ONLY_RE.match("open the youtube tab") is None

    fake_bin = tmp_path / "whisper-cli"
    fake_model = tmp_path / "ggml-large-v3-turbo-q5_0.bin"
    fake_bin.write_bytes(b"bin")
    fake_model.write_bytes(b"model")
    b, m = find_whisper_cli_and_model(binary_override=fake_bin, model_override=fake_model)
    assert b == fake_bin and m == fake_model


def test_youtube_tab_phrases_match_tier15_focus_tab() -> None:
    for phrase in (
        "open the youtube tab on my screen",
        "switch to the youtube tab",
        "go to my YouTube tab",
        "click on the gmail tab",
        "focus the github tab in chrome",
    ):
        plan = match_fastpath(phrase)
        assert plan is not None, f"Expected match for {phrase!r}"
        assert plan.steps[0].kind == ActionKind.FOCUS_WINDOW
        assert plan.steps[0].params["command"] == "focus_tab"
        assert plan.steps[0].params["tab_query"]


def test_observe_does_not_spawn_isolated_playwright_on_real_browser() -> None:
    class _OcuSpy:
        def __init__(self) -> None:
            self.queried_apps: list[str] = []
            self.supervisor = type("_S", (), {"is_running": True})()

        async def start(self) -> dict[str, Any]:
            return {}

        async def close(self) -> None:
            return None

        async def list_apps(self) -> list[dict[str, Any]]:
            return [{"name": "opendive-overlay"}, {"name": "Google Chrome", "title": "YouTube - Google Chrome"}]

        async def get_app_state(self, app_name: str) -> OcuStateResult:
            self.queried_apps.append(app_name)
            snap = prune_ax_snapshot({"role": "window", "name": app_name, "children": []})
            return OcuStateResult(raw=McpCallResult(content=[{"type": "text", "text": "ok"}]), snapshot=snap, bounds=[])

    ocu = _OcuSpy()
    loop = LiveAgentLoop(OpenDiveConfig(), ocu_client=ocu)  # type: ignore[arg-type]
    # Even when active_app is Google Chrome (managed browser_mode), observe should use OCU on the real desktop.
    obs = asyncio.run(loop.observe(ContextProbe(utterance="click play", active_app="Google Chrome")))
    assert obs.source == "ax"
    assert ocu.queried_apps == ["Google Chrome"]

    # When HUD pill itself is active, observe scans list_apps and picks Google Chrome (matching "youtube").
    obs2 = asyncio.run(loop.observe(ContextProbe(utterance="click youtube video", active_app="opendive-overlay")))
    assert obs2.source == "ax"
    assert ocu.queried_apps[-1] == "Google Chrome"
