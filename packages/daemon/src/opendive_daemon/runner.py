"""Headless daemon loop and full-duplex audio pipeline runner (``opendive run --headless``)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import signal
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from opendive_audio import (
    ClapDetector,
    DuplexAudioStream,
    EarconKind,
    LazyKokoroTts,
    MoonshineTranscriberWrapper,
    SileroVadOnnx,
    SmartTurnV3,
    SpeechBranch,
    SplitAecBridge,
    YamnetOnnxScorer,
    default_moonshine_model_dir,
    default_silero_vad_path,
    default_smart_turn_path,
    synthesize_earcon,
)
from opendive_audio.moonshine_stt import cache_models_root
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.telemetry import LatencyLogger
from opendive_daemon.ws_server import LoopbackWsServer
from opendive_os import OSAdapter, get_os_adapter
from opendive_protocol.actions import MacrosFile
from opendive_protocol.config import OpenDiveConfig, load_config, load_macros
from opendive_protocol.events import (
    AbortRequestEvent,
    ClientEvent,
    ConfirmDecisionEvent,
    DaemonState,
    ServerEvent,
    TriggerSource,
    TypedCommandEvent,
)
from opendive_router import SystemOneClient


class AudioPipelineRunner:
    """Binds ``DuplexAudioStream -> SplitAecBridge -> ClapDetector + SpeechBranch -> HeadlessDaemon``."""

    def __init__(
        self,
        daemon: HeadlessDaemon,
        *,
        stream: DuplexAudioStream | None = None,
        aec_bridge: SplitAecBridge | None = None,
        clap_detector: ClapDetector | None = None,
        speech_branch: SpeechBranch | None = None,
        tts: LazyKokoroTts | None = None,
        enable_earcons: bool = True,
    ) -> None:
        self.daemon = daemon
        self.stream = stream
        self.aec_bridge = aec_bridge or SplitAecBridge(daemon.config.audio)
        self.clap_detector = clap_detector
        self.speech_branch = speech_branch
        self.tts = tts or LazyKokoroTts(daemon.config.audio)
        self.enable_earcons = enable_earcons
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="opendive-audio")
        self._stop_event = threading.Event()
        self._pump_thread: threading.Thread | None = None
        self._frames_processed = 0

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    def play_earcon(self, kind: EarconKind) -> None:
        if not self.enable_earcons or self.stream is None:
            return
        pcm = synthesize_earcon(kind, sample_rate=self.daemon.config.audio.sample_rate)
        self.stream.enqueue_playback(pcm)

    def process_frame_pair(self, near_160: np.ndarray, far_160: np.ndarray) -> None:
        """Process one 10 ms full-duplex frame pair through AEC3, Branch A, and Branch B."""
        split = self.aec_bridge.process(near_160, far_160)
        self._frames_processed += 1

        if self.clap_detector is not None:
            clap_evt = self.clap_detector.process_frame(split.branch_a)
            if clap_evt is not None:
                prev = self.daemon.fsm.state
                self.daemon.on_double_clap()
                self.play_earcon("arm" if prev == DaemonState.IDLE else "abort")

        if self.speech_branch is not None:
            utterances = self.speech_branch.process_frame(split.branch_b, self.daemon.fsm.state)
            for utt in utterances:
                outcome = self.daemon.on_utterance(
                    utt.text,
                    utt.trigger_source,
                    stt_ms=utt.stt_ms,
                )
                if outcome.status in {"executed", "dictated"}:
                    self.play_earcon("confirm")
                elif outcome.status == "rejected":
                    self.play_earcon("unclear")

        if self._frames_processed % 100 == 0:
            self.tts.unload_if_idle()

    def _pump_loop(self) -> None:
        assert self.stream is not None
        while not self._stop_event.is_set():
            try:
                near_160, far_160 = self.stream.read_frame(timeout=0.05)
            except queue.Empty:
                self.tts.unload_if_idle()
                continue
            self._executor.submit(self.process_frame_pair, near_160, far_160).result()

    def start(self) -> None:
        self._stop_event.clear()
        if self.stream is not None:
            self.stream.start()
            self._pump_thread = threading.Thread(
                target=self._pump_loop, name="opendive-audio-pump", daemon=True
            )
            self._pump_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._pump_thread is not None and self._pump_thread is not threading.current_thread():
            self._pump_thread.join(timeout=2.0)
        self._pump_thread = None
        if self.stream is not None:
            with contextlib.suppress(Exception):
                self.stream.stop()
        self.tts.unload()
        self._executor.shutdown(wait=True, cancel_futures=True)


def build_local_audio_components(
    config: OpenDiveConfig,
) -> tuple[ClapDetector | None, SpeechBranch | None]:
    """Load cached ONNX/ORT models if present; return ``(None, None)`` cleanly if absent."""
    models_root = cache_models_root()
    yamnet_path = models_root / "yamnet" / "yamnet_wave15600.onnx"
    clap_detector: ClapDetector | None = None
    if yamnet_path.is_file():
        clap_detector = ClapDetector(
            config.clap,
            yamnet_scorer=YamnetOnnxScorer(yamnet_path),
        )

    vad_path = default_silero_vad_path()
    turn_path = default_smart_turn_path()
    arch = "tiny_streaming" if config.audio.moonshine_arch == "tiny_streaming" else "small_streaming"
    moonshine_dir = default_moonshine_model_dir(arch)

    vad = SileroVadOnnx(vad_path, enable_cpu_mem_arena=config.audio.enable_cpu_mem_arena) if vad_path.is_file() else None
    smart_turn = (
        SmartTurnV3(turn_path, enable_cpu_mem_arena=config.audio.enable_cpu_mem_arena)
        if turn_path.is_file()
        else None
    )
    transcriber = (
        MoonshineTranscriberWrapper(moonshine_dir, audio_cfg=config.audio)
        if moonshine_dir.is_dir() and list(moonshine_dir.glob("*.ort"))
        else None
    )
    if vad is None and smart_turn is None and transcriber is None:
        return clap_detector, None

    branch = SpeechBranch(
        config.audio,
        vad=vad,
        smart_turn=smart_turn,
        transcriber=transcriber,
    )
    return clap_detector, branch


def run_headless_loop(
    *,
    config_path: Path | None = None,
    macros_path: Path | None = None,
    latency_log: Path | None = None,
    dry_run: bool = False,
    no_audio: bool = True,
    adapter: OSAdapter | None = None,
    systemone_client: SystemOneClient | None = None,
    commands: Iterable[str] | None = None,
    install_signal_handlers: bool = True,
    stop_event: threading.Event | None = None,
) -> int:
    """Entrypoint callable from ``opendive run --headless`` with clean SIGINT/SIGTERM handling."""
    config = load_config(config_path) if config_path is not None else OpenDiveConfig()
    macros = load_macros(macros_path) if macros_path is not None else MacrosFile()
    resolved_adapter = adapter if adapter is not None else (None if dry_run else get_os_adapter())

    clap_detector: ClapDetector | None = None
    speech_branch: SpeechBranch | None = None
    audio_runner: AudioPipelineRunner | None = None

    if not no_audio and commands is None:
        clap_detector, speech_branch = build_local_audio_components(config)

    daemon = HeadlessDaemon(
        config=config,
        macros=macros,
        adapter=resolved_adapter,
        systemone_client=systemone_client,
        speech_branch=speech_branch,
        latency_logger=LatencyLogger(latency_log),
        dry_run=dry_run,
    )
    daemon.refresh_keyterms()

    if not no_audio and commands is None:
        stream = DuplexAudioStream(config.audio)
        audio_runner = AudioPipelineRunner(
            daemon,
            stream=stream,
            clap_detector=clap_detector,
            speech_branch=speech_branch,
        )

    shutdown = stop_event or threading.Event()
    previous_handlers: dict[int, Any] = {}

    def _handle_signal(_signum: int, _frame: Any) -> None:
        shutdown.set()

    if install_signal_handlers and threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
    try:
        if audio_runner is not None:
            audio_runner.start()
        if commands is not None:
            for cmd in commands:
                if shutdown.is_set():
                    break
                daemon.on_utterance(cmd, TriggerSource.CLI)
            return 0
        while not shutdown.is_set():
            shutdown.wait(timeout=0.1)
        return 0
    finally:
        if audio_runner is not None:
            audio_runner.stop()
        daemon.on_abort("shutdown")
        for sig, prev in previous_handlers.items():
            signal.signal(sig, prev)


async def run_ws_server_loop(
    *,
    config_path: Path | None = None,
    macros_path: Path | None = None,
    latency_log: Path | None = None,
    dry_run: bool = False,
    no_audio: bool = True,
    port: int | None = None,
    stdin_watchdog: bool = True,
    emit_handshake: bool = True,
    adapter: OSAdapter | None = None,
) -> int:
    """Run the authenticated loopback WebSocket daemon for the Tauri v2 overlay sidecar."""
    config = load_config(config_path) if config_path is not None else OpenDiveConfig()
    macros = load_macros(macros_path) if macros_path is not None else MacrosFile()
    resolved_adapter = adapter if adapter is not None else (None if dry_run else get_os_adapter())

    loop = asyncio.get_running_loop()
    shutdown_evt = asyncio.Event()
    server_holder: list[LoopbackWsServer] = []

    def _on_daemon_event(event: Any) -> None:
        if server_holder:
            srv = server_holder[0]
            loop.call_soon_threadsafe(lambda: asyncio.create_task(srv.broadcast(event)))

    daemon = HeadlessDaemon(
        config=config,
        macros=macros,
        adapter=resolved_adapter,
        latency_logger=LatencyLogger(latency_log),
        dry_run=dry_run,
        on_event=_on_daemon_event,
    )
    daemon.refresh_keyterms()

    async def _on_client_event(event: ClientEvent) -> None:
        if isinstance(event, TypedCommandEvent):
            src = TriggerSource.TYPED if event.source == "hud_pill" else TriggerSource.CLI
            daemon.on_utterance(event.text, src)
        elif isinstance(event, ConfirmDecisionEvent):
            daemon.confirm_red(event.action_id, approved=(event.decision == "approve"))
        elif isinstance(event, AbortRequestEvent):
            daemon.on_abort(event.reason)

    bind_port = config.overlay.ws_port if port is None else port
    server = LoopbackWsServer(
        host=config.overlay.ws_host,
        port=bind_port,
        on_client_event=_on_client_event,
    )
    server_holder.append(server)

    audio_runner: AudioPipelineRunner | None = None
    if not no_audio:
        clap_detector, speech_branch = build_local_audio_components(config)
        daemon.speech_branch = speech_branch
        daemon.refresh_keyterms()
        audio_runner = AudioPipelineRunner(
            daemon,
            stream=DuplexAudioStream(config.audio),
            clap_detector=clap_detector,
            speech_branch=speech_branch,
        )

    await server.start()
    if stdin_watchdog:
        server.attach_stdin_watcher(on_eof=shutdown_evt.set)
    if emit_handshake:
        handshake = {"ws_url": f"{server.url}/events", **server.handover_info()}
        print(json.dumps(handshake, separators=(",", ":")), flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, shutdown_evt.set)

    try:
        if audio_runner is not None:
            audio_runner.start()
        await shutdown_evt.wait()
        return 0
    finally:
        if audio_runner is not None:
            audio_runner.stop()
        daemon.on_abort("shutdown")
        await server.stop()


__all__ = [
    "AudioPipelineRunner",
    "ServerEvent",
    "build_local_audio_components",
    "run_headless_loop",
    "run_ws_server_loop",
]
