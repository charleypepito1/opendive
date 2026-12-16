"""Headless daemon loop and full-duplex audio pipeline runner (``opendive run --headless``)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import queue
import signal
import sys
import threading
import time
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
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.diag_log import close_daemon_log, init_daemon_log, log_diag
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.local_llm_manager import LocalLlamaManager, diagnose_router_readiness
from opendive_daemon.setup_wizard import (
    build_live_systemone_client,
    resolve_default_config_path,
    resolve_default_macros_path,
)
from opendive_daemon.telemetry import LatencyLogger
from opendive_daemon.ws_server import LoopbackWsServer
from opendive_mcp.mouse_guard import PhysicalOverrideGuard
from opendive_mcp.mouse_hook import LiveInputGuard
from opendive_os import OSAdapter, get_os_adapter
from opendive_protocol.actions import MacrosFile
from opendive_protocol.config import OpenDiveConfig, load_config, load_macros
from opendive_protocol.events import (
    AbortRequestEvent,
    ActionResultEvent,
    AudioLevelEvent,
    ClientEvent,
    ConfirmDecisionEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    HudFocusChangedEvent,
    ModeChangedEvent,
    ServerEvent,
    SetModeEvent,
    TranscriptUpdateEvent,
    TriggerSource,
    TypedCommandEvent,
)
from opendive_router import StructuredChatRouter, SystemOneClient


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
        self._dispatch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opendive-dispatch")
        self._stop_event = threading.Event()
        self._pump_thread: threading.Thread | None = None
        self._frames_processed = 0
        self._armed_since_monotonic: float | None = None
        self._last_speech_monotonic: float = 0.0

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    def play_earcon(self, kind: EarconKind) -> None:
        if not self.enable_earcons or self.stream is None:
            return
        pcm = synthesize_earcon(kind, sample_rate=self.daemon.config.audio.sample_rate)
        self.stream.enqueue_playback(pcm)

    def reset_arm_timer(self) -> None:
        now = time.monotonic()
        self._armed_since_monotonic = now
        self._last_speech_monotonic = now

    def process_frame_pair(self, near_160: np.ndarray, far_160: np.ndarray) -> None:
        """Process one 10 ms full-duplex frame pair through AEC3, Branch A, and Branch B."""
        split = self.aec_bridge.process(near_160, far_160)
        self._frames_processed += 1

        if self.clap_detector is not None:
            clap_evt = self.clap_detector.process_frame(split.branch_a)
            if clap_evt is not None:
                prev = self.daemon.fsm.state
                self.daemon.on_double_clap()
                if prev == DaemonState.IDLE:
                    self.reset_arm_timer()
                self.play_earcon("arm" if prev == DaemonState.IDLE else "abort")

        if self.speech_branch is not None:
            cur_state = self.daemon.fsm.state
            if cur_state == DaemonState.ARMED:
                now = time.monotonic()
                if self._armed_since_monotonic is None:
                    self._armed_since_monotonic = now
                    self._last_speech_monotonic = now
                if getattr(self.speech_branch, "_speech_active", False):
                    self._last_speech_monotonic = now
                elif (now - self._last_speech_monotonic) >= float(
                    self.daemon.config.audio.armed_silence_timeout_s
                ):
                    log_diag("audio: armed_silence_timeout -> aborting ARMED")
                    self._armed_since_monotonic = None
                    self.daemon.on_abort("armed_silence_timeout")
                    cur_state = self.daemon.fsm.state
            else:
                self._armed_since_monotonic = None

            if (
                cur_state in {DaemonState.ARMED, DaemonState.DICTATING}
                and self._frames_processed % 3 == 0
            ):
                self._emit_audio_level(split.branch_b)
            was_speech_active = bool(getattr(self.speech_branch, "_speech_active", False))
            utterances = (
                self.speech_branch.process_frame(
                    split.branch_b, cur_state, raw_frame_160=near_160
                )
                if isinstance(self.speech_branch, SpeechBranch)
                else self.speech_branch.process_frame(split.branch_b, cur_state)
            )
            now_speech_active = bool(getattr(self.speech_branch, "_speech_active", False))
            if (
                cur_state == DaemonState.ARMED
                and self.daemon.fsm.state == DaemonState.ARMED
                and was_speech_active
                and not now_speech_active
                and not utterances
            ):
                dbg = getattr(getattr(self.speech_branch, "transcriber", None), "last_debug", "")
                log_diag(f"audio: empty_transcript -> aborting ARMED ({dbg})")
                self._armed_since_monotonic = None
                self.daemon.on_abort("empty_transcript")
                self.play_earcon("unclear")
                if self.daemon.on_event is not None:
                    self.daemon.on_event(
                        ActionResultEvent(
                            action_id="empty-voice",
                            status="rejected",
                            message="Didn't catch that — speak clearly or run `opendive doctor` to check mic",
                            tier=ExecutionTier.TIER1,
                            latency_ms=0.0,
                        )
                    )
            for utt in utterances:
                log_diag(f"audio: utterance={utt.text!r} stt_ms={utt.stt_ms:.1f}")
                self._armed_since_monotonic = None
                if self.daemon.on_event is not None:
                    self.daemon.on_event(
                        TranscriptUpdateEvent(
                            text=utt.text,
                            is_final=True,
                            source=utt.trigger_source,
                            latency_ms=max(0.0, float(utt.stt_ms)),
                        )
                    )
                if self.stream is not None:
                    # Run daemon execution off the audio pump so frames never back up & stutter.
                    self._dispatch_executor.submit(self._dispatch_utterance, utt)
                else:
                    self._dispatch_utterance(utt)

        if self._frames_processed % 100 == 0:
            self.tts.unload_if_idle()
            if self.daemon.fsm.state == DaemonState.IDLE:
                from opendive_os.native_actions import remember_foreground_window

                remember_foreground_window()

    def _dispatch_utterance(self, utt: Any) -> None:
        try:
            outcome = self.daemon.on_utterance(
                utt.text,
                utt.trigger_source,
                stt_ms=utt.stt_ms,
            )
            log_diag(f"dispatch_done: status={outcome.status} tier={outcome.tier} msg={outcome.message!r}")
            if outcome.status in {"executed", "dictated"}:
                self.play_earcon("confirm")
            elif outcome.status == "rejected":
                self.play_earcon("unclear")
        except Exception as exc:
            log_diag(f"dispatch_error: {exc!r}")
            self.daemon.on_abort("dispatch_error")
            if self.daemon.on_event is not None:
                self.daemon.on_event(
                    ActionResultEvent(
                        action_id="err-voice",
                        status="error",
                        message=f"Voice command error: {exc}",
                        tier=ExecutionTier.TIER1,
                        latency_ms=0.0,
                    )
                )

    def _emit_audio_level(self, frame: np.ndarray) -> None:
        if self.daemon.on_event is None or frame.size == 0:
            return
        arr = np.asarray(frame, dtype=np.float32)
        if np.issubdtype(frame.dtype, np.integer):
            arr = arr / 32768.0
        peak = float(min(1.0, np.max(np.abs(arr))))
        rms = float(np.sqrt(np.mean(arr * arr)))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))
        spec = np.abs(np.fft.rfft(arr))
        bins = np.array_split(spec[1:], 8) if spec.size > 8 else [spec]
        bands = [float(min(1.0, np.mean(b) * 0.15)) if b.size else 0.0 for b in bins]
        is_speech = rms > 0.015
        self.daemon.on_event(
            AudioLevelEvent(
                rms_db=round(rms_db, 2),
                peak=round(peak, 4),
                bands=[round(v, 4) for v in bands],
                vad_prob=0.8 if is_speech else 0.1,
                is_speech=is_speech,
            )
        )

    def _pump_loop(self) -> None:
        assert self.stream is not None
        while not self._stop_event.is_set():
            try:
                near_160, far_160 = self.stream.read_frame(timeout=0.05)
            except queue.Empty:
                self.tts.unload_if_idle()
                continue
            try:
                self._executor.submit(self.process_frame_pair, near_160, far_160).result()
            except Exception as exc:
                log_diag(f"audio_pump_error: {exc!r}")
                # Never allow a transient audio/STT error to kill the pump thread permanently.
                if self.speech_branch is not None:
                    with contextlib.suppress(Exception):
                        self.speech_branch.reset()
                if self.daemon.fsm.state == DaemonState.ARMED:
                    with contextlib.suppress(Exception):
                        self.daemon.on_abort("audio_frame_error")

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
        self._dispatch_executor.shutdown(wait=False, cancel_futures=True)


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
    from opendive_audio.whisper_stt import WhisperCppTranscriber, find_whisper_cli_and_model

    transcriber: Any = None
    if config.audio.stt_engine in {"auto", "whisper_cpp"}:
        w_bin, w_model = find_whisper_cli_and_model()
        if w_bin is not None and w_model is not None:
            transcriber = WhisperCppTranscriber(
                binary_path=w_bin,
                model_path=w_model,
                language=config.audio.stt_language or "en",
            )
    if transcriber is None and config.audio.stt_engine != "whisper_cpp":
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
    execution_mode: ExecutionMode | None = None,
    scoped_app: str | None = None,
    adapter: OSAdapter | None = None,
    systemone_client: SystemOneClient | StructuredChatRouter | None = None,
    commands: Iterable[str] | None = None,
    install_signal_handlers: bool = True,
    stop_event: threading.Event | None = None,
) -> int:
    """Entrypoint callable from ``opendive run --headless`` with clean SIGINT/SIGTERM handling."""
    resolved_cfg_path = resolve_default_config_path(config_path)
    config = load_config(resolved_cfg_path) if resolved_cfg_path is not None else OpenDiveConfig()
    if scoped_app:
        config = config.model_copy(update={"safety": config.safety.model_copy(update={"scoped_app": scoped_app})})
    resolved_macros_path = resolve_default_macros_path(macros_path, config=config)
    macros = load_macros(resolved_macros_path) if resolved_macros_path is not None else MacrosFile()
    resolved_adapter = adapter if adapter is not None else (None if dry_run else get_os_adapter())
    resolved_client = (
        systemone_client if systemone_client is not None else build_live_systemone_client(config)
    )

    clap_detector: ClapDetector | None = None
    speech_branch: SpeechBranch | None = None
    audio_runner: AudioPipelineRunner | None = None

    if not no_audio and commands is None:
        clap_detector, speech_branch = build_local_audio_components(config)

    lat_logger = LatencyLogger(latency_log)
    agent_loop = LiveAgentLoop(config=config, adapter=resolved_adapter, telemetry=lat_logger)
    daemon_ref: list[HeadlessDaemon] = []

    def _on_guard_abort(reason: str) -> None:
        if daemon_ref:
            daemon_ref[0].on_abort(reason)

    override_guard = PhysicalOverrideGuard(
        on_abort=_on_guard_abort,
        mouse_override_px=float(config.safety.mouse_override_px),
    )
    live_guard = LiveInputGuard(
        override_guard, assistive_pointer_tolerance=config.safety.assistive_pointer_tolerance
    )
    daemon = HeadlessDaemon(
        config=config,
        macros=macros,
        adapter=resolved_adapter,
        systemone_client=resolved_client,
        speech_branch=speech_branch,
        latency_logger=lat_logger,
        dry_run=dry_run,
        agent_loop=agent_loop,
        execution_mode=execution_mode,
        input_guard=override_guard,
    )
    daemon_ref.append(daemon)
    daemon.refresh_keyterms()
    if commands is None and not dry_run:
        live_guard.start(require_attached=(daemon.execution_mode == ExecutionMode.DRIVE))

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
            try:
                audio_runner.start()
                sel = audio_runner.stream.selected_devices if audio_runner.stream else None
                log_diag(f"audio_started: devices={sel} stt={type(getattr(audio_runner.speech_branch, 'transcriber', None)).__name__}")
            except Exception as exc:
                log_diag(f"audio_start_failed: {exc!r}")
                audio_runner = None
                print(f"[opendive] Mic failed to open ({exc}); run `opendive doctor`", file=sys.stderr)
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
        live_guard.stop()
        with contextlib.suppress(Exception):
            asyncio.run(agent_loop.close())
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
    execution_mode: ExecutionMode | None = None,
    scoped_app: str | None = None,
    port: int | None = None,
    stdin_watchdog: bool = True,
    emit_handshake: bool = True,
    adapter: OSAdapter | None = None,
) -> int:
    """Run the authenticated loopback WebSocket daemon for the Tauri v2 overlay sidecar."""
    init_daemon_log()
    resolved_cfg_path = resolve_default_config_path(config_path)
    config = load_config(resolved_cfg_path) if resolved_cfg_path is not None else OpenDiveConfig()
    if scoped_app:
        config = config.model_copy(update={"safety": config.safety.model_copy(update={"scoped_app": scoped_app})})
    resolved_macros_path = resolve_default_macros_path(macros_path, config=config)
    macros = load_macros(resolved_macros_path) if resolved_macros_path is not None else MacrosFile()
    resolved_adapter = adapter if adapter is not None else (None if dry_run else get_os_adapter())
    llama_mgr = LocalLlamaManager(config)
    if not dry_run:
        llama_mgr.ensure_running(wait_s=6.0)
    resolved_client = build_live_systemone_client(config)
    readiness = diagnose_router_readiness(config, auto_started=llama_mgr.auto_started)

    loop = asyncio.get_running_loop()
    shutdown_evt = asyncio.Event()
    server_holder: list[LoopbackWsServer] = []

    def _on_daemon_event(event: Any) -> None:
        et = getattr(event, "type", "")
        if et != "audio_level":
            log_diag(f"event_out: {et} {event.model_dump() if hasattr(event, 'model_dump') else event}")
        if server_holder:
            srv = server_holder[0]
            loop.call_soon_threadsafe(lambda: asyncio.create_task(srv.broadcast(event)))

    lat_logger = LatencyLogger(latency_log)
    agent_loop = LiveAgentLoop(
        config=config, adapter=resolved_adapter, telemetry=lat_logger, on_event=_on_daemon_event
    )
    daemon_ref: list[HeadlessDaemon] = []

    def _on_guard_abort(reason: str) -> None:
        if daemon_ref:
            daemon_ref[0].on_abort(reason)

    override_guard = PhysicalOverrideGuard(
        on_abort=_on_guard_abort,
        mouse_override_px=float(config.safety.mouse_override_px),
    )
    live_guard = LiveInputGuard(
        override_guard, assistive_pointer_tolerance=config.safety.assistive_pointer_tolerance
    )
    daemon = HeadlessDaemon(
        config=config,
        macros=macros,
        adapter=resolved_adapter,
        systemone_client=resolved_client,
        latency_logger=lat_logger,
        dry_run=dry_run,
        on_event=_on_daemon_event,
        agent_loop=agent_loop,
        execution_mode=execution_mode,
        input_guard=override_guard,
    )
    daemon_ref.append(daemon)
    daemon.refresh_keyterms()
    live_guard.start(require_attached=False)

    audio_runner_ref: list[AudioPipelineRunner | None] = [None]

    async def _on_client_event(event: ClientEvent) -> None:
        log_diag(f"event_in: {event.type} {event.model_dump()}")
        if isinstance(event, TypedCommandEvent):
            if audio_runner_ref[0] is not None and audio_runner_ref[0].speech_branch is not None:
                audio_runner_ref[0].speech_branch.reset()
            src = TriggerSource.TYPED if event.source == "hud_pill" else TriggerSource.CLI
            try:
                await asyncio.to_thread(daemon.on_utterance, event.text, src)
            except Exception as exc:
                _on_daemon_event(daemon.fsm.abort("command_error"))
                _on_daemon_event(
                    ActionResultEvent(
                        action_id="err-typed",
                        status="error",
                        message=f"Command error: {exc}",
                        tier=ExecutionTier.TIER1,
                        latency_ms=0.0,
                    )
                )
        elif isinstance(event, ConfirmDecisionEvent):
            await asyncio.to_thread(
                daemon.confirm_red, event.action_id, approved=(event.decision == "approve")
            )
        elif isinstance(event, AbortRequestEvent):
            daemon.on_abort(event.reason)
        elif isinstance(event, SetModeEvent):
            try:
                if event.mode == ExecutionMode.DRIVE:
                    live_guard.start(require_attached=True)
                daemon.set_mode(event.mode, scoped_app=event.scoped_app, reason="hud_mode_switch")
            except (RuntimeError, PermissionError) as exc:
                _on_daemon_event(
                    ActionResultEvent(
                        action_id="err-mode",
                        status="rejected",
                        message=str(exc),
                        tier=ExecutionTier.TIER1,
                        latency_ms=0.0,
                    )
                )
        elif isinstance(event, HudFocusChangedEvent) and audio_runner_ref[0] is not None:
            ar = audio_runner_ref[0]
            if event.focused:
                if daemon.fsm.state == DaemonState.IDLE:
                    daemon._armed_trigger = TriggerSource.HOTKEY
                    ar.reset_arm_timer()
                    _on_daemon_event(daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey_ctrl_space"))
                    ar.play_earcon("arm")
                elif daemon.fsm.state == DaemonState.ARMED:
                    daemon._armed_trigger = TriggerSource.HOTKEY
                    ar.reset_arm_timer()
                    if ar.speech_branch is not None:
                        ar.speech_branch.reset()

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
        audio_runner_ref[0] = audio_runner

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
            try:
                audio_runner.start()
                sel = audio_runner.stream.selected_devices if audio_runner.stream else None
                log_diag(f"audio_started: devices={sel} stt={type(getattr(audio_runner.speech_branch, 'transcriber', None)).__name__}")
            except Exception as exc:
                log_diag(f"audio_start_failed: {exc!r}")
                audio_runner = None
                audio_runner_ref[0] = None
                _on_daemon_event(
                    ActionResultEvent(
                        action_id="startup-audio-err",
                        status="rejected",
                        message=f"Mic failed to open ({exc}) — typing still works; run `opendive doctor`",
                        tier=ExecutionTier.TIER1,
                        latency_ms=0.0,
                    )
                )
        _on_daemon_event(
            ModeChangedEvent(
                mode=daemon.execution_mode,
                scoped_app=daemon.config.safety.scoped_app,
                allow_drive_mode=daemon.config.safety.allow_drive_mode,
                reason="startup",
            )
        )
        if not readiness.ready and not dry_run:
            _on_daemon_event(
                ActionResultEvent(
                    action_id="startup-readiness",
                    status="rejected",
                    message=f"{readiness.title} — {readiness.action_hint}".strip(" —"),
                    tier=ExecutionTier.TIER1,
                    latency_ms=0.0,
                )
            )
        await shutdown_evt.wait()
        return 0
    finally:
        log_diag("daemon_shutdown")
        if audio_runner is not None:
            audio_runner.stop()
        live_guard.stop()
        llama_mgr.stop()
        await agent_loop.close()
        daemon.on_abort("shutdown")
        await server.stop()
        close_daemon_log()


__all__ = [
    "AudioPipelineRunner",
    "ServerEvent",
    "build_local_audio_components",
    "run_headless_loop",
    "run_ws_server_loop",
]
