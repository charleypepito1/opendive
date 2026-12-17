"""Headless daemon loop and full-duplex audio pipeline runner (``opendive run --headless``)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import sys
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from opendive_audio import ClapDetector, DuplexAudioStream, SpeechBranch
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.audio_bootstrap import build_local_audio_components
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.browser_bridge import BrowserBridgeServer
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
    ClientEvent,
    ConfirmDecisionEvent,
    DaemonState,
    ExecutionMode,
    ExecutionTier,
    HudFocusChangedEvent,
    ModeChangedEvent,
    ResumeHoldEvent,
    RevisePlanEvent,
    ServerEvent,
    SetModeEvent,
    TriggerSource,
    TypedCommandEvent,
    VoiceTriggerEvent,
)
from opendive_router import StructuredChatRouter, SystemOneClient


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

    audio_runner_ref: list[AudioPipelineRunner | None] = [None]

    def _on_guard_abort(reason: str) -> None:
        if not daemon_ref:
            return
        d = daemon_ref[0]
        if reason == "mouse_override" and d.fsm.state in {DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}:
            d.handle_mouse_takeover("mouse_override")
        else:
            d.on_abort(reason)
            if audio_runner_ref[0] is not None:
                audio_runner_ref[0].close_mic_if_trigger_only(reason)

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
        audio_runner = AudioPipelineRunner(
            daemon, stream=DuplexAudioStream(config.audio), clap_detector=clap_detector, speech_branch=speech_branch
        )
        audio_runner_ref[0] = audio_runner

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
                log_diag(
                    f"audio_started: mode={audio_runner.mic_privacy_mode} mic_open={audio_runner.mic_hardware_open} "
                    f"devices={sel} stt={type(getattr(audio_runner.speech_branch, 'transcriber', None)).__name__}"
                )
            except Exception as exc:
                log_diag(f"audio_start_failed: {exc!r}")
                audio_runner = None
                audio_runner_ref[0] = None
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
    should_autostart_llama = (
        not dry_run
        and (
            not config.router.skip_systemone_on_explicit_trigger
            or config.profile in {"local_8gb", "local_16gb"}
        )
    )
    if should_autostart_llama:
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
    browser_bridge: BrowserBridgeServer | None = None
    if config.mcp.browser_bridge_enabled and not dry_run:
        browser_bridge = BrowserBridgeServer(
            port=config.mcp.browser_bridge_port,
            safety=config.safety,
            allowed_extension_ids=config.mcp.browser_bridge_allowed_extension_ids or None,
        )
        with contextlib.suppress(OSError):
            await browser_bridge.start()
            log_diag(f"browser_bridge_started: port={browser_bridge.bound_port}")
    agent_loop = LiveAgentLoop(
        config=config,
        adapter=resolved_adapter,
        browser_bridge=browser_bridge,
        telemetry=lat_logger,
        on_event=_on_daemon_event,
    )
    daemon_ref: list[HeadlessDaemon] = []

    audio_runner_ref: list[AudioPipelineRunner | None] = [None]

    def _on_guard_abort(reason: str) -> None:
        if not daemon_ref:
            return
        d = daemon_ref[0]
        if reason == "mouse_override" and d.fsm.state in {DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}:
            d.handle_mouse_takeover("mouse_override")
        else:
            d.on_abort(reason)
            if audio_runner_ref[0] is not None:
                audio_runner_ref[0].close_mic_if_trigger_only(reason)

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

    async def _on_client_event(event: ClientEvent) -> None:
        log_diag(f"event_in: {event.type} {event.model_dump()}")
        if isinstance(event, TypedCommandEvent):
            if audio_runner_ref[0] is not None:
                if audio_runner_ref[0].speech_branch is not None:
                    audio_runner_ref[0].speech_branch.reset()
                audio_runner_ref[0].close_mic_if_trigger_only("typed_command")
            src = TriggerSource.TYPED if event.source == "hud_pill" else TriggerSource.CLI
            daemon.capture_trigger_context(src)
            try:
                await asyncio.to_thread(daemon.on_utterance, event.text, src)
            except Exception as exc:
                _on_daemon_event(daemon.fsm.abort("command_error"))
                _on_daemon_event(ActionResultEvent(action_id="err-typed", status="error", message=f"Command error: {exc}", tier=ExecutionTier.TIER1, latency_ms=0.0))
        elif isinstance(event, ConfirmDecisionEvent):
            await asyncio.to_thread(daemon.confirm_red, event.action_id, approved=(event.decision == "approve"))
        elif isinstance(event, AbortRequestEvent):
            if event.reason == "mouse_override" and daemon.fsm.state in {DaemonState.EXECUTING, DaemonState.AWAITING_CONFIRM}:
                daemon.handle_mouse_takeover("mouse_override")
            else:
                daemon.on_abort(event.reason)
                if audio_runner_ref[0] is not None:
                    audio_runner_ref[0].close_mic_if_trigger_only(event.reason)
        elif isinstance(event, ResumeHoldEvent):
            await asyncio.to_thread(daemon.resume_from_hold, event.task_id, event.epoch, event.action)
        elif isinstance(event, RevisePlanEvent):
            try:
                await asyncio.to_thread(
                    daemon.revise_pending_plan, event.task_id, event.epoch, event.slot, event.value
                )
            except (ValueError, LookupError) as exc:
                _on_daemon_event(
                    ActionResultEvent(
                        action_id=event.task_id, status="rejected", message=str(exc),
                        tier=ExecutionTier.TIER1, latency_ms=0.0,
                    )
                )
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
        elif isinstance(event, VoiceTriggerEvent):
            if audio_runner_ref[0] is not None:
                audio_runner_ref[0].handle_voice_trigger(event.action)
            elif event.action in {"arm", "toggle"} and daemon.fsm.state == DaemonState.IDLE:
                daemon.capture_trigger_context(TriggerSource.HOTKEY)
        elif isinstance(event, HudFocusChangedEvent):
            # Bug 13a: Focusing the HUD or clicking "Type a command" MUST NOT arm the microphone.
            # Voice arming is strictly driven by explicit VoiceTriggerEvent / double-clap triggers.
            log_diag(f"hud_focus_changed: focused={event.focused}")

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
                log_diag(
                    f"audio_started: mode={audio_runner.mic_privacy_mode} mic_open={audio_runner.mic_hardware_open} "
                    f"devices={sel} stt={type(getattr(audio_runner.speech_branch, 'transcriber', None)).__name__}"
                )
            except Exception as exc:
                log_diag(f"audio_start_failed: {exc!r}")
                audio_runner = None
                audio_runner_ref[0] = None
                _on_daemon_event(
                    ActionResultEvent(
                        action_id="startup-audio-err", status="rejected",
                        message=f"Mic failed to open ({exc}) — typing still works; run `opendive doctor`",
                        tier=ExecutionTier.TIER1, latency_ms=0.0,
                    )
                )
        _on_daemon_event(
            ModeChangedEvent(
                mode=daemon.execution_mode, scoped_app=daemon.config.safety.scoped_app,
                allow_drive_mode=daemon.config.safety.allow_drive_mode, reason="startup",
            )
        )
        if not dry_run:
            # Pre-warm persistent codex app-server in background so first visual turn is snappy.
            warm_task = loop.create_task(agent_loop.warm_start_vision())
            _ = warm_task
        if not readiness.ready and not dry_run:
            _on_daemon_event(
                ActionResultEvent(
                    action_id="startup-readiness", status="rejected",
                    message=f"{readiness.title} — {readiness.action_hint}".strip(" —"),
                    tier=ExecutionTier.TIER1, latency_ms=0.0,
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
        if browser_bridge is not None:
            await browser_bridge.stop()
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
