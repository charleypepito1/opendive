"""Headless daemon loop and full-duplex audio pipeline runner (``opendive run --headless``)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from opendive_audio import DuplexAudioStream
from opendive_daemon import setup_wizard as _sw
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.audio_bootstrap import build_local_audio_components
from opendive_daemon.audio_runner import AudioPipelineRunner
from opendive_daemon.browser_bridge import BrowserBridgeServer
from opendive_daemon.diag_log import close_daemon_log, init_daemon_log, log_diag
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.human_tone import create_runtime_micro_acks, handle_micro_ack_event
from opendive_daemon.local_llm_manager import LocalLlamaManager, diagnose_router_readiness
from opendive_daemon.overlay_prefs_voice import persist_overlay_prefs
from opendive_daemon.telemetry import LatencyLogger
from opendive_daemon.user_config import user_config_dir
from opendive_daemon.ws_server import LoopbackWsServer
from opendive_mcp.gemini_live_client import GeminiLiveClient, SafeLiveToolBridge
from opendive_mcp.mouse_guard import PhysicalOverrideGuard
from opendive_mcp.mouse_hook import LiveInputGuard
from opendive_os import OSAdapter, get_os_adapter
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_os.windows_apps import ensure_windows_dpi_aware
from opendive_protocol import events as ev
from opendive_protocol.actions import MacrosFile
from opendive_protocol.config import OpenDiveConfig, load_config, load_macros
from opendive_protocol.events import ClientEvent, HudFocusChangedEvent, ServerEvent
from opendive_router import StructuredChatRouter, SystemOneClient


def build_win_native_rpc_from_env(environ: Mapping[str, str] | None = None) -> WinNativeRpcClient | None:
    """Create a loopback-validated ``WinNativeRpcClient`` from Tauri sidecar env vars, if set."""
    env = os.environ if environ is None else environ
    url, token = (env.get("OPENDIVE_NATIVE_RPC_URL") or "").strip(), (env.get("OPENDIVE_NATIVE_RPC_TOKEN") or "").strip()
    if not url or not token:
        return None
    try:
        return WinNativeRpcClient(url, token)
    except ValueError as exc:
        log_diag(f"win_native_rpc_invalid_env: {exc}")
        return None


def _load_runtime_context(
    config_path: Path | None, macros_path: Path | None, scoped_app: str | None, dry_run: bool, adapter: OSAdapter | None,
) -> tuple[OpenDiveConfig, MacrosFile, OSAdapter | None]:
    cfg_path = _sw.resolve_default_config_path(config_path)
    config = load_config(cfg_path) if cfg_path is not None else OpenDiveConfig()
    if scoped_app:
        config = config.model_copy(update={"safety": config.safety.model_copy(update={"scoped_app": scoped_app})})
    m_path = _sw.resolve_default_macros_path(macros_path, config=config)
    return config, (load_macros(m_path) if m_path is not None else MacrosFile()), (adapter if adapter is not None else (None if dry_run else get_os_adapter()))


class RuntimeSettingsController:
    """Manages live HUD runtime toggles (mic privacy mode, Gemini Live bridge) & status broadcasts."""

    def __init__(
        self, daemon: HeadlessDaemon, *, audio_runner_ref: list[AudioPipelineRunner | None] | None = None,
        browser_bridge: BrowserBridgeServer | None = None, emit: Callable[[Any], None] | None = None,
        environ: Mapping[str, str] | None = None, keyframe_ring: Any | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.daemon, self.browser_bridge = daemon, browser_bridge
        self._audio_runner_ref = audio_runner_ref if audio_runner_ref is not None else [None]
        self._emit, self._environ = emit or (lambda _evt: None), environ
        self._keyframe_ring, self._loop, self.live_mode_enabled = keyframe_ring, loop, False
        self.live_client: GeminiLiveClient | None = None
        self.live_tool_bridge: SafeLiveToolBridge | None = None
        self.live_frame_gate: Any | None = None
        self._live_gate_detach: Callable[[], None] | None = None

    def _active_brain(self) -> str:
        if self.live_mode_enabled:
            return "gemini-4-live"
        r = self.daemon.config.router
        return f"{r.byom_provider}:{r.byom_model}" if (r.byom_provider and r.byom_model) else (r.byom_model or r.primary_model)

    def snapshot(self) -> ev.RuntimeSettingsEvent:
        ar = self._audio_runner_ref[0] if self._audio_runner_ref else None
        return ev.RuntimeSettingsEvent(mic_privacy_mode=ar.mic_privacy_mode if ar is not None else self.daemon.config.audio.mic_privacy_mode, mic_hardware_open=bool(ar.mic_hardware_open) if ar is not None else False, live_mode_enabled=self.live_mode_enabled, active_brain=self._active_brain(), browser_bridge_connected=bool(self.browser_bridge is not None and self.browser_bridge.is_connected), global_hotkey=self.daemon.config.overlay.global_hotkey, overlay_prefs=self.daemon.config.overlay.prefs)

    def broadcast_runtime_settings(self) -> ev.RuntimeSettingsEvent:
        evt = self.snapshot()
        self._emit(evt)
        return evt

    def _detach_live_gate(self) -> None:
        if self._live_gate_detach is not None:
            with contextlib.suppress(Exception):
                self._live_gate_detach()
        self._live_gate_detach = self.live_frame_gate = None

    def cancel_live(self, reason: str = "abort") -> None:
        self._detach_live_gate()
        if self.live_tool_bridge is not None:
            self.live_tool_bridge.cancel_external(reason)

    def _live_tool_handler(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        utterance = str(args.get("utterance") or args.get("command") or args.get("text") or "").strip()
        if utterance:
            out = self.daemon.on_utterance(utterance, ev.TriggerSource.VOICE)
            return {"ok": out.status in {"executed", "dictated"}, "status": out.status, "message": out.message}
        return {"ok": True, "tool": name, "args": args}

    def apply_update(self, event: ev.UpdateRuntimeSettingsEvent) -> ev.RuntimeSettingsEvent:
        ar = self._audio_runner_ref[0] if self._audio_runner_ref else None
        if event.mic_privacy_mode is not None:
            self.daemon.config = self.daemon.config.model_copy(update={"audio": self.daemon.config.audio.model_copy(update={"mic_privacy_mode": event.mic_privacy_mode})})
            if ar is not None:
                setter = getattr(ar, "set_mic_privacy_mode", None)
                if callable(setter):
                    setter(event.mic_privacy_mode)
                elif event.mic_privacy_mode == "standby_gated" and ar.stream is not None and not ar.mic_hardware_open:
                    try:
                        ar._open_mic_hardware(reason="runtime_toggle")
                    except Exception as exc:
                        self._emit(ev.ActionResultEvent(action_id="mic-mode-err", status="rejected", message=f"Mic failed to open ({exc})", tier=ev.ExecutionTier.TIER1, latency_ms=0.0))
                elif event.mic_privacy_mode == "mic_only_on_trigger" and self.daemon.fsm.state == ev.DaemonState.IDLE:
                    ar.close_mic_if_trigger_only("runtime_toggle")

        if event.live_mode_enabled is not None:
            if event.live_mode_enabled:
                env = os.environ if self._environ is None else self._environ
                api_key = (env.get("GEMINI_PAID_API_KEY") or env.get("GEMINI_API_KEY") or "").strip()
                if not api_key:
                    self._detach_live_gate()
                    self.live_mode_enabled, self.live_client, self.live_tool_bridge = False, None, None
                    self._emit(ev.ActionResultEvent(action_id="live-mode-err", status="rejected", message="Gemini Live requires GEMINI_API_KEY to be configured", tier=ev.ExecutionTier.TIER1, latency_ms=0.0))
                    self._emit(ev.StatusUpdateEvent(phase="error", detail="Gemini Live unavailable: missing GEMINI_API_KEY"))
                else:
                    ep = self.daemon.control_plane.begin_task("gemini-live")
                    self.live_client = GeminiLiveClient(api_key, initial_epoch=ep.epoch)
                    self.live_tool_bridge = SafeLiveToolBridge(self.live_client, self._live_tool_handler, gate_check=self.daemon.control_plane.gate.authorize, task_id="gemini-live")
                    self._detach_live_gate()
                    redactor = getattr(self.daemon.agent_loop, "visual_redactor", None) if self.daemon.agent_loop is not None else None
                    redactor_fn = redactor.redact_image if (redactor is not None and getattr(redactor, "ready", False) and self.daemon.config.safety.relax_blindfold_with_visual_redactor) else None
                    if (attached := _v36.attach_live_frame_gate_v36(
                        self._keyframe_ring, self.live_client, loop=self._loop,
                        blindfold_fn=_v36.make_live_frame_blindfold_fn(self.daemon.config),
                        redactor_fn=redactor_fn,
                    )) is not None:
                        self.live_frame_gate, self._live_gate_detach = attached
                    self.live_mode_enabled = True
                    self._emit(ev.StatusUpdateEvent(phase="live", detail="Gemini Live mode enabled"))
            else:
                self.cancel_live("live_mode_disabled")
                self.live_mode_enabled, self.live_client, self.live_tool_bridge = False, None, None
                self._emit(ev.StatusUpdateEvent(phase="idle", detail="Gemini Live mode disabled"))
        if event.overlay_prefs is not None:
            self.daemon.config = self.daemon.config.model_copy(update={"overlay": self.daemon.config.overlay.model_copy(update={"prefs": event.overlay_prefs})})
            persist_overlay_prefs(event.overlay_prefs, self.daemon.config_path)
        return self.broadcast_runtime_settings()


def run_headless_loop(
    *, config_path: Path | None = None, macros_path: Path | None = None, latency_log: Path | None = None,
    dry_run: bool = False, no_audio: bool = True, execution_mode: ev.ExecutionMode | None = None,
    scoped_app: str | None = None, adapter: OSAdapter | None = None,
    systemone_client: SystemOneClient | StructuredChatRouter | None = None,
    commands: Iterable[str] | None = None, install_signal_handlers: bool = True, stop_event: threading.Event | None = None,
) -> int:
    """Entrypoint callable from ``opendive run --headless`` with clean SIGINT/SIGTERM handling."""
    ensure_windows_dpi_aware()
    config, macros, resolved_adapter = _load_runtime_context(config_path, macros_path, scoped_app, dry_run, adapter)
    resolved_client = systemone_client if systemone_client is not None else _sw.build_live_systemone_client(config)
    clap_detector, speech_branch = build_local_audio_components(config) if (not no_audio and commands is None) else (None, None)
    audio_runner: AudioPipelineRunner | None = None
    lat_logger, win_rpc = LatencyLogger(latency_log), None if dry_run else build_win_native_rpc_from_env()
    agent_loop = LiveAgentLoop(config=config, adapter=resolved_adapter, telemetry=lat_logger, win_native_rpc=win_rpc)
    daemon_ref: list[HeadlessDaemon] = []
    audio_runner_ref: list[AudioPipelineRunner | None] = [None]

    def _on_guard_abort(reason: str) -> None:
        if not daemon_ref:
            return
        d = daemon_ref[0]
        if reason == "mouse_override" and d.fsm.state in {ev.DaemonState.EXECUTING, ev.DaemonState.AWAITING_CONFIRM}:
            d.handle_mouse_takeover("mouse_override")
        else:
            d.on_abort(reason)
            if audio_runner_ref[0] is not None:
                audio_runner_ref[0].close_mic_if_trigger_only(reason)

    override_guard = PhysicalOverrideGuard(on_abort=_on_guard_abort, mouse_override_px=float(config.safety.mouse_override_px))
    live_guard = LiveInputGuard(override_guard, assistive_pointer_tolerance=config.safety.assistive_pointer_tolerance)
    daemon = HeadlessDaemon(config=config, macros=macros, adapter=resolved_adapter, systemone_client=resolved_client, speech_branch=speech_branch, latency_logger=lat_logger, dry_run=dry_run, agent_loop=agent_loop, execution_mode=execution_mode, input_guard=override_guard)
    daemon_ref.append(daemon)
    daemon.refresh_keyterms()
    if commands is None and not dry_run:
        live_guard.start(require_attached=(daemon.execution_mode == ev.ExecutionMode.DRIVE))
    if not no_audio and commands is None:
        audio_runner = audio_runner_ref[0] = AudioPipelineRunner(daemon, stream=DuplexAudioStream(config.audio), clap_detector=clap_detector, speech_branch=speech_branch)
    shutdown, previous_handlers = (stop_event or threading.Event()), {}
    if install_signal_handlers and threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda _s, _f: shutdown.set())
    try:
        if audio_runner is not None:
            try:
                audio_runner.start()
                log_diag(f"audio_started: mode={audio_runner.mic_privacy_mode} mic_open={audio_runner.mic_hardware_open} stt={type(getattr(audio_runner.speech_branch, 'transcriber', None)).__name__}")
            except Exception as exc:
                log_diag(f"audio_start_failed: {exc!r}")
                audio_runner = audio_runner_ref[0] = None
                print(f"[opendive] Mic failed to open ({exc}); run `opendive doctor`", file=sys.stderr)
        if commands is not None:
            for cmd in commands:
                if shutdown.is_set():
                    break
                daemon.on_utterance(cmd, ev.TriggerSource.CLI)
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

def run_idle_housekeeping(
    learning_runtime: Any | None, *, idle_seconds: float, battery_guard: Any | None = None,
    emit: Callable[[Any], None] | None = None, reflector_fn: Any | None = None,
    ram_gb: float = 8.0, is_windows: bool = False, online: bool = True, now: int | None = None,
) -> Any:
    return _v36.run_idle_housekeeping_v36(learning_runtime, idle_seconds=idle_seconds, battery_guard=battery_guard, emit=emit, reflector_fn=reflector_fn, ram_gb=ram_gb, is_windows=is_windows, online=online, now=now)


async def run_ws_server_loop(
    *, config_path: Path | None = None, macros_path: Path | None = None, latency_log: Path | None = None,
    dry_run: bool = False, no_audio: bool = True, execution_mode: ev.ExecutionMode | None = None, scoped_app: str | None = None,
    port: int | None = None, stdin_watchdog: bool = True, emit_handshake: bool = True, adapter: OSAdapter | None = None,
    learning_runtime: Any | None = None, keyframe_watcher: Any | None = None, keyframe_ring: Any | None = None, battery_guard: Any | None = None,
) -> int:
    """Run the authenticated loopback WebSocket daemon for the Tauri v2 overlay sidecar."""
    init_daemon_log()
    ensure_windows_dpi_aware()
    config, macros, resolved_adapter = _load_runtime_context(config_path, macros_path, scoped_app, dry_run, adapter)
    llama_mgr = LocalLlamaManager(config)
    if not dry_run and (not config.router.skip_systemone_on_explicit_trigger or config.profile in {"local_8gb", "local_16gb"}):
        llama_mgr.ensure_running(wait_s=6.0)
    resolved_client, readiness = _sw.build_live_systemone_client(config), diagnose_router_readiness(config, auto_started=llama_mgr.auto_started)
    loop, shutdown_evt, server_holder = asyncio.get_running_loop(), asyncio.Event(), []
    audio_runner_ref: list[AudioPipelineRunner | None] = [None]
    from opendive_daemon.circle_to_ask import (
        CircleListenCoordinator,
        build_circle_voice_interceptor,
        handle_circle_ask_client_event,
    )
    from opendive_daemon.session_triggers import _detect_screen_size

    circle_listen = CircleListenCoordinator()
    micro_acks = create_runtime_micro_acks(config, dry_run=dry_run, no_audio=no_audio, audio_runner_ref=audio_runner_ref)

    def _on_daemon_event(event: Any) -> None:
        et = getattr(event, "type", "")
        if et != "audio_level":
            log_diag(f"event_out: {et} {event.model_dump() if hasattr(event, 'model_dump') else event}")
        handle_micro_ack_event(micro_acks, event)
        if isinstance(event, ev.StateChangedEvent) and audio_runner_ref[0] is not None:
            ar = audio_runner_ref[0]
            if event.state == ev.DaemonState.AWAITING_CONFIRM:
                async def _open_confirm_mic() -> None:
                    await asyncio.to_thread(ar.sync_confirm_mic, True)
                    if runtime_ctrl_ref:
                        runtime_ctrl_ref[0].broadcast_runtime_settings()
                loop.call_soon_threadsafe(lambda: asyncio.create_task(_open_confirm_mic()))
            elif event.previous_state == ev.DaemonState.AWAITING_CONFIRM:
                async def _close_confirm_mic() -> None:
                    await asyncio.to_thread(ar.sync_confirm_mic, False)
                    if runtime_ctrl_ref:
                        runtime_ctrl_ref[0].broadcast_runtime_settings()
                loop.call_soon_threadsafe(lambda: asyncio.create_task(_close_confirm_mic()))
        if server_holder:
            srv = server_holder[0]
            loop.call_soon_threadsafe(lambda: asyncio.create_task(srv.broadcast(event)))

    lat_logger = LatencyLogger(latency_log)
    browser_bridge: BrowserBridgeServer | None = None
    runtime_ctrl_ref: list[RuntimeSettingsController] = []
    if config.mcp.browser_bridge_enabled and not dry_run:
        browser_bridge = BrowserBridgeServer(port=config.mcp.browser_bridge_port, safety=config.safety, allowed_extension_ids=config.mcp.browser_bridge_allowed_extension_ids or None, on_status_change=lambda _c: runtime_ctrl_ref[0].broadcast_runtime_settings() if runtime_ctrl_ref else None)
        with contextlib.suppress(OSError):
            await browser_bridge.start()
            log_diag(f"browser_bridge_started: port={browser_bridge.bound_port}")
    win_rpc = None if dry_run else build_win_native_rpc_from_env()
    bundle = _v36.bootstrap_v36_live(config, adapter=resolved_adapter, win_native_rpc=win_rpc, emit=_on_daemon_event, keyframe_ring=keyframe_ring, keyframe_watcher=keyframe_watcher, learning_runtime=learning_runtime, battery_guard=battery_guard, dry_run=dry_run)
    if browser_bridge is not None and bundle.watcher is not None:
        browser_bridge.set_state_trigger_handler(bundle.watcher.on_browser_state_trigger)
    agent_loop = LiveAgentLoop(config=config, adapter=resolved_adapter, browser_bridge=browser_bridge, telemetry=lat_logger, win_native_rpc=win_rpc, keyframe_ring=bundle.ring, keyframe_watcher=bundle.watcher, mog_grounder=bundle.mog_grounder, learning_runtime=bundle.learning_runtime, on_event=_on_daemon_event)
    daemon_ref: list[HeadlessDaemon] = []

    def _on_guard_abort(reason: str) -> None:
        if not daemon_ref:
            return
        d = daemon_ref[0]
        if runtime_ctrl_ref:
            runtime_ctrl_ref[0].cancel_live(reason)
        if reason == "mouse_override" and d.fsm.state in {ev.DaemonState.EXECUTING, ev.DaemonState.AWAITING_CONFIRM}:
            d.handle_mouse_takeover("mouse_override")
        else:
            d.on_abort(reason)
            if audio_runner_ref[0] is not None:
                audio_runner_ref[0].close_mic_if_trigger_only(reason)

    override_guard = PhysicalOverrideGuard(on_abort=_on_guard_abort, mouse_override_px=float(config.safety.mouse_override_px))
    live_guard = LiveInputGuard(override_guard, assistive_pointer_tolerance=config.safety.assistive_pointer_tolerance)
    if bundle.watcher is not None:
        _w = bundle.watcher
        for _attr, _cb in (("on_watcher_mouse_up", lambda inj=False: _w.on_mouse_up(injected=bool(inj))), ("on_watcher_key_event", lambda k, m=frozenset(), inj=False: _w.on_key_event(k, modifiers=m, injected=bool(inj)))):
            if hasattr(live_guard, _attr):
                setattr(live_guard, _attr, _cb)
    resolved_cfg_path = _sw.resolve_default_config_path(config_path) or (user_config_dir() / "config.toml")
    daemon = HeadlessDaemon(config=config, macros=macros, adapter=resolved_adapter, systemone_client=resolved_client, latency_logger=lat_logger, dry_run=dry_run, on_event=_on_daemon_event, agent_loop=agent_loop, execution_mode=execution_mode, input_guard=override_guard, keyframe_ring=bundle.ring, keyframe_watcher=bundle.watcher, learning_runtime=bundle.learning_runtime, config_path=resolved_cfg_path)
    daemon_ref.append(daemon)
    runtime_ctrl = RuntimeSettingsController(daemon, audio_runner_ref=audio_runner_ref, browser_bridge=browser_bridge, emit=_on_daemon_event, keyframe_ring=bundle.ring, loop=loop)
    runtime_ctrl_ref.append(runtime_ctrl)
    broadcast_runtime_settings = runtime_ctrl.broadcast_runtime_settings
    daemon._on_overlay_prefs_changed = lambda _prefs: broadcast_runtime_settings()
    daemon.refresh_keyterms()
    live_guard.start(require_attached=False)
    last_activity = [time.monotonic()]
    bg_tasks: set[asyncio.Task[Any]] = set()

    def _on_ws_connect() -> None:
        broadcast_runtime_settings()
        _on_daemon_event(_v36.make_initial_memory_status_v36(bundle.ring, enabled=config.keyframe_memory.enabled))

    async def _on_client_event(event: ClientEvent) -> None:
        log_diag(f"event_in: {event.type} {event.model_dump()}")
        if isinstance(event, ev.TypedCommandEvent):
            last_activity[0] = time.monotonic()
            if audio_runner_ref[0] is not None:
                if audio_runner_ref[0].speech_branch is not None:
                    audio_runner_ref[0].speech_branch.reset()
                audio_runner_ref[0].close_mic_if_trigger_only("typed_command")
            src = ev.TriggerSource.TYPED if event.source == "hud_pill" else ev.TriggerSource.CLI
            daemon.capture_trigger_context(src)
            cmd_text = event.text

            async def _run_typed_command() -> None:
                try:
                    await asyncio.to_thread(daemon.on_utterance, cmd_text, src)
                except Exception as exc:
                    daemon.on_abort("command_error")
                    _on_daemon_event(ev.ActionResultEvent(action_id="err-typed", status="error", message=f"Command error: {exc}", tier=ev.ExecutionTier.TIER1, latency_ms=0.0))

            # Run off the WS receive coroutine so double_esc / user_click AbortRequestEvent is never blocked.
            t_cmd = asyncio.create_task(_run_typed_command())
            bg_tasks.add(t_cmd)
            t_cmd.add_done_callback(bg_tasks.discard)
        elif isinstance(event, ev.ConfirmDecisionEvent):
            if audio_runner_ref[0] is not None:
                # Close confirm mic asynchronously so clicking "Yes, do it" executes immediately (~0ms vs 2s stall).
                t_mic = asyncio.create_task(asyncio.to_thread(audio_runner_ref[0].sync_confirm_mic, False))
                bg_tasks.add(t_mic)
                t_mic.add_done_callback(bg_tasks.discard)
            await asyncio.to_thread(daemon.confirm_red, event.action_id, approved=(event.decision == "approve"))
            broadcast_runtime_settings()
        elif isinstance(event, ev.AbortRequestEvent):
            circle_listen.clear()
            micro_acks.stop()
            runtime_ctrl.cancel_live(event.reason)
            if event.reason == "mouse_override" and daemon.fsm.state in {ev.DaemonState.EXECUTING, ev.DaemonState.AWAITING_CONFIRM}:
                daemon.handle_mouse_takeover("mouse_override")
            elif event.reason == "hotkey" and daemon.fsm.state in {ev.DaemonState.EXECUTING, ev.DaemonState.ROUTING} and audio_runner_ref[0] is not None:
                daemon.on_abort("hotkey_barge_in")
                await asyncio.to_thread(audio_runner_ref[0].handle_voice_trigger, "arm")
            else:
                daemon.on_abort(event.reason)
                if audio_runner_ref[0] is not None:
                    await asyncio.to_thread(audio_runner_ref[0].close_mic_if_trigger_only, event.reason)
            broadcast_runtime_settings()
        elif isinstance(event, ev.ResumeHoldEvent):
            await asyncio.to_thread(daemon.resume_from_hold, event.task_id, event.epoch, event.action)
        elif isinstance(event, ev.RevisePlanEvent):
            try:
                await asyncio.to_thread(daemon.revise_pending_plan, event.task_id, event.epoch, event.slot, event.value)
            except (ValueError, LookupError) as exc:
                _on_daemon_event(ev.ActionResultEvent(action_id=event.task_id, status="rejected", message=str(exc), tier=ev.ExecutionTier.TIER1, latency_ms=0.0))
        elif isinstance(event, ev.SetModeEvent):
            try:
                if event.mode == ev.ExecutionMode.DRIVE:
                    live_guard.start(require_attached=True)
                daemon.set_mode(event.mode, scoped_app=event.scoped_app, reason="hud_mode_switch")
            except (RuntimeError, PermissionError) as exc:
                _on_daemon_event(ev.ActionResultEvent(action_id="err-mode", status="rejected", message=str(exc), tier=ev.ExecutionTier.TIER1, latency_ms=0.0))
        elif isinstance(event, ev.UpdateRuntimeSettingsEvent):
            runtime_ctrl.apply_update(event)
        elif isinstance(event, ev.VoiceTriggerEvent):
            micro_acks.stop()
            last_activity[0] = time.monotonic()
            if audio_runner_ref[0] is not None:
                await asyncio.to_thread(audio_runner_ref[0].handle_voice_trigger, event.action)
                broadcast_runtime_settings()
            elif event.action in {"arm", "toggle"} and daemon.fsm.state == ev.DaemonState.IDLE:
                daemon.capture_trigger_context(ev.TriggerSource.HOTKEY)
        elif isinstance(event, ev.CircleAskEvent):
            coro = handle_circle_ask_client_event(
                event,
                coordinator=circle_listen,
                daemon=daemon,
                audio_runner=audio_runner_ref[0],
                config=config,
                win_native_rpc=win_rpc,
                screen_size=_detect_screen_size(),
                emit=_on_daemon_event,
                broadcast_runtime_settings=broadcast_runtime_settings,
            )
            if event.mode in {"listen", "cancel"}:
                await coro
            else:
                t_circle = asyncio.create_task(coro)
                bg_tasks.add(t_circle)
                t_circle.add_done_callback(bg_tasks.discard)
        elif isinstance(event, HudFocusChangedEvent):
            # Bug 13a: Focusing the HUD or clicking "Type a command" MUST NOT arm the microphone.
            log_diag(f"hud_focus_changed: focused={event.focused}")
        elif _v36.handle_client_v36_event(event, keyframe_watcher=bundle.watcher, learning_runtime=bundle.learning_runtime, keyframe_ring=bundle.ring, emit=_on_daemon_event):
            pass

    server = LoopbackWsServer(host=config.overlay.ws_host, port=config.overlay.ws_port if port is None else port, on_client_event=_on_client_event, on_client_connect=_on_ws_connect)
    server_holder.append(server)

    audio_runner: AudioPipelineRunner | None = None
    if not no_audio:
        clap_detector, speech_branch = build_local_audio_components(config)
        daemon.speech_branch = speech_branch
        daemon.refresh_keyterms()
        audio_runner = audio_runner_ref[0] = AudioPipelineRunner(daemon, stream=DuplexAudioStream(config.audio), clap_detector=clap_detector, speech_branch=speech_branch)
        audio_runner.utterance_interceptor = build_circle_voice_interceptor(
            coordinator=circle_listen,
            loop=loop,
            daemon=daemon,
            config=config,
            win_native_rpc=win_rpc,
            screen_size_fn=_detect_screen_size,
            emit=_on_daemon_event,
        )
        audio_runner.suppress_empty_toast = circle_listen.is_listening

    await server.start()
    if stdin_watchdog:
        server.attach_stdin_watcher(on_eof=shutdown_evt.set)
    if emit_handshake:
        print(json.dumps({"ws_url": f"{server.url}/events", **server.handover_info()}, separators=(",", ":")), flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, shutdown_evt.set)

    idle_task: asyncio.Task[None] | None = None
    try:
        if audio_runner is not None:
            try:
                audio_runner.start()
                sel = audio_runner.stream.selected_devices if audio_runner.stream else None
                log_diag(f"audio_started: mode={audio_runner.mic_privacy_mode} mic_open={audio_runner.mic_hardware_open} devices={sel} stt={type(getattr(audio_runner.speech_branch, 'transcriber', None)).__name__}")
            except Exception as exc:
                log_diag(f"audio_start_failed: {exc!r}")
                audio_runner = audio_runner_ref[0] = None
                _on_daemon_event(ev.ActionResultEvent(action_id="startup-audio-err", status="rejected", message=f"Mic failed to open ({exc}) - typing still works; run `opendive doctor`", tier=ev.ExecutionTier.TIER1, latency_ms=0.0))
        _on_daemon_event(ev.ModeChangedEvent(mode=daemon.execution_mode, scoped_app=daemon.config.safety.scoped_app, allow_drive_mode=daemon.config.safety.allow_drive_mode, reason="startup"))
        _on_ws_connect()
        if not dry_run:
            _ = loop.create_task(agent_loop.warm_start_vision())
        if not readiness.ready and not dry_run:
            _on_daemon_event(ev.ActionResultEvent(action_id="startup-readiness", status="rejected", message=f"{readiness.title} - {readiness.action_hint}".strip(" -"), tier=ev.ExecutionTier.TIER1, latency_ms=0.0))
        def _idle_hook(idle_s: float, **kw: Any) -> Any:
            return run_idle_housekeeping(bundle.learning_runtime, idle_seconds=idle_s, battery_guard=bundle.battery_guard, emit=_on_daemon_event, **kw)
        daemon._run_idle_housekeeping = _idle_hook  # type: ignore[attr-defined]
        async def _idle_loop() -> None:
            while not shutdown_evt.is_set():
                await asyncio.sleep(30.0)
                if (idle_s := time.monotonic() - last_activity[0]) >= 180.0 and bundle.learning_runtime is not None:
                    with contextlib.suppress(Exception):
                        _idle_hook(idle_s)
        idle_task = loop.create_task(_idle_loop())
        await shutdown_evt.wait()
        return 0
    finally:
        log_diag("daemon_shutdown")
        micro_acks.stop()
        if idle_task is not None:
            idle_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await idle_task
        runtime_ctrl.cancel_live("shutdown")
        bundle.stop()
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


__all__ = ["AudioPipelineRunner", "RuntimeSettingsController", "ServerEvent", "build_local_audio_components", "build_win_native_rpc_from_env", "run_headless_loop", "run_idle_housekeeping", "run_ws_server_loop"]
