"""Live HUD runtime settings controller (mic privacy mode, Gemini Live bridge, overlay prefs)."""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon.overlay_prefs_voice import persist_overlay_prefs
from opendive_mcp.gemini_live_client import GeminiLiveClient, SafeLiveToolBridge
from opendive_protocol import events as ev

if TYPE_CHECKING:
    from opendive_daemon.audio_runner import AudioPipelineRunner
    from opendive_daemon.browser_bridge import BrowserBridgeServer
    from opendive_daemon.headless import HeadlessDaemon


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
        return ev.RuntimeSettingsEvent(
            mic_privacy_mode=ar.mic_privacy_mode if ar is not None else self.daemon.config.audio.mic_privacy_mode,
            mic_hardware_open=bool(ar.mic_hardware_open) if ar is not None else False,
            live_mode_enabled=self.live_mode_enabled,
            talkback_enabled=bool(self.daemon.config.audio.talkback_enabled),
            active_brain=self._active_brain(),
            browser_bridge_connected=bool(self.browser_bridge is not None and self.browser_bridge.is_connected),
            global_hotkey=self.daemon.config.overlay.global_hotkey,
            overlay_prefs=self.daemon.config.overlay.prefs,
        )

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
            self.daemon.config = self.daemon.config.model_copy(
                update={"audio": self.daemon.config.audio.model_copy(update={"mic_privacy_mode": event.mic_privacy_mode})}
            )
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
        if event.talkback_enabled is not None:
            self.daemon.config = self.daemon.config.model_copy(
                update={"audio": self.daemon.config.audio.model_copy(update={"talkback_enabled": bool(event.talkback_enabled)})}
            )
            self._emit(ev.StatusUpdateEvent(phase="idle", detail="Talk-Back voice enabled" if event.talkback_enabled else "Talk-Back voice muted"))
        if event.overlay_prefs is not None:
            self.daemon.config = self.daemon.config.model_copy(
                update={"overlay": self.daemon.config.overlay.model_copy(update={"prefs": event.overlay_prefs})}
            )
            persist_overlay_prefs(event.overlay_prefs, self.daemon.config_path)
        return self.broadcast_runtime_settings()
