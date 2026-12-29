"""Voice trigger, confirm-mic, and executing-mic lifecycle helpers for AudioPipelineRunner."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import opendive_audio as _oa
from opendive_daemon.diag_log import log_diag
from opendive_protocol.events import DaemonState, StatusUpdateEvent, TriggerSource

if TYPE_CHECKING:
    from opendive_daemon.audio_runner import AudioPipelineRunner


def sync_confirm_mic(runner: AudioPipelineRunner, awaiting: bool) -> bool:
    """Auto-listen with the mic while ``AWAITING_CONFIRM`` so the user can say 'Yes, do it' or 'Cancel'."""
    if not awaiting:
        runner._confirm_since_monotonic = None
        # Cancel any in-flight confirm-mic STT chunk immediately so stale audio can never
        # fire spoken_steer after the user clicks Approve and cancel their approved action!
        if runner.finalizer_worker is not None:
            runner.finalizer_worker.cancel_pending()
        if hasattr(runner.speech_branch, "reset"):
            runner.speech_branch.reset()  # type: ignore[union-attr]
        with runner._mic_lock:
            runner._mic_session_gen += 1
        if runner.daemon.fsm.state not in {DaemonState.ARMED, DaemonState.DICTATING}:
            runner.close_mic_if_trigger_only("confirm_resolved")
        return False
    if runner.daemon.fsm.state != DaemonState.AWAITING_CONFIRM:
        return False
    if hasattr(runner.speech_branch, "reset"):
        runner.speech_branch.reset()  # type: ignore[union-attr]
    if runner.stream is not None:
        try:
            runner._open_mic_hardware(reason="awaiting_confirm")
        except Exception as exc:
            log_diag(f"audio: confirm_mic_open_failed={exc!r}")
            return False
    runner._confirm_since_monotonic = time.monotonic()
    if runner.daemon.on_event is not None:
        runner.daemon.on_event(StatusUpdateEvent(phase="listening", detail="Listening - say 'Yes, do it' or 'Cancel'…"))
    return True


def sync_executing_mic(runner: AudioPipelineRunner, state: DaemonState) -> bool:
    """Open hardware mic strictly during ``EXECUTING`` (enabled & no call); drop on ``IDLE``/``HELD``."""
    if runner.mic_privacy_mode != "mic_only_on_trigger":
        return runner._mic_hardware_open
    if state in {DaemonState.ARMED, DaemonState.DICTATING}:
        return runner._mic_hardware_open
    enabled = runner.daemon.config.audio.exec_interrupt_enabled
    gate = runner.exec_interrupt_gate
    want_open, reason = (
        gate.should_mic_be_open(state, enabled=enabled)
        if gate is not None
        else (
            state == DaemonState.EXECUTING and enabled,
            "executing_interrupt_gate" if state == DaemonState.EXECUTING and enabled else f"state_{state.value.lower()}",
        )
    )
    if want_open:
        if not runner._mic_hardware_open and runner.stream is not None:
            runner._open_mic_hardware(reason=reason)
        return runner._mic_hardware_open
    if gate is not None:
        gate.reset()
    runner.close_mic_if_trigger_only(reason)
    return False


def handle_voice_trigger(runner: AudioPipelineRunner, action: str) -> None:
    """Handle explicit tap-toggle or push-to-talk hotkey lifecycle without focus theft."""
    if action == "ptt_hold":
        if runner.daemon.fsm.state in {DaemonState.ARMED, DaemonState.DICTATING} and hasattr(runner.speech_branch, "set_ptt_held"):
            runner.speech_branch.set_ptt_held(True)  # type: ignore[union-attr]
            runner._last_speech_monotonic = time.monotonic()
        return
    if action == "cancel":
        runner._armed_since_monotonic = None
        if runner.finalizer_worker is not None:
            runner.finalizer_worker.cancel_pending()
        if hasattr(runner.speech_branch, "reset"):
            runner.speech_branch.reset()  # type: ignore[union-attr]
        runner.daemon.on_abort("hotkey")
        runner.close_mic_if_trigger_only("cancel")
        return
    if action in {"arm", "toggle"}:
        if runner.daemon.fsm.state == DaemonState.IDLE:
            with runner._mic_lock:
                runner._mic_session_gen += 1
            if runner.mic_privacy_mode == "mic_only_on_trigger" and runner.stream is not None:
                try:
                    runner._open_mic_hardware(reason=f"trigger_{action}")
                except Exception as exc:
                    log_diag(f"audio: mic_open_failed={exc!r}")
                    runner._emit_error("mic-open-err", "rejected", f"Mic failed to open ({exc}); run `opendive doctor`")
                    return
            runner.daemon._armed_trigger = TriggerSource.HOTKEY
            runner.daemon.capture_trigger_context(TriggerSource.HOTKEY)
            if hasattr(runner.speech_branch, "reset"):
                runner.speech_branch.reset()  # type: ignore[union-attr]
            runner.reset_arm_timer()
            evt = runner.daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey_ctrl_space")
            if runner.daemon.on_event is not None:
                runner.daemon.on_event(evt)
                if runner.mic_privacy_mode == "mic_only_on_trigger":
                    runner.daemon.on_event(StatusUpdateEvent(phase="listening", detail="Mic active"))
            runner.play_earcon("arm")
        elif action == "toggle" and runner.daemon.fsm.state == DaemonState.ARMED:
            if runner.finalizer_worker is not None and runner.finalizer_worker.in_flight:
                return
            if runner.speech_branch is not None and getattr(runner.speech_branch, "_speech_active", False):
                handle_voice_trigger(runner, "ptt_release")
            else:
                runner._armed_since_monotonic = None
                runner.daemon.on_abort("hotkey")
                runner.close_mic_if_trigger_only("toggle_cancel")
        return
    if action == "ptt_release" and runner.daemon.fsm.state in {DaemonState.ARMED, DaemonState.DICTATING}:
        if hasattr(runner.speech_branch, "set_ptt_held"):
            runner.speech_branch.set_ptt_held(False)  # type: ignore[union-attr]
        if runner.speech_branch is None:
            if runner.daemon.fsm.state == DaemonState.ARMED:
                runner.close_mic_if_trigger_only("ptt_release_no_branch")
            return
        is_dict = runner.daemon.fsm.state == DaemonState.DICTATING
        if runner.daemon.on_event is not None:
            runner.daemon.on_event(StatusUpdateEvent(phase="transcribing", detail="Finishing transcript…"))
        if runner.finalizer_worker is not None and isinstance(runner.speech_branch, _oa.SpeechBranch):
            close_reason: str | None = None
            with runner._frame_lock:
                runner._drain_stream_frames()
                if runner.finalizer_worker.in_flight and not runner.speech_branch._speech_active:
                    log_diag("audio: ptt_release_skip_double_finalize reason=finalizer_in_flight")
                    close_reason = None if is_dict else "ptt_release"
                else:
                    sb = runner.speech_branch
                    if sb._speech_active or sb._speech_chunks or sb._ptt_raw_chunks or sb._preroll:
                        if runner.daemon._armed_trigger is None:
                            runner.daemon._armed_trigger = TriggerSource.HOTKEY
                        sb.force_finalize(is_dictation=is_dict, async_finalize=True)
                        close_reason = None if is_dict else "ptt_release"
                    elif not runner.finalizer_worker.in_flight and runner.daemon.fsm.state == DaemonState.ARMED:
                        runner._armed_since_monotonic = None
                        runner.daemon.on_abort("ptt_empty")
                        close_reason = "ptt_empty"
            # Release _frame_lock BEFORE closing mic hardware to prevent _frame_lock <-> _mic_lock inversion.
            if close_reason is not None:
                runner.close_mic_if_trigger_only(close_reason)
            return

        def _finalize_ptt() -> None:
            assert runner.speech_branch is not None
            with runner._frame_lock:
                runner._drain_stream_frames()
                utt = runner.speech_branch.force_finalize(is_dictation=is_dict)
            if utt is not None:
                runner._emit_and_dispatch_utterance(utt)
            elif runner.daemon.fsm.state == DaemonState.ARMED:
                runner._armed_since_monotonic = None
                runner.daemon.on_abort("ptt_empty")
                runner.close_mic_if_trigger_only("ptt_empty")

        runner._dispatch_executor.submit(_finalize_ptt)
