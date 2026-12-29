"""Real-time audio pipeline runner bridging full-duplex audio, streaming STT, and HeadlessDaemon."""

from __future__ import annotations

import contextlib
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

import opendive_audio as _oa
from opendive_audio import finalizer_worker as _fw
from opendive_daemon import audio_triggers as _at
from opendive_daemon.diag_log import log_diag
from opendive_daemon.headless import HeadlessDaemon
from opendive_daemon.speculative_speech import SpeculativeSpeechCoordinator
from opendive_protocol.config import MicPrivacyMode
from opendive_protocol.events import (
    ActionResultEvent,
    AudioLevelEvent,
    DaemonState,
    ExecutionTier,
    StatusUpdateEvent,
    TranscriptUpdateEvent,
    TriggerSource,
)


class AudioPipelineRunner:
    """Binds ``DuplexAudioStream -> SplitAecBridge -> ClapDetector + SpeechBranch -> HeadlessDaemon``."""

    def __init__(
        self, daemon: HeadlessDaemon, *, stream: _oa.DuplexAudioStream | None = None,
        aec_bridge: _oa.SplitAecBridge | None = None, clap_detector: _oa.ClapDetector | None = None,
        speech_branch: _oa.SpeechBranch | None = None, tts: _oa.LazyKokoroTts | None = None,
        enable_earcons: bool = True, finalizer_worker: _fw.SttFinalizerWorker | None = None,
        async_finalize: bool | None = None, exec_interrupt_gate: _oa.ExecInterruptGate | None = None,
    ) -> None:
        self.daemon, self.stream = daemon, stream
        self.aec_bridge = aec_bridge or _oa.SplitAecBridge(daemon.config.audio, bypass_ns_for_stt=daemon.config.audio.bypass_ns_for_stt)
        self.clap_detector, self.speech_branch = clap_detector, speech_branch
        self.exec_interrupt_gate = exec_interrupt_gate
        if self.exec_interrupt_gate is not None and getattr(self.exec_interrupt_gate, "watch_phrase_matcher", None) is None:
            self.exec_interrupt_gate.watch_phrase_matcher = lambda txt: self.daemon.watch_rules.match(txt) is not None
        if self.speech_branch is not None and getattr(self.speech_branch, "on_partial", None) is None:
            self.speech_branch.on_partial = self._on_partial_transcript
        self.tts = tts or _oa.LazyKokoroTts(daemon.config.audio)
        self.enable_earcons = enable_earcons
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="opendive-audio")
        self._dispatch_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="opendive-dispatch")
        self._stop_event, self._mic_open_event = threading.Event(), threading.Event()
        self._mic_lock, self._frame_lock = threading.RLock(), threading.RLock()
        self._mic_hardware_open = self._started = False
        self._mic_session_gen = 0
        self._last_mic_cold_open_ms: float | None = None
        self._pump_thread: threading.Thread | None = None
        self._frames_processed, self._last_speech_monotonic = 0, 0.0
        self._armed_since_monotonic: float | None = None
        self._confirm_since_monotonic: float | None = None
        self.utterance_interceptor: Any | None = None
        self.suppress_empty_toast: Any | None = None
        self.speculative_speech = SpeculativeSpeechCoordinator(daemon)
        use_async = async_finalize if async_finalize is not None else (stream is not None or finalizer_worker is not None)
        self.finalizer_worker: _fw.SttFinalizerWorker | None = finalizer_worker
        if use_async and isinstance(self.speech_branch, _oa.SpeechBranch):
            self.finalizer_worker = self.finalizer_worker or _fw.SttFinalizerWorker()
            self.finalizer_worker.on_utterance = self.finalizer_worker.on_utterance or self._on_async_utterance
            self.finalizer_worker.on_empty = self.finalizer_worker.on_empty or self._on_async_empty
            self.finalizer_worker.on_error = self.finalizer_worker.on_error or self._on_async_error
            self.speech_branch.finalizer_worker = self.finalizer_worker

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    @property
    def mic_privacy_mode(self) -> MicPrivacyMode:
        return self.daemon.config.audio.mic_privacy_mode

    @property
    def mic_hardware_open(self) -> bool:
        return self._mic_hardware_open

    @property
    def last_mic_cold_open_ms(self) -> float | None:
        return self._last_mic_cold_open_ms

    def _emit_error(self, action_id: str, status: str, message: str) -> None:
        if self.daemon.on_event is not None:
            self.daemon.on_event(ActionResultEvent(action_id=action_id, status=status, message=message, tier=ExecutionTier.TIER1, latency_ms=0.0))  # type: ignore[arg-type]

    def _ensure_pump_thread_locked(self) -> None:
        if self.stream is None or not self._started or self._stop_event.is_set():
            return
        if not callable(getattr(self.stream, "read_frame", None)):
            return
        if self._pump_thread is None or not self._pump_thread.is_alive():
            self._pump_thread = threading.Thread(target=self._pump_loop, name="opendive-audio-pump", daemon=True)
            self._pump_thread.start()

    def _open_mic_hardware(self, reason: str = "trigger") -> float | None:
        with self._mic_lock:
            if self.stream is None:
                return None
            if self._mic_hardware_open:
                self._mic_session_gen += 1
                self._ensure_pump_thread_locked()
                return self._last_mic_cold_open_ms
            t0 = time.perf_counter()
            self.stream.start()
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            self._last_mic_cold_open_ms = elapsed_ms
            self._mic_hardware_open = True
            self._mic_session_gen += 1
            self._mic_open_event.set()
            self._ensure_pump_thread_locked()
            log_diag(f"audio: mic_open reason={reason} cold_open_ms={elapsed_ms:.1f} mode={self.mic_privacy_mode}")
            return elapsed_ms

    def _close_mic_hardware(self, reason: str = "idle") -> None:
        with self._mic_lock:
            was_open = self._mic_hardware_open
            self._mic_hardware_open = False
            self._mic_open_event.clear()
            if self.stream is not None and (was_open or getattr(self.stream, "is_running", False)):
                with contextlib.suppress(Exception):
                    self.stream.stop()
                log_diag(f"audio: mic_close reason={reason} mode={self.mic_privacy_mode}")

    def close_mic_if_trigger_only(self, reason: str = "idle") -> None:
        """Close the hardware microphone immediately when running in ``mic_only_on_trigger`` mode."""
        if self.mic_privacy_mode == "mic_only_on_trigger":
            self._close_mic_hardware(reason=reason)

    def sync_confirm_mic(self, awaiting: bool) -> bool:
        return _at.sync_confirm_mic(self, awaiting)

    def sync_executing_mic(self, state: DaemonState) -> bool:
        return _at.sync_executing_mic(self, state)

    def play_earcon(self, kind: _oa.EarconKind) -> None:
        if self.enable_earcons and self.stream is not None:
            self.stream.enqueue_playback(_oa.synthesize_earcon(kind, sample_rate=self.daemon.config.audio.sample_rate))

    def reset_arm_timer(self) -> None:
        self._armed_since_monotonic = self._last_speech_monotonic = time.monotonic()

    def _on_partial_transcript(self, text: str, latency_ms: float) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        if self.daemon.on_event is not None:
            self.daemon.on_event(TranscriptUpdateEvent(text=cleaned, is_final=False, source=TriggerSource.VOICE, latency_ms=max(0.0, float(latency_ms))))
        self.speculative_speech.observe_partial(cleaned)

    def _emit_empty_transcript(self, log_prefix: str) -> None:
        dbg = getattr(getattr(self.speech_branch, "transcriber", None), "last_debug", "")
        log_diag(f"audio: {log_prefix} -> aborting ARMED ({dbg})")
        self._armed_since_monotonic = None
        self.speculative_speech.reset()
        silent = bool(callable(self.suppress_empty_toast) and self.suppress_empty_toast())
        self.daemon.on_abort("empty_transcript")
        self.close_mic_if_trigger_only("empty_transcript")
        if silent:
            return
        self.play_earcon("unclear")
        msg = "Mic returned silence - allow OpenDive in System Settings → Privacy & Security → Microphone" if "digital_silence" in dbg else "Didn't catch that - speak clearly or run `opendive doctor` to check mic"
        self._emit_error("empty-voice", "rejected", msg)

    def _drain_stream_frames(self) -> None:
        drain_fn: Any = getattr(self.stream, "drain_frames", None)
        if callable(drain_fn):
            drained: Any = drain_fn()
            for near_160, far_160 in drained:
                if self.daemon.fsm.state not in {DaemonState.ARMED, DaemonState.DICTATING}:
                    break
                self.process_frame_pair(near_160, far_160)

    def handle_voice_trigger(self, action: str) -> None:
        _at.handle_voice_trigger(self, action)

    def _prepare_final_utterance(self, utt: Any, *, prefix: str) -> None:
        log_diag(f"audio: {prefix}={utt.text!r} stt_ms={utt.stt_ms:.1f}")
        self._armed_since_monotonic = None
        if self.daemon.on_event is not None:
            self.daemon.on_event(TranscriptUpdateEvent(text=utt.text, is_final=True, source=utt.trigger_source, latency_ms=max(0.0, float(utt.stt_ms))))
        if self.daemon.fsm.state not in {DaemonState.DICTATING, DaemonState.AWAITING_CONFIRM}:
            self.close_mic_if_trigger_only("utterance_finalized")

    def _on_async_utterance(self, utt: _fw.UtteranceResult) -> None:
        log_diag(f"audio: async_utterance={utt.text!r} stt_ms={utt.stt_ms:.1f}")
        self._armed_since_monotonic = None
        if self.daemon.on_event is not None:
            self.daemon.on_event(TranscriptUpdateEvent(text=utt.text, is_final=True, source=utt.trigger_source, latency_ms=max(0.0, float(utt.stt_ms))))
        self._dispatch_executor.submit(self._dispatch_utterance, utt)
        if self.daemon.fsm.state not in {DaemonState.DICTATING, DaemonState.AWAITING_CONFIRM} and self._mic_hardware_open:
            self.close_mic_if_trigger_only("utterance_finalized")

    def _on_async_empty(self, _outcome: _fw.FinalizationOutcome) -> None:
        if self.daemon.fsm.state == DaemonState.AWAITING_CONFIRM:
            return
        if self.daemon.fsm.state != DaemonState.ARMED:
            self.close_mic_if_trigger_only("async_empty")
            return
        self._emit_empty_transcript("async_empty_transcript")

    def _on_async_error(self, exc: Exception, _job: _fw.FinalizationJob) -> None:
        log_diag(f"audio: finalizer_error={exc!r}")
        if self.daemon.fsm.state == DaemonState.ARMED:
            self._armed_since_monotonic = None
            self.daemon.on_abort("stt_finalizer_error")
            self.close_mic_if_trigger_only("stt_finalizer_error")
            self._emit_error("err-voice", "error", f"Speech transcription error: {exc}")

    def _emit_and_dispatch_utterance(self, utt: Any) -> None:
        self._prepare_final_utterance(utt, prefix="utterance")
        self._dispatch_utterance(utt)

    def process_frame_pair(self, near_160: np.ndarray, far_160: np.ndarray) -> None:
        """Process one 10 ms full-duplex frame pair through AEC3, Branch A, and Branch B."""
        close_mic_reason: str | None = None
        exec_interrupt_utt: str | None = None
        abort_reason: str | None = None
        final_utterances: list[Any] = []
        emit_empty = False
        emit_transcribing = False
        do_periodic = False

        with self._frame_lock:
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

            if self.daemon.fsm.state == DaemonState.EXECUTING and self.exec_interrupt_gate is not None:
                want_open, reason = self.exec_interrupt_gate.should_mic_be_open(DaemonState.EXECUTING, enabled=self.daemon.config.audio.exec_interrupt_enabled)
                if not want_open:
                    self.exec_interrupt_gate.reset()
                    close_mic_reason = reason
                elif (sig := self.exec_interrupt_gate.process_executing_frame(near_160, far_160, state=DaemonState.EXECUTING, split_frame=split, vad=getattr(self.speech_branch, "vad", None))) is not None:
                    exec_interrupt_utt = sig.dispatch_utterance()

            if self.speech_branch is not None:
                cur_state = self.daemon.fsm.state
                if cur_state == DaemonState.ARMED:
                    now = time.monotonic()
                    if self._armed_since_monotonic is None:
                        self._armed_since_monotonic = self._last_speech_monotonic = now
                    if getattr(self.speech_branch, "_speech_active", False) or getattr(self.speech_branch, "_ptt_held", False) or (self.finalizer_worker is not None and self.finalizer_worker.in_flight):
                        self._last_speech_monotonic = now
                    elif (now - self._last_speech_monotonic) >= float(self.daemon.config.audio.armed_silence_timeout_s):
                        log_diag("audio: armed_silence_timeout -> aborting ARMED")
                        self._armed_since_monotonic = None
                        abort_reason = "armed_silence_timeout"
                        close_mic_reason = "armed_silence_timeout"
                        cur_state = DaemonState.IDLE
                else:
                    self._armed_since_monotonic = None
                    if cur_state == DaemonState.AWAITING_CONFIRM:
                        if self._confirm_since_monotonic is not None and (time.monotonic() - self._confirm_since_monotonic) >= 15.0:
                            self._confirm_since_monotonic = None
                            close_mic_reason = "confirm_mic_timeout"
                    else:
                        self._confirm_since_monotonic = None

                if cur_state in {DaemonState.ARMED, DaemonState.DICTATING, DaemonState.AWAITING_CONFIRM} and self._frames_processed % 3 == 0:
                    self._emit_audio_level(split.branch_b)
                was_speech_active = bool(getattr(self.speech_branch, "_speech_active", False))
                utterances = self.speech_branch.process_frame(split.branch_b, cur_state, raw_frame_160=near_160) if isinstance(self.speech_branch, _oa.SpeechBranch) else self.speech_branch.process_frame(split.branch_b, cur_state)
                now_speech_active = bool(getattr(self.speech_branch, "_speech_active", False))
                if cur_state == DaemonState.ARMED and self.daemon.fsm.state == DaemonState.ARMED and was_speech_active and not now_speech_active and not utterances:
                    if self.finalizer_worker is not None and self.finalizer_worker.in_flight:
                        emit_transcribing = True
                    elif not getattr(self.speech_branch, "last_dropped_transient", False):
                        emit_empty = True
                final_utterances.extend(utterances)

            do_periodic = (self._frames_processed % 100 == 0)

        # Post-lock actions run outside _frame_lock to preserve lock ordering (_mic_lock never under _frame_lock).
        if abort_reason is not None:
            self.daemon.on_abort(abort_reason)
        if close_mic_reason is not None:
            self.close_mic_if_trigger_only(close_mic_reason)
            if close_mic_reason == "confirm_mic_timeout" and self.daemon.fsm.state == DaemonState.AWAITING_CONFIRM and self.daemon.on_event is not None:
                self.daemon.on_event(StatusUpdateEvent(phase="idle", detail="Click Yes or Cancel"))
        if exec_interrupt_utt is not None:
            self.daemon.on_utterance(exec_interrupt_utt, TriggerSource.VOICE)
            if self.daemon.fsm.state == DaemonState.ARMED:
                self.reset_arm_timer()
            self.sync_executing_mic(self.daemon.fsm.state)
        if emit_transcribing and self.daemon.on_event is not None:
            self.daemon.on_event(StatusUpdateEvent(phase="transcribing", detail="Finishing transcript…"))
        elif emit_empty:
            self._emit_empty_transcript("empty_transcript")
        for utt in final_utterances:
            self._prepare_final_utterance(utt, prefix="utterance")
            if self.stream is not None:
                self._dispatch_executor.submit(self._dispatch_utterance, utt)
            else:
                self._dispatch_utterance(utt)
        if do_periodic:
            self.tts.unload_if_idle()
            if self.daemon.fsm.state == DaemonState.IDLE:
                from opendive_os.native_actions import remember_foreground_window
                remember_foreground_window()

    def _dispatch_utterance(self, utt: Any) -> None:
        gen = self._mic_session_gen
        try:
            if callable(self.utterance_interceptor) and self.utterance_interceptor(utt):
                self.play_earcon("confirm")
                return
            pcm = getattr(utt, "audio_pcm", None)
            if self.daemon.config.audio.speaker_lock_enabled and pcm is not None:
                from opendive_audio.speaker_lock import SpeakerLockStore

                store = getattr(self, "_speaker_lock", None)
                if store is None:
                    store = SpeakerLockStore(min_similarity=self.daemon.config.audio.speaker_lock_min_similarity)
                    self._speaker_lock = store
                if utt.trigger_source != TriggerSource.HOTKEY:
                    ver = store.verify(pcm)
                    if not ver.accepted:
                        log_diag(f"speaker_lock_rejected: sim={ver.similarity} reason={ver.reason}")
                        return
            dispatch_text = self.speculative_speech.strip_executed_prefix(utt.text)
            outcome = self.daemon.on_utterance(dispatch_text, utt.trigger_source, stt_ms=utt.stt_ms)
            log_diag(f"dispatch_done: status={outcome.status} tier={outcome.tier} msg={outcome.message!r}")
            if outcome.status in {"executed", "dictated"}:
                if self.daemon.config.audio.speaker_lock_enabled and self.daemon.config.audio.speaker_lock_auto_enroll and pcm is not None:
                    store = getattr(self, "_speaker_lock", None)
                    if store is not None:
                        store.enroll_sample(pcm)
                self.play_earcon("confirm")
            elif outcome.status == "rejected":
                self.play_earcon("unclear")
        except Exception as exc:
            log_diag(f"dispatch_error: {exc!r}")
            if self._mic_session_gen == gen:
                self.daemon.on_abort("dispatch_error")
                self._emit_error("err-voice", "error", f"Voice command error: {exc}")
        finally:
            with self._mic_lock:
                if self._mic_session_gen == gen and self.daemon.fsm.state == DaemonState.IDLE:
                    self.close_mic_if_trigger_only("dispatch_idle")

    def _emit_audio_level(self, frame: np.ndarray) -> None:
        if self.daemon.on_event is None or frame.size == 0:
            return
        arr = np.asarray(frame, dtype=np.float32) / (32768.0 if np.issubdtype(frame.dtype, np.integer) else 1.0)
        peak, rms = float(min(1.0, np.max(np.abs(arr)))), float(np.sqrt(np.mean(arr * arr)))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))
        spec = np.abs(np.fft.rfft(arr))
        bins = np.array_split(spec[1:], 8) if spec.size > 8 else [spec]
        bands = [round(float(min(1.0, np.mean(b) * 0.15)), 4) if b.size else 0.0 for b in bins]
        is_speech = rms > 0.015
        self.daemon.on_event(AudioLevelEvent(rms_db=round(rms_db, 2), peak=round(peak, 4), bands=bands, vad_prob=0.8 if is_speech else 0.1, is_speech=is_speech))

    def _pump_loop(self) -> None:
        assert self.stream is not None
        while not self._stop_event.is_set():
            if not self._mic_hardware_open:
                self._mic_open_event.wait(timeout=0.05)
                self.tts.unload_if_idle()
                continue
            try:
                near_160, far_160 = self.stream.read_frame(timeout=0.05)
            except queue.Empty:
                self.tts.unload_if_idle()
                continue
            try:
                self._executor.submit(self.process_frame_pair, near_160, far_160).result()
            except Exception as exc:
                log_diag(f"audio_pump_error: {exc!r}")
                if self.speech_branch is not None:
                    with contextlib.suppress(Exception):
                        self.speech_branch.reset()
                if self.daemon.fsm.state == DaemonState.ARMED:
                    with contextlib.suppress(Exception):
                        self.daemon.on_abort("audio_frame_error")
                        self.close_mic_if_trigger_only("audio_frame_error")

    def start(self) -> None:
        self._stop_event.clear()
        self._started = True
        if self.stream is not None and self.mic_privacy_mode == "standby_gated":
            self._open_mic_hardware(reason="standby_start")
        else:
            self._mic_hardware_open = False
            self._mic_open_event.clear()
            if callable(pw := getattr(self.stream, "prewarm_devices", None)):
                self._executor.submit(pw, ignore_errors=True)
            log_diag(f"audio: standby_idle privacy_mode={self.mic_privacy_mode} mic_open=False")

    def stop(self) -> None:
        self._started = False
        self.speculative_speech.reset()
        self._stop_event.set()
        self._mic_open_event.set()
        if self._pump_thread is not None and self._pump_thread is not threading.current_thread():
            self._pump_thread.join(timeout=2.0)
        self._pump_thread = None
        if self.finalizer_worker is not None:
            with contextlib.suppress(Exception):
                self.finalizer_worker.stop(timeout_s=2.0)
        self._close_mic_hardware(reason="stop")
        if self.speech_branch is not None:
            tr = getattr(self.speech_branch, "transcriber", None)
            if tr is not None and hasattr(tr, "close"):
                with contextlib.suppress(Exception):
                    tr.close()
        self.tts.unload()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._dispatch_executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["AudioPipelineRunner"]
