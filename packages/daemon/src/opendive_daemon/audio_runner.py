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

from opendive_audio import (
    ClapDetector,
    DuplexAudioStream,
    EarconKind,
    LazyKokoroTts,
    SpeechBranch,
    SplitAecBridge,
    synthesize_earcon,
)
from opendive_audio.finalizer_worker import (
    FinalizationJob,
    FinalizationOutcome,
    SttFinalizerWorker,
    UtteranceResult,
)
from opendive_daemon.diag_log import log_diag
from opendive_daemon.headless import HeadlessDaemon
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
        self,
        daemon: HeadlessDaemon,
        *,
        stream: DuplexAudioStream | None = None,
        aec_bridge: SplitAecBridge | None = None,
        clap_detector: ClapDetector | None = None,
        speech_branch: SpeechBranch | None = None,
        tts: LazyKokoroTts | None = None,
        enable_earcons: bool = True,
        finalizer_worker: SttFinalizerWorker | None = None,
        async_finalize: bool | None = None,
    ) -> None:
        self.daemon = daemon
        self.stream = stream
        self.aec_bridge = aec_bridge or SplitAecBridge(
            daemon.config.audio,
            bypass_ns_for_stt=daemon.config.audio.bypass_ns_for_stt,
        )
        self.clap_detector = clap_detector
        self.speech_branch = speech_branch
        if self.speech_branch is not None and getattr(self.speech_branch, "on_partial", None) is None:
            self.speech_branch.on_partial = self._on_partial_transcript
        self.tts = tts or LazyKokoroTts(daemon.config.audio)
        self.enable_earcons = enable_earcons
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="opendive-audio")
        self._dispatch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opendive-dispatch")
        self._stop_event = threading.Event()
        self._pump_thread: threading.Thread | None = None
        self._frames_processed = 0
        self._armed_since_monotonic: float | None = None
        self._last_speech_monotonic: float = 0.0
        use_async = (
            async_finalize
            if async_finalize is not None
            else (stream is not None or finalizer_worker is not None)
        )
        self.finalizer_worker: SttFinalizerWorker | None = finalizer_worker
        if use_async and isinstance(self.speech_branch, SpeechBranch):
            if self.finalizer_worker is None:
                self.finalizer_worker = SttFinalizerWorker(
                    on_utterance=self._on_async_utterance,
                    on_empty=self._on_async_empty,
                    on_error=self._on_async_error,
                )
            else:
                if self.finalizer_worker.on_utterance is None:
                    self.finalizer_worker.on_utterance = self._on_async_utterance
                if self.finalizer_worker.on_empty is None:
                    self.finalizer_worker.on_empty = self._on_async_empty
                if self.finalizer_worker.on_error is None:
                    self.finalizer_worker.on_error = self._on_async_error
            self.speech_branch.finalizer_worker = self.finalizer_worker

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

    def _on_partial_transcript(self, text: str, latency_ms: float) -> None:
        if self.daemon.on_event is None or not text.strip():
            return
        self.daemon.on_event(
            TranscriptUpdateEvent(
                text=text.strip(),
                is_final=False,
                source=TriggerSource.VOICE,
                latency_ms=max(0.0, float(latency_ms)),
            )
        )

    def handle_voice_trigger(self, action: str) -> None:
        """Handle explicit tap-toggle or push-to-talk hotkey lifecycle without focus theft."""
        if action == "cancel":
            self._armed_since_monotonic = None
            if self.finalizer_worker is not None:
                self.finalizer_worker.cancel_pending()
            self.daemon.on_abort("hotkey")
            return
        if action in {"arm", "toggle"}:
            if self.daemon.fsm.state == DaemonState.IDLE:
                self.daemon._armed_trigger = TriggerSource.HOTKEY
                self.reset_arm_timer()
                evt = self.daemon.fsm.arm(TriggerSource.HOTKEY, reason="hotkey_ctrl_space")
                if self.daemon.on_event is not None:
                    self.daemon.on_event(evt)
                self.play_earcon("arm")
            elif action == "toggle" and self.daemon.fsm.state == DaemonState.ARMED:
                if self.speech_branch is not None and getattr(self.speech_branch, "_speech_active", False):
                    self.handle_voice_trigger("ptt_release")
                else:
                    self._armed_since_monotonic = None
                    self.daemon.on_abort("hotkey")
            return
        if action == "ptt_release" and self.daemon.fsm.state in {DaemonState.ARMED, DaemonState.DICTATING}:
            if self.speech_branch is None:
                return
            is_dict = self.daemon.fsm.state == DaemonState.DICTATING
            if self.daemon.on_event is not None:
                self.daemon.on_event(
                    StatusUpdateEvent(phase="transcribing", detail="Finishing transcript…")
                )

            if self.finalizer_worker is not None and isinstance(self.speech_branch, SpeechBranch):
                had_audio = bool(
                    self.speech_branch._speech_active
                    or self.speech_branch._speech_chunks
                    or self.speech_branch._preroll
                )
                if had_audio:
                    self.speech_branch.force_finalize(is_dictation=is_dict, async_finalize=True)
                elif not self.finalizer_worker.in_flight and self.daemon.fsm.state == DaemonState.ARMED:
                    self._armed_since_monotonic = None
                    self.daemon.on_abort("ptt_empty")
                return

            def _finalize_ptt() -> None:
                assert self.speech_branch is not None
                utt = self.speech_branch.force_finalize(is_dictation=is_dict)
                if utt is not None:
                    self._emit_and_dispatch_utterance(utt)
                elif self.daemon.fsm.state == DaemonState.ARMED:
                    self._armed_since_monotonic = None
                    self.daemon.on_abort("ptt_empty")

            self._dispatch_executor.submit(_finalize_ptt)

    def _on_async_utterance(self, utt: UtteranceResult) -> None:
        log_diag(f"audio: async_utterance={utt.text!r} stt_ms={utt.stt_ms:.1f}")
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
        self._dispatch_executor.submit(self._dispatch_utterance, utt)

    def _on_async_empty(self, outcome: FinalizationOutcome) -> None:
        _ = outcome
        if self.daemon.fsm.state != DaemonState.ARMED:
            return
        dbg = getattr(getattr(self.speech_branch, "transcriber", None), "last_debug", "")
        log_diag(f"audio: async_empty_transcript -> aborting ARMED ({dbg})")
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

    def _on_async_error(self, exc: Exception, _job: FinalizationJob) -> None:
        log_diag(f"audio: finalizer_error={exc!r}")
        if self.daemon.fsm.state == DaemonState.ARMED:
            self._armed_since_monotonic = None
            self.daemon.on_abort("stt_finalizer_error")
            if self.daemon.on_event is not None:
                self.daemon.on_event(
                    ActionResultEvent(
                        action_id="err-voice",
                        status="error",
                        message=f"Speech transcription error: {exc}",
                        tier=ExecutionTier.TIER1,
                        latency_ms=0.0,
                    )
                )

    def _emit_and_dispatch_utterance(self, utt: Any) -> None:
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
        self._dispatch_utterance(utt)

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
                if getattr(self.speech_branch, "_speech_active", False) or (
                    self.finalizer_worker is not None and self.finalizer_worker.in_flight
                ):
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
                if self.finalizer_worker is not None and self.finalizer_worker.in_flight:
                    if self.daemon.on_event is not None:
                        self.daemon.on_event(
                            StatusUpdateEvent(phase="transcribing", detail="Finishing transcript…")
                        )
                else:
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
        if self.finalizer_worker is not None:
            with contextlib.suppress(Exception):
                self.finalizer_worker.stop(timeout_s=2.0)
        if self.stream is not None:
            with contextlib.suppress(Exception):
                self.stream.stop()
        if self.speech_branch is not None:
            tr = getattr(self.speech_branch, "transcriber", None)
            if tr is not None and hasattr(tr, "close"):
                with contextlib.suppress(Exception):
                    tr.close()
        self.tts.unload()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._dispatch_executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["AudioPipelineRunner"]
