"""Activation-gated speech branch: rechunking, Silero VAD v6.3, Smart Turn v3.2, Moonshine .ort."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from opendive_audio.finalizer_worker import (
    SttFinalizerWorker,
    UtteranceResult,
    build_detached_finalize_fn,
    strip_goodbye_word,
)
from opendive_audio.moonshine_stt import (
    SAMPLE_RATE,
    MoonshineArchName,
    MoonshineTranscriberWrapper,
    OptionalWakeWordDetector,
    cache_models_root,
    chunk_to_float32,
    create_cpu_ort_session,
    default_moonshine_model_dir,
    sanitize_keyterms,
    validate_moonshine_model_dir,
)
from opendive_audio.noise_escape import NoiseEscapeTracker
from opendive_audio.smart_turn import SmartTurnV3
from opendive_protocol.config import AudioConfig
from opendive_protocol.events import DaemonState, TriggerSource

DEFAULT_IN_CHUNK = 160
VAD_CHUNK_SAMPLES = 512
VAD_CONTEXT_SAMPLES = 64
VAD_INPUT_SAMPLES = VAD_CHUNK_SAMPLES + VAD_CONTEXT_SAMPLES  # 576
VAD_STATE_SHAPE = (2, 1, 128)


def default_silero_vad_path() -> Path:
    """Resolve default cached path for ``silero_vad.onnx`` (v6.3)."""
    return cache_models_root() / "silero" / "silero_vad.onnx"


class FrameRechunker:
    """Deterministic FIFO rechunker converting 160-sample (10 ms) frames to 512-sample chunks."""

    def __init__(self, in_size: int = DEFAULT_IN_CHUNK, out_size: int = VAD_CHUNK_SAMPLES) -> None:
        if in_size <= 0 or out_size <= 0:
            raise ValueError(f"Chunk sizes must be positive, got {in_size} -> {out_size}")
        self.in_size = in_size
        self.out_size = out_size
        self._buffer: np.ndarray | None = None

    @property
    def pending_samples(self) -> int:
        return 0 if self._buffer is None else int(self._buffer.size)

    def reset(self) -> None:
        """Clear all buffered samples."""
        self._buffer = None

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Push a 1-D ``int16`` or ``float32`` chunk and return all complete ``(out_size,)`` chunks."""
        arr = np.asarray(chunk)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        if arr.ndim != 1:
            raise ValueError(f"FrameRechunker expects 1-D audio chunks, got shape {arr.shape}")
        if arr.dtype not in (np.int16, np.float32):
            arr = arr.astype(np.float32)
        if arr.size == 0:
            return []

        if self._buffer is None or self._buffer.size == 0:
            combined = np.ascontiguousarray(arr)
        elif self._buffer.dtype != arr.dtype:
            combined = np.concatenate((chunk_to_float32(self._buffer), chunk_to_float32(arr)))
        else:
            combined = np.concatenate((self._buffer, arr))

        n_complete = combined.size // self.out_size
        if n_complete == 0:
            self._buffer = combined.copy()
            return []

        consumed = n_complete * self.out_size
        out = [combined[i : i + self.out_size].copy() for i in range(0, consumed, self.out_size)]
        rem = combined[consumed:]
        self._buffer = rem.copy() if rem.size > 0 else None
        return out


class SileroVadOnnx:
    """Silero VAD v6.3 ONNX wrapper with 64-sample rolling context (input ``[1, 576]``)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        session: Any = None,
        sample_rate: int = SAMPLE_RATE,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
        enable_cpu_mem_arena: bool = False,
    ) -> None:
        if session is not None:
            self._session = session
        else:
            resolved = Path(model_path) if model_path is not None else default_silero_vad_path()
            self._session = create_cpu_ort_session(
                resolved,
                intra_op_threads=intra_op_threads,
                inter_op_threads=inter_op_threads,
                enable_cpu_mem_arena=enable_cpu_mem_arena,
            )
        self._sr = np.array(sample_rate, dtype=np.int64)
        self._state = np.zeros(VAD_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros(VAD_CONTEXT_SAMPLES, dtype=np.float32)

    @property
    def state(self) -> np.ndarray:
        return self._state

    @property
    def context(self) -> np.ndarray:
        return self._context

    def reset(self) -> None:
        """Reset recurrent hidden state and 64-sample rolling context to zeros."""
        self._state = np.zeros(VAD_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros(VAD_CONTEXT_SAMPLES, dtype=np.float32)

    def process_chunk(self, chunk_512: np.ndarray) -> float:
        """Run Silero VAD v6.3 on one 512-sample chunk and return speech probability."""
        chunk = chunk_to_float32(chunk_512)
        if chunk.shape != (VAD_CHUNK_SAMPLES,):
            raise ValueError(
                f"SileroVadOnnx requires shape ({VAD_CHUNK_SAMPLES},), got {chunk.shape}"
            )

        model_input = np.concatenate((self._context, chunk))[np.newaxis, :].astype(np.float32)
        outputs = self._session.run(
            None, {"input": model_input, "state": self._state, "sr": self._sr}
        )
        prob = float(np.asarray(outputs[0], dtype=np.float32).reshape(-1)[0])
        self._state = np.asarray(outputs[1], dtype=np.float32)
        self._context = chunk[-VAD_CONTEXT_SAMPLES:].copy()
        return prob


class StreamingTranscriber(Protocol):
    """Duck-typed STT backend satisfied by ``MoonshineTranscriberWrapper`` and ``WhisperCppTranscriber``."""

    def set_keyterms(self, terms: Sequence[str]) -> None: ...
    def add_audio(self, chunk: np.ndarray, sample_rate: int | None = None) -> None: ...
    def finalize_stream(self) -> tuple[str, float]: ...
    def stop(self) -> None: ...


class SpeechBranch:
    """Activation-gated speech pipeline (Pre-roll -> Rechunker -> Silero VAD -> Smart Turn -> STT)."""

    def __init__(
        self,
        audio_cfg: AudioConfig | None = None,
        *,
        vad: SileroVadOnnx | None = None,
        smart_turn: SmartTurnV3 | None = None,
        transcriber: StreamingTranscriber | None = None,
        wakeword: OptionalWakeWordDetector | None = None,
        finalizer_worker: SttFinalizerWorker | None = None,
        vad_threshold: float = 0.35,
        turn_threshold: float = 0.5,
        silence_chunks_for_turn_check: int = 16,
        max_silence_chunks_fallback: int = 36,
        preroll_chunks: int = 10,
        partial_interval_chunks: int = 5,
        enable_noise_escape: bool = True,
        on_partial: Callable[[str, float], None] | None = None,
        on_utterance: Callable[[UtteranceResult], None] | None = None,
        on_wakeword: Callable[[], None] | None = None,
    ) -> None:
        self.audio_cfg = audio_cfg or AudioConfig()
        self.rechunker = FrameRechunker(
            in_size=self.audio_cfg.blocksize, out_size=VAD_CHUNK_SAMPLES
        )
        self._raw_rechunker = FrameRechunker(
            in_size=self.audio_cfg.blocksize, out_size=VAD_CHUNK_SAMPLES
        )
        self.vad = vad
        self.smart_turn = smart_turn
        self.transcriber = transcriber
        self.finalizer_worker = finalizer_worker
        self.wakeword = wakeword or OptionalWakeWordDetector(
            self.audio_cfg.wakeword_model_path,
            enable_cpu_mem_arena=self.audio_cfg.enable_cpu_mem_arena,
        )
        self.vad_threshold = vad_threshold
        self.turn_threshold = turn_threshold
        self.silence_chunks_for_turn_check = max(1, silence_chunks_for_turn_check)
        self.max_silence_chunks_fallback = max(
            self.silence_chunks_for_turn_check, max_silence_chunks_fallback
        )
        self.partial_interval_chunks = max(1, int(partial_interval_chunks))
        self.enable_noise_escape = bool(enable_noise_escape)
        self.on_partial = on_partial
        self.on_utterance = on_utterance
        self.on_wakeword = on_wakeword
        self._speech_active = False
        self._speech_chunks: list[np.ndarray] = []
        self._ptt_raw_chunks: list[np.ndarray] = []
        self._preroll: deque[np.ndarray] = deque(maxlen=max(0, int(preroll_chunks)))
        self._silence_chunks = 0
        self._active_chunks = 0
        self._last_partial = ""
        self.last_dropped_transient = False
        self._noise_escape = NoiseEscapeTracker(sample_rate=self.audio_cfg.sample_rate)

    def set_keyterms(self, terms: Sequence[str]) -> None:
        if self.transcriber is not None:
            self.transcriber.set_keyterms(terms)

    def reset(self) -> None:
        self.rechunker.reset()
        self._raw_rechunker.reset()
        self._speech_active = False
        self._speech_chunks.clear()
        self._ptt_raw_chunks.clear()
        self._preroll.clear()
        self._silence_chunks = 0
        self._active_chunks = 0
        self._last_partial = ""
        self._noise_escape.reset_utterance()
        if self.vad is not None:
            self.vad.reset()
        if self.transcriber is not None:
            self.transcriber.stop()

    def force_finalize(self, *, is_dictation: bool = False, async_finalize: bool = False) -> UtteranceResult | None:
        """Immediately finalize buffered speech (PTT release), bypassing NS/VAD suppression when needed."""
        if len(self._ptt_raw_chunks) > len(self._speech_chunks):
            self._speech_chunks = list(self._ptt_raw_chunks)
            if self.transcriber is not None:
                self.transcriber.stop()
                if callable(start_fn := getattr(self.transcriber, "start_stream", None)):
                    start_fn()
                for raw_c in self._speech_chunks:
                    self.transcriber.add_audio(raw_c, self.audio_cfg.sample_rate)
            self._preroll.clear()
        elif not self._speech_active and not self._speech_chunks:
            if not self._preroll:
                return None
            for pre in self._preroll:
                self._speech_chunks.append(pre)
                if self.transcriber is not None:
                    self.transcriber.add_audio(pre, self.audio_cfg.sample_rate)
            self._preroll.clear()
        return self._finalize(is_dictation=is_dictation, turn_prob=1.0, turn_ms=0.0, allow_async=async_finalize)

    def _poll_streaming_partial(self) -> tuple[str, bool]:
        getter = getattr(self.transcriber, "get_partial_text", None)
        raw_partial = str(getter() or "").strip() if callable(getter) else ""
        if not raw_partial:
            return ("", False)
        cleaned, had_goodbye = strip_goodbye_word(raw_partial)
        display = cleaned if had_goodbye and cleaned else raw_partial
        if display != self._last_partial:
            self._last_partial = display
            if self.on_partial is not None:
                self.on_partial(display, float(self._active_chunks) * 32.0)
        return (display, bool(had_goodbye and cleaned))

    def _finalize(self, *, is_dictation: bool, turn_prob: float, turn_ms: float, allow_async: bool = True) -> UtteranceResult | None:
        chunks = list(self._speech_chunks)
        self._speech_active = False
        self._speech_chunks.clear()
        self._ptt_raw_chunks.clear()
        self._silence_chunks = self._active_chunks = 0
        self._last_partial = ""
        self._noise_escape.reset_utterance()
        if self.vad is not None:
            self.vad.reset()

        if allow_async and self.finalizer_worker is not None:
            self.finalizer_worker.submit(
                build_detached_finalize_fn(self.transcriber, chunks),
                is_dictation=is_dictation, turn_probability=turn_prob, turn_latency_ms=turn_ms,
                on_utterance_extra=self.on_utterance,
            )
            return None

        text, stt_ms = (
            self.transcriber.finalize_stream() if self.transcriber is not None else ("", 0.0)
        )
        if not text:
            return None
        cleaned_text, _had_goodbye = strip_goodbye_word(text)
        if not cleaned_text:
            return None
        result = UtteranceResult(
            text=cleaned_text, trigger_source=TriggerSource.VOICE, stt_ms=stt_ms,
            turn_probability=turn_prob, turn_latency_ms=turn_ms, is_dictation=is_dictation,
        )
        if self.on_utterance is not None:
            self.on_utterance(result)
        return result

    def process_frame(
        self,
        frame_160: np.ndarray,
        state: DaemonState,
        *,
        raw_frame_160: np.ndarray | None = None,
    ) -> list[UtteranceResult]:
        """Process one 10 ms frame according to the current ``DaemonState`` gate.

        When ``raw_frame_160`` is provided, VAD runs on ``frame_160`` (noise-suppressed)
        while clean raw mic PCM is fed to the transcriber so WebRTC AGC2/NS never distorts
        Whisper/Moonshine speech accuracy.
        """
        self.last_dropped_transient = False
        if state == DaemonState.IDLE:
            if self._speech_active or self.rechunker.pending_samples > 0:
                self.reset()
            if (
                self.wakeword.enabled
                and self.wakeword.process_chunk(frame_160)
                and self.on_wakeword is not None
            ):
                self.on_wakeword()
            return []
        if state not in (DaemonState.ARMED, DaemonState.DICTATING):
            return []

        is_dictation = state == DaemonState.DICTATING
        emitted: list[UtteranceResult] = []
        raw_chunks = (
            self._raw_rechunker.push(raw_frame_160)
            if raw_frame_160 is not None
            else []
        )
        vad_chunks = self.rechunker.push(frame_160)
        for idx, chunk_512 in enumerate(vad_chunks):
            chunk_f32 = chunk_to_float32(chunk_512)
            stt_f32 = chunk_to_float32(raw_chunks[idx]) if idx < len(raw_chunks) else chunk_f32
            if len(self._ptt_raw_chunks) < 1875:
                self._ptt_raw_chunks.append(stt_f32)
            vad_prob = self.vad.process_chunk(chunk_f32) if self.vad is not None else 1.0
            if vad_prob >= self.vad_threshold:
                if not self._speech_active and self._preroll:
                    # Flush 320 ms pre-roll so the first syllable/word is never clipped.
                    for pre in self._preroll:
                        self._speech_chunks.append(pre)
                        if self.transcriber is not None:
                            self.transcriber.add_audio(pre, self.audio_cfg.sample_rate)
                    self._preroll.clear()
                self._speech_active = True
                self._silence_chunks = 0
                self._active_chunks += 1
                self._speech_chunks.append(stt_f32)
                if self.transcriber is not None:
                    self.transcriber.add_audio(stt_f32, self.audio_cfg.sample_rate)
                noise_escaped = (
                    self.enable_noise_escape
                    and self._noise_escape.observe_active(stt_f32, speech_detected=True)
                )
                goodbye_hit = False
                if self._active_chunks % self.partial_interval_chunks == 0:
                    _, goodbye_hit = self._poll_streaming_partial()
                if (goodbye_hit or noise_escaped) and (
                    res := self._finalize(is_dictation=is_dictation, turn_prob=1.0, turn_ms=0.0)
                ):
                    emitted.append(res)
                continue
            if not self._speech_active:
                if self.enable_noise_escape:
                    self._noise_escape.observe_idle(stt_f32)
                self._preroll.append(stt_f32)
                continue

            self._silence_chunks += 1
            self._active_chunks += 1
            self._speech_chunks.append(stt_f32)
            if self.transcriber is not None:
                self.transcriber.add_audio(stt_f32, self.audio_cfg.sample_rate)
            if self._active_chunks % self.partial_interval_chunks == 0:
                _, goodbye_hit = self._poll_streaming_partial()
                if goodbye_hit and (
                    res := self._finalize(is_dictation=is_dictation, turn_prob=1.0, turn_ms=0.0)
                ):
                    emitted.append(res)
                    continue
            if self._silence_chunks < self.silence_chunks_for_turn_check:
                continue

            if self.smart_turn is not None:
                pred = self.smart_turn.predict_endpoint(
                    np.concatenate(self._speech_chunks), threshold=self.turn_threshold
                )
                turn_done = pred.complete or (
                    self._silence_chunks >= self.max_silence_chunks_fallback
                )
                turn_prob, turn_ms = pred.probability, pred.latency_ms
            else:
                turn_done, turn_prob, turn_ms = True, 1.0, 0.0

            if turn_done:
                voiced_chunks = max(0, self._active_chunks - self._silence_chunks)
                if (
                    getattr(self.transcriber, "prefer_stream_finalize", False)
                    and voiced_chunks < 6
                    and not self._last_partial
                    and not is_dictation
                ):
                    # Drop sub-192 ms key-click/breath transients with zero streaming words.
                    self.reset()
                    self.last_dropped_transient = True
                    continue
                if res := self._finalize(
                    is_dictation=is_dictation, turn_prob=turn_prob, turn_ms=turn_ms
                ):
                    emitted.append(res)
        return emitted


__all__ = [
    "DEFAULT_IN_CHUNK",
    "SAMPLE_RATE",
    "VAD_CHUNK_SAMPLES",
    "VAD_CONTEXT_SAMPLES",
    "VAD_INPUT_SAMPLES",
    "VAD_STATE_SHAPE",
    "FrameRechunker",
    "MoonshineArchName",
    "MoonshineTranscriberWrapper",
    "OptionalWakeWordDetector",
    "SileroVadOnnx",
    "SpeechBranch",
    "UtteranceResult",
    "chunk_to_float32",
    "default_moonshine_model_dir",
    "default_silero_vad_path",
    "sanitize_keyterms",
    "strip_goodbye_word",
    "validate_moonshine_model_dir",
]
