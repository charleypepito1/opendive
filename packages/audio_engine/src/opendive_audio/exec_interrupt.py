"""Hands-free ``EXECUTING``-only interrupt gate with ERLE energy guard and permissive local KWS."""

from __future__ import annotations

import contextlib
import math
import re
import sys
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from opendive_audio.aec_bridge import SplitAudioFrame
from opendive_audio.call_detector import ExternalCallDetector
from opendive_audio.moonshine_stt import SAMPLE_RATE, chunk_to_float32, create_cpu_ort_session
from opendive_audio.speech_branch import VAD_CHUNK_SAMPLES, FrameRechunker
from opendive_protocol.events import DaemonState, TriggerSource
from opendive_router.discourse_triggers import DiscourseIntent, evaluate_discourse

DEFAULT_KWS_PHRASES: tuple[str, ...] = ("stop now", "hold on", "thank you", "attends", "merci", "arrête")
ALLOWED_KWS_LICENSES: frozenset[str] = frozenset({"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "bsd"})
_FORBIDDEN_KWS_RE = re.compile(r"openwakeword\.com|wakewordlab|cc-by-4(?:\.0)?|cc-by-nc|non[-_]?commercial|\ba?gpl(?:v?\d)?\b|\blgpl\b|\bcpml\b", re.IGNORECASE)
_EXECUTING_INTERRUPT_INTENTS: frozenset[DiscourseIntent] = frozenset({
    DiscourseIntent.SOFT_STOP_DONE, DiscourseIntent.INTERRUPT_AND_LISTEN,
    DiscourseIntent.INTERRUPT_AND_REDIRECT, DiscourseIntent.HARD_ABORT,
})
_KWS_INTENT_MAP: dict[str, tuple[DiscourseIntent, str]] = {
    "thank you": (DiscourseIntent.SOFT_STOP_DONE, ""),
    "merci": (DiscourseIntent.SOFT_STOP_DONE, ""),
    "hold on": (DiscourseIntent.INTERRUPT_AND_LISTEN, ""),
    "attends": (DiscourseIntent.INTERRUPT_AND_LISTEN, ""),
    "stop now": (DiscourseIntent.HARD_ABORT, "stop"),
    "arrete": (DiscourseIntent.HARD_ABORT, ""),
}

KwsScoreFn = Callable[[np.ndarray], tuple[str, float] | None]


def _fold_phrase(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return " ".join(stripped.split())


def frame_rms_f32(frame: np.ndarray) -> float:
    """Compute normalized ``float32`` RMS in ``[0.0, 1.0+]`` for a PCM frame."""
    arr = chunk_to_float32(frame)
    if arr.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(arr * arr))))


def validate_kws_model_license(model_path: Path | str | None, *, license_spdx: str = "Apache-2.0", source_url: str = "") -> None:
    """Enforce permissive-only SPDX licensing and block hosted/non-commercial KWS weights."""
    lic_norm = license_spdx.strip().lower()
    if (match := _FORBIDDEN_KWS_RE.search(f"{model_path or ''} {source_url} {license_spdx}")) is not None:
        raise ValueError(f"Disallowed KWS model source or license token '{match.group(0)}' (hosted openwakeword.com / wakewordlab / CC-BY-4.0 / GPL / AGPL / noncommercial are forbidden)")
    if lic_norm not in ALLOWED_KWS_LICENSES:
        raise ValueError(f"KWS model license '{license_spdx}' is not in permissive allowlist {sorted(ALLOWED_KWS_LICENSES)}")


class ErleEnergyGuard:
    """Dynamically raises the interrupt VAD/KWS threshold under speaker playback bleed or weak ERLE."""

    def __init__(self, *, base_vad_threshold: float = 0.55, max_threshold: float = 0.96, weak_erle_db: float = 8.0, active_far_rms: float = 0.015) -> None:
        self.base_vad_threshold, self.max_threshold = float(base_vad_threshold), float(max_threshold)
        self.weak_erle_db, self.active_far_rms = float(weak_erle_db), float(active_far_rms)

    def compute_threshold(self, *, far_rms: float, residual_rms: float, erle_db: float | None = None, base_vad_threshold: float | None = None) -> float:
        """Return ERLE-adjusted trigger threshold clamped to ``[base, max_threshold]``."""
        base = self.base_vad_threshold if base_vad_threshold is None else float(base_vad_threshold)
        far, res = max(0.0, float(far_rms)), max(0.0, float(residual_rms))
        if far > 1.0 or res > 1.0:
            far, res = far / 32768.0, res / 32768.0
        if far < self.active_far_rms:
            return min(self.max_threshold, max(0.0, base))
        ratio = far / max(res, 1e-5)
        ratio_penalty = min(0.28, (ratio - 1.0) * 0.08) if ratio > 1.0 else 0.0
        loud_penalty = min(0.12, (far / 0.25) * 0.12) if ratio >= 0.85 else 0.02
        erle_penalty = (0.08 if ratio >= 0.85 else 0.02) if erle_db is None else (((self.weak_erle_db - max(0.0, float(erle_db))) / self.weak_erle_db) * 0.22 if erle_db < self.weak_erle_db else 0.0)
        return min(self.max_threshold, max(base, base + ratio_penalty + loud_penalty + erle_penalty))


@dataclass(frozen=True, slots=True)
class KwsDetection:
    """Result of a local self-trained KWS phrase detection."""

    phrase: str
    score: float
    threshold: float


class LocalKwsHook:
    """Permissive local self-trained ONNX / callback KWS hook for Windows ``EXECUTING`` interrupts."""

    def __init__(
        self, model_path: Path | str | None = None, *, license_spdx: str = "Apache-2.0",
        source_url: str = "", target_phrases: Sequence[str] = DEFAULT_KWS_PHRASES,
        threshold: float = 0.60, score_fn: KwsScoreFn | None = None, session: Any = None,
        enable_cpu_mem_arena: bool = False,
    ) -> None:
        validate_kws_model_license(model_path, license_spdx=license_spdx, source_url=source_url)
        self.model_path, self.license_spdx = (str(model_path) if model_path is not None else None), license_spdx
        self.target_phrases: tuple[str, ...] = tuple(target_phrases)
        self._allowed_folded: frozenset[str] = frozenset(_fold_phrase(p) for p in self.target_phrases)
        self.threshold, self._score_fn, self._session, self._input_name = float(threshold), score_fn, session, "input"
        if self._score_fn is None and self._session is None and model_path is not None and str(model_path).strip():
            resolved = Path(model_path).expanduser()
            if resolved.suffix.lower() != ".onnx":
                raise ValueError(f"Local KWS model must be an .onnx file, got: {resolved}")
            self._session = create_cpu_ort_session(resolved, intra_op_threads=1, inter_op_threads=1, enable_cpu_mem_arena=enable_cpu_mem_arena)
        if self._session is not None and hasattr(self._session, "get_inputs") and (inputs := self._session.get_inputs()):
            self._input_name = str(inputs[0].name)

    @property
    def enabled(self) -> bool:
        return self._score_fn is not None or self._session is not None

    def score_frame(self, frame: np.ndarray, *, threshold: float | None = None) -> KwsDetection | None:
        """Score one audio frame against permissive local KWS and apply threshold gating."""
        if not self.enabled:
            return None
        eff_threshold = self.threshold if threshold is None else float(threshold)
        frame_f32 = chunk_to_float32(frame)
        if self._score_fn is not None:
            hit = self._score_fn(frame_f32)
            if hit is None:
                return None
            phrase, score = str(hit[0]).strip(), float(hit[1])
        else:
            outputs = self._session.run(None, {self._input_name: frame_f32[np.newaxis, :]})
            probs = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            if probs.size == 0 or not self.target_phrases:
                return None
            best_idx = int(np.argmax(probs))
            if best_idx >= len(self.target_phrases):
                return None
            phrase, score = self.target_phrases[best_idx], float(probs[best_idx])
        if score < eff_threshold:
            return None
        if self._allowed_folded and _fold_phrase(phrase) not in self._allowed_folded:
            return None
        return KwsDetection(phrase=phrase, score=score, threshold=eff_threshold)


@dataclass(frozen=True, slots=True)
class ExecInterruptSignal:
    """Hands-free interrupt fired while the daemon is in ``DaemonState.EXECUTING``."""

    intent: DiscourseIntent
    phrase: str
    cleaned_text: str
    erle_db: float | None
    threshold_used: float
    backend: Literal["apple_speech", "win_kws"]

    def dispatch_utterance(self) -> str:
        """Return canonical utterance text for ``HeadlessDaemon.on_utterance`` discourse precheck."""
        if self.intent == DiscourseIntent.HARD_ABORT and self.cleaned_text:
            return self.cleaned_text
        return self.phrase or self.cleaned_text


class ExecInterruptGate:
    """State- & privacy-scoped ``EXECUTING``-only interrupt controller (AEC3 + ERLE + macOS/Win11)."""

    def __init__(
        self, *, call_detector: ExternalCallDetector | None = None, erle_guard: ErleEnergyGuard | None = None,
        apple_transcriber: Any = None, kws_hook: LocalKwsHook | None = None, vad: Any = None,
        vad_fn: Callable[[np.ndarray], float] | None = None, platform: str | None = None,
        sample_rate: int = SAMPLE_RATE, enabled: bool = True,
        watch_phrase_matcher: Callable[[str], bool] | None = None,
    ) -> None:
        self.platform = sys.platform if platform is None else platform
        self.call_detector = call_detector or ExternalCallDetector(platform=self.platform)
        self.erle_guard = erle_guard or ErleEnergyGuard()
        self.apple_transcriber, self.kws_hook, self.vad, self._vad_fn = apple_transcriber, kws_hook, vad, vad_fn
        self.sample_rate, self.enabled = int(sample_rate), bool(enabled)
        self.watch_phrase_matcher = watch_phrase_matcher
        self._rechunker = FrameRechunker(in_size=160, out_size=VAD_CHUNK_SAMPLES)
        self._last_vad_prob, self._last_emitted_partial = 0.0, ""

    def reset(self) -> None:
        """Reset streaming buffers and partial-dedupe state on exit from ``EXECUTING``."""
        self._rechunker.reset()
        self._last_vad_prob = 0.0
        self._last_emitted_partial = ""
        if self.apple_transcriber is not None and hasattr(self.apple_transcriber, "stop"):
            with contextlib.suppress(Exception):
                self.apple_transcriber.stop()

    def should_mic_be_open(self, state: DaemonState, *, enabled: bool | None = None) -> tuple[bool, str]:
        """Allow hardware mic open strictly in ``EXECUTING`` with no active external call."""
        is_enabled = self.enabled if enabled is None else bool(enabled)
        if not is_enabled:
            return (False, "exec_interrupt_disabled")
        if state != DaemonState.EXECUTING:
            return (False, f"state_{state.value.lower()}")
        if self.call_detector.is_external_call_active():
            return (False, "external_call_active")
        return (True, "executing_interrupt_gate")

    def _resolve_vad_prob(
        self, frame: np.ndarray, *, vad_prob: float | None, fallback_vad: Any = None
    ) -> float | None:
        if vad_prob is not None:
            return float(vad_prob)
        if self._vad_fn is not None:
            return float(self._vad_fn(chunk_to_float32(frame)))
        vad_obj = self.vad if self.vad is not None else fallback_vad
        if vad_obj is None:
            return None
        for chunk_512 in self._rechunker.push(frame):
            self._last_vad_prob = float(vad_obj.process_chunk(chunk_to_float32(chunk_512)))
        return self._last_vad_prob

    def process_executing_frame(
        self,
        near_160: np.ndarray,
        far_160: np.ndarray,
        *,
        state: DaemonState,
        split_frame: SplitAudioFrame | None = None,
        vad_prob: float | None = None,
        vad: Any = None,
    ) -> ExecInterruptSignal | None:
        """Process one 10 ms frame while ``EXECUTING``; strictly no-ops in all other states."""
        want_open, _reason = self.should_mic_be_open(state)
        if not want_open:
            self.reset()
            return None

        residual_frame = split_frame.branch_a if split_frame is not None else near_160
        speech_frame = split_frame.branch_b if split_frame is not None else near_160
        erle_db = split_frame.erle_db if split_frame is not None else None
        adjusted_threshold = self.erle_guard.compute_threshold(
            far_rms=frame_rms_f32(far_160),
            residual_rms=frame_rms_f32(residual_frame),
            erle_db=erle_db,
        )
        prob = self._resolve_vad_prob(speech_frame, vad_prob=vad_prob, fallback_vad=vad)
        if prob is None or prob < adjusted_threshold:
            return None

        if self.platform == "darwin":
            if self.apple_transcriber is None:
                return None
            self.apple_transcriber.add_audio(chunk_to_float32(speech_frame), self.sample_rate)
            getter = getattr(self.apple_transcriber, "get_partial_text", None)
            partial = str(getter() or "").strip() if callable(getter) else ""
            if not partial or partial == self._last_emitted_partial:
                return None
            match = evaluate_discourse(partial, state=DaemonState.EXECUTING, trigger_source=TriggerSource.VOICE)
            if match.intent not in _EXECUTING_INTERRUPT_INTENTS:
                if self.watch_phrase_matcher is not None and self.watch_phrase_matcher(partial):
                    self._last_emitted_partial = partial
                    return ExecInterruptSignal(
                        intent=DiscourseIntent.NONE, phrase=partial, cleaned_text=partial,
                        erle_db=erle_db, threshold_used=adjusted_threshold, backend="apple_speech",
                    )
                return None
            self._last_emitted_partial = partial
            return ExecInterruptSignal(
                intent=match.intent, phrase=partial, cleaned_text=match.cleaned_text,
                erle_db=erle_db, threshold_used=adjusted_threshold, backend="apple_speech",
            )

        if self.kws_hook is None or not self.kws_hook.enabled:
            return None
        kws_threshold = max(self.kws_hook.threshold, adjusted_threshold)
        det = self.kws_hook.score_frame(speech_frame, threshold=kws_threshold)
        if det is None:
            return None
        mapped = _KWS_INTENT_MAP.get(_fold_phrase(det.phrase))
        if mapped is not None:
            intent, cleaned = mapped
        else:
            match = evaluate_discourse(det.phrase, state=DaemonState.EXECUTING, trigger_source=TriggerSource.VOICE)
            if match.intent not in _EXECUTING_INTERRUPT_INTENTS:
                if self.watch_phrase_matcher is not None and self.watch_phrase_matcher(det.phrase):
                    intent, cleaned = DiscourseIntent.NONE, det.phrase
                else:
                    return None
            else:
                intent, cleaned = match.intent, match.cleaned_text
        return ExecInterruptSignal(
            intent=intent, phrase=det.phrase, cleaned_text=cleaned,
            erle_db=erle_db, threshold_used=kws_threshold, backend="win_kws",
        )


__all__ = [
    "ALLOWED_KWS_LICENSES", "DEFAULT_KWS_PHRASES", "ErleEnergyGuard", "ExecInterruptGate",
    "ExecInterruptSignal", "KwsDetection", "LocalKwsHook", "frame_rms_f32", "validate_kws_model_license",
]
