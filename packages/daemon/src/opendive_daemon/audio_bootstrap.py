"""Local audio component assembly — Whisper large-v3-turbo first (resident whisper-server -> whisper-cli -> Moonshine)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from opendive_audio import (
    ClapDetector,
    HybridStreamingTranscriber,
    MoonshineTranscriberWrapper,
    SileroVadOnnx,
    SmartTurnV3,
    SpeechBranch,
    WarmWhisperServerTranscriber,
    YamnetOnnxScorer,
    default_moonshine_model_dir,
    default_silero_vad_path,
    default_smart_turn_path,
    find_whisper_cli_and_model,
    find_whisper_server_binary,
)
from opendive_audio.moonshine_stt import cache_models_root
from opendive_audio.whisper_stt import WhisperCppTranscriber
from opendive_protocol.config import OpenDiveConfig


def build_local_audio_components(
    config: OpenDiveConfig,
    *,
    on_partial: Callable[[str, float], None] | None = None,
) -> tuple[ClapDetector | None, SpeechBranch | None]:
    """Load cached models for Whisper-first local STT + VAD + clap detection.

    Priority in ``stt_engine="auto"`` (default):
    1. Resident ``whisper-server`` + GGML model (preferring ``ggml-large-v3-turbo-q5_0.bin``) ->
       started directly with bilingual ``language="auto"`` (no Moonshine degradation/override).
    2. ``whisper-cli`` + GGML model (when ``whisper-server`` is absent).
    3. Moonshine v2 ``.ort`` streaming fallback only if Whisper isn't installed yet.
    Explicit ``stt_engine="hybrid"`` pairs Moonshine live captions with ``whisper-server`` finalization.
    """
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

    vad = (
        SileroVadOnnx(vad_path, enable_cpu_mem_arena=config.audio.enable_cpu_mem_arena)
        if vad_path.is_file()
        else None
    )
    smart_turn = (
        SmartTurnV3(turn_path, enable_cpu_mem_arena=config.audio.enable_cpu_mem_arena)
        if turn_path.is_file()
        else None
    )

    def _load_moonshine() -> MoonshineTranscriberWrapper | None:
        if moonshine_dir.is_dir() and list(moonshine_dir.glob("*.ort")):
            return MoonshineTranscriberWrapper(moonshine_dir, audio_cfg=config.audio)
        return None

    lang = config.audio.stt_language or "auto"
    w_server_bin = find_whisper_server_binary()
    w_cli_bin, w_model = find_whisper_cli_and_model()

    warm_whisper: WarmWhisperServerTranscriber | None = None
    if w_server_bin is not None and w_model is not None:
        warm_whisper = WarmWhisperServerTranscriber(
            server_binary=w_server_bin,
            model_path=w_model,
            language=lang,
        )

    engine = config.audio.stt_engine
    transcriber: Any = None
    if engine == "whisper_cpp":
        if w_cli_bin is not None and w_model is not None:
            transcriber = WhisperCppTranscriber(
                binary_path=w_cli_bin, model_path=w_model, language=lang
            )
    elif engine == "whisper_server":
        if warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = warm_whisper
    elif engine == "moonshine":
        transcriber = _load_moonshine()
    elif engine == "hybrid":
        moonshine = _load_moonshine()
        if moonshine is not None and warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = HybridStreamingTranscriber(moonshine, finalizer=warm_whisper)
        elif warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = warm_whisper
        elif moonshine is not None:
            transcriber = moonshine
    else:
        # "auto" (default): Whisper large-v3-turbo first; Moonshine only if Whisper isn't installed.
        if warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = warm_whisper
        elif w_cli_bin is not None and w_model is not None:
            transcriber = WhisperCppTranscriber(
                binary_path=w_cli_bin, model_path=w_model, language=lang
            )
        else:
            transcriber = _load_moonshine()

    if vad is None and smart_turn is None and transcriber is None:
        return clap_detector, None

    branch = SpeechBranch(
        config.audio,
        vad=vad,
        smart_turn=smart_turn,
        transcriber=transcriber,
        on_partial=on_partial,
    )
    return clap_detector, branch


__all__ = ["build_local_audio_components"]
