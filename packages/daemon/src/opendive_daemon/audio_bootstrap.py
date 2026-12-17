"""Local audio component assembly for Snappy v2 (Moonshine streaming + warm whisper-server)."""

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
    """Load cached ONNX/ORT models for zero-cold-start streaming STT + VAD + clap detection.

    Priority in ``stt_engine="auto"`` / ``"hybrid"``:
    1. Moonshine v2 ``.ort`` streaming + resident ``whisper-server`` (if installed) ->
       ``< 200 ms`` live captions + instant ``"thank you"`` cutoff + GPU-warm finalization.
    2. Moonshine v2 ``.ort`` streaming alone -> instant ``< 200 ms`` captions & ``~15 ms`` final,
       never stalling on cold ``whisper-cli.exe`` reloads.
    3. Resident ``whisper-server`` alone (if Moonshine absent).
    4. Legacy ``whisper-cli.exe`` fallback only if neither Moonshine nor ``whisper-server`` exists
       (or explicitly requested via ``stt_engine="whisper_cpp"``).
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

    moonshine: MoonshineTranscriberWrapper | None = None
    if moonshine_dir.is_dir() and list(moonshine_dir.glob("*.ort")):
        moonshine = MoonshineTranscriberWrapper(moonshine_dir, audio_cfg=config.audio)

    lang = config.audio.stt_language or "en"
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
        transcriber = warm_whisper
    elif engine == "moonshine":
        transcriber = moonshine
    else:
        # "auto" or "hybrid": always prefer streaming Moonshine (+ warm whisper-server if ready).
        if moonshine is not None and warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = HybridStreamingTranscriber(moonshine, finalizer=warm_whisper)
        elif moonshine is not None:
            transcriber = moonshine
        elif warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = warm_whisper
        elif w_cli_bin is not None and w_model is not None:
            transcriber = WhisperCppTranscriber(
                binary_path=w_cli_bin, model_path=w_model, language=lang
            )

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
