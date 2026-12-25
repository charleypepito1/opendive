"""Local audio component assembly - Whisper large-v3-turbo first (resident whisper-server -> whisper-cli -> Moonshine)."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable
from typing import Any

from opendive_audio import (
    AppleSpeechTranscriber,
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
    find_apple_speech_binary,
    find_whisper_cli_and_model,
    find_whisper_server_binary,
)
from opendive_audio.moonshine_stt import cache_models_root
from opendive_audio.warm_stt import GpuBackend as SttGpuBackend
from opendive_audio.whisper_stt import WhisperCppTranscriber, is_whisper_cuda_binary
from opendive_daemon.diag_log import log_diag
from opendive_daemon.gpu_runtime import probe_gpu_runtime
from opendive_daemon.stt_hardware import preferred_whisper_model_order, recommend_whisper_model
from opendive_daemon.whisper_installer import find_existing_whisper_model
from opendive_protocol.config import OpenDiveConfig


def build_local_audio_components(
    config: OpenDiveConfig,
    *,
    on_partial: Callable[[str, float], None] | None = None,
) -> tuple[ClapDetector | None, SpeechBranch | None]:
    """Load cached models for local STT + VAD + clap detection.

    On macOS (``darwin``), prefers Apple on-device ``SFSpeechRecognizer`` when authorized
    (falling back seamlessly to resident ``whisper-server``). On Windows/Linux, prefers
    resident ``whisper-server`` -> ``whisper-cli`` -> Moonshine ``.ort``.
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
    gpu_plan = None
    if sys.platform != "darwin":
        with contextlib.suppress(Exception):
            gpu_plan = probe_gpu_runtime()
    if w_model is not None:
        search_dirs = tuple(dict.fromkeys((models_root / "whisper", w_model.parent)))
        preferred = find_existing_whisper_model(
            cache_dir=models_root.parent,
            extra_dirs=search_dirs,
            check_system=False,
            preferred_models=preferred_whisper_model_order(recommend_whisper_model(gpu_plan=gpu_plan)),
        )
        if preferred is not None:
            w_model = preferred

    warm_whisper: WarmWhisperServerTranscriber | None = None
    if w_server_bin is not None and w_model is not None:
        stt_gpu: SttGpuBackend = "auto"
        has_cuda_dll = is_whisper_cuda_binary(w_server_bin)
        if sys.platform == "win32" and gpu_plan is not None:
            plan_gpu = gpu_plan.whisper_gpu_backend
            stt_gpu = "cuda" if (plan_gpu == "cuda" and has_cuda_dll) else ("vulkan" if plan_gpu == "vulkan" else "cpu")
        elif sys.platform != "darwin" and gpu_plan is not None:
            stt_gpu = gpu_plan.whisper_gpu_backend
        log_diag(f"stt_whisper_server bin={w_server_bin} model={w_model.name} gpu={stt_gpu} cuda_dll={has_cuda_dll}")
        warm_whisper = WarmWhisperServerTranscriber(
            server_binary=w_server_bin,
            model_path=w_model,
            language=lang,
            gpu_backend=stt_gpu,
        )

    engine = config.audio.stt_engine
    transcriber: Any = None
    if sys.platform == "darwin" and engine in {"auto", "hybrid"}:
        if (apple_bin := find_apple_speech_binary()) is not None:
            apple = AppleSpeechTranscriber(binary_path=apple_bin, language=lang)
            if apple.ensure_started(wait_s=2.5) and apple.authorized:
                apple.fallback = warm_whisper
                transcriber = apple
                log_diag(
                    f"stt_apple_speech engine={apple.engine} locale={apple.locale} on_device={apple.on_device}"
                )
            else:
                apple.close()
    if transcriber is not None:
        pass
    elif engine == "whisper_cpp":
        if w_cli_bin is not None and w_model is not None:
            transcriber = WhisperCppTranscriber(
                binary_path=w_cli_bin, model_path=w_model, language=lang
            )
    elif engine == "whisper_server":
        if warm_whisper is not None:
            warm_whisper.ensure_started(wait_s=4.0)
            transcriber = warm_whisper
        elif w_cli_bin is not None and w_model is not None:
            transcriber = WhisperCppTranscriber(
                binary_path=w_cli_bin, model_path=w_model, language=lang
            )
        else:
            transcriber = _load_moonshine()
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
        silence_chunks_for_turn_check=10 if smart_turn is not None else 12,
        max_silence_chunks_fallback=24 if smart_turn is not None else 28,
    )
    return clap_detector, branch


__all__ = ["build_local_audio_components"]
