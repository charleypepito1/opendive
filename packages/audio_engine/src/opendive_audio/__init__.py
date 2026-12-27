"""Local CPU full-duplex audio engine for OpenDive."""

from __future__ import annotations

from opendive_audio.aec_bridge import AecMode, SplitAecBridge, SplitAudioFrame, coerce_1d_int16
from opendive_audio.apple_speech_stt import (
    DEFAULT_CONTEXTUAL_PHRASES,
    AppleSpeechTranscriber,
    build_contextual_strings,
    find_apple_speech_binary,
)
from opendive_audio.call_detector import (
    ExternalCallDetector,
    select_non_hfp_input_device,
)
from opendive_audio.clap_detector import (
    AudioRingBuffer,
    ClapDetector,
    ClapEvent,
    ClapState,
    Stage1ImpulseFilter,
    Stage1Result,
    YamnetOnnxScorer,
)
from opendive_audio.duplex_stream import (
    AudioDeviceInfo,
    DuplexAudioStream,
    is_bluetooth_hfp,
    is_builtin_device,
    is_wired_usb_device,
    select_pinned_devices,
)
from opendive_audio.exec_interrupt import (
    ErleEnergyGuard,
    ExecInterruptGate,
    ExecInterruptSignal,
    LocalKwsHook,
)
from opendive_audio.feedback import (
    EarconKind,
    LazyKokoroTts,
    earcon_cache_bytes,
    synthesize_earcon,
)
from opendive_audio.micro_acks import AckCategory, MicroAckPlayer, VoiceAckMode
from opendive_audio.moonshine_stt import (
    MoonshineArchName,
    MoonshineTranscriberWrapper,
    OptionalWakeWordDetector,
    default_moonshine_model_dir,
    sanitize_keyterms,
    validate_moonshine_model_dir,
)
from opendive_audio.noise_escape import NoiseEscapeTracker, rms_dbfs
from opendive_audio.smart_turn import (
    SmartTurnV3,
    TurnPrediction,
    default_smart_turn_path,
    extract_whisper_log_mel,
    truncate_and_right_align,
)
from opendive_audio.speaker_lock import (
    SpeakerLockStore,
    SpeakerVerifyResult,
    default_voiceprint_path,
    extract_voiceprint,
)
from opendive_audio.speech_branch import (
    FrameRechunker,
    SileroVadOnnx,
    SpeechBranch,
    UtteranceResult,
    default_silero_vad_path,
)
from opendive_audio.warm_stt import (
    HybridStreamingTranscriber,
    WarmWhisperServerTranscriber,
    encode_wav_bytes,
    find_whisper_server_binary,
)
from opendive_audio.whisper_stt import (
    WhisperCppTranscriber,
    build_whisper_initial_prompt,
    find_whisper_cli_and_model,
)

__all__ = [
    "DEFAULT_CONTEXTUAL_PHRASES",
    "AckCategory",
    "AecMode",
    "AppleSpeechTranscriber",
    "AudioDeviceInfo",
    "AudioRingBuffer",
    "ClapDetector",
    "ClapEvent",
    "ClapState",
    "DuplexAudioStream",
    "EarconKind",
    "ErleEnergyGuard",
    "ExecInterruptGate",
    "ExecInterruptSignal",
    "ExternalCallDetector",
    "FrameRechunker",
    "HybridStreamingTranscriber",
    "LazyKokoroTts",
    "LocalKwsHook",
    "MicroAckPlayer",
    "MoonshineArchName",
    "MoonshineTranscriberWrapper",
    "NoiseEscapeTracker",
    "OptionalWakeWordDetector",
    "SileroVadOnnx",
    "SmartTurnV3",
    "SpeakerLockStore",
    "SpeakerVerifyResult",
    "SpeechBranch",
    "SplitAecBridge",
    "SplitAudioFrame",
    "Stage1ImpulseFilter",
    "Stage1Result",
    "TurnPrediction",
    "UtteranceResult",
    "VoiceAckMode",
    "WarmWhisperServerTranscriber",
    "WhisperCppTranscriber",
    "YamnetOnnxScorer",
    "build_contextual_strings",
    "build_whisper_initial_prompt",
    "coerce_1d_int16",
    "default_moonshine_model_dir",
    "default_silero_vad_path",
    "default_smart_turn_path",
    "default_voiceprint_path",
    "earcon_cache_bytes",
    "encode_wav_bytes",
    "extract_voiceprint",
    "extract_whisper_log_mel",
    "find_apple_speech_binary",
    "find_whisper_cli_and_model",
    "find_whisper_server_binary",
    "is_bluetooth_hfp",
    "is_builtin_device",
    "is_wired_usb_device",
    "rms_dbfs",
    "sanitize_keyterms",
    "select_non_hfp_input_device",
    "select_pinned_devices",
    "synthesize_earcon",
    "truncate_and_right_align",
    "validate_moonshine_model_dir",
]
