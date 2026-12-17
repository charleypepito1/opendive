"""Phase 2 tests: Bilingual EN/fr-CA/Franglais Tier-0 grammar, whisper-server/Qwen3-ASR, and bench."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from opendive_audio.warm_stt import (
    SherpaQwen3AsrTranscriber,
    WarmWhisperServerTranscriber,
    find_bilingual_whisper_model,
    normalize_whisper_language,
)
from opendive_daemon.bench import (
    bench_cold_mic_open,
    bench_stt_engines,
    format_benchmark_report,
    run_benchmark,
)
from opendive_os.base import AppEntry
from opendive_protocol.actions import ActionKind, MacrosFile
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import TriggerSource
from opendive_router import RecentActionMemory, match_fastpath
from opendive_router.tier0_bilingual import (
    match_bilingual_command,
    normalize_bilingual_text,
    should_escalate_bilingual,
    strip_bilingual_goodbye,
    strip_bilingual_polite_prefix,
)
from opendive_router.tier0_fastpath import find_fuzzy_launch_ties, looks_like_app_launch


def test_bilingual_normalization_polite_prefix_and_modality_gated_goodbye() -> None:
    assert normalize_bilingual_text("Va à l\u2019onglet précédent") == "va a l'onglet precedent"
    assert normalize_bilingual_text("Ouvre l'onglet Précédent", lowercase=False) == "Ouvre l'onglet Precedent"
    assert normalize_bilingual_text("Cœur d'été") == "coeur d'ete"

    for prefixed, expected in (
        ("s'il te plaît, ferme l'onglet", "ferme l'onglet"),
        ("s'il vous plaît monte le son", "monte le son"),
        ("stp descends d'une page", "descends d'une page"),
        ("svp recharge la page", "recharge la page"),
        ("peux-tu fermer l'onglet", "fermer l'onglet"),
        ("est-ce que tu peux baisser le volume", "baisser le volume"),
        ("pourrais-tu ouvrir Spotify", "ouvrir Spotify"),
        ("please close tab", "close tab"),
        ("can you scroll down", "scroll down"),
        ("could you set volume to 40%", "set volume to 40%"),
    ):
        assert strip_bilingual_polite_prefix(prefixed) == expected

    # Voice modalities strip EN/FR trailing goodbyes cleanly.
    for utt, src, expected in (
        ("ferme l'onglet, merci beaucoup!", TriggerSource.VOICE, "ferme l'onglet"),
        ("descends merci bien", TriggerSource.HOTKEY, "descends"),
        ("monte le son merci.", TriggerSource.CLAP, "monte le son"),
        ("mute, thank you.", TriggerSource.VOICE, "mute"),
        ("volume up thanks!", TriggerSource.WAKEWORD, "volume up"),
    ):
        cleaned, stripped = strip_bilingual_goodbye(utt, trigger_source=src)
        assert stripped is True and cleaned == expected

    # TYPED and CLI literals MUST NEVER be stripped.
    for literal in ("cherche merci beaucoup sur youtube", "cherche Dido Thank You sur youtube"):
        for src in (TriggerSource.TYPED, TriggerSource.CLI):
            cleaned, stripped = strip_bilingual_goodbye(literal, trigger_source=src)
            assert stripped is False and cleaned == literal

    typed_plan = match_fastpath("cherche Dido Thank You sur youtube", trigger_source=TriggerSource.TYPED)
    assert typed_plan is not None
    assert typed_plan.steps[0].kind == ActionKind.WEB_SEARCH
    assert typed_plan.steps[0].params["query"] == "Dido Thank You"


def test_bilingual_fr_ca_franglais_eval_matrix_precision_ge_95_percent() -> None:
    apps = [
        AppEntry(name="Spotify", path="/Applications/Spotify.app"),
        AppEntry(name="Brave Browser", path="/Applications/Brave Browser.app", aliases=("brave",)),
        AppEntry(name="Terminal", path="/System/Applications/Utilities/Terminal.app"),
        AppEntry(name="Mail", path="/System/Applications/Mail.app"),
        AppEntry(name="Android Studio", path="/Applications/Android Studio.app"),
        AppEntry(name="Visual Studio Code", path="/Applications/Visual Studio Code.app"),
    ]
    macros = MacrosFile()

    # 35 positive EN / Québec French (fr-CA) / Franglais evaluation cases
    positives: list[tuple[str, ActionKind, str, dict[str, Any]]] = [
        # Cancel / Abort
        ("arrête", ActionKind.CANCEL, "active_task", {}),
        ("annule", ActionKind.CANCEL, "active_task", {}),
        ("stop ça", ActionKind.CANCEL, "active_task", {}),
        ("laisse faire", ActionKind.CANCEL, "active_task", {}),
        # Tabs (accented, unaccented, Franglais, polite)
        ("va à l'onglet d'avant", ActionKind.WINDOW_MANAGE, "prev_tab", {"command": "prev_tab"}),
        ("onglet precedent", ActionKind.WINDOW_MANAGE, "prev_tab", {"command": "prev_tab"}),
        ("switch à l'autre tab", ActionKind.WINDOW_MANAGE, "prev_tab", {"command": "prev_tab"}),
        ("prochain onglet", ActionKind.WINDOW_MANAGE, "next_tab", {"command": "next_tab"}),
        ("onglet suivant", ActionKind.WINDOW_MANAGE, "next_tab", {"command": "next_tab"}),
        ("ouvre un nouvel onglet", ActionKind.WINDOW_MANAGE, "new_tab", {"command": "new_tab"}),
        ("s'il te plaît, ferme l'onglet", ActionKind.WINDOW_MANAGE, "close_tab", {"command": "close_tab"}),
        ("close l'onglet", ActionKind.WINDOW_MANAGE, "close_tab", {"command": "close_tab"}),
        ("rouvre l'onglet", ActionKind.WINDOW_MANAGE, "reopen_tab", {"command": "reopen_tab"}),
        ("va sur l'onglet GitHub", ActionKind.FOCUS_WINDOW, "GitHub", {"command": "focus_tab", "tab_query": "GitHub"}),
        ("switch sur Notion", ActionKind.FOCUS_WINDOW, "Notion", {"command": "focus_tab", "tab_query": "Notion"}),
        # Browser Nav / Edit
        ("retourne en arrière", ActionKind.WINDOW_MANAGE, "browser_back", {"command": "browser_back"}),
        ("page précédente", ActionKind.WINDOW_MANAGE, "browser_back", {"command": "browser_back"}),
        ("page suivante", ActionKind.WINDOW_MANAGE, "browser_forward", {"command": "browser_forward"}),
        ("recharge la page", ActionKind.WINDOW_MANAGE, "browser_reload", {"command": "browser_reload"}),
        ("actualise", ActionKind.WINDOW_MANAGE, "browser_reload", {"command": "browser_reload"}),
        ("copie", ActionKind.WINDOW_MANAGE, "copy", {"command": "copy"}),
        ("annule la dernière action", ActionKind.WINDOW_MANAGE, "undo", {"command": "undo"}),
        ("zoom avant", ActionKind.WINDOW_MANAGE, "zoom_in", {"command": "zoom_in"}),
        ("dézoome", ActionKind.WINDOW_MANAGE, "zoom_out", {"command": "zoom_out"}),
        ("taille normale", ActionKind.WINDOW_MANAGE, "zoom_reset", {"command": "zoom_reset"}),
        # Scroll
        ("descends d'une page", ActionKind.WINDOW_MANAGE, "down", {"command": "scroll", "amount": 2160}),
        ("scroll en bas", ActionKind.WINDOW_MANAGE, "down", {"command": "scroll", "direction": "down"}),
        ("remonte", ActionKind.WINDOW_MANAGE, "up", {"command": "scroll", "direction": "up"}),
        ("va tout en haut", ActionKind.WINDOW_MANAGE, "scroll_top", {"command": "scroll_top"}),
        ("va tout en bas", ActionKind.WINDOW_MANAGE, "scroll_bottom", {"command": "scroll_bottom"}),
        ("descends lentement", ActionKind.WINDOW_MANAGE, "down", {"command": "slow_scroll", "direction": "down"}),
        # Media & Volume
        ("mets en pause", ActionKind.MEDIA_CONTROL, "pause", {"command": "pause"}),
        ("reprends", ActionKind.MEDIA_CONTROL, "play", {"command": "play"}),
        ("chanson suivante", ActionKind.MEDIA_CONTROL, "next", {"command": "next"}),
        ("piste précédente", ActionKind.MEDIA_CONTROL, "previous", {"command": "previous"}),
        ("peux-tu monter le son?", ActionKind.VOLUME_CONTROL, "up", {"command": "up"}),
        ("est-ce que tu peux baisser le volume?", ActionKind.VOLUME_CONTROL, "down", {"command": "down"}),
        ("coupe le son", ActionKind.VOLUME_CONTROL, "mute", {"command": "mute"}),
        ("remets le son", ActionKind.VOLUME_CONTROL, "unmute", {"command": "unmute"}),
        ("mets le volume à 65%", ActionKind.VOLUME_CONTROL, "65", {"command": "set", "level": 65}),
        ("règle le volume à 30", ActionKind.VOLUME_CONTROL, "30", {"command": "set", "level": 30}),
        # Open App & Web Search
        ("ouvre Spotify", ActionKind.OPEN_APP, "Spotify", {"app_name": "Spotify"}),
        ("lance Brave", ActionKind.OPEN_APP, "Brave Browser", {"app_name": "Brave Browser"}),
        ("cherche météo Montréal sur google", ActionKind.WEB_SEARCH, "https://www.google.com/search?q=m%C3%A9t%C3%A9o+Montr%C3%A9al", {"site": "google", "query": "météo Montréal"}),
        ("cherche sur youtube recette poutine", ActionKind.WEB_SEARCH, "https://www.youtube.com/results?search_query=recette+poutine", {"site": "youtube", "query": "recette poutine"}),
    ]

    # 14 negative / escalation cases that MUST return None (never swallow into Tier-0)
    negatives: list[str] = [
        "ferme l'onglet et envoie le courriel",
        "supprime tous les fichiers",
        "efface mon dossier téléchargements",
        "ouvre Chrome puis supprime le document",
        "descends pis clique sur acheter",
        "qu'est-ce qu'il y a sur mon écran?",
        "comment fermer cette fenêtre?",
        "pourquoi le volume marche pas?",
        "envoie le courriel à Jean",
        "cherche poutine sur google et clique le premier lien",
        "mets le volume à 50% et ouvre Spotify",
        "ouvre AI",  # <3-char fuzzy guard
        "ouvre studio",  # fuzzy tie between Android Studio & Visual Studio Code
        "can you open Terminal",  # existing English escalation guard preserved
    ]

    tp = 0
    started = time.perf_counter()
    for utt, exp_kind, exp_target, exp_params in positives:
        plan = match_fastpath(utt, macros=macros, apps=apps, trigger_source=TriggerSource.VOICE)
        if (
            plan is not None
            and plan.steps
            and plan.steps[0].kind == exp_kind
            and plan.steps[0].target == exp_target
            and all(plan.steps[0].params.get(k) == v for k, v in exp_params.items())
        ):
            tp += 1
        else:
            pytest.fail(f"Positive bilingual mismatch for {utt!r}: got {plan!r}")
    avg_ms = ((time.perf_counter() - started) * 1000.0) / len(positives)
    assert avg_ms < 5.0

    fp = 0
    for utt in negatives:
        if match_fastpath(utt, macros=macros, apps=apps, trigger_source=TriggerSource.VOICE) is not None:
            fp += 1
            pytest.fail(f"Escalation case wrongly matched Tier-0: {utt!r}")

    precision = tp / (tp + fp)
    assert precision >= 0.95
    assert should_escalate_bilingual("ferme l'onglet et envoie le courriel") is True
    assert should_escalate_bilingual("supprime tous les fichiers") is True


def test_bilingual_app_launch_fuzzy_guards_ties_and_followup_memory() -> None:
    apps = [
        AppEntry(name="Mail", path="/System/Applications/Mail.app"),
        AppEntry(name="Android Studio", path="/Applications/Android Studio.app"),
        AppEntry(name="Visual Studio Code", path="/Applications/Visual Studio Code.app"),
    ]
    assert looks_like_app_launch("ouvre Spotify") is True
    assert looks_like_app_launch("lance Brave") is True
    assert looks_like_app_launch("ouvre un nouvel onglet") is False

    # <3-char fuzzy guard + tie detection shared with English Tier-0.
    assert match_bilingual_command("ouvre AI", apps=apps) is None
    assert match_bilingual_command("ouvre studio", apps=apps) is None
    ties = find_fuzzy_launch_ties("ouvre studio", apps=apps)
    assert {name for name, _ in ties} == {"Android Studio", "Visual Studio Code"}

    # Contextual repeat & half follow-up in French.
    mem = RecentActionMemory(ttl_s=15.0)
    scroll_plan = match_fastpath("descends d'une page", trigger_source=TriggerSource.VOICE)
    assert scroll_plan is not None
    mem.record(scroll_plan, now_s=100.0)
    rep = mem.match_followup("encore", now_s=103.0)
    half = mem.match_followup("un peu plus", now_s=104.0)
    assert rep is not None and rep.steps[0].params["amount"] == 2160
    assert half is not None and half.steps[0].params["amount"] == 1080


def test_warm_whisper_server_bilingual_model_selection_language_and_gpu_flags(tmp_path: Path) -> None:
    # Prefers ggml-large-v3-turbo-q5_0.bin (MIT) over smaller English models.
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    (model_dir / "ggml-small.en.bin").write_bytes(b"small")
    turbo = model_dir / "ggml-large-v3-turbo-q5_0.bin"
    turbo.write_bytes(b"turbo")
    assert find_bilingual_whisper_model([model_dir]) == turbo

    # Language normalization: auto/bilingual -> auto; explicit en/fr/fr-CA honored.
    assert normalize_whisper_language("auto") == "auto"
    assert normalize_whisper_language("bilingual") == "auto"
    assert normalize_whisper_language("en") == "en"
    assert normalize_whisper_language("fr") == "fr"
    assert normalize_whisper_language("fr-CA") == "fr"

    # Multipart payload sends language cleanly; defaults to "auto".
    captured_bodies: list[bytes] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/inference"
        captured_bodies.append(request.content)
        return httpx.Response(200, json={"text": "ferme l'onglet"})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    warm_auto = WarmWhisperServerTranscriber(
        base_url="http://127.0.0.1:8178", language="bilingual", http_client=client
    )
    assert warm_auto.language == "auto"
    samples = np.full(8000, 0.1, dtype=np.float32)
    warm_auto.start_stream()
    warm_auto.feed_chunk(samples)
    text, ms = warm_auto.finalize_stream()
    assert text == "ferme l'onglet" and ms >= 0.0
    assert b'name="language"' in captured_bodies[-1] and b"auto" in captured_bodies[-1]

    warm_fr = WarmWhisperServerTranscriber(
        base_url="http://127.0.0.1:8178", language="fr", http_client=client
    )
    warm_fr.transcribe_samples(samples)
    assert b'name="language"' in captured_bodies[-1] and b"\r\n\r\nfr\r\n" in captured_bodies[-1]

    # GPU offload argv flags cleanly reflect auto / cuda / vulkan / cpu.
    fake_bin = tmp_path / "whisper-server"
    fake_bin.write_bytes(b"bin")
    w_cpu = WarmWhisperServerTranscriber(server_binary=fake_bin, model_path=turbo, gpu_backend="cpu")
    w_cuda = WarmWhisperServerTranscriber(server_binary=fake_bin, model_path=turbo, gpu_backend="cuda")
    w_vk = WarmWhisperServerTranscriber(server_binary=fake_bin, model_path=turbo, gpu_backend="vulkan")
    w_auto = WarmWhisperServerTranscriber(server_binary=fake_bin, model_path=turbo, gpu_backend="auto")
    assert "--no-gpu" in w_cpu.build_server_argv(18000)
    assert "--flash-attn" in w_cuda.build_server_argv(18000) and "--no-gpu" not in w_cuda.build_server_argv(18000)
    assert "--flash-attn" in w_vk.build_server_argv(18000)
    assert "--no-gpu" not in w_auto.build_server_argv(18000) and "-l" in w_auto.build_server_argv(18000)

    with pytest.raises(ValueError, match="gpu_backend"):
        WarmWhisperServerTranscriber(server_binary=fake_bin, model_path=turbo, gpu_backend="metal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Disallowed"):
        WarmWhisperServerTranscriber(server_binary=fake_bin, model_path=tmp_path / "parakeet-tdt-0.6b-v3.bin")
    client.close()


@dataclass
class _FakeSherpaResult:
    text: str


class _FakeSherpaStream:
    def __init__(self) -> None:
        self.samples_len = 0
        self.result = _FakeSherpaResult(text="")

    def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
        _ = sr
        self.samples_len = int(samples.size)


class _FakeSherpaRecognizer:
    def __init__(self, transcript: str) -> None:
        self._transcript = transcript

    def create_stream(self) -> _FakeSherpaStream:
        return _FakeSherpaStream()

    def decode_stream(self, stream: _FakeSherpaStream) -> None:
        stream.result = _FakeSherpaResult(text=self._transcript)


def test_sherpa_qwen3_asr_license_guard_lazy_import_and_streaming(tmp_path: Path) -> None:
    # Strictly reject CC-BY-4.0 / non-allowlisted models or licenses.
    with pytest.raises(ValueError, match="non-allowlisted license"):
        SherpaQwen3AsrTranscriber(model_dir=tmp_path / "qwen3-asr-0.6b-int8", license_spdx="CC-BY-4.0")
    with pytest.raises(ValueError, match=r"only allows Apache-2\.0 Qwen3-ASR"):
        SherpaQwen3AsrTranscriber(model_dir=tmp_path / "parakeet-tdt-0.6b-v3")
    with pytest.raises(ValueError, match=r"only allows Apache-2\.0 Qwen3-ASR"):
        SherpaQwen3AsrTranscriber(model_dir=tmp_path / "kyutai-stt-en-fr")

    # Missing sherpa-onnx / model dir cleanly reports is_available() == False without crashing.
    missing = SherpaQwen3AsrTranscriber(model_dir=tmp_path / "qwen3-asr-0.6b-int8")
    assert missing.is_available() is False
    missing.start_stream()
    missing.feed_chunk(np.full(4000, 0.1, dtype=np.float32))
    txt_empty, _ = missing.finalize_stream()
    assert txt_empty == ""

    # Injected recognizer exercises full start_stream -> feed_chunk -> finalize_stream path.
    qwen = SherpaQwen3AsrTranscriber(
        model_dir=tmp_path / "qwen3-asr-0.6b-int8",
        recognizer=_FakeSherpaRecognizer("descends d'une page"),
    )
    assert qwen.is_available() is True
    qwen.start_stream()
    qwen.feed_chunk(np.full(4000, 0.1, dtype=np.float32))
    qwen.feed_chunk(np.full(4000, 0.1, dtype=np.float32))
    text, ms = qwen.finalize_stream()
    assert text == "descends d'une page" and ms >= 0.0


def test_bench_stt_engines_and_cold_mic_open_explicit_measured_vs_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Isolate cache dir so default probes never touch user HOME.
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("OPENDIVE_WHISPER_SERVER_URL", raising=False)

    # 1. Missing engines & disabled mic probe report explicit "missing" with None (never 0.0 ms!).
    missing_stt = bench_stt_engines(iterations=2, allow_spawn=False)
    for key in ("whisper_server", "qwen3_asr"):
        entry = missing_stt["engines"][key]
        assert entry["status"] == "missing"
        assert entry["p50_ms"] is None and entry["p95_ms"] is None
        assert entry["reason"]

    missing_mic = bench_cold_mic_open(probe_hardware=False)
    assert missing_mic["status"] == "missing"
    assert missing_mic["open_ms"] is None and missing_mic["within_budget"] is None

    # 2. Measured engines (mocked whisper-server + fake Qwen3-ASR) & mocked mic stream open.
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"text": "monte le son"}))
    )
    warm = WarmWhisperServerTranscriber(base_url="http://127.0.0.1:8178", language="auto", http_client=client)
    qwen = SherpaQwen3AsrTranscriber(
        model_dir=tmp_path / "qwen3-asr-0.6b-int8",
        recognizer=_FakeSherpaRecognizer("monte le son"),
    )
    measured_stt = bench_stt_engines(iterations=2, whisper_transcriber=warm, qwen3_transcriber=qwen)
    assert measured_stt["engines"]["whisper_server"]["status"] == "measured"
    assert measured_stt["engines"]["whisper_server"]["language"] == "auto"
    assert measured_stt["engines"]["whisper_server"]["license"] == "MIT"
    assert measured_stt["engines"]["whisper_server"]["p50_ms"] is not None
    assert measured_stt["engines"]["qwen3_asr"]["status"] == "measured"
    assert measured_stt["engines"]["qwen3_asr"]["license"] == "Apache-2.0"
    assert measured_stt["engines"]["qwen3_asr"]["p50_ms"] is not None
    client.close()

    class _FakeMicStream:
        def __init__(self, **_: Any) -> None:
            self.started = self.stopped = self.closed = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    measured_mic = bench_cold_mic_open(stream_factory=lambda **kw: _FakeMicStream(**kw))
    assert measured_mic["status"] == "measured"
    assert isinstance(measured_mic["open_ms"], float) and measured_mic["within_budget"] is True

    failed_mic = bench_cold_mic_open(stream_factory=lambda **_: (_ for _ in ()).throw(OSError("no mic")))
    assert failed_mic["status"] == "missing" and failed_mic["open_ms"] is None

    report = run_benchmark(OpenDiveConfig(), iterations=3)
    formatted = format_benchmark_report(report)
    assert "Bilingual STT Bench:" in formatted and "Cold Mic Open:" in formatted
    assert report["cold_mic_open"]["status"] == "missing" and report["cold_mic_open"]["open_ms"] is None
