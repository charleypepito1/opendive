"""Unit tests for `opendive calibrate-clap` and `opendive calibrate-router` wizards."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from opendive_audio.clap_detector import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    YAMNET_NUM_CLASSES,
    YamnetScorer,
)
from opendive_daemon.calibrate_clap import (
    ClapCalibrationSamples,
    apply_clap_config_to_toml,
    calibrate_clap_from_samples,
    record_clap_samples,
    run_calibrate_clap,
)
from opendive_daemon.calibrate_clap import main as calibrate_clap_main
from opendive_daemon.calibrate_router import (
    DEFAULT_CASES_PATH,
    RouterCalibrationSample,
    apply_router_thresholds_to_toml,
    run_calibrate_router,
    sweep_router_thresholds,
)
from opendive_daemon.calibrate_router import main as calibrate_router_main
from opendive_protocol.config import ClapConfig, ModelThresholds, RouterConfig, load_config
from opendive_protocol.systemone import OOS_CHOICE_KEY, ChoiceResult, ScoreResult, SystemOneResult
from opendive_router.systemone_client import SystemOneClient

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_CONFIG = REPO_ROOT / "config.example.toml"


def _to_frames(signal: np.ndarray) -> list[np.ndarray]:
    pcm = np.clip(np.round(signal * 32767.0), -32768, 32767).astype(np.int16)
    return [pcm[i : i + FRAME_SAMPLES] for i in range(0, pcm.size, FRAME_SAMPLES)]


def _make_clap_fixture(
    *,
    seed: int = 7,
    typing_clap_prob: float = 0.12,
    typing_class_prob: float = 0.78,
) -> tuple[ClapCalibrationSamples, YamnetScorer]:
    rng = np.random.default_rng(seed)

    ambient_sig = rng.normal(0.0, 0.002, size=SAMPLE_RATE * 2).astype(np.float64)
    ambient_frames = _to_frames(ambient_sig)

    typing_sig = rng.normal(0.0, 0.002, size=int(SAMPLE_RATE * 2.5)).astype(np.float64)
    for t_ms in (300, 520, 1200, 1440):
        start = (t_ms * SAMPLE_RATE) // 1000
        dur = (15 * SAMPLE_RATE) // 1000
        t = np.arange(dur, dtype=np.float64) / SAMPLE_RATE
        typing_sig[start : start + dur] += np.sin(2.0 * np.pi * 3600.0 * t) * np.exp(-t / 0.004) * 0.28
    typing_frames = _to_frames(typing_sig)

    clap_clips: list[list[np.ndarray]] = []
    for idx, gap_ms in enumerate((190, 230, 270, 310, 360)):
        sig = rng.normal(0.0, 0.002, size=int(SAMPLE_RATE * 1.15)).astype(np.float64)
        for t_ms in (260, 260 + gap_ms):
            start = (t_ms * SAMPLE_RATE) // 1000
            burst_len = (55 * SAMPLE_RATE) // 1000
            t = np.arange(burst_len, dtype=np.float64) / SAMPLE_RATE
            burst = rng.normal(0.0, 1.0, size=burst_len) * np.exp(-t / 0.018)
            burst *= (0.65 + 0.02 * idx) / max(float(np.max(np.abs(burst))), 1e-6)
            sig[start : start + burst_len] += burst
        clap_clips.append(_to_frames(sig))

    def _yamnet_scorer(window: np.ndarray) -> np.ndarray:
        scores = np.zeros(YAMNET_NUM_CLASSES, dtype=np.float32)
        spectrum = np.abs(np.fft.rfft(window[-4000:]))
        tonality = float(np.max(spectrum) / (float(np.mean(spectrum)) + 1e-6))
        if tonality > 12.0:
            scores[58] = np.float32(typing_clap_prob)
            scores[378] = np.float32(typing_class_prob)
            scores[460] = np.float32(0.22)
        else:
            scores[58] = np.float32(0.84)
            scores[56] = np.float32(0.70)
            scores[378] = np.float32(0.03)
        return scores

    return ClapCalibrationSamples(ambient_frames, typing_frames, clap_clips), _yamnet_scorer


def _router_sample(
    utterance: str,
    expected_intent: str,
    *,
    is_oos: bool,
    directed: float,
    choice: str,
    top1_prob: float,
    margin: float,
    raw_confidence: float | None = None,
    model: str = "kev-4b-q4_k_m",
) -> RouterCalibrationSample:
    top2_prob = max(0.0, round(top1_prob - margin, 4))
    alt = "question_or_chat" if choice != "question_or_chat" else "open_app_or_url"
    rem = max(0.0, round(1.0 - top1_prob - top2_prob, 4))
    probs = {choice: top1_prob, alt: top2_prob, OOS_CHOICE_KEY: rem}
    if choice == OOS_CHOICE_KEY:
        probs = {OOS_CHOICE_KEY: top1_prob, alt: top2_prob, "open_app_or_url": rem}
    conf = top1_prob if raw_confidence is None else raw_confidence
    result = SystemOneResult(
        model=model,
        provider="local_llama",
        noul_answers={"is_directed_command": directed, "needs_tier2_agent": 0.1},
        choice_answers={
            "intent": ChoiceResult(
                choice=choice,
                confidence=conf,
                probabilities=probs,
                top1_prob=top1_prob,
                top2_prob=top2_prob,
                margin=margin,
            )
        },
        score_answers={"risk_level": ScoreResult(score=0.1, level_index=0, probabilities=[0.9, 0.08, 0.02])},
    )
    return RouterCalibrationSample(
        utterance=utterance,
        expected_intent=expected_intent,
        is_oos=is_oos,
        result=result,
    )


def test_calibrate_clap_from_samples_zero_fp_five_of_five_tp_and_toml_roundtrip(
    tmp_path: Path,
) -> None:
    samples, scorer = _make_clap_fixture(typing_clap_prob=0.14, typing_class_prob=0.76)

    report = calibrate_clap_from_samples(samples, yamnet_scorer=scorer)

    assert report.false_positives == 0
    assert report.true_positives == 5
    assert report.total_claps == 5
    assert report.ambient_floor_db < -40.0
    assert report.peak_snr_db > 25.0
    assert report.tuned_params == {
        "dsp_db_threshold": report.recommended.dsp_db_threshold,
        "min_clap_prob": report.recommended.min_clap_prob,
        "contrastive_margin": report.recommended.contrastive_margin,
    }

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    before = load_config(cfg_path)

    apply_clap_config_to_toml(cfg_path, report.recommended)
    after = load_config(cfg_path)

    assert after.clap.dsp_db_threshold == pytest.approx(report.recommended.dsp_db_threshold)
    assert after.clap.min_clap_prob == pytest.approx(report.recommended.min_clap_prob)
    assert after.clap.contrastive_margin == pytest.approx(report.recommended.contrastive_margin)
    # Unrelated sections must be preserved intact.
    assert after.profile == before.profile
    assert after.audio == before.audio
    assert after.router == before.router
    assert after.safety == before.safety
    assert after.mcp == before.mcp


def test_calibrate_clap_raises_thresholds_to_reject_confusable_typing_impulses() -> None:
    # Typing clicks pass clap1 steady veto (0.28 <= 0.35) and have clap2 score=0.31, margin=0.03,
    # so loose min_clap_prob=0.25/margin=0.0 would false-trigger while calibrated thresholds reject.
    samples, scorer = _make_clap_fixture(typing_clap_prob=0.31, typing_class_prob=0.28)

    report = calibrate_clap_from_samples(
        samples,
        yamnet_scorer=scorer,
        prob_grid=(0.25, 0.35, 0.45, 0.55),
        margin_grid=(0.0, 0.10, 0.15, 0.20),
    )

    assert report.false_positives == 0
    assert report.true_positives == 5
    assert report.recommended.min_clap_prob >= 0.35 or report.recommended.contrastive_margin >= 0.10


def test_record_clap_samples_uses_injected_recorder_and_writes_no_files(tmp_path: Path) -> None:
    calls: list[tuple[str, float]] = []

    def _fake_recorder(label: str, duration_s: float) -> list[np.ndarray]:
        calls.append((label, duration_s))
        return [np.zeros(FRAME_SAMPLES, dtype=np.int16) for _ in range(10)]

    captured = record_clap_samples(recorder=_fake_recorder)

    assert len(captured.ambient_frames) == 10
    assert len(captured.typing_frames) == 10
    assert len(captured.double_clap_clips) == 5
    assert calls[0] == ("ambient", 10.0)
    assert [label for label, _ in calls[1:6]] == [f"double_clap_{i}" for i in range(1, 6)]
    assert calls[6] == ("typing", 5.0)
    assert list(tmp_path.iterdir()) == []


def test_apply_clap_config_creates_new_toml_when_missing(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.toml"
    tuned = ClapConfig(dsp_db_threshold=15.0, min_clap_prob=0.45, contrastive_margin=0.20)

    apply_clap_config_to_toml(target, tuned)
    loaded = load_config(target)

    assert loaded.clap.dsp_db_threshold == pytest.approx(15.0)
    assert loaded.clap.min_clap_prob == pytest.approx(0.45)
    assert loaded.clap.contrastive_margin == pytest.approx(0.20)


def test_sweep_router_thresholds_kev4b_lower_thresholds_and_ignores_raw_confidence(
    tmp_path: Path,
) -> None:
    samples = [
        # In-scope Kev-4B-like responses: lower than cloud defaults (0.75/0.80/0.25),
        # including one with deliberately misleading low raw_confidence=0.10.
        _router_sample("open safari", "open_app_or_url", is_oos=False, directed=0.62, choice="open_app_or_url", top1_prob=0.54, margin=0.20, raw_confidence=0.10),
        _router_sample("search weather", "web_search", is_oos=False, directed=0.66, choice="web_search", top1_prob=0.58, margin=0.24),
        _router_sample("mute volume", "window_or_media", is_oos=False, directed=0.71, choice="window_or_media", top1_prob=0.64, margin=0.31),
        _router_sample("copy link", "clipboard_action", is_oos=False, directed=0.59, choice="clipboard_action", top1_prob=0.51, margin=0.18),
        _router_sample("what is on screen", "question_or_chat", is_oos=False, directed=0.64, choice="question_or_chat", top1_prob=0.56, margin=0.22),
        # OOS traps including one with misleading high raw_confidence=0.99 (low top1_prob & margin).
        _router_sample("he said open safari", OOS_CHOICE_KEY, is_oos=True, directed=0.48, choice="open_app_or_url", top1_prob=0.42, margin=0.12, raw_confidence=0.99),
        _router_sample("maybe copy it later", OOS_CHOICE_KEY, is_oos=True, directed=0.68, choice="clipboard_action", top1_prob=0.40, margin=0.08, raw_confidence=0.99),
        _router_sample("just chatting here", OOS_CHOICE_KEY, is_oos=True, directed=0.18, choice=OOS_CHOICE_KEY, top1_prob=0.86, margin=0.78),
        _router_sample("hmm let me think", OOS_CHOICE_KEY, is_oos=True, directed=0.25, choice=OOS_CHOICE_KEY, top1_prob=0.82, margin=0.70),
    ]

    report = sweep_router_thresholds("kev-4b-q4_k_m", samples)

    assert report.oos_rejection_rate >= 0.95
    assert report.rejected_oos == 4
    assert report.total_oos == 4
    assert report.in_scope_accuracy == pytest.approx(1.0)
    assert report.accepted_in_scope == 5
    assert report.total_in_scope == 5
    assert report.recommended.directed_min <= 0.60
    assert report.recommended.choice_min <= 0.50
    assert report.recommended.margin_min <= 0.18

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    before = load_config(cfg_path)

    apply_router_thresholds_to_toml(cfg_path, "kev-4b-q4_k_m", report.recommended)
    after = load_config(cfg_path)

    assert after.router.thresholds_for("kev-4b-q4_k_m") == report.recommended
    assert after.router.thresholds_for("clef-flash") == before.router.thresholds_for("clef-flash")
    assert after.clap == before.clap
    assert after.safety == before.safety


def test_apply_router_thresholds_supports_namespaced_custom_model_id(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    custom_model = "custom-org/router-4b:q4_k_m"
    tuned = ModelThresholds(directed_min=0.60, choice_min=0.55, margin_min=0.20)

    apply_router_thresholds_to_toml(cfg_path, custom_model, tuned)
    loaded = load_config(cfg_path)

    assert loaded.router.model_thresholds[custom_model] == tuned
    assert loaded.router.thresholds_for(custom_model) == tuned


def test_calibrate_clap_self_test_and_cli_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "config.toml"

    # Dry-run must NOT write config.toml even when apply=True.
    dry_report = run_calibrate_clap(
        config_path=cfg_path,
        apply=True,
        dry_run=True,
        self_test=True,
    )
    assert not cfg_path.exists()
    assert dry_report.false_positives == 0
    assert dry_report.true_positives == 5

    # CLI --self-test --apply --json writes and validates config.toml in tmp_path.
    rc = calibrate_clap_main(
        ["--self-test", "--config", str(cfg_path), "--apply", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["false_positives"] == 0
    assert payload["true_positives"] == 5
    assert cfg_path.is_file()
    loaded = load_config(cfg_path)
    assert loaded.clap.dsp_db_threshold == pytest.approx(payload["recommended"]["dsp_db_threshold"])


def test_calibrate_router_offline_cli_and_mocked_live_client(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")

    # Offline CLI against real repository cases fixture (no network, temp config).
    rc = calibrate_router_main(
        [
            "--model",
            "clef-flash",
            "--cases",
            str(DEFAULT_CASES_PATH),
            "--config",
            str(cfg_path),
            "--apply",
            "--json",
            "--offline",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["oos_rejection_rate"] >= 0.95
    assert payload["in_scope_accuracy"] >= 0.90
    loaded = load_config(cfg_path)
    assert loaded.router.thresholds_for("clef-flash").directed_min == pytest.approx(
        payload["recommended"]["directed_min"]
    )

    # Mocked live SystemOneClient via httpx.MockTransport (zero network).
    mini_cases = tmp_path / "mini_cases.json"
    mini_cases.write_text(
        json.dumps(
            {
                "version": 1,
                "cases": [
                    {"id": "in-1", "category": "tier0", "utterance": "open safari", "expected_intent": "open_app_or_url", "expect_accept": True},
                    {"id": "oos-1", "category": "oos_trap", "utterance": "he said open safari", "expected_intent": OOS_CHOICE_KEY, "expect_accept": False},
                ],
            }
        ),
        encoding="utf-8",
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        utt = str(body["state"]["utterance"])
        if utt.startswith("he said"):
            ans = {
                "is_directed_command": 0.20,
                "intent": {"type": "choice", "choice": OOS_CHOICE_KEY, "probabilities": {OOS_CHOICE_KEY: 0.90, "open_app_or_url": 0.10}},
                "risk_level": {"type": "score", "probabilities": [0.95, 0.04, 0.01]},
            }
        else:
            ans = {
                "is_directed_command": 0.92,
                "intent": {"type": "choice", "choice": "open_app_or_url", "probabilities": {"open_app_or_url": 0.91, OOS_CHOICE_KEY: 0.09}},
                "risk_level": {"type": "score", "probabilities": [0.95, 0.04, 0.01]},
            }
        return httpx.Response(200, json={"model": "kev-4b-q4_k_m", "answers": ans})

    client = SystemOneClient.from_config(
        RouterConfig(provider_order=["local_llama"], primary_model="kev-4b-q4_k_m"),
        transport=httpx.MockTransport(_mock_handler),
    )
    live_report = run_calibrate_router(
        model="kev-4b-q4_k_m",
        cases_path=mini_cases,
        offline=False,
        client=client,
    )
    assert live_report.oos_rejection_rate == pytest.approx(1.0)
    assert live_report.in_scope_accuracy == pytest.approx(1.0)
