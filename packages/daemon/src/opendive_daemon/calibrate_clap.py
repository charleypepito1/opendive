"""Interactive and offline double-clap calibration wizard (`opendive calibrate-clap`)."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from opendive_audio.clap_detector import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    YAMNET_NUM_CLASSES,
    ClapDetector,
    VadScorer,
    YamnetOnnxScorer,
    YamnetScorer,
)
from opendive_audio.duplex_stream import DeviceQuery, DuplexAudioStream, StreamFactory
from opendive_protocol.config import AudioConfig, ClapConfig, load_config

DEFAULT_DSP_GRID: tuple[float, ...] = (8.0, 10.0, 12.0, 15.0, 18.0)
DEFAULT_PROB_GRID: tuple[float, ...] = (0.25, 0.35, 0.45, 0.55)
DEFAULT_MARGIN_GRID: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25)

_MIN_FLOOR_RMS, _EPS = 1e-4, 1e-7
_KEY_ASSIGN_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=")

AudioFrame = npt.NDArray[Any]
SegmentRecorder = Callable[[str, float], list[AudioFrame]]


@dataclass(frozen=True, slots=True)
class ClapCalibrationSamples:
    """In-memory calibration recordings (never written to disk by default)."""

    ambient_frames: list[AudioFrame]
    typing_frames: list[AudioFrame]
    double_clap_clips: list[list[AudioFrame]]


@dataclass(frozen=True, slots=True)
class ClapCalibrationReport:
    """Calibration outcome and recommended `[clap]` configuration."""

    recommended: ClapConfig
    true_positives: int
    total_claps: int
    false_positives: int
    ambient_floor_db: float
    peak_snr_db: float
    tuned_params: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended": self.recommended.model_dump(mode="json"),
            "true_positives": self.true_positives, "total_claps": self.total_claps,
            "false_positives": self.false_positives, "ambient_floor_db": self.ambient_floor_db,
            "peak_snr_db": self.peak_snr_db, "tuned_params": dict(self.tuned_params),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def format_text(self) -> str:
        status = "PASS" if self.false_positives == 0 and self.true_positives == self.total_claps else "WARN"
        return "\n".join([
            f"OpenDive Clap Calibration [{status}]",
            f"  True positives:      {self.true_positives}/{self.total_claps}",
            f"  False positives:     {self.false_positives}",
            f"  Ambient floor:       {self.ambient_floor_db:.2f} dBFS",
            f"  Peak clap SNR:       {self.peak_snr_db:.2f} dB",
            f"  dsp_db_threshold:    {self.recommended.dsp_db_threshold}",
            f"  min_clap_prob:       {self.recommended.min_clap_prob}",
            f"  contrastive_margin:  {self.recommended.contrastive_margin}",
        ])


@dataclass(frozen=True, slots=True)
class _CandidateOutcome:
    dsp_db_threshold: float
    min_clap_prob: float
    contrastive_margin: float
    tp: int
    fp: int


def _frame_to_float32(frame: AudioFrame) -> npt.NDArray[np.float32]:
    arr = np.asarray(frame)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1 or arr.shape[0] != FRAME_SAMPLES:
        raise ValueError(f"Expected 1-D frame of {FRAME_SAMPLES} samples, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) * np.float32(1.0 / 32768.0)).astype(np.float32, copy=False)
    return np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)


def _rms_db(rms: float) -> float:
    return 20.0 * math.log10(max(rms, _EPS))


def _frame_rms(frame: AudioFrame) -> float:
    return float(np.sqrt(np.mean(np.square(_frame_to_float32(frame)))))


def _measure_acoustics(samples: ClapCalibrationSamples) -> tuple[float, float]:
    """Compute representative ambient floor (dBFS) and double-clap peak SNR (dB)."""
    floor_rms = float(np.median([max(_frame_rms(f), _MIN_FLOOR_RMS) for f in samples.ambient_frames])) if samples.ambient_frames else _MIN_FLOOR_RMS
    floor_db = _rms_db(floor_rms)
    clip_peak_dbs = [max(_rms_db(_frame_rms(f)) for f in clip) for clip in samples.double_clap_clips if clip]
    peak_snr_db = (float(np.median(clip_peak_dbs)) - floor_db) if clip_peak_dbs else 0.0
    return round(floor_db, 2), round(max(0.0, peak_snr_db), 2)


def _cached_yamnet_scorer(scorer: YamnetScorer) -> YamnetScorer:
    cache: dict[bytes, npt.NDArray[np.float32]] = {}

    def _wrapped(window: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        key = window.tobytes()
        if (cached := cache.get(key)) is not None:
            return cached
        scores = np.asarray(scorer(window), dtype=np.float32)
        cache[key] = scores
        return scores

    return _wrapped


def _evaluate_clap_candidate(
    candidate: ClapConfig, samples: ClapCalibrationSamples, *, yamnet_scorer: YamnetScorer, vad_scorer: VadScorer | None
) -> tuple[int, int]:
    fp = sum(
        len(ClapDetector(candidate, yamnet_scorer=yamnet_scorer, vad_scorer=vad_scorer).process_frames(neg))
        for neg in (samples.ambient_frames, samples.typing_frames)
        if neg
    )
    tp = 0
    for clip in samples.double_clap_clips:
        events = ClapDetector(candidate, yamnet_scorer=yamnet_scorer, vad_scorer=vad_scorer).process_frames(clip)
        if events:
            tp += 1
            fp += len(events) - 1
    return tp, fp


def _select_balanced_clap_candidate(outcomes: Sequence[_CandidateOutcome], base: ClapConfig) -> _CandidateOutcome:
    best_rank = max((o.fp == 0, -o.fp, o.tp) for o in outcomes)
    best_tier = [o for o in outcomes if (o.fp == 0, -o.fp, o.tp) == best_rank]
    if len(best_tier) == 1:
        return best_tier[0]

    def _mid_span(values: Sequence[float]) -> tuple[float, float]:
        lo, hi = min(values), max(values)
        return 0.5 * (lo + hi), (hi - lo) if hi > lo else 1.0

    dsp_mid, dsp_span = _mid_span([o.dsp_db_threshold for o in best_tier])
    prob_mid, prob_span = _mid_span([o.min_clap_prob for o in best_tier])
    margin_mid, margin_span = _mid_span([o.contrastive_margin for o in best_tier])

    def _tie_key(o: _CandidateOutcome) -> tuple[float, float, float, float, float]:
        center_dist = ((o.dsp_db_threshold - dsp_mid) / dsp_span) ** 2 + ((o.min_clap_prob - prob_mid) / prob_span) ** 2 + ((o.contrastive_margin - margin_mid) / margin_span) ** 2
        base_dist = abs(o.dsp_db_threshold - base.dsp_db_threshold) / 10.0 + abs(o.min_clap_prob - base.min_clap_prob) + abs(o.contrastive_margin - base.contrastive_margin)
        return (round(center_dist, 6), round(base_dist, 6), -o.dsp_db_threshold, -o.min_clap_prob, -o.contrastive_margin)

    return min(best_tier, key=_tie_key)


def calibrate_clap_from_samples(
    samples: ClapCalibrationSamples, *, yamnet_scorer: YamnetScorer, base_config: ClapConfig | None = None,
    vad_scorer: VadScorer | None = None, dsp_grid: Sequence[float] | None = None,
    prob_grid: Sequence[float] | None = None, margin_grid: Sequence[float] | None = None,
) -> ClapCalibrationReport:
    """Sweep `(dsp_db_threshold, min_clap_prob, contrastive_margin)` through real `ClapDetector`s."""
    base = base_config or ClapConfig()
    ambient_floor_db, peak_snr_db = _measure_acoustics(samples)
    cached_scorer = _cached_yamnet_scorer(yamnet_scorer)
    dsps = sorted({*DEFAULT_DSP_GRID, base.dsp_db_threshold} if dsp_grid is None else set(dsp_grid))
    probs = sorted({*DEFAULT_PROB_GRID, base.min_clap_prob} if prob_grid is None else set(prob_grid))
    margins = sorted({*DEFAULT_MARGIN_GRID, base.contrastive_margin} if margin_grid is None else set(margin_grid))

    outcomes: list[_CandidateOutcome] = []
    for dsp in dsps:
        for prob in probs:
            for margin in margins:
                cand_cfg = base.model_copy(
                    update={"enabled": True, "dsp_db_threshold": float(dsp), "min_clap_prob": float(prob), "contrastive_margin": float(margin)}
                )
                tp, fp = _evaluate_clap_candidate(cand_cfg, samples, yamnet_scorer=cached_scorer, vad_scorer=vad_scorer)
                outcomes.append(_CandidateOutcome(float(dsp), float(prob), float(margin), tp, fp))

    best = _select_balanced_clap_candidate(outcomes, base)
    tuned_params = {"dsp_db_threshold": best.dsp_db_threshold, "min_clap_prob": best.min_clap_prob, "contrastive_margin": best.contrastive_margin}
    return ClapCalibrationReport(
        recommended=base.model_copy(update=tuned_params), true_positives=best.tp,
        total_claps=len(samples.double_clap_clips), false_positives=best.fp,
        ambient_floor_db=ambient_floor_db, peak_snr_db=peak_snr_db, tuned_params=tuned_params,
    )


def _capture_segments(
    capture: SegmentRecorder, ambient_s: float, typing_s: float, clap_count: int, clap_s: float, notify: Callable[[str], None]
) -> ClapCalibrationSamples:
    notify(f"Stay quiet for {ambient_s:.1f}s ambient baseline...")
    ambient = list(capture("ambient", ambient_s))
    clips: list[list[AudioFrame]] = []
    for idx in range(clap_count):
        notify(f"Perform deliberate double-clap {idx + 1}/{clap_count}...")
        clips.append(list(capture(f"double_clap_{idx + 1}", clap_s)))
    notify(f"Type normally on your keyboard for {typing_s:.1f}s...")
    return ClapCalibrationSamples(ambient, list(capture("typing", typing_s)), clips)


def record_clap_samples(
    *, audio_config: AudioConfig | None = None, ambient_duration_s: float = 10.0,
    typing_duration_s: float = 5.0, clap_count: int = 5, clap_clip_duration_s: float = 2.0,
    recorder: SegmentRecorder | None = None, prompt_fn: Callable[[str], None] | None = None,
    stream_factory: StreamFactory | None = None, device_query: DeviceQuery | None = None,
) -> ClapCalibrationSamples:
    """Capture 10 s ambient + 5 double-claps + 5 s typing strictly in RAM."""
    notify = prompt_fn or (lambda _msg: None)
    if recorder is not None:
        return _capture_segments(recorder, ambient_duration_s, typing_duration_s, clap_count, clap_clip_duration_s, notify)
    cfg = audio_config or AudioConfig()
    frames_per_sec = cfg.sample_rate / cfg.blocksize
    with DuplexAudioStream(cfg, stream_factory=stream_factory, device_query=device_query) as stream:
        def _stream_recorder(_label: str, duration_s: float) -> list[AudioFrame]:
            count = max(1, round(duration_s * frames_per_sec))
            return [stream.read_frame(timeout=max(2.0, duration_s + 1.0))[0] for _ in range(count)]

        return _capture_segments(_stream_recorder, ambient_duration_s, typing_duration_s, clap_count, clap_clip_duration_s, notify)


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = repr(float(value))
        return text if "." in text or "e" in text or "E" in text else f"{text}.0"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _parse_table_header_path(line: str) -> tuple[str, ...] | None:
    stripped = line.strip()
    if not stripped.startswith("[") or stripped.startswith("[["):
        return None
    try:
        parsed = tomllib.loads(f"{stripped}\n")
    except tomllib.TOMLDecodeError:
        return None
    path: list[str] = []
    node: Any = parsed
    while isinstance(node, dict) and len(node) == 1:
        key, val = next(iter(node.items()))
        path.append(str(key))
        node = val
    return tuple(path) if path and isinstance(node, dict) and not node else None


def _upsert_toml_section(text: str, target_path: tuple[str, ...], header: str, values: dict[str, Any]) -> str:
    lines, sec_start, sec_end = text.splitlines(), None, None
    for idx, line in enumerate(lines):
        parsed_path = _parse_table_header_path(line)
        if parsed_path == target_path:
            sec_start = idx
        elif sec_start is not None and line.lstrip().startswith("[") and (parsed_path is not None or line.lstrip().startswith("[[")):
            sec_end = idx
            break
    if sec_start is None:
        out = [*lines, ""] if lines and lines[-1].strip() else list(lines)
        return "\n".join([*out, header, *(f"{k} = {_format_toml_value(v)}" for k, v in values.items())]) + "\n"

    end_idx = len(lines) if sec_end is None else sec_end
    written: set[str] = set()
    updated_body: list[str] = []
    for line in lines[sec_start + 1 : end_idx]:
        m = _KEY_ASSIGN_RE.match(line)
        if m and m.group(1) in values:
            key = m.group(1)
            updated_body.append(f"{key} = {_format_toml_value(values[key])}")
            written.add(key)
        else:
            updated_body.append(line)
    missing = [f"{k} = {_format_toml_value(v)}" for k, v in values.items() if k not in written]
    if missing:
        insert_at = len(updated_body)
        while insert_at > 0 and not updated_body[insert_at - 1].strip():
            insert_at -= 1
        updated_body[insert_at:insert_at] = missing
    return "\n".join([*lines[: sec_start + 1], *updated_body, *lines[end_idx:]]) + "\n"


def apply_clap_config_to_toml(config_path: Path, tuned: ClapConfig) -> Path:
    """Safely update/create `[clap]` in `config.toml` and validate with `load_config`."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    rendered = _upsert_toml_section(existing, ("clap",), "[clap]", tuned.model_dump(mode="python"))
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".opendive_clap_", suffix=".tmp", delete=False) as handle:
            handle.write(rendered)
            tmp_path = Path(handle.name)
        load_config(tmp_path)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def build_self_test_clap_bundle(*, seed: int = 42) -> tuple[ClapCalibrationSamples, YamnetScorer]:
    """Generate deterministic synthetic ambient, typing, and 5 double-clap clips + scorer."""
    rng = np.random.default_rng(seed)

    def _frames(sig: npt.NDArray[np.float64]) -> list[AudioFrame]:
        pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
        return [pcm[i : i + FRAME_SAMPLES] for i in range(0, pcm.size, FRAME_SAMPLES)]

    ambient_frames = _frames(rng.normal(0.0, 0.002, size=SAMPLE_RATE * 2).astype(np.float64))
    typing_sig = rng.normal(0.0, 0.002, size=int(SAMPLE_RATE * 2.5)).astype(np.float64)
    for t_ms in (300, 520, 1200, 1440):
        start, dur = (t_ms * SAMPLE_RATE) // 1000, (15 * SAMPLE_RATE) // 1000
        t = np.arange(dur, dtype=np.float64) / SAMPLE_RATE
        typing_sig[start : start + dur] += np.sin(2.0 * np.pi * 3400.0 * t) * np.exp(-t / 0.004) * 0.25
    typing_frames = _frames(typing_sig)

    clips: list[list[AudioFrame]] = []
    for idx, gap_ms in enumerate((200, 240, 270, 310, 350)):
        sig = rng.normal(0.0, 0.002, size=int(SAMPLE_RATE * 1.15)).astype(np.float64)
        for t_ms in (260, 260 + gap_ms):
            start, burst_len = (t_ms * SAMPLE_RATE) // 1000, (55 * SAMPLE_RATE) // 1000
            t = np.arange(burst_len, dtype=np.float64) / SAMPLE_RATE
            burst = rng.normal(0.0, 1.0, size=burst_len) * np.exp(-t / 0.018)
            sig[start : start + burst_len] += burst * ((0.62 + 0.02 * idx) / max(float(np.max(np.abs(burst))), 1e-6))
        clips.append(_frames(sig))

    def _synthetic_yamnet(window: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        scores = np.zeros(YAMNET_NUM_CLASSES, dtype=np.float32)
        spectrum = np.abs(np.fft.rfft(window[-4000:]))
        if float(np.max(spectrum) / (float(np.mean(spectrum)) + 1e-6)) > 12.0:
            scores[58], scores[378], scores[460] = np.float32(0.28), np.float32(0.24), np.float32(0.20)
        else:
            scores[58], scores[56], scores[378] = np.float32(0.82), np.float32(0.68), np.float32(0.04)
        return scores

    return ClapCalibrationSamples(ambient_frames, typing_frames, clips), _synthetic_yamnet


def _resolve_live_yamnet_scorer(yamnet_model_path: Path | None) -> YamnetScorer:
    candidates: list[Path] = [yamnet_model_path] if yamnet_model_path is not None else []
    if env_dir := os.environ.get("OPENDIVE_MODELS_DIR", "").strip():
        candidates.append(Path(env_dir) / "yamnet_wave15600.onnx")
        candidates.append(Path(env_dir) / "yamnet_1d.onnx")
    if cache_dir := os.environ.get("OPENDIVE_CACHE_DIR", "").strip():
        candidates.append(Path(cache_dir).expanduser() / "models" / "yamnet" / "yamnet_wave15600.onnx")
    default_models = Path.home() / ".cache" / "opendive" / "models"
    candidates.append(default_models / "yamnet" / "yamnet_wave15600.onnx")
    candidates.append(default_models / "yamnet_1d.onnx")
    for cand in candidates:
        if cand.is_file():
            return YamnetOnnxScorer(cand)
    raise FileNotFoundError("YAMNet 1D ONNX model not found. Download models first or pass --self-test.")


def run_calibrate_clap(
    *, config_path: Path | None = None, apply: bool = False, dry_run: bool = False,
    as_json: bool = False, self_test: bool = False, samples: ClapCalibrationSamples | None = None,
    yamnet_scorer: YamnetScorer | None = None, vad_scorer: VadScorer | None = None,
    yamnet_model_path: Path | None = None, recorder: SegmentRecorder | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> ClapCalibrationReport:
    """Top-level `opendive calibrate-clap` entrypoint."""
    cfg = load_config(config_path) if config_path is not None and config_path.is_file() else None
    base_clap = cfg.clap if cfg is not None else ClapConfig()
    if self_test:
        synth_samples, synth_scorer = build_self_test_clap_bundle()
        active_samples = samples if samples is not None else synth_samples
        active_scorer = yamnet_scorer if yamnet_scorer is not None else synth_scorer
    else:
        active_scorer = yamnet_scorer if yamnet_scorer is not None else _resolve_live_yamnet_scorer(yamnet_model_path)
        active_samples = samples if samples is not None else record_clap_samples(
            audio_config=cfg.audio if cfg is not None else AudioConfig(),
            recorder=recorder,
            prompt_fn=output_fn if not as_json else None,
        )

    report = calibrate_clap_from_samples(active_samples, yamnet_scorer=active_scorer, base_config=base_clap, vad_scorer=vad_scorer)
    if apply and not dry_run:
        target = config_path if config_path is not None else Path.home() / ".config" / "opendive" / "config.toml"
        apply_clap_config_to_toml(target, report.recommended)
    if output_fn is not None:
        output_fn(report.to_json() if as_json else report.format_text())
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `opendive calibrate-clap`."""
    parser = argparse.ArgumentParser(prog="opendive calibrate-clap", description="Calibrate double-clap DSP and YAMNet thresholds.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    parser.add_argument("--apply", action="store_true", help="Write tuned [clap] section to config.toml.")
    parser.add_argument("--dry-run", action="store_true", help="Report tuned thresholds without writing config.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic offline calibration without a mic.")
    parser.add_argument("--yamnet-model", type=Path, default=None, help="Explicit path to yamnet_1d.onnx.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = run_calibrate_clap(
        config_path=args.config, apply=bool(args.apply), dry_run=bool(args.dry_run),
        as_json=bool(args.as_json), self_test=bool(args.self_test),
        yamnet_model_path=args.yamnet_model, output_fn=print,
    )
    return 0 if report.false_positives == 0 and report.true_positives == report.total_claps else 1


__all__ = [
    "DEFAULT_DSP_GRID", "DEFAULT_MARGIN_GRID", "DEFAULT_PROB_GRID",
    "ClapCalibrationReport", "ClapCalibrationSamples", "SegmentRecorder",
    "apply_clap_config_to_toml", "build_parser", "build_self_test_clap_bundle",
    "calibrate_clap_from_samples", "main", "record_clap_samples", "run_calibrate_clap",
]

if __name__ == "__main__":
    raise SystemExit(main())
