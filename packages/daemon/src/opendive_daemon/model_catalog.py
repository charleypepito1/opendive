"""SHA256-pinned model catalog, streaming downloader, and ONNX contract verifier for OpenDive."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import os
import re
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

ALLOWED_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"})
BLOCKED_MODEL_FAMILIES: tuple[str, ...] = ("parakeet-tdt", "parakeet", "kyutai", "funasr")
PROFILES: tuple[str, ...] = ("free_hybrid", "paid_hybrid", "local_8gb", "local_16gb")
LOCAL_ROUTER_PROFILES: frozenset[str] = frozenset({"local_8gb", "local_16gb"})
MOONSHINE_VARIANTS: tuple[str, ...] = ("small", "tiny")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DISALLOWED_SPDX_RE = re.compile(r"\b(cc-by-4\.0|cc-by-nc(?:-\d(?:\.\d)?)?|agpl|lgpl|gpl(?:v?\d(?:\.\d)?)?|cpml)\b", re.IGNORECASE)
_NON_EN_MOONSHINE_RE = re.compile(
    r"(?:moonshine[^/\s]*|streaming)-(?!en\b)(?:fr|es|de|ar|zh|ja|ko|vi|uk|hi|ru|pt|it)(?:-[a-z]{2})?\b|moonshine.*(?:french|non[-_]?en)",
    re.IGNORECASE,
)
_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
_CONTRACT_BY_FILENAME: dict[str, str] = {
    "yamnet_wave15600.onnx": "yamnet_wave15600",
    "smart-turn-v3.2-cpu.onnx": "smart_turn_v3_2",
    "kokoro-v1.0.int8.onnx": "kokoro_v1_0",
}


class ModelDownloadError(RuntimeError):
    """Base error for model catalog, integrity, and ONNX contract checks."""


class CatalogError(ModelDownloadError, ValueError):
    """Raised when the model catalog violates license, family, checksum, or hygiene invariants."""


class IntegrityError(ModelDownloadError):
    """Raised when a file's byte size or SHA-256 digest does not match."""


class ContractError(ModelDownloadError):
    """Raised when an ONNX model or Moonshine directory violates its contract."""


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    id: str
    group: str
    url: str
    relpath: str
    size_bytes: int
    sha256: str
    license: str
    onnx_contract: str | None = None


@dataclass(frozen=True, slots=True)
class OnnxTensorSpec:
    name: str
    shape: tuple[int | str | None, ...]


@dataclass(frozen=True, slots=True)
class OnnxModelSpec:
    inputs: tuple[OnnxTensorSpec, ...]
    outputs: tuple[OnnxTensorSpec, ...]


@dataclass(frozen=True, slots=True)
class DownloadResult:
    artifact: ModelArtifact
    path: Path
    status: Literal["cached", "downloaded", "dry_run"]


OnnxInspector = Callable[[Path], OnnxModelSpec]
ProgressCallback = Callable[[ModelArtifact, int, int, str], None]


def _moonshine_group(group: str, variant_slug: str, files: Sequence[tuple[str, int, str]]) -> tuple[ModelArtifact, ...]:
    base = f"https://download.moonshine.ai/model/{variant_slug}/quantized_26_11_02"
    return tuple(
        ModelArtifact(f"{group}_{n.replace('.', '_')}", group, f"{base}/{n}", f"moonshine/{variant_slug}/{n}", s, h, "MIT")
        for n, s, h in files
    )


_YAMNET_BASE = "https://huggingface.co/bragigmbh/yamnet-onnx/resolve/7491847842ee104f8639d82e3b3d9df359bd03a9"
_SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx"
_SMART_TURN_URL = "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx"
_KOKORO_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
_KEV_URL = "https://huggingface.co/ggml-org/Kev-4B-GGUF/resolve/main/Kev-4B-Q4_K_M.gguf"

_MOONSHINE_SMALL_FILES: tuple[tuple[str, int, str], ...] = (
    ("adapter.ort", 2_870_320, "100d4806a3ba19b739fa9ae5c952e4d5267983090eea4a085e08d3e0bfd6875b"),
    ("cross_kv.ort", 5_356_496, "aa0ed033b7065ef744c36dce00228c708b43f2f2410e8ec782a960105c8595f7"),
    ("decoder_kv.ort", 82_043_616, "e4fae3869851b861177b5e1619c77ec9262365b2747ec322298d11753e88b38d"),
    ("encoder.ort", 44_148_536, "f61486dc7b017cee99196366dcc977a173f45f2f387b0b7977695d0f0565d234"),
    ("frontend.model.ort", 26_992, "4a8d5ef7e99a5e3011dbf09ffac4176056587f2aec20f885d606b9f55fbed408"),
    ("frontend.weights.ort", 7_769_416, "5379f3dfebe849c6cbacf84f0aa7441956f9572efe1720d44aa267e7dff93056"),
    ("streaming_config.json", 512, "26f02b6afb22d60871a5efd85c3d38e569cc0ddb6c5eb6e93d3260152ae8a47a"),
    ("tokenizer.bin", 249_974, "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d"),
)
_MOONSHINE_TINY_FILES: tuple[tuple[str, int, str], ...] = (
    ("adapter.ort", 1_319_616, "c5f9f7cc98c27a965d8e200816f7e5c07b892712bb30cf07444bbde4ffd38199"),
    ("cross_kv.ort", 1_287_504, "5f68900da4ea20f40fbe67bbec36399f0d47faedbd7198b29abd9dc5f472ef9f"),
    ("decoder_kv.ort", 32_748_720, "6564f2c9a19de44195a53e336e07d05108f14babab57105d623bb68b79572d75"),
    ("encoder.ort", 7_675_392, "617e403b2aae48f2474e0b148bf835deb9510bc8692efeabfe27203959a3256e"),
    ("frontend.model.ort", 23_392, "5662679f0e5758646d8eade3bc4b5d9ebda875feb6e696c0cc5f1a08fea2219e"),
    ("frontend.weights.ort", 2_093_416, "55c91d7efab9f7506d7d753131cba72145ff016be3447319fe414a31e13f25b4"),
    ("streaming_config.json", 509, "74fe5ddebd63b17caf59e8a3b18c17547ff7bce1642050edbb1c3962674f8950"),
    ("tokenizer.bin", 249_974, "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d"),
)

MODEL_CATALOG: tuple[ModelArtifact, ...] = (
    ModelArtifact("yamnet_wave15600", "yamnet", f"{_YAMNET_BASE}/yamnet_wave15600.onnx", "yamnet/yamnet_wave15600.onnx", 16_061_896, "eeb6971b50009526c918a324b8816c83b266856830c375cb3181efbce0f727a3", "Apache-2.0", "yamnet_wave15600"),
    ModelArtifact("yamnet_class_map", "yamnet", f"{_YAMNET_BASE}/yamnet_class_map.csv", "yamnet/yamnet_class_map.csv", 14_096, "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2", "Apache-2.0"),
    ModelArtifact("silero_vad", "silero", _SILERO_URL, "silero/silero_vad.onnx", 2_204_103, "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31", "MIT"),
    ModelArtifact("smart_turn_v3_2_cpu", "smart_turn", _SMART_TURN_URL, "smart_turn/smart-turn-v3.2-cpu.onnx", 8_679_182, "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f", "BSD-2-Clause", "smart_turn_v3_2"),
    *_moonshine_group("moonshine_small", "small-streaming-en", _MOONSHINE_SMALL_FILES),
    *_moonshine_group("moonshine_tiny", "tiny-streaming-en", _MOONSHINE_TINY_FILES),
    ModelArtifact("kokoro_v1_0_int8", "kokoro", f"{_KOKORO_BASE}/kokoro-v1.0.int8.onnx", "kokoro/kokoro-v1.0.int8.onnx", 92_361_271, "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb", "Apache-2.0", "kokoro_v1_0"),
    ModelArtifact("kokoro_voices_v1_0", "kokoro", f"{_KOKORO_BASE}/voices-v1.0.bin", "kokoro/voices-v1.0.bin", 28_214_398, "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d", "Apache-2.0"),
    ModelArtifact("kev_4b_q4_k_m", "systemone_local", _KEV_URL, "systemone/Kev-4B-Q4_K_M.gguf", 3_033_489_824, "33ae6b18926502b2209a1bf7d3b61a350d65938441515c686bb87d226a19eff9", "Apache-2.0"),
)


def resolve_cache_dir(cache_dir: Path | None = None) -> Path:
    """Resolve model cache dir: explicit arg > $OPENDIVE_CACHE_DIR/models > ~/.cache/opendive/models."""
    if cache_dir is not None:
        return cache_dir.expanduser()
    env_dir = os.environ.get("OPENDIVE_CACHE_DIR", "").strip()
    return (Path(env_dir).expanduser() / "models") if env_dir else (Path.home() / ".cache" / "opendive" / "models")


def _is_moonshine_entry(entry: ModelArtifact) -> bool:
    return entry.group.startswith("moonshine") or "moonshine" in Path(entry.relpath).parts


def validate_model_license_and_checksum(
    model_id: str, spdx_license: str, sha256_expected: str | None = None, *, relpath: str = "", url: str = ""
) -> None:
    """Runtime SPDX allowlist, blocked-family, and SHA-256 gate invoked before download/registration."""
    ident = f"{model_id} {relpath} {url}".lower()
    for family in BLOCKED_MODEL_FAMILIES:
        if family in ident:
            raise ValueError(f"Model '{model_id}' belongs to blocked weight family '{family}' (disallowed license policy)")
    if "moonshine" in ident and _NON_EN_MOONSHINE_RE.search(ident):
        raise ValueError(f"Model '{model_id}' is a blocked non-EN Moonshine weight (only MIT English .ort allowed)")
    spdx = (spdx_license or "").strip()
    if _DISALLOWED_SPDX_RE.search(spdx) or spdx not in ALLOWED_LICENSES:
        raise ValueError(f"Artifact '{model_id}' has disallowed license '{spdx_license}' (allowed SPDX: {sorted(ALLOWED_LICENSES)})")
    if sha256_expected is not None and not _SHA256_RE.match(sha256_expected.strip().lower()):
        raise ValueError(f"Artifact '{model_id}' has invalid sha256: {sha256_expected!r}")


def register_model_artifact(artifact: ModelArtifact, registry: list[ModelArtifact] | None = None) -> ModelArtifact:
    """Validate and optionally append a ``ModelArtifact`` to a runtime registry."""
    validate_model_license_and_checksum(artifact.id, artifact.license, artifact.sha256, relpath=artifact.relpath, url=artifact.url)
    validate_catalog((artifact,))
    if registry is not None:
        registry.append(artifact)
    return artifact


def validate_catalog(catalog: Sequence[ModelArtifact] = MODEL_CATALOG) -> None:
    """Enforce SPDX license hygiene, blocked families, unique IDs/paths, valid hashes, and Moonshine .ort-only rule."""
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for entry in catalog:
        if entry.id in seen_ids:
            raise CatalogError(f"Duplicate artifact id: {entry.id}")
        seen_ids.add(entry.id)
        if entry.relpath in seen_paths:
            raise CatalogError(f"Duplicate artifact relpath: {entry.relpath}")
        seen_paths.add(entry.relpath)
        try:
            validate_model_license_and_checksum(entry.id, entry.license, entry.sha256, relpath=entry.relpath, url=entry.url)
        except ValueError as exc:
            raise CatalogError(str(exc)) from exc
        if entry.size_bytes <= 0:
            raise CatalogError(f"Artifact '{entry.id}' has non-positive size: {entry.size_bytes}")
        if _is_moonshine_entry(entry) and (entry.relpath.lower().endswith(".onnx") or entry.url.lower().endswith(".onnx")):
            raise CatalogError(f"Moonshine artifact '{entry.id}' must use .ort, never .onnx: {entry.relpath}")


def ensure_no_moonshine_onnx(cache_dir: Path) -> None:
    """Fail if any stray .onnx artifact exists inside the Moonshine cache directory."""
    moonshine_root = cache_dir / "moonshine"
    if not moonshine_root.exists():
        return
    stray = sorted(p for p in moonshine_root.rglob("*.onnx") if p.is_file())
    if stray:
        raise ContractError(f"Forbidden .onnx files found under moonshine cache: {', '.join(str(p.relative_to(cache_dir)) for p in stray)}")


def select_artifacts(
    profile: str = "free_hybrid", moonshine: str = "small", catalog: Sequence[ModelArtifact] = MODEL_CATALOG
) -> tuple[ModelArtifact, ...]:
    """Select pinned artifacts for the requested profile and Moonshine variant."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile '{profile}' (expected one of {PROFILES})")
    if moonshine not in MOONSHINE_VARIANTS:
        raise ValueError(f"Unknown moonshine variant '{moonshine}' (expected one of {MOONSHINE_VARIANTS})")
    groups = {"yamnet", "silero", "smart_turn", f"moonshine_{moonshine}", "kokoro"}
    if profile in LOCAL_ROUTER_PROFILES:
        groups.add("systemone_local")
    return tuple(entry for entry in catalog if entry.group in groups)


def sha256_file(path: Path) -> tuple[int, str]:
    """Return (byte_size, lowercase_hex_sha256) by streaming in 1 MiB chunks."""
    digest, total = hashlib.sha256(), 0
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            total += len(chunk)
            digest.update(chunk)
    return total, digest.hexdigest()


def _inspect_onnx_with_ort(path: Path) -> OnnxModelSpec:
    """Lazily load onnxruntime with single-thread arena-off options to inspect I/O specs."""
    ort = importlib.import_module("onnxruntime")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads, opts.enable_cpu_mem_arena = 1, 1, False
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return OnnxModelSpec(
        inputs=tuple(OnnxTensorSpec(i.name, tuple(i.shape)) for i in session.get_inputs()),
        outputs=tuple(OnnxTensorSpec(o.name, tuple(o.shape)) for o in session.get_outputs()),
    )


def verify_onnx_contract(artifact: ModelArtifact, path: Path, inspector: OnnxInspector | None = None) -> None:
    """Verify pinned ONNX I/O tensor signatures for YAMNet, Smart Turn v3.2, and Kokoro."""
    if _is_moonshine_entry(artifact) and (path.suffix.lower() == ".onnx" or artifact.relpath.lower().endswith(".onnx")):
        raise ContractError(f"Moonshine models must never be .onnx: {artifact.relpath}")
    key = artifact.onnx_contract or _CONTRACT_BY_FILENAME.get(Path(artifact.relpath).name)
    if key is None:
        return
    spec = (inspector or _inspect_onnx_with_ort)(path)
    if key == "yamnet_wave15600":
        shape = list(spec.inputs[0].shape) if spec.inputs else []
        if shape != [15600]:
            raise ContractError(f"YAMNet contract failed for {artifact.id}: expected input[0] [15600], got {shape}")
        output_names = [o.name for o in spec.outputs]
        if "scores" not in output_names:
            raise ContractError(f"YAMNet contract failed for {artifact.id}: 'scores' missing from {output_names}")
    elif key == "smart_turn_v3_2":
        shape = list(spec.inputs[0].shape) if spec.inputs else []
        if len(shape) != 3 or shape[1:] != [80, 800]:
            raise ContractError(f"Smart Turn contract failed for {artifact.id}: expected [batch, 80, 800], got {shape}")
    elif key == "kokoro_v1_0":
        input_names = {i.name for i in spec.inputs}
        missing = sorted({"tokens", "style", "speed"} - input_names)
        if missing:
            raise ContractError(f"Kokoro contract failed for {artifact.id}: missing inputs {missing} (got {sorted(input_names)})")
    else:
        raise ContractError(f"Unknown ONNX contract key '{key}' for {artifact.id}")


def verify_file_integrity(artifact: ModelArtifact, path: Path) -> None:
    """Verify a cached artifact exists and matches its exact byte size and SHA-256."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing model artifact '{artifact.id}': {path}")
    actual_size, actual_sha = sha256_file(path)
    if actual_size != artifact.size_bytes:
        raise IntegrityError(f"Size mismatch for '{artifact.id}': expected {artifact.size_bytes} bytes, got {actual_size}")
    if actual_sha != artifact.sha256:
        raise IntegrityError(f"SHA-256 mismatch for '{artifact.id}': expected {artifact.sha256}, got {actual_sha}")


def download_artifact(
    artifact: ModelArtifact,
    cache_dir: Path,
    *,
    client: httpx.Client | None = None,
    verify_onnx: bool = False,
    inspector: OnnxInspector | None = None,
    dry_run: bool = False,
    on_progress: ProgressCallback | None = None,
) -> DownloadResult:
    """Atomically download and verify a single artifact, skipping if already valid on disk."""
    validate_model_license_and_checksum(artifact.id, artifact.license, artifact.sha256, relpath=artifact.relpath, url=artifact.url)
    validate_catalog((artifact,))
    target = cache_dir / artifact.relpath

    if target.is_file():
        actual_size, actual_sha = sha256_file(target)
        if actual_size == artifact.size_bytes and actual_sha == artifact.sha256:
            if verify_onnx or inspector is not None:
                verify_onnx_contract(artifact, target, inspector=inspector)
            if on_progress is not None:
                on_progress(artifact, artifact.size_bytes, artifact.size_bytes, "cached")
            return DownloadResult(artifact=artifact, path=target, status="cached")
    if dry_run:
        return DownloadResult(artifact=artifact, path=target, status="dry_run")

    target.parent.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0))
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".part", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
            digest, total_bytes = hashlib.sha256(), 0
            if on_progress is not None:
                on_progress(artifact, 0, artifact.size_bytes, "downloading")
            with active_client.stream("GET", artifact.url, follow_redirects=True) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=_CHUNK_BYTES):
                    if chunk:
                        tmp_file.write(chunk)
                        digest.update(chunk)
                        total_bytes += len(chunk)
                        if on_progress is not None:
                            on_progress(artifact, total_bytes, artifact.size_bytes, "downloading")

        if total_bytes != artifact.size_bytes:
            raise IntegrityError(f"Size mismatch for '{artifact.id}': expected {artifact.size_bytes} bytes, got {total_bytes}")
        actual_sha = digest.hexdigest()
        if actual_sha != artifact.sha256:
            raise IntegrityError(f"SHA-256 mismatch for '{artifact.id}': expected {artifact.sha256}, got {actual_sha}")
        if on_progress is not None:
            on_progress(artifact, total_bytes, artifact.size_bytes, "verifying")
        if verify_onnx or inspector is not None:
            verify_onnx_contract(artifact, tmp_path, inspector=inspector)
        os.replace(tmp_path, target)
        tmp_path = None
        if on_progress is not None:
            on_progress(artifact, artifact.size_bytes, artifact.size_bytes, "downloaded")
        return DownloadResult(artifact=artifact, path=target, status="downloaded")
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if owns_client:
            active_client.close()


def verify_cache(
    artifacts: Sequence[ModelArtifact], cache_dir: Path, *, verify_onnx: bool = False, inspector: OnnxInspector | None = None
) -> list[str]:
    """Verify all selected artifacts in cache_dir, returning a list of error messages."""
    errors: list[str] = []
    try:
        ensure_no_moonshine_onnx(cache_dir)
    except ContractError as exc:
        errors.append(str(exc))
    for artifact in artifacts:
        path = cache_dir / artifact.relpath
        try:
            verify_file_integrity(artifact, path)
            if verify_onnx or inspector is not None:
                verify_onnx_contract(artifact, path, inspector=inspector)
        except (FileNotFoundError, ModelDownloadError) as exc:
            errors.append(str(exc))
    return errors


def format_size(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MiB"
    return f"{num_bytes / 1024:.1f} KiB"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and verify SHA256-pinned OpenDive models.")
    parser.add_argument("--list", action="store_true", help="List selected artifacts and exit.")
    parser.add_argument("--verify", action="store_true", help="Verify cached files without downloading.")
    parser.add_argument("--profile", choices=PROFILES, default="free_hybrid", help="Deployment profile.")
    parser.add_argument("--moonshine", choices=MOONSHINE_VARIANTS, default="small", help="Moonshine .ort variant.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override model cache directory.")
    parser.add_argument("--dry-run", action="store_true", help="Report planned downloads without writing.")
    return parser


def main(
    argv: Sequence[str] | None = None, *, client: httpx.Client | None = None, inspector: OnnxInspector | None = None
) -> int:
    """CLI entrypoint for listing, verifying, and downloading OpenDive models."""
    validate_catalog(MODEL_CATALOG)
    args = _build_parser().parse_args(argv)
    cache_dir = resolve_cache_dir(args.cache_dir)
    artifacts = select_artifacts(profile=args.profile, moonshine=args.moonshine)
    total_bytes = sum(a.size_bytes for a in artifacts)

    if args.list:
        print(f"OpenDive model catalog (profile={args.profile}, moonshine={args.moonshine}, count={len(artifacts)}, total={format_size(total_bytes)}, cache={cache_dir})")
        for a in artifacts:
            print(f"  {a.id:36s} {a.license:12s} {format_size(a.size_bytes):>10s}  {a.relpath}")
        return 0

    has_ort = inspector is not None or importlib.util.find_spec("onnxruntime") is not None
    if args.verify:
        errors = verify_cache(artifacts, cache_dir, verify_onnx=has_ort, inspector=inspector)
        if errors:
            for err in errors:
                print(f"FAIL  {err}", file=sys.stderr)
            return 1
        print(f"verify: OK ({len(artifacts)} artifacts verified in {cache_dir})")
        return 0

    ensure_no_moonshine_onnx(cache_dir)
    owns_client = client is None
    active_client = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0))
    try:
        for artifact in artifacts:
            res = download_artifact(
                artifact, cache_dir, client=active_client, verify_onnx=has_ort and not args.dry_run, inspector=inspector, dry_run=args.dry_run
            )
            print(f"{res.status.upper():10s} {artifact.relpath} ({format_size(artifact.size_bytes)})")
    finally:
        if owns_client:
            active_client.close()
    return 0


validate_catalog(MODEL_CATALOG)
