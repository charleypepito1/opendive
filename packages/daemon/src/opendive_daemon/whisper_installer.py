"""Smart 1-click installer & detector for ``whisper.cpp`` (``whisper-server`` / ``whisper-cli``).

Reuses any already-installed ``whisper-server`` or ``whisper-cli`` binary (including
``/opt/homebrew/bin``, ``/usr/local/bin``, standard caches, and PATH) and skips dummy
``for-tests-*`` GGML files. Downloads the hardware-matched MIT GGML Whisper model into
``<cache_dir>/models/whisper/`` when missing, and returns ``already_installed=True`` immediately
when both binary and model are already present.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from opendive_audio.warm_stt import is_allowlisted_stt_model_path
from opendive_audio.whisper_stt import is_whisper_cuda_binary
from opendive_daemon.gpu_runtime import GpuRuntimePlan, probe_gpu_runtime
from opendive_daemon.model_catalog import resolve_cache_dir
from opendive_daemon.stt_hardware import (
    RecommendedWhisperModel,
    build_whisper_probe_payload,
    is_model_oversized_for_hardware,
    preferred_whisper_model_order,
    recommend_whisper_model,
)
from opendive_daemon.user_config import normalize_cache_root

WHISPER_RELEASES_API = "https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=10"
DEFAULT_WHISPER_MODEL = "ggml-large-v3-turbo-q5_0.bin"
DEFAULT_WHISPER_MODEL_URL = (
    f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{DEFAULT_WHISPER_MODEL}"
)
WHISPER_MODEL_DOWNLOAD_MB = 574
WHISPER_FULL_DOWNLOAD_MB = 610

PREFERRED_WHISPER_MODELS: tuple[str, ...] = (
    "ggml-large-v3-turbo-q5_0.bin",
    "ggml-large-v3-turbo-q8_0.bin",
    "ggml-large-v3-turbo.bin",
    "ggml-medium.bin",
    "ggml-small.bin",
    "ggml-small.en.bin",
    "ggml-base.bin",
    "ggml-base.en.bin",
)
_DUMMY_MODEL_TOKENS: tuple[str, ...] = ("for-tests", "test-model", "dummy")
_UNSET: Any = object()


def _resolve_whisper_dir(cache_dir: Path | None) -> Path:
    if cache_dir is not None:
        return normalize_cache_root(cache_dir) / "models" / "whisper"
    return resolve_cache_dir(None) / "whisper"


def is_real_ggml_model(path: Path) -> bool:
    """Return True iff ``path`` is a real allowlisted GGML Whisper model (skipping ``for-tests-*``)."""
    if not path.is_file():
        return False
    low = path.name.lower()
    if not (low.startswith("ggml-") and low.endswith(".bin")):
        return False
    if any(tok in low for tok in _DUMMY_MODEL_TOKENS):
        return False
    return is_allowlisted_stt_model_path(path)


def _system_dirs(*, for_models: bool) -> list[Path]:
    if sys.platform == "darwin":
        base = [
            Path.home() / ".cache" / "whisper",
            Path.home() / ".cache" / "whisper.cpp",
            Path.home() / ".local" / "share" / "whisper",
        ]
        if for_models:
            return [*base, Path("/opt/homebrew/share/whisper-cpp"), Path("/opt/homebrew/share/whisper.cpp"), Path("/usr/local/share/whisper-cpp"), Path("/usr/local/share/whisper.cpp")]
        return [Path("/opt/homebrew/bin"), Path("/usr/local/bin"), *base]
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        extra = [Path.home() / ".cache" / "whisper", Path.home() / ".cache" / "whisper.cpp"]
        return ([Path(local_app) / "whisper.cpp"] if local_app else []) + extra
    if for_models:
        return [
            Path.home() / ".local" / "share" / "whisper",
            Path("/usr/local/share/whisper-cpp"),
            Path("/usr/share/whisper-cpp"),
        ]
    return [Path("/usr/local/bin"), Path("/usr/bin"), Path.home() / ".local" / "bin", Path.home() / ".local" / "share" / "whisper"]


def _dedupe_paths(paths: Sequence[Path]) -> list[Path]:
    return list(dict.fromkeys(paths))


def find_existing_whisper_binary(
    *, cache_dir: Path | None = None, extra_dirs: Sequence[Path] = (), check_system: bool = True
) -> Path | None:
    """Locate an existing ``whisper-server`` (preferred, CUDA-first on Windows) or ``whisper-cli`` binary."""
    dirs = _dedupe_paths([_resolve_whisper_dir(cache_dir), *extra_dirs, *(_system_dirs(for_models=False) if check_system else ())])
    groups: tuple[tuple[str, ...], ...] = (
        (("whisper-server.exe", "whisper-server"), ("whisper-cli.exe", "whisper-cli", "main.exe"))
        if sys.platform == "win32"
        else (("whisper-server",), ("whisper-cli", "whisper-cpp"))
    )
    for names in groups:
        found_group: list[Path] = []
        for d in dirs:
            for name in names:
                if (cand := d / name).is_file():
                    found_group.append(cand)
        if check_system:
            for name in names:
                if found := shutil.which(name):
                    found_group.append(Path(found))
        if found_group:
            if sys.platform == "win32":
                for cand in found_group:
                    if is_whisper_cuda_binary(cand):
                        return cand
            return found_group[0]
    return None


def find_existing_whisper_model(
    *,
    cache_dir: Path | None = None,
    extra_dirs: Sequence[Path] = (),
    check_system: bool = True,
    preferred_models: Sequence[str] | None = None,
) -> Path | None:
    """Locate the best hardware-matched real GGML Whisper model (skipping ``for-tests-*``)."""
    dirs = _dedupe_paths([_resolve_whisper_dir(cache_dir), *extra_dirs, *(_system_dirs(for_models=True) if check_system else ())])
    order = preferred_models if preferred_models is not None else preferred_whisper_model_order()
    for mname in order:
        for d in dirs:
            if is_real_ggml_model(cand := d / mname):
                return cand
    for d in dirs:
        if d.is_dir():
            for cand in sorted(d.glob("ggml-*.bin")):
                if is_real_ggml_model(cand):
                    return cand
    return None


def probe_whisper_installation(
    *,
    cache_dir: Path | None = None,
    extra_bin_dirs: Sequence[Path] = (),
    extra_model_dirs: Sequence[Path] = (),
    check_system: bool = True,
    binary_override: Path | str | None = _UNSET,
    model_override: Path | str | None = _UNSET,
    recommended_model: RecommendedWhisperModel | None = None,
) -> dict[str, Any]:
    """Probe Whisper binary & hardware-matched GGML model readiness for the Setup UI scanner."""
    gpu_plan = probe_gpu_runtime() if sys.platform != "darwin" else None
    rec = recommend_whisper_model(gpu_plan=gpu_plan) if recommended_model is None else recommended_model
    if binary_override is _UNSET:
        bin_path = find_existing_whisper_binary(cache_dir=cache_dir, extra_dirs=extra_bin_dirs, check_system=check_system)
    elif binary_override is None or not str(binary_override).strip():
        bin_path = None
    else:
        bin_path = Path(binary_override)

    if model_override is _UNSET:
        model_path = find_existing_whisper_model(
            cache_dir=cache_dir,
            extra_dirs=extra_model_dirs,
            check_system=check_system,
            preferred_models=preferred_whisper_model_order(rec),
        )
    elif model_override is None or not str(model_override).strip():
        model_path = None
    else:
        cand_m = Path(model_override)
        model_path = None if any(tok in cand_m.name.lower() for tok in _DUMMY_MODEL_TOKENS) else cand_m

    wants_cuda = sys.platform == "win32" and binary_override is _UNSET and (gpu_plan is not None and gpu_plan.whisper_gpu_backend == "cuda")
    cuda_ready = (not wants_cuda) or is_whisper_cuda_binary(bin_path)
    needs_cuda_upgrade = bin_path is not None and wants_cuda and not cuda_ready
    model_label = model_path.name if model_path is not None else None
    needs_model_optimize = model_path is not None and model_override is _UNSET and is_model_oversized_for_hardware(model_label, rec)
    return build_whisper_probe_payload(
        rec=rec,
        bin_path=bin_path,
        model_path=model_path,
        cuda_ready=cuda_ready,
        needs_cuda_upgrade=needs_cuda_upgrade,
        needs_model_optimize=needs_model_optimize,
    )


def _asset_matches_windows_pattern(asset_name: str, pattern: str) -> bool:
    low = asset_name.lower()
    pat = pattern.lower()
    if pat == "whisper-bin-x64.zip":
        return low == "whisper-bin-x64.zip"
    if not low.endswith(".zip") or "win32" in low or "arm64" in low:
        return False
    return pat in low


def _find_windows_asset_url(
    releases: list[dict[str, Any]],
    *,
    gpu_plan: GpuRuntimePlan | None = None,
) -> tuple[str, str] | None:
    """Find the best Windows x64 whisper.cpp asset matching GPU plan patterns, falling back to CPU x64."""
    patterns: tuple[str, ...] = (
        gpu_plan.whisper_asset_patterns if gpu_plan is not None else ("whisper-bin-x64.zip",)
    )
    if "whisper-bin-x64.zip" not in patterns:
        patterns = (*patterns, "whisper-bin-x64.zip")
    for pattern in patterns:
        for rel in releases:
            assets = rel.get("assets")
            if not isinstance(assets, list):
                continue
            for asset in assets:
                if not isinstance(asset, dict):
                    continue
                name, url = str(asset.get("name", "")), str(asset.get("browser_download_url", ""))
                if url and _asset_matches_windows_pattern(name, pattern):
                    return (str(rel.get("tag_name", "")), url)
    return None


def _stream_download(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    label: str,
    log: Callable[[str], None],
    on_progress: Callable[[int, int, str], None] | None = None,
    expected_sha256: str | None = None,
) -> None:
    import hashlib

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    hasher = hashlib.sha256() if expected_sha256 else None
    try:
        with client.stream("GET", url, follow_redirects=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", "0") or "0")
            done, last_pct = 0, -10
            if on_progress is not None:
                on_progress(0, total, "downloading")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    if hasher is not None:
                        hasher.update(chunk)
                    done += len(chunk)
                    if on_progress is not None:
                        on_progress(done, total or done, "downloading")
                    if total > 0 and (pct := int((done * 100) / total)) >= last_pct + 10:
                        last_pct = pct
                        log(f"  {label}: {pct}% ({done // (1024 * 1024)} / {total // (1024 * 1024)} MB)")
        if hasher is not None and expected_sha256:
            actual = hasher.hexdigest().lower()
            if actual != expected_sha256.strip().lower():
                raise ValueError(f"SHA-256 mismatch for {label}: expected {expected_sha256[:12]}..., got {actual[:12]}...")
        tmp.replace(dest)
        if on_progress is not None:
            size = dest.stat().st_size
            on_progress(size, size, "downloaded")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _find_brew_binary() -> str | None:
    if found := shutil.which("brew"):
        return found
    for cand in (Path("/opt/homebrew/bin/brew"), Path("/usr/local/bin/brew")):
        if cand.is_file():
            return str(cand)
    return None


def _install_whisper_binary(
    http: httpx.Client, whisper_dir: Path, *, cache_dir: Path | None, check_system: bool, log: Callable[[str], None]
) -> tuple[Path | None, str | None]:
    if sys.platform == "win32":
        gpu_plan = probe_gpu_runtime()
        log(f"Fetching latest ggml-org/whisper.cpp Windows x64 binary release (GPU plan: {gpu_plan.backend} -> {gpu_plan.whisper_gpu_backend})...")
        rel_resp = http.get(WHISPER_RELEASES_API)
        rel_resp.raise_for_status()
        releases = rel_resp.json()
        found = _find_windows_asset_url(releases if isinstance(releases, list) else [], gpu_plan=gpu_plan)
        if found is None:
            return None, "Could not locate Windows x64 zip asset in recent whisper.cpp releases"
        tag, zip_url = found
        log(f"Downloading {zip_url.rsplit('/', 1)[-1]} ({tag})...")
        zip_resp = http.get(zip_url, follow_redirects=True)
        zip_resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    fname = Path(info.filename).name
                    if fname.lower() in {"whisper-server.exe", "whisper-cli.exe"} or fname.lower().endswith(".dll"):
                        (whisper_dir / fname).write_bytes(zf.read(info))
        for exe in ("whisper-server.exe", "whisper-cli.exe"):
            if (cand := whisper_dir / exe).is_file():
                log(f"Installed {exe} -> {cand}")
                return cand, None
        return None, "whisper-server.exe / whisper-cli.exe missing inside downloaded archive"
    if sys.platform == "darwin" and (brew := _find_brew_binary()) is not None:
        log("Installing whisper-cpp via Homebrew...")
        subprocess.run([brew, "install", "whisper-cpp"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if bin_path := find_existing_whisper_binary(cache_dir=cache_dir, check_system=check_system):
            return bin_path, None
        return None, "Homebrew whisper-cpp install completed but whisper-server/whisper-cli was not found"
    return None, "Install whisper.cpp (`whisper-server` or `whisper-cli`) for your platform first"


def install_whisper_cpp(
    *,
    cache_dir: Path | None = None,
    log: Callable[[str], None] = print,
    client: httpx.Client | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    binary_override: Path | None = None,
    model_override: Path | None = None,
    check_system: bool = True,
    recommended_model: RecommendedWhisperModel | None = None,
    verify_sha256: bool | None = None,
) -> dict[str, Any]:
    """Reuse existing ``whisper-server``/``whisper-cli`` and install the hardware-matched MIT Whisper model."""
    gpu_plan = probe_gpu_runtime() if sys.platform != "darwin" else None
    rec = recommend_whisper_model(gpu_plan=gpu_plan) if recommended_model is None else recommended_model
    whisper_dir = _resolve_whisper_dir(cache_dir)
    existing_bin = (
        binary_override
        if (binary_override is not None and binary_override.is_file())
        else find_existing_whisper_binary(cache_dir=cache_dir, check_system=check_system)
    )
    existing_model = (
        model_override
        if (model_override is not None and is_real_ggml_model(model_override))
        else find_existing_whisper_model(
            cache_dir=cache_dir,
            check_system=check_system,
            preferred_models=preferred_whisper_model_order(rec),
        )
    )
    if existing_model is not None and model_override is None and is_model_oversized_for_hardware(existing_model.name, rec):
        log(f"Installed {existing_model.name} is oversized for this hardware; installing {rec.filename} ({rec.size_mb} MB, {rec.expected_ms_label})...")
        existing_model = None

    needs_cuda_upgrade = (
        sys.platform == "win32"
        and binary_override is None
        and existing_bin is not None
        and gpu_plan is not None
        and gpu_plan.whisper_gpu_backend == "cuda"
        and not is_whisper_cuda_binary(existing_bin)
    )
    if needs_cuda_upgrade:
        log(f"Upgrading CPU-only {existing_bin} to CUDA 12.4 GPU whisper-server...")
        existing_bin = None

    if existing_bin is not None and existing_model is not None:
        log(f"Whisper already installed ({existing_bin.name} + {existing_model.name}) - zero download")
        if on_progress is not None:
            size = existing_model.stat().st_size
            on_progress(size, size, "cached")
        return {
            "ok": True,
            "already_installed": True,
            "binary": str(existing_bin),
            "binary_reused": True,
            "model": str(existing_model),
            "model_reused": True,
            "whisper_dir": str(whisper_dir),
        }

    whisper_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), headers={"User-Agent": "OpenDive"})
    try:
        bin_path, binary_reused = existing_bin, existing_bin is not None
        if bin_path is None:
            bin_path, err = _install_whisper_binary(
                http, whisper_dir, cache_dir=cache_dir, check_system=check_system, log=log
            )
            if err is not None or bin_path is None:
                return {"ok": False, "already_installed": False, "error": err or "Whisper binary install failed"}
        else:
            log(f"Reusing existing Whisper binary -> {bin_path}")

        model_path, model_reused = existing_model, existing_model is not None
        if model_path is None:
            dest_model = whisper_dir / rec.filename
            log(f"Downloading {rec.filename} (~{rec.size_mb} MB, {rec.expected_ms_label}) into {whisper_dir} ...")
            should_verify = (client is None) if verify_sha256 is None else bool(verify_sha256)
            _stream_download(
                http, rec.url, dest_model, label=rec.filename, log=log, on_progress=on_progress,
                expected_sha256=(getattr(rec, "sha256", None) or None) if should_verify else None,
            )
            model_path = dest_model
            log(f"Installed Whisper model -> {model_path}")
        else:
            log(f"Reusing existing Whisper model -> {model_path}")

        return {
            "ok": True,
            "already_installed": False,
            "binary": str(bin_path),
            "binary_reused": binary_reused,
            "model": str(model_path),
            "model_reused": model_reused,
            "whisper_dir": str(whisper_dir),
        }
    except Exception as exc:
        return {"ok": False, "already_installed": False, "error": str(exc)}
    finally:
        if owns_client:
            with contextlib.suppress(Exception):
                http.close()


install_whisper_local = install_whisper_cpp

__all__ = [
    "DEFAULT_WHISPER_MODEL", "DEFAULT_WHISPER_MODEL_URL", "PREFERRED_WHISPER_MODELS",
    "WHISPER_FULL_DOWNLOAD_MB", "WHISPER_MODEL_DOWNLOAD_MB", "find_existing_whisper_binary",
    "find_existing_whisper_model", "install_whisper_cpp", "install_whisper_local",
    "is_real_ggml_model", "is_whisper_cuda_binary", "probe_whisper_installation",
]
