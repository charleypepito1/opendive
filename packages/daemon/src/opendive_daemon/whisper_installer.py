"""1-click cross-platform installer for ``whisper.cpp`` (``whisper-cli`` + ``large-v3-turbo-q5_0``).

Invoked by ``opendive doctor --fix`` (and Setup) so users never have to run standalone scripts.
Scans recent ``ggml-org/whisper.cpp`` releases to handle source-only ``vX.Y.Z`` tags whose
``assets`` list is empty, picking the latest ``bNNNN`` binary build automatically.
"""

from __future__ import annotations

import contextlib
import io
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from opendive_audio.whisper_stt import find_whisper_cli_and_model
from opendive_daemon.model_catalog import resolve_cache_dir

WHISPER_RELEASES_API = "https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=10"
DEFAULT_WHISPER_MODEL = "ggml-large-v3-turbo-q5_0.bin"
DEFAULT_WHISPER_MODEL_URL = (
    f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{DEFAULT_WHISPER_MODEL}"
)


def _find_windows_asset_url(releases: list[dict[str, Any]]) -> tuple[str, str] | None:
    """Find the latest release asset matching ``whisper-bin-x64.zip`` across recent tags."""
    for rel in releases:
        assets = rel.get("assets")
        if not isinstance(assets, list):
            continue
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name", ""))
            url = str(asset.get("browser_download_url", ""))
            if name == "whisper-bin-x64.zip" and url:
                return (str(rel.get("tag_name", "")), url)
    return None


def _stream_download(
    client: httpx.Client,
    url: str,
    dest: Path,
    *,
    label: str,
    log: Callable[[str], None],
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", "0") or "0")
        done = 0
        last_pct = -10
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int((done * 100) / total)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        log(f"  {label}: {pct}% ({done // (1024 * 1024)} / {total // (1024 * 1024)} MB)")
    tmp.replace(dest)


def install_whisper_local(
    *,
    cache_dir: Path | None = None,
    log: Callable[[str], None] = print,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Install ``whisper-cli`` and ``ggml-large-v3-turbo-q5_0.bin`` into OpenDive's cache."""
    existing_bin, existing_model = find_whisper_cli_and_model()
    models_root = cache_dir if cache_dir is not None else resolve_cache_dir(None)
    whisper_dir = models_root / "whisper"
    whisper_dir.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), headers={"User-Agent": "OpenDive"})
    try:
        # 1. Ensure whisper-cli binary exists.
        bin_path = existing_bin
        if bin_path is None:
            if sys.platform == "win32":
                log("Fetching latest ggml-org/whisper.cpp Windows x64 binary release...")
                rel_resp = http.get(WHISPER_RELEASES_API)
                rel_resp.raise_for_status()
                releases = rel_resp.json()
                found = _find_windows_asset_url(releases if isinstance(releases, list) else [])
                if found is None:
                    return {"ok": False, "error": "Could not locate whisper-bin-x64.zip in recent whisper.cpp releases"}
                tag, zip_url = found
                log(f"Downloading whisper-bin-x64.zip ({tag})...")
                zip_resp = http.get(zip_url, follow_redirects=True)
                zip_resp.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        fname = Path(info.filename).name
                        if fname.lower() == "whisper-cli.exe" or fname.lower().endswith(".dll"):
                            target = whisper_dir / fname
                            target.write_bytes(zf.read(info))
                bin_path = whisper_dir / "whisper-cli.exe"
                if not bin_path.is_file():
                    return {"ok": False, "error": "whisper-cli.exe was missing inside downloaded archive"}
                log(f"Installed whisper-cli.exe -> {bin_path}")
            elif sys.platform == "darwin" and shutil.which("brew"):
                log("Installing whisper-cpp via Homebrew...")
                subprocess.run(["brew", "install", "whisper-cpp"], check=False)
                bin_path, _ = find_whisper_cli_and_model()
            else:
                return {"ok": False, "error": "Install whisper.cpp (`whisper-cli`) for your platform first"}
        else:
            log(f"whisper-cli already installed -> {bin_path}")

        # 2. Ensure ggml-large-v3-turbo-q5_0.bin model exists.
        model_path = existing_model
        if model_path is None:
            dest_model = whisper_dir / DEFAULT_WHISPER_MODEL
            log(f"Downloading {DEFAULT_WHISPER_MODEL} (~574 MB) into {whisper_dir} ...")
            _stream_download(http, DEFAULT_WHISPER_MODEL_URL, dest_model, label=DEFAULT_WHISPER_MODEL, log=log)
            model_path = dest_model
            log(f"Installed Whisper model -> {model_path}")
        else:
            log(f"Whisper model already installed -> {model_path}")

        return {
            "ok": True,
            "binary": str(bin_path) if bin_path else None,
            "model": str(model_path) if model_path else None,
            "whisper_dir": str(whisper_dir),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if owns_client:
            with contextlib.suppress(Exception):
                http.close()


__all__ = ["DEFAULT_WHISPER_MODEL", "install_whisper_local"]
