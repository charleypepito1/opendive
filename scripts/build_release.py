"""Cross-platform standalone release builder for OpenDive (macOS, Windows, Linux).

Packages:
- Standalone PyInstaller `--onedir` Python daemon (`daemon/opendive[.exe]`)
- Native Tauri v2 desktop overlay + platform helpers + bundled Turbo Browser extension
- Platform installers & portable archives with canonical filenames + SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAURI_DIR = ROOT / "apps" / "overlay-tauri"
TAURI_SRC = TAURI_DIR / "src-tauri"
EXT_DIR = ROOT / "apps" / "browser-extension"

COLLECT_SUBMODULES = (
    "opendive_daemon",
    "opendive_protocol",
    "opendive_os",
    "opendive_audio",
    "opendive_router",
    "opendive_mcp",
)
OPTIONAL_COLLECT_ALL = ("sounddevice", "onnxruntime", "pywebrtc_audio", "moonshine_voice")


def _run(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[release] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, text=True, check=check)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_checksums(out_dir: Path) -> Path:
    sums_path = out_dir / "SHA256SUMS.txt"
    lines: list[str] = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS.txt":
            continue
        lines.append(f"{_sha256_file(p)}  {p.name}")
    sums_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return sums_path


def _zip_dir(src_dir: Path, dest_zip: Path, *, root_name: str | None = None) -> None:
    if dest_zip.exists():
        dest_zip.unlink()
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(src_dir.rglob("*")):
            if item.is_dir():
                continue
            rel = item.relative_to(src_dir)
            arc = Path(root_name) / rel if root_name else rel
            zf.write(item, arc.as_posix())


def _tar_gz_dir(src_dir: Path, dest_tar: Path, *, root_name: str) -> None:
    if dest_tar.exists():
        dest_tar.unlink()
    with tarfile.open(dest_tar, "w:gz") as tf:
        tf.add(src_dir, arcname=root_name)


def build_standalone_daemon(work_dir: Path) -> Path:
    """Build a self-contained PyInstaller `--onedir` daemon binary."""
    entry = work_dir / "opendive_entry.py"
    entry.write_text(
        "from opendive_daemon.cli import main\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )
    dist_dir = work_dir / "pyi_dist"
    build_dir = work_dir / "pyi_build"
    cmd = [
        "uv", "run", "--with", "pyinstaller", "pyinstaller",
        "--noconfirm", "--clean", "--onedir",
        "--name", "opendive",
        "--distpath", str(dist_dir),
        "--workpath", str(build_dir),
        "--specpath", str(work_dir),
        "--collect-data", "opendive_audio",
    ]
    for mod in COLLECT_SUBMODULES:
        cmd += ["--collect-submodules", mod]
    for pkg in OPTIONAL_COLLECT_ALL:
        if importlib.util.find_spec(pkg) is not None:
            cmd += ["--collect-all", pkg]
    cmd.append(str(entry))
    _run(cmd, cwd=ROOT)
    daemon_dir = dist_dir / "opendive"
    exe = daemon_dir / ("opendive.exe" if sys.platform == "win32" else "opendive")
    if not exe.is_file():
        raise RuntimeError(f"Expected standalone daemon binary missing: {exe}")
    return daemon_dir


def verify_standalone_daemon(daemon_dir: Path) -> None:
    """Verify the standalone daemon runs exec --dry-run, doctor, and live WS handshake."""
    exe = daemon_dir / ("opendive.exe" if sys.platform == "win32" else "opendive")
    env = os.environ.copy()
    with tempfile.TemporaryDirectory(prefix="opendive-verify-") as tmp:
        env["HOME"] = tmp
        env["USERPROFILE"] = tmp
        env["OPENDIVE_CACHE_DIR"] = str(Path(tmp) / "cache")
        env["OPENDIVE_CONFIG_DIR"] = str(Path(tmp) / "config")

        res = subprocess.run(
            [str(exe), "exec", "search youtube for lo-fi beats", "--dry-run", "--json"],
            capture_output=True, text=True, env=env, check=True, timeout=60,
        )
        payload = json.loads(res.stdout)
        if payload.get("status") != "ok":
            raise RuntimeError(f"Unexpected exec --dry-run payload: {payload}")

        doc = subprocess.run(
            [str(exe), "doctor", "--json"],
            capture_output=True, text=True, env=env, check=False, timeout=60,
        )
        if doc.returncode not in (0, 1):
            raise RuntimeError(f"doctor failed unexpectedly ({doc.returncode}): {doc.stderr}")

        proc = subprocess.Popen(
            [str(exe), "run", "--ws", "--port", "0", "--no-audio", "--dry-run"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env,
        )
        try:
            assert proc.stdout is not None and proc.stdin is not None
            line = proc.stdout.readline().strip()
            hs = json.loads(line)
            if hs.get("host") != "127.0.0.1" or not hs.get("port") or not hs.get("token"):
                raise RuntimeError(f"Invalid WsHandshake from standalone daemon: {hs}")
        finally:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=10)
    print(f"[release] Verified standalone daemon OK: {exe}", flush=True)


def _tauri_cmd(bundles: str, config_path: Path | None = None) -> list[str]:
    if shutil.which("cargo-tauri"):
        base = ["cargo", "tauri", "build", "--bundles", bundles]
    else:
        npx = "npx.cmd" if sys.platform == "win32" else "npx"
        base = [npx, "--yes", "@tauri-apps/cli@2", "build", "--bundles", bundles]
    if config_path is not None:
        base += ["--config", str(config_path)]
    return base


def _compile_macos_helpers(macos_bin_dir: Path) -> None:
    if not shutil.which("swiftc"):
        print("[release] Note: swiftc not found; skipping native Swift helpers.", flush=True)
        return
    plist = ROOT / "scripts" / "macos_helper_info.plist"
    plist_flags = (
        ["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist", "-Xlinker", str(plist)]
        if plist.is_file() else []
    )
    helpers = [
        (
            ROOT / "scripts" / "macos_ram_capture.swift",
            macos_bin_dir / "opendive-macos-capture",
            ["-O", "-parse-as-library", "-framework", "ScreenCaptureKit", "-framework", "CoreGraphics",
             "-framework", "ImageIO", "-framework", "UniformTypeIdentifiers", *plist_flags],
        ),
        (
            ROOT / "scripts" / "macos_ram_ocr.swift",
            macos_bin_dir / "opendive-macos-ocr",
            ["-O", "-parse-as-library", "-framework", "ScreenCaptureKit", "-framework", "Vision",
             "-framework", "CoreGraphics", "-framework", "Foundation", *plist_flags],
        ),
    ]
    for src, out, flags in helpers:
        if src.is_file():
            _run(["swiftc", *flags, str(src), "-o", str(out)])
            out.chmod(0o755)

    speech_built = TAURI_SRC / "target" / "apple-speech" / "opendive-apple-speech"
    speech_out = macos_bin_dir / "opendive-apple-speech"
    if speech_built.is_file():
        shutil.copy2(speech_built, speech_out)
        speech_out.chmod(0o755)
        print("[release] Bundled opendive-apple-speech helper from Cargo build output.", flush=True)
    else:
        speech_src = TAURI_SRC / "apple_speech_helper.swift"
        info_plist = TAURI_SRC / "Info.plist"
        if speech_src.is_file():
            cmd = ["swiftc", "-O", str(speech_src), "-o", str(speech_out)]
            if info_plist.is_file():
                cmd += ["-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist", "-Xlinker", str(info_plist)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0:
                speech_out.chmod(0o755)
                print("[release] Bundled opendive-apple-speech helper.", flush=True)
            else:
                print("[release] Note: Apple SpeechAnalyzer helper skipped on this SDK.", flush=True)


def package_macos(daemon_dir: Path, out_dir: Path, work_dir: Path) -> None:
    """Build macOS OpenDive.app, embed daemon + Swift helpers + extension, emit .dmg and .app.tar.gz."""
    _run(_tauri_cmd("app"), cwd=TAURI_DIR)
    app_src = TAURI_SRC / "target" / "release" / "bundle" / "macos" / "OpenDive.app"
    if not app_src.is_dir():
        raise RuntimeError(f"Expected macOS bundle missing: {app_src}")

    staged_app = work_dir / "OpenDive.app"
    if staged_app.exists():
        shutil.rmtree(staged_app)
    shutil.copytree(app_src, staged_app, symlinks=True)

    _compile_macos_helpers(staged_app / "Contents" / "MacOS")
    res_dir = staged_app / "Contents" / "Resources"
    res_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(daemon_dir, res_dir / "daemon", symlinks=True)
    shutil.copytree(EXT_DIR, res_dir / "browser-extension", symlinks=True)

    identity = os.environ.get("APPLE_SIGNING_IDENTITY", "").strip() or "-"
    _run(["codesign", "--force", "--deep", "--sign", identity, str(staged_app)])

    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    _tar_gz_dir(staged_app, out_dir / f"OpenDive-macos-{arch}.app.tar.gz", root_name="OpenDive.app")

    dmg_stage = work_dir / "dmg_stage"
    if dmg_stage.exists():
        shutil.rmtree(dmg_stage)
    dmg_stage.mkdir(parents=True)
    shutil.copytree(staged_app, dmg_stage / "OpenDive.app", symlinks=True)
    (dmg_stage / "Applications").symlink_to("/Applications")
    dmg_out = out_dir / f"OpenDive-macos-{arch}.dmg"
    if dmg_out.exists():
        dmg_out.unlink()
    _run([
        "hdiutil", "create", "-volname", "OpenDive",
        "-srcfolder", str(dmg_stage), "-ov", "-format", "UDZO", str(dmg_out),
    ])


def _stage_tauri_resources(daemon_dir: Path) -> tuple[Path, Path]:
    stage = TAURI_SRC / "release-resources"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(daemon_dir, stage / "daemon", symlinks=True)
    shutil.copytree(EXT_DIR, stage / "browser-extension", symlinks=True)
    cfg = TAURI_SRC / "tauri.release.conf.json"
    cfg.write_text(
        json.dumps(
            {
                "bundle": {
                    "resources": {
                        "release-resources/daemon/**/*": "daemon/",
                        "release-resources/browser-extension/**/*": "browser-extension/",
                    }
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return stage, cfg


def package_windows(daemon_dir: Path, out_dir: Path, work_dir: Path) -> None:
    """Build Windows NSIS setup.exe + portable OpenDive-windows-x64.zip."""
    stage, cfg = _stage_tauri_resources(daemon_dir)
    try:
        _run(_tauri_cmd("nsis", cfg), cwd=TAURI_DIR)
        nsis_dir = TAURI_SRC / "target" / "release" / "bundle" / "nsis"
        installers = sorted(nsis_dir.glob("*-setup.exe"))
        if not installers:
            raise RuntimeError(f"No NSIS setup.exe found in {nsis_dir}")
        shutil.copy2(installers[0], out_dir / "OpenDive-windows-x64-setup.exe")

        portable = work_dir / "OpenDive-windows-x64"
        if portable.exists():
            shutil.rmtree(portable)
        portable.mkdir(parents=True)
        overlay_exe = TAURI_SRC / "target" / "release" / "opendive-overlay.exe"
        shutil.copy2(overlay_exe, portable / "OpenDive.exe")
        shutil.copytree(daemon_dir, portable / "daemon", symlinks=True)
        shutil.copytree(EXT_DIR, portable / "browser-extension", symlinks=True)
        _zip_dir(portable, out_dir / "OpenDive-windows-x64.zip", root_name="OpenDive")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        cfg.unlink(missing_ok=True)


def package_linux(daemon_dir: Path, out_dir: Path, work_dir: Path) -> None:
    """Build Linux .deb package + portable OpenDive-linux-x64.tar.gz."""
    stage, cfg = _stage_tauri_resources(daemon_dir)
    try:
        _run(_tauri_cmd("deb", cfg), cwd=TAURI_DIR)
        deb_dir = TAURI_SRC / "target" / "release" / "bundle" / "deb"
        debs = sorted(deb_dir.glob("*.deb"))
        if not debs:
            raise RuntimeError(f"No .deb package found in {deb_dir}")
        shutil.copy2(debs[0], out_dir / "OpenDive-linux-x64.deb")

        portable = work_dir / "OpenDive-linux-x64"
        if portable.exists():
            shutil.rmtree(portable)
        portable.mkdir(parents=True)
        overlay_bin = TAURI_SRC / "target" / "release" / "opendive-overlay"
        shutil.copy2(overlay_bin, portable / "opendive-overlay")
        (portable / "opendive-overlay").chmod(0o755)
        shutil.copytree(daemon_dir, portable / "daemon", symlinks=True)
        shutil.copytree(EXT_DIR, portable / "browser-extension", symlinks=True)
        _tar_gz_dir(portable, out_dir / "OpenDive-linux-x64.tar.gz", root_name="OpenDive")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        cfg.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build OpenDive standalone release artifacts.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist-release", help="Output directory for release files.")
    parser.add_argument("--daemon-only", action="store_true", help="Only build and verify the standalone daemon.")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="opendive-rel-") as tmp:
        work_dir = Path(tmp)
        daemon_dir = build_standalone_daemon(work_dir)
        verify_standalone_daemon(daemon_dir)
        if not args.daemon_only:
            if sys.platform == "darwin":
                package_macos(daemon_dir, out_dir, work_dir)
            elif sys.platform == "win32":
                package_windows(daemon_dir, out_dir, work_dir)
            elif sys.platform.startswith("linux"):
                package_linux(daemon_dir, out_dir, work_dir)
            else:
                raise RuntimeError(f"Unsupported platform: {sys.platform}")
        _zip_dir(EXT_DIR, out_dir / "OpenDive-browser-extension.zip", root_name="opendive-browser-extension")
        sums = _write_checksums(out_dir)
        print(f"[release] Built artifacts in {out_dir}:", flush=True)
        print(sums.read_text(encoding="utf-8").strip(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
