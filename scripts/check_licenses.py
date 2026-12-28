"""Mechanical license, SPDX, SHA-256 & dependency hygiene ratchet for OpenDive.

Enforces:
1. Zero forbidden packages in the active environment or pyproject manifests
   (torch, transformers, scipy, kokoro-onnx, phonemizer, espeakng-loader).
2. Zero copyleft / non-commercial / CC-BY-4.0 licenses (CC-BY-4.0, CC-BY-NC, GPL,
   AGPL, LGPL, CPML) in installed package metadata or model catalogs.
3. Strict SPDX allowlist (Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause), blocked
   weight-family bans (parakeet-tdt, kyutai, funasr, non-EN Moonshine), and valid
   64-hex SHA-256 digests across BOTH scripts/download_models.py and
   packages/daemon/src/opendive_daemon/model_catalog.py.
"""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import re
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

ALLOWED_MODEL_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"})
BLOCKED_WEIGHT_FAMILIES: tuple[str, ...] = ("parakeet-tdt", "parakeet", "kyutai", "funasr")

FORBIDDEN_PACKAGES = {
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "scipy",
    "kokoro-onnx",
    "phonemizer",
    "espeakng-loader",
}

FORBIDDEN_LICENSE_RE = re.compile(
    r"\b(agpl|gpl(?:v|-|\s)?\d|gnu\s+(?:affero\s+|lesser\s+)?general\s+public|gnu\s+lesser|lgpl|cpml|cc-by-4\.0|cc-by-nc|non-commercial|noncommercial)\b",
    re.IGNORECASE,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NON_EN_MOONSHINE_RE = re.compile(
    r"(?:moonshine[^/\s]*|streaming)-(?!en\b)(?:fr|es|de|ar|zh|ja|ko|vi|uk|hi|ru|pt|it)(?:-[a-z]{2})?\b"
    r"|moonshine.*(?:french|non[-_]?en)",
    re.IGNORECASE,
)

# Permissive-only exceptions where metadata mentions GPL solely as an alternative dual-license
DUAL_PERMISSIVE_ALLOW = {
    "packaging",  # Apache-2.0 OR BSD-2-Clause
    "filelock",
}


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def check_pyproject_manifests() -> list[str]:
    errors: list[str] = []
    for path in sorted(ROOT.rglob("pyproject.toml")):
        if ".venv" in path.parts:
            continue
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        deps: list[str] = []
        proj = data.get("project", {})
        deps.extend(proj.get("dependencies", []))
        for group_deps in proj.get("optional-dependencies", {}).values():
            deps.extend(group_deps)
        for group_deps in data.get("dependency-groups", {}).values():
            for item in group_deps:
                if isinstance(item, str):
                    deps.append(item)
        for raw in deps:
            pkg = _norm_pkg(re.split(r"[<>=!~;\[\s]", raw, maxsplit=1)[0])
            if pkg in FORBIDDEN_PACKAGES:
                errors.append(f"Forbidden dependency '{pkg}' declared in {path.relative_to(ROOT)}")
    return errors


def check_installed_distributions() -> list[str]:
    errors: list[str] = []
    for dist in importlib_metadata.distributions():
        name = _norm_pkg(dist.metadata.get("Name", ""))
        if not name:
            continue
        if name in FORBIDDEN_PACKAGES:
            errors.append(f"Forbidden package installed in environment: {name}=={dist.version}")
            continue
        if name in DUAL_PERMISSIVE_ALLOW:
            continue

        license_fields = [
            dist.metadata.get("License-Expression", "") or "",
            dist.metadata.get("License", "") or "",
        ]
        classifiers = [
            c for c in (dist.metadata.get_all("Classifier") or []) if c.startswith("License ::")
        ]
        combined = " | ".join([*license_fields, *classifiers])
        has_permissive = bool(
            re.search(r"\b(mit|apache|bsd|isc|psf|python software foundation|mpl|unlicense|0bsd)\b", combined, re.I)
        )
        if FORBIDDEN_LICENSE_RE.search(combined) and not (has_permissive and " OR " in combined):
            errors.append(f"Non-permissive license on {name}=={dist.version}: {combined[:160]}")
    return errors


def _field(entry: Any, key: str) -> str:
    val = getattr(entry, key, None)
    if val is None and isinstance(entry, dict):
        val = entry.get(key)
    return str(val or "")


def audit_model_catalog_entries(entries: Iterable[Any], *, source_label: str = "MODEL_CATALOG") -> list[str]:
    """Audit catalog entries for strict SPDX allowlist, blocked weight families, and valid SHA-256."""
    errors: list[str] = []
    items = list(entries)
    if not items:
        return [f"{source_label}: catalog is empty"]
    for entry in items:
        artifact_id = _field(entry, "id") or repr(entry)
        lic = _field(entry, "license").strip()
        sha = _field(entry, "sha256").strip().lower()
        relpath = _field(entry, "relpath")
        url = _field(entry, "url")
        ident = f"{artifact_id} {relpath} {url}".lower()

        if FORBIDDEN_LICENSE_RE.search(lic) or lic not in ALLOWED_MODEL_LICENSES:
            errors.append(
                f"{source_label}: model '{artifact_id}' has disallowed license '{lic}' "
                f"(allowed SPDX: {sorted(ALLOWED_MODEL_LICENSES)})"
            )
        for family in BLOCKED_WEIGHT_FAMILIES:
            if family in ident:
                errors.append(f"{source_label}: model '{artifact_id}' matches blocked weight family '{family}'")
                break
        if "moonshine" in ident and _NON_EN_MOONSHINE_RE.search(ident):
            errors.append(
                f"{source_label}: model '{artifact_id}' matches legacy non-EN Moonshine weight (blocked)"
            )
        if not _SHA256_RE.match(sha):
            errors.append(f"{source_label}: model '{artifact_id}' missing or invalid SHA-256 digest ({sha!r})")
    return errors


def check_model_catalog() -> list[str]:
    """Audit both scripts/download_models.py and packages/daemon/src/opendive_daemon/model_catalog.py."""
    errors: list[str] = []
    downloader = ROOT / "scripts" / "download_models.py"
    daemon_src = ROOT / "packages" / "daemon" / "src"
    if str(daemon_src) not in sys.path:
        sys.path.insert(0, str(daemon_src))

    try:
        mc_mod = importlib.import_module("opendive_daemon.model_catalog")
        if not callable(getattr(mc_mod, "validate_model_license_and_checksum", None)):
            errors.append("opendive_daemon.model_catalog missing validate_model_license_and_checksum gate")
        errors.extend(
            audit_model_catalog_entries(
                getattr(mc_mod, "MODEL_CATALOG", ()),
                source_label="packages/daemon/src/opendive_daemon/model_catalog.py",
            )
        )
    except Exception as exc:
        errors.append(f"Failed to import opendive_daemon.model_catalog for license audit: {exc}")

    if downloader.exists():
        if str(downloader.parent) not in sys.path:
            sys.path.insert(0, str(downloader.parent))
        try:
            dm_mod = importlib.import_module("download_models")
            if not callable(getattr(dm_mod, "validate_model_license_and_checksum", None)):
                errors.append("scripts/download_models.py missing validate_model_license_and_checksum gate")
            errors.extend(
                audit_model_catalog_entries(
                    getattr(dm_mod, "MODEL_CATALOG", ()),
                    source_label="scripts/download_models.py",
                )
            )
        except Exception as exc:
            errors.append(f"Failed to import scripts/download_models.py for license audit: {exc}")
    return errors


def main() -> int:
    errors: list[str] = []
    errors.extend(check_pyproject_manifests())
    errors.extend(check_installed_distributions())
    errors.extend(check_model_catalog())

    if errors:
        for err in errors:
            print(f"FAIL  {err}", file=sys.stderr)
        print(f"check_licenses: FAILED ({len(errors)} issue(s))", file=sys.stderr)
        return 1

    print("check_licenses: OK (zero forbidden deps, all licenses permissive, SHA-256 pinned)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
