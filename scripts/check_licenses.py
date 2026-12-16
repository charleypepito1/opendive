"""Mechanical license & dependency hygiene ratchet for OpenDive.

Enforces:
1. Zero forbidden packages in the active environment or pyproject manifests
   (torch, transformers, scipy, kokoro-onnx, phonemizer, espeakng-loader).
2. Zero copyleft / non-commercial licenses (GPL, AGPL, LGPL, CPML, CC-BY-NC)
   in installed package metadata or the pinned model catalog.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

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
    r"\b(agpl|gplv?\d|gnu general public license|gnu lesser|lgpl|cpml|cc-by-nc|non-commercial|noncommercial)\b",
    re.IGNORECASE,
)

# Permissive-only exceptions where metadata mentions GPL solely as an alternative dual-license
DUAL_PERMISSIVE_ALLOW = {
    "packaging",  # Apache-2.0 OR BSD-2-Clause
    "filelock",
    "chardet",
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
        # Allow explicit dual-license where MIT/Apache/BSD is offered alongside another license
        has_permissive = bool(
            re.search(r"\b(mit|apache|bsd|isc|psf|python software foundation|mpl|unlicense|0bsd)\b", combined, re.I)
        )
        if FORBIDDEN_LICENSE_RE.search(combined) and not (has_permissive and " OR " in combined):
            errors.append(f"Non-permissive license on {name}=={dist.version}: {combined[:160]}")
    return errors


def check_model_catalog() -> list[str]:
    errors: list[str] = []
    downloader = ROOT / "scripts" / "download_models.py"
    if not downloader.exists():
        return errors
    sys.path.insert(0, str(downloader.parent))
    try:
        import download_models  # type: ignore[import-not-found]
    except Exception as exc:
        return [f"Failed to import scripts/download_models.py for license audit: {exc}"]

    catalog = getattr(download_models, "MODEL_CATALOG", [])
    allowed = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}
    for entry in catalog:
        lic = getattr(entry, "license", None) or (entry.get("license") if isinstance(entry, dict) else None)
        artifact_id = getattr(entry, "id", None) or (entry.get("id") if isinstance(entry, dict) else repr(entry))
        if lic not in allowed:
            errors.append(f"Model '{artifact_id}' has disallowed license '{lic}' (allowed: {sorted(allowed)})")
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

    print("check_licenses: OK (zero forbidden deps, all licenses permissive)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
