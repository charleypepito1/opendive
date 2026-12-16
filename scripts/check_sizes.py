"""Mechanical file-size ratchet for OpenDive (warn > 450 lines, fail > 700 lines)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WARN_LINES = 450
FAIL_LINES = 700

SCAN_DIRS = ("packages", "apps", "scripts", "tests")
SOURCE_EXTS = {".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".css"}
SKIP_PARTS = {".venv", "__pycache__", "node_modules", "target", "dist"}


def iter_source_files() -> list[Path]:
    files: list[Path] = []
    for rel in SCAN_DIRS:
        base = ROOT / rel
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in SKIP_PARTS for part in path.parts):
                continue
            if path.suffix in SOURCE_EXTS:
                files.append(path)
    return files


def main() -> int:
    warnings: list[tuple[Path, int]] = []
    failures: list[tuple[Path, int]] = []

    for path in iter_source_files():
        line_count = sum(1 for _ in path.open("r", encoding="utf-8"))
        if line_count > FAIL_LINES:
            failures.append((path, line_count))
        elif line_count > WARN_LINES:
            warnings.append((path, line_count))

    for path, count in warnings:
        print(f"WARN  {path.relative_to(ROOT)}: {count} lines (> {WARN_LINES})")
    for path, count in failures:
        print(f"FAIL  {path.relative_to(ROOT)}: {count} lines (> {FAIL_LINES})", file=sys.stderr)

    if failures:
        print(f"check_sizes: FAILED ({len(failures)} file(s) over {FAIL_LINES} lines)", file=sys.stderr)
        return 1

    print(f"check_sizes: OK ({len(iter_source_files())} files checked, {len(warnings)} warnings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
