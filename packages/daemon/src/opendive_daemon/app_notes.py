"""Lightweight per-app planner notes store (``~/.config/opendive/app-notes.json``)."""

from __future__ import annotations

import json
from pathlib import Path

from opendive_daemon.user_config import user_config_dir


class AppNotesStore:
    """Stores short per-app hints injected into Tier-2 planner context."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (user_config_dir() / "app-notes.json")

    def _load(self) -> dict[str, list[str]]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(k).strip().lower(): [str(v) for v in vals if str(v).strip()]
            for k, vals in raw.items()
            if isinstance(vals, list)
        }

    def _save(self, data: dict[str, list[str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def list_all(self) -> dict[str, list[str]]:
        return self._load()

    def get_for_app(self, app_name: str) -> list[str]:
        needle = app_name.strip().lower()
        if not needle:
            return []
        data = self._load()
        hints: list[str] = []
        for key, vals in data.items():
            if key == needle or key in needle or needle in key:
                hints.extend(vals)
        return hints

    def add(self, app_name: str, note: str) -> list[str]:
        key = app_name.strip().lower()
        cleaned = note.strip()
        if not key or not cleaned:
            raise ValueError("Both app_name and note must be non-empty")
        data = self._load()
        items = data.setdefault(key, [])
        if cleaned not in items:
            items.append(cleaned)
        self._save(data)
        return list(items)

    def remove(self, app_name: str, index: int | None = None) -> bool:
        key = app_name.strip().lower()
        data = self._load()
        if key not in data:
            return False
        if index is None:
            del data[key]
        else:
            if not (0 <= index < len(data[key])):
                return False
            data[key].pop(index)
            if not data[key]:
                del data[key]
        self._save(data)
        return True


__all__ = ["AppNotesStore"]
