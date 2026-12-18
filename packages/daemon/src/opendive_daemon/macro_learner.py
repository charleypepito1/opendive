"""Auto-suggested personal macro learner backed by local SQLite.

Detects workflows repeated 3+ times across identical ``(app_or_domain, intent,
action_chain)`` signatures and promotes accepted suggestions into ``macros.toml``
for ``< 5 ms`` deterministic offline Tier-0 execution.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from opendive_protocol.actions import MacroDefinition, MacrosFile
from opendive_protocol.config import load_macros
from opendive_protocol.events import RiskTier

AllowedMacroKind = Literal["open_app", "open_url", "media_control", "volume_control", "window_manage", "clipboard"]
_ALLOWED_KINDS: frozenset[str] = frozenset({
    "open_app", "open_url", "media_control", "volume_control", "window_manage", "clipboard",
})
_LEAD_IN_RE = re.compile(
    r"^(?:(?:hey|ok|okay)\s+opendive|opendive|please|can\s+you|could\s+you|would\s+you|"
    r"s\s*['\u2019]?\s*il\s+(?:te|vous)\s+pla[iî]t|svp|peux[- ]tu|pourrais[- ]tu)\s+",
    flags=re.IGNORECASE,
)
_ACCEPT_PHRASES: frozenset[str] = frozenset({
    "yes", "yeah", "yep", "save", "save it", "save shortcut", "save macro",
    "oui", "ouais", "enregistre", "enregistre le", "enregistrer",
})
_DISMISS_PHRASES: frozenset[str] = frozenset({
    "no", "nope", "dismiss", "skip", "ignore", "cancel", "non", "ignore le", "annule",
})


@dataclass(frozen=True)
class MacroSuggestion:
    """Candidate personal macro surfaced once a workflow repeats >= promote_threshold times."""

    suggestion_id: str
    trigger_phrase: str
    app_or_domain: str
    step_count: int
    action_chain: tuple[dict[str, Any], ...]
    kind: str
    target: str
    estimated_ms: int = 5


def _fold_ascii(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def normalize_intent_key(utterance: str) -> str:
    """Lowercase and strip polite lead-ins, punctuation, and redundant whitespace."""
    text = re.sub(r"\s+", " ", re.sub(r"[^\w\s'/-]", " ", (utterance or "").strip().lower().replace("\u2019", "'"))).strip(" '-/")
    prev = None
    while prev != text:
        prev = text
        text = _LEAD_IN_RE.sub("", text).strip(" '-/")
    return re.sub(r"\s+", " ", text).strip()


def _clean_short_reply(text: str) -> str:
    raw = _fold_ascii(text or "").lower().replace("-", " ").replace("'", " ").replace("\u2019", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", raw)).strip()


def is_macro_accept_utterance(text: str) -> bool:
    """Return True for EN / fr-CA voice acceptance replies (yes / save / oui / enregistre)."""
    return _clean_short_reply(text) in _ACCEPT_PHRASES


def is_macro_dismiss_utterance(text: str) -> bool:
    """Return True for EN / fr-CA voice dismissal replies (no / dismiss / non / ignore)."""
    return _clean_short_reply(text) in _DISMISS_PHRASES


def _slugify_name(phrase: str, fallback_sig: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _fold_ascii(phrase).lower()).strip("_")
    return slug[:48] if slug else f"macro_{fallback_sig[:8]}"


def _infer_target(target: str, chain: Sequence[Mapping[str, Any]], app_or_domain: str, intent: str) -> str:
    if target.strip():
        return target.strip()
    for step in chain:
        for key in ("target", "url", "app", "app_name", "command"):
            if isinstance(val := step.get(key), str) and val.strip():
                return val.strip()
    return app_or_domain.strip() or intent.strip()


def _coerce_kind(kind: str) -> AllowedMacroKind:
    cleaned = (kind or "").strip().lower()
    return cast(AllowedMacroKind, cleaned if cleaned in _ALLOWED_KINDS else "open_url")


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _serialize_macros_toml(macros_file: MacrosFile) -> str:
    lines: list[str] = [f"version = {macros_file.version}", ""]
    for macro in macros_file.macros:
        lines.extend([
            "[[macros]]",
            f"name = {_toml_str(macro.name)}",
            f"triggers = [{', '.join(_toml_str(t) for t in macro.triggers)}]",
            f"kind = {_toml_str(macro.kind)}",
            f"target = {_toml_str(macro.target)}",
        ])
        if macro.description:
            lines.append(f"description = {_toml_str(macro.description)}")
        lines.append(f"risk = {_toml_str(macro.risk.value)}")
        if macro.args_hint is not None:
            lines.append(f"args_hint = {_toml_str(macro.args_hint)}")
        lines.append("")
    return "\n".join(lines)


class MacroLearner:
    """SQLite-backed detector and TOML promoter for repeated user workflows."""

    def __init__(self, db_path: Path | str, *, promote_threshold: int = 3) -> None:
        self.db_path = Path(db_path)
        self.promote_threshold = max(1, int(promote_threshold))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS workflows ("
                "signature TEXT PRIMARY KEY, app_or_domain TEXT NOT NULL, normalized_intent TEXT NOT NULL, "
                "action_chain_json TEXT NOT NULL, repeat_count INTEGER NOT NULL DEFAULT 0, "
                "dismissed INTEGER NOT NULL DEFAULT 0, promoted INTEGER NOT NULL DEFAULT 0, "
                "last_seen_ms INTEGER NOT NULL DEFAULT 0, macro_kind TEXT NOT NULL DEFAULT 'open_url', "
                "macro_target TEXT NOT NULL DEFAULT '')"
            )

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def record_workflow(
        self, *, app_or_domain: str, utterance: str, action_chain: Sequence[Mapping[str, Any]],
        kind: str = "open_url", target: str = "",
    ) -> MacroSuggestion | None:
        """Record one completed workflow; return a MacroSuggestion once repeats reach threshold."""
        norm_app, norm_intent = (app_or_domain or "").strip().lower(), normalize_intent_key(utterance)
        if not norm_intent:
            return None
        canonical_chain = [dict(step) for step in action_chain]
        chain_json = json.dumps(canonical_chain, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        sig = hashlib.sha256(f"{norm_app}\x1f{norm_intent}\x1f{chain_json}".encode()).hexdigest()[:24]
        eff_kind = _coerce_kind(kind)
        eff_target = _infer_target(target, canonical_chain, norm_app, norm_intent)
        now_ms = int(time.time() * 1000)

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO workflows (signature, app_or_domain, normalized_intent, action_chain_json, "
                "repeat_count, dismissed, promoted, last_seen_ms, macro_kind, macro_target) "
                "VALUES (?, ?, ?, ?, 1, 0, 0, ?, ?, ?) "
                "ON CONFLICT(signature) DO UPDATE SET repeat_count = workflows.repeat_count + 1, "
                "last_seen_ms = excluded.last_seen_ms, "
                "macro_kind = CASE WHEN excluded.macro_kind != '' THEN excluded.macro_kind ELSE workflows.macro_kind END, "
                "macro_target = CASE WHEN excluded.macro_target != '' THEN excluded.macro_target ELSE workflows.macro_target END",
                (sig, norm_app, norm_intent, chain_json, now_ms, eff_kind, eff_target),
            )
            row = conn.execute(
                "SELECT repeat_count, dismissed, promoted, macro_kind, macro_target FROM workflows WHERE signature = ?",
                (sig,),
            ).fetchone()

        if row is None:
            return None
        repeat_count, dismissed, promoted, stored_kind, stored_target = row
        if dismissed or promoted or repeat_count < self.promote_threshold:
            return None
        return MacroSuggestion(
            suggestion_id=sig, trigger_phrase=norm_intent, app_or_domain=norm_app,
            step_count=max(1, len(canonical_chain)), action_chain=tuple(canonical_chain),
            kind=str(stored_kind or eff_kind), target=str(stored_target or eff_target), estimated_ms=5,
        )

    def dismiss_suggestion(self, suggestion_id: str) -> bool:
        """Permanently suppress future suggestions for ``suggestion_id``."""
        with self._connect() as conn:
            cur = conn.execute("UPDATE workflows SET dismissed = 1 WHERE signature = ?", (suggestion_id,))
            return cur.rowcount > 0

    def accept_suggestion(self, suggestion_id: str, macros_toml_path: Path | str) -> MacroDefinition | None:
        """Compile ``suggestion_id`` into a valid MacroDefinition and append it to ``macros.toml``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT app_or_domain, normalized_intent, action_chain_json, macro_kind, macro_target "
                "FROM workflows WHERE signature = ?",
                (suggestion_id,),
            ).fetchone()
        if row is None:
            return None

        app_or_domain, norm_intent, chain_json, stored_kind, stored_target = row
        chain = json.loads(chain_json) if chain_json else []
        eff_kind = _coerce_kind(str(stored_kind or "open_url"))
        eff_target = _infer_target(str(stored_target or ""), chain, str(app_or_domain or ""), str(norm_intent))
        if eff_kind == "open_url" and eff_target and "://" not in eff_target and "." in eff_target:
            eff_target = f"https://{eff_target}"

        toml_path = Path(macros_toml_path)
        existing_macros: list[MacroDefinition] = (
            list(load_macros(toml_path).macros) if toml_path.is_file() and toml_path.read_text(encoding="utf-8").strip() else []
        )
        existing_names = {m.name.strip().lower() for m in existing_macros}
        base_name = _slugify_name(str(norm_intent), suggestion_id)
        unique_name, suffix = base_name, 2
        while unique_name.lower() in existing_names:
            unique_name, suffix = f"{base_name}_{suffix}", suffix + 1

        steps = max(1, len(chain)) if isinstance(chain, list) else 1
        new_macro = MacroDefinition(
            name=unique_name, triggers=[str(norm_intent)], kind=eff_kind, target=eff_target,
            description=f"Auto-learned macro for {app_or_domain or norm_intent} ({steps} step{'s' if steps != 1 else ''})",
            risk=RiskTier.GREEN,
        )
        updated = MacrosFile(version=1, macros=[*existing_macros, new_macro])
        toml_path.parent.mkdir(parents=True, exist_ok=True)
        toml_path.write_text(_serialize_macros_toml(updated), encoding="utf-8")

        with self._connect() as conn:
            conn.execute("UPDATE workflows SET promoted = 1 WHERE signature = ?", (suggestion_id,))
        return new_macro


__all__ = [
    "MacroLearner", "MacroSuggestion", "is_macro_accept_utterance", "is_macro_dismiss_utterance", "normalize_intent_key",
]
