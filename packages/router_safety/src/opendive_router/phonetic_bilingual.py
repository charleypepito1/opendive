"""Bilingual (EN + fr-CA) double-phonetic alias index, repair miner, and Whisper glossary."""

from __future__ import annotations

import hashlib
import os
import re
import tomllib
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from opendive_router.phonetic_slot import (
    double_metaphone_key,
    normalize_spoken_domain,
    strip_self_repairs,
)
from opendive_router.skill_schema import (
    POISON_PATTERN_RE,
    AliasTargetKind,
    PhoneticAlias,
    SkillProvenance,
    toml_val,
)

_FR_RULES: tuple[tuple[str, str], ...] = (
    (r"(?:ain|ein|yn|ym|in|im)(?![aeiouynm])", "1"), (r"(?:an|am|en|em)(?![aeiouynm])", "2"),
    (r"(?:on|om)(?![aeiouynm])", "3"), (r"(?:un|um)(?![aeiouynm])", "4"),
    (r"eau|au", "o"), (r"ou", "u"), (r"oi", "wa"), (r"ai|ei", "e"), (r"ch|sh", "X"),
    (r"gn", "n"), (r"ph", "f"), (r"qu", "k"), (r"gu(?=[ei])", "g"), (r"ck", "k"),
    (r"c(?=[eiy])", "s"), (r"c", "k"), (r"th", "t"), (r"z", "s"), (r"x", "ks"), (r"h", ""),
)
_LEAD_VERB_RE = re.compile(r"^(?:open|launch|go\s+to|visit|switch\s+to|focus|ouvre|lance|va\s+sur|allez\s+sur)\s+(?:le\s+|la\s+|l'|the\s+)?", re.IGNORECASE)
_REPAIR_PREFIX_RE = re.compile(r"^(?:wait\s+no|no\s+wait|i\s+mean|actually|pardon|euh\s+non|je\s+veux\s+dire|plut[oô]t|non\s+attends|oups\s+non)\s+", re.IGNORECASE)
_DOMAIN_RE = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)+$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _fold(text: str) -> str:
    return " ".join("".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower().split())


def french_phonetic_key(text: str) -> str:
    """Pure-Python French/Franglais phonetic key (diacritics, nasals, digraphs, silent finals)."""
    parts: list[str] = []
    for w in (tok for tok in re.split(r"[^a-z0-9]+", _fold(text)) if tok):
        w = w[:-1] if (len(w) > 2 and w[-1] in "sxz") else w
        for pat, rep in _FR_RULES:
            w = re.sub(pat, rep, w)
        w = re.sub(r"([a-zX1234])\1+", r"\1", w)
        w = w[:-1] if (len(w) > 2 and w[-1] == "e") else w
        w = w[:-1] if (len(w) > 2 and w[-1] in "tdp") else w
        parts.append(w.replace("1", "IN").replace("2", "AN").replace("3", "ON").replace("4", "UN").upper())
    return " ".join(p for p in parts if p)


def _strip_lead(phrase: str) -> str:
    return _LEAD_VERB_RE.sub("", phrase.strip()).strip(" .,;:!?") or phrase.strip()


def _bilingual_similarity(a: str, b: str) -> float:
    fa, fb = _fold(a), _fold(b)
    if not fa or not fb:
        return 0.0
    if fa == fb:
        return 1.0
    if "." in (nb := normalize_spoken_domain(fb)) and normalize_spoken_domain(fa) == nb:
        return 0.99
    lex = fuzz.ratio(fa, fb) / 100.0
    fr_a, fr_b = french_phonetic_key(fa), french_phonetic_key(fb)
    fr_sim = (1.0 if fr_a == fr_b else fuzz.ratio(fr_a, fr_b) / 100.0) if (fr_a and fr_b) else 0.0
    dm_a, dm_b = double_metaphone_key(fa), double_metaphone_key(fb)
    dm_sim = (1.0 if dm_a[0] == dm_b[0] else (0.94 if ({*dm_a} & {*dm_b}) - {""} else max(fuzz.ratio(x, y) for x in dm_a for y in dm_b if x and y) / 100.0)) if (dm_a[0] and dm_b[0]) else 0.0
    return max(lex, 0.55 * max(fr_sim, dm_sim) + 0.45 * lex)


@dataclass(frozen=True, slots=True)
class BilingualResolution:
    """Result of resolving a spoken EN/fr-CA phrase through BilingualAliasIndex."""
    matched: bool
    canonical_target: str | None
    target_kind: AliasTargetKind | None
    score: float
    source: str
    alias_id: str | None = None


def mine_voice_repair(
    heard_phrase: str, repair_utterance: str, known_targets: Sequence[str], *, max_edit_distance: float = 0.35
) -> PhoneticAlias | None:
    """Compile a Class A1 EN/fr-CA voice repair into a PhoneticAlias targeting known apps/bookmarks."""
    heard = _strip_lead(heard_phrase)
    repaired = _strip_lead(_REPAIR_PREFIX_RE.sub("", strip_self_repairs(repair_utterance)).strip())
    if not heard or not repaired or POISON_PATTERN_RE.search(heard) or POISON_PATTERN_RE.search(repaired):
        return None
    best_target, best_sim, rep_norm = None, 0.0, normalize_spoken_domain(repaired)
    for cand in (t.strip() for t in known_targets if t.strip() and not POISON_PATTERN_RE.search(t)):
        if _fold(cand) == _fold(repaired) or ("." in cand and normalize_spoken_domain(cand) == rep_norm):
            best_target, best_sim = cand, 1.0
            break
        if (sim := _bilingual_similarity(repaired, cand)) > best_sim:
            best_target, best_sim = cand, sim
    if best_target is None or best_sim < 0.88 or (1.0 - _bilingual_similarity(heard, best_target)) > max_edit_distance:
        return None
    slug = re.sub(r"[^a-z0-9]+", "_", _fold(best_target)).strip("_")[:24] or "target"
    digest = hashlib.sha256(f"{_fold(heard)}->{_fold(best_target)}".encode()).hexdigest()[:6]
    kind = AliasTargetKind.BOOKMARK_DOMAIN if _DOMAIN_RE.fullmatch(best_target) else AliasTargetKind.INSTALLED_APP
    return PhoneticAlias(
        alias_id=f"al_{slug}_{digest}", heard_phrase=heard, en_metaphone=double_metaphone_key(heard)[0],
        fr_phonetic=french_phonetic_key(heard).replace(" ", ""), canonical_target=best_target,
        target_kind=kind, provenance=SkillProvenance.VOICE_REPAIR,
    )


def build_compact_whisper_glossary(active_app: str, aliases: Sequence[PhoneticAlias], max_tokens: int = 24) -> str:
    """Build a strictly capped (<25 tok) foreground-app Whisper initial_prompt glossary."""
    app_clean = " ".join(active_app.strip().split())
    app_fold = _fold(app_clean)
    ordered = sorted(aliases, key=lambda a: (0 if (app_fold and app_fold in _fold(a.canonical_target)) else 1, a.alias_id))
    selected, seen = [], set()
    for term in (t for t in (app_clean, *(a.canonical_target for a in ordered)) if t and not POISON_PATTERN_RE.search(t)):
        if (key := _fold(term)) and key not in seen:
            trial = ", ".join([*selected, term])
            if max(len(trial.split()), len(_TOKEN_RE.findall(trial))) <= max_tokens:
                selected.append(term)
                seen.add(key)
    return ", ".join(selected)


_IndexEntry = tuple[str, AliasTargetKind, str | None]


class BilingualAliasIndex:
    """Sub-millisecond EN Double Metaphone + French phonetic index with atomic aliases.toml I/O."""

    def __init__(
        self, *, apps: Sequence[str] = (), bookmarks: Sequence[str] = (),
        aliases: Sequence[PhoneticAlias] = (), aliases_path: Path | str | None = None,
    ) -> None:
        self.aliases_path = Path(aliases_path) if aliases_path is not None else None
        self._targets: dict[str, tuple[str, AliasTargetKind]] = {}
        self._aliases: dict[str, PhoneticAlias] = {}
        self._by_heard: dict[str, PhoneticAlias] = {}
        self._by_en: dict[str, list[_IndexEntry]] = {}
        self._by_fr: dict[str, list[_IndexEntry]] = {}
        self._by_domain: dict[str, tuple[str, AliasTargetKind]] = {}
        for kind, items in ((AliasTargetKind.INSTALLED_APP, apps), (AliasTargetKind.BOOKMARK_DOMAIN, bookmarks)):
            for item in items:
                self.add_target(item, kind)
        for al in aliases:
            self.add_alias(al)
        if self.aliases_path and self.aliases_path.exists():
            self.load_aliases(self.aliases_path)

    @property
    def aliases(self) -> tuple[PhoneticAlias, ...]:
        return tuple(self._aliases.values())

    def _index_keys(self, phrase: str, entry: _IndexEntry) -> None:
        for dm in (k for k in double_metaphone_key(phrase) if k):
            self._by_en.setdefault(dm, []).append(entry)
        if fr := french_phonetic_key(phrase).replace(" ", ""):
            self._by_fr.setdefault(fr, []).append(entry)

    def add_target(self, canonical_target: str, target_kind: AliasTargetKind = AliasTargetKind.INSTALLED_APP) -> None:
        if not (clean := canonical_target.strip()):
            return
        self._targets[_fold(clean)] = (clean, target_kind)
        if target_kind == AliasTargetKind.BOOKMARK_DOMAIN or "." in clean:
            self._by_domain[normalize_spoken_domain(clean)] = (clean, target_kind)
        self._index_keys(clean, (clean, target_kind, None))

    def add_alias(self, alias: PhoneticAlias) -> None:
        self._aliases[alias.alias_id] = alias
        self._by_heard[_fold(alias.heard_phrase)] = alias
        entry: _IndexEntry = (alias.canonical_target, alias.target_kind, alias.alias_id)
        self._index_keys(alias.heard_phrase, entry)
        if alias.en_metaphone:
            self._by_en.setdefault(alias.en_metaphone.upper(), []).append(entry)
        if alias.fr_phonetic:
            self._by_fr.setdefault(alias.fr_phonetic.upper().replace(" ", ""), []).append(entry)

    def _pick_bucket(self, cleaned: str, hits: Sequence[_IndexEntry], floor: float, source: str) -> BilingualResolution:
        best = max(hits, key=lambda e: _bilingual_similarity(cleaned, e[0]))
        return BilingualResolution(True, best[0], best[1], round(max(floor, _bilingual_similarity(cleaned, best[0])), 4), source, best[2])

    def resolve(self, phrase: str, *, min_score: float = 0.78) -> BilingualResolution:
        """Resolve an EN/fr-CA spoken target in < 1 ms via exact, spoken-domain, and double-phonetic buckets."""
        cleaned = _strip_lead(phrase)
        if not (folded := _fold(cleaned)):
            return BilingualResolution(False, None, None, 0.0, "none")
        if (al := self._by_heard.get(folded)) is not None:
            return BilingualResolution(True, al.canonical_target, al.target_kind, 1.0, "alias_exact", al.alias_id)
        if (tgt := self._targets.get(folded)) is not None:
            return BilingualResolution(True, tgt[0], tgt[1], 1.0, "exact")
        if (dom := self._by_domain.get(normalize_spoken_domain(cleaned))) is not None:
            return BilingualResolution(True, dom[0], dom[1], 0.98, "spoken_domain")
        if (fr_key := french_phonetic_key(cleaned).replace(" ", "")) and (fr_hits := self._by_fr.get(fr_key)):
            return self._pick_bucket(cleaned, fr_hits, 0.92, "french_phonetic")
        for dm in (k for k in double_metaphone_key(cleaned) if k):
            if en_hits := self._by_en.get(dm):
                return self._pick_bucket(cleaned, en_hits, 0.90, "double_metaphone")
        best_score, best_match = 0.0, None
        for canonical, kind in self._targets.values():
            if (sim := _bilingual_similarity(cleaned, canonical)) > best_score:
                best_score, best_match = sim, (canonical, kind)
        return BilingualResolution(True, best_match[0], best_match[1], round(best_score, 4), "fuzzy") if (best_match is not None and best_score >= min_score) else BilingualResolution(False, None, None, round(best_score, 4), "none")

    def mine_voice_repair(
        self, heard_phrase: str, repair_utterance: str, known_targets: Sequence[str] | None = None, *, max_edit_distance: float = 0.35
    ) -> PhoneticAlias | None:
        targets = tuple(t[0] for t in self._targets.values()) if known_targets is None else known_targets
        if (alias := mine_voice_repair(heard_phrase, repair_utterance, targets, max_edit_distance=max_edit_distance)) is not None:
            self.add_alias(alias)
        return alias

    def save_aliases(self, path: Path | str | None = None) -> Path:
        """Atomically persist aliases to aliases.toml via sibling temp file + os.replace."""
        dest = Path(path) if path is not None else self.aliases_path
        if dest is None:
            raise ValueError("aliases_path must be set to save aliases")
        dest.parent.mkdir(parents=True, exist_ok=True)
        lines = ["schema_version = 1", *(ln for al in self._aliases.values() for ln in ("", "[[aliases]]", *(f"{k} = {toml_val(v)}" for k, v in al.model_dump().items())))]
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, dest)
        return dest

    def load_aliases(self, path: Path | str | None = None) -> list[PhoneticAlias]:
        """Load and strictly validate persisted aliases.toml entries into the live index."""
        src = Path(path) if path is not None else self.aliases_path
        if src is None or not src.exists():
            return []
        loaded = [PhoneticAlias.model_validate(x) for x in tomllib.loads(src.read_text("utf-8")).get("aliases", ())]
        for al in loaded:
            self.add_alias(al)
        return loaded
