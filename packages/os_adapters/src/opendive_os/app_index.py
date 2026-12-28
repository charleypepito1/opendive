"""Fuzzy application & alias index backed by rapidfuzz."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

from opendive_os.base import AppEntry

_WHITESPACE_RE = re.compile(r"\s+")
_COMMON_SUFFIXES: tuple[str, ...] = (" browser", " app", " desktop")
_MIN_FUZZY_QUERY_LEN = 3
_SUFFIX_EXACT_SCORE = 98.0


def normalize_app_term(text: str) -> str:
    """Lowercase, collapse whitespace, and strip a trailing ``.app`` suffix."""
    cleaned = _WHITESPACE_RE.sub(" ", text.strip()).lower()
    if cleaned.endswith(".app") and len(cleaned) > 4:
        cleaned = cleaned[:-4].strip()
    return cleaned


def _strip_common_suffixes(norm_term: str) -> str:
    """Strip common trailing qualifiers like ``' browser'`` when a stem remains."""
    for suffix in _COMMON_SUFFIXES:
        if norm_term.endswith(suffix):
            stem = norm_term[: -len(suffix)].strip()
            if stem:
                return stem
    return norm_term


@dataclass(frozen=True, slots=True)
class AppMatch:
    """Matched installed application entry with similarity score and matched term."""

    entry: AppEntry
    score: float
    matched_term: str


@dataclass(frozen=True, slots=True)
class _IndexedTerm:
    normalized: str
    stripped: str
    display_term: str
    entry: AppEntry
    entry_order: int
    is_primary_name: bool


class AppIndex:
    """Fast exact + fuzzy application matcher with ASR keyterm export."""

    def __init__(self, entries: Sequence[AppEntry] = ()) -> None:
        self._entries: tuple[AppEntry, ...] = ()
        self._terms: list[_IndexedTerm] = []
        self._exact_lookup: dict[str, tuple[AppEntry, str]] = {}
        self._stripped_lookup: dict[str, tuple[AppEntry, str]] = {}
        self.refresh(entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[AppEntry, ...]:
        """Return the currently indexed application entries."""
        return self._entries

    def refresh(self, entries: Sequence[AppEntry]) -> None:
        """Replace indexed entries and rebuild exact & fuzzy lookup tables."""
        self._entries = tuple(entries)
        self._terms = []
        self._exact_lookup = {}
        self._stripped_lookup = {}

        # Index primary names first so exact primary matches win over alias collisions.
        for order, entry in enumerate(self._entries):
            self._register_term(entry.name, entry, order, is_primary_name=True)

        for order, entry in enumerate(self._entries):
            for alias in entry.aliases:
                self._register_term(alias, entry, order, is_primary_name=False)

    def _register_term(
        self,
        raw_term: str,
        entry: AppEntry,
        entry_order: int,
        *,
        is_primary_name: bool,
    ) -> None:
        norm = normalize_app_term(raw_term)
        if not norm:
            return
        stripped = _strip_common_suffixes(norm)
        display_term = raw_term.strip()

        self._exact_lookup.setdefault(norm, (entry, display_term))
        self._stripped_lookup.setdefault(stripped, (entry, display_term))
        self._terms.append(
            _IndexedTerm(
                normalized=norm,
                stripped=stripped,
                display_term=display_term,
                entry=entry,
                entry_order=entry_order,
                is_primary_name=is_primary_name,
            )
        )

    def match(self, query: str, min_score: float = 88.0) -> AppMatch | None:
        """Return the highest-scoring application matching ``query`` above ``min_score``."""
        norm_query = normalize_app_term(query)
        if not norm_query:
            return None

        # 1. Exact case-insensitive match on canonical name or alias -> 100.0.
        exact_hit = self._exact_lookup.get(norm_query)
        if exact_hit is not None:
            if min_score <= 100.0:
                return AppMatch(entry=exact_hit[0], score=100.0, matched_term=exact_hit[1])
            return None

        # 2. Exact match after stripping common suffixes like " browser" or " app".
        stripped_query = _strip_common_suffixes(norm_query)
        stripped_hit = self._stripped_lookup.get(stripped_query)
        if stripped_hit is not None and min_score <= _SUFFIX_EXACT_SCORE:
            return AppMatch(
                entry=stripped_hit[0],
                score=_SUFFIX_EXACT_SCORE,
                matched_term=stripped_hit[1],
            )

        # Avoid noisy partial-substring fuzzy matches on 1-2 char queries.
        if len(norm_query) < _MIN_FUZZY_QUERY_LEN:
            return None

        query_variants = [norm_query]
        if stripped_query != norm_query and len(stripped_query) >= _MIN_FUZZY_QUERY_LEN:
            query_variants.append(stripped_query)

        best_score = -1.0
        best_tiebreak: tuple[int, int, int] = (10**9, 1, 10**9)
        best_match: AppMatch | None = None

        for term in self._terms:
            candidate_variants = (
                (term.normalized, term.stripped)
                if term.stripped != term.normalized
                else (term.normalized,)
            )
            for q_variant in query_variants:
                q_tokens = set(q_variant.split())
                for c_variant in candidate_variants:
                    score = float(fuzz.WRatio(q_variant, c_variant, score_cutoff=min_score))
                    if score < min_score:
                        continue
                    # Reject partial-ratio false positives (e.g. "Chrome"->"Home", "Google Maps"->"Maps", "mac"->"Time Machine").
                    base_ratio = float(fuzz.ratio(q_variant, c_variant))
                    c_tokens = set(c_variant.split())
                    if base_ratio < 78.0 and not (q_tokens == c_tokens or (len(q_tokens) == 1 and q_variant == c_variant)):
                        continue
                    if len(c_variant) <= 5 and len(q_variant) > len(c_variant) and q_variant[0] != c_variant[0] and c_variant not in q_tokens:
                        continue
                    tiebreak = (
                        abs(len(c_variant) - len(q_variant)),
                        0 if term.is_primary_name else 1,
                        term.entry_order,
                    )
                    if score > best_score or (score == best_score and tiebreak < best_tiebreak):
                        best_score = score
                        best_tiebreak = tiebreak
                        best_match = AppMatch(
                            entry=term.entry,
                            score=round(score, 2),
                            matched_term=term.display_term,
                        )

        return best_match

    def names(self) -> list[str]:
        """Return deduplicated app names and aliases for ASR keyterm biasing."""
        seen: set[str] = set()
        result: list[str] = []
        for entry in self._entries:
            for candidate in (entry.name, *entry.aliases):
                cleaned = candidate.strip()
                key = cleaned.lower()
                if cleaned and key not in seen:
                    seen.add(key)
                    result.append(cleaned)
        return result
