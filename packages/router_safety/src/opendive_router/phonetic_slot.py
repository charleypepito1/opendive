"""Slot-scoped bilingual (EN + fr-CA) phonetic matching and spoken self-repair engine."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

ALLOWED_PHONETIC_SLOTS: frozenset[str] = frozenset({"target_domain", "target_app", "target_tab"})

_DICTATION_PREFIX_RE = re.compile(r"^\s*(?:dictate|type|write|écris|ecris|dicte|tape)\b", re.IGNORECASE)
_REPAIR_MARKER_RE = re.compile(
    r"(?:^|[\s,;:\-\u2014]+)(?:wait\s+no|no\s+wait|i\s+mean|actually|pardon|"
    r"euh\s+non|je\s+veux\s+dire|plut[oô]t|non\s+attends|oups\s+non)(?:[\s,;:\-\u2014]+)",
    re.IGNORECASE,
)
_LEAD_VERB_RE = re.compile(
    r"^((?:open|launch|go\s+to|visit|switch\s+to|focus|click(?:\s+on)?|close|"
    r"scroll|search|play|pause|mute|unmute|set|show|keep|ouvre|lance|va\s+sur|"
    r"clique(?:\s+sur)?|ferme|cherche)\s+)",
    re.IGNORECASE,
)
_TLD_PAT = r"(?:com|org|net|io|ai|dev|app|tv|gg|co|ca|fr|me|xyz|edu|gov)"
_SPOKEN_SEP_RE = re.compile(rf"\b(?:dot|point)\s+({_TLD_PAT})\b", re.IGNORECASE)
_X_SPOKEN_HOST_RE = re.compile(r"^(?:ex|eggs?|ix|ixe|eks)\.(com)$", re.IGNORECASE)
SPOKEN_DOMAIN_CMD_RE = re.compile(
    rf"^(?:open|go\s+to|launch|visit|ouvre|va\s+sur)\s+(?:the\s+)?([a-z0-9][a-z0-9\s\-]{{0,40}}?\s+(?:dot|point)\s+{_TLD_PAT})$",
    re.IGNORECASE,
)
_TITLE_SPLIT_RE = re.compile(r"\s+(?:[-\u2013\u2014|\u00b7\u2022])\s+")
_SCHEME_WWW_RE = re.compile(r"^https?://(?:www\.)?", re.IGNORECASE)
_FR_RULES: tuple[tuple[str, str], ...] = (
    (r"ph", "f"), (r"qu", "k"), (r"gu(?=[ei])", "g"), (r"ck", "k"), (r"c(?=[eiy])", "s"),
    (r"c", "k"), (r"ch|sh", "S"), (r"eau|au", "o"), (r"ou", "u"), (r"ai|ei", "e"),
    (r"oi", "wa"), (r"gn", "n"), (r"th", "t"), (r"z", "s"), (r"x", "ks"), (r"h", ""),
)


@dataclass(frozen=True, slots=True)
class SlotMatchResult:
    """Outcome of a slot-scoped phonetic resolution attempt."""

    matched: bool
    resolved: str | None
    similarity: float
    margin: float
    ambiguous: bool
    candidates: tuple[str, ...] = ()


def _ascii_fold(text: str) -> str:
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    return " ".join(folded.lower().strip().split())


def strip_self_repairs(text: str) -> str:
    """Strip EN + fr-CA spoken self-repairs around explicit edit markers (never inside dictation)."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or _DICTATION_PREFIX_RE.match(cleaned) is not None:
        return text
    matches = list(_REPAIR_MARKER_RE.finditer(cleaned))
    if not matches:
        return cleaned
    last = matches[-1]
    right = cleaned[last.end() :].strip(" ,;:-\u2014")
    if not right:
        return cleaned
    left = cleaned[: last.start()].strip(" ,;:-\u2014")
    if left and _LEAD_VERB_RE.match(right) is None and (vm := _LEAD_VERB_RE.match(left)) is not None:
        return f"{vm.group(1).strip()} {right}"
    return right


def normalize_spoken_domain(raw: str) -> str:
    """Normalize spoken/transcribed domain strings (e.g., ``eggs.com`` / ``ixe point com`` -> ``x.com``)."""
    folded = _SCHEME_WWW_RE.sub("", _ascii_fold(raw)).split("/", 1)[0].strip()
    folded = re.sub(r"\s*\.\s*", ".", _SPOKEN_SEP_RE.sub(r".\1", folded))
    if "." in folded:
        stem, tld = folded.rsplit(".", 1)
        folded = f"{re.sub(r'[^a-z0-9-]+', '', stem)}.{tld}"
    return _X_SPOKEN_HOST_RE.sub(r"x.\1", folded)


def double_metaphone_key(word: str) -> tuple[str, str]:
    """Compact pure-Python Double Metaphone returning ``(primary, secondary)`` codes."""
    s = re.sub(r"[^A-Z]", "", _ascii_fold(word).upper())
    if not s:
        return ("", "")
    n, i, pri, sec = len(s), 0, [], []

    def add(p: str, alt: str | None = None) -> None:
        if p and (not pri or pri[-1] != p):
            pri.append(p)
        if (a := p if alt is None else alt) and (not sec or sec[-1] != a):
            sec.append(a)

    if s[:2] in {"GN", "KN", "PN", "WR", "PS"}:
        i = 1
    elif s[0] == "X":
        add("S", "KS")
        i = 1
    elif s[0] in "AEIOUY":
        add("A")
        i = 1

    while i < n and (len(pri) < 6 or len(sec) < 6):
        ch, nxt, pair, tri = s[i], (s[i + 1] if i + 1 < n else ""), s[i : i + 2], s[i : i + 3]
        if ch in "AEIOUY":
            i += 1
        elif ch == "C":
            if tri == "SCH" or pair == "CH":
                add("K", "X") if (i > 0 and pair == "CH") else add("X", "K")
                i += 2
            elif pair == "CK":
                add("K"); i += 2  # noqa: E702
            else:
                add("S" if nxt in "EIY" else "K"); i += 2 if nxt == "C" else 1  # noqa: E702
        elif ch == "D":
            dg = pair == "DG" and i + 2 < n and s[i + 2] in "EIY"
            add("J" if dg else "T"); i += 2 if (dg or nxt == "D") else 1  # noqa: E702
        elif ch == "G":
            if nxt in "HN":
                add("K") if (nxt == "H" and i == 0) else (add("N", "KN") if nxt == "N" else None)
                i += 2
            else:
                add("K", "J") if nxt in "EIY" else add("K"); i += 2 if nxt == "G" else 1  # noqa: E702
        elif ch == "H":
            if nxt in "AEIOUY" and (i == 0 or s[i - 1] not in "AEIOUY"):
                add("H")
            i += 1
        elif ch == "S":
            if tri in {"SIO", "SIA", "SCH"}:
                add("SK", "X") if tri == "SCH" else add("X", "S"); i += 3  # noqa: E702
            elif pair == "SH":
                add("X"); i += 2  # noqa: E702
            else:
                add("S"); i += 2 if nxt == "S" else 1  # noqa: E702
        elif ch == "T":
            if tri in {"TIO", "TIA"}:
                add("X"); i += 3  # noqa: E702
            elif pair == "TH":
                add("0", "T"); i += 2  # noqa: E702
            else:
                add("T"); i += 2 if nxt == "T" else 1  # noqa: E702
        elif ch == "W":
            if nxt in "AEIOUY":
                add("A", "F")
            i += 1
        elif ch == "P":
            add("F" if nxt == "H" else "P"); i += 2 if nxt in "HP" else 1  # noqa: E702
        else:
            code = {"B": "P", "F": "F", "V": "F", "J": "J", "K": "K", "Q": "K", "X": "KS", "Z": "S"}.get(ch, ch)
            add(code, "H" if ch == "J" else None)
            i += 2 if nxt == ch else 1
    return ("".join(pri)[:6], "".join(sec)[:6])


def _french_word_key(token: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", token)
    for pat, rep in _FR_RULES:
        w = re.sub(pat, rep, w)
    w = re.sub(r"([a-zS])\1+", r"\1", w)
    return w[:-1] if (len(w) > 2 and w[-1] in "estxd") else w


def french_phonetic_key(word: str) -> str:
    """Lightweight French/Franglais phonetic key with spoken domain normalization."""
    norm_dom = normalize_spoken_domain(word)
    if norm_dom == "x.com":
        return "x.com"
    if "." in norm_dom and re.fullmatch(rf"[a-z0-9-]+\.{_TLD_PAT}", norm_dom):
        stem, tld = norm_dom.rsplit(".", 1)
        return f"{_french_word_key(stem)}.{tld}"
    return " ".join(p for tok in re.split(r"[^a-z0-9]+", _ascii_fold(word)) if (p := _french_word_key(tok)))


def _pair_similarity(raw_fold: str, cand_fold: str) -> float:
    lex = fuzz.ratio(raw_fold, cand_fold) / 100.0
    fr_r, fr_c = french_phonetic_key(raw_fold), french_phonetic_key(cand_fold)
    fr_sim = (1.0 if fr_r == fr_c else fuzz.ratio(fr_r, fr_c) / 100.0) if (fr_r and fr_c) else 0.0
    dm_r, dm_c = double_metaphone_key(raw_fold), double_metaphone_key(cand_fold)
    if dm_r[0] and dm_c[0]:
        dm_sim = 1.0 if dm_r[0] == dm_c[0] else (0.94 if ({*dm_r} & {*dm_c}) - {""} else max(fuzz.ratio(a, b) for a in dm_r for b in dm_c if a and b) / 100.0)
    else:
        dm_sim = 0.0
    if dm_sim >= 0.94 or fr_sim >= 0.96:
        return min(0.99, max(lex, 0.60 * max(dm_sim, fr_sim) + 0.40 * lex))
    return min(0.95, 0.50 * lex + 0.25 * dm_sim + 0.25 * fr_sim)


def _score_candidate(slot_kind: str, raw_value: str, cand: str) -> float:
    if slot_kind == "target_domain":
        raw_dom, cand_dom = normalize_spoken_domain(raw_value), normalize_spoken_domain(cand)
        if not raw_dom or not cand_dom:
            return 0.0
        if raw_dom == cand_dom:
            return 0.97
        r_stem, r_tld = raw_dom.rsplit(".", 1) if "." in raw_dom else (raw_dom, "")
        c_stem, c_tld = cand_dom.rsplit(".", 1) if "." in cand_dom else (cand_dom, "")
        score = _pair_similarity(r_stem, c_stem)
        return max(0.0, score - 0.15) if (r_tld and c_tld and r_tld != c_tld) else score
    raw_fold, cand_fold = _ascii_fold(raw_value), _ascii_fold(cand)
    best = _pair_similarity(raw_fold, cand_fold)
    if slot_kind == "target_tab" and (stem := _ascii_fold(_TITLE_SPLIT_RE.split(cand)[0])) and stem != cand_fold:
        best = max(best, _pair_similarity(raw_fold, stem))
    return best


def resolve_phonetic_slot(
    slot_kind: str, raw_value: str, candidates: Sequence[str], *, min_similarity: float = 0.84, min_margin: float = 0.12
) -> SlotMatchResult:
    """Resolve a spoken slot strictly within ``target_domain``/``target_app``/``target_tab``."""
    if slot_kind not in ALLOWED_PHONETIC_SLOTS or not (raw_fold := _ascii_fold(raw_value)) or not candidates:
        return SlotMatchResult(False, None, 0.0, 0.0, False, ())
    unique: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        if (s := str(c).strip()) and (key := _ascii_fold(s)) not in seen:
            seen.add(key)
            unique.append(s)
    if not unique:
        return SlotMatchResult(False, None, 0.0, 0.0, False, ())

    raw_verb = _SCHEME_WWW_RE.sub("", raw_fold).split("/", 1)[0] if slot_kind == "target_domain" else raw_fold
    for cand in unique:
        cf = _ascii_fold(cand)
        if raw_verb == (_SCHEME_WWW_RE.sub("", cf).split("/", 1)[0] if slot_kind == "target_domain" else cf):
            return SlotMatchResult(True, cand, 1.0, 1.0, False, (cand,))

    scored = sorted(((c, _score_candidate(slot_kind, raw_value, c)) for c in unique), key=lambda kv: kv[1], reverse=True)
    best_cand, best_score = scored[0]
    runner_up = scored[1][1] if len(scored) > 1 else 0.0
    margin = round(best_score - runner_up, 4)
    if best_score < min_similarity:
        return SlotMatchResult(False, None, round(best_score, 4), margin, False, ())
    if len(scored) > 1 and (best_score - runner_up) < min_margin:
        close = tuple(c for c, s in scored[:3] if (best_score - s) < (min_margin + 0.05))
        return SlotMatchResult(False, None, round(best_score, 4), margin, True, close)
    return SlotMatchResult(True, best_cand, round(best_score, 4), margin, False, (best_cand,))


__all__ = [
    "ALLOWED_PHONETIC_SLOTS", "SPOKEN_DOMAIN_CMD_RE", "SlotMatchResult",
    "double_metaphone_key", "french_phonetic_key", "normalize_spoken_domain",
    "resolve_phonetic_slot", "strip_self_repairs",
]
