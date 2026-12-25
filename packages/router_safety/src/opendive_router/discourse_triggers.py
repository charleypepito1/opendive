"""State-aware EN + fr-CA Voice Discourse Trigger engine (0 ms, zero LLM)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from opendive_protocol.events import DaemonState, TriggerSource
from opendive_router.phonetic_slot import strip_self_repairs
from opendive_router.tier0_bilingual import normalize_bilingual_text

_NON_VOICE_SOURCES: frozenset[TriggerSource] = frozenset({TriggerSource.TYPED, TriggerSource.CLI})
_TRAILING_PUNCT_RE = re.compile(r"[.!?,\s]+$")
_DICTATION_START_RE = re.compile(r"^(?:dictate|type|write|ecris)\b", flags=re.IGNORECASE)

_LEAD_IN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:it['\u2019]?s|that['\u2019]?s)\s+(?:ok|okay|all\s+right|alright|fine|good)(?:\s+(?:for|with|about)\s+(?:that|this|now))?[\s,;:-]+", re.I),
    re.compile(r"^(?:never\s*mind|forget)\s+(?:about\s+)?(?:that|this)[\s,;:-]+", re.I),
    re.compile(r"^(?:oh\s+)?i\s+(?:meant|mean)(?:\s+like|\s+to\s+say)?[\s,;:-]+", re.I),
    re.compile(r"^(?:(?:hey|ok|okay|salut|allo)\s+)?opendive[\s,;:-]+", re.I),
    re.compile(r"^(?:est[-\s]ce\s+que\s+)?tu\s+(?:peux|pourrais)[\s,;:-]+", re.I),
    re.compile(r"^(?:peux|pourrais)[-\s]tu[\s,;:-]+", re.I),
    re.compile(r"^(?:s['\u2019]?\s*il\s+(?:te|vous)\s+pla[i\u00ee]t|stp|svp)[\s,;:-]+", re.I),
    re.compile(r"^(?:can|could|would|will)\s+you(?:\s+(?:please|just))?[\s,;:-]+", re.I),
    re.compile(r"^go\s+ahead\s+and[\s,;:-]+", re.I),
    re.compile(r"^like(?=\s*,\s*|\s+(?:can|could|would|will|tu\s+peux|peux[-\s]tu|est[-\s]ce))[\s,;:-]+", re.I),
    re.compile(r"^(?:hey|hi|oh|um+|uh+|uhm+|erm+|hmm+|well|so|ok|okay|alright|all\s+right|please|just|actually|yeah|yep|yup|bon|euh+|ben|salut|allo|ouais)[\s,;:-]+", re.I),
)

_EXPLICIT_WAKE_RE = re.compile(r"^((?:(?:hey|ok|okay|salut|allo)\s+)?opendive)(?:[\s,;:-]+(.*))?$", re.I)
_CONV_WAKE_RE = re.compile(
    r"^((?:(?:hey|please|ok|okay)\s+)?(?:can\s+you|could\s+you|would\s+you|"
    r"est[-\s]ce\s+que\s+tu\s+peux|tu\s+peux|peux[-\s]tu|pourrais[-\s]tu))[\s,]+(.+)$",
    re.I,
)
_WAKE_INNER_FILLER_RE = re.compile(
    r"^(?:(?:please|just|go\s+ahead\s+and|stp|s['\u2019]?\s*il\s+te\s+pla[i\u00ee]t)[\s,]+)+", re.I
)
_GLUED_OPEN_RE = re.compile(r"^(?:open|ouvre)[a-z0-9-]+\.[a-z]{2,}", re.I)

_WAKE_ACTION_VERBS: frozenset[str] = frozenset({
    "open", "click", "scroll", "go", "close", "play", "pause", "resume", "search", "type",
    "switch", "show", "mute", "unmute", "volume", "turn", "set", "focus", "launch", "visit",
    "reload", "refresh", "zoom", "copy", "paste", "undo", "find", "read", "summarize", "explain",
    "dictate", "write", "press", "select", "check", "maximize", "minimize", "navigate", "stop",
    "skip", "next", "previous", "ouvre", "ouvrir", "clique", "cliquer", "descends", "descendre",
    "monte", "monter", "remonte", "remonter", "ferme", "fermer", "cherche", "chercher",
    "recherche", "rechercher", "ecris", "ecrire", "va", "aller", "lance", "lancer", "mets",
    "mettre", "coupe", "couper", "baisse", "baisser", "augmente", "augmenter", "switche",
    "recharge", "actualise", "copie", "zoome", "dezoome", "lis", "montre", "affiche",
})

_HARD_ABORT_PHRASES: frozenset[str] = frozenset({
    "stop", "cancel", "abort", "never mind", "nevermind", "forget it", "drop it", "dismiss",
    "arrete", "arrete ca", "annule", "laisse faire", "laisse tomber", "oublie ca",
})
_SOFT_STOP_PHRASES: frozenset[str] = frozenset({
    "thank you", "thanks", "thanks a lot", "thank you so much", "that's good", "thats good",
    "all good", "you're good", "youre good", "perfect", "got it", "that's enough", "thats enough",
    "that's it", "thats it", "done", "stop there", "nice", "great", "merci", "merci beaucoup",
    "c'est bon", "cest bon", "parfait", "correct", "c'est correct", "t'es bon", "arrete la",
})
_WAIT_PHRASES: frozenset[str] = frozenset({
    "wait", "wait a second", "wait a sec", "hold on", "hang on", "pause", "one sec", "one second",
    "hold up", "wait up", "attends", "attends une seconde", "attends un peu", "minute",
    "une seconde", "une minute",
})
_REDIRECT_PREFIX_RE = re.compile(
    r"^(no\s+wait|non\s+attends|wait\s+a\s+(?:second|sec)|attends\s+une\s+seconde|"
    r"scratch\s+that|hold\s+on|hang\s+on|actually|instead|finalement|plut[o\u00f4]t|"
    r"wait|attends|no,|non,)[\s,]+(.+)$",
    re.I,
)
_TRAILING_COMMIT_RE = re.compile(
    r"[\s,;:-]+(thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thanks(?:\s+a\s+lot)?|"
    r"merci(?:\s+beaucoup)?|go\s+ahead|do\s+it|vas[-\s]y|that['\u2019]?s\s+it|"
    r"s['\u2019]?\s*il\s+(?:te|vous)\s+pla[i\u00ee]t|c['\u2019]?est\s+bon|please|now)[.!?\s]*$",
    re.I,
)
_CONFIRM_YES_PHRASES: frozenset[str] = frozenset({
    "yes", "yeah", "yep", "yup", "do it", "yes do it", "yeah do it", "yes please", "go for it",
    "confirm", "go ahead", "send it", "approve", "proceed", "allow", "sure", "ok", "okay",
    "oui", "ouais", "oui fais le", "fais le", "vas-y", "vas y", "confirme", "d'accord",
})
_CONFIRM_NO_PHRASES: frozenset[str] = frozenset({
    "no", "nope", "nah", "cancel", "don't", "dont", "dismiss", "reject", "stop", "abort",
    "no cancel", "no stop", "no don't", "no dont", "never mind", "nevermind",
    "non", "non annule", "annule", "arrete", "laisse faire", "oublie ca",
})
_ORDINAL_MAP: dict[str, int] = {
    "1": 0, "1st": 0, "1er": 0, "1ere": 0, "first": 0, "one": 0, "premier": 0, "premiere": 0, "un": 0, "une": 0,
    "2": 1, "2nd": 1, "2e": 1, "2eme": 1, "second": 1, "seconde": 1, "two": 1, "deuxieme": 1, "deux": 1,
    "3": 2, "3rd": 2, "3e": 2, "3eme": 2, "third": 2, "three": 2, "troisieme": 2, "trois": 2,
    "4": 3, "4th": 3, "4e": 3, "4eme": 3, "fourth": 3, "four": 3, "quatrieme": 3, "quatre": 3,
    "5": 4, "5th": 4, "5e": 4, "5eme": 4, "fifth": 4, "five": 4, "cinquieme": 4, "cinq": 4,
    "last": -1, "dernier": -1, "derniere": -1,
}
_ORDINAL_PICK_RE = re.compile(
    r"^(?:(?:pick|choose|select|take|prends|choisis)\s+)?(?:(?:the|that|this|le|la)\s+|l'\s*)?"
    r"(?:(?:option(?:\s+number)?|choice|choix|number|numero)\s+#?(\d+|one|two|three|four|five|un|une|deux|trois|quatre|cinq)|"
    r"#?(\d+)|(1st|2nd|3rd|4th|5th|1er|1ere|2e|2eme|3e|3eme|4e|4eme|5e|5eme|"
    r"first|second|seconde|third|fourth|fifth|last|"
    r"premiere?|deuxieme|troisieme|quatrieme|cinquieme|derniere?)(?:\s+(?:one|option|choice|choix))?)$",
    re.I,
)
_PICK_SEP = r"(?:[.,;:-]+\s+|[,;:-]\s*|\s+)"
_PICK_LEAD_IN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^(?:yes|yeah|yep|yup|sure(?:\s+thing)?|of\s+course|definitely|probably|maybe|only|"
        rf"no|nope|nah|wait|hold\s+on|hang\s+on|instead|rather|"
        rf"oui|ouais|non|d'\s*accord|parfait|finalement|plutot|attends){_PICK_SEP}",
        re.I,
    ),
    re.compile(
        rf"^(?:oh\s+)?i(?:'d|\s+would|\s+will|'ll)?\s+"
        rf"(?:said|want|like|prefer|take|pick|choose|select|do|go\s+with|mean|meant)"
        rf"(?:\s+to(?:\s+(?:pick|choose|select|open|click|do|use|try|run|take))?)?{_PICK_SEP}",
        re.I,
    ),
    re.compile(r"^(?:i\s+(?:think|guess)|that['\u2019]?s|it['\u2019]?s)(?:[,;:-]\s*|\s+)(?:(?:probably|maybe|like)[\s,]+)?", re.I),
    re.compile(rf"^(?:let['\u2019]?s|lets)\s+(?:go\s+with|do|pick|choose|try|open|take){_PICK_SEP}", re.I),
    re.compile(rf"^(?:go\s+ahead\s+with|go\s+with|make\s+it|give\s+me|how\s+about|what\s+about){_PICK_SEP}", re.I),
    re.compile(rf"^je\s+(?:veux|voudrais|prends|choisis|prefere|pense)(?:\s+(?:prendre|choisir|ouvrir|faire))?{_PICK_SEP}", re.I),
    re.compile(rf"^(?:on\s+(?:prend|fait|choisit|ouvre|va\s+avec)|vas[-\s]y\s+(?:avec|pour)|donne[-\s]moi|mets|fais|essaie){_PICK_SEP}", re.I),
    re.compile(
        rf"^(?:pick|choose|select|take|open|click(?:\s+on)?|press|tap(?:\s+on)?|hit|do|try|run|use|play|show|"
        rf"prends|choisis|selectionne|ouvre|clique(?:\s+sur)?|appuie(?:\s+sur)?|joue|lance){_PICK_SEP}",
        re.I,
    ),
)
_SPATIAL_PREFIX = r"(?:(?:no|non|not\s+that\s+one|wrong\s+one|pas\s+celui[-\s]la)[\s,]+)?"
_SPATIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("above", re.compile(rf"^{_SPATIAL_PREFIX}(?:the\s+one\s+above|one\s+above|above|a\s+bit\s+higher|higher|celui\s+d'en\s+haut|celui\s+en\s+haut|plus\s+haut)$")),
    ("below", re.compile(rf"^{_SPATIAL_PREFIX}(?:the\s+one\s+below|one\s+below|below|a\s+bit\s+lower|lower|under\s+it|celui\s+d'en\s+bas|celui\s+en\s+bas|plus\s+bas)$")),
    ("right", re.compile(rf"^{_SPATIAL_PREFIX}(?:the\s+one\s+(?:on|to)\s+the\s+right|one\s+(?:on|to)\s+the\s+right|to\s+the\s+right|more\s+right|celui\s+a\s+droite|plus\s+a\s+droite)$")),
    ("left", re.compile(rf"^{_SPATIAL_PREFIX}(?:the\s+one\s+(?:on|to)\s+the\s+left|one\s+(?:on|to)\s+the\s+left|to\s+the\s+left|more\s+left|celui\s+a\s+gauche|plus\s+a\s+gauche)$")),
    ("exclude_last", re.compile(r"^(?:(?:no|non)[\s,]+)?(?:not\s+that\s+one|wrong\s+one|pas\s+celui[-\s]la|pas\s+celle[-\s]la)$")),
)


class DiscourseIntent(StrEnum):
    """Deterministic state-aware voice discourse intents."""

    NONE = "none"
    WAKE_COMMAND = "wake_command"
    COMMIT_COMMAND = "commit_command"
    SOFT_STOP_DONE = "soft_stop_done"
    INTERRUPT_AND_LISTEN = "interrupt_and_listen"
    INTERRUPT_AND_REDIRECT = "interrupt_and_redirect"
    HARD_ABORT = "hard_abort"
    CONFIRM_YES = "confirm_yes"
    CONFIRM_NO = "confirm_no"
    PICK_OPTION = "pick_option"
    SPATIAL_CORRECTION = "spatial_correction"


@dataclass(frozen=True, slots=True)
class DiscourseMatch:
    """Result of deterministic discourse evaluation."""

    intent: DiscourseIntent
    cleaned_text: str
    option_index: int | None = None
    spatial_hint: str | None = None
    stripped_cue: str | None = None


def _collapse(text: str) -> str:
    return " ".join(text.strip().split())


def _norm_key(text: str) -> str:
    return _TRAILING_PUNCT_RE.sub("", normalize_bilingual_text(text)).strip()


def _is_dictation_prefix(text: str) -> bool:
    return _DICTATION_START_RE.match(normalize_bilingual_text(text)) is not None


def strip_conversational_lead_in(text: str) -> str:
    """Strip multi-clause EN + fr-CA conversational fillers while preserving command casing."""
    collapsed = _collapse(text)
    if not collapsed or _is_dictation_prefix(collapsed):
        return collapsed
    work = collapsed
    for _ in range(8):
        changed = False
        for pattern in _LEAD_IN_PATTERNS:
            m = pattern.match(work)
            if m is not None and (rem := work[m.end() :].strip()):
                work = rem
                changed = True
                break
        if not changed:
            break
    return work or collapsed


def _match_spatial(norm: str, raw: str) -> DiscourseMatch | None:
    for hint, pat in _SPATIAL_PATTERNS:
        if pat.match(norm) is not None:
            return DiscourseMatch(DiscourseIntent.SPATIAL_CORRECTION, raw, spatial_hint=hint, stripped_cue=raw)
    return None


def _strip_pick_wrappers(norm: str) -> str:
    work = strip_self_repairs(norm)
    for _ in range(4):
        if (cm := _TRAILING_COMMIT_RE.search(work)) is None:
            break
        head = work[: cm.start()].strip(" ,;:-.")
        if not head:
            break
        work = head
    for _ in range(8):
        stripped = strip_conversational_lead_in(work)
        if stripped != work:
            work = stripped
            continue
        changed = False
        for pattern in _PICK_LEAD_IN_PATTERNS:
            m = pattern.match(work)
            if m is not None and (rem := work[m.end() :].strip(" ,;:-")):
                work = rem
                changed = True
                break
        if not changed:
            break
    return work


def _match_ordinal_pick(norm: str, question_options: Sequence[str], raw: str) -> DiscourseMatch | None:
    candidate = _strip_pick_wrappers(norm)
    m = _ORDINAL_PICK_RE.match(candidate)
    if m is None:
        return None
    token = (m.group(1) or m.group(2) or m.group(3) or "").lower()
    idx = _ORDINAL_MAP.get(token)
    if idx is None and token.isdigit() and int(token) >= 1:
        idx = int(token) - 1
    if idx is None:
        return None
    if question_options:
        if idx == -1:
            idx = len(question_options) - 1
        elif idx < 0 or idx >= len(question_options):
            return None
        return DiscourseMatch(DiscourseIntent.PICK_OPTION, question_options[idx], option_index=idx, stripped_cue=raw)
    if idx > 8:
        return None
    return DiscourseMatch(DiscourseIntent.PICK_OPTION, raw, option_index=idx, stripped_cue=raw)


def evaluate_discourse(
    text: str,
    *,
    state: DaemonState,
    trigger_source: TriggerSource = TriggerSource.VOICE,
    has_pending_question: bool = False,
    question_options: Sequence[str] = (),
) -> DiscourseMatch:
    """Evaluate a transcript against state-aware EN + fr-CA discourse triggers."""
    collapsed = _collapse(text)
    if not collapsed:
        return DiscourseMatch(DiscourseIntent.NONE, "")
    if trigger_source in _NON_VOICE_SOURCES or state == DaemonState.DICTATING or _is_dictation_prefix(collapsed):
        return DiscourseMatch(DiscourseIntent.NONE, collapsed)

    norm = _norm_key(collapsed)

    if state == DaemonState.AWAITING_CONFIRM or has_pending_question:
        if (has_pending_question or question_options) and (pick := _match_ordinal_pick(norm, question_options, collapsed)) is not None:
            return pick
        confirm_key = " ".join(norm.replace(",", " ").split())
        if confirm_key in _CONFIRM_NO_PHRASES:
            return DiscourseMatch(DiscourseIntent.CONFIRM_NO, "", stripped_cue=collapsed)
        if state == DaemonState.AWAITING_CONFIRM and confirm_key in _CONFIRM_YES_PHRASES:
            return DiscourseMatch(DiscourseIntent.CONFIRM_YES, "", stripped_cue=collapsed)
        return DiscourseMatch(DiscourseIntent.NONE, strip_conversational_lead_in(collapsed))

    if state == DaemonState.IDLE:
        if (ew := _EXPLICIT_WAKE_RE.match(collapsed)) is not None:
            rem = _collapse(ew.group(2) or "")
            return DiscourseMatch(DiscourseIntent.WAKE_COMMAND, strip_conversational_lead_in(rem) if rem else "", stripped_cue=ew.group(1))
        if (cw := _CONV_WAKE_RE.match(collapsed)) is not None:
            body_raw = _WAKE_INNER_FILLER_RE.sub("", cw.group(2).strip()).strip()
            body_norm = normalize_bilingual_text(body_raw)
            first_word = body_norm.split(" ", 1)[0].rstrip(".,!?") if body_norm else ""
            if first_word in _WAKE_ACTION_VERBS or _GLUED_OPEN_RE.match(body_norm) is not None:
                return DiscourseMatch(DiscourseIntent.WAKE_COMMAND, strip_conversational_lead_in(body_raw), stripped_cue=cw.group(1))
        return DiscourseMatch(DiscourseIntent.NONE, collapsed)

    if state == DaemonState.ARMED:
        if norm in _HARD_ABORT_PHRASES:
            return DiscourseMatch(DiscourseIntent.HARD_ABORT, "", stripped_cue=collapsed)
        if (spatial := _match_spatial(norm, collapsed)) is not None:
            return spatial
        body = strip_conversational_lead_in(collapsed)
        if _is_dictation_prefix(body):
            return DiscourseMatch(DiscourseIntent.NONE, body)
        if (cm := _TRAILING_COMMIT_RE.search(body)) is not None and (head := body[: cm.start()].strip(" ,;:-")):
            return DiscourseMatch(DiscourseIntent.COMMIT_COMMAND, head, stripped_cue=cm.group(1).strip())
        return DiscourseMatch(DiscourseIntent.NONE, body)

    if state == DaemonState.EXECUTING:
        if norm in _HARD_ABORT_PHRASES:
            return DiscourseMatch(DiscourseIntent.HARD_ABORT, "", stripped_cue=collapsed)
        if norm in _SOFT_STOP_PHRASES:
            return DiscourseMatch(DiscourseIntent.SOFT_STOP_DONE, "", stripped_cue=collapsed)
        if norm in _WAIT_PHRASES:
            return DiscourseMatch(DiscourseIntent.INTERRUPT_AND_LISTEN, "", stripped_cue=collapsed)
        if (rm := _REDIRECT_PREFIX_RE.match(collapsed)) is not None and (cmd := strip_conversational_lead_in(rm.group(2))):
            return DiscourseMatch(DiscourseIntent.INTERRUPT_AND_REDIRECT, cmd, stripped_cue=rm.group(1).strip())
        if (spatial := _match_spatial(norm, collapsed)) is not None:
            return spatial
        return DiscourseMatch(DiscourseIntent.NONE, strip_conversational_lead_in(collapsed))

    if norm in _HARD_ABORT_PHRASES:
        return DiscourseMatch(DiscourseIntent.HARD_ABORT, "", stripped_cue=collapsed)
    return DiscourseMatch(DiscourseIntent.NONE, collapsed)


__all__ = [
    "DiscourseIntent",
    "DiscourseMatch",
    "evaluate_discourse",
    "strip_conversational_lead_in",
]
