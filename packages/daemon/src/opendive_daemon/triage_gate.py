"""Deterministic Class A vs Class B triage gate and CaMeL write-path taint quarantine."""

from __future__ import annotations

import re
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

from opendive_router.structured_router import scrub_secrets

DIAGNOSTIC_BANNER_THRESHOLD: int = 3
MAX_VOICE_REPAIR_WINDOW_S: float = 10.0
MAX_CONFOUNDED_REPAIR_WINDOW_S: float = 12.0
MAX_PHONETIC_REPAIR_DISTANCE: float = 0.35

CLASS_B_REASON_CODES: frozenset[str] = frozenset({
    "NO_PERMISSION", "UIPI_ELEVATION_DENIED", "TCC_ACCESSIBILITY_MISSING",
    "OUT_OF_CONTENT_BOUNDS", "DPI_SCALE_MISMATCH", "EPOCH_STALE",
    "IPC_BRIDGE_DISCONNECTED", "NETWORK_TIMEOUT", "MODEL_SERVER_ERROR",
})
_CLASS_B_ALIASES: Mapping[str, str] = {"UIPI_NO_PERMISSION": "UIPI_ELEVATION_DENIED"}
_CONFOUNDED_REASON_CODES: frozenset[str] = frozenset({"HELD_BY_USER", "DOUBLE_ESC", "2X_ESC", "USER_ABORTED"})
_CLASS_A2_REASON_CODES: frozenset[str] = frozenset({"READBACK_MISMATCH", "TARGET_STALE"})
ALLOWLISTED_LEARNING_KEYS: frozenset[str] = frozenset({
    "app_id", "etld_plus_1", "intent_verb", "reason_code",
    "outcome", "aria_role", "modifier_chord", "user_utterance",
})
_SENSITIVE_ETLD_RE = re.compile(
    r"(?i)(?:^|[.-])(?:"
    r"bank|banking|brokerage|vault|signin|login|oauth|auth|sso|"
    r"1password|bitwarden|lastpass|dashlane|passkey|keychain|"
    r"chase|wellsfargo|bankofamerica|citibank|schwab|fidelity|vanguard|"
    r"desjardins|rbc|rbcroyalbank|scotiabank|bmo|cibc|td|tangerine|"
    r"wealthsimple|paypal|coinbase|kraken)(?:[.-]|$)"
)
_SENSITIVE_APP_TITLE_RE = re.compile(
    r"(?i)(?:\b(?:1password|bitwarden|keepass(?:xc)?|lastpass|dashlane|keychain\s+access|pinentry|authy)\b"
    r"|\b(?:incognito|private\s+browsing|inprivate|private\s+window)\b"
    r"|\b(?:password|passkey|passphrase|two-factor|2fa|verification\s+code|sign\s+in|log\s+in)\b"
    r"|\b(?:chase|wellsfargo|bankofamerica|citibank|schwab|fidelity|vanguard|desjardins|rbc|scotiabank|bmo|cibc|wealthsimple|paypal|coinbase|kraken)\b)"
)
_FREE_TEXT_ENTRY_RE = re.compile(
    r"(?i)^\s*(?:type|dictate|write|paste|enter|input|fill(?:\s+in)?|tape|écris|ecris|colle)\b"
)
_SENSITIVE_UTTERANCE_RE = re.compile(
    r"(?i)(?:\b(?:password|passcode|passphrase|secret|api[_\s-]?key|token|bearer|ssn|sin|cvv|pin\s+code|otp|recovery\s+key|seed\s+phrase|credit\s+card)\b"
    r"|\b(?:sk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|gh[pousr]_[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9-]{12,})\b"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\b(?:\d[ -]?){13,19}\b)"
)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")


class TriageVerdict(StrEnum):
    """Deterministic pre-filter verdict gating the asynchronous improvement plane."""

    SECURITY_HARD_DROP = "SECURITY_HARD_DROP"
    CLASS_B_OS_FAULT = "CLASS_B_OS_FAULT"
    CONFOUNDED_NO_ENTRY = "CONFOUNDED_NO_ENTRY"
    CLASS_A1_LEXICAL_REPAIR = "CLASS_A1_LEXICAL_REPAIR"
    CLASS_A2_STRATEGY_MISS = "CLASS_A2_STRATEGY_MISS"
    CLEAN_SUCCESS = "CLEAN_SUCCESS"


@dataclass(frozen=True, slots=True)
class TriageInput:
    """Structured symbolic receipt fed into the deterministic triage gate."""

    app_id: str = ""
    etld_plus_1: str = ""
    window_title: str = ""
    user_utterance: str = ""
    intent_verb: str = ""
    reason_code: str = ""
    outcome: str = ""
    blindfold_active: bool = False
    is_private_window: bool = False
    is_password_field: bool = False
    injection_alert: bool = False
    recrop_attempt: int = 0
    undo_triggered: bool = False
    hold_followed_by_completion: bool = False
    voice_repair_within_s: float | None = None
    phonetic_distance: float | None = None


@dataclass(frozen=True, slots=True)
class TriageDecision:
    """Actionable outcome of the triage pre-filter."""

    verdict: TriageVerdict
    reason: str
    purge_in_ram: bool = False
    allow_disk_write: bool = False
    allow_skill_mutation: bool = False
    allow_bandit_update: bool = False
    increment_health_counter: bool = False
    health_counter_key: str = ""
    health_count: int = 0
    show_diagnostic_banner: bool = False


def normalize_etld_plus_1(raw: str) -> str:
    """Extract a bare lowercase host (stripping scheme, port, path, query, fragment)."""
    text = _CTRL_WS_RE.sub("", raw or "").strip()
    if not text:
        return ""
    parsed = urlparse(text if "://" in text else f"https://{text}")
    if host := (parsed.hostname or "").strip().lower().removeprefix("www."):
        return host[:120]
    bare = text.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].split(":", 1)[0]
    return bare.strip().lower().removeprefix("www.")[:120]


def is_sensitive_etld(etld_plus_1: str) -> bool:
    """Return True if ``etld_plus_1`` matches banking, brokerage, vault, or auth domains."""
    host = normalize_etld_plus_1(etld_plus_1)
    return bool(host and _SENSITIVE_ETLD_RE.search(host))


def is_sensitive_app_or_title(app_id: str, window_title: str = "") -> bool:
    """Return True if app name or window title matches password managers, private browsing, or banking."""
    combined = f"{app_id or ''} {window_title or ''}".strip()
    return bool(combined and _SENSITIVE_APP_TITLE_RE.search(combined))


def is_sensitive_utterance(utterance: str) -> bool:
    """Return True if utterance carries free-text entry payloads, secrets, tokens, or PII."""
    text = (utterance or "").strip()
    if not text:
        return False
    if _FREE_TEXT_ENTRY_RE.search(text) or _SENSITIVE_UTTERANCE_RE.search(text):
        return True
    return scrub_secrets(text) != text


def _match_class_b_code(reason_u: str, outcome_u: str) -> str | None:
    for code in (reason_u, outcome_u):
        if code in CLASS_B_REASON_CODES:
            return code
        if alias := _CLASS_B_ALIASES.get(code):
            return alias
    return None


def triage_episode(
    inp: TriageInput,
    *,
    health_counters: MutableMapping[str, int] | None = None,
    banner_threshold: int = DIAGNOSTIC_BANNER_THRESHOLD,
) -> TriageDecision:
    """Classify an episode: Security -> Class B -> Confounded -> A1 -> A2 -> Clean."""
    reason_u, outcome_u = (inp.reason_code or "").strip().upper(), (inp.outcome or "").strip().upper()

    # 1. Security / Privacy Hard Drop (purge in RAM, zero disk writes).
    if inp.blindfold_active or reason_u == "BLINDFOLD_BLOCKED":
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "blindfold_active", purge_in_ram=True)
    if inp.is_private_window:
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "private_window", purge_in_ram=True)
    if inp.is_password_field:
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "password_field", purge_in_ram=True)
    if inp.injection_alert:
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "injection_alert", purge_in_ram=True)
    if is_sensitive_etld(inp.etld_plus_1):
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "sensitive_etld_plus_1", purge_in_ram=True)
    if is_sensitive_app_or_title(inp.app_id, inp.window_title):
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "sensitive_app_or_title", purge_in_ram=True)
    if is_sensitive_utterance(inp.user_utterance):
        return TriageDecision(TriageVerdict.SECURITY_HARD_DROP, "sensitive_utterance", purge_in_ram=True)

    # 2. Class B - OS / Runtime / Hardware Fault (disqualify from skill & bandit edits).
    if (fault_code := _match_class_b_code(reason_u, outcome_u)) is not None:
        count = 1
        if health_counters is not None:
            count = int(health_counters.get(fault_code, 0)) + 1
            health_counters[fault_code] = count
        return TriageDecision(
            TriageVerdict.CLASS_B_OS_FAULT, f"class_b:{fault_code}",
            increment_health_counter=True, health_counter_key=fault_code,
            health_count=count, show_diagnostic_banner=(count >= max(1, int(banner_threshold))),
        )

    # 3. Confounded / User Aborted (KEEP_BASE / NO_ENTRY).
    has_voice_repair = inp.voice_repair_within_s is not None and 0.0 <= inp.voice_repair_within_s <= MAX_CONFOUNDED_REPAIR_WINDOW_S
    if (reason_u in _CONFOUNDED_REASON_CODES or outcome_u in _CONFOUNDED_REASON_CODES) and not inp.hold_followed_by_completion and not has_voice_repair:
        return TriageDecision(TriageVerdict.CONFOUNDED_NO_ENTRY, "KEEP_BASE:confounded_abort")

    # 4. Class A1 - ASR / Lexical Mishear (voice repair <= 10 s & phonetic distance <= 0.35).
    if (
        inp.voice_repair_within_s is not None and 0.0 <= inp.voice_repair_within_s <= MAX_VOICE_REPAIR_WINDOW_S
        and inp.phonetic_distance is not None and 0.0 <= inp.phonetic_distance <= MAX_PHONETIC_REPAIR_DISTANCE
    ):
        return TriageDecision(TriageVerdict.CLASS_A1_LEXICAL_REPAIR, "voice_lexical_repair", allow_disk_write=True, allow_skill_mutation=True)

    # 5. Class A2 - Strategy / App-Quirk Miss.
    if (
        inp.recrop_attempt >= 1 or reason_u in _CLASS_A2_REASON_CODES or outcome_u in _CLASS_A2_REASON_CODES
        or inp.undo_triggered or inp.hold_followed_by_completion
    ):
        return TriageDecision(
            TriageVerdict.CLASS_A2_STRATEGY_MISS, "strategy_or_app_quirk_miss",
            allow_disk_write=True, allow_skill_mutation=True, allow_bandit_update=True,
        )

    # 6. Clean Success.
    return TriageDecision(TriageVerdict.CLEAN_SUCCESS, "clean_success", allow_disk_write=True, allow_bandit_update=True)


def strip_taint_for_learning(raw_episode: Mapping[str, Any]) -> dict[str, Any]:
    """CaMeL write-path taint quarantine: retain strictly allowlisted symbolic keys only."""
    clean: dict[str, Any] = {}
    for key in ALLOWLISTED_LEARNING_KEYS:
        raw_val = raw_episode.get(key)
        if not isinstance(raw_val, str):
            continue
        if not (text := " ".join(_CTRL_WS_RE.sub(" ", raw_val).split())):
            continue
        if key == "etld_plus_1":
            if normalized := normalize_etld_plus_1(text):
                clean[key] = normalized
        elif key == "user_utterance":
            clean[key] = text[:280]
        else:
            clean[key] = text[:120]
    return clean


__all__ = [
    "ALLOWLISTED_LEARNING_KEYS", "CLASS_B_REASON_CODES", "DIAGNOSTIC_BANNER_THRESHOLD",
    "MAX_CONFOUNDED_REPAIR_WINDOW_S", "MAX_PHONETIC_REPAIR_DISTANCE", "MAX_VOICE_REPAIR_WINDOW_S",
    "TriageDecision", "TriageInput", "TriageVerdict", "is_sensitive_app_or_title",
    "is_sensitive_etld", "is_sensitive_utterance",
    "normalize_etld_plus_1", "strip_taint_for_learning", "triage_episode",
]
