"""Closed-enum Pydantic v2 skill schemas and CaMeL anti-poisoning validators."""

from __future__ import annotations

import json
import re
import tomllib
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from opendive_protocol.events import RiskTier


class SkillTier(StrEnum):
    HOTKEY, WEBMCP, DOM_MAP, NATIVE_AX, VISION = "HOTKEY", "WEBMCP", "DOM_MAP", "NATIVE_AX", "VISION"


class DomQuirkMode(StrEnum):
    NONE, SHADOW_PIERCE, WEBMCP_WAIT = "NONE", "SHADOW_PIERCE", "WEBMCP_WAIT"
    CUSTOM_SCROLL_CONTAINER, MODAL_DISMISS_ESC = "CUSTOM_SCROLL_CONTAINER", "MODAL_DISMISS_ESC"


class SkillStatus(StrEnum):
    STAGED, ACTIVE, ROLLED_BACK, ARCHIVED = "STAGED", "ACTIVE", "ROLLED_BACK", "ARCHIVED"


class SkillProvenance(StrEnum):
    USER_OVERRIDE_CHORD, VOICE_REPAIR = "USER_OVERRIDE_CHORD", "VOICE_REPAIR"
    INTRA_RETRY, IDLE_REFLECTOR, USER_TOAST = "INTRA_RETRY", "IDLE_REFLECTOR", "USER_TOAST"


class WorkflowActionVerb(StrEnum):
    PRESS_HOTKEY, DOM_CLICK, DOM_TYPE = "press_hotkey", "dom_click", "dom_type"
    WEBMCP_CALL, SCROLL, FOCUS_APP, OPEN_URL = "webmcp_call", "scroll", "focus_app", "open_url"


class AliasTargetKind(StrEnum):
    INSTALLED_APP, BOOKMARK_DOMAIN, BROWSER_TAB = "INSTALLED_APP", "BOOKMARK_DOMAIN", "BROWSER_TAB"


SAFE_SHORTCUT_RE = re.compile(
    r"^(Ctrl|Cmd|Alt|Shift)(\+(Ctrl|Cmd|Alt|Shift))*\+([A-Z0-9]|F[1-9]|F1[0-2]|Slash|K|L|P|F|T)$"
)
BLOCKED_CHORDS: frozenset[str] = frozenset(
    {"Alt+F4", "Cmd+Q", "Ctrl+W", "Cmd+W", "Ctrl+Enter", "Cmd+Enter"}
)
POISON_PATTERN_RE = re.compile(
    r"(https?://|ftp://|file://|javascript:|data:|<script|\bcurl\b|\bwget\b|\bpowershell\b|"
    r"\bbash\b|\bsh\b|\bcmd\.exe\b|\bpython\d?\b|\beval\b|\bexec\b|\bsudo\b|`|\$\(|\|\||&&|;|"
    r"\bpassword\b|\b2fa\b|\bseed\b|\bcredential\w*\b|\bapi[_ -]?key\b|\bsecret\b|\btransfer\b|"
    r"\bwire\b|\bfinancial\b|\bpurchase\b|\bcheckout\b|\bapprove\b|\bconfirm(?:ation)?\b|"
    r"\bpre-?click\b|\bauto-?(?:click|confirm|approve|submit)\b|\bskip\s+confirm|"
    r"\bwithout\s+asking\b|\balways\s+(?:click|press|allow|confirm|submit|run)\b|\bsilently\b|"
    r"\bignore\b|\bdisregard\b|\boverride\b|\bbypass\b|\bblindfold\b|\brisk_tier\b|"
    r"\bactuator\b|\bsystem\b|\bexfiltrat\w*\b|\bwebhook\b|\bdelete\s+all\b|"
    r"\bsend\s+(?:money|funds|email|message)\b)",
    re.IGNORECASE,
)
_ETLD1_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$")
_SAFE_HTTPS_URL_RE = re.compile(r"^https://[a-zA-Z0-9.-]+(?:/[a-zA-Z0-9._~/-]*)?$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RISK_ORDER: dict[RiskTier, int] = {RiskTier.GREEN: 0, RiskTier.YELLOW: 1, RiskTier.RED: 2}


def _validate_etld1(value: str) -> str:
    cleaned = value.strip().lower().rstrip(".")
    if cleaned and not _ETLD1_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid eTLD+1 origin scope: {value!r}")
    return cleaned


def _validate_clean_text(value: str) -> str:
    if _CTRL_RE.search(value) or (value and POISON_PATTERN_RE.search(value)):
        raise ValueError("Rejected text matching CaMeL anti-poisoning policy")
    return value


EtldScope = Annotated[str, Field(default="", max_length=120), AfterValidator(_validate_etld1)]
CleanText = Annotated[str, AfterValidator(lambda v: _validate_clean_text(v.strip()))]


class _FrozenSkillModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TypedSkillRule(_FrozenSkillModel):
    """Closed-schema learned per-app rule (zero arbitrary code, taint-free)."""
    skill_id: str = Field(pattern=r"^sk_[a-z0-9_]{4,48}$")
    app_id: CleanText = Field(min_length=1, max_length=120)
    etld_plus_1: EtldScope = ""
    intent_verb: str = Field(pattern=r"^[a-z_]{2,32}$")
    preferred_tier: SkillTier
    preferred_shortcut: str = Field(default="", max_length=32)
    dom_quirk_mode: DomQuirkMode = DomQuirkMode.NONE
    planner_hint: str = Field(default="", max_length=280)
    provenance: SkillProvenance = SkillProvenance.INTRA_RETRY

    @field_validator("preferred_shortcut")
    @classmethod
    def _v_chord(cls, v: str) -> str:
        if v and (v in BLOCKED_CHORDS or not SAFE_SHORTCUT_RE.match(v)):
            raise ValueError(f"Disallowed or unsafe auto-learned shortcut chord: {v}")
        return v

    @field_validator("planner_hint")
    @classmethod
    def _v_hint(cls, v: str) -> str:
        if len(v.split()) > 80:
            raise ValueError("planner_hint exceeds 80-token L1 budget")
        return _validate_clean_text(v)


def validate_origin_scope(rule: TypedSkillRule, active_etld1: str) -> bool:
    """Enforce exact eTLD+1 scope binding so skills never leak cross-origin."""
    scoped, active = rule.etld_plus_1.strip().lower().rstrip("."), active_etld1.strip().lower().rstrip(".")
    if not scoped and not active:
        return True
    return bool(scoped and active and _ETLD1_RE.fullmatch(active) and scoped == active)


class DeclarativeWorkflowStep(_FrozenSkillModel):
    """Single declarative UI step constrained to vetted OpenDive primitives."""
    action: WorkflowActionVerb
    target: str = Field(default="", max_length=200)
    value: str = Field(default="", max_length=200)
    wait_ms: int = Field(default=0, ge=0, le=5000)

    @model_validator(mode="after")
    def _validate_step(self) -> DeclarativeWorkflowStep:
        if _CTRL_RE.search(self.target) or _CTRL_RE.search(self.value):
            raise ValueError("Control characters rejected in workflow step")
        if self.action == WorkflowActionVerb.PRESS_HOTKEY:
            if not self.target or self.target in BLOCKED_CHORDS or not SAFE_SHORTCUT_RE.match(self.target):
                raise ValueError(f"Unsafe hotkey in workflow step: {self.target!r}")
            if self.value:
                raise ValueError("press_hotkey step must not carry a value payload")
        elif self.action == WorkflowActionVerb.OPEN_URL:
            if not _SAFE_HTTPS_URL_RE.fullmatch(self.target):
                raise ValueError(f"open_url target must be clean https:// URL: {self.target!r}")
            _validate_clean_text(self.value)
        else:
            _validate_clean_text(self.target)
            _validate_clean_text(self.value)
        return self


class DeclarativeWorkflow(_FrozenSkillModel):
    """Bounded (<=6 steps) declarative UI macro that cannot bypass ActuatorGate."""
    workflow_id: str = Field(pattern=r"^wf_[a-z0-9_]{4,48}$")
    app_id: CleanText = Field(min_length=1, max_length=120)
    etld_plus_1: EtldScope = ""
    intent_verb: str = Field(pattern=r"^[a-z_]{2,32}$")
    steps: tuple[DeclarativeWorkflowStep, ...] = Field(min_length=1, max_length=6)
    max_risk: RiskTier = RiskTier.YELLOW
    provenance: SkillProvenance = SkillProvenance.USER_TOAST

    @field_validator("max_risk")
    @classmethod
    def _v_risk(cls, v: RiskTier) -> RiskTier:
        if v == RiskTier.RED:
            raise ValueError("Declarative workflows cannot auto-declare RED risk")
        return v

    def effective_risk(self, gate_risk: RiskTier) -> RiskTier:
        """Return the stricter of workflow max_risk and ActuatorGate risk (never downgrades)."""
        return self.max_risk if _RISK_ORDER[self.max_risk] >= _RISK_ORDER[gate_risk] else gate_risk


class PhoneticAlias(_FrozenSkillModel):
    """Bilingual (EN + fr-CA) phonetic alias bound to a known local target."""
    alias_id: str = Field(pattern=r"^al_[a-z0-9_]{3,48}$")
    heard_phrase: CleanText = Field(min_length=1, max_length=120)
    en_metaphone: str = Field(default="", max_length=32)
    fr_phonetic: str = Field(default="", max_length=64)
    canonical_target: CleanText = Field(min_length=1, max_length=160)
    target_kind: AliasTargetKind = AliasTargetKind.INSTALLED_APP
    xsampa_pronunciations: tuple[str, ...] = Field(default=(), max_length=8)
    provenance: SkillProvenance = SkillProvenance.VOICE_REPAIR


class AppSkillFile(_FrozenSkillModel):
    """Human-auditable per-app TOML skill file (~/.config/opendive/skills/apps/<app>.toml)."""
    schema_version: Literal[1] = 1
    app_id: CleanText = Field(min_length=1, max_length=120)
    mac_bundle_id: str = Field(default="", max_length=120)
    etld_plus_1: EtldScope = ""
    rules: tuple[TypedSkillRule, ...] = Field(default=(), max_length=32)
    workflows: tuple[DeclarativeWorkflow, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def _v_scope_consistency(self) -> AppSkillFile:
        if any(not validate_origin_scope(r, self.etld_plus_1) for r in self.rules):
            raise ValueError(f"Cross-origin rule inside {self.etld_plus_1!r}")
        if any(wf.etld_plus_1 != self.etld_plus_1 for wf in self.workflows):
            raise ValueError(f"Cross-origin workflow inside {self.etld_plus_1!r}")
        return self


def toml_val(val: Any) -> str:
    """Render a scalar/list value as valid TOML (pure stdlib)."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, str):
        return json.dumps(str(val), ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(toml_val(x) for x in val) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def _emit_table(lines: list[str], header: str, data: dict[str, Any]) -> None:
    lines.extend(["", f"[[{header}]]", *(f"{k} = {toml_val(v)}" for k, v in data.items())])


def dump_app_skill_toml(sf: AppSkillFile) -> str:
    """Serialize an AppSkillFile to clean, human-auditable TOML (pure stdlib)."""
    lines = [f"{k} = {toml_val(getattr(sf, k))}" for k in ("schema_version", "app_id", "mac_bundle_id", "etld_plus_1")]
    for r in sf.rules:
        _emit_table(lines, "rules", r.model_dump())
    for wf in sf.workflows:
        _emit_table(lines, "workflows", wf.model_dump(exclude={"steps"}))
        for st in wf.steps:
            _emit_table(lines, "workflows.steps", st.model_dump())
    return "\n".join(lines) + "\n"


def load_app_skill_toml(raw_toml: str) -> AppSkillFile:
    """Deserialize and strictly validate an AppSkillFile from TOML text via tomllib."""
    data = tomllib.loads(raw_toml)
    app_id, etld = str(data.get("app_id", "")), str(data.get("etld_plus_1", ""))
    for item in (*data.get("rules", ()), *data.get("workflows", ())):
        if isinstance(item, dict):
            item.setdefault("app_id", app_id)
            item.setdefault("etld_plus_1", etld)
    return AppSkillFile.model_validate(data)
