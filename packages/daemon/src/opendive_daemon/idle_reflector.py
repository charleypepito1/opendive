"""Hardware-calibrated idle symbolic reflector with CaMeL taint isolation and Shadow Replay gating."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from opendive_daemon import triage_gate as _tg
from opendive_daemon.shadow_replay import ShadowReplayResult, evaluate_shadow_replay
from opendive_router import skill_schema as _ss
from opendive_router.bandit_router import ExperienceStore
from opendive_router.skill_schema import SkillProvenance, SkillStatus, TypedSkillRule

MIN_IDLE_SECONDS, MAX_DAILY_REFLECTIONS, MIN_CONSISTENT_A2_FAILURES = 45.0, 10, 2
MAX_REFLECTION_PROMPT_TOKENS, RIG_B_MIN_RAM_GB = 400, 32.0
RESIDENT_4CHOICE_GBNF: str = (
    'root ::= "{" "\\"preferred_tier\\":" tier ",\\"dom_quirk_mode\\":" quirk "}"\n'
    'tier ::= "\\"HOTKEY\\"" | "\\"WEBMCP\\"" | "\\"DOM_MAP\\"" | "\\"NATIVE_AX\\""\n'
    'quirk ::= "\\"NONE\\"" | "\\"SHADOW_PIERCE\\"" | "\\"WEBMCP_WAIT\\"" | "\\"MODAL_DISMISS_ESC\\""\n'
)
_URL_OR_QUERY_RE = re.compile(r"(?:https?://\S+|ftp://\S+|file://\S+|\?\S+)", re.IGNORECASE)
_CLEAN_REPLAY_ENUM_KEYS: frozenset[str] = frozenset({"failed_tier", "expected_tier", "verified_tier", "expected_shortcut", "verified_shortcut"})
_SECURITY_URL_KEYS: tuple[str, ...] = ("etld_plus_1", "url", "active_url", "raw_url", "origin")


class ReflectorBackend(StrEnum):
    QWEN3_30B_A3B_CPU = "qwen3_30b_a3b_cpu"
    GEMINI_2_5_FLASH_LITE = "gemini_2_5_flash_lite"
    RESIDENT_GBNF_ENUM = "resident_gbnf_enum"


@dataclass(frozen=True, slots=True)
class ReflectorBackendSpec:
    backend: ReflectorBackend
    model_id: str
    cli_flags: tuple[str, ...] = ()
    process_priority: str = "NORMAL"
    n_gpu_layers: int | None = None
    spawns_second_local_llm: bool = False
    uses_gpu_vram: bool = False
    taint_stripped_only: bool = True
    endpoint: str = ""
    gbnf_grammar: str = ""


@dataclass(frozen=True, slots=True)
class IdleReflectorPolicy:
    min_idle_seconds: float = MIN_IDLE_SECONDS
    max_daily_reflections: int = MAX_DAILY_REFLECTIONS
    min_consistent_failures: int = MIN_CONSISTENT_A2_FAILURES
    max_prompt_tokens: int = MAX_REFLECTION_PROMPT_TOKENS
    min_free_ram_mb: int = 1024
    healthy_pressures: tuple[str, ...] = ("normal", "low", "healthy")
    max_reflections_per_key: int = 1


@dataclass(frozen=True, slots=True)
class ScheduleDecision:
    allowed: bool
    reason: str
    scope_key: tuple[str, str, str] | None = None
    consistent_failure_count: int = 0


@dataclass(frozen=True, slots=True)
class ReflectionStageResult:
    staged: bool
    reason: str
    status: SkillStatus | None = None
    rule: TypedSkillRule | None = None
    replay: ShadowReplayResult | None = None
    prompt: str = ""


def select_reflector_backend(
    ram_gb: float, is_windows: bool, online: bool,
    resident_llama_url: str = "http://127.0.0.1:8080", *, prefer_cloud: bool = False,
) -> ReflectorBackendSpec:
    """Select the hardware-safe reflector backend (never spawns a 2nd local LLM on 8 GB M1)."""
    if prefer_cloud and online:
        return ReflectorBackendSpec(ReflectorBackend.GEMINI_2_5_FLASH_LITE, "gemini-2.5-flash-lite", endpoint="gemini://gemini-2.5-flash-lite")
    if is_windows and ram_gb >= RIG_B_MIN_RAM_GB:
        return ReflectorBackendSpec(
            ReflectorBackend.QWEN3_30B_A3B_CPU, "Qwen3-30B-A3B-Q4_K_M",
            cli_flags=("--n-gpu-layers", "0", "--ctx-size", "1024", "--threads-batch", "4"),
            process_priority="BELOW_NORMAL_PRIORITY_CLASS", n_gpu_layers=0,
            spawns_second_local_llm=True, uses_gpu_vram=False,
        )
    if online:
        return ReflectorBackendSpec(ReflectorBackend.GEMINI_2_5_FLASH_LITE, "gemini-2.5-flash-lite", endpoint="gemini://gemini-2.5-flash-lite")
    return ReflectorBackendSpec(
        ReflectorBackend.RESIDENT_GBNF_ENUM, "resident_llama_slot",
        endpoint=(resident_llama_url or "http://127.0.0.1:8080").strip(), gbnf_grammar=RESIDENT_4CHOICE_GBNF,
    )


def _is_episode_security_blocked(raw: Mapping[str, Any]) -> bool:
    return (
        any(bool(raw.get(f)) for f in ("blindfold_active", "is_private_window", "is_password_field", "injection_alert"))
        or str(raw.get("reason_code", "")).strip().upper() == "BLINDFOLD_BLOCKED"
        or any(isinstance((v := raw.get(k)), str) and _tg.is_sensitive_etld(v) for k in _SECURITY_URL_KEYS)
    )


def _group_class_a2_episodes(raw_episodes: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], list[Mapping[str, Any]]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for ep in raw_episodes:
        if _is_episode_security_blocked(ep):
            continue
        ti = _tg.TriageInput(
            app_id=str(ep.get("app_id", "")), etld_plus_1=str(ep.get("etld_plus_1", "")),
            intent_verb=str(ep.get("intent_verb", "")), reason_code=str(ep.get("reason_code", "")),
            outcome=str(ep.get("outcome", "")), blindfold_active=bool(ep.get("blindfold_active", False)),
            is_private_window=bool(ep.get("is_private_window", False)), is_password_field=bool(ep.get("is_password_field", False)),
            injection_alert=bool(ep.get("injection_alert", False)), recrop_attempt=int(ep.get("recrop_attempt", 0) or 0),
            undo_triggered=bool(ep.get("undo_triggered", False)), hold_followed_by_completion=bool(ep.get("hold_followed_by_completion", False)),
            voice_repair_within_s=ep.get("voice_repair_within_s"), phonetic_distance=ep.get("phonetic_distance"),
        )
        if _tg.triage_episode(ti).verdict != _tg.TriageVerdict.CLASS_A2_STRATEGY_MISS:
            continue
        app_id, etld, verb = str(ep.get("app_id", "")).strip(), _tg.normalize_etld_plus_1(str(ep.get("etld_plus_1", ""))), str(ep.get("intent_verb", "")).strip().lower()
        if app_id and verb:
            groups[(app_id, etld, verb)].append(ep)
    return groups


def build_taint_stripped_reflection_prompt(raw_episodes: Sequence[Mapping[str, Any]], *, max_tokens: int = MAX_REFLECTION_PROMPT_TOKENS) -> str:
    """Build a strictly `< 400`-token symbolic prompt via `strip_taint_for_learning` (zero raw DOM/OCR/chat/URL)."""
    header = "Reflect on symbolic Class A2 desktop failures. Emit one JSON TypedSkillRule with closed enums only. Episodes:"
    records: list[str] = []
    for raw in raw_episodes:
        if _is_episode_security_blocked(raw) or not (clean := _tg.strip_taint_for_learning(raw)):
            continue
        sanitized = {
            k: (" ".join(text.split()[:16]) if k == "user_utterance" else text[:64])
            for k, v in clean.items()
            if (text := _URL_OR_QUERY_RE.sub("", str(v)).strip()) and not _ss.POISON_PATTERN_RE.search(text)
        }
        if sanitized.get("app_id") and sanitized.get("intent_verb"):
            line = json.dumps(sanitized, sort_keys=True, separators=(",", ":"))
            if len("\n".join([header, *records, line]).split()) >= max_tokens:
                break
            records.append(line)
    if not records:
        return ""
    prompt = "\n".join([header, *records])
    assert len(prompt.split()) < max_tokens, f"Reflection prompt exceeded {max_tokens} tokens"
    return prompt


class IdleReflectorScheduler:
    """Enforces idle time, daily quota, RAM health, and >=2 consistent Class A2 failure gates."""

    def __init__(self, policy: IdleReflectorPolicy | None = None, *, daily_reflections: int = 0) -> None:
        self.policy = policy or IdleReflectorPolicy()
        self._daily_reflections, self._day_key = max(0, int(daily_reflections)), None
        self._key_counts: dict[tuple[str, str, str], int] = {}

    @property
    def daily_reflections(self) -> int:
        return self._daily_reflections

    def _sync_day(self, now: int | None) -> None:
        if now is None:
            return
        day = datetime.fromtimestamp(int(now), tz=UTC).strftime("%Y-%m-%d")
        if self._day_key is not None and day != self._day_key:
            self._daily_reflections = 0
            self._key_counts.clear()
        self._day_key = day

    def can_run(
        self, raw_episodes: Sequence[Mapping[str, Any]], *, idle_seconds: float,
        memory_pressure: str = "normal", free_ram_mb: int | None = None, ram_gb: float | None = None,
        backend: ReflectorBackendSpec | None = None, daily_reflections: int | None = None, now: int | None = None,
    ) -> ScheduleDecision:
        """Return whether an idle reflection job is permitted under policy and hardware limits."""
        self._sync_day(now)
        if idle_seconds < self.policy.min_idle_seconds:
            return ScheduleDecision(False, "insufficient_idle_time")
        if (self._daily_reflections if daily_reflections is None else int(daily_reflections)) >= self.policy.max_daily_reflections:
            return ScheduleDecision(False, "daily_reflection_cap_reached")
        if memory_pressure.strip().lower() not in self.policy.healthy_pressures:
            return ScheduleDecision(False, "unhealthy_memory_pressure")
        if free_ram_mb is not None and free_ram_mb < self.policy.min_free_ram_mb:
            return ScheduleDecision(False, "insufficient_free_ram")
        if ram_gb is not None and ram_gb < RIG_B_MIN_RAM_GB and backend is not None and backend.spawns_second_local_llm:
            return ScheduleDecision(False, "second_local_llm_forbidden_on_low_ram")
        if not (groups := _group_class_a2_episodes(raw_episodes)):
            return ScheduleDecision(False, "no_qualifying_a2_episodes")
        best_key, best_eps = max(groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
        if len(best_eps) < self.policy.min_consistent_failures:
            return ScheduleDecision(False, "insufficient_consistent_a2_failures", best_key, len(best_eps))
        if self._key_counts.get(best_key, 0) >= self.policy.max_reflections_per_key:
            return ScheduleDecision(False, "episode_key_reflection_cap_reached", best_key, len(best_eps))
        return ScheduleDecision(True, "eligible", best_key, len(best_eps))

    def record_reflection(self, scope_key: tuple[str, str, str], *, now: int | None = None) -> None:
        self._sync_day(now)
        self._daily_reflections += 1
        self._key_counts[scope_key] = self._key_counts.get(scope_key, 0) + 1


def _sanitized_replay_targets(episodes: Sequence[Mapping[str, Any]], scope_key: tuple[str, str, str]) -> list[dict[str, Any]]:
    app_id, etld, verb = scope_key
    targets: list[dict[str, Any]] = []
    for ep in episodes:
        row: dict[str, Any] = {"app_id": app_id, "etld_plus_1": etld, "intent_verb": verb}
        row.update({k: v.strip()[:48] for k in _CLEAN_REPLAY_ENUM_KEYS if isinstance((v := ep.get(k)), str) and v.strip()})
        if isinstance((avail := ep.get("available_tiers")), Sequence) and not isinstance(avail, str):
            row["available_tiers"] = [str(x).strip() for x in avail[:8] if str(x).strip()]
        targets.append(row)
    return targets


def reflect_and_stage(
    raw_episodes: Sequence[Mapping[str, Any]], store: ExperienceStore,
    reflector_fn: Callable[[str], str | Mapping[str, Any]], *,
    scheduler: IdleReflectorScheduler | None = None, idle_seconds: float = MIN_IDLE_SECONDS,
    memory_pressure: str = "normal", free_ram_mb: int | None = None, ram_gb: float | None = None,
    backend: ReflectorBackendSpec | None = None, now: int | None = None,
) -> ReflectionStageResult:
    """Run CaMeL taint-stripped reflection -> TypedSkillRule validation -> Shadow Replay -> STAGED."""
    eff = scheduler if scheduler is not None else IdleReflectorScheduler()
    sched = eff.can_run(raw_episodes, idle_seconds=idle_seconds, memory_pressure=memory_pressure, free_ram_mb=free_ram_mb, ram_gb=ram_gb, backend=backend, now=now)
    if not sched.allowed or sched.scope_key is None:
        return ReflectionStageResult(False, sched.reason)
    scoped_eps = _group_class_a2_episodes(raw_episodes).get(sched.scope_key, [])
    if not (prompt := build_taint_stripped_reflection_prompt(scoped_eps, max_tokens=eff.policy.max_prompt_tokens)):
        return ReflectionStageResult(False, "empty_clean_prompt")
    eff.record_reflection(sched.scope_key, now=now)
    try:
        raw_out = reflector_fn(prompt)
        payload = json.loads(raw_out) if isinstance(raw_out, str) else dict(raw_out)
        if not isinstance(payload, Mapping):
            raise ValueError("Reflector output must be a JSON object")
        rule = TypedSkillRule.model_validate({**payload, "provenance": payload.get("provenance", SkillProvenance.IDLE_REFLECTOR.value)})
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return ReflectionStageResult(False, "camel_schema_rejected", prompt=prompt)
    exp_app, exp_etld, exp_verb = sched.scope_key
    if _tg.is_sensitive_etld(rule.etld_plus_1) or rule.app_id != exp_app or rule.intent_verb != exp_verb or not _ss.validate_origin_scope(rule, exp_etld):
        return ReflectionStageResult(False, "cross_origin_or_scope_spoof", prompt=prompt)
    replay = evaluate_shadow_replay(rule, store, _sanitized_replay_targets(scoped_eps, sched.scope_key))
    if not replay.passed or replay.regression_count > 0:
        return ReflectionStageResult(False, "shadow_replay_failed", replay=replay, prompt=prompt)
    store.register_skill(
        rule.skill_id, rule.app_id, rule.etld_plus_1, rule.intent_verb,
        provenance=SkillProvenance.IDLE_REFLECTOR, status=SkillStatus.STAGED,
        token_cost=len(rule.planner_hint.split()), now=now,
    )
    return ReflectionStageResult(True, "staged_for_user_toast", SkillStatus.STAGED, rule, replay, prompt)


__all__ = [
    "MAX_DAILY_REFLECTIONS", "MAX_REFLECTION_PROMPT_TOKENS", "MIN_CONSISTENT_A2_FAILURES",
    "MIN_IDLE_SECONDS", "RESIDENT_4CHOICE_GBNF", "RIG_B_MIN_RAM_GB",
    "IdleReflectorPolicy", "IdleReflectorScheduler", "ReflectionStageResult",
    "ReflectorBackend", "ReflectorBackendSpec", "ScheduleDecision",
    "build_taint_stripped_reflection_prompt", "reflect_and_stage", "select_reflector_backend",
]
