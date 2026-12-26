"""General session-scoped conditional voice triggers (WatchRules) and split-screen Co-Work coordination.

Zero app-specific hardcoding:
- Extracts conditional phrases such as "if I need a clue I'll say clue" or "whenever I say check, look at the left"
  into live session WatchRules and strips them from the immediate goal so they do not fire prematurely.
- Detects split-screen user/agent half ownership ("on the left side open X which I'll do and on the right side ..."),
  configures zone-scoped PhysicalOverrideGuard so the user can interact freely in their half without aborting the agent,
  and injects clean co-work / draft-without-sending instructions.
- Dispatches spoken trigger words in < 1 ms (even while a background task is executing) via read-only region-scoped
  visual Q&A without stealing focus from the user's active window.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from opendive_daemon import dispatch_helpers as _dh
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import DaemonState, ExecutionTier, TriggerSource

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

ScreenRegion = Literal["left", "right", "top", "bottom"]

_SPOILER_FREE_HINTS_RE = re.compile(r"(?i)\b(?:clue|hint|nudge|tip|help\s+me\s+guess|spoiler[- ]?free)\b")
_DRAFT_ONLY_RE = re.compile(
    r"(?i)(?:\bdraft(?:ing|ed)?\b|\bwithout\s+sending\b|\bdon'?t\s+send\b|\bdo\s+not\s+send\b|\bsave\s+as\s+drafts?\b|\bleave\s+(?:them\s+)?as\s+drafts?\b)"
)
_CLEAR_TRIGGERS_RE = re.compile(
    r"(?i)^(?:clear|forget|remove|delete|disable)\s+(?:all\s+)?(?:the\s+)?(?:voice\s+)?(?:triggers?|watch\s+rules?|rules?)[.!?\s]*$"
)
_FORGET_ONE_RE = re.compile(
    r"(?i)^(?:forget|remove|clear|disable)\s+(?:the\s+)?(?:trigger\s+|word\s+|rule\s+)?['\"]?([a-z0-9][a-z0-9\s-]{0,30})['\"]?[.!?\s]*$"
)

# Conditional trigger patterns (most specific first).
_COND_NEED_SAY_RE = re.compile(
    r"(?i)(?:,?\s*(?:and|et)\s+)?\bif\s+i\s+(?:ever\s+)?(?:need|want)\s+(?:a|an|some)?\s*"
    r"(?P<need>[a-z][a-z0-9\s-]{0,24}?)\s*,?\s*i(?:'ll|\s+will)\s+(?:just\s+)?say\s+"
    r"['\"]?(?P<trigger>[a-z][a-z0-9\s-]{0,24})['\"]?(?:[.!?]|(?=\s+(?:and|so|then|but)\b)|$)"
)
_COND_IF_SAY_DO_RE = re.compile(
    r"(?i)(?:,?\s*(?:and|et)\s+)?\b(?:if|when|whenever)\s+i\s+say\s+['\"]?(?P<trigger>[a-z][a-z0-9\s-]{0,24})['\"]?"
    r"\s*(?:,|\bthen\b|:|\s+then\s+)\s*(?P<action>[^.!?\n]{3,160})"
)

# Split-screen side clauses: "on the left side open wordle which I'll do" / "on the right side of my screen my email ..."
_USER_OWNED_SIDE_RE = re.compile(
    r"(?i)\bon\s+the\s+(?P<region>left|right)(?:\s+(?:side|half))?(?:\s+of\s+(?:my|the)\s+screen)?\s+"
    r"(?:open|put|place|keep|show|launch)?\s*(?P<target>[a-z0-9][a-z0-9\s.'-]{1,42}?)\s+"
    r"(?:(?:which|that)\s+i(?:'ll|\s+will)\s+(?:do|play|use|handle|edit|read|write|watch|fill|solve|review|work\s+on)"
    r"|for\s+me\s+to\s+(?:do|play|use|edit|read|write|watch|solve)|so\s+i\s+can\s+(?:play|do|use|edit|read|write|watch|solve))"
)
_SIDE_MENTION_RE = re.compile(
    r"(?i)\bon\s+the\s+(?P<region>left|right)(?:\s+(?:side|half))?(?:\s+of\s+(?:my|the)\s+screen)?\s+"
    r"(?:(?:open|put|place|show|launch)\s+)?(?P<target>[a-z0-9][a-z0-9\s.'-]{1,40}?)(?=\s+(?:and|which|that|so|while|if)\b|[,.!?]|$)"
)
_TRIGGER_WRAPPER_RE = re.compile(
    r"(?i)^(?:(?:hey|yo|ok|okay|please|can\s+you|could\s+you|give\s+me|i\s+need|need|get\s+me|show\s+me|tell\s+me)\s+)*"
    r"(?:a\s+|an\s+|one\s+|another\s+|the\s+)?(?P<core>[a-z0-9][a-z0-9\s-]{0,30}?)"
    r"(?:\s+(?:please|now|thanks|thank\s+you))?[.!?\s]*$"
)


def _clean_phrase(raw: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s-]", " ", raw.lower()).split())


def _opposite_region(region: Literal["left", "right"]) -> Literal["left", "right"]:
    return "right" if region == "left" else "left"


@dataclass(frozen=True, slots=True)
class WatchRule:
    """Session-scoped conditional voice trigger registered from user intent."""

    trigger_phrase: str
    instruction: str
    target_region: ScreenRegion | None = None
    target_hint: str = ""
    spoiler_free: bool = False
    prefer_vision: bool = True
    mode: Literal["qa", "task"] = "qa"
    created_at: float = 0.0


@dataclass(frozen=True, slots=True)
class CoWorkPlan:
    """Parsed split-screen co-work + conditional trigger plan extracted from one utterance."""

    immediate_goal: str
    user_region: Literal["left", "right"] | None = None
    agent_region: Literal["left", "right"] | None = None
    user_target: str = ""
    agent_target: str = ""
    draft_only: bool = False
    watch_rules: tuple[WatchRule, ...] = ()
    execution_guidance: str = ""

    @property
    def active(self) -> bool:
        return bool(self.user_region or self.watch_rules or self.draft_only)


class WatchRuleRegistry:
    """In-memory session registry for user-defined conditional voice triggers."""

    def __init__(self) -> None:
        self._rules: dict[str, WatchRule] = {}

    def register(self, rule: WatchRule) -> WatchRule:
        key = _clean_phrase(rule.trigger_phrase)
        if not key:
            raise ValueError("trigger_phrase must not be empty")
        stored = WatchRule(
            trigger_phrase=key,
            instruction=rule.instruction.strip(),
            target_region=rule.target_region,
            target_hint=rule.target_hint.strip(),
            spoiler_free=rule.spoiler_free,
            prefer_vision=rule.prefer_vision,
            mode=rule.mode,
            created_at=rule.created_at or time.monotonic(),
        )
        self._rules[key] = stored
        return stored

    def remove(self, trigger_phrase: str) -> bool:
        return self._rules.pop(_clean_phrase(trigger_phrase), None) is not None

    def clear(self) -> int:
        count = len(self._rules)
        self._rules.clear()
        return count

    def list_rules(self) -> list[WatchRule]:
        return list(self._rules.values())

    def match(self, utterance: str) -> WatchRule | None:
        """Match an utterance against registered triggers (exact or concise request wrapper)."""
        if not self._rules:
            return None
        cleaned = _clean_phrase(utterance)
        if not cleaned:
            return None
        if cleaned in self._rules:
            return self._rules[cleaned]
        # Allow polite wrappers like "give me a clue", "I need a clue", "clue please".
        if len(cleaned.split()) <= 7 and (m := _TRIGGER_WRAPPER_RE.match(utterance.strip())) is not None:
            core = _clean_phrase(m.group("core"))
            if core in self._rules:
                return self._rules[core]
        return None


def extract_cowork_and_triggers(utterance: str) -> CoWorkPlan:
    """Extract conditional WatchRules, split-screen user/agent ownership, and draft-only intent."""
    raw = " ".join(utterance.strip().split())
    if not raw:
        return CoWorkPlan(immediate_goal="")

    user_region: Literal["left", "right"] | None = None
    agent_region: Literal["left", "right"] | None = None
    user_target = ""
    agent_target = ""

    if (um := _USER_OWNED_SIDE_RE.search(raw)) is not None:
        reg_val = um.group("region").lower()
        user_region = "left" if reg_val == "left" else "right"
        agent_region = _opposite_region(user_region)
        user_target = " ".join(um.group("target").strip().split())

    for sm in _SIDE_MENTION_RE.finditer(raw):
        side = sm.group("region").lower()
        target = " ".join(sm.group("target").strip().split())
        if user_region is not None and side == agent_region and not agent_target:
            agent_target = target
        elif user_region is not None and side == user_region and not user_target:
            user_target = target

    rules: list[WatchRule] = []
    immediate = raw

    for m in list(_COND_NEED_SAY_RE.finditer(raw)):
        need = " ".join(m.group("need").strip().split())
        trig = _clean_phrase(m.group("trigger"))
        if not trig:
            continue
        spoiler_free = bool(_SPOILER_FREE_HINTS_RE.search(need) or _SPOILER_FREE_HINTS_RE.search(trig))
        region = user_region
        hint_target = user_target or "the user's active side of the screen"
        if spoiler_free:
            instr = (
                f"Inspect {hint_target}" + (f" on the {region} side of the screen" if region else "")
                + f" and give one concise, spoiler-free {need} based on the current visible board/state "
                "without revealing or spelling the final answer."
            )
        else:
            instr = (
                f"Inspect {hint_target}" + (f" on the {region} side of the screen" if region else "")
                + f" and help the user with: {need}."
            )
        rules.append(
            WatchRule(
                trigger_phrase=trig,
                instruction=instr,
                target_region=region,
                target_hint=user_target,
                spoiler_free=spoiler_free,
                prefer_vision=True,
                mode="qa",
            )
        )
        immediate = immediate.replace(m.group(0), " ")

    if not rules:
        for m in list(_COND_IF_SAY_DO_RE.finditer(raw)):
            trig = _clean_phrase(m.group("trigger"))
            action = " ".join(m.group("action").strip().split())
            if not trig or not action:
                continue
            spoiler_free = bool(_SPOILER_FREE_HINTS_RE.search(action) or _SPOILER_FREE_HINTS_RE.search(trig))
            reg: ScreenRegion | None = user_region
            if re.search(r"(?i)\bleft\b", action):
                reg = "left"
            elif re.search(r"(?i)\bright\b", action):
                reg = "right"
            is_qa = spoiler_free or bool(
                re.search(r"(?i)\b(?:tell|give|hint|clue|check|read|explain|summarize|what|status|look)\b", action)
            )
            rules.append(
                WatchRule(
                    trigger_phrase=trig,
                    instruction=action,
                    target_region=reg,
                    target_hint=user_target,
                    spoiler_free=spoiler_free,
                    prefer_vision=is_qa,
                    mode="qa" if is_qa else "task",
                )
            )
            immediate = immediate.replace(m.group(0), " ")

    immediate = re.sub(r"\s+", " ", immediate).strip(" ,.;")
    draft_only = bool(_DRAFT_ONLY_RE.search(raw))

    guidance_parts: list[str] = []
    if user_region and agent_region:
        guidance_parts.append(
            f"[CO-WORK MODE: Open/tile '{user_target or 'user window'}' on the {user_region} half "
            f"and '{agent_target or 'agent workspace'}' on the {agent_region} half. "
            f"Once the {user_region} half is open and tiled for the user, DO NOT click, type in, or steal focus from "
            f"the {user_region} half - work strictly inside the {agent_region} half.]"
        )
    if rules:
        names = ", ".join(f"'{r.trigger_phrase}'" for r in rules)
        guidance_parts.append(
            f"[REGISTERED VOICE TRIGGERS: {names} - do NOT execute these conditional triggers now; "
            "wait until the user explicitly speaks them.]"
        )
    if draft_only:
        guidance_parts.append(
            "[DRAFT-ONLY MODE: Compose and save replies as drafts in the user's Writing Voice with submit=false "
            "and is_destructive_ui=false. NEVER click Send.]"
        )

    return CoWorkPlan(
        immediate_goal=immediate or raw,
        user_region=user_region,
        agent_region=agent_region,
        user_target=user_target,
        agent_target=agent_target,
        draft_only=draft_only,
        watch_rules=tuple(rules),
        execution_guidance="\n".join(guidance_parts),
    )


def compute_user_zone(
    region: Literal["left", "right"], *, screen_width: float = 1920.0, screen_height: float = 1200.0
) -> tuple[float, float, float, float]:
    """Return `(x_min, y_min, x_max, y_max)` screen rectangle owned by the user in split-screen co-work."""
    mid = max(100.0, float(screen_width) / 2.0)
    h = max(100.0, float(screen_height))
    if region == "left":
        return (0.0, 0.0, mid, h)
    return (mid, 0.0, float(screen_width), h)


def _detect_screen_size() -> tuple[float, float]:
    import ctypes
    import sys

    if sys.platform == "darwin":
        try:
            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
            cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
            did = cg.CGMainDisplayID()
            w, h = int(cg.CGDisplayPixelsWide(did)), int(cg.CGDisplayPixelsHigh(did))
            if w > 0 and h > 0:
                return (float(w), float(h))
        except Exception:
            pass
    elif sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            w, h = int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return (float(w), float(h))
        except Exception:
            pass
    return (1920.0, 1200.0)


def extract_and_register_cowork(daemon: HeadlessDaemon, cleaned: str) -> tuple[str, CoWorkPlan | None]:
    """Register any conditional WatchRules and arm zone-scoped MouseGuard for split-screen co-work."""
    plan = extract_cowork_and_triggers(cleaned)
    if not plan.active:
        return (cleaned, None)
    for rule in plan.watch_rules:
        daemon.watch_rules.register(rule)
    if plan.watch_rules and daemon.speech_branch is not None:
        daemon.refresh_keyterms()
    daemon.active_cowork = plan
    if plan.user_region is not None and daemon.input_guard is not None:
        w, h = _detect_screen_size()
        daemon.input_guard.set_ignored_zone(compute_user_zone(plan.user_region, screen_width=w, screen_height=h))
    goal = plan.immediate_goal
    if plan.execution_guidance:
        goal = f"{goal}\n{plan.execution_guidance}"
    return (goal, plan)


def handle_watch_rule_precheck(
    daemon: HeadlessDaemon, text: str, trigger_source: TriggerSource, *, stt_ms: float = 0.0
) -> DispatchOutcome | None:
    """Intercept registered conditional triggers (e.g. 'clue') in < 1 ms without aborting background work."""
    raw = text.strip()
    if not raw or daemon.fsm.state in {DaemonState.DICTATING, DaemonState.AWAITING_CONFIRM, DaemonState.HELD}:
        return None

    if _CLEAR_TRIGGERS_RE.match(raw):
        removed = daemon.watch_rules.clear()
        daemon.active_cowork = None
        if daemon.input_guard is not None:
            daemon.input_guard.set_ignored_zone(None)
        msg = f"Cleared {removed} session trigger(s)" if removed else "No active session triggers"
        daemon._emit(ev.ActionResultEvent(action_id=f"trig-{int(time.time() * 1000)}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms)))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="watch_rule", message=msg)

    if (fm := _FORGET_ONE_RE.match(raw)) is not None and daemon.watch_rules.remove(fm.group(1)):
        msg = f"Forgot voice trigger '{_clean_phrase(fm.group(1))}'"
        daemon._emit(ev.ActionResultEvent(action_id=f"trig-{int(time.time() * 1000)}", status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms)))
        return DispatchOutcome(status="executed", state=daemon.fsm.state, tier="watch_rule", message=msg)

    rule = daemon.watch_rules.match(raw)
    if rule is None:
        return None

    started = time.perf_counter()
    probe: ContextProbe = daemon._build_probe(rule.instruction, trigger_source)
    if daemon.agent_loop is None:
        return DispatchOutcome(status="rejected", state=daemon.fsm.state, tier="watch_rule", message="No agent loop configured")

    if rule.mode == "qa":
        # Read-only sidecar Q&A: runs cleanly even while a background task is EXECUTING, without cancelling it.
        res = _dh.run_coro_sync(
            daemon.agent_loop.run_qa(
                rule.instruction,
                probe,
                region=rule.target_region,
                prefer_vision=rule.prefer_vision,
                spoiler_free=rule.spoiler_free,
                speaking_tts=True,
            )
        )
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
        if daemon.fsm.state == DaemonState.ARMED:
            daemon._emit(daemon.fsm.complete("watch_rule_qa"))
        daemon.latency_logger.log(stage="watch_rule_qa", utterance=raw, tier="watch_rule", total_ms=total_ms, stt_ms=stt_ms)
        return DispatchOutcome(
            status="executed" if res.status == "ok" else "rejected",
            state=daemon.fsm.state,
            tier="watch_rule",
            message=res.message,
            total_ms=total_ms,
        )

    # Task-mode watch rule: dispatch its expanded instruction cleanly.
    return daemon.on_utterance(rule.instruction, trigger_source, stt_ms=stt_ms)


__all__ = [
    "CoWorkPlan",
    "ScreenRegion",
    "WatchRule",
    "WatchRuleRegistry",
    "compute_user_zone",
    "extract_and_register_cowork",
    "extract_cowork_and_triggers",
    "handle_watch_rule_precheck",
]
