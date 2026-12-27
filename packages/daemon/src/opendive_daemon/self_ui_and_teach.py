"""Self-aware HUD customization fallback and interactive 'Teach me' memory loop."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_os.browser_prefs import (
    clear_preferred_browser,
    parse_browser_preference_utterance,
    save_preferred_browser,
)
from opendive_os.tab_switcher import surface_macos_browser
from opendive_protocol import events as ev
from opendive_protocol.events import DaemonState, ExecutionTier
from opendive_protocol.overlay_prefs import OverlayPrefs

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_SELF_UI_NOUN_RE = re.compile(
    r"\b(?:your\s+(?:hud|pill|bar|orb|star|dot|overlay|ui|style|theme|look|appearance|size|position|cursor|pointer|voice|answers?)|"
    r"(?:the\s+)?(?:hud|overlay)\s+(?:style|theme|size|position|look|settings?)|"
    r"(?:less\s+(?:invasive|intrusive|distracting|annoying|obvious|big)|more\s+minimal)\b|"
    r"what\s+styles?\s+(?:do\s+you\s+have|are\s+there)|"
    r"change\s+your\s+(?:style|theme|look|size|position|hud)|"
    r"resize\s+(?:your\s+|the\s+)?(?:hud|pill|bar|overlay|yourself)|"
    r"customize\s+(?:your\s+)?(?:hud|yourself|overlay))\b",
    re.IGNORECASE,
)

_TEACH_TRIGGER_RE = re.compile(
    r"^(?:teach\s+me|let\s+me\s+teach\s+you|i'?ll\s+teach\s+you|teach\s+you|show\s+you\s+how|use\s+teach\s+mode)[.!?\s]*$",
    re.IGNORECASE,
)

_TEACH_INLINE_RE = re.compile(
    r"^(?:remember\s+that|remember:|next\s+time(?:\s+i\s+say)?|when\s+i\s+say)\s+(.+)$",
    re.IGNORECASE,
)

_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "to", "in", "on", "of", "for", "and", "or", "is", "it", "my", "your",
    "can", "you", "please", "could", "would", "just", "this", "that", "do", "me", "i",
})


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in _STOP_WORDS}


def is_self_ui_utterance(utterance: str) -> bool:
    """Return True when the user is talking about OpenDive's own HUD/style/size/position."""
    return bool(_SELF_UI_NOUN_RE.search((utterance or "").strip()))


def is_teach_trigger(utterance: str) -> bool:
    """Return True when the user selects or speaks the 'Teach me' recovery option."""
    return bool(_TEACH_TRIGGER_RE.match((utterance or "").strip()))


def ensure_teach_option(options: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Always include 'Teach me' as a recovery choice on ask_user cards (max 4 options)."""
    cleaned = [o.strip() for o in options if o and o.strip()]
    if any(o.lower() == "teach me" for o in cleaned):
        return tuple(cleaned[:4])
    return tuple([*cleaned[:3], "Teach me"])


def is_system1_inability_refusal(message: str) -> bool:
    """Detect 0-image System-1 'I cannot do that' refusals that should escalate to Vision."""
    low = (message or "").strip().lower()
    return any(
        tok in low
        for tok in (
            "cannot ", "can't ", "unable to", "don't have", "do not have",
            "only move", "not able to", "not possible", "can only ",
        )
    )


@dataclass(frozen=True, slots=True)
class TaughtLesson:
    """Persistent user-taught instruction retrieved on matching future goals."""

    app_id: str
    goal: str
    instruction: str
    created_at: float


class TaughtMemoryStore:
    """Lightweight JSON store of user-taught tips keyed by app and goal keywords."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lessons: list[TaughtLesson] = []
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.path is None or not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw[-64:]:
                    if isinstance(item, dict) and item.get("instruction"):
                        self._lessons.append(
                            TaughtLesson(
                                app_id=str(item.get("app_id", "")),
                                goal=str(item.get("goal", "")),
                                instruction=str(item.get("instruction", "")),
                                created_at=float(item.get("created_at", 0.0)),
                            )
                        )
        except Exception:
            return

    def add(self, *, app_id: str, goal: str, instruction: str) -> TaughtLesson:
        self._load()
        lesson = TaughtLesson(
            app_id=(app_id or "").strip().lower(),
            goal=goal.strip()[:140],
            instruction=instruction.strip()[:260],
            created_at=time.time(),
        )
        self._lessons.append(lesson)
        self._lessons = self._lessons[-64:]
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                payload = [
                    {
                        "app_id": item.app_id,
                        "goal": item.goal,
                        "instruction": item.instruction,
                        "created_at": item.created_at,
                    }
                    for item in self._lessons
                ]
                self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception:
                pass
        return lesson

    def find_relevant(self, utterance: str, *, app_id: str = "", limit: int = 3) -> list[str]:
        self._load()
        if not self._lessons:
            return []
        u_kw = _keywords(utterance)
        norm_app = (app_id or "").strip().lower()
        scored: list[tuple[float, str]] = []
        for lesson in reversed(self._lessons):
            l_kw = _keywords(lesson.goal) | _keywords(lesson.instruction)
            overlap = len(u_kw & l_kw)
            same_app = bool(norm_app and lesson.app_id and norm_app == lesson.app_id)
            if overlap == 0 and not same_app:
                continue
            score = float(overlap) + (0.75 if same_app else 0.0)
            if overlap >= 1 or (same_app and not lesson.goal):
                scored.append((score, f"User taught ({lesson.goal or 'general'}): {lesson.instruction}"))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [note for _, note in scored[:limit]]


def resolve_taught_store_path(daemon: HeadlessDaemon) -> Path | None:
    """Resolve an isolated per-config taught-notes path without touching real HOME in tests."""
    cfg_path = getattr(daemon, "config_path", None)
    if cfg_path is not None:
        return Path(cfg_path).parent / "skills" / "taught_notes.json"
    lr = getattr(daemon, "learning_runtime", None)
    if lr is not None and getattr(lr, "skills_dir", None) is not None:
        return Path(lr.skills_dir) / "taught_notes.json"
    return None


def try_dispatch_self_ui_or_teach(
    daemon: HeadlessDaemon,
    cleaned: str,
    probe: Any,
    *,
    stt_ms: float,
    t_route: float,
    started: float,
) -> DispatchOutcome | None:
    """Handle open-ended HUD style/resize questions and inline 'remember that...' lessons."""
    from opendive_daemon.headless import PendingQuestion

    # 0. Natural browser preference / correction ("not Safari, use Brave", "always use Chrome", "use my system default browser").
    if (bpref := parse_browser_preference_utterance(cleaned)) is not None:
        cfg_path = getattr(daemon, "config_path", None)
        prefs_path = (Path(cfg_path).parent / "user_prefs.json") if cfg_path is not None else None
        action_kind, spec = bpref
        if action_kind == "reset":
            resolved = clear_preferred_browser(prefs_path=prefs_path)
            msg = f"Switched back to your system default browser ({resolved.name})"
        else:
            assert spec is not None
            resolved = save_preferred_browser(spec.name, prefs_path=prefs_path)
            if resolved.bundle_id:
                surface_macos_browser(resolved.bundle_id)
            elif (adapter := getattr(daemon, "adapter", None)) is not None:
                adapter.focus_app(resolved.name)
            msg = f"Saved {resolved.name} as your preferred browser - I'll use it from now on"
        aid = f"bpref-{uuid4().hex[:8]}"
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
        if daemon.fsm.state != DaemonState.IDLE:
            daemon._emit(daemon.fsm.complete("browser_pref_saved"))
        daemon._emit(ev.Tier0FlashEvent(command=cleaned, action_summary=msg, latency_ms=max(0.0, total_ms)))
        daemon._emit(ev.ActionResultEvent(action_id=aid, status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, total_ms)))
        daemon.recent_actions.append(msg)
        return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.TIER0.value, message=msg, total_ms=total_ms)

    # 1. Inline persistent teaching ("remember that when I say X, do Y").
    if m := _TEACH_INLINE_RE.match(cleaned.strip()):
        instruction = m.group(1).strip()
        daemon.taught_memory.add(app_id=getattr(probe, "active_app", "") or "", goal="", instruction=instruction)
        msg = f"Got it, I'll remember: {instruction[:90]}"
        aid = f"teach-{uuid4().hex[:8]}"
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
        if daemon.fsm.state != DaemonState.IDLE:
            daemon._emit(daemon.fsm.complete("taught_memory_saved"))
        daemon._emit(ev.Tier0FlashEvent(command=cleaned, action_summary=msg, latency_ms=max(0.0, total_ms)))
        daemon._emit(ev.ActionResultEvent(action_id=aid, status="ok", message=msg, tier=ExecutionTier.TIER0, latency_ms=max(0.0, total_ms)))
        daemon.recent_actions.append(msg)
        return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.TIER0.value, message=msg, total_ms=total_ms)

    # 2. Open-ended self-UI question/request that didn't hit a specific Tier-0 regex (e.g. "what styles do you have?").
    if not is_self_ui_utterance(cleaned):
        return None
    prefs: OverlayPrefs = daemon.config.overlay.prefs
    low = cleaned.lower()
    if any(w in low for w in ("invasive", "intrusive", "distracting", "annoying", "clutter", "subtle", "minimal")):
        question = (
            f"Want a less invasive HUD? Current: {prefs.hud_theme} ({prefs.hud_form}, {int(prefs.hud_scale * 100)}%). "
            "Pick an option:"
        )
        options = ("Switch to Precision Rail", "Turn into a dot", "Make HUD smaller", "Move HUD to bottom")
    elif any(w in low for w in ("size", "resize", "big", "small", "shrink", "grow")):
        question = (
            f"Current HUD scale is {int(prefs.hud_scale * 100)}% ({prefs.hud_theme} / {prefs.hud_form}). "
            "Pick a change or tell me what you want:"
        )
        options = ("Make HUD smaller", "Make HUD bigger", "Turn into a dot", "Move HUD to bottom")
    elif any(w in low for w in ("move", "position", "dock", "where", "place", "corner")):
        question = f"Current HUD position is {prefs.hud_anchor}. Where should I move it?"
        options = ("Move HUD to bottom", "Move HUD to top", "Follow my cursor", "Put HUD here")
    else:
        question = (
            f"Active HUD: {prefs.hud_theme} ({prefs.hud_form}, {int(prefs.hud_scale * 100)}%). "
            "You can switch presets or describe any size, shape, or position:"
        )
        options = ("Switch to Precision Rail", "Switch to Ambient Orb", "Turn into a dot and follow my cursor", "Make HUD smaller")

    aid = f"ui-{uuid4().hex[:8]}"
    total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
    daemon._pending_question = PendingQuestion(
        original_goal=cleaned, question=question, options=options, asked_at=time.monotonic(), mode="self_ui",
    )
    if daemon.fsm.state != DaemonState.IDLE:
        daemon._emit(daemon.fsm.complete("ask_user"))
    daemon._emit(ev.QaAnswerEvent(query=f"HUD · {cleaned}", answer=question, citations=list(options), source="general", speaking_tts=False))
    daemon.recent_actions.append(question)
    return DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.TIER0.value, message=question, total_ms=total_ms)


def resolve_pending_question_reply(
    daemon: HeadlessDaemon,
    pq: Any,
    cleaned: str,
    probe: Any,
    *,
    stt_ms: float,
    started: float,
) -> tuple[DispatchOutcome | None, str, bool]:
    """Handle replies to ask_user, self_ui, and interactive 'Teach me' prompts."""
    from opendive_daemon.headless import PendingQuestion

    mode = getattr(pq, "mode", "clarify")
    # 1. Self-UI menu choice -> let normal Tier-0 overlay_prefs_voice execute the chosen preset directly!
    if mode == "self_ui":
        return (None, cleaned, False)

    # 2. User clicked or spoke "Teach me" -> ask them to explain how they want the goal done.
    if mode != "teach" and is_teach_trigger(cleaned):
        prompt = f"Got it! Tell me how to do '{pq.original_goal}' and I will run it with full Vision and remember it."
        daemon._pending_question = PendingQuestion(
            original_goal=pq.original_goal, question=prompt, options=(), asked_at=time.monotonic(), mode="teach",
        )
        total_ms = stt_ms + (time.perf_counter() - started) * 1000.0
        if daemon.fsm.state != DaemonState.IDLE:
            daemon._emit(daemon.fsm.complete("ask_user"))
        daemon._emit(ev.QaAnswerEvent(query=f"Teach me · {pq.original_goal}", answer=prompt, citations=[], source="general", speaking_tts=False))
        aid = f"teach-{uuid4().hex[:8]}"
        return (DispatchOutcome(status="executed", state=daemon.fsm.state, action_id=aid, tier=ExecutionTier.TIER0.value, message=prompt, total_ms=total_ms), cleaned, True)

    # 3. User just explained how to do it in Teach mode -> persist lesson + force verified Vision retry!
    if mode == "teach":
        daemon.taught_memory.add(
            app_id=getattr(probe, "active_app", "") or "",
            goal=pq.original_goal,
            instruction=cleaned,
        )
        taught_goal = (
            f"[RETRY: USER TAUGHT HOW TO DO THIS: {cleaned}. Follow the user's exact instruction using live Vision, "
            f"verify visually that it worked, and finish cleanly.]\nGoal: {pq.original_goal}"
        )
        return (None, taught_goal, True)

    # 4. If user replied with a direct tab-switch fastpath ("switch tab", "the other tab"), run it directly.
    from opendive_router.parametric_fastpath import match_parametric

    direct_plan = match_parametric(cleaned, trigger_source=getattr(probe, "trigger_source", ev.TriggerSource.VOICE))
    if direct_plan is not None and direct_plan.steps:
        cmd = str(direct_plan.steps[0].params.get("command") or "")
        if cmd in {"next_tab", "prev_tab", "focus_tab"}:
            return (None, cleaned, False)

    # 5. Standard clarification answer.
    return (None, f"{pq.original_goal} (Clarification - Assistant asked: {pq.question} | User answered: {cleaned})", True)


__all__ = [
    "TaughtLesson",
    "TaughtMemoryStore",
    "ensure_teach_option",
    "is_self_ui_utterance",
    "is_system1_inability_refusal",
    "is_teach_trigger",
    "resolve_pending_question_reply",
    "resolve_taught_store_path",
    "try_dispatch_self_ui_or_teach",
]
