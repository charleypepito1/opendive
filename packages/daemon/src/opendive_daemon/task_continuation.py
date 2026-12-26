"""Resumable multi-step visual continuation, batch-sweep detection, and clean RED card formatting."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from opendive_daemon.fastpath_guards import decompose_multi_step_plan
from opendive_protocol.events import TriggerSource

DEFAULT_BATCH_MAX_STEPS = 72
DEFAULT_WALL_CLOCK_LIMIT_S = 0.0
MULTI_STEP_APPROVAL_TTL_MS = 180_000
MAX_CONTINUATION_HISTORY = 14
MAX_CONTINUATION_NOTES = 24

_BATCH_SWEEP_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:all|every)\s+(?:of\s+)?(?:my\s+|the\s+|these\s+|those\s+|new\s+|unread\s+|recent\s+|pending\s+|open\s+)*"
    r"(?:emails?|mails?|messages?|dms?|chats?|replies|notifications?|items?|tasks?|comments?|tickets?)"
    r"|(?:answer|reply\s+to|respond\s+to|check|clear|archive|process|handle|go\s+through|sort|organize)\s+"
    r"(?:all|every|each)\b"
    r"|go\s+through\s+(?:today'?s\s+|my\s+|the\s+)?(?:new|unread|recent|pending)\b"
    r"|draft\s+replies\b"
    r"|one\s+by\s+one"
    r"|each\s+(?:new\s+|unread\s+)?(?:email|mail|message|dm|chat|item)"
    r")"
)
_EMAIL_HINTS: tuple[str, ...] = ("mail", "gmail", "outlook", "spark", "thunderbird", "superhuman", "proton", "email", "inbox")
_CHAT_HINTS: tuple[str, ...] = ("discord", "messages", "slack", "whatsapp", "telegram", "teams", "messenger", "signal", "chat", "dm")
_DELETE_RE = re.compile(r"(?i)\b(?:delete|erase|wipe|remove|trash|purge|destroy)\b")
_PAY_RE = re.compile(r"(?i)\b(?:pay|checkout|purchase|buy\s+now|place\s+order|wire|transfer)\b")
_PUBLISH_RE = re.compile(r"(?i)\b(?:publish|post|tweet|share\s+publicly)\b")
_SEND_RE = re.compile(r"(?i)\b(?:send|reply|respond|message|mail|email)\b")
_SUBMIT_RE = re.compile(r"(?i)\b(?:submit|confirm|apply|save\s+changes)\b")


@dataclass(frozen=True, slots=True)
class VisualContinuationState:
    """Snapshot of a multi-step visual run paused for RED human approval."""

    goal: str
    plan_steps: tuple[str, ...] = ()
    plan_current_step: int = 1
    plan_llm_owned: bool = False
    working_memory_notes: tuple[str, ...] = ()
    history: tuple[str, ...] = ()
    steps_taken: int = 0
    max_steps: int = 28
    model_requests_used: int = 0
    max_model_requests: int = 0
    started_monotonic: float = 0.0
    wall_clock_limit_s: float = DEFAULT_WALL_CLOCK_LIMIT_S
    trigger_source: TriggerSource = TriggerSource.VOICE
    batch_goal: bool = False


def default_max_model_requests(max_steps: int, *, batch_goal: bool = False) -> int:
    """Compute NOCA-style carried-over LLM request budget (no arbitrary wall-clock timer)."""
    if batch_goal:
        return max(120, int(max_steps) * 2)
    return max(24, int(max_steps * 1.75))


def is_batch_or_long_multi_step_goal(goal: str) -> bool:
    """Return True for multi-item sweeps (e.g. 'answer all new emails') or 3+ clause plans."""
    first_line = (goal or "").split("\n", 1)[0].strip()
    if not first_line:
        return False
    if _BATCH_SWEEP_RE.search(first_line):
        return True
    return len(decompose_multi_step_plan(first_line)) >= 3


def should_continue_after_red(
    cont: VisualContinuationState | None,
    *,
    now_monotonic: float | None = None,
) -> bool:
    """Decide whether an approved RED step should resume the multi-step visual loop."""
    if cont is None or cont.steps_taken >= cont.max_steps:
        return False
    if cont.max_model_requests > 0 and cont.model_requests_used >= cont.max_model_requests:
        return False
    now = time.monotonic() if now_monotonic is None else now_monotonic
    if cont.wall_clock_limit_s > 0 and cont.started_monotonic > 0 and (now - cont.started_monotonic) >= cont.wall_clock_limit_s:
        return False
    if cont.batch_goal or is_batch_or_long_multi_step_goal(cont.goal):
        return True
    return len(cont.plan_steps) >= 2 and cont.plan_current_step < len(cont.plan_steps)


def advance_continuation(
    cont: VisualContinuationState,
    executed_summary: str,
) -> VisualContinuationState:
    """Record a verified approved RED action and advance plan progress for seamless resume."""
    clean = " ".join((executed_summary or "").split()).strip()[:200]
    hist = (*cont.history, f"[APPROVED & EXECUTED: {clean}]")[-MAX_CONTINUATION_HISTORY:]
    memo = f"Completed approved action: {clean}" if clean else ""
    notes = list(cont.working_memory_notes)
    if memo and memo.lower() not in {n.lower() for n in notes}:
        notes.append(memo)
    next_plan_step = cont.plan_current_step
    if cont.plan_steps and not cont.batch_goal and next_plan_step < len(cont.plan_steps):
        next_plan_step += 1
    return VisualContinuationState(
        goal=cont.goal,
        plan_steps=cont.plan_steps,
        plan_current_step=next_plan_step,
        plan_llm_owned=cont.plan_llm_owned,
        working_memory_notes=tuple(notes[-MAX_CONTINUATION_NOTES:]),
        history=hist,
        steps_taken=cont.steps_taken + 1,
        max_steps=cont.max_steps,
        model_requests_used=cont.model_requests_used,
        max_model_requests=cont.max_model_requests,
        started_monotonic=cont.started_monotonic,
        wall_clock_limit_s=cont.wall_clock_limit_s,
        trigger_source=cont.trigger_source,
        batch_goal=cont.batch_goal,
    )


def format_visual_red_summary(step: Any, *, active_app: str = "") -> tuple[str, str]:
    """Build a crisp human-readable (action_title, pending_change) pair for RED permission cards.

    Ensures the user sees both WHAT action is happening (e.g. 'Send message', 'Send email')
    and WHAT exact text is about to be sent - never dropping ``step.text`` behind ``step.label``.
    """
    action = str(getattr(step, "action", "") or "").strip().lower()
    label = " ".join(str(getattr(step, "label", "") or "").split()).strip()
    text = str(getattr(step, "text", "") or "").strip()
    submit = bool(getattr(step, "submit", False))
    hay = f"{active_app} {label}".lower()
    is_email = any(h in hay for h in _EMAIL_HINTS)
    is_chat = any(h in hay for h in _CHAT_HINTS)

    if action == "type":
        if is_email:
            title = "Send email" if submit else "Write email"
        elif is_chat or _SEND_RE.search(label):
            title = "Send message"
        elif submit:
            title = "Submit"
        else:
            title = "Type text"
        if text:
            return (title, f'{title}: "{text}"')
        return (title, f"{title} ({label})" if label else title)

    if action == "press" and text.lower() in {"enter", "return"}:
        title = "Send email" if is_email else ("Send message" if is_chat or _SEND_RE.search(label) else "Submit")
        return (title, f"{title}: {label}" if label else title)

    if _DELETE_RE.search(label):
        title = "Delete"
    elif _PAY_RE.search(label):
        title = "Complete payment"
    elif _PUBLISH_RE.search(label):
        title = "Publish"
    elif _SEND_RE.search(label):
        title = "Send email" if is_email else "Send message"
    elif _SUBMIT_RE.search(label):
        title = "Submit"
    else:
        title = "Approve action"

    detail = text or label
    if detail and detail.lower() != title.lower():
        return (title, f"{title}: {detail}")
    return (title, title)


__all__ = [
    "DEFAULT_BATCH_MAX_STEPS",
    "DEFAULT_WALL_CLOCK_LIMIT_S",
    "MULTI_STEP_APPROVAL_TTL_MS",
    "VisualContinuationState",
    "advance_continuation",
    "default_max_model_requests",
    "format_visual_red_summary",
    "is_batch_or_long_multi_step_goal",
    "should_continue_after_red",
]
