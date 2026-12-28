"""NOCA-inspired deterministic computer-use harness controls (clean-room Apache-2.0).

Implements four external runtime controls adapted from NVIDIA/NOCA for OpenDive's
sub-second RAM-only Vision loop:
1. Local zero-mutation ``zoom`` crop on retained RAM screenshots with exact coordinate mapping.
2. Compact step ledger keeping multi-step planner prompts bounded across steps 4..N.
3. Versioned ``state_id`` observation binding rejecting stale actions if focus shifts mid-inference.
4. Lightweight evidence-gated completion vetoing premature ``done`` after zero-change actions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from opendive_daemon.fastpath_guards import decompose_multi_step_plan
from opendive_daemon.vision_zoom import (
    DEFAULT_ZOOM_SPAN_PX,
    MAX_ZOOM_SPAN_PX,
    MIN_ZOOM_SPAN_PX,
    build_local_zoom_frame,
    handle_zoom_action,
    resolve_local_zoom_step,
)
from opendive_protocol.events import ScreenRect

MAX_LEDGER_RECENT = 3
MAX_LEDGER_ENTRY_CHARS = 220
MAX_IDENTICAL_REPEATS = 2

_STATE_BOUND_ACTIONS: frozenset[str] = frozenset(
    {"click", "double_click", "right_click", "drag", "type", "press"}
)
_NAV_DEFER_DONE_ACTIONS: frozenset[str] = frozenset(
    {"open_url", "open_app", "focus_app", "focus_tab"}
)
SELF_EVIDENT_ACTIONS: frozenset[str] = frozenset(
    {"move", "open_app", "focus_app", "focus_tab", "window_manage", "read_clipboard", "remember", "research", "run_cli", "scroll", "slow_scroll"}
)


def _canon_app_target(raw: str) -> str:
    s = " ".join(raw.strip().lower().removesuffix(".app").split())
    for suffix in (" browser", " desktop", " app"):
        if s.endswith(suffix) and len(s) > len(suffix) + 1:
            s = s[: -len(suffix)].strip()
    return s.removeprefix("google ").strip() or s


def action_signature(step: Any, logical_xy: tuple[float, float] | None = None) -> str:
    """Build a canonical signature for stuck-loop detection (buckets nearby clicks/types by 40 px)."""
    act = str(getattr(step, "action", "") or "").strip().lower()
    if act in {"click", "double_click", "right_click"} and logical_xy is not None:
        return f"{act}@{round(logical_xy[0] / 40.0)}:{round(logical_xy[1] / 40.0)}"
    if act == "type":
        return f"type@{round(logical_xy[0] / 80.0)}:{round(logical_xy[1] / 80.0)}" if logical_xy is not None else "type:focused"
    if act in {"scroll", "slow_scroll"}:
        return f"{act}:{str(getattr(step, 'direction', '') or 'down').strip().lower()}"
    target = " ".join(str(getattr(step, "text", None) or getattr(step, "label", None) or "").strip().lower().split())
    if act in {"focus_app", "open_app"}:
        return f"{act}:{_canon_app_target(target)[:80]}"
    return f"{act}:{target[:120]}"


def _pivot_guidance(action: str, label: str) -> str:
    act, desc = action.strip().lower(), (f"{action.strip().lower()} '{label}'" if label else action.strip().lower())
    if act == "open_url":
        return f"[STRATEGY PIVOT: {desc} already ran {MAX_IDENTICAL_REPEATS} times without bringing the page to screen. Do NOT emit open_url again! Switch strategy now: focus_app('Brave Browser'/'Chrome'/'Safari'), press cmd+l (or ctrl+l on Windows) and type the URL with submit=true, focus_tab, or ask_user.]"
    if act == "type":
        return f"[STRATEGY PIVOT: typing at this field already ran {MAX_IDENTICAL_REPEATS} times with zero text appearing on screen. Do NOT emit type at the same spot again! Focus the target app first, click directly inside an editable text area (or press cmd+n / cmd+l / tab to create/focus an editor), or ask_user.]"
    if act in {"click", "double_click", "right_click"}:
        return f"[STRATEGY PIVOT: {desc} at the same spot already ran {MAX_IDENTICAL_REPEATS} times without progress. Do NOT click the same spot again and do NOT loop focus_app if the target app is already active! Try zoom to inspect exact pixels, a keyboard shortcut, scroll, or a different element.]"
    if act in {"open_app", "focus_app", "focus_tab"}:
        return f"[STRATEGY PIVOT: {desc} already ran without helping - the app is already focused or unavailable. Do NOT call focus_app/open_app again! Interact directly with the visible screen (click, zoom, type, press) or emit ask_user.]"
    return f"[STRATEGY PIVOT: {desc} already ran {MAX_IDENTICAL_REPEATS} times without progress. Do NOT repeat the same action! Try a completely different approach or emit ask_user.]"


class AgentWorkingMemory:
    """Persistent task-scoped scratchpad surviving app switches, scrolls, and ledger truncation."""

    MAX_CHARS = 2400

    def __init__(self) -> None:
        self._notes: list[str] = []
        self._seen: set[str] = set()

    @property
    def notes(self) -> tuple[str, ...]:
        return tuple(self._notes)

    def add(self, text: str, *, source_app: str = "") -> bool:
        lines = [" ".join(ln.strip().split()) for ln in (text or "").splitlines() if ln.strip()]
        cleaned = "; ".join(lines)
        if not cleaned:
            return False
        key = cleaned.lower()
        if key in self._seen:
            return False
        self._seen.add(key)
        prefix = f"[{source_app.strip()}] " if source_app and source_app.strip() else ""
        self._notes.append(f"{prefix}{cleaned}")
        while len(" | ".join(self._notes)) > self.MAX_CHARS and len(self._notes) > 1:
            self._notes.pop(0)
        return True

    def render_banner(self) -> str | None:
        if not self._notes:
            return None
        body = " | ".join(self._notes)[:self.MAX_CHARS]
        return f"[WORKING MEMORY (persists across apps & scrolls): {body}]"


class MultiStepPlanTracker:
    """Explicit NOCA-style plan checklist preventing premature ``done`` on compound goals."""

    def __init__(self, steps: Sequence[str] = ()) -> None:
        self.steps: tuple[str, ...] = tuple(s.strip() for s in steps if s and s.strip())
        self.current_step: int = 1
        self.llm_owned: bool = False

    @classmethod
    def from_goal(cls, goal: str) -> MultiStepPlanTracker:
        first_line = (goal or "").split("\n", 1)[0].strip()
        return cls(decompose_multi_step_plan(first_line))

    @property
    def is_multi_step(self) -> bool:
        return len(self.steps) >= 2

    def adopt_llm_plan(self, plan: Sequence[str] = (), active_step: int | None = None) -> None:
        cleaned = tuple(" ".join(s.strip().split())[:180] for s in plan if s and s.strip())[:10]
        if len(cleaned) >= 2:
            self.steps = cleaned
            self.llm_owned = True
            self.current_step = max(1, min(self.current_step, len(self.steps)))
        if active_step is not None and self.steps:
            self.current_step = max(1, min(int(active_step), len(self.steps)))

    def render_plan_banner(self) -> str | None:
        if not self.is_multi_step:
            return None
        if self.llm_owned or self.current_step > 1:
            items = [
                f"{idx}. [{'x' if idx < self.current_step else '>' if idx == self.current_step else ' '}] {step}"
                for idx, step in enumerate(self.steps, start=1)
            ]
            hdr = f"step {self.current_step}/{len(self.steps)}"
        else:
            items = [f"{idx}. {step}" for idx, step in enumerate(self.steps, start=1)]
            hdr = f"{len(self.steps)} steps"
        return (
            f"[MULTI-STEP PLAN ({hdr}): {' | '.join(items)} - "
            "Follow ALL steps in order. Do NOT emit action='done' until EVERY step is visibly complete on screen.]"
        )

    def inject_into_history(
        self, history: list[str], *, working_memory: AgentWorkingMemory | None = None
    ) -> list[str]:
        banners = [b for b in (self.render_plan_banner(), working_memory.render_banner() if working_memory else None) if b]
        return [*banners, *history] if banners else history

    def format_hud_detail(self, step_index: int) -> str | None:
        if not self.is_multi_step:
            return None
        raw_idx = self.current_step if self.llm_owned else step_index
        idx = max(1, min(raw_idx, len(self.steps)))
        return f"Plan {idx}/{len(self.steps)} · {self.steps[idx - 1][:56]}"

    def check_premature_batch_done(
        self, *, step_index: int, max_steps: int, prior_batch_actions: Sequence[str],
        reported_plan_step: int | None = None,
    ) -> str | None:
        """Defer trailing ``done`` when remaining plan steps still need a fresh screen."""
        if not self.is_multi_step or step_index >= max_steps:
            return None
        if reported_plan_step is not None and reported_plan_step < len(self.steps):
            return (
                f"[PLAN GATE: currently on plan step {reported_plan_step}/{len(self.steps)}; "
                "finish all remaining plan steps before declaring done]"
            )
        if not prior_batch_actions:
            return None
        if any(act in _NAV_DEFER_DONE_ACTIONS for act in prior_batch_actions):
            return (
                "[PLAN GATE: navigation just ran in this batch; inspect the newly loaded page/app "
                "and finish remaining plan steps before declaring done]"
            )
        if step_index == 1 and len(prior_batch_actions) < len(self.steps):
            return (
                f"[PLAN GATE: only completed {len(prior_batch_actions)}/{len(self.steps)} plan step(s) on step 1; "
                "inspect the updated screen and complete all remaining plan steps before declaring done]"
            )
        return None


@dataclass(frozen=True, slots=True)
class ObservationStateToken:
    """Versioned observation snapshot identity bound to every planned UI action."""

    state_id: str
    step_index: int
    active_app: str
    window_title: str
    gbuffer_purge_gen: int
    bounds: ScreenRect


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """Compact structured record of one executed step and its observed evidence."""

    step_index: int
    obs_id: str
    action: str
    label: str
    outcome: str
    changed: bool
    major_jump: bool
    sig: str = ""


class CompactStepLedger:
    """Bounded step ledger preventing prompt bloat on multi-step visual runs."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._evidence_vetoes: int = 0
        self._has_verified_effect: bool = False
        self._has_unverified_mutating_step: bool = False
        self._sig_counts: dict[str, int] = {}

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def has_verified_effect(self) -> bool:
        return self._has_verified_effect

    def check_repeated_action_pivot(
        self, step: Any, logical_xy: tuple[float, float] | None = None
    ) -> str | None:
        """Allow up to 2 attempts of the same action; block the 3rd and force a strategy pivot."""
        sig = action_signature(step, logical_xy)
        if not sig or self._sig_counts.get(sig, 0) < MAX_IDENTICAL_REPEATS:
            return None
        act = str(getattr(step, "action", "") or "")
        lbl = str(getattr(step, "text", None) or getattr(step, "label", None) or "")[:80]
        return _pivot_guidance(act, lbl)

    def record(
        self, *, step_index: int, obs_id: str, action: str, label: str, outcome: str,
        changed: bool, major_jump: bool = False, sig: str = "",
    ) -> LedgerEntry:
        clean_outcome = " ".join((outcome or "").split())[:MAX_LEDGER_ENTRY_CHARS]
        entry = LedgerEntry(step_index, obs_id, action, (label or "")[:80], clean_outcome, bool(changed), bool(major_jump), sig)
        self._entries.append(entry)
        if sig:
            already_focused = action == "focus_app" and "already focused" in clean_outcome.lower()
            if already_focused:
                # Immediately trip the pivot lockout on any second redundant focus_app for the same app.
                self._sig_counts[sig] = max(MAX_IDENTICAL_REPEATS, self._sig_counts.get(sig, 0) + 1)
            elif (not changed and not major_jump) or action in {"open_url", "focus_app"}:
                self._sig_counts[sig] = self._sig_counts.get(sig, 0) + 1
            else:
                self._sig_counts.pop(sig, None)
        if major_jump or (changed and action in _NAV_DEFER_DONE_ACTIONS):
            # Preserve open_url and focus_app counts across switches so alternating focus_app can never loop forever.
            keep = {k: v for k, v in self._sig_counts.items() if k.startswith(("open_url:", "focus_app:"))}
            self._sig_counts.clear()
            self._sig_counts.update(keep)
        elif changed and action in {"click", "double_click", "press"}:
            # Focusing a new input/shortcut resets stale typing-field lockouts.
            for k in [key for key in self._sig_counts if key.startswith("type")]:
                self._sig_counts.pop(k, None)
        if changed or major_jump or action in SELF_EVIDENT_ACTIONS:
            self._has_verified_effect = True
            self._has_unverified_mutating_step = False
        elif action in _STATE_BOUND_ACTIONS or action == "open_url":
            self._has_unverified_mutating_step = True
        return entry

    def render_history(self, fallback_history: list[str]) -> list[str]:
        """Render a compact planner history: summary of older steps + last 3 full entries + active pivots."""
        if len(self._entries) <= MAX_LEDGER_RECENT:
            return list(fallback_history)
        older = self._entries[:-MAX_LEDGER_RECENT]
        recent = self._entries[-MAX_LEDGER_RECENT:]
        older_tags = [
            f"s{e.step_index}:{e.action}({e.label or 'ok'}{'!' if e.major_jump else '+' if e.changed else '~'})"
            for e in older
        ]
        summary = f"[Ledger steps 1..{older[-1].step_index}]: " + "; ".join(older_tags)
        lines = [summary[:MAX_LEDGER_ENTRY_CHARS]]
        for e in recent:
            tag = "VERIFIED" if (e.changed or e.major_jump) else "NO_CHANGE"
            lines.append(f"[{e.obs_id} {tag}] {e.outcome}"[:MAX_LEDGER_ENTRY_CHARS])
        for note in fallback_history[-4:]:
            if note.startswith(
                (
                    "[STRATEGY PIVOT:",
                    "[SCREEN DIAGNOSIS:",
                    "[ENTER DID NOT SUBMIT:",
                    "[ASSESSOR VETO:",
                    "[EVIDENCE GATE:",
                    "[PLAN GATE:",
                    "[BRAIN REPLAN:",
                )
            ) and note not in lines:
                lines.append(note)
        return lines

    def check_done_evidence(self, *, step_index: int, max_steps: int) -> str | None:
        """Veto premature ``done`` once if the last mutating action had zero verified visual change."""
        if (
            self._has_unverified_mutating_step
            and self._evidence_vetoes < 1
            and step_index < max_steps
        ):
            self._evidence_vetoes += 1
            return (
                "[EVIDENCE GATE: previous action produced no verified visual change; "
                "inspect the live screen, zoom or retry before declaring done]"
            )
        return None


def capture_state_token(
    *,
    step_index: int,
    adapter: Any | None,
    fallback_app: str,
    desktop_gbuffer: Any | None,
    bounds: ScreenRect,
) -> ObservationStateToken:
    """Create a versioned ``state_id`` capturing current foreground window and G-Buffer generation."""
    app_name = (fallback_app or "").strip()
    win_title = ""
    if adapter is not None:
        try:
            win = adapter.get_active_window()
            live_app = str(getattr(win, "app_name", "") or "").strip()
            if live_app and "opendive" not in live_app.lower():
                app_name = live_app
                win_title = str(getattr(win, "window_title", "") or "").strip()
        except Exception:
            pass
    purge_gen = int(getattr(desktop_gbuffer, "purge_generation", 0) or 0) if desktop_gbuffer is not None else 0
    return ObservationStateToken(
        state_id=f"obs-{step_index}-g{purge_gen}",
        step_index=step_index,
        active_app=app_name,
        window_title=win_title,
        gbuffer_purge_gen=purge_gen,
        bounds=bounds,
    )


def verify_state_token_fresh(
    token: ObservationStateToken,
    *,
    action: str,
    adapter: Any | None,
    desktop_gbuffer: Any | None,
    prior_batch_shifted_focus: bool = False,
) -> str | None:
    """Reject stale mutating actions if foreground app changed or Blindfold purged mid-inference."""
    if action not in _STATE_BOUND_ACTIONS or prior_batch_shifted_focus:
        return None
    if desktop_gbuffer is not None:
        live_gen = int(getattr(desktop_gbuffer, "purge_generation", 0) or 0)
        if live_gen != token.gbuffer_purge_gen:
            return f"[STALE STATE {token.state_id}: privacy/buffer generation changed - re-observing]"
    if adapter is not None and token.active_app:
        try:
            win = adapter.get_active_window()
            live_app = str(getattr(win, "app_name", "") or "").strip()
        except Exception:
            live_app = ""
        if (
            live_app
            and "opendive" not in live_app.lower()
            and live_app.lower() != token.active_app.lower()
        ):
            return f"[STALE STATE {token.state_id}: foreground shifted from {token.active_app} to {live_app} - re-observing]"
    return None


__all__ = [
    "DEFAULT_ZOOM_SPAN_PX",
    "MAX_IDENTICAL_REPEATS",
    "MAX_ZOOM_SPAN_PX",
    "MIN_ZOOM_SPAN_PX",
    "SELF_EVIDENT_ACTIONS",
    "AgentWorkingMemory",
    "CompactStepLedger",
    "LedgerEntry",
    "MultiStepPlanTracker",
    "ObservationStateToken",
    "action_signature",
    "build_local_zoom_frame",
    "capture_state_token",
    "handle_zoom_action",
    "resolve_local_zoom_step",
    "verify_state_token_fresh",
]
