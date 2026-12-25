"""NOCA-inspired deterministic computer-use harness controls (clean-room Apache-2.0).

Implements four external runtime controls adapted from NVIDIA/NOCA for OpenDive's
sub-second RAM-only Vision loop:
1. Local zero-mutation ``zoom`` crop on retained RAM screenshots with exact coordinate mapping.
2. Compact step ledger keeping multi-step planner prompts bounded across steps 4..N.
3. Versioned ``state_id`` observation binding rejecting stale actions if focus shifts mid-inference.
4. Lightweight evidence-gated completion vetoing premature ``done`` after zero-change actions.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from opendive_daemon.fastpath_guards import decompose_multi_step_plan
from opendive_mcp import vision_helpers as _vh
from opendive_mcp import vision_tier3 as _vt
from opendive_protocol.events import ScreenRect

MAX_LEDGER_RECENT = 3
MAX_LEDGER_ENTRY_CHARS = 220
MAX_IDENTICAL_REPEATS = 2
DEFAULT_ZOOM_SPAN_PX = 320
MIN_ZOOM_SPAN_PX = 140
MAX_ZOOM_SPAN_PX = 960

_STATE_BOUND_ACTIONS: frozenset[str] = frozenset(
    {"click", "double_click", "right_click", "drag", "type", "press"}
)
_NAV_DEFER_DONE_ACTIONS: frozenset[str] = frozenset(
    {"open_url", "open_app", "focus_app", "focus_tab"}
)
SELF_EVIDENT_ACTIONS: frozenset[str] = frozenset(
    {"move", "open_app", "focus_app", "focus_tab", "window_manage", "read_clipboard", "remember", "research", "run_cli", "scroll", "slow_scroll"}
)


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
    return f"{act}:{target[:120]}"


def _pivot_guidance(action: str, label: str) -> str:
    act, desc = action.strip().lower(), (f"{action.strip().lower()} '{label}'" if label else action.strip().lower())
    if act == "open_url":
        return f"[STRATEGY PIVOT: {desc} already ran {MAX_IDENTICAL_REPEATS} times without bringing the page to screen. Do NOT emit open_url again! Switch strategy now: focus_app('Brave Browser'/'Chrome'/'Safari'), press cmd+l (or ctrl+l on Windows) and type the URL with submit=true, focus_tab, or ask_user.]"
    if act == "type":
        return f"[STRATEGY PIVOT: typing at this field already ran {MAX_IDENTICAL_REPEATS} times with zero text appearing on screen. Do NOT emit type at the same spot again! Focus the target app first, click directly inside an editable text area (or press cmd+n / cmd+l / tab to create/focus an editor), or ask_user.]"
    if act in {"click", "double_click", "right_click"}:
        return f"[STRATEGY PIVOT: {desc} at the same spot already ran {MAX_IDENTICAL_REPEATS} times without progress. Do NOT click the same spot again! Try zoom to inspect exact pixels, a keyboard shortcut, scroll, focus_app, or a different element.]"
    if act in {"open_app", "focus_app", "focus_tab"}:
        return f"[STRATEGY PIVOT: {desc} already ran {MAX_IDENTICAL_REPEATS} times without progress. Check 'Open desktop windows' first - if the target app is already running (or an 'already running' dialog is shown), do NOT launch it again; dismiss any error popup and focus it, or emit ask_user.]"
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
            if (not changed and not major_jump) or action == "open_url":
                self._sig_counts[sig] = self._sig_counts.get(sig, 0) + 1
            else:
                self._sig_counts.pop(sig, None)
        if major_jump or (changed and action in _NAV_DEFER_DONE_ACTIONS):
            # Screen or app switched cleanly: clear stale repeat counts from previous screens (keep open_url if just run).
            keep = {sig: self._sig_counts[sig]} if (action == "open_url" and sig in self._sig_counts) else {}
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


def build_local_zoom_frame(
    base_img: Image.Image,
    *,
    norm_x: float,
    norm_y: float,
    end_x: float | None,
    end_y: float | None,
    active_transform: _vt.LetterboxTransform,
    window_bounds: ScreenRect,
    canvas_size: int,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
) -> tuple[bytes, str, _vt.LetterboxTransform, str]:
    """Crop and upscale a region of the retained RAM screenshot without touching the OS."""
    img_w, img_h = max(1, base_img.width), max(1, base_img.height)
    scale_x = img_w / max(1.0, float(window_bounds.width))
    scale_y = img_h / max(1.0, float(window_bounds.height))

    pt1 = _vt.unmap_normalized_point(norm_x, norm_y, active_transform, strict_content_bounds=False)
    px1 = (pt1.x - float(window_bounds.x)) * scale_x
    py1 = (pt1.y - float(window_bounds.y)) * scale_y

    if end_x is not None and end_y is not None:
        pt2 = _vt.unmap_normalized_point(end_x, end_y, active_transform, strict_content_bounds=False)
        px2 = (pt2.x - float(window_bounds.x)) * scale_x
        py2 = (pt2.y - float(window_bounds.y)) * scale_y
        left_f, right_f = min(px1, px2), max(px1, px2)
        top_f, bottom_f = min(py1, py2), max(py1, py2)
        pad_x = max(40.0, (right_f - left_f) * 0.25)
        pad_y = max(40.0, (bottom_f - top_f) * 0.25)
        span_w = max(MIN_ZOOM_SPAN_PX, min(MAX_ZOOM_SPAN_PX, round((right_f - left_f) + 2.0 * pad_x)))
        span_h = max(MIN_ZOOM_SPAN_PX, min(MAX_ZOOM_SPAN_PX, round((bottom_f - top_f) + 2.0 * pad_y)))
        cx, cy = (left_f + right_f) * 0.5, (top_f + bottom_f) * 0.5
    else:
        span_w = min(img_w, DEFAULT_ZOOM_SPAN_PX)
        span_h = min(img_h, DEFAULT_ZOOM_SPAN_PX)
        cx, cy = px1, py1

    left = max(0, min(img_w - span_w, round(cx - span_w * 0.5)))
    top = max(0, min(img_h - span_h, round(cy - span_h * 0.5)))
    right = min(img_w, left + span_w)
    bottom = min(img_h, top + span_h)

    crop = base_img.crop((left, top, right, bottom))
    crop_bounds = ScreenRect(
        x=float(window_bounds.x) + left / scale_x,
        y=float(window_bounds.y) + top / scale_y,
        width=max(1.0, (right - left) / scale_x),
        height=max(1.0, (bottom - top) / scale_y),
        display_scale=window_bounds.display_scale,
    )
    padded, zoom_transform = _vt.letterbox_pad_image(crop, canvas_size=canvas_size, window_bounds=crop_bounds)
    frame_bytes, mime = encode_fn(_vh.annotate_letterbox_for_vlm(padded, zoom_transform))
    note = (
        f"[LOCAL ZOOM crop ({left},{top})-({right},{bottom}) of {img_w}x{img_h}: "
        "click exact target center on this enlarged crop; do NOT emit zoom again]"
    )
    return (frame_bytes, mime, zoom_transform, note)


async def resolve_local_zoom_step(
    *,
    goal: str,
    step: Any,
    base_img: Image.Image,
    active_transform: _vt.LetterboxTransform,
    window_bounds: ScreenRect,
    canvas_size: int,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
    plan_fn: Callable[..., Awaitable[Any]],
    history: list[str],
    active_app: str | None,
) -> tuple[Any, _vt.LetterboxTransform]:
    """Execute one local zero-mutation ``zoom`` crop and re-plan directly on the enlarged crop."""
    nx = 500.0 if step.x is None else float(step.x)
    ny = 500.0 if step.y is None else float(step.y)
    z_bytes, z_mime, z_transform, z_note = build_local_zoom_frame(
        base_img,
        norm_x=nx,
        norm_y=ny,
        end_x=step.end_x,
        end_y=step.end_y,
        active_transform=active_transform,
        window_bounds=window_bounds,
        canvas_size=canvas_size,
        encode_fn=encode_fn,
    )
    outcome = await plan_fn(
        goal,
        frame_bytes=z_bytes,
        history=[*history, z_note],
        active_app=active_app,
        image_mime=z_mime,
        transform=z_transform,
        media_resolution="high",
    )
    return (outcome.step, z_transform)


async def handle_zoom_action(
    *,
    goal: str,
    step: Any,
    zoom_used: int,
    base_img: Image.Image,
    active_transform: _vt.LetterboxTransform,
    window_bounds: ScreenRect,
    canvas_size: int,
    encode_fn: Callable[[Image.Image], tuple[bytes, str]],
    plan_fn: Callable[..., Awaitable[Any]],
    history: list[str],
    rendered_history: list[str],
    active_app: str | None,
) -> tuple[Any | None, _vt.LetterboxTransform, int, str | None]:
    """Run one bounded local zoom crop; return ``(next_step, transform, zoom_used, error_msg)``."""
    if zoom_used >= 1:
        history.append("[LOCAL ZOOM rejected: already zoomed this step]")
        return (None, active_transform, zoom_used, None)
    try:
        next_step, next_tx = await resolve_local_zoom_step(
            goal=goal, step=step, base_img=base_img, active_transform=active_transform,
            window_bounds=window_bounds, canvas_size=canvas_size, encode_fn=encode_fn,
            plan_fn=plan_fn, history=rendered_history, active_app=active_app,
        )
    except Exception as exc:
        return (None, active_transform, zoom_used + 1, f"Visual planner failed during zoom: {exc}")
    if getattr(next_step, "action", None) == "zoom":
        history.append("[LOCAL ZOOM rejected: nested zoom]")
        return (None, next_tx, zoom_used + 1, None)
    return (next_step, next_tx, zoom_used + 1, None)


__all__ = [
    "MAX_IDENTICAL_REPEATS",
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
