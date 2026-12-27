"""Step dispatchers and VLM/Q&A backend helpers for ``LiveAgentLoop``."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from opendive_daemon.red_binding import PendingDirectAction
from opendive_daemon.speculative_capture import capture_via_win_rpc
from opendive_daemon.verification import WhylineReceipt
from opendive_mcp.ax_pruner import PrunedSnapshot
from opendive_mcp.byom import (
    DEFAULT_ANTHROPIC_URL,
    DEFAULT_OPENAI_URL,
    DEFAULT_OPENROUTER_URL,
    call_text_or_vision_qa,
    call_vision_grounder,
)
from opendive_mcp.fast_vision import gemini_native_url
from opendive_mcp.ocu_client import OcuClient
from opendive_mcp.planner_llm import PlannerLlmClient, PlannerStep
from opendive_mcp.playwright_client import PlaywrightClient, is_mcp_call_ok
from opendive_mcp.qa_steer import (
    QA_SYSTEM_PROMPT,
    SPOILER_FREE_HINT_PROMPT,
    CaptureProvider,
    QaRegion,
    ScreenQaEngine,
)
from opendive_mcp.supervisor import McpError, ToolDeniedError
from opendive_mcp.vision_helpers import ChangeGate, mask_outside_window
from opendive_mcp.vision_tier3 import (
    CapturedWindow,
    OutOfContentBoundsError,
    capture_active_window_ram,
    image_to_png_bytes,
    letterbox_pad_image,
    unmap_normalized_point,
)
from opendive_mcp.visual_planner import resolve_vision_planner_endpoint
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import (
    ExecutionMode,
    ExecutionTier,
    OverlayHighlightEvent,
    QaAnswerEvent,
    ScreenRect,
)
from opendive_router.structured_router import scrub_secrets


@dataclass(slots=True)
class ObservationSnapshot:
    """Single observed desktop or browser snapshot with indexed ``#N`` elements."""

    source: Literal["ax", "dom", "empty"]
    snapshot: PrunedSnapshot
    bounds: list[ScreenRect] = field(default_factory=list)
    observation_ms: float = 0.0
    owner_app: str | None = None
    owner_pid: int | None = None


@dataclass(slots=True)
class AgentRunResult:
    """Outcome of a live multi-step agent or Q&A/Guide run."""

    status: Literal[
        "ok",
        "dry_run",
        "ask_user",
        "needs_confirmation",
        "blocked",
        "aborted",
        "held",
        "max_steps_exhausted",
        "error",
    ]
    message: str
    tier: ExecutionTier
    steps_taken: int = 0
    history: list[str] = field(default_factory=list)
    pending_step: PlannerStep | None = None
    pending_action: PendingDirectAction | None = None
    target_bounds: ScreenRect | None = None
    qa_event: QaAnswerEvent | None = None
    model_calls: int | None = None
    whyline_receipt: WhylineReceipt | None = None
    question_options: tuple[str, ...] = ()
    continuation: Any | None = None

    @property
    def ok(self) -> bool:
        """Return True only when the run succeeded or produced a dry-run preview."""
        return self.status in {"ok", "dry_run"}


def resolve_vlm_endpoint(
    config: OpenDiveConfig | None = None,
) -> tuple[str, str, str, str | None, str] | None:
    """Pick an active multimodal HTTP endpoint (provider, model, url, api_key, wire_format)."""
    ep = resolve_vision_planner_endpoint(config, probe_local=False)
    if ep is not None and ep.wire_format != "codex_cli":
        return (ep.provider, ep.model, ep.url, ep.api_key, ep.wire_format)
    env = os.environ
    if env.get("OPENAI_API_KEY", "").strip():
        return ("openai", "gpt-6.1-terra", DEFAULT_OPENAI_URL, env["OPENAI_API_KEY"].strip(), "openai")
    if env.get("ANTHROPIC_API_KEY", "").strip():
        return ("anthropic", "claude-haiku-5.5", DEFAULT_ANTHROPIC_URL, env["ANTHROPIC_API_KEY"].strip(), "anthropic")
    if gem_key := (env.get("GEMINI_PAID_API_KEY", "").strip() or env.get("GEMINI_API_KEY", "").strip()):
        return ("gemini", "gemini-2.5-flash-lite", gemini_native_url("gemini-2.5-flash-lite"), gem_key, "gemini_native")
    if env.get("OPENROUTER_API_KEY", "").strip():
        return ("openrouter", "openai/gpt-6.1-terra", DEFAULT_OPENROUTER_URL, env["OPENROUTER_API_KEY"].strip(), "openai")
    return None


def _resolve_vlm_for_config(config: OpenDiveConfig) -> tuple[str, str, str, str | None, str] | None:
    try:
        return resolve_vlm_endpoint(config)
    except TypeError:
        return resolve_vlm_endpoint()


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_GUIDE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "to", "do", "i", "how", "where", "is", "are", "can", "could",
        "would", "should", "what", "which", "on", "in", "at", "of", "for", "my", "this",
        "that", "it", "here", "there", "please", "me", "find", "show", "click", "press",
        "use", "get", "make", "open", "go", "screen", "window", "app", "page",
    }
)
_GENERIC_ROLE_WORDS: frozenset[str] = frozenset(
    {
        "button", "link", "input", "textbox", "text", "field", "box", "menu",
        "menuitem", "tab", "checkbox", "radio", "slider", "icon",
    }
)
_ROLE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "textbox": ("box", "field", "input", "textbox", "text"),
    "searchbox": ("box", "field", "input", "searchbox"),
    "button": ("button", "btn", "icon"),
    "link": ("link",),
    "tab": ("tab",),
    "menuitem": ("menu", "menuitem"),
    "checkbox": ("checkbox", "check"),
}


def find_guide_highlight_target(
    utterance: str,
    obs: ObservationSnapshot,
    *,
    min_score: float = 0.45,
) -> tuple[ScreenRect, str, str] | None:
    """Match Guide query tokens against observed elements; return ``None`` if no element matches."""
    raw_lower = utterance.lower()
    raw_tokens = set(_TOKEN_RE.findall(raw_lower))
    query_tokens = {
        tok for tok in raw_tokens if len(tok) >= 2 and tok not in _GUIDE_STOPWORDS and tok not in _GENERIC_ROLE_WORDS
    }
    if not query_tokens or not obs.snapshot.elements:
        return None

    best_score = 0.0
    best_match: tuple[ScreenRect, str, str] | None = None

    for elem in obs.snapshot.elements.values():
        if elem.bounds is None:
            continue
        label_clean = elem.label.strip()
        label_lower = label_clean.lower()
        label_tokens = {tok for tok in _TOKEN_RE.findall(label_lower) if len(tok) >= 2 and tok not in _GUIDE_STOPWORDS}
        if not label_tokens:
            continue

        hits = 0.0
        for qt in query_tokens:
            if qt in label_tokens:
                hits += 1.0
            elif len(qt) >= 4 and any(
                len(lt) >= 4 and (qt.startswith(lt) or lt.startswith(qt)) for lt in label_tokens
            ):
                hits += 0.7
        if hits <= 0.0:
            continue

        score = 0.6 * (hits / len(label_tokens)) + 0.4 * (hits / len(query_tokens))
        if len(label_lower) >= 3 and re.search(rf"\b{re.escape(label_lower)}\b", raw_lower):
            score += 0.5
        role_norm = elem.role.lower().removeprefix("ax")
        role_hints = _ROLE_SYNONYMS.get(role_norm, (role_norm,))
        if any(h in raw_tokens for h in role_hints):
            score += 0.05

        if score >= min_score and score > best_score:
            best_score = score
            best_match = (elem.bounds, label_clean or elem.role, f"guide-{elem.index}")

    return best_match


async def run_qa_turn(
    utterance: str, probe: ContextProbe, obs: ObservationSnapshot, *, config: OpenDiveConfig,
    planner_fn: Callable[[], PlannerLlmClient], qa_engine: ScreenQaEngine | None,
    emit: Callable[[Any], None], guide_highlight: bool = False,
    capture_provider: CaptureProvider | None = None,
    win_native_rpc: Any | None = None, visual_redactor: Any | None = None,
    region: QaRegion | None = None, prefer_vision: bool = False,
    spoiler_free: bool = False, speaking_tts: bool = False,
) -> AgentRunResult:
    """Execute Screen-Aware Q&A (or Guide / region-scoped spoiler-free hint mode) and emit ``QaAnswerEvent``."""
    if guide_highlight and (matched := find_guide_highlight_target(utterance, obs)) is not None:
        bounds, label, target_id = matched
        emit(OverlayHighlightEvent(target_id=target_id, bounds=bounds, label=label[:48], style="pulse", ttl_ms=config.overlay.highlight_ttl_ms))

    engine = qa_engine
    if engine is None:
        vlm = _resolve_vlm_for_config(config)
        sys_prompt = SPOILER_FREE_HINT_PROMPT if spoiler_free else QA_SYSTEM_PROMPT
        vision_prompt = SPOILER_FREE_HINT_PROMPT if spoiler_free else "Answer concisely in 1-3 sentences based on this screenshot."
        media_res = "high" if (spoiler_free or region is not None or prefer_vision) else "medium"

        async def _text_llm(*, system_prompt: str, ui_context: str | None, query: str, source: str) -> str:
            _ = source
            user_prompt = f"{query}\n\n{ui_context}" if ui_context else query
            if vlm is not None:
                _, model, url, key, wire = vlm
                return await call_text_or_vision_qa(system_prompt=system_prompt, user_prompt=user_prompt, url=url, model=model, api_key=key, wire_format=wire)
            planner = planner_fn()
            msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
            txt, _, _, _ = await planner.chat_completion(msgs, max_tokens=256, temperature=0.1)
            return txt

        async def _vision_llm(query: str, png_bytes: bytes) -> str:
            if vlm is None:
                raise RuntimeError("No multimodal VLM configured for screenshot Q&A")
            _, model, url, key, wire = vlm
            return await call_text_or_vision_qa(
                system_prompt=vision_prompt, user_prompt=query, url=url, model=model, api_key=key,
                wire_format=wire, png_bytes=png_bytes, media_resolution=media_res,
            )

        def _default_capture_provider(_probe: ContextProbe) -> CapturedWindow:
            captured = capture_via_win_rpc(win_native_rpc, config) or capture_active_window_ram(None)
            img = mask_outside_window(captured.image, captured.window_bounds) if config.safety.scoped_app else captured.image
            if visual_redactor is not None and getattr(visual_redactor, "ready", False):
                red = visual_redactor.redact_image(img)
                if red is not None and red.applied:
                    img = red.image
            if img is not captured.image:
                return CapturedWindow(image=img, window_bounds=captured.window_bounds, backend=captured.backend, saved_path=captured.saved_path)
            return captured

        resolved_capture = capture_provider if capture_provider is not None else (_default_capture_provider if vlm is not None else None)
        engine = ScreenQaEngine(
            safety_cfg=config.safety, ax_provider=(lambda _p: obs.snapshot.text) if obs.source == "ax" else None,
            dom_provider=(lambda _p: obs.snapshot.text) if obs.source == "dom" else None,
            capture_provider=resolved_capture, text_llm=_text_llm, vision_llm=_vision_llm if vlm is not None else None,
            system_prompt=sys_prompt,
        )

    try:
        qa_evt = await engine.answer(
            utterance, probe, speaking_tts=speaking_tts, region=region,
            prefer_vision=prefer_vision, spoiler_free=spoiler_free,
        )
        emit(qa_evt)
        return AgentRunResult(status="ok", message=qa_evt.answer, tier=ExecutionTier.QA, steps_taken=1, qa_event=qa_evt)
    except Exception as exc:
        return AgentRunResult(status="error", message=scrub_secrets(f"Q&A failed: {exc}"), tier=ExecutionTier.QA)


async def dispatch_vision_step(
    step: PlannerStep,
    probe: ContextProbe,
    mode: ExecutionMode,
    *,
    config: OpenDiveConfig,
    change_gate: ChangeGate,
    ocu: OcuClient | None,
    emit: Callable[[Any], None],
    owner_app: str | None = None,
) -> tuple[bool, str, ExecutionTier]:
    """Capture active window in RAM, ground via VLM, emit reticle, and click."""
    vlm = _resolve_vlm_for_config(config)
    if vlm is None:
        return (False, "No multimodal VLM configured for Tier-3 vision fallback", ExecutionTier.TIER3A)
    provider, model, url, key, wire = vlm
    captured = capture_active_window_ram(None)
    img = captured.image
    if config.safety.scoped_app:
        img = mask_outside_window(img, captured.window_bounds)
    change_gate.check(img)
    padded, transform = letterbox_pad_image(
        img, canvas_size=config.vision.letterbox_size, window_bounds=captured.window_bounds
    )
    png_bytes = image_to_png_bytes(padded)
    res = await call_vision_grounder(
        png_bytes=png_bytes,
        target_description=step.text or step.reasoning or "target",
        url=url,
        model=model,
        provider=provider,
        api_key=key,
        wire_format=wire,
    )
    try:
        pt = unmap_normalized_point(res.norm_x, res.norm_y, transform)
    except OutOfContentBoundsError as exc:
        return (False, f"Vision target out of content bounds: {exc}", ExecutionTier.TIER3A)
    rect = ScreenRect(x=max(0.0, pt.x - 16), y=max(0.0, pt.y - 16), width=32.0, height=32.0)
    emit(
        OverlayHighlightEvent(
            target_id="vision-target",
            bounds=rect,
            label=res.label,
            style="ring",
            ttl_ms=config.overlay.highlight_ttl_ms,
        )
    )
    if mode == ExecutionMode.DRY_RUN:
        return (
            True,
            f"[dry-run] Vision target '{res.label}' at ({round(pt.x)}, {round(pt.y)})",
            ExecutionTier.TIER3A,
        )
    if ocu is None:
        return (
            False,
            f"Grounded '{res.label}' at ({round(pt.x)}, {round(pt.y)}) but ocu MCP unavailable",
            ExecutionTier.TIER3A,
        )
    act_res = await ocu.act(
        "click",
        app_name=owner_app or probe.active_app or None,
        params={"x": round(pt.x), "y": round(pt.y)},
    )
    ok, err_text = is_mcp_call_ok(act_res)
    return (ok, err_text or f"Vision clicked {res.label}", ExecutionTier.TIER3A)


async def dispatch_mcp_step(
    step: PlannerStep,
    probe: ContextProbe,
    obs: ObservationSnapshot,
    mode: ExecutionMode,
    *,
    ocu: OcuClient | None,
    playwright: PlaywrightClient | None,
    owner_app: str | None = None,
) -> tuple[bool, str, ExecutionTier]:
    """Dispatch a verified Tier-2 action to Playwright MCP or OCU desktop MCP."""
    elem = obs.snapshot.resolve_target(step.target_ref)
    resolved_ref = elem.ref if elem is not None else step.target_ref
    target_label = elem.label if elem and elem.label else (resolved_ref or "")
    tier = ExecutionTier.TIER2

    try:
        if step.action == "navigate" and step.text:
            if playwright is None:
                return (False, "Playwright MCP unavailable for browser navigation", tier)
            pw_res = await playwright.navigate(step.text)
            ok, detail = is_mcp_call_ok(pw_res)
            return (ok, f"Navigated to {step.text}" if ok else (detail or f"Navigate failed: {step.text}"), tier)

        if obs.source == "dom" and playwright is not None:
            if step.action == "click" and resolved_ref:
                pw_res = await playwright.click(resolved_ref, element=elem.label if elem else "")
                ok, detail = is_mcp_call_ok(pw_res)
                return (ok, f"Clicked {target_label}" if ok else (detail or f"Click failed: {target_label}"), tier)
            if step.action == "type" and resolved_ref and step.text is not None:
                pw_res = await playwright.type_text(resolved_ref, step.text, element=elem.label if elem else "")
                ok, detail = is_mcp_call_ok(pw_res)
                return (ok, f"Typed into {resolved_ref}" if ok else (detail or f"Type failed: {resolved_ref}"), tier)
            if step.action == "hover" and resolved_ref:
                pw_res = await playwright.hover(resolved_ref, element=elem.label if elem else "")
                ok, detail = is_mcp_call_ok(pw_res)
                return (ok, f"Hovered {target_label}" if ok else (detail or f"Hover failed: {target_label}"), tier)
            if step.action == "press" and step.text:
                pw_res = await playwright.call_tool("browser_press_key", {"key": step.text})
                ok, detail = is_mcp_call_ok(pw_res)
                return (ok, f"Pressed {step.text}" if ok else (detail or f"Press failed: {step.text}"), tier)

        if ocu is not None:
            params: dict[str, Any] = {}
            if step.text is not None:
                key = "text" if step.action == "type" else ("key" if step.action == "press" else "direction")
                params[key] = step.text
            pinned_app = owner_app or obs.owner_app or probe.active_app or None
            res = await ocu.act(step.action, app_name=pinned_app, ref=resolved_ref, params=params)
            ok, detail = is_mcp_call_ok(res)
            if not ok and mode == ExecutionMode.BACKGROUND and "background_unavailable" in detail.lower():
                return (
                    False,
                    "background_unavailable: target window requires @playwright/mcp or opt-in Drive mode",
                    tier,
                )
            return (ok, detail or f"{step.action} {resolved_ref or ''}".strip(), tier)
    except ToolDeniedError:
        raise
    except McpError as exc:
        return (False, scrub_secrets(str(exc)), tier)

    return (
        False,
        "No desktop/browser MCP backend available (install `open-computer-use` or enable Playwright MCP)",
        tier,
    )


__all__ = [
    "AgentRunResult",
    "ObservationSnapshot",
    "dispatch_mcp_step",
    "dispatch_vision_step",
    "find_guide_highlight_target",
    "resolve_vlm_endpoint",
    "run_qa_turn",
]
