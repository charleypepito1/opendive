"""Step dispatchers and VLM/Q&A backend helpers for ``LiveAgentLoop``."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from opendive_mcp.ax_pruner import PrunedSnapshot
from opendive_mcp.byom import (
    DEFAULT_ANTHROPIC_URL,
    DEFAULT_GEMINI_URL,
    DEFAULT_OPENAI_URL,
    call_text_or_vision_qa,
    call_vision_grounder,
)
from opendive_mcp.ocu_client import OcuClient
from opendive_mcp.planner_llm import PlannerLlmClient, PlannerStep
from opendive_mcp.playwright_client import PlaywrightClient
from opendive_mcp.qa_steer import ScreenQaEngine
from opendive_mcp.vision_helpers import ChangeGate, mask_outside_window
from opendive_mcp.vision_tier3 import (
    capture_active_window_ram,
    image_to_png_bytes,
    letterbox_pad_image,
    unmap_normalized_point,
)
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


@dataclass(slots=True)
class AgentRunResult:
    """Outcome of a live multi-step agent or Q&A/Guide run."""

    status: Literal["ok", "dry_run", "needs_confirmation", "blocked", "aborted", "error"]
    message: str
    tier: ExecutionTier
    steps_taken: int = 0
    history: list[str] = field(default_factory=list)
    pending_step: PlannerStep | None = None
    target_bounds: ScreenRect | None = None
    qa_event: QaAnswerEvent | None = None


def resolve_vlm_endpoint() -> tuple[str, str, str, str | None, str] | None:
    """Pick an active multimodal endpoint (provider, model, url, api_key, wire_format)."""
    env = os.environ
    if env.get("OPENAI_API_KEY", "").strip():
        return ("openai", "gpt-4o-mini", DEFAULT_OPENAI_URL, env["OPENAI_API_KEY"].strip(), "openai")
    if env.get("ANTHROPIC_API_KEY", "").strip():
        return ("anthropic", "claude-3-5-haiku-latest", DEFAULT_ANTHROPIC_URL, env["ANTHROPIC_API_KEY"].strip(), "anthropic")
    if env.get("GEMINI_API_KEY", "").strip():
        return ("gemini", "gemini-2.5-flash", DEFAULT_GEMINI_URL, env["GEMINI_API_KEY"].strip(), "openai")
    if env.get("GEMINI_PAID_API_KEY", "").strip():
        return ("gemini_paid", "gemini-2.5-flash", DEFAULT_GEMINI_URL, env["GEMINI_PAID_API_KEY"].strip(), "openai")
    return None


async def run_qa_turn(
    utterance: str,
    probe: ContextProbe,
    obs: ObservationSnapshot,
    *,
    config: OpenDiveConfig,
    planner_fn: Callable[[], PlannerLlmClient],
    qa_engine: ScreenQaEngine | None,
    emit: Callable[[Any], None],
    guide_highlight: bool = False,
) -> AgentRunResult:
    """Execute Screen-Aware Q&A (or Guide mode) and emit ``QaAnswerEvent``."""
    if guide_highlight and obs.bounds:
        emit(
            OverlayHighlightEvent(
                target_id="guide-1",
                bounds=obs.bounds[0],
                label=utterance[:48],
                style="pulse",
                ttl_ms=config.overlay.highlight_ttl_ms,
            )
        )

    engine = qa_engine
    if engine is None:
        vlm = resolve_vlm_endpoint()

        async def _text_llm(system_p: str, ui_ctx: str | None, query: str) -> str:
            if vlm is not None:
                _, model, url, key, wire = vlm
                u_msg = f"{query}\n\n{ui_ctx}" if ui_ctx else query
                return await call_text_or_vision_qa(
                    system_prompt=system_p, user_prompt=u_msg, url=url, model=model, api_key=key, wire_format=wire
                )
            planner = planner_fn()
            msgs = [
                {"role": "system", "content": system_p},
                {"role": "user", "content": f"{query}\n\n{ui_ctx}" if ui_ctx else query},
            ]
            txt, _, _, _ = await planner.chat_completion(msgs, max_tokens=256, temperature=0.1)
            return txt

        async def _vision_llm(query: str, png_bytes: bytes) -> str:
            if vlm is None:
                raise RuntimeError("No multimodal VLM configured for screenshot Q&A")
            _, model, url, key, wire = vlm
            return await call_text_or_vision_qa(
                system_prompt="Answer concisely in 1-3 sentences based on this screenshot.",
                user_prompt=query,
                url=url,
                model=model,
                api_key=key,
                wire_format=wire,
                png_bytes=png_bytes,
            )

        engine = ScreenQaEngine(
            safety_cfg=config.safety,
            ax_provider=(lambda _p: obs.snapshot.text) if obs.source == "ax" else None,
            dom_provider=(lambda _p: obs.snapshot.text) if obs.source == "dom" else None,
            text_llm=_text_llm,
            vision_llm=_vision_llm if vlm is not None else None,
        )

    try:
        qa_evt = await engine.answer(utterance, probe)
        emit(qa_evt)
        return AgentRunResult(
            status="ok",
            message=qa_evt.answer,
            tier=ExecutionTier.QA,
            steps_taken=1,
            qa_event=qa_evt,
        )
    except Exception as exc:
        return AgentRunResult(
            status="error",
            message=scrub_secrets(f"Q&A failed: {exc}"),
            tier=ExecutionTier.QA,
        )


async def dispatch_vision_step(
    step: PlannerStep,
    probe: ContextProbe,
    mode: ExecutionMode,
    *,
    config: OpenDiveConfig,
    change_gate: ChangeGate,
    ocu: OcuClient | None,
    emit: Callable[[Any], None],
) -> tuple[bool, str, ExecutionTier]:
    """Capture active window in RAM, ground via VLM, emit reticle, and click."""
    vlm = resolve_vlm_endpoint()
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
    pt = unmap_normalized_point(res.norm_x, res.norm_y, transform)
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
        "click", app_name=probe.active_app or None, params={"x": round(pt.x), "y": round(pt.y)}
    )
    return (act_res.ok, act_res.text or f"Vision clicked {res.label}", ExecutionTier.TIER3A)


async def dispatch_mcp_step(
    step: PlannerStep,
    probe: ContextProbe,
    obs: ObservationSnapshot,
    mode: ExecutionMode,
    *,
    ocu: OcuClient | None,
    playwright: PlaywrightClient | None,
) -> tuple[bool, str, ExecutionTier]:
    """Dispatch a verified Tier-2 action to Playwright MCP or OCU desktop MCP."""
    elem = obs.snapshot.resolve_target(step.target_ref)
    resolved_ref = elem.ref if elem is not None else step.target_ref
    tier = ExecutionTier.TIER2

    if step.action == "navigate" and step.text:
        if playwright is None:
            return (False, "Playwright MCP unavailable for browser navigation", tier)
        await playwright.navigate(step.text)
        return (True, f"Navigated to {step.text}", tier)

    if obs.source == "dom" and playwright is not None:
        if step.action == "click" and resolved_ref:
            await playwright.click(resolved_ref, element=elem.label if elem else "")
            return (True, f"Clicked {elem.label if elem and elem.label else resolved_ref}", tier)
        if step.action == "type" and resolved_ref and step.text is not None:
            await playwright.type_text(resolved_ref, step.text, element=elem.label if elem else "")
            return (True, f"Typed into {resolved_ref}", tier)
        if step.action == "press" and step.text:
            await playwright.call_tool("browser_press_key", {"key": step.text})
            return (True, f"Pressed {step.text}", tier)

    if ocu is not None:
        params: dict[str, Any] = {}
        if step.text is not None:
            key = "text" if step.action == "type" else ("key" if step.action == "press" else "direction")
            params[key] = step.text
        res = await ocu.act(step.action, app_name=probe.active_app or None, ref=resolved_ref, params=params)
        if not res.ok and mode == ExecutionMode.BACKGROUND and "background_unavailable" in res.text.lower():
            return (
                False,
                "background_unavailable: target window requires @playwright/mcp or opt-in Drive mode",
                tier,
            )
        return (res.ok, res.text or f"{step.action} {resolved_ref or ''}".strip(), tier)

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
    "resolve_vlm_endpoint",
    "run_qa_turn",
]
