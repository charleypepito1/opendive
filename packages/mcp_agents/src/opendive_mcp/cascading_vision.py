"""Local Vision Layer-1 (Ollama qwen3-vl / gemma4) -> Cloud Vision Layer-2 (Gemini Helium / Astra) cascade."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from opendive_mcp import byom as _byom
from opendive_mcp.fast_vision import SomMarker
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
    VisualPlanStep,
    resolve_vision_planner_endpoint,
)
from opendive_protocol.config import OpenDiveConfig

_PREFERRED_LOCAL_VISION_TIERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"qwen3[-_.]?vl[:_-]?4b\b", re.I),
    re.compile(r"qwen3[-_.]?vl[:_-]?2b\b", re.I),
    re.compile(r"qwen3[-_.]?vl\b", re.I),
    re.compile(r"qwen3\.5[:_-]?4b\b", re.I),
    re.compile(r"qwen3\.5[:_-]?2b\b", re.I),
    re.compile(r"qwen2\.5[-_.]?vl[:_-]?3b\b", re.I),
    re.compile(r"qwen2\.5[-_.]?vl\b", re.I),
    re.compile(r"gemma4[:_-]?e2b\b", re.I),
    re.compile(r"gemma4[:_-]?e4b\b", re.I),
    re.compile(r"ui[-_.]?tars\b", re.I),
    re.compile(r"gemma3[:_-]?4b\b", re.I),
)
_LOCAL_VISION_HINTS: tuple[str, ...] = (
    "vl", "vision", "llava", "minicpm-v", "gemma3", "gemma4", "pixtral", "moondream", "qwen2.5vl", "qwen3-vl", "qwen3.5", "ui-tars",
)
_EMBED_RE = re.compile(r"(?:embed|bge|mxbai|rerank)", re.I)
_COORD_ACTIONS: frozenset[str] = frozenset({"click", "double_click", "right_click", "move"})
_ESCALATE_HISTORY_MARKERS: tuple[str, ...] = (
    "no visual change", "zoomed 2x2", "zoomed native 2x2", "letterbox padding", "rejected out-of-content",
)


def _rank_local_vision_model(name: str) -> int | None:
    low = name.strip().lower()
    if not low or _EMBED_RE.search(low):
        return None
    for idx, pat in enumerate(_PREFERRED_LOCAL_VISION_TIERS):
        if pat.search(low):
            return idx
    return len(_PREFERRED_LOCAL_VISION_TIERS) if any(tok in low for tok in _LOCAL_VISION_HINTS) else None


def resolve_local_vision_endpoint(
    config: OpenDiveConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 0.35,
) -> VisionEndpoint | None:
    """Discover the best locally installed Vision model (preferring ``qwen3-vl:4b/2b`` via Ollama/LM Studio)."""
    cfg = config or OpenDiveConfig()
    source = os.environ if env is None else env
    if source.get("OPENDIVE_LOCAL_VISION_L1", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    best: tuple[int, VisionEndpoint] | None = None
    for rt in _byom.probe_local_runtimes(env=source, timeout_s=timeout_s):
        if not (rt.reachable and rt.models):
            continue
        for model in rt.models:
            rank = _rank_local_vision_model(model)
            if rank is None:
                continue
            ep = VisionEndpoint(
                provider=rt.runtime,
                model=model,
                url=rt.chat_url,
                api_key=None,
                wire_format="ollama" if rt.runtime == "ollama" else "openai",
                disable_thinking=cfg.router.ollama_disable_thinking,
            )
            if best is None or rank < best[0]:
                best = (rank, ep)
    return best[1] if best is not None else None


def _needs_cloud_escalation_before_l1(
    history: Sequence[str], temporal_frames: Sequence[Any] | None,
) -> bool:
    if temporal_frames is not None and len(temporal_frames) >= 2:
        return True
    recent = " ".join(history[-2:]).lower() if history else ""
    return any(marker in recent for marker in _ESCALATE_HISTORY_MARKERS)


def _should_escalate_l1_outcome(
    outcome: VisualPlanOutcome, history: Sequence[str],
) -> bool:
    """Return True when Layer-1 local vision produced an uncertain/invalid step that Layer-2 should verify."""
    step: VisualPlanStep = outcome.step
    if step.action == "ask_user":
        return True
    if step.action == "done" and not history:
        return True
    return bool(step.action in _COORD_ACTIONS and (step.x is None or step.y is None))


class CascadingVisualPlannerClient(VisualPlannerClient):
    """Layer-1 Local Vision (``qwen3-vl``) with automatic Layer-2 Cloud Vision (``Gemini Helium``) escalation."""

    def __init__(
        self,
        local_client: VisualPlannerClient,
        cloud_client: VisualPlannerClient,
    ) -> None:
        super().__init__(cloud_client.endpoint, timeout_s=cloud_client.timeout_s)
        self.local_client = local_client
        self.cloud_client = cloud_client
        self._l1_consecutive_failures = 0

    async def close(self) -> None:
        await self.local_client.close()
        await self.cloud_client.close()

    async def plan_visual_step(
        self,
        goal: str,
        *,
        screenshot_png: bytes,
        ax_text: str = "",
        history: Sequence[str] = (),
        active_app: str = "",
        image_mime: str = "image/png",
        content_bounds: tuple[float, float, float, float] | None = None,
        platform_name: str | None = None,
        som_markers: Mapping[int, SomMarker] | None = None,
        media_resolution: str = "medium",
        compact_dialog: bool = False,
        temporal_frames: Sequence[Any] | None = None,
    ) -> VisualPlanOutcome:
        kw: dict[str, Any] = {
            "screenshot_png": screenshot_png,
            "ax_text": ax_text,
            "history": history,
            "active_app": active_app,
            "image_mime": image_mime,
            "content_bounds": content_bounds,
            "platform_name": platform_name,
            "som_markers": som_markers,
            "media_resolution": media_resolution,
            "compact_dialog": compact_dialog,
            "temporal_frames": temporal_frames,
        }
        if self._l1_consecutive_failures >= 3 or _needs_cloud_escalation_before_l1(history, temporal_frames):
            return await self.cloud_client.plan_visual_step(goal, **kw)

        try:
            l1_outcome = await self.local_client.plan_visual_step(goal, **kw)
            self._l1_consecutive_failures = 0
        except Exception:
            self._l1_consecutive_failures += 1
            return await self.cloud_client.plan_visual_step(goal, **kw)

        if _should_escalate_l1_outcome(l1_outcome, history):
            return await self.cloud_client.plan_visual_step(goal, **kw)
        return l1_outcome


def build_visual_planner_client(
    config: OpenDiveConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
    probe_local: bool = True,
    local_timeout_s: float = 3.5,
    cloud_timeout_s: float = 35.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> VisualPlannerClient | CascadingVisualPlannerClient | None:
    """Build a Cascading Local L1 (qwen3-vl) -> Cloud L2 (Helium/Astra) client when both exist."""
    cfg = config or OpenDiveConfig()
    cloud_ep = resolve_vision_planner_endpoint(cfg, env=env, probe_local=False)
    local_ep = resolve_local_vision_endpoint(cfg, env=env) if probe_local else None
    if local_ep is not None and cloud_ep is not None:
        return CascadingVisualPlannerClient(
            VisualPlannerClient(local_ep, timeout_s=local_timeout_s, transport=transport),
            VisualPlannerClient(cloud_ep, timeout_s=cloud_timeout_s, transport=transport),
        )
    if cloud_ep is not None:
        return VisualPlannerClient(cloud_ep, timeout_s=cloud_timeout_s, transport=transport)
    if local_ep is not None:
        return VisualPlannerClient(local_ep, timeout_s=local_timeout_s, transport=transport)
    return None


__all__ = [
    "CascadingVisualPlannerClient",
    "build_visual_planner_client",
    "resolve_local_vision_endpoint",
]
