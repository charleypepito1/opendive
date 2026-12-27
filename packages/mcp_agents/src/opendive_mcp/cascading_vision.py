"""Local Vision Layer-1 (Ollama qwen3-vl / gemma4) -> Cloud Vision Layer-2 (Gemini Helium / Astra) cascade."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from io import BytesIO
from typing import Any

import httpx
from PIL import Image

from opendive_mcp import byom as _byom
from opendive_mcp.visual_planner import (
    VisionEndpoint,
    VisualPlannerClient,
    VisualPlanOutcome,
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


def _l1_mode(cfg: OpenDiveConfig, source: Mapping[str, str]) -> str:
    mode = source.get("OPENDIVE_LOCAL_VISION_L1", "").strip().lower()
    if mode in {"0", "false", "off", "no"}:
        return "off"
    if mode in {"1", "true", "on", "force"}:
        return "force"
    override = source.get("OPENDIVE_VISION_MODEL", "").strip()
    configured = cfg.vision.cloud_vlm_model.strip() not in {"", "gemini-3.5-flash-lite"}
    return "auto" if mode == "auto" or override or configured else "force"


def _resident_names(response: httpx.Response) -> set[str]:
    entries = response.json()["models"] if response.is_success else ()
    return {
        name for row in entries if isinstance(row, dict)
        and isinstance(name := row.get("name") or row.get("model"), str)
        and type(size := row.get("size_vram")) is int and size > 0
    }


async def _ollama_loaded_models(client: VisualPlannerClient) -> set[str]:
    """Probe on the same pool just before inference, since the daemon caches the cascade."""
    url = client.endpoint.url.removesuffix("/v1/chat/completions") + "/api/ps"
    try:
        async with asyncio.timeout(0.15):
            return _resident_names(await client._get_http_client().get(url, timeout=0.15))
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
        return set()


def resolve_local_vision_endpoint(
    config: OpenDiveConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 0.35,
    _defer_warm_check: bool = False,
) -> VisionEndpoint | None:
    """Discover an eligible local VLM. A cascade can defer residency checks until dispatch."""
    cfg = config or OpenDiveConfig()
    source = os.environ if env is None else env
    mode = _l1_mode(cfg, source)
    if mode == "off":
        return None
    best: tuple[int, VisionEndpoint] | None = None
    if mode == "auto":
        timeout_s = min(timeout_s, 0.08)
    for rt in _byom.probe_local_runtimes(env=source, timeout_s=timeout_s):
        if not rt.reachable or not rt.models or (mode == "auto" and rt.runtime != "ollama"):
            continue
        models = rt.models
        if mode == "auto" and not _defer_warm_check:
            try:
                loaded = _resident_names(httpx.get(f"{rt.base_url.rstrip('/')}/api/ps", timeout=timeout_s))
            except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
                continue
            models = tuple(model for model in models if model in loaded)
        for model in models:
            rank = _rank_local_vision_model(model)
            if rank is not None and (best is None or rank < best[0]):
                best = rank, VisionEndpoint(
                    rt.runtime, model, rt.chat_url, wire_format="ollama" if rt.runtime == "ollama" else "openai",
                    disable_thinking=cfg.router.ollama_disable_thinking,
                )
    return best[1] if best is not None else None


def _needs_cloud_escalation_before_l1(
    history: Sequence[str], temporal_frames: Sequence[Any] | None,
) -> bool:
    if temporal_frames is not None and len(temporal_frames) >= 2:
        return True
    recent = " ".join(history[-2:]).lower() if history else ""
    return any(marker in recent for marker in _ESCALATE_HISTORY_MARKERS)


def _should_escalate_l1_outcome(outcome: VisualPlanOutcome, history: Sequence[str]) -> bool:
    """Return True when Layer-1 local vision produced an uncertain/invalid step that Layer-2 should verify."""
    step = outcome.step
    return (
        step.action == "ask_user" or (step.action == "done" and not history)
        or (step.action in _COORD_ACTIONS and (step.x is None or step.y is None))
    )


def _diag(message: str) -> None:
    logging.getLogger(__name__).info(message)
    # Never import the daemon package just to emit telemetry from the standalone MCP client.
    if log_diag := getattr(sys.modules.get("opendive_daemon.diag_log"), "log_diag", None):
        log_diag(message)


class _VisionLayer(VisualPlannerClient):
    """Log provider timing without capturing goals, labels, images or provider responses."""

    def __init__(self, endpoint: VisionEndpoint, layer: str, *, warm_only: bool = False, **kwargs: Any) -> None:
        super().__init__(endpoint, **kwargs)
        self.layer, self.warm_only = layer, warm_only

    async def plan_visual_step(self, goal: str, *, screenshot_png: bytes | None, **kwargs: Any) -> VisualPlanOutcome:
        if self.warm_only and self.endpoint.model not in await _ollama_loaded_models(self):
            _diag("vision L1 provider=ollama skipped=cold_or_unavailable")
            raise _ColdModelError("Ollama vision model is no longer resident in VRAM")
        if screenshot_png and self.endpoint.wire_format == "gemini_native" and "media_resolution" not in kwargs:
            # Read only the image header. An escalation can outlive the first cropped frame.
            with contextlib.suppress(OSError), Image.open(BytesIO(screenshot_png), formats=("JPEG", "PNG")) as image:
                if 384 <= image.width == image.height <= 448:
                    kwargs["media_resolution"] = "low"
        start = time.perf_counter()
        try:
            return await super().plan_visual_step(goal, screenshot_png=screenshot_png, **kwargs)
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            _diag(f"vision {self.layer} provider={self.endpoint.provider} latency_ms={elapsed:.1f}")


class _ColdModelError(RuntimeError):
    """A skipped local request must not count towards the failure circuit breaker."""


class CascadingVisualPlannerClient(VisualPlannerClient):
    """Layer-1 Local Vision with automatic Layer-2 Cloud Vision escalation."""

    def __init__(
        self,
        local_client: VisualPlannerClient,
        cloud_client: VisualPlannerClient,
        l1_cooldown_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(cloud_client.endpoint, timeout_s=cloud_client.timeout_s)
        self.local_client = local_client
        self.cloud_client = cloud_client
        self._l1_consecutive_failures = 0
        self._l1_cooldown_s = max(0.0, float(l1_cooldown_s))
        self._clock = clock
        self._l1_cooldown_until = 0.0

    def _l1_ready(self) -> bool:
        return self._l1_consecutive_failures < 3 or self._clock() >= self._l1_cooldown_until

    def _get_http_client(self) -> httpx.AsyncClient:
        return self.cloud_client._get_http_client()

    async def close(self) -> None:
        await self.local_client.close()
        await self.cloud_client.close()

    async def plan_visual_step(
        self, goal: str, *, screenshot_png: bytes | None, history: Sequence[str] = (),
        temporal_frames: Sequence[Any] | None = None, **kwargs: Any,
    ) -> VisualPlanOutcome:
        kwargs.update(screenshot_png=screenshot_png, history=history, temporal_frames=temporal_frames)
        if screenshot_png and self._l1_ready() and not _needs_cloud_escalation_before_l1(history, temporal_frames):
            try:
                local = await self.local_client.plan_visual_step(goal, **kwargs)
            except _ColdModelError:
                pass
            except Exception:
                self._l1_consecutive_failures += 1
                if self._l1_consecutive_failures >= 3:
                    self._l1_cooldown_until = self._clock() + self._l1_cooldown_s
            else:
                self._l1_consecutive_failures = 0
                self._l1_cooldown_until = 0.0
                if not _should_escalate_l1_outcome(local, history):
                    return local
        return await self.cloud_client.plan_visual_step(goal, **kwargs)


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
    cloud = _VisionLayer(cloud_ep, "L2", timeout_s=cloud_timeout_s, transport=transport) if cloud_ep else None
    if not probe_local:
        return cloud
    auto = _l1_mode(cfg, os.environ if env is None else env) == "auto"
    local_ep = resolve_local_vision_endpoint(cfg, env=env, _defer_warm_check=cloud is not None)
    if not local_ep:
        return cloud
    local = _VisionLayer(local_ep, "L1", warm_only=auto, timeout_s=local_timeout_s, transport=transport)
    return CascadingVisualPlannerClient(local, cloud) if cloud else local


__all__ = ["CascadingVisualPlannerClient", "build_visual_planner_client", "resolve_local_vision_endpoint"]
