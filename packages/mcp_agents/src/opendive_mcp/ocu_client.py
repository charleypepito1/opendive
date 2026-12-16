"""Hardened client for ``open-computer-use`` (``ocu mcp``) native desktop automation."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from opendive_mcp.ax_pruner import PrunedSnapshot, prune_ax_snapshot
from opendive_mcp.supervisor import McpCallResult, McpStdioSupervisor
from opendive_protocol.config import McpConfig
from opendive_protocol.events import ScreenRect

ENV_DISABLE_APP_AGENT_PROXY = "OPEN_COMPUTER_USE_DISABLE_APP_AGENT_PROXY"
ENV_VISUAL_CURSOR = "OPEN_COMPUTER_USE_VISUAL_CURSOR"
ENV_ALLOW_GLOBAL_POINTER_FALLBACKS = "OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS"

_FORBIDDEN_LOCKED_USE_RE = re.compile(
    r"^(?:OPEN_COMPUTER_USE|OCU)_.*(?:LOCKED_USE|LOCK_USE|UNLOCK)",
    re.IGNORECASE,
)


def build_ocu_env(
    cfg: McpConfig,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a hardened environment mapping for spawning ``ocu mcp``.

    - Strips ``OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS`` unless explicitly allowed.
    - Sets ``OPEN_COMPUTER_USE_DISABLE_APP_AGENT_PROXY=1`` when enabled (prevents orphan daemon).
    - Sets ``OPEN_COMPUTER_USE_VISUAL_CURSOR=0`` when visual cursor is disabled.
    - Unconditionally strips any "Locked Use" unlock environment variables.
    """
    source = os.environ if base_env is None else base_env
    env: dict[str, str] = {
        key: value
        for key, value in source.items()
        if not _FORBIDDEN_LOCKED_USE_RE.match(key)
    }

    if cfg.ocu_allow_global_pointer_fallbacks:
        env[ENV_ALLOW_GLOBAL_POINTER_FALLBACKS] = "1"
    else:
        env.pop(ENV_ALLOW_GLOBAL_POINTER_FALLBACKS, None)

    if cfg.ocu_disable_app_agent_proxy:
        env[ENV_DISABLE_APP_AGENT_PROXY] = "1"
    else:
        env.pop(ENV_DISABLE_APP_AGENT_PROXY, None)

    env[ENV_VISUAL_CURSOR] = "1" if cfg.ocu_visual_cursor else "0"
    return env


def parse_screen_rect(value: Any, *, default_scale: float = 1.0) -> ScreenRect | None:
    """Parse an ``ocu`` bounds payload into a validated ``ScreenRect`` if present."""
    if isinstance(value, ScreenRect):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            x, y, w, h = (float(v) for v in value)
            if w >= 0.0 and h >= 0.0:
                return ScreenRect(x=x, y=y, width=w, height=h, display_scale=default_scale)
        except (TypeError, ValueError):
            return None
        return None
    if not isinstance(value, Mapping):
        return None

    # Unwrap nested bounds container if present.
    for key in ("bounds", "frame", "rect"):
        nested = value.get(key)
        if nested is not None and nested is not value:
            parsed = parse_screen_rect(nested, default_scale=default_scale)
            if parsed is not None:
                return parsed

    try:
        x_raw = value.get("x", value.get("left"))
        y_raw = value.get("y", value.get("top"))
        w_raw = value.get("width", value.get("w"))
        h_raw = value.get("height", value.get("h"))
        if w_raw is None and x_raw is not None and "right" in value:
            w_raw = float(value["right"]) - float(x_raw)
        if h_raw is None and y_raw is not None and "bottom" in value:
            h_raw = float(value["bottom"]) - float(y_raw)
        if x_raw is None or y_raw is None or w_raw is None or h_raw is None:
            return None
        scale_raw = value.get("display_scale", value.get("scale", default_scale))
        scale = float(scale_raw)
        if scale <= 0.0:
            scale = default_scale
        width = float(w_raw)
        height = float(h_raw)
        if width < 0.0 or height < 0.0:
            return None
        return ScreenRect(
            x=float(x_raw),
            y=float(y_raw),
            width=width,
            height=height,
            display_scale=scale,
        )
    except (TypeError, ValueError):
        return None


def extract_screen_rects(payload: Any) -> list[ScreenRect]:
    """Recursively collect ``ScreenRect`` objects from an ``ocu`` structured payload."""
    rects: list[ScreenRect] = []
    if isinstance(payload, Mapping):
        for key in ("bounds", "frame", "rect"):
            if key in payload:
                rect = parse_screen_rect(payload[key])
                if rect is not None:
                    rects.append(rect)
        for key, val in payload.items():
            if key in ("bounds", "frame", "rect"):
                continue
            if isinstance(val, (Mapping, list, tuple)):
                rects.extend(extract_screen_rects(val))
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            rects.extend(extract_screen_rects(item))
    return rects


def _decode_result_payload(result: McpCallResult) -> dict[str, Any] | list[Any] | str:
    if result.structured_content is not None:
        return result.structured_content
    text = result.text.strip()
    if text and text[0] in ("{", "["):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, (dict, list)):
                return loaded
        except json.JSONDecodeError:
            pass
    return result.text


@dataclass(slots=True)
class OcuStateResult:
    """Pruned accessibility snapshot and extracted bounds from ``ocu``."""

    raw: McpCallResult
    snapshot: PrunedSnapshot
    bounds: list[ScreenRect] = field(default_factory=list)


@dataclass(slots=True)
class OcuActionResult:
    """Normalized outcome of an ``ocu`` ``act`` invocation."""

    raw: McpCallResult
    ok: bool
    text: str
    bounds: ScreenRect | None = None


class OcuClient:
    """High-level wrapper over ``McpStdioSupervisor`` for ``ocu mcp``."""

    def __init__(
        self,
        cfg: McpConfig | None = None,
        *,
        command: Sequence[str] | None = None,
        base_env: Mapping[str, str] | None = None,
        supervisor: McpStdioSupervisor | None = None,
    ) -> None:
        self.cfg = cfg or McpConfig()
        self.env = build_ocu_env(self.cfg, base_env=base_env)
        if supervisor is not None:
            self._supervisor = supervisor
        else:
            self._supervisor = McpStdioSupervisor(
                command=command or ("ocu", "mcp"),
                name="ocu",
                env=self.env,
                denied_tools=self.cfg.denied_tools,
                teardown_timeout_ms=self.cfg.stdin_eof_teardown_ms,
            )

    @property
    def supervisor(self) -> McpStdioSupervisor:
        """Underlying stdio MCP supervisor."""
        return self._supervisor

    async def __aenter__(self) -> OcuClient:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def start(self) -> dict[str, Any]:
        """Start the persistent ``ocu mcp`` subprocess."""
        return await self._supervisor.start()

    async def close(self) -> None:
        """Terminate the ``ocu mcp`` subprocess group cleanly."""
        await self._supervisor.stop()

    async def ping(self) -> bool:
        """Check ``ocu mcp`` subprocess liveness."""
        return await self._supervisor.ping()

    async def list_apps(self) -> list[dict[str, Any]]:
        """List accessible desktop applications reported by ``ocu``."""
        res = await self._supervisor.call_tool("list_apps", {})
        payload = _decode_result_payload(res)
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            apps = payload.get("apps", payload.get("applications", []))
            if isinstance(apps, list):
                return [item for item in apps if isinstance(item, dict)]
        return []

    async def get_app_state(
        self,
        app_name: str,
        *,
        include_screenshot: bool = False,
        max_tree_nodes: int | None = None,
        max_tokens: int | None = None,
    ) -> OcuStateResult:
        """Fetch and prune the bounded AX tree for ``app_name``."""
        nodes_limit = max_tree_nodes if max_tree_nodes is not None else self.cfg.max_tree_nodes
        tokens_limit = max_tokens if max_tokens is not None else self.cfg.max_ax_tokens
        res = await self._supervisor.call_tool(
            "get_app_state",
            {
                "app_name": app_name,
                "include_screenshot": include_screenshot,
                "max_tree_nodes": nodes_limit,
            },
        )
        payload = _decode_result_payload(res)
        prune_input: str | dict[str, Any] = (
            payload if isinstance(payload, dict) else (json.dumps(payload) if isinstance(payload, list) else payload)
        )
        snapshot = prune_ax_snapshot(prune_input, max_tokens=tokens_limit, max_nodes=nodes_limit)
        bounds = extract_screen_rects(payload) if isinstance(payload, (dict, list)) else []
        return OcuStateResult(raw=res, snapshot=snapshot, bounds=bounds)

    async def query(
        self,
        app_name: str,
        query: str | None = None,
        *,
        role: str | None = None,
        max_results: int = 25,
        max_tokens: int | None = None,
    ) -> OcuStateResult:
        """Run a bounded ``ocu`` accessibility query and parse returned element bounds."""
        args: dict[str, Any] = {"app_name": app_name, "max_results": max_results}
        if query is not None:
            args["query"] = query
        if role is not None:
            args["role"] = role
        res = await self._supervisor.call_tool("query", args)
        payload = _decode_result_payload(res)
        prune_input: str | dict[str, Any] = (
            payload if isinstance(payload, dict) else (json.dumps(payload) if isinstance(payload, list) else payload)
        )
        snapshot = prune_ax_snapshot(
            prune_input,
            max_tokens=max_tokens if max_tokens is not None else self.cfg.max_ax_tokens,
            max_nodes=self.cfg.max_tree_nodes,
        )
        bounds = extract_screen_rects(payload) if isinstance(payload, (dict, list)) else []
        return OcuStateResult(raw=res, snapshot=snapshot, bounds=bounds)

    async def act(
        self,
        action: str,
        *,
        app_name: str | None = None,
        ref: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> OcuActionResult:
        """Invoke an ``ocu`` Accessibility action and extract target ``ScreenRect`` if returned."""
        args: dict[str, Any] = {"action": action}
        if app_name is not None:
            args["app_name"] = app_name
        if ref is not None:
            args["ref"] = ref
        if params:
            args.update(params)
        res = await self._supervisor.call_tool("act", args)
        payload = _decode_result_payload(res)
        rect = parse_screen_rect(payload)
        if rect is None and isinstance(payload, (dict, list)):
            rects = extract_screen_rects(payload)
            rect = rects[0] if rects else None
        return OcuActionResult(raw=res, ok=not res.is_error, text=res.text, bounds=rect)

    async def notify_turn_ended(self) -> None:
        """Notify ``ocu mcp`` that the agent turn finished."""
        await self._supervisor.notify_turn_ended()
