"""Hardened ``@playwright/mcp`` client supporting managed, extension, and CDP modes."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from opendive_mcp.ax_pruner import PrunedSnapshot, prune_ax_snapshot
from opendive_mcp.supervisor import McpCallResult, McpError, McpStdioSupervisor
from opendive_protocol.config import McpConfig

MANDATORY_DENIED_TOOL = "browser_run_code_unsafe"
_VALID_CDP_SCHEMES = ("http://", "https://", "ws://", "wss://")


def is_mcp_call_ok(res: Any) -> tuple[bool, str]:
    """Truthfully evaluate an MCP tool result (``McpCallResult`` or ``OcuActionResult``)."""
    text = str(getattr(res, "text", "") or "").strip()
    ok_attr = getattr(res, "ok", None)
    if ok_attr is False:
        return (False, text or "MCP tool returned ok=False")
    if getattr(res, "is_error", False):
        return (False, text or "MCP tool returned isError=True")
    raw = getattr(res, "raw", None)
    if raw is not None and raw is not res:
        if getattr(raw, "is_error", False):
            raw_text = str(getattr(raw, "text", "") or "").strip()
            return (False, text or raw_text or "MCP tool returned isError=True")
        if isinstance(raw, dict) and (
            raw.get("isError") is True or raw.get("is_error") is True or raw.get("ok") is False
        ):
            err_msg = str(raw.get("error") or text or "MCP tool reported an error").strip()
            return (False, err_msg)
    return (True, text)


class PlaywrightConfigError(ValueError):
    """Raised when ``@playwright/mcp`` configuration violates fail-closed safety invariants."""


def read_devtools_active_port(user_data_dir: Path) -> str | None:
    """Parse Chromium 136+ / Brave 159 ``DevToolsActivePort`` into a ``ws://127.0.0.1`` URL.

    Modern Chromium/Brave profiles return HTTP 404 on ``/json/version``; reading
    ``<user_data_dir>/DevToolsActivePort`` provides the exact port and browser WS path.
    """
    port_file = Path(user_data_dir) / "DevToolsActivePort"
    try:
        lines = [
            line.strip()
            for line in port_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except OSError:
        return None
    if len(lines) < 2:
        return None
    try:
        port = int(lines[0])
    except ValueError:
        return None
    ws_path = lines[1]
    if not (1 <= port <= 65535) or not ws_path.startswith("/"):
        return None
    return f"ws://127.0.0.1:{port}{ws_path}"


def build_playwright_args(
    cfg: McpConfig,
    *,
    user_data_dir: Path | None = None,
) -> list[str]:
    """Build ``@playwright/mcp`` CLI flags with mandatory ``--no-webmcp`` fail-closed check."""
    if not cfg.playwright_no_webmcp:
        raise PlaywrightConfigError(
            "playwright_no_webmcp must be True: --no-webmcp is mandatory for prompt-injection hygiene"
        )

    if cfg.browser_mode == "managed":
        return ["--no-webmcp", "--isolated"]

    if cfg.browser_mode == "extension":
        return ["--extension", "--no-webmcp"]

    if cfg.browser_mode == "cdp":
        endpoint = cfg.cdp_endpoint.strip() if cfg.cdp_endpoint else None
        if not endpoint and user_data_dir is not None:
            endpoint = read_devtools_active_port(user_data_dir)
        if not endpoint:
            raise PlaywrightConfigError(
                "browser_mode='cdp' requires cdp_endpoint or a valid DevToolsActivePort file"
            )
        if not endpoint.startswith(_VALID_CDP_SCHEMES):
            raise PlaywrightConfigError(
                f"Invalid cdp_endpoint scheme (expected http/https/ws/wss): {endpoint}"
            )
        return ["--cdp-endpoint", endpoint, "--no-webmcp"]

    raise PlaywrightConfigError(f"Unsupported Playwright browser_mode: {cfg.browser_mode}")


class PlaywrightClient:
    """High-level wrapper over ``McpStdioSupervisor`` for ``@playwright/mcp``."""

    def __init__(
        self,
        cfg: McpConfig | None = None,
        *,
        command: Sequence[str] | None = None,
        user_data_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
        supervisor: McpStdioSupervisor | None = None,
    ) -> None:
        self.cfg = cfg or McpConfig()
        self.args = build_playwright_args(self.cfg, user_data_dir=user_data_dir)
        denied = tuple(sorted({*self.cfg.denied_tools, MANDATORY_DENIED_TOOL}))
        if supervisor is not None:
            self._supervisor = supervisor
        else:
            full_cmd = (
                tuple(command)
                if command is not None
                else ("npx", "-y", "@playwright/mcp@0.0.87", *self.args)
            )
            self._supervisor = McpStdioSupervisor(
                command=full_cmd,
                name="playwright",
                env=env,
                denied_tools=denied,
                teardown_timeout_ms=self.cfg.stdin_eof_teardown_ms,
            )
        self._denied_override = frozenset(denied)
        self._tool_schemas: dict[str, dict[str, Any]] = {}
        self._schemas_loaded = False

    @property
    def supervisor(self) -> McpStdioSupervisor:
        """Underlying stdio MCP supervisor."""
        return self._supervisor

    async def __aenter__(self) -> PlaywrightClient:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def start(self) -> dict[str, Any]:
        """Start the persistent ``@playwright/mcp`` subprocess."""
        self._tool_schemas.clear()
        self._schemas_loaded = False
        return await self._supervisor.start()

    async def ping(self) -> bool:
        """Check ``@playwright/mcp`` subprocess liveness."""
        return await self._supervisor.ping()

    async def _resolve_target_schema(self, tool_name: str) -> tuple[str, dict[str, Any]]:
        """Discover whether ``tool_name`` expects ``target`` (v0.0.87+) or legacy ``ref``."""
        if not self._schemas_loaded:
            self._schemas_loaded = True
            with contextlib.suppress(Exception):
                for tool in await self._supervisor.list_tools():
                    if isinstance(tool.input_schema, dict):
                        self._tool_schemas[tool.name] = tool.input_schema
        schema = self._tool_schemas.get(tool_name, {})
        raw_props = schema.get("properties") if isinstance(schema, dict) else None
        props = raw_props if isinstance(raw_props, dict) else {}
        if "target" in props:
            return ("target", props)
        if "ref" in props:
            return ("ref", props)
        return ("target", props)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> McpCallResult:
        """Invoke a Playwright MCP tool, enforcing ``browser_run_code_unsafe`` denial."""
        if name.strip() in self._denied_override:
            from opendive_mcp.supervisor import ToolDeniedError

            raise ToolDeniedError(name)
        return await self._supervisor.call_tool(name, arguments)

    async def navigate(self, url: str) -> McpCallResult:
        """Navigate the active browser tab to ``url``."""
        return await self.call_tool("browser_navigate", {"url": url})

    async def snapshot(
        self,
        *,
        max_tokens: int | None = None,
        max_nodes: int | None = None,
    ) -> PrunedSnapshot:
        """Capture and prune the browser accessibility snapshot into ``<untrusted_ui_state>``."""
        res = await self.call_tool("browser_snapshot", {})
        ok, err_text = is_mcp_call_ok(res)
        if not ok:
            raise McpError(err_text or "browser_snapshot failed")
        tokens_limit = max_tokens if max_tokens is not None else self.cfg.max_ax_tokens
        nodes_limit = max_nodes if max_nodes is not None else self.cfg.max_tree_nodes
        raw: str | dict[str, Any] = (
            res.structured_content if res.structured_content is not None else res.text
        )
        return prune_ax_snapshot(raw, max_tokens=tokens_limit, max_nodes=nodes_limit)

    async def click(self, ref: str, *, element: str = "") -> McpCallResult:
        """Click an element using schema-discovered ``target`` (default) or ``ref`` parameter."""
        param_key, props = await self._resolve_target_schema("browser_click")
        args: dict[str, Any] = {param_key: ref}
        if element and (not props or "element" in props):
            args["element"] = element
        return await self.call_tool("browser_click", args)

    async def hover(self, ref: str, *, element: str = "") -> McpCallResult:
        """Hover an element using schema-discovered ``target`` (default) or ``ref`` parameter."""
        param_key, props = await self._resolve_target_schema("browser_hover")
        args: dict[str, Any] = {param_key: ref}
        if element and (not props or "element" in props):
            args["element"] = element
        return await self.call_tool("browser_hover", args)

    async def type_text(
        self,
        ref: str,
        text: str,
        *,
        submit: bool = False,
        element: str = "",
    ) -> McpCallResult:
        """Type text into an element using schema-discovered ``target`` (default) or ``ref``."""
        param_key, props = await self._resolve_target_schema("browser_type")
        args: dict[str, Any] = {param_key: ref, "text": text, "submit": submit}
        if element and (not props or "element" in props):
            args["element"] = element
        return await self.call_tool("browser_type", args)

    async def close(self) -> None:
        """Close the browser session best-effort and tear down the subprocess group."""
        if self._supervisor.is_running:
            with contextlib.suppress(McpError):
                await self._supervisor.call_tool("browser_close", {}, timeout_s=0.25)
        await self._supervisor.stop()
