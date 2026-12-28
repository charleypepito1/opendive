"""Bidirectional MCP Server (``opendive mcp``) for Claude Code, Codex, Cursor, and Antigravity.

Supports default stdio JSON-RPC 2.0 and optional loopback-only (``127.0.0.1``)
Bearer-authenticated HTTP. Enforces detached dry-run degradation whenever OpenDive's
GUI shell & kill-switch are not attached so external agents can never bypass human safety.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import secrets
import sys
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from opendive_daemon.agent_loop import LiveAgentLoop
from opendive_daemon.headless import HeadlessDaemon
from opendive_mcp.planner_llm import PlannerStep
from opendive_protocol.actions import ContextProbe
from opendive_protocol.events import (
    DaemonState,
    ExecutionMode,
    OverlayHighlightEvent,
    ScreenRect,
    TriggerSource,
)
from opendive_router.safety_gate import (
    check_name_floor_override,
    is_clipboard_paste_action,
    is_denied_shell_text,
)
from opendive_router.structured_router import LocalHeuristicDecider

MCP_PROTOCOL_VERSION = "2025-11-25"


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "opendive_run_task",
            "description": "Run a multi-step desktop/browser task locally through OpenDive's safety-gated daemon.",
            "inputSchema": {
                "type": "object",
                "properties": {"goal": {"type": "string"}, "max_steps": {"type": "integer", "minimum": 1, "maximum": 25}},
                "required": ["goal"],
                "additionalProperties": False,
            },
        },
        {
            "name": "opendive_observe",
            "description": "Return pruned #1..#N AX/DOM UI state (<=1500 tokens), honoring Blindfold and Single-App scope.",
            "inputSchema": {
                "type": "object",
                "properties": {"prefer_browser": {"type": "boolean"}},
                "additionalProperties": False,
            },
        },
        {
            "name": "opendive_act",
            "description": "Execute one safety-gated action. Raw (x, y) coordinates must lie near recently observed bounds.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["click", "type", "press", "scroll", "navigate"]},
                    "target_ref": {"type": "string"},
                    "text": {"type": "string"},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
        {
            "name": "opendive_point",
            "description": "Render a non-destructive visual reticle on OpenDive's click-through overlay canvas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "width": {"type": "number", "default": 48},
                    "height": {"type": "number", "default": 48},
                    "label": {"type": "string"},
                },
                "required": ["x", "y", "label"],
                "additionalProperties": False,
            },
        },
        {
            "name": "opendive_decide",
            "description": "Query OpenDive's Tier-1 router (with offline heuristic fallback) for bounded intent/risk checks.",
            "inputSchema": {
                "type": "object",
                "properties": {"utterance": {"type": "string"}},
                "required": ["utterance"],
                "additionalProperties": False,
            },
        },
        {
            "name": "opendive_tasks",
            "description": "List daemon state, active mode, scoped app, and recent tasks.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "opendive_stop",
            "description": "Immediately abort any running OpenDive task and release held keys.",
            "inputSchema": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "additionalProperties": False,
            },
        },
        {
            "name": "opendive_set_mode",
            "description": "Switch execution mode (dry_run|background|drive|guide) while idle. Detached sessions stay dry_run.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["dry_run", "background", "drive", "guide"]},
                    "scoped_app": {"type": ["string", "null"]},
                },
                "required": ["mode"],
                "additionalProperties": False,
            },
        },
    ]


@dataclass
class OpenDiveMcpServer:
    """JSON-RPC 2.0 MCP server exposing OpenDive's safety-gated executor to coding agents."""

    daemon: HeadlessDaemon
    gui_attached: bool = False
    _heuristic: LocalHeuristicDecider = field(default_factory=LocalHeuristicDecider)

    def __post_init__(self) -> None:
        if not self.gui_attached:
            self.daemon.execution_mode = ExecutionMode.DRY_RUN
            self.daemon.dry_run = True

    def _effective_mode(self) -> ExecutionMode:
        if not self.gui_attached:
            return ExecutionMode.DRY_RUN
        return self.daemon.execution_mode

    def _probe(self, utterance: str) -> ContextProbe:
        return self.daemon._build_probe(utterance, TriggerSource.CLI)

    async def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = str(request.get("method", ""))
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "opendive", "version": "0.2.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tool_definitions()}}
        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                data = await self.call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                        "structuredContent": data,
                        "isError": bool(data.get("error")),
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        mode = self._effective_mode()
        loop: LiveAgentLoop | None = self.daemon.agent_loop

        if name == "opendive_tasks":
            return {
                "state": self.daemon.fsm.state.value,
                "mode": mode.value,
                "gui_attached": self.gui_attached,
                "scoped_app": self.daemon.config.safety.scoped_app,
                "recent_actions": list(self.daemon.recent_actions[-10:]),
            }

        if name == "opendive_stop":
            reason = str(args.get("reason") or "mcp_stop")
            self.daemon.on_abort(reason)
            return {"ok": True, "state": self.daemon.fsm.state.value, "reason": reason}

        if name == "opendive_set_mode":
            requested = ExecutionMode(str(args["mode"]))
            scoped_app = args.get("scoped_app")
            if not self.gui_attached and requested != ExecutionMode.DRY_RUN:
                return {
                    "error": "detached_dry_run_only: GUI shell not attached; only dry_run mode is allowed",
                    "mode": ExecutionMode.DRY_RUN.value,
                }
            if self.daemon.fsm.state != DaemonState.IDLE:
                return {"error": f"Cannot switch mode while {self.daemon.fsm.state.value}"}
            evt = self.daemon.set_mode(requested, scoped_app=scoped_app, reason="mcp_set_mode")
            return {"ok": True, "mode": evt.mode.value, "scoped_app": evt.scoped_app}

        if name == "opendive_point":
            rect = ScreenRect(
                x=float(args["x"]),
                y=float(args["y"]),
                width=max(1.0, float(args.get("width", 48.0))),
                height=max(1.0, float(args.get("height", 48.0))),
            )
            label = str(args["label"])[:48]
            self.daemon._emit(
                OverlayHighlightEvent(
                    target_id="mcp-point",
                    bounds=rect,
                    label=label,
                    style="pulse",
                    ttl_ms=self.daemon.config.overlay.highlight_ttl_ms,
                )
            )
            return {"ok": True, "pointed": label, "bounds": rect.model_dump(mode="json")}

        if name == "opendive_decide":
            utterance = str(args["utterance"])
            probe = self._probe(utterance)
            if loop is not None and (blocked := loop._check_privacy_gates(probe)) is not None:
                return {"error": blocked, "blocked": True}
            if self.daemon.systemone_client is not None:
                outcome = await self.daemon.systemone_client.route(probe)
                res = outcome.result
                provider = outcome.provider
            else:
                res = self._heuristic.classify(probe)
                provider = "local_heuristic"
            return {
                "provider": provider,
                "is_directed_command": res.is_directed_command,
                "intent": res.intent.choice if res.intent else None,
                "needs_tier2_agent": res.needs_tier2_agent,
                "risk_level": res.risk_level.level_index if res.risk_level else 0,
            }

        if name == "opendive_observe":
            if loop is None:
                return {"error": "LiveAgentLoop not configured"}
            probe = self._probe("observe")
            blocked = loop._check_privacy_gates(probe)
            if blocked is not None:
                return {"error": blocked, "blocked": True}
            obs = await loop.observe(probe, prefer_browser=bool(args.get("prefer_browser", False)))
            return {
                "source": obs.source,
                "snapshot": obs.snapshot.text,
                "elements_count": len(obs.snapshot.elements),
                "observation_ms": round(obs.observation_ms, 2),
            }

        if name == "opendive_act":
            if loop is None:
                return {"error": "LiveAgentLoop not configured"}
            action = str(args["action"])
            target_ref = args.get("target_ref")
            text = args.get("text")
            if text and is_denied_shell_text(str(text)):
                return {"error": "Blocked by DENY_TEXT safety policy", "blocked": True}
            if check_name_floor_override(str(target_ref or "")) or is_clipboard_paste_action(action, str(text or "")):
                return {"error": "Action requires explicit human RED confirmation in GUI", "requires_confirmation": True}
            if "x" in args and "y" in args and not loop.is_near_observed_bounds(float(args["x"]), float(args["y"])):
                return {"error": "Rejected raw (x, y) outside recently observed element bounds"}
            probe = self._probe(f"{action} {target_ref or ''}".strip())
            blocked = loop._check_privacy_gates(probe)
            if blocked is not None:
                return {"error": blocked, "blocked": True}
            if action == "navigate" and text:
                nav_blocked = loop._check_privacy_gates(ContextProbe(utterance=str(text), active_url=str(text)))
                if nav_blocked is not None:
                    return {"error": nav_blocked, "blocked": True}
            if mode == ExecutionMode.DRY_RUN:
                return {"ok": True, "dry_run": True, "message": f"[dry-run] Would {action} {target_ref or ''}".strip()}
            obs = await loop.observe(probe)
            resolved_el = obs.snapshot.resolve_target(str(target_ref)) if target_ref is not None else None
            if resolved_el is not None and check_name_floor_override(resolved_el.label):
                return {"error": "Action requires explicit human RED confirmation in GUI", "requires_confirmation": True}
            step = PlannerStep(
                action=action,  # type: ignore[arg-type]
                target_ref=str(target_ref) if target_ref is not None else None,
                text=str(text) if text is not None else None,
                reasoning="mcp_act",
            )
            from opendive_daemon.agent_backends import dispatch_mcp_step

            ok, msg, tier = await dispatch_mcp_step(
                step, probe, obs, mode, ocu=await loop._ensure_ocu(), playwright=await loop._ensure_playwright() if obs.source == "dom" else None
            )
            return {"ok": ok, "message": msg, "tier": tier.value}

        if name == "opendive_run_task":
            goal = str(args["goal"])
            if not self.gui_attached:
                self.daemon.execution_mode = ExecutionMode.DRY_RUN
                self.daemon.dry_run = True
            outcome = await asyncio.to_thread(self.daemon.on_utterance, goal, TriggerSource.CLI)
            return {
                "status": outcome.status,
                "mode": self._effective_mode().value,
                "tier": outcome.tier,
                "message": outcome.message,
                "total_ms": round(outcome.total_ms, 2),
            }

        return {"error": f"Unknown tool: {name}"}


async def serve_mcp_stdio(server: OpenDiveMcpServer) -> int:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages on stdin/stdout."""
    loop = asyncio.get_running_loop()
    while True:
        raw_line = await loop.run_in_executor(None, sys.stdin.readline)
        if not raw_line:
            return 0
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            print(json.dumps(err, separators=(",", ":")), flush=True)
            continue
        resp = await server.handle_jsonrpc(req)
        if resp is not None:
            print(json.dumps(resp, separators=(",", ":")), flush=True)


def run_mcp_http(
    server: OpenDiveMcpServer,
    *,
    port: int = 0,
    bearer_token: str | None = None,
) -> tuple[HTTPServer, str, str]:
    """Bind strictly to ``127.0.0.1`` with mandatory 256-bit Bearer authentication."""
    token = (bearer_token or os.environ.get("OPENDIVE_MCP_TOKEN", "").strip() or secrets.token_hex(32))
    handle: Callable[[dict[str, Any]], Coroutine[Any, Any, dict[str, Any] | None]] = server.handle_jsonrpc

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {token}"
            if not hmac.compare_digest(auth, expected):
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                resp = asyncio.run(handle(req))
            except Exception as exc:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
                return
            body = json.dumps(resp or {}, separators=(",", ":")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", port), _Handler)
    bound_port = httpd.server_address[1]
    return httpd, f"http://127.0.0.1:{bound_port}/mcp", token


__all__ = ["MCP_PROTOCOL_VERSION", "OpenDiveMcpServer", "run_mcp_http", "serve_mcp_stdio"]
