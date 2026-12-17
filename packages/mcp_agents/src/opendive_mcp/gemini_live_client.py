"""Google ``gemini-4-live`` bidirectional WebSocket client with local epoch supremacy & safe tool bridge."""

from __future__ import annotations

import base64
import inspect
import json
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from websockets.asyncio.client import connect

DEFAULT_GEMINI_LIVE_MODEL = "gemini-4-live"
DEFAULT_GEMINI_REST_URL = "https://generativelanguage.googleapis.com/v1beta"
MAX_VIDEO_FPS = 1.0


def build_gemini_live_ws_url(base_url: str = DEFAULT_GEMINI_REST_URL) -> str:
    """Build the ``BidiGenerateContent`` WebSocket endpoint from a Gemini REST base URL."""
    parsed = urlparse(base_url or DEFAULT_GEMINI_REST_URL)
    if parsed.scheme in {"ws", "wss"} and "BidiGenerateContent" in parsed.path:
        return base_url
    scheme = "ws" if parsed.scheme in {"http", "ws"} else "wss"
    host = parsed.netloc or "generativelanguage.googleapis.com"
    segs = [s for s in parsed.path.split("/") if s]
    ver = segs[0] if segs and segs[0].startswith("v") else "v1beta"
    return f"{scheme}://{host}/ws/google.ai.generativelanguage.{ver}.GenerativeService.BidiGenerateContent"


@dataclass(frozen=True, slots=True)
class LiveToolDeclaration:
    """Function tool declaration exposed to ``gemini-4-live``."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeminiLiveConfig:
    """Session settings for ``gemini-4-live`` real-time voice+vision control."""

    model: str = DEFAULT_GEMINI_LIVE_MODEL
    base_url: str = DEFAULT_GEMINI_REST_URL
    response_modalities: tuple[str, ...] = ("AUDIO",)
    thinking_level: str = "MINIMAL"
    max_fps: float = MAX_VIDEO_FPS
    audio_sample_rate: int = 16000
    enable_context_compression: bool = True
    enable_session_resumption: bool = True
    activity_handling: str = "START_OF_ACTIVITY_INTERRUPTS"
    non_blocking_tools: bool = True

    def min_frame_interval_s(self) -> float:
        return 1.0 / min(max(self.max_fps, 0.05), MAX_VIDEO_FPS)


def build_live_setup_payload(
    cfg: GeminiLiveConfig,
    *,
    system_instruction: str = "",
    tools: Sequence[LiveToolDeclaration] = (),
    resumption_handle: str | None = None,
) -> dict[str, Any]:
    """Construct the ``BidiGenerateContentSetup`` message."""
    model_res = cfg.model if cfg.model.startswith("models/") else f"models/{cfg.model}"
    gen_cfg: dict[str, Any] = {"responseModalities": list(cfg.response_modalities)}
    if cfg.thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": cfg.thinking_level}

    setup: dict[str, Any] = {
        "model": model_res,
        "generationConfig": gen_cfg,
        "outputAudioTranscription": {},
        "inputAudioTranscription": {},
        "realtimeInputConfig": {"activityHandling": cfg.activity_handling},
    }
    if system_instruction:
        setup["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if tools:
        setup["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        **({"parameters": t.parameters} if t.parameters else {}),
                        **({"behavior": "NON_BLOCKING"} if cfg.non_blocking_tools else {}),
                    }
                    for t in tools
                ]
            }
        ]
    if cfg.enable_context_compression:
        setup["contextWindowCompression"] = {"slidingWindow": {}}
    if cfg.enable_session_resumption:
        setup["sessionResumption"] = {"handle": resumption_handle} if resumption_handle else {}
    return {"setup": setup}


@dataclass(frozen=True, slots=True)
class LiveServerEvent:
    """Normalized server frame emitted by ``GeminiLiveClient``."""

    kind: str  # setup_complete | text | tool_call | tool_call_cancellation | interrupted | resumption | turn_complete
    text: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    cancelled_ids: tuple[str, ...] = ()
    handle: str | None = None
    epoch: int = 0


@dataclass(frozen=True, slots=True)
class ToolBridgeResult:
    """Outcome of routing one Gemini Live ``functionCall`` through ``SafeLiveToolBridge``."""

    call_id: str
    name: str
    executed: bool
    ok: bool
    reason_code: str
    response: dict[str, Any]


GateCheckFn = Callable[[str, int, str, str], Any]
ToolHandlerFn = Callable[[str, dict[str, Any]], Any]


def _normalize_gate_decision(raw: Any) -> tuple[bool, str]:
    """Accept ``GateDecision``, ``(allowed, reason_code)``, or ``bool`` from ``gate_check``."""
    if hasattr(raw, "allowed") and hasattr(raw, "reason_code"):
        return bool(raw.allowed), str(raw.reason_code)
    if isinstance(raw, tuple) and len(raw) == 2:
        return bool(raw[0]), str(raw[1])
    if isinstance(raw, bool):
        return raw, "allowed" if raw else "denied"
    return False, "gate_error"


class GeminiLiveClient:
    """Persistent bidirectional WebSocket client for ``gemini-4-live`` with local epoch supremacy."""

    def __init__(self, api_key: str, cfg: GeminiLiveConfig | None = None, *, initial_epoch: int = 0) -> None:
        if not api_key.strip():
            raise ValueError("GeminiLiveClient requires a paid GEMINI_API_KEY")
        self.api_key = api_key.strip()
        self.cfg = cfg or GeminiLiveConfig()
        self._ws: Any = None
        self._last_frame_ts = 0.0
        self.resumption_handle: str | None = None
        self._epoch: int = int(initial_epoch)
        self.last_epoch_reason: str = ""
        self.cancelled_tool_ids: set[str] = set()
        self.pending_tool_ids: set[str] = set()

    @property
    def current_epoch(self) -> int:
        """Return the local monotonic execution epoch."""
        return self._epoch

    def bump_epoch(self, reason: str = "external") -> int:
        """Advance the local epoch monotonically on barge-in, cancellation, or HOLD."""
        self._epoch += 1
        self.last_epoch_reason = reason
        return self._epoch

    async def connect(
        self, *, system_instruction: str = "", tools: Sequence[LiveToolDeclaration] = ()
    ) -> None:
        ws_url = build_gemini_live_ws_url(self.cfg.base_url)
        self._ws = await connect(
            ws_url, additional_headers={"x-goog-api-key": self.api_key}, max_size=16 * 1024 * 1024
        )
        setup = build_live_setup_payload(
            self.cfg, system_instruction=system_instruction, tools=tools, resumption_handle=self.resumption_handle
        )
        await self._ws.send(json.dumps(setup))

    async def send_audio_pcm16(self, pcm16: bytes) -> None:
        if self._ws is None or not pcm16:
            return
        msg = {
            "realtimeInput": {
                "audio": {
                    "mimeType": f"audio/pcm;rate={self.cfg.audio_sample_rate}",
                    "data": base64.b64encode(pcm16).decode("ascii"),
                }
            }
        }
        await self._ws.send(json.dumps(msg))

    async def send_video_jpeg(self, jpeg_bytes: bytes, *, force: bool = False) -> bool:
        """Send a 720p JPEG frame subject to the ``<= 1 fps`` Live API rate cap."""
        if self._ws is None or not jpeg_bytes:
            return False
        now = time.monotonic()
        if not force and (now - self._last_frame_ts) < self.cfg.min_frame_interval_s():
            return False
        self._last_frame_ts = now
        msg = {
            "realtimeInput": {
                "video": {"mimeType": "image/jpeg", "data": base64.b64encode(jpeg_bytes).decode("ascii")}
            }
        }
        await self._ws.send(json.dumps(msg))
        return True

    async def send_tool_response(self, call_id: str, name: str, response: dict[str, Any]) -> None:
        self.pending_tool_ids.discard(call_id)
        if self._ws is None:
            return
        msg = {"toolResponse": {"functionResponses": [{"id": call_id, "name": name, "response": response}]}}
        await self._ws.send(json.dumps(msg))

    def _parse_server_frame(self, data: dict[str, Any]) -> list[LiveServerEvent]:
        out: list[LiveServerEvent] = []
        if "setupComplete" in data:
            out.append(LiveServerEvent(kind="setup_complete", epoch=self._epoch))
        res_upd = data.get("sessionResumptionUpdate")
        if isinstance(res_upd, dict) and res_upd.get("newHandle"):
            self.resumption_handle = str(res_upd["newHandle"])
            out.append(LiveServerEvent(kind="resumption", handle=self.resumption_handle, epoch=self._epoch))
        sc = data.get("serverContent")
        if isinstance(sc, dict):
            if sc.get("interrupted"):
                self.bump_epoch("interrupted")
                out.append(LiveServerEvent(kind="interrupted", epoch=self._epoch))
            out_tx = sc.get("outputTranscription")
            if isinstance(out_tx, dict) and out_tx.get("text"):
                out.append(LiveServerEvent(kind="text", text=str(out_tx["text"]), epoch=self._epoch))
            if sc.get("turnComplete"):
                out.append(LiveServerEvent(kind="turn_complete", epoch=self._epoch))
        tcc = data.get("toolCallCancellation")
        if isinstance(tcc, dict):
            ids = tuple(str(i) for i in tcc.get("ids", []) if i is not None and str(i))
            if ids:
                self.cancelled_tool_ids.update(ids)
                self.bump_epoch("tool_call_cancellation")
                out.append(LiveServerEvent(kind="tool_call_cancellation", cancelled_ids=ids, epoch=self._epoch))
        tc = data.get("toolCall")
        if isinstance(tc, dict):
            calls = tuple(c for c in tc.get("functionCalls", []) if isinstance(c, dict))
            if calls:
                for call in calls:
                    cid = str(call.get("id") or "")
                    if cid:
                        self.pending_tool_ids.add(cid)
                out.append(LiveServerEvent(kind="tool_call", tool_calls=calls, epoch=self._epoch))
        return out

    async def events(self) -> AsyncIterator[LiveServerEvent]:
        if self._ws is None:
            return
        async for raw in self._ws:
            data = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
            if isinstance(data, dict):
                for evt in self._parse_server_frame(data):
                    yield evt

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()


class SafeLiveToolBridge:
    """Epoch-enforcing, non-wedging tool-call bridge for ``GeminiLiveClient``.

    Authorizes every ``functionCall`` via ``gate_check(task_id, epoch, op, target)`` before
    side effects execute and guarantees 1:1 ``FunctionResponse`` emission via
    ``client.send_tool_response()`` on cancellation, stale epoch, denial, or crash.
    """

    def __init__(
        self,
        client: GeminiLiveClient,
        handler: ToolHandlerFn,
        *,
        gate_check: GateCheckFn | None = None,
        task_id: str = "gemini-live",
    ) -> None:
        self.client, self.handler = client, handler
        self.gate_check, self.task_id = gate_check, task_id
        self.responded_tool_ids: list[str] = []

    def cancel_external(self, reason: str = "external_cancel") -> int:
        """Enforce local epoch supremacy on HOLD, 2xEsc, or external cancellation."""
        return self.client.bump_epoch(reason)

    def _stale_or_cancelled(self, call_id: str, expected_epoch: int) -> str | None:
        if call_id and call_id in self.client.cancelled_tool_ids:
            return "cancelled"
        if expected_epoch != self.client.current_epoch:
            return "epoch_stale"
        return None

    async def _run_gate(self, expected_epoch: int, op: str, target: str) -> tuple[bool, str]:
        if self.gate_check is None:
            return True, "allowed"
        try:
            decision = self.gate_check(self.task_id, expected_epoch, op, target)
            if inspect.isawaitable(decision):
                decision = await decision
            return _normalize_gate_decision(decision)
        except Exception as exc:
            return False, f"gate_error:{exc}"

    async def handle_tool_call(self, call: dict[str, Any], *, call_epoch: int | None = None) -> ToolBridgeResult:
        """Gate, execute (only if safe & fresh), and emit exactly one ``FunctionResponse``."""
        call_id = str(call.get("id") or "")
        name = str(call.get("name") or "unknown")
        raw_args = call.get("args")
        args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
        op = str(args.get("op") or args.get("action") or name)
        target = str(args.get("target") or args.get("ref") or args.get("url") or args.get("app") or name)
        expected_epoch = self.client.current_epoch if call_epoch is None else int(call_epoch)
        if call_id:
            self.client.pending_tool_ids.add(call_id)

        executed, ok, reason_code = False, False, "tool_error"
        payload: dict[str, Any] = {"ok": False, "reason_code": "tool_error", "epoch": self.client.current_epoch}
        try:
            pre_deny = self._stale_or_cancelled(call_id, expected_epoch)
            if pre_deny is not None:
                reason_code = pre_deny
                payload = {"ok": False, "reason_code": pre_deny, "epoch": self.client.current_epoch}
            else:
                allowed, gate_reason = await self._run_gate(expected_epoch, op, target)
                post_gate_deny = self._stale_or_cancelled(call_id, expected_epoch)
                if not allowed:
                    reason_code = gate_reason
                    payload = {"ok": False, "reason_code": gate_reason, "epoch": self.client.current_epoch}
                elif post_gate_deny is not None:
                    reason_code = post_gate_deny
                    payload = {"ok": False, "reason_code": post_gate_deny, "epoch": self.client.current_epoch}
                else:
                    executed = True
                    try:
                        raw_out = self.handler(name, args)
                        if inspect.isawaitable(raw_out):
                            raw_out = await raw_out
                    except Exception as exc:
                        reason_code = "tool_error"
                        payload = {"ok": False, "reason_code": "tool_error", "error": str(exc), "epoch": self.client.current_epoch}
                    else:
                        post_run_deny = self._stale_or_cancelled(call_id, expected_epoch)
                        if post_run_deny is not None:
                            reason_code = post_run_deny
                            payload = {"ok": False, "reason_code": post_run_deny, "epoch": self.client.current_epoch}
                        elif isinstance(raw_out, dict):
                            payload = dict(raw_out)
                            payload.setdefault("ok", True)
                            ok = bool(payload["ok"])
                            reason_code = str(payload.get("reason_code", "ok" if ok else "tool_error"))
                        else:
                            ok, reason_code = True, "ok"
                            payload = {"ok": True, "result": raw_out}
        finally:
            await self.client.send_tool_response(call_id, name, payload)
            self.responded_tool_ids.append(call_id)
        return ToolBridgeResult(call_id=call_id, name=name, executed=executed, ok=ok, reason_code=reason_code, response=payload)

    async def handle_tool_calls(
        self, calls: Sequence[dict[str, Any]], *, call_epoch: int | None = None
    ) -> list[ToolBridgeResult]:
        """Process a batch of function calls, guaranteeing 1:1 ``FunctionResponse`` emission."""
        return [await self.handle_tool_call(call, call_epoch=call_epoch) for call in calls]

    async def process_event(self, event: LiveServerEvent) -> list[ToolBridgeResult]:
        """Handle a ``LiveServerEvent`` emitted by ``GeminiLiveClient.events()``."""
        return await self.handle_tool_calls(event.tool_calls, call_epoch=event.epoch) if event.kind == "tool_call" else []


__all__ = [
    "DEFAULT_GEMINI_LIVE_MODEL",
    "DEFAULT_GEMINI_REST_URL",
    "GateCheckFn",
    "GeminiLiveClient",
    "GeminiLiveConfig",
    "LiveServerEvent",
    "LiveToolDeclaration",
    "SafeLiveToolBridge",
    "ToolBridgeResult",
    "ToolHandlerFn",
    "build_gemini_live_ws_url",
    "build_live_setup_payload",
]
