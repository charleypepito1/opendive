"""Google ``gemini-4-live`` bidirectional WebSocket client for real-time voice+vision.

Adapted from Freefall's MIT-licensed ``providers/gemini_live.py``:
- Streams 16 kHz mono PCM16LE audio + change-gated ``<= 1 fps`` 720p JPEG frames over
  ``BidiGenerateContent``.
- Enables ``thinkingLevel="MINIMAL"`` for sub-second first action, ``contextWindowCompression``
  (survives past 2 min), ``sessionResumption`` (survives ~10 min socket rotations),
  ``START_OF_ACTIVITY_INTERRUPTS`` voice barge-in, and ``NON_BLOCKING`` tool calls.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import AsyncIterator, Sequence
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
        fps = min(max(self.max_fps, 0.05), MAX_VIDEO_FPS)
        return 1.0 / fps


def build_live_setup_payload(
    cfg: GeminiLiveConfig,
    *,
    system_instruction: str = "",
    tools: Sequence[LiveToolDeclaration] = (),
    resumption_handle: str | None = None,
) -> dict[str, Any]:
    """Construct the ``BidiGenerateContentSetup`` message."""
    model_res = cfg.model if cfg.model.startswith("models/") else f"models/{cfg.model}"
    gen_cfg: dict[str, Any] = {
        "responseModalities": list(cfg.response_modalities),
    }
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
        res: dict[str, Any] = {}
        if resumption_handle:
            res["handle"] = resumption_handle
        setup["sessionResumption"] = res
    return {"setup": setup}


@dataclass(frozen=True, slots=True)
class LiveServerEvent:
    """Normalized server frame emitted by ``GeminiLiveClient``."""

    kind: str  # "setup_complete" | "text" | "tool_call" | "interrupted" | "resumption" | "turn_complete"
    text: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    handle: str | None = None


class GeminiLiveClient:
    """Persistent bidirectional WebSocket client for ``gemini-4-live``."""

    def __init__(self, api_key: str, cfg: GeminiLiveConfig | None = None) -> None:
        if not api_key.strip():
            raise ValueError("GeminiLiveClient requires a paid GEMINI_API_KEY")
        self.api_key = api_key.strip()
        self.cfg = cfg or GeminiLiveConfig()
        self._ws: Any = None
        self._last_frame_ts = 0.0
        self.resumption_handle: str | None = None

    async def connect(
        self,
        *,
        system_instruction: str = "",
        tools: Sequence[LiveToolDeclaration] = (),
    ) -> None:
        ws_url = build_gemini_live_ws_url(self.cfg.base_url)
        self._ws = await connect(
            ws_url,
            additional_headers={"x-goog-api-key": self.api_key},
            max_size=16 * 1024 * 1024,
        )
        setup = build_live_setup_payload(
            self.cfg,
            system_instruction=system_instruction,
            tools=tools,
            resumption_handle=self.resumption_handle,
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
                "video": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                }
            }
        }
        await self._ws.send(json.dumps(msg))
        return True

    async def send_tool_response(self, call_id: str, name: str, response: dict[str, Any]) -> None:
        if self._ws is None:
            return
        msg = {
            "toolResponse": {
                "functionResponses": [{"id": call_id, "name": name, "response": response}]
            }
        }
        await self._ws.send(json.dumps(msg))

    async def events(self) -> AsyncIterator[LiveServerEvent]:
        if self._ws is None:
            return
        async for raw in self._ws:
            data = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
            if not isinstance(data, dict):
                continue
            if "setupComplete" in data:
                yield LiveServerEvent(kind="setup_complete")
            res_upd = data.get("sessionResumptionUpdate")
            if isinstance(res_upd, dict) and res_upd.get("newHandle"):
                self.resumption_handle = str(res_upd["newHandle"])
                yield LiveServerEvent(kind="resumption", handle=self.resumption_handle)
            sc = data.get("serverContent")
            if isinstance(sc, dict):
                if sc.get("interrupted"):
                    yield LiveServerEvent(kind="interrupted")
                out_tx = sc.get("outputTranscription")
                if isinstance(out_tx, dict) and out_tx.get("text"):
                    yield LiveServerEvent(kind="text", text=str(out_tx["text"]))
                if sc.get("turnComplete"):
                    yield LiveServerEvent(kind="turn_complete")
            tc = data.get("toolCall")
            if isinstance(tc, dict):
                calls = tuple(c for c in tc.get("functionCalls", []) if isinstance(c, dict))
                if calls:
                    yield LiveServerEvent(kind="tool_call", tool_calls=calls)

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            await ws.close()


__all__ = [
    "DEFAULT_GEMINI_LIVE_MODEL",
    "DEFAULT_GEMINI_REST_URL",
    "GeminiLiveClient",
    "GeminiLiveConfig",
    "LiveServerEvent",
    "LiveToolDeclaration",
    "build_gemini_live_ws_url",
    "build_live_setup_payload",
]
