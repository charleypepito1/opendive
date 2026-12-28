"""Universal multimodal Vision+AX computer-use planner (Codex Terra, Gemini 2.5/3 native, BYOM & Local)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from opendive_mcp import byom as _byom
from opendive_mcp import fast_vision as _fv
from opendive_mcp import openrouter_routing as _orr
from opendive_mcp import streaming_actions as _sa
from opendive_mcp import temporal_vision as _tv
from opendive_mcp import visual_parse as _vp_parse
from opendive_mcp.ax_pruner import wrap_untrusted_ui_state
from opendive_mcp.codex_app_server import (
    CodexAppServerError,
    codex_reasoning_effort_for,
    get_shared_codex_client,
)
from opendive_mcp.fast_vision import SomMarker
from opendive_mcp.visual_schema import (
    _VISION_MODEL_HINTS,
    DEFAULT_ANTHROPIC_VISION_MODEL,
    DEFAULT_CODEX_ASTRA_MODEL,
    DEFAULT_CODEX_VISION_MODEL,
    DEFAULT_GEMINI_ESCALATION_MODEL,
    DEFAULT_GEMINI_HELIUM_MODEL,
    DEFAULT_GEMINI_VISION_MODEL,
    DEFAULT_OPENAI_VISION_MODEL,
    DEFAULT_OPENROUTER_VISION_MODEL,
    TOP_VISION_CHOICES,
    VISUAL_PLANNER_SYSTEM_PROMPT,
    VisionEndpoint,
    VisualActionKind,
    VisualPlanOutcome,
    VisualPlanStep,
)
from opendive_protocol.config import OpenDiveConfig
from opendive_router.structured_router import scrub_secrets


def find_codex_binary() -> Path | None:
    """Locate the official OpenAI ``codex`` CLI binary on PATH, npm/Homebrew, or ChatGPT Desktop."""
    from opendive_mcp.subscription_cli import find_chatgpt_desktop_codex

    for name in ("codex", "codex.cmd", "codex.exe") if sys.platform == "win32" else ("codex",):
        if found := shutil.which(name):
            return Path(found)
    appdata = os.environ.get("APPDATA", "").strip()
    candidates = (
        [Path(appdata) / "npm" / n for n in ("codex.cmd", "codex.exe")] if (sys.platform == "win32" and appdata)
        else ([Path("/opt/homebrew/bin/codex"), Path("/usr/local/bin/codex")] if sys.platform == "darwin" else [])
    )
    return next((c for c in candidates if c.is_file()), None) or find_chatgpt_desktop_codex()


def _gemini_endpoint(model: str, api_key: str) -> VisionEndpoint:
    low = model.strip().lower()
    esc = DEFAULT_GEMINI_ESCALATION_MODEL if low == _fv.DEFAULT_GEMINI_FAST_MODEL else (DEFAULT_GEMINI_HELIUM_MODEL if "flash-lite" in low else None)
    return VisionEndpoint("gemini", model, _fv.gemini_native_url(model), api_key, "gemini_native", escalation_model=esc)


def _resolve_explicit_override(raw: str, source: Mapping[str, str]) -> VisionEndpoint | None:
    gem_key = source.get("GEMINI_PAID_API_KEY", "").strip() or source.get("GEMINI_API_KEY", "").strip()
    if ":" not in raw:
        low = raw.lower()
        if (low.startswith("gemini") or "helium" in low) and gem_key:
            return _gemini_endpoint(DEFAULT_GEMINI_HELIUM_MODEL if low == "helium" else raw, gem_key)
        return None
    v, m = (part.strip() for part in raw.split(":", 1))
    v = v.lower()
    if v in {"chatgpt", "codex"} and (codex_bin := find_codex_binary()) is not None:
        return VisionEndpoint("chatgpt", m or DEFAULT_CODEX_VISION_MODEL, str(codex_bin), None, "codex_cli")
    if v in {"claude", "claude_cli"}:
        from opendive_mcp.subscription_cli import (
            DEFAULT_CLAUDE_FAST_MODEL,
            find_claude_binary,
            normalize_claude_cli_model,
        )

        if (claude_bin := find_claude_binary()) is not None:
            return VisionEndpoint("claude", normalize_claude_cli_model(m, default=DEFAULT_CLAUDE_FAST_MODEL), str(claude_bin), None, "claude_cli")
    if v == "gemini" and gem_key:
        return _gemini_endpoint(m or DEFAULT_GEMINI_HELIUM_MODEL, gem_key)
    key_map = {
        "openai": ("OPENAI_API_KEY", DEFAULT_OPENAI_VISION_MODEL, _byom.DEFAULT_OPENAI_URL, "openai"),
        "anthropic": ("ANTHROPIC_API_KEY", DEFAULT_ANTHROPIC_VISION_MODEL, _byom.DEFAULT_ANTHROPIC_URL, "anthropic"),
        "openrouter": ("OPENROUTER_API_KEY", DEFAULT_OPENROUTER_VISION_MODEL, _byom.DEFAULT_OPENROUTER_URL, "openai"),
        "groq": ("GROQ_API_KEY", "meta-llama/llama-4-scout-17b-16e-instruct", _byom.DEFAULT_GROQ_URL, "openai"),
        "deepseek": ("DEEPSEEK_API_KEY", "deepseek-chat", _byom.DEFAULT_DEEPSEEK_URL, "openai"),
    }
    if v in key_map and (key := source.get(key_map[v][0], "").strip()):
        _, d_model, url, wire = key_map[v]
        return VisionEndpoint(v, m or d_model, url, key, wire)
    return None


def resolve_vision_planner_endpoint(
    config: OpenDiveConfig | None = None, *, env: Mapping[str, str] | None = None, probe_local: bool = True,
) -> VisionEndpoint | None:
    """Select the best available multimodal VLM (Explicit -> OpenAI/Codex -> Cloud -> Local Vision)."""
    cfg = config or OpenDiveConfig()
    source = os.environ if env is None else env
    override = source.get("OPENDIVE_VISION_MODEL", "").strip()
    cfg_vlm = (cfg.vision.cloud_vlm_model or "").strip()
    if not override and cfg_vlm and cfg_vlm != "gemini-3.5-flash-lite":
        override = cfg_vlm
    byom_p, byom_m = cfg.router.byom_provider, cfg.router.byom_model
    if override and (explicit := _resolve_explicit_override(override, source)) is not None:
        return explicit
    fallback_override = "" if ":" in override else override
    _low_fb = fallback_override.lower()
    fb_openai = fallback_override if (fallback_override and not _low_fb.startswith(("gemini", "claude"))) else ""
    fb_gemini = fallback_override if (fallback_override and not _low_fb.startswith(("gpt-", "claude", "o1", "o3", "o4"))) else ""
    fb_anthropic = fallback_override if (fallback_override and not _low_fb.startswith(("gemini", "gpt-", "o1", "o3", "o4"))) else ""

    if key := source.get("OPENAI_API_KEY", "").strip():
        return VisionEndpoint("openai", fb_openai or (byom_m if byom_p == "openai" and byom_m else DEFAULT_OPENAI_VISION_MODEL), _byom.DEFAULT_OPENAI_URL, key, "openai")
    gem_key = source.get("GEMINI_PAID_API_KEY", "").strip() or source.get("GEMINI_API_KEY", "").strip()
    prefer_gemini = bool(cfg.router.provider_order) and cfg.router.provider_order[0].strip().lower() == "gemini"
    if prefer_gemini and len(gem_key) >= 20 and "placeholder" not in gem_key.lower():
        return _gemini_endpoint(fb_gemini or (byom_m if byom_p == "gemini" and byom_m else DEFAULT_GEMINI_HELIUM_MODEL), gem_key)
    if (codex_bin := find_codex_binary()) is not None:
        return VisionEndpoint("chatgpt", fb_openai or (byom_m if byom_p in {"chatgpt", "codex"} and byom_m else DEFAULT_CODEX_VISION_MODEL), str(codex_bin), None, "codex_cli")
    if key := source.get("ANTHROPIC_API_KEY", "").strip():
        return VisionEndpoint("anthropic", fb_anthropic or (byom_m if byom_p == "anthropic" and byom_m else DEFAULT_ANTHROPIC_VISION_MODEL), _byom.DEFAULT_ANTHROPIC_URL, key, "anthropic")
    if gem_key:
        return _gemini_endpoint(fb_gemini or (byom_m if byom_p == "gemini" and byom_m else DEFAULT_GEMINI_VISION_MODEL), gem_key)
    if key := source.get("OPENROUTER_API_KEY", "").strip():
        return VisionEndpoint("openrouter", fallback_override or DEFAULT_OPENROUTER_VISION_MODEL, _byom.DEFAULT_OPENROUTER_URL, key, "openai")

    if probe_local:
        for rt in _byom.probe_local_runtimes(env=source, timeout_s=0.4):
            if rt.reachable and rt.models:
                vision_model = next((m for m in rt.models if any(tok in m.lower() for tok in _VISION_MODEL_HINTS)), None)
                if vision_model is not None:
                    return VisionEndpoint(
                        provider=rt.runtime, model=vision_model, url=rt.chat_url, api_key=None,
                        wire_format="ollama" if rt.runtime == "ollama" else "openai",
                        disable_thinking=cfg.router.ollama_disable_thinking,
                    )
    return None


def _parse_visual_steps_json(
    raw: str, *, som_markers: Mapping[int, SomMarker] | None = None,
) -> tuple[VisualPlanStep, ...]:
    """Validate the whole response before releasing any actions to the executor."""
    return _vp_parse.parse_visual_steps_json(raw, step_model=VisualPlanStep, som_markers=som_markers)


def _parse_visual_step_json(raw: str, *, som_markers: Mapping[int, SomMarker] | None = None) -> VisualPlanStep:
    return _parse_visual_steps_json(raw, som_markers=som_markers)[0]


def _run_codex_exec_sync(
    codex_bin: str, model: str, screenshot_png: bytes, full_prompt: str, timeout_s: float,
) -> str:
    """Invoke ``codex exec`` headlessly with a temporary screenshot deleted immediately in ``finally``."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="opendive-codex-"))
    img_path, out_path = tmp_dir / "screen.png", tmp_dir / "last_msg.txt"
    try:
        img_path.write_bytes(screenshot_png)
        cmd = [
            codex_bin, "exec", "-m", model, "-i", str(img_path),
            "--ephemeral", "--sandbox", "read-only", "--skip-git-repo-check",
            "-c", f"model_reasoning_effort={codex_reasoning_effort_for(model)}", "-o", str(out_path), "-",
        ]
        kwargs: dict[str, Any] = {
            "input": full_prompt, "capture_output": True, "text": True,
            "encoding": "utf-8", "errors": "replace", "timeout": timeout_s, "check": False,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(cmd, **kwargs)
        if out_path.is_file():
            content = out_path.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                return content
        if proc.returncode != 0:
            err = scrub_secrets((proc.stderr or proc.stdout or "").strip()[:260])
            raise RuntimeError(f"codex exec failed (exit {proc.returncode}): {err}")
        return (proc.stdout or "").strip()
    finally:
        with contextlib.suppress(OSError):
            img_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)
            tmp_dir.rmdir()


class VisualPlannerClient:
    """Thin-HTTP + Codex-CLI multimodal Vision+AX planner driving universal desktop actions."""

    def __init__(
        self, endpoint: VisionEndpoint, *, timeout_s: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None, use_app_server: bool = True,
    ) -> None:
        fast_cloud = endpoint.wire_format in {"gemini_native", "openai", "anthropic"} and endpoint.provider not in {"ollama", "lm_studio", "llama_server"}
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s) if timeout_s is not None else (14.0 if fast_cloud else 35.0)
        self._transport, self._use_app_server = transport, use_app_server
        self._http_client: httpx.AsyncClient | None = None

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = _fv.create_pooled_async_client(timeout_s=self.timeout_s, transport=self._transport)
        return self._http_client

    async def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
        self._http_client = None

    @property
    def supports_text_only_turns(self) -> bool:
        """Return True when this endpoint can execute zero-image text-delta turns."""
        return self.endpoint.wire_format in {"gemini_native", "openai", "anthropic", "ollama"}

    async def _post_gemini_native(
        self, *, user_prompt: str, screenshot_bytes: bytes | None, image_mime: str,
        som_markers: Mapping[int, SomMarker] | None, media_resolution: str, compact_dialog: bool, t0: float,
        temporal_frames: Sequence[Any] | None = None, prefer_escalation: bool = False,
    ) -> VisualPlanOutcome:
        ep, client = self.endpoint, self._get_http_client()
        headers = {"Content-Type": "application/json", "Accept": "application/json", **({"x-goog-api-key": ep.api_key} if ep.api_key else {})}
        attempts: list[tuple[str, str]] = [(ep.model, ep.url)]
        if ep.escalation_model and ep.escalation_model != ep.model:
            esc_pair = (ep.escalation_model, _fv.gemini_native_url(ep.escalation_model))
            attempts = [esc_pair, (ep.model, ep.url)] if prefer_escalation else [(ep.model, ep.url), esc_pair]
        last_err: Exception | None = None
        for active_model, active_url in attempts:
            # Next-gen thinking models count thinking tokens inside maxOutputTokens; start at 2048 (retry 3072 only on MAX_TOKENS).
            token_tiers = (2048, 3072) if _fv.is_gemini_next_gen_model(active_model) else (1024, 2048)
            for out_tokens in token_tiers:
                if screenshot_bytes and temporal_frames is not None and len(temporal_frames) >= 2:
                    payload = _tv.build_multiframe_request(temporal_frames, user_prompt, model=active_model, provider="gemini", system_prompt=VISUAL_PLANNER_SYSTEM_PROMPT, max_output_tokens=out_tokens, high_res_now=(media_resolution.lower() == "high"), now_som_overlay_fn=lambda _raw: screenshot_bytes)
                else:
                    payload = _fv.build_gemini_vision_payload(active_model, VISUAL_PLANNER_SYSTEM_PROMPT, user_prompt, screenshot_bytes, image_mime=image_mime, max_output_tokens=out_tokens, media_resolution=media_resolution, compact_dialog=compact_dialog, json_mode=True)
                try:
                    resp = await client.post(active_url, json=payload, headers=headers)
                    if resp.status_code in {401, 403}:
                        raise PermissionError(scrub_secrets(f"Vision planner HTTP {resp.status_code}: {resp.text[:240]}"))
                    if resp.status_code >= 400:
                        raise RuntimeError(scrub_secrets(f"Vision planner HTTP {resp.status_code}: {resp.text[:240]}"))
                    body = resp.json()
                    finish_reason = _fv.gemini_finish_reason(body)
                    if not (raw_text := _fv.parse_gemini_native_text(body)):
                        last_err = ValueError(f"Empty Gemini response from {active_model} (finishReason={finish_reason})")
                        continue
                    try:
                        steps = _parse_visual_steps_json(raw_text, som_markers=som_markers)
                    except ValueError as parse_exc:
                        last_err = parse_exc
                        if finish_reason == "MAX_TOKENS" and out_tokens < token_tiers[-1]:
                            continue
                        break
                    return VisualPlanOutcome(step=steps[0], steps=steps, provider=ep.provider, model=active_model, latency_ms=(time.perf_counter() - t0) * 1000.0)
                except PermissionError as auth_exc:
                    raise RuntimeError(str(auth_exc)) from None
                except Exception as exc:
                    if isinstance(exc, (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ConnectError)):
                        await self.close()
                    last_err = exc
                    break
        raise last_err or RuntimeError("Gemini native vision planner failed")

    def _build_user_prompt(
        self, goal: str, *, ax_text: str = "", history: Sequence[str] = (),
        active_app: str = "", content_bounds: tuple[float, float, float, float] | None = None,
        platform_name: str | None = None, som_markers: Mapping[int, SomMarker] | None = None,
    ) -> str:
        hist_block = ("Completed steps so far:\n" + "\n".join(f"- {h}" for h in history) + "\n\n") if history else ""
        ax_block = f"Accessibility elements (untrusted):\n{wrap_untrusted_ui_state(ax_text)}\n" if ax_text.strip() else ""
        plat = (platform_name or sys.platform).lower()
        os_label = "macOS" if plat == "darwin" else ("Windows" if plat.startswith("win") else "Linux")
        bounds_line = ""
        if content_bounds is not None:
            min_nx, min_ny, max_nx, max_ny = content_bounds
            bounds_line = (
                f"Active screen area inside [0,1000] canvas: x=[{min_nx:.0f}..{max_nx:.0f}], "
                f"y=[{min_ny:.0f}..{max_ny:.0f}] (slate bars + cyan edge mark screen borders; "
                "aim at exact vertical center of targets, never below).\n"
            )
        som_line = 'Set-of-Mark amber tags are drawn on screen. Prefer {"m": <id>} to click a tagged element, or {"xy": [x, y]} / full JSON action.\n' if som_markers else ""
        return (
            f"User goal: {goal.strip()}\nActive app: {active_app or 'unknown'}\nOS: {os_label}\n"
            f"{bounds_line}{som_line}\n{hist_block}{ax_block}"
            "Return the next JSON action (or short JSON array of up to 4 compound actions)."
        )

    async def plan_visual_steps_stream(
        self, goal: str, *, screenshot_png: bytes, ax_text: str = "", history: Sequence[str] = (),
        active_app: str = "", image_mime: str = "image/png", content_bounds: tuple[float, float, float, float] | None = None,
        platform_name: str | None = None, som_markers: Mapping[int, SomMarker] | None = None,
        media_resolution: str = "medium", compact_dialog: bool = False,
        temporal_frames: Sequence[Any] | None = None, prefer_escalation: bool = False,
    ) -> Any:
        """Yield validated ``StreamedStepChunk[VisualPlanStep]`` items over SSE as each JSON object closes."""
        user_prompt = self._build_user_prompt(
            goal, ax_text=ax_text, history=history, active_app=active_app,
            content_bounds=content_bounds, platform_name=platform_name, som_markers=som_markers,
        )
        ep, t0 = self.endpoint, time.perf_counter()
        has_temporal = temporal_frames is not None and len(temporal_frames) >= 2
        if ep.wire_format == "gemini_native":
            async for chunk in _sa.stream_gemini_native_steps(
                self._get_http_client(), endpoint=ep, system_prompt=VISUAL_PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt, screenshot_bytes=screenshot_png, image_mime=image_mime,
                step_model=VisualPlanStep, som_markers=som_markers, media_resolution=media_resolution,
                compact_dialog=compact_dialog, temporal_frames=temporal_frames if has_temporal else None,
                prefer_escalation=prefer_escalation, t0=t0,
            ):
                yield chunk
            return
        if ep.wire_format == "openai":
            b64 = base64.b64encode(screenshot_png).decode("ascii")
            headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {})}
            user_content: list[dict[str, Any]] = (
                _tv.build_openai_chat_multiframe_content(temporal_frames, user_prompt, now_image_bytes=screenshot_png, now_image_mime=image_mime)
                if (has_temporal and temporal_frames is not None)
                else [{"type": "text", "text": user_prompt}, {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}}]
            )
            payload: dict[str, Any] = {
                "model": ep.model, "max_tokens": 450, "temperature": 0.0,
                "messages": [{"role": "system", "content": VISUAL_PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": user_content}],
            }
            _orr.apply_openrouter_routing(payload, headers, provider=ep.provider, model=ep.model)
            async for chunk in _sa.stream_openai_compat_steps(
                self._get_http_client(), endpoint=ep, payload=payload, headers=headers,
                step_model=VisualPlanStep, som_markers=som_markers, t0=t0,
            ):
                yield chunk
            return
        outcome = await self.plan_visual_step(
            goal, screenshot_png=screenshot_png, ax_text=ax_text, history=history, active_app=active_app,
            image_mime=image_mime, content_bounds=content_bounds, platform_name=platform_name,
            som_markers=som_markers, media_resolution=media_resolution, compact_dialog=compact_dialog,
            temporal_frames=temporal_frames, prefer_escalation=prefer_escalation,
        )
        for idx, step in enumerate(outcome.steps):
            yield _sa.StreamedStepChunk(step=step, index=idx, provider=outcome.provider, model=outcome.model, elapsed_ms=outcome.latency_ms)

    async def plan_visual_step(
        self, goal: str, *, screenshot_png: bytes | None, ax_text: str = "", history: Sequence[str] = (),
        active_app: str = "", image_mime: str = "image/png", content_bounds: tuple[float, float, float, float] | None = None,
        platform_name: str | None = None, som_markers: Mapping[int, SomMarker] | None = None,
        media_resolution: str = "medium", compact_dialog: bool = False,
        temporal_frames: Sequence[Any] | None = None, prefer_escalation: bool = False,
    ) -> VisualPlanOutcome:
        user_prompt = self._build_user_prompt(
            goal, ax_text=ax_text, history=history, active_app=active_app,
            content_bounds=content_bounds, platform_name=platform_name, som_markers=som_markers,
        )

        ep, t0 = self.endpoint, time.perf_counter()
        has_image = bool(screenshot_png)
        has_temporal = has_image and temporal_frames is not None and len(temporal_frames) >= 2
        if ep.wire_format == "gemini_native":
            return await self._post_gemini_native(user_prompt=user_prompt, screenshot_bytes=screenshot_png if has_image else None, image_mime=image_mime, som_markers=som_markers, media_resolution=media_resolution, compact_dialog=compact_dialog, t0=t0, temporal_frames=temporal_frames if has_temporal else None, prefer_escalation=prefer_escalation)
        if ep.wire_format == "claude_cli":
            from opendive_mcp.subscription_cli import run_claude_cli_prompt

            raw_text = await run_claude_cli_prompt(
                ep.url, model=ep.model, system_prompt=VISUAL_PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt, image_bytes=screenshot_png if has_image else None,
                image_mime=image_mime, timeout_s=self.timeout_s,
            )
            steps = _parse_visual_steps_json(raw_text, som_markers=som_markers)
            return VisualPlanOutcome(step=steps[0], steps=steps, provider=ep.provider, model=ep.model, latency_ms=(time.perf_counter() - t0) * 1000.0)
        if ep.wire_format == "codex_cli":
            if not screenshot_png:
                raise ValueError("codex_cli visual planner requires screenshot bytes")
            raw_text = ""
            if self._use_app_server:
                try:
                    codex = get_shared_codex_client(ep.url)
                    extra_items = _tv.build_codex_multiframe_history_items(temporal_frames) if (has_temporal and temporal_frames is not None) else None
                    turn_kw: dict[str, Any] = {"extra_input_items": extra_items} if extra_items else {}
                    raw_text = await codex.run_visual_turn(
                        model=ep.model, system_prompt=VISUAL_PLANNER_SYSTEM_PROMPT, user_prompt=user_prompt,
                        image_bytes=screenshot_png, image_mime=image_mime, timeout_s=self.timeout_s, **turn_kw,
                    )
                except CodexAppServerError:
                    raw_text = ""
            if not raw_text:
                full_prompt = f"{VISUAL_PLANNER_SYSTEM_PROMPT}\n\n{user_prompt}"
                raw_text = await asyncio.to_thread(_run_codex_exec_sync, ep.url, ep.model, screenshot_png, full_prompt, self.timeout_s)
            steps = _parse_visual_steps_json(raw_text, som_markers=som_markers)
            return VisualPlanOutcome(step=steps[0], steps=steps, provider=ep.provider, model=ep.model, latency_ms=(time.perf_counter() - t0) * 1000.0)

        b64 = base64.b64encode(screenshot_png).decode("ascii") if (has_image and screenshot_png is not None) else ""
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if ep.api_key:
            headers.update({"x-api-key": ep.api_key, "anthropic-version": "2023-06-01"} if ep.wire_format == "anthropic" else {"Authorization": f"Bearer {ep.api_key}"})
        if ep.wire_format == "anthropic":
            anth_content: list[dict[str, Any]] = ([{"type": "image", "source": {"type": "base64", "media_type": image_mime, "data": b64}}] if b64 else []) + [{"type": "text", "text": user_prompt}]
            payload: dict[str, Any] = {"model": ep.model, "max_tokens": 450, "temperature": 0.0, "system": VISUAL_PLANNER_SYSTEM_PROMPT, "messages": [{"role": "user", "content": anth_content}]}
        else:
            user_content: list[dict[str, Any]] = (
                _tv.build_openai_chat_multiframe_content(temporal_frames, user_prompt, now_image_bytes=screenshot_png or b"", now_image_mime=image_mime)
                if (has_temporal and temporal_frames is not None)
                else ([{"type": "text", "text": user_prompt}, {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}}] if b64 else [{"type": "text", "text": user_prompt}])
            )
            payload = {"model": ep.model, "max_tokens": 450, "temperature": 0.0, "messages": [{"role": "system", "content": VISUAL_PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": user_content}]}
            if ep.provider == "openai" and ("terra" in ep.model.lower() or "astra" in ep.model.lower()):
                payload["reasoning_effort"] = codex_reasoning_effort_for(ep.model)
            if ep.wire_format == "ollama":
                payload["format"] = "json"
                if ep.disable_thinking:
                    payload["think"] = False
            _orr.apply_openrouter_routing(payload, headers, provider=ep.provider, model=ep.model)

        try:
            resp = await self._get_http_client().post(ep.url, json=payload, headers=headers)
        except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ConnectError):
            await self.close()
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(scrub_secrets(f"Vision planner HTTP {resp.status_code}: {resp.text[:240]}"))
        body = resp.json()
        if ep.wire_format == "anthropic":
            raw_text = "\n".join(str(b.get("text", "")) for b in body.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
        else:
            raw_text = str(body["choices"][0]["message"].get("content") or "").strip()
            if not raw_text:
                raise ValueError(f"Empty response from {ep.provider}/{ep.model} (finish={body['choices'][0].get('finish_reason')})")
        steps = _parse_visual_steps_json(raw_text, som_markers=som_markers)
        return VisualPlanOutcome(step=steps[0], steps=steps, provider=ep.provider, model=ep.model, latency_ms=elapsed_ms)


__all__ = [
    "DEFAULT_ANTHROPIC_VISION_MODEL", "DEFAULT_CODEX_ASTRA_MODEL", "DEFAULT_CODEX_VISION_MODEL",
    "DEFAULT_GEMINI_ESCALATION_MODEL", "DEFAULT_GEMINI_HELIUM_MODEL", "DEFAULT_GEMINI_VISION_MODEL",
    "DEFAULT_OPENAI_VISION_MODEL", "DEFAULT_OPENROUTER_VISION_MODEL", "TOP_VISION_CHOICES",
    "VISUAL_PLANNER_SYSTEM_PROMPT", "VisionEndpoint", "VisualActionKind", "VisualPlanOutcome",
    "VisualPlanStep", "VisualPlannerClient", "find_codex_binary", "resolve_vision_planner_endpoint",
]
