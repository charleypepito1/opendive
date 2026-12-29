"""Production runtime for OpenDive's fine-tuned local tiny router (Qwen3-0.6B V2 / Ministral-3-3B V2).

Sits directly on top of the live ``DesktopGBuffer`` (DOM + Apple Neural Engine OCR / UIA + IconCache):
- Auto-discovers hardware-matched trained GGUF in ``~/.cache/opendive/models/`` (zero-orphan llama-server).
- Uses CANDID dynamic action pruning + ``post_sampling_probs: false`` + 3-feature pre-grammar gate
  (``min_action_prob=0.72``, ``min_action_margin=0.35``, ``min_arg_prob=0.70`` -> 0% abstain false-local).
- Includes a per-user LRU habit cache (SPECMEM-style, < 1 ms) for verified read-only nav/app shortcuts.
- Strictly refuses irreversible/destructive commands locally (hands off cleanly to ``gemini-helium`` / RED gate).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil

from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.desktop_gbuffer import DesktopGBuffer, GBufferElement, GBufferSnapshot
from opendive_daemon.diag_log import log_diag
from opendive_daemon.icon_cache import CachedIconEntry, IconCacheStore, match_icon_in_image
from opendive_daemon.local_llm_manager import find_llama_server_binary
from opendive_daemon.model_catalog import resolve_cache_dir
from opendive_daemon.speculative_capture import capture_via_win_rpc
from opendive_mcp.vision_tier3 import capture_active_window_ram
from opendive_os.base import MediaCommand, OSAdapter, VolumeCommand
from opendive_os.native_actions import click_point, press_hotkey, scroll_with_focus_restore
from opendive_os.win_native_rpc import WinNativeRpcClient
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_protocol.events import ExecutionMode, ExecutionTier, ScreenRect
from opendive_router import safety_gate as _sg
from opendive_router.gbnf_grammar import build_llama_completion_grammar_payload

_ROUTER_SYSTEM_PROMPT = (
    "You are OpenDive's fast local desktop router. Given a voice/text command, active app, "
    "open windows, and the live UI G-Buffer (DOM/OCR/cached icons), output ONE compact JSON object "
    "with keys from (a,r,t,w,m,d,s,q). Use a='vis' whenever the task needs multi-step visual reasoning, "
    "the target is missing from G-Buffer, an ASR slot is unresolvable, or you are unsure. "
    "Never invent element IDs and never execute destructive actions locally."
)
_BROWSER_NAMES: frozenset[str] = frozenset({"brave", "chrome", "safari", "firefox", "arc", "edge"})
_VALID_ACTIONS: frozenset[str] = frozenset({
    "click", "nav", "app", "focus", "close_other", "close_tab", "new_tab",
    "type", "scroll", "media", "vol", "vis",
})
_IN_ARG_VALUE_RE = re.compile(r',"(?:r|t|d|w|q)":"[^"]*$')
_MAX_HABITS = 128


@dataclass(frozen=True, slots=True)
class TinyRouterDecision:
    action: str
    ref: str = ""
    target: str = ""
    direction: str = ""
    action_prob: float = 1.0
    action_margin: float = 10.0
    min_arg_prob: float = 1.0
    latency_ms: float = 0.0
    from_habit_cache: bool = False


def discover_tiny_router_gguf(models_dir: Path | None = None) -> Path | None:
    """Find the best hardware-matched trained OpenDive tiny-router GGUF on disk."""
    if override := os.environ.get("OPENDIVE_TINY_ROUTER_GGUF", "").strip():
        p = Path(override).expanduser()
        return p if p.is_file() else None
    root = models_dir if models_dir is not None else resolve_cache_dir(None)
    if not root.is_dir():
        return None
    ram_gb = psutil.virtual_memory().total / (1024**3)
    # 8-12 GB Macs stay strictly on the 378 MB 0.6B/0.8B tier; >=16 GB / RTX prefers Ministral-3-3B V2.
    order = (
        ("opendive-ministral-3-3b-v3.gguf", "opendive-qwen3-1.7b-v3.gguf", "opendive-qwen3-0.6b-v3.gguf", "opendive-ministral-3-3b-v2.gguf", "Ministral-3-3B-Instruct-2512.Q4_K_M.gguf", "opendive-qwen3-1.7b-v2.gguf", "opendive-qwen3-0.6b-v2.gguf", "Qwen3-0.6B.Q4_K_M.gguf")
        if ram_gb >= 15.0
        else ("opendive-qwen3-0.6b-v3.gguf", "opendive-qwen3-0.6b-v2.gguf", "opendive-botpsy-0.8b-v2.gguf", "Qwen3-0.6B.Q4_K_M.gguf")
    )
    return next((root / name for name in order if (root / name).is_file()), None)


def _prompt_format_for_model(name: str) -> str:
    return "ministral" if ("ministral" in name.lower() or "mistral" in name.lower()) else "qwen3"


def _format_prompt(user_turn: str, prompt_format: str) -> str:
    if prompt_format == "ministral":
        return f"<s>[SYSTEM_PROMPT]{_ROUTER_SYSTEM_PROMPT}[/SYSTEM_PROMPT][INST]{user_turn}[/INST]"
    return f"<|im_start|>system\n{_ROUTER_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_turn}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"


def _entry_lp(entry: Mapping[str, Any]) -> float | None:
    if entry.get("logprob") is not None:
        return float(entry["logprob"])
    return math.log(max(1e-12, float(entry["prob"]))) if entry.get("prob") is not None else None


def _extract_pre_grammar_probs(body: Mapping[str, Any]) -> tuple[float, float, float]:
    """Return ``(action_prob, action_margin, min_arg_prob)`` from raw pre-grammar llama-server logits."""
    seq = body.get("completion_probabilities")
    if not isinstance(seq, list) or not seq:
        return (1.0, 10.0, 1.0)
    action_idx, action_lp, action_margin, prefix = -1, 0.0, 10.0, ""
    for idx, entry in enumerate(seq):
        if not isinstance(entry, Mapping):
            continue
        tok = str(entry.get("token") or entry.get("content") or entry.get("tok_str") or "")
        clean = tok.strip('":{}, ')
        if action_idx < 0 and '"a":' in prefix and clean in _VALID_ACTIONS:
            lp = _entry_lp(entry)
            if lp is not None:
                action_idx, action_lp = idx, lp
                tops = entry.get("top_logprobs") or entry.get("probs") or []
                comps = [
                    clp for c in tops
                    if isinstance(c, Mapping)
                    and str(c.get("token") or c.get("content") or c.get("tok_str") or "").strip('":{}, ') not in {"", clean}
                    and (clp := _entry_lp(c)) is not None
                ]
                if comps:
                    action_margin = action_lp - max(comps)
        prefix += tok
    if action_idx < 0:
        return (1.0, 10.0, 1.0)

    arg_probs: list[float] = []
    running = prefix
    for entry in seq[action_idx + 1 :]:
        if not isinstance(entry, Mapping):
            continue
        tok = str(entry.get("token") or entry.get("content") or entry.get("tok_str") or "")
        in_val = bool(_IN_ARG_VALUE_RE.search(running))
        running += tok
        if in_val and tok.strip('":{}, \n') and (lp := _entry_lp(entry)) is not None:
            arg_probs.append(math.exp(min(0.0, lp)))
    return (math.exp(min(0.0, action_lp)), action_margin, min(arg_probs) if arg_probs else 1.0)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _is_browser_present(active_app: str, open_windows: Sequence[str]) -> bool:
    names = {active_app.lower(), *(w.lower() for w in open_windows)}
    return any(b in n for n in names for b in _BROWSER_NAMES)


class TinyRouterRuntime:
    """Manages local trained-router inference, SPECMEM habit cache, and safe local execution."""

    def __init__(
        self, *, model_path: Path | None = None, base_url: str | None = None,
        icon_cache: IconCacheStore | None = None, min_action_prob: float = 0.72,
        min_action_margin: float = 0.35, min_arg_prob: float = 0.70,
    ) -> None:
        self.model_path = model_path if model_path is not None else discover_tiny_router_gguf()
        self.base_url = (base_url or os.environ.get("OPENDIVE_TINY_ROUTER_URL", "").strip()).rstrip("/")
        self.prompt_format = _prompt_format_for_model(self.model_path.name) if self.model_path else "qwen3"
        self.icon_cache = icon_cache
        self.min_action_prob, self.min_action_margin, self.min_arg_prob = float(min_action_prob), float(min_action_margin), float(min_arg_prob)
        self._proc: subprocess.Popen[Any] | None = None
        self._habits: OrderedDict[tuple[str, str], TinyRouterDecision] = OrderedDict()

    @property
    def enabled(self) -> bool:
        if os.environ.get("OPENDIVE_TINY_ROUTER", "1").strip().lower() in {"0", "false", "off"}:
            return False
        return bool(self.base_url or (self.model_path is not None and self.model_path.is_file()))

    def start(self, *, timeout_s: float = 15.0) -> bool:
        """Start dedicated zero-orphan ``llama-server`` for the trained tiny router."""
        if self.base_url:
            return True
        if not self.enabled or self.model_path is None:
            return False
        binary = find_llama_server_binary()
        if binary is None:
            return False
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        cmd = [
            str(binary), "-m", str(self.model_path),
            "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "99", "-c", "2048", "-np", "2", "-cram", "0",
        ]
        kw: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if os.name == "nt":
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        try:
            self._proc = subprocess.Popen(cmd, **kw)
        except OSError:
            self._proc = None
            return False

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self._proc = None
                return False
            with contextlib.suppress(Exception):
                if httpx.get(f"{url}/health", timeout=0.4).status_code == 200:
                    self.base_url = url
                    log_diag(f"tiny_router: ready model={self.model_path.name} fmt={self.prompt_format} url={url}")
                    return True
            time.sleep(0.15)
        self.stop()
        return False

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            if os.name == "nt":
                with contextlib.suppress(Exception):
                    proc.terminate()
                    proc.wait(timeout=1.5)
            else:
                with contextlib.suppress(Exception):
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=1.5)
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    if os.name == "nt":
                        proc.kill()
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=1.0)

    def record_habit(self, active_app: str, utterance: str, decision: TinyRouterDecision, *, blindfold_active: bool = False) -> None:
        """Cache verified read-only ``nav``/``app``/``focus`` habits in RAM (SPECMEM-style LRU)."""
        if blindfold_active or decision.action not in {"nav", "app", "focus"} or not decision.target:
            return
        key = (active_app.strip().lower(), " ".join(utterance.strip().lower().split()))
        self._habits[key] = TinyRouterDecision(
            action=decision.action, target=decision.target, from_habit_cache=True,
        )
        self._habits.move_to_end(key)
        while len(self._habits) > _MAX_HABITS:
            self._habits.popitem(last=False)

    async def infer(
        self, utterance: str, *, active_app: str, open_windows: Sequence[str],
        elements: Sequence[GBufferElement], cached_icons: Sequence[CachedIconEntry] = (), timeout_s: float = 2.0,
    ) -> tuple[TinyRouterDecision | None, dict[str, GBufferElement], dict[str, CachedIconEntry]]:
        """Run pre-grammar gated local inference over the live G-Buffer (< 400 ms)."""
        if _sg.is_destructive_utterance(utterance)[0]:
            return (None, {}, {})
        habit_key = (active_app.strip().lower(), " ".join(utterance.strip().lower().split()))
        if habit_key in self._habits:
            self._habits.move_to_end(habit_key)
            return (self._habits[habit_key], {}, {})
        if not self.base_url and not await asyncio.to_thread(self.start):
            return (None, {}, {})

        elem_map = {f"e{i}": el for i, el in enumerate(elements[:32], start=1)}
        icon_map = {f"i{i}": ic for i, ic in enumerate(cached_icons[:6], start=1)}
        lines = [f'{eid} [{"vis" if el.source == "mog" else el.source}:{el.role}] "{el.label.replace(chr(34), chr(39))[:64]}"' for eid, el in elem_map.items()]
        lines.extend(f'{iid} [icon:cached] "{ic.label}"' for iid, ic in icon_map.items())
        wins = ", ".join(open_windows[:10]) if open_windows else "none"
        turn = f"Utterance: {utterance.strip()}\nActiveApp: {active_app or 'unknown'}\nOpenWindows: {wins}\nGBuffer:\n" + ("\n".join(lines) if lines else "none")
        prompt = _format_prompt(turn, self.prompt_format)
        target_ids = [*elem_map.keys(), *icon_map.keys()]
        actions: list[str] = ["nav", "app", "focus", "scroll", "vol", "media", "vis"]
        if target_ids:
            actions = ["click", "type", *actions]
        if _is_browser_present(active_app, open_windows):
            actions.extend(["close_tab", "new_tab", "close_other"])

        payload = build_llama_completion_grammar_payload(
            prompt, target_ids=target_ids, allowed_actions=actions, n_predict=44,
            cache_prompt=True, temperature=0.0, n_probs=10, post_sampling_probs=False,
        )
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                r = await client.post(f"{self.base_url}/completion", json=payload)
                r.raise_for_status()
                body = r.json()
        except Exception as exc:
            log_diag(f"tiny_router: infer_error={exc}")
            return (None, elem_map, icon_map)

        ms = (time.perf_counter() - t0) * 1000.0
        try:
            parsed = json.loads(str(body.get("content") or "").strip())
        except json.JSONDecodeError:
            return (None, elem_map, icon_map)
        if not isinstance(parsed, dict):
            return (None, elem_map, icon_map)
        act = str(parsed.get("a") or "").strip().lower()
        if not act or act == "vis" or act not in _VALID_ACTIONS:
            log_diag(f"tiny_router: escalate a={act or 'empty'} ms={ms:.1f}")
            return (None, elem_map, icon_map)
        a_prob, a_margin, min_arg = _extract_pre_grammar_probs(body)
        if a_prob < self.min_action_prob or a_margin < self.min_action_margin or min_arg < self.min_arg_prob:
            log_diag(f"tiny_router: gate_veto a={act} p={a_prob:.2f} m={a_margin:.2f} arg={min_arg:.2f} ms={ms:.1f}")
            return (None, elem_map, icon_map)
        return (
            TinyRouterDecision(
                action=act, ref=str(parsed.get("r") or "").strip(), target=str(parsed.get("t") or "").strip(),
                direction=str(parsed.get("d") or "").strip().lower(), action_prob=a_prob,
                action_margin=a_margin, min_arg_prob=min_arg, latency_ms=ms,
            ),
            elem_map,
            icon_map,
        )

    async def try_route_and_execute(
        self, utterance: str, probe: ContextProbe, *, gbuffer: DesktopGBuffer, snap: GBufferSnapshot,
        config: OpenDiveConfig, adapter: OSAdapter | None = None, win_native_rpc: WinNativeRpcClient | None = None,
        mode: ExecutionMode = ExecutionMode.BACKGROUND, emit: Callable[[Any], None] | None = None,
    ) -> AgentRunResult | None:
        """Route via local tiny model and execute safe read-only/reversible actions in < 400 ms."""
        if not self.enabled or mode == ExecutionMode.DRY_RUN:
            return None
        active_app = probe.active_app or snap.app_id or ""
        cached_icons = self.icon_cache.list_for_app(active_app) if self.icon_cache is not None else []
        dec, elem_map, icon_map = await self.infer(
            utterance, active_app=active_app, open_windows=snap.open_windows, elements=snap.elements, cached_icons=cached_icons,
        )
        if dec is None:
            return None
        scoped_ok, scoped_reason = _sg.check_scoped_app(probe, config.safety)
        if not scoped_ok:
            return AgentRunResult(status="blocked", message=scoped_reason or "scoped_app_blocked", tier=ExecutionTier.TIER1_5)
        bf_msg, _ = _v38.check_live_blindfold_and_purge(probe, config=config, adapter=adapter, desktop_gbuffer=gbuffer)
        if bf_msg is not None:
            return AgentRunResult(status="blocked", message=bf_msg, tier=ExecutionTier.TIER1_5)

        def _ok(msg: str, tb: ScreenRect | None = None) -> AgentRunResult:
            return AgentRunResult(status="ok", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=1, history=[msg], target_bounds=tb)

        if dec.action == "click" and dec.ref in elem_map:
            el = elem_map[dec.ref]
            if _sg.check_name_floor_override(el.label):
                return None
            tb = ScreenRect(x=el.bounds[0], y=el.bounds[1], width=max(1.0, el.bounds[2]), height=max(1.0, el.bounds[3]))
            _v38.emit_action_animation(emit, "click", bounds=tb, label=el.label[:48], target_id="tiny-router", direct_hit=True)
            if not (await asyncio.to_thread(click_point, el.center[0], el.center[1])).ok:
                return None
            gbuffer.invalidate()
            log_diag(f"tiny_router: exec=click ref={dec.ref} label={el.label!r} ms={dec.latency_ms:.1f}")
            return _ok(f"Clicked '{el.label}' via local router ({dec.latency_ms:.0f} ms)", tb)

        if dec.action == "click" and dec.ref in icon_map:
            # Four-Clock Synchronization: capture & match cached icon AFTER LLM finishes decoding!
            cap = await asyncio.to_thread(lambda: capture_via_win_rpc(win_native_rpc, config) or capture_active_window_ram(None))
            if cap is None:
                return None
            wb = cap.window_bounds
            wb_t = (wb.x, wb.y, wb.width, wb.height) if wb is not None else None
            m = await asyncio.to_thread(match_icon_in_image, cap.image, icon_map[dec.ref], window_bounds=wb_t)
            if not m.matched:
                log_diag(f"tiny_router: icon_miss id={icon_map[dec.ref].icon_id} score={m.score} margin={m.margin}")
                return None
            tb = ScreenRect(x=m.bounds[0], y=m.bounds[1], width=max(1.0, m.bounds[2]), height=max(1.0, m.bounds[3]))
            _v38.emit_action_animation(emit, "click", bounds=tb, label=m.label[:48], target_id="tiny-icon", direct_hit=True)
            if not (await asyncio.to_thread(click_point, m.center_xy[0], m.center_xy[1])).ok:
                return None
            gbuffer.invalidate()
            log_diag(f"tiny_router: exec=icon_click id={m.icon_id} score={m.score} ms={dec.latency_ms + m.elapsed_ms:.1f}")
            return _ok(f"Clicked icon '{m.label}' locally ({dec.latency_ms + m.elapsed_ms:.0f} ms)", tb)

        if dec.action == "type" and dec.ref in elem_map and dec.target and adapter is not None:
            el = elem_map[dec.ref]
            if _sg.is_destructive_target(el.label, action="type", submit=True) or _sg.is_denied_shell_text(dec.target):
                return None
            tb = ScreenRect(x=el.bounds[0], y=el.bounds[1], width=max(1.0, el.bounds[2]), height=max(1.0, el.bounds[3]))
            _v38.emit_action_animation(emit, "type", bounds=tb, label=dec.target[:40], target_id="tiny-type", direct_hit=True)
            if not (await asyncio.to_thread(click_point, el.center[0], el.center[1])).ok:
                return None
            await asyncio.sleep(0.06)
            if not (await asyncio.to_thread(adapter.inject_text, dec.target)).ok:
                return None
            await asyncio.sleep(0.04)
            await asyncio.to_thread(press_hotkey, "enter")
            gbuffer.invalidate()
            log_diag(f"tiny_router: exec=type ref={dec.ref} ms={dec.latency_ms:.1f}")
            return _ok(f"Typed '{dec.target}' into '{el.label}' via local router ({dec.latency_ms:.0f} ms)", tb)

        if dec.action == "nav" and dec.target.startswith(("http://", "https://")) and adapter is not None:
            if _sg.check_blindfold(ContextProbe(utterance=utterance, active_url=dec.target), _sg.blindfold_config_from_safety(config.safety)).blocked:
                return None
            if not (await asyncio.to_thread(adapter.open_url, dec.target)).ok:
                return None
            self.record_habit(active_app, utterance, dec)
            log_diag(f"tiny_router: exec=nav url={dec.target} ms={dec.latency_ms:.1f}")
            return _ok(f"Opened {dec.target} via local router ({dec.latency_ms:.0f} ms)")

        if dec.action in {"app", "focus"} and dec.target and adapter is not None:
            if _sg.check_blindfold(ContextProbe(utterance=utterance, active_app=dec.target), _sg.blindfold_config_from_safety(config.safety)).blocked:
                return None
            res = await asyncio.to_thread(adapter.focus_app, dec.target) if dec.action == "focus" else await asyncio.to_thread(adapter.open_app, dec.target)
            if not res.ok:
                return None
            self.record_habit(active_app, utterance, dec)
            _v38.emit_action_animation(emit, "focus", label=dec.target, target_id="tiny-app")
            log_diag(f"tiny_router: exec={dec.action} target={dec.target} ms={dec.latency_ms:.1f}")
            return _ok(f"{'Focused' if dec.action == 'focus' else 'Opened'} {dec.target} via local router ({dec.latency_ms:.0f} ms)")

        if dec.action == "scroll" and dec.direction:
            scroll_dir = "down" if dec.direction in {"down", "bottom"} else "up"
            _v38.emit_action_animation(emit, "scroll", direction=scroll_dir, label=f"Scroll {dec.direction}", target_id="tiny-scroll")
            await asyncio.to_thread(scroll_with_focus_restore, scroll_dir)
            return _ok(f"Scrolled {dec.direction} via local router ({dec.latency_ms:.0f} ms)")

        if dec.action in {"close_tab", "new_tab"}:
            mod = "command" if sys.platform == "darwin" else "ctrl"
            if (await asyncio.to_thread(press_hotkey, f"{mod}+w" if dec.action == "close_tab" else f"{mod}+t")).ok:
                return _ok(f"Executed {dec.action} via local router ({dec.latency_ms:.0f} ms)")

        if dec.action == "vol" and adapter is not None:
            vol_map = {"mute": VolumeCommand.MUTE, "unmute": VolumeCommand.UNMUTE, "up": VolumeCommand.UP, "down": VolumeCommand.DOWN}
            if (vcmd := vol_map.get(dec.direction)) is not None and (await asyncio.to_thread(adapter.volume_control, vcmd)).ok:
                return _ok(f"Volume {dec.direction} via local router ({dec.latency_ms:.0f} ms)")

        if dec.action == "media" and adapter is not None:
            med_map = {"play_pause": MediaCommand.TOGGLE, "next": MediaCommand.NEXT, "prev": MediaCommand.PREVIOUS, "previous": MediaCommand.PREVIOUS}
            if (mcmd := med_map.get(dec.direction or "play_pause")) is not None and (await asyncio.to_thread(adapter.media_control, mcmd)).ok:
                return _ok(f"Media {dec.direction or 'play_pause'} via local router ({dec.latency_ms:.0f} ms)")

        return None


__all__ = ["TinyRouterDecision", "TinyRouterRuntime", "discover_tiny_router_gguf"]
