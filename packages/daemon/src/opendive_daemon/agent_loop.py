"""Live multi-step Tier-2 / Tier-3 / Q&A / Guide agent orchestration loop."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import threading
import time
from collections.abc import Callable
from typing import Any

from opendive_daemon import agent_stage_helpers as _ash
from opendive_daemon import brain_runtime as _br
from opendive_daemon import fastpath_guards as _fg
from opendive_daemon import task_continuation as _tc
from opendive_daemon import v36_runtime_wiring as _v36
from opendive_daemon import v37_runtime_wiring as _v37
from opendive_daemon import v38_overlay_feedback as _v38
from opendive_daemon import workflow_compiler as _wc
from opendive_daemon.agent_backends import (
    AgentRunResult,
    ObservationSnapshot,
    dispatch_mcp_step,
    dispatch_vision_step,
    run_qa_turn,
)
from opendive_daemon.app_notes import AppNotesStore
from opendive_daemon.browser_bridge import BrowserBridgeServer
from opendive_daemon.desktop_gbuffer import DesktopGBuffer
from opendive_daemon.direct_hit_resolver import DirectHitResolver
from opendive_daemon.form_executor import _utterance_targets_other_app, run_command_form_stage
from opendive_daemon.icon_cache import IconCacheStore
from opendive_daemon.speculative_capture import SpeculativeCaptureBuffer, capture_via_win_rpc
from opendive_daemon.telemetry import LatencyLogger
from opendive_daemon.tiny_router_runtime import TinyRouterRuntime, discover_tiny_router_gguf
from opendive_daemon.verification import OutcomeLedger, WhylineLog
from opendive_daemon.visual_executor import run_visual_task
from opendive_mcp import brain_planner as _bp
from opendive_mcp.ax_pruner import prune_ax_snapshot
from opendive_mcp.cascading_vision import build_visual_planner_client
from opendive_mcp.codex_app_server import close_all_codex_clients
from opendive_mcp.line_parser import build_byom_planner_endpoints
from opendive_mcp.ocu_client import OcuClient
from opendive_mcp.planner_llm import PlannerLlmClient, PlannerLlmError
from opendive_mcp.playwright_client import PlaywrightClient
from opendive_mcp.qa_steer import MidTaskSteerer, QaRegion, ScreenQaEngine
from opendive_mcp.system1_grounded_planner import System1GroundedPlanner
from opendive_mcp.vision_helpers import ChangeGate
from opendive_mcp.vision_tier3 import FrontierBurstBudget, capture_active_window_ram
from opendive_mcp.visual_planner import VisualPlannerClient, resolve_vision_planner_endpoint
from opendive_mcp.visual_redactor import VisualRedactor, build_visual_redactor
from opendive_os.base import OSAdapter
from opendive_os.win_native_rpc import UiaNode, WinNativeRpcClient
from opendive_protocol import events as ev
from opendive_protocol.actions import ContextProbe
from opendive_protocol.config import OpenDiveConfig
from opendive_router import safety_gate as _sg
from opendive_router.command_form_filler import CommandFormFiller
from opendive_router.structured_router import scrub_secrets

_BROWSER_APP_HINTS: tuple[str, ...] = ("chrome", "chromium", "brave", "edge", "safari", "firefox", "arc", "opera")
_UIA_ROLE_MAP: dict[int, str] = {50000: "button", 50002: "checkbox", 50003: "combobox", 50004: "textbox", 50005: "link", 50007: "listitem", 50011: "menuitem", 50013: "radio", 50015: "slider", 50019: "tab"}


def _uia_node_role(node: UiaNode) -> str:
    if node.control_type in _UIA_ROLE_MAP:
        return _UIA_ROLE_MAP[node.control_type]
    if node.supports_invoke:
        return "button"
    return "textbox" if (node.supports_value or node.supports_legacy_value) else "control"


def _extract_pid(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None
    for key in ("pid", "process_id", "owner_pid"):
        raw = payload.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
    return None


class LiveAgentLoop:
    """End-to-end live orchestrator bridging ``HeadlessDaemon`` and ``opendive_mcp``."""

    def __init__(
        self, config: OpenDiveConfig | None = None, *, planner: PlannerLlmClient | None = None,
        visual_planner: VisualPlannerClient | None = None, adapter: OSAdapter | None = None,
        ocu_client: OcuClient | None = None, playwright_client: PlaywrightClient | None = None,
        browser_bridge: BrowserBridgeServer | None = None, qa_engine: ScreenQaEngine | None = None,
        steerer: MidTaskSteerer | None = None, vision_budget: FrontierBurstBudget | None = None,
        change_gate: ChangeGate | None = None, app_notes: AppNotesStore | None = None,
        telemetry: LatencyLogger | None = None, outcome_ledger: OutcomeLedger | None = None,
        whyline_log: WhylineLog | None = None, win_native_rpc: WinNativeRpcClient | None = None,
        form_filler: CommandFormFiller | None = None, visual_redactor: VisualRedactor | None = None,
        keyframe_ring: Any | None = None, keyframe_watcher: Any | None = None,
        mog_grounder: Any | None = None, learning_runtime: Any | None = None,
        desktop_gbuffer: DesktopGBuffer | None = None, direct_hit_resolver: DirectHitResolver | None = None,
        system1_planner: System1GroundedPlanner | None = None,
        tiny_router: TinyRouterRuntime | None = None,
        icon_cache: IconCacheStore | None = None,
        workflow_store: _wc.WorkflowStore | None = None,
        brain: Any | None = None,
        on_event: Callable[[Any], None] | None = None, max_steps: int = 12,
    ) -> None:
        self.config = config or OpenDiveConfig()
        self._planner, self._planner_explicit = planner, planner is not None
        self._visual_planner, self._visual_planner_explicit, self._adapter = visual_planner, visual_planner is not None, adapter
        self._brain, self._brain_explicit = brain, brain is not None
        has_cloud_vision = visual_planner is not None or resolve_vision_planner_endpoint(self.config, probe_local=False) is not None
        self._form_filler, self._form_filler_explicit = (form_filler if form_filler is not None else CommandFormFiller(allow_cloud_fallback=not has_cloud_vision)), form_filler is not None
        self._ocu, self._playwright, self.browser_bridge = ocu_client, playwright_client, browser_bridge
        self._qa_engine, self.win_native_rpc = qa_engine, win_native_rpc
        self.steerer = steerer or MidTaskSteerer()
        self.vision_budget = vision_budget or FrontierBurstBudget(self.config.vision)
        self.change_gate, self.app_notes = change_gate or ChangeGate(), app_notes or AppNotesStore()
        self.telemetry = telemetry or LatencyLogger(None)
        self.outcome_ledger = outcome_ledger if outcome_ledger is not None else OutcomeLedger()
        self.whyline_log = whyline_log if whyline_log is not None else WhylineLog()
        self.on_event, self.max_steps = on_event, max(1, int(max_steps))
        self.last_observed_bounds: list[ev.ScreenRect] = []
        self._ocu_started, self._pw_started = False, False
        self.keyframe_ring, self.keyframe_watcher, self.mog_grounder, self.learning_runtime = keyframe_ring, keyframe_watcher, mog_grounder, learning_runtime
        self.taught_memory: Any | None = None
        self.desktop_gbuffer, self.direct_hit_resolver = desktop_gbuffer or DesktopGBuffer(), direct_hit_resolver or DirectHitResolver()
        self._system1_planner, self._gbuffer_refresh_lock, self._last_gbuffer_refresh_thread = system1_planner, threading.Lock(), None
        self.speculative_capture = SpeculativeCaptureBuffer(keyframe_ring=keyframe_ring, keyframe_watcher=keyframe_watcher, mog_grounder=mog_grounder)
        self.visual_redactor: VisualRedactor | None = visual_redactor if visual_redactor is not None else build_visual_redactor(self.config)
        self.icon_cache: IconCacheStore | None = icon_cache
        self.workflow_store: _wc.WorkflowStore = workflow_store if workflow_store is not None else _wc.WorkflowStore()
        if tiny_router is not None:
            self.tiny_router: TinyRouterRuntime | None = tiny_router
        elif (
            os.environ.get("OPENDIVE_TEST_MODE") != "1"
            and "PYTEST_CURRENT_TEST" not in os.environ
            and os.environ.get("OPENDIVE_TINY_ROUTER", "1").strip().lower() not in {"0", "false", "off"}
            and discover_tiny_router_gguf() is not None
        ):
            self.icon_cache = self.icon_cache or IconCacheStore()
            self.tiny_router = TinyRouterRuntime(icon_cache=self.icon_cache)
        else:
            self.tiny_router = None

    @property
    def visual_redactor_ready(self) -> bool:
        return bool(self.visual_redactor is not None and self.visual_redactor.ready)

    def _emit(self, event: Any) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _ensure_planner(self) -> PlannerLlmClient:
        if self._planner is None:
            eps = build_byom_planner_endpoints(self.config, probe_local=True)
            self._planner = PlannerLlmClient(self.config, endpoints=eps)
        return self._planner

    def _is_browser_probe(self, probe: ContextProbe) -> bool:
        app_l = (probe.active_app or "").lower()
        return bool(probe.active_url) or any(tok in app_l for tok in _BROWSER_APP_HINTS)

    async def _ensure_ocu(self) -> OcuClient | None:
        if self._ocu is not None:
            if not self._ocu_started and not self._ocu.supervisor.is_running:
                with contextlib.suppress(Exception):
                    await self._ocu.start()
                    self._ocu_started = True
            return self._ocu
        if shutil.which("ocu") is None:
            return None
        client = OcuClient(self.config.mcp)
        try:
            await client.start()
            self._ocu, self._ocu_started = client, True
            return client
        except Exception:
            return None

    async def _ensure_playwright(self) -> PlaywrightClient | None:
        if self._playwright is not None:
            if not self._pw_started and not self._playwright.supervisor.is_running:
                with contextlib.suppress(Exception):
                    await self._playwright.start()
                    self._pw_started = True
            return self._playwright
        if shutil.which("npx") is None:
            return None
        client = PlaywrightClient(self.config.mcp)
        try:
            await client.start()
            self._playwright, self._pw_started = client, True
            return client
        except Exception:
            return None

    def start_speculative_capture(self, probe: ContextProbe | None = None) -> bool:
        """Prefetch an annotated frame in RAM on trigger onset unless vision is off or blindfolded."""
        if not self.config.vision.enabled:
            return False
        if probe is not None and _sg.check_blindfold(probe, _sg.blindfold_config_from_config(self.config, redactor_ready=self.visual_redactor_ready)).blocked:
            self.speculative_capture.clear()
            self.desktop_gbuffer.purge_blindfold()
            if self.keyframe_ring is not None:
                self.keyframe_ring.purge_blindfold()
                self._emit(_v36.make_memory_status_event(self.keyframe_ring, status="blindfold_purged", reason="speculative_blindfold"))
            return False
        self.speculative_capture.start_prefetch(
            lambda: capture_via_win_rpc(self.win_native_rpc, self.config) or capture_active_window_ram(None),
            self.config, app_name=probe.active_app if probe is not None else "", visual_redactor=self.visual_redactor,
        )
        self._last_gbuffer_refresh_thread = _v38.start_speculative_gbuffer_refresh(
            self.desktop_gbuffer, probe, config=self.config, adapter=self._adapter,
            win_native_rpc=self.win_native_rpc, visual_redactor_ready=self.visual_redactor_ready,
            in_flight_lock=self._gbuffer_refresh_lock,
        )
        return True

    def notify_user_override(self, reason: str, chord: str, turn: Any, *, blindfold_active: bool = False) -> list[Any]:
        """Compile a post-override chord via ``LearningRuntime`` and emit resulting HUD events."""
        return _v36.handle_override_v36(self.learning_runtime, reason, chord, turn, self._emit, blindfold_active=blindfold_active)

    async def warm_start_vision(self) -> bool:
        """Pre-warm persistent vision pool, trained local tiny router, and OS G-Buffer in background."""
        if self.win_native_rpc is not None:
            _v38.start_speculative_gbuffer_refresh(self.desktop_gbuffer, None, config=self.config, adapter=self._adapter, win_native_rpc=self.win_native_rpc, visual_redactor_ready=self.visual_redactor_ready)
        if self.tiny_router is not None and self.tiny_router.enabled:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.tiny_router.start)
        ok, warmed = await _v37.warm_start_vision_client(self.config, self._visual_planner)
        if warmed is not None and self._visual_planner is None and not self._planner_explicit:
            self._visual_planner = warmed
        return ok

    async def close(self) -> None:
        self.speculative_capture.clear()
        if self.tiny_router is not None:
            with contextlib.suppress(Exception):
                self.tiny_router.stop()
        with contextlib.suppress(Exception):
            if self._visual_planner is not None:
                await self._visual_planner.close()
            if self._brain is not None and hasattr(self._brain, "close"):
                await self._brain.close()
            await close_all_codex_clients()
        if self._ocu is not None and self._ocu_started:
            with contextlib.suppress(Exception):
                await self._ocu.close()
            self._ocu_started = False
        if self._playwright is not None and self._pw_started:
            with contextlib.suppress(Exception):
                await self._playwright.close()
            self._pw_started = False

    def _check_privacy_gates(self, probe: ContextProbe) -> str | None:
        scoped_ok, scoped_reason = _sg.check_scoped_app(probe, self.config.safety)
        if not scoped_ok:
            return scoped_reason
        bf = _sg.check_blindfold(probe, _sg.blindfold_config_from_config(self.config, redactor_ready=self.visual_redactor_ready))
        return f"sensitive_app_blindfold: {bf.reason}" if bf.blocked else None

    async def observe(
        self, probe: ContextProbe, *, prefer_browser: bool = False, mode: ev.ExecutionMode | None = None
    ) -> ObservationSnapshot:
        """Capture and prune active desktop AX tree (or attached browser DOM) into ``#1..#N``."""
        t0 = time.perf_counter()
        eff_mode = mode if mode is not None else self.config.safety.execution_mode
        if eff_mode == ev.ExecutionMode.BACKGROUND and self.win_native_rpc is not None and not prefer_browser:
            with contextlib.suppress(Exception):
                uia_res = await asyncio.to_thread(self.win_native_rpc.uia_snapshot, max_nodes=self.config.mcp.max_tree_nodes)
                if uia_res.ok and uia_res.nodes:
                    lines = [f"App: {probe.active_app or 'windows'}", f"Window: {probe.active_window_title or 'hwnd:' + str(uia_res.hwnd)}"]
                    node_bounds: list[ev.ScreenRect] = []
                    for node in uia_res.nodes:
                        label = "[REDACTED]" if node.is_password else (node.name or node.automation_id or node.id)
                        bx, by, bw, bh = node.bounds
                        if bw > 0 and bh > 0:
                            node_bounds.append(ev.ScreenRect(x=float(bx), y=float(by), width=float(bw), height=float(bh)))
                        dis = " [disabled]" if not node.is_enabled else ""
                        lines.append(f'- {_uia_node_role(node)} "{label}" [ref={node.automation_id or node.id}] bounds=({bx},{by},{bw},{bh}){dis}')
                    snap = prune_ax_snapshot("\n".join(lines), max_tokens=self.config.mcp.max_ax_tokens, max_nodes=self.config.mcp.max_tree_nodes)
                    bounds = node_bounds or [e.bounds for e in snap.elements.values() if e.bounds is not None]
                    self.last_observed_bounds = bounds
                    return ObservationSnapshot(source="ax", snapshot=snap, bounds=bounds, observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=probe.active_app or None, owner_pid=None)
        use_playwright = prefer_browser or (self._is_browser_probe(probe) and self.config.mcp.browser_mode in {"extension", "cdp"})
        if use_playwright and (pw := await self._ensure_playwright()) is not None:
            with contextlib.suppress(Exception):
                snap = await pw.snapshot()
                bounds = [e.bounds for e in snap.elements.values() if e.bounds is not None]
                self.last_observed_bounds = bounds
                return ObservationSnapshot(source="dom", snapshot=snap, bounds=bounds, observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=probe.active_app or None, owner_pid=None)
        ocu = await self._ensure_ocu()
        if ocu is not None:
            target_app = probe.active_app or ""
            target_pid: int | None = None
            # If the HUD pill or terminal is focused, scan open desktop apps for a better match.
            if not target_app or any(tok in target_app.lower() for tok in ("opendive", "overlay")):
                with contextlib.suppress(Exception):
                    open_apps = await ocu.list_apps()
                    utt_l = probe.utterance.lower()
                    for item in open_apps:
                        name = str(item.get("name") or item.get("app_name") or "").strip()
                        title = str(item.get("title") or "").strip()
                        if name and (name.lower() in utt_l or (title and any(w in title.lower() for w in utt_l.split() if len(w) > 3))):
                            target_app, target_pid = name, _extract_pid(item)
                            break
                    if (not target_app or "opendive" in target_app.lower()) and open_apps:
                        for item in open_apps:
                            name = str(item.get("name") or item.get("app_name") or "").strip()
                            if name and "opendive" not in name.lower():
                                target_app, target_pid = name, _extract_pid(item)
                                break
            if target_app:
                with contextlib.suppress(Exception):
                    state = await ocu.get_app_state(target_app)
                    if target_pid is None:
                        target_pid = _extract_pid(state.raw.structured_content)
                    bounds = list(state.bounds) + [e.bounds for e in state.snapshot.elements.values() if e.bounds is not None]
                    self.last_observed_bounds = bounds
                    return ObservationSnapshot(source="ax", snapshot=state.snapshot, bounds=bounds, observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=target_app, owner_pid=target_pid)
        fallback_text = f"App: {probe.active_app or 'unknown'}\nWindow: {probe.active_window_title or 'unknown'}\nURL: {probe.active_url or 'none'}"
        snap = prune_ax_snapshot(fallback_text, max_tokens=self.config.mcp.max_ax_tokens)
        return ObservationSnapshot(source="empty", snapshot=snap, bounds=[], observation_ms=(time.perf_counter() - t0) * 1000.0, owner_app=probe.active_app or None, owner_pid=None)

    def is_near_observed_bounds(self, x: float, y: float, *, tolerance_px: float = 48.0) -> bool:
        """Validate raw (x, y) coordinates lie near an element returned by a recent observe."""
        return any(
            r.x - tolerance_px <= x <= r.x + r.width + tolerance_px
            and r.y - tolerance_px <= y <= r.y + r.height + tolerance_px
            for r in self.last_observed_bounds
        )

    async def run_qa(
        self,
        utterance: str,
        probe: ContextProbe,
        *,
        guide_highlight: bool = False,
        region: QaRegion | None = None,
        prefer_vision: bool = False,
        spoiler_free: bool = False,
        speaking_tts: bool = False,
    ) -> AgentRunResult:
        """Execute Screen-Aware Q&A (or Guide/region spoiler-free hint mode) and emit ``QaAnswerEvent``."""
        blocked = self._check_privacy_gates(probe)
        if blocked is not None:
            return AgentRunResult(status="blocked", message=blocked, tier=ev.ExecutionTier.QA)
        if prefer_vision and region is not None:
            fallback_text = f"App: {probe.active_app or 'unknown'}\nWindow: {probe.active_window_title or 'unknown'}\nURL: {probe.active_url or 'none'}"
            snap = prune_ax_snapshot(fallback_text, max_tokens=self.config.mcp.max_ax_tokens)
            obs = ObservationSnapshot(source="empty", snapshot=snap, bounds=[], observation_ms=0.0, owner_app=probe.active_app or None, owner_pid=None)
        else:
            obs = await self.observe(probe)
        return await run_qa_turn(
            utterance, probe, obs, config=self.config, planner_fn=self._ensure_planner,
            qa_engine=self._qa_engine, emit=self._emit, guide_highlight=guide_highlight,
            win_native_rpc=self.win_native_rpc, visual_redactor=self.visual_redactor,
            region=region, prefer_vision=prefer_vision, spoiler_free=spoiler_free,
            speaking_tts=speaking_tts,
        )

    async def run_task(
        self, utterance: str, probe: ContextProbe, *, mode: ev.ExecutionMode = ev.ExecutionMode.BACKGROUND,
        abort_check: Callable[[], bool] | None = None, human_approved: bool = False,
        continuation: Any | None = None,
    ) -> AgentRunResult:
        """Execute a full multi-step Tier-2 / Tier-3 / Guide agent loop with Six Clocks telemetry."""
        blocked = self._check_privacy_gates(probe)
        if blocked is not None:
            return AgentRunResult(status="blocked", message=blocked, tier=ev.ExecutionTier.TIER2)
        if mode == ev.ExecutionMode.GUIDE:
            return await self.run_qa(utterance, probe, guide_highlight=True)

        notes = list(self.app_notes.get_for_app(probe.active_app))
        if (tm := getattr(self, "taught_memory", None)) is not None:
            notes.extend(tm.find_relevant(utterance, app_id=probe.active_app or ""))
        goal = utterance if not notes else f"{utterance}\nApp notes: {'; '.join(notes)}"
        is_vision_retry = utterance.lstrip().startswith("[RETRY:")
        if not is_vision_retry and continuation is None and (wf_hit := self.workflow_store.match(utterance, app_id=probe.active_app, url=probe.active_url or "")) is not None:
            wf, wf_params = wf_hit
            replayed = await _wc.replay_compiled_workflow(
                wf, wf_params, probe=probe, config=self.config, adapter=self._adapter,
                browser_bridge=self.browser_bridge, emit=self._emit, abort_check=abort_check,
                dry_run=(mode == ev.ExecutionMode.DRY_RUN),
            )
            if replayed is not None:
                if replayed.status == "ok":
                    self.workflow_store.record_replay_result(wf.workflow_id, ok=True)
                return replayed
            self.workflow_store.record_replay_result(wf.workflow_id, ok=False)
        batch_goal = bool(getattr(continuation, "batch_goal", False)) or _tc.is_batch_or_long_multi_step_goal(utterance)
        multi_step = batch_goal or (continuation is not None) or _fg.is_multi_step_goal(utterance) or _bp.is_complex_multi_action_goal(utterance)

        eff_filler = self._form_filler if (self._form_filler_explicit or (not (self._planner_explicit or self._visual_planner_explicit) and self._is_browser_probe(probe))) else None
        if not is_vision_retry and not multi_step:
            form_res, goal = await run_command_form_stage(
                utterance, goal, probe=probe, browser_bridge=self.browser_bridge, adapter=self._adapter,
                form_filler=eff_filler, safety=self.config.safety, dry_run=(mode == ev.ExecutionMode.DRY_RUN), human_approved=human_approved, emit=self._emit,
            )
            if form_res is not None:
                return form_res

        # Turbo Browser Mode: try zero-screenshot loopback MV3 DOM bridge first on browser tabs.
        if (
            not is_vision_retry and not multi_step and self.browser_bridge is not None and self.browser_bridge.is_connected
            and mode != ev.ExecutionMode.DRY_RUN and self._is_browser_probe(probe)
            and not _utterance_targets_other_app(utterance, probe)
        ):
            with contextlib.suppress(Exception):
                fast_dom = await self.browser_bridge.try_fast_browser_goal(utterance, probe, safety=self.config.safety, adapter=self._adapter)
                if fast_dom is not None:
                    dom_ok, dom_msg = fast_dom
                    return AgentRunResult(status="ok" if dom_ok else "blocked", message=dom_msg, tier=ev.ExecutionTier.TIER2, steps_taken=1, history=[dom_msg])

        # Resolve vision planner off the event loop before Direct-Hit so Command #1 has System-1 ready.
        use_vision = self.config.vision.enabled or self._visual_planner_explicit
        v_planner = await _ash.ensure_visual_planner_async(self, use_vision=use_vision, builder_fn=build_visual_planner_client)
        v37_esc = None
        has_tiny_router = self.tiny_router is not None and self.tiny_router.enabled
        if not is_vision_retry and not multi_step and not self._planner_explicit and (self.win_native_rpc is not None or self.desktop_gbuffer.snapshot().elements or has_tiny_router):
            dh_res, v37_esc, probe = await _ash.run_direct_hit_stage_for_loop(
                self, utterance, probe, use_vision=use_vision, v_planner=v_planner, mode=mode, human_approved=human_approved,
            )
            if dh_res is not None:
                return dh_res

        if use_vision and v_planner is not None:
            base_steps = max(self.max_steps, _tc.DEFAULT_BATCH_MAX_STEPS) if batch_goal else (max(self.max_steps, 28) if multi_step else max(self.max_steps, 14))
            eff_max_steps = max(base_steps, int(getattr(continuation, "max_steps", 0) or 0))
            active_brain = self._brain
            if active_brain is None and os.environ.get("OPENDIVE_MULTI_AGENT_BRAIN", "").strip() == "1" and not self._visual_planner_explicit and not self._planner_explicit:
                active_brain = self._brain = _br.maybe_build_brain(self.config)
            return await run_visual_task(
                goal, probe, visual_planner=v_planner, config=self.config, mode=mode, max_steps=eff_max_steps,
                observe_fn=self.observe, adapter=self._adapter, change_gate=self.change_gate, telemetry=self.telemetry,
                emit=self._emit, abort_check=abort_check, human_approved=human_approved, outcome_ledger=self.outcome_ledger,
                whyline_log=self.whyline_log, win_native_rpc=self.win_native_rpc, speculative_capture=self.speculative_capture,
                visual_redactor=self.visual_redactor, keyframe_ring=self.keyframe_ring, mog_grounder=self.mog_grounder,
                desktop_gbuffer=self.desktop_gbuffer, escalation=v37_esc, browser_bridge=self.browser_bridge, brain=active_brain, icon_cache=self.icon_cache,
                workflow_store=self.workflow_store, continuation=continuation,
            )

        planner = self._ensure_planner()
        history: list[str] = []
        self.steerer.start_task(goal)
        last_tier = ev.ExecutionTier.TIER2

        try:
            for step_idx in range(1, self.max_steps + 1):
                if abort_check is not None and abort_check():
                    return AgentRunResult(status="aborted", message="Aborted by user", tier=last_tier, steps_taken=step_idx - 1, history=history)

                t_step = time.perf_counter()
                obs = await self.observe(probe, mode=mode)
                t_inf0 = time.perf_counter()
                try:
                    current_goal = self.steerer.build_updated_goal() or goal
                    outcome = await planner.plan_step(current_goal, obs.snapshot.text, history=history)
                except PlannerLlmError as exc:
                    return AgentRunResult(status="error", message=scrub_secrets(f"Planner LLM unavailable: {exc}"), tier=last_tier, steps_taken=step_idx - 1, history=history)
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
                step = outcome.step

                if step.action == "done":
                    msg = step.text or step.reasoning or "Completed"
                    self.telemetry.log(stage="agent_done", utterance=utterance, tier=last_tier.value, total_ms=(time.perf_counter() - t_step) * 1000.0, observation_ms=obs.observation_ms, inference_ms=inference_ms)
                    return AgentRunResult(status="ok", message=msg, tier=last_tier, steps_taken=step_idx, history=history)

                if step.action == "ask_user":
                    return AgentRunResult(status="ok", message=step.text or step.reasoning or "Needs user input", tier=last_tier, steps_taken=step_idx, history=history)

                elem = obs.snapshot.resolve_target(step.target_ref)
                if elem is not None and not elem.enabled:
                    history.append(f"Skipped disabled target #{elem.index} ({elem.label})")
                    continue

                bounds = step.target_bounds or (elem.bounds if elem is not None else None)
                label = (elem.label if elem and elem.label else step.target_ref or step.action)[:48]
                if bounds is not None:
                    self._emit(ev.OverlayHighlightEvent(target_id=f"step-{step_idx}", bounds=bounds, label=f"[dry-run] {label}" if mode == ev.ExecutionMode.DRY_RUN else label, step_index=step_idx, total_steps=self.max_steps, style="box" if step.action == "type" else "ring", ttl_ms=self.config.overlay.highlight_ttl_ms))

                if step.text and _sg.is_denied_shell_text(step.text):
                    return AgentRunResult(status="blocked", message=f"Blocked by DENY_TEXT safety rule: {step.text[:60]}", tier=last_tier, steps_taken=step_idx, history=history)

                needs_red = step.is_destructive_ui or _sg.check_name_floor_override(elem.label if elem is not None else step.target_ref) or (self.config.safety.confirm_clipboard_paste and _sg.is_clipboard_paste_action(step.action, step.text))
                if needs_red and not human_approved:
                    return AgentRunResult(status="needs_confirmation", message=f"Confirm irreversible action: {step.action} {label}", tier=last_tier, steps_taken=step_idx - 1, history=history, pending_step=step, target_bounds=bounds)

                if mode == ev.ExecutionMode.DRY_RUN:
                    preview = f"[dry-run] Would {step.action} {label}"
                    history.append(preview)
                    return AgentRunResult(status="dry_run", message=preview, tier=last_tier, steps_taken=step_idx, history=history, target_bounds=bounds)

                t_disp0 = time.perf_counter()
                if step.action == "vision_fallback":
                    ok, desc, step_tier = await dispatch_vision_step(step, probe, mode, config=self.config, change_gate=self.change_gate, ocu=await self._ensure_ocu(), emit=self._emit, owner_app=obs.owner_app)
                else:
                    pw = await self._ensure_playwright() if (obs.source == "dom" or step.action == "navigate") else None
                    ok, desc, step_tier = await dispatch_mcp_step(step, probe, obs, mode, ocu=await self._ensure_ocu(), playwright=pw, owner_app=obs.owner_app)
                dispatch_ms, last_tier = (time.perf_counter() - t_disp0) * 1000.0, step_tier
                self.telemetry.log(stage="agent_step", utterance=utterance, tier=step_tier.value, total_ms=(time.perf_counter() - t_step) * 1000.0, observation_ms=obs.observation_ms, inference_ms=inference_ms, dispatch_ms=dispatch_ms, exec_ms=dispatch_ms)
                history.append(desc)
                self.steerer.record_completed_step(desc)
                human_approved = False
                if not ok:
                    return AgentRunResult(status="error", message=desc, tier=last_tier, steps_taken=step_idx, history=history)

            return AgentRunResult(status="max_steps_exhausted", message=f"Exhausted max agent steps ({self.max_steps}) without completing goal", tier=last_tier, steps_taken=self.max_steps, history=history)
        finally:
            self.steerer.start_task("")
            self._emit(ev.OverlayClearEvent(target_id=None))


__all__ = ["AgentRunResult", "LiveAgentLoop", "ObservationSnapshot"]
