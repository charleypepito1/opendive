"""CommandForm execution helpers and live state-aware discourse trigger precheck."""

from __future__ import annotations

import asyncio
import contextlib
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from opendive_daemon import fastpath_guards as _fg
from opendive_daemon import red_binding as _rb
from opendive_daemon.agent_backends import AgentRunResult
from opendive_daemon.browser_bridge import BlindfoldBlockedError, BrowserBridgeServer
from opendive_daemon.diag_log import log_diag
from opendive_daemon.dispatch_helpers import DispatchOutcome
from opendive_daemon.executor import resolve_platform_shortcut
from opendive_os import AdapterResult, AppEntry, MediaCommand, OSAdapter, VolumeCommand
from opendive_os.browser_prefs import resolve_effective_browser
from opendive_os.native_actions import press_hotkey, scroll_with_focus_restore
from opendive_os.tab_switcher import focus_browser_tab, surface_macos_browser
from opendive_protocol import events as _ev
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, MacrosFile
from opendive_protocol.command_form import CommandAction, CommandForm, ExecutionMethod
from opendive_protocol.config import SafetyConfig
from opendive_protocol.events import DaemonState, ExecutionTier, RiskTier, TriggerSource
from opendive_router import safety_gate as _sg
from opendive_router.command_form_filler import CommandFormFiller, fill_command_form_deterministic
from opendive_router.discourse_triggers import DiscourseIntent, evaluate_discourse

if TYPE_CHECKING:
    from opendive_daemon.headless import HeadlessDaemon

_BROWSER_APP_HINTS = ("chrome", "chromium", "brave", "edge", "safari", "firefox", "arc", "opera")
_BROWSER_QUERY_HINTS = ("tab", "onglet", "browser", "brave", "chrome", "edge", "firefox", "safari", "youtube")
_DOM_QUERY_HINTS = ("click", "clique", "press", "tap", "youtube", "home", "button", "link", "open", "ouvre")
_FOREIGN_APP_CLAUSE_RE = re.compile(r"\b(?:on|in|dans|sur)\s+(?:the\s+)?([a-z0-9][a-z0-9\s._-]{1,36})[.!?]*$", re.I)
_GENERIC_LOC_NOUNS = frozenset({"screen", "page", "browser", "tab", "window", "my screen", "the screen", "the page", "this page", "youtube", "brave", "chrome", "edge", "firefox", "safari"})
_WORD_RE = re.compile(r"[a-z0-9]{2,}", re.I)
_STOP_WORDS = frozenset({"the", "can", "you", "please", "click", "press", "tap", "button", "link", "open", "for", "me", "now", "this", "that", "on", "in"})


def _utterance_targets_other_app(utterance: str, probe: ContextProbe) -> bool:
    """Return True when the utterance explicitly targets another app/window (e.g. '... on OBS')."""
    if (m := _FOREIGN_APP_CLAUSE_RE.search(utterance.strip())) is None:
        return False
    target = " ".join(m.group(1).strip().lower().split())
    if not target or target in _GENERIC_LOC_NOUNS:
        return False
    active_ctx = f"{probe.active_app or ''} {probe.active_window_title or ''} {probe.active_url or ''}".lower()
    return target not in active_ctx and target.replace(" ", "") not in active_ctx.replace(" ", "")


def _dom_target_grounded(utterance: str, target: str) -> bool:
    """Reject blind LLM CLICK_DOM hallucinations whose target shares zero meaningful words with the utterance."""
    t_words = {w.lower() for w in _WORD_RE.findall(target) if w.lower() not in _STOP_WORDS}
    if not t_words:
        return False
    u_words = {w.lower() for w in _WORD_RE.findall(utterance) if w.lower() not in _STOP_WORDS}
    return bool(t_words & u_words) or any(any(tw in uw or uw in tw for uw in u_words if len(uw) >= 3) for tw in t_words if len(tw) >= 3)
_PASSTHROUGH_STATES = frozenset({DaemonState.DICTATING, DaemonState.HELD, DaemonState.AWAITING_CONFIRM})
_HANDOFF_ACTIONS = frozenset({CommandAction.VISION_TASK, CommandAction.QA_SCREEN, CommandAction.ASK_USER, CommandAction.NOOP})
_BROWSER_ACTIONS = frozenset({
    CommandAction.OPEN_URL, CommandAction.CLOSE_OTHER_TABS, CommandAction.FOCUS_TAB,
    CommandAction.CLICK_DOM, CommandAction.TYPE_DOM, CommandAction.YOUTUBE_ACTION,
})
_MEDIA_MAP: dict[str, MediaCommand] = {
    "play": MediaCommand.PLAY, "resume": MediaCommand.PLAY, "pause": MediaCommand.PAUSE,
    "toggle": MediaCommand.TOGGLE, "play_pause": MediaCommand.TOGGLE, "playpause": MediaCommand.TOGGLE,
    "next": MediaCommand.NEXT, "previous": MediaCommand.PREVIOUS, "prev": MediaCommand.PREVIOUS, "stop": MediaCommand.STOP,
}
_VOLUME_MAP: dict[str, VolumeCommand] = {
    "mute": VolumeCommand.MUTE, "unmute": VolumeCommand.UNMUTE, "toggle_mute": VolumeCommand.TOGGLE_MUTE,
    "up": VolumeCommand.UP, "down": VolumeCommand.DOWN, "set": VolumeCommand.SET,
}
_TAB_HOTKEY_CMDS: frozenset[str] = frozenset({"next_tab", "prev_tab", "reopen_tab"})
_DEFAULT_FORM_RECT = _ev.ScreenRect(x=0.0, y=0.0, width=1280.0, height=800.0)


def _emit_form_cue(
    emit: Callable[[Any], None] | None, *, style: Literal["scroll_down", "scroll_up", "focus", "type"],
    label: str, target_id: str,
) -> None:
    if emit is None:
        return
    with contextlib.suppress(Exception):
        emit(_ev.OverlayHighlightEvent(target_id=target_id, bounds=_DEFAULT_FORM_RECT, label=label, style=style))


def _is_browser_probe(probe: ContextProbe) -> bool:
    app_l = (probe.active_app or "").lower()
    return bool(probe.active_url) or any(tok in app_l for tok in _BROWSER_APP_HINTS)


def handle_discourse_precheck(
    daemon: HeadlessDaemon, text: str, trigger_source: TriggerSource, *, stt_ms: float = 0.0,
) -> tuple[DispatchOutcome | None, str, bool]:
    """Run 0 ms state-aware voice discourse triggers before normal utterance routing."""
    if daemon.fsm.state in _PASSTHROUGH_STATES:
        return (None, text, False)

    pq = daemon._pending_question
    pq_active = False
    if pq is not None and pq.pause is None:
        if (time.monotonic() - pq.asked_at) > 90.0:
            daemon._pending_question = None
        else:
            pq_active = True

    match = evaluate_discourse(
        text, state=daemon.fsm.state, trigger_source=trigger_source,
        has_pending_question=pq_active, question_options=pq.options if (pq_active and pq is not None) else (),
    )

    if daemon.fsm.state == DaemonState.EXECUTING:
        if match.intent == DiscourseIntent.SOFT_STOP_DONE:
            daemon.on_abort("user_done")
            daemon._emit(_ev.ActionResultEvent(action_id=f"disc-{uuid4().hex[:8]}", status="ok", message="All good - stopped", tier=ExecutionTier.TIER0, latency_ms=max(0.0, stt_ms)))
            return (DispatchOutcome(status="executed", state=daemon.fsm.state, tier="discourse", message="All good - stopped"), "", False)
        if match.intent == DiscourseIntent.INTERRUPT_AND_LISTEN:
            daemon.on_abort("voice_wait")
            daemon._emit(daemon.fsm.arm(trigger_source, reason="voice_wait"))
            daemon._emit(_ev.StatusUpdateEvent(phase="listening", detail="Paused - listening…"))
            return (DispatchOutcome(status="aborted", state=daemon.fsm.state, tier="discourse", message="Paused - listening"), "", False)
        if match.intent == DiscourseIntent.INTERRUPT_AND_REDIRECT:
            daemon.on_abort("voice_redirect")
            return (None, match.cleaned_text, False)
        if match.intent == DiscourseIntent.HARD_ABORT:
            daemon.on_abort("voice_abort")
            return (DispatchOutcome(status="aborted", state=daemon.fsm.state, tier="discourse", message="Stopped"), "", False)

    if pq_active and pq is not None:
        if match.intent == DiscourseIntent.PICK_OPTION and match.option_index is not None and 0 <= match.option_index < len(pq.options):
            chosen = pq.options[match.option_index]
            log_diag(f"discourse_pick: idx={match.option_index} chosen={chosen!r} raw={text!r}")
            return (None, chosen, False)
        if match.intent == DiscourseIntent.CONFIRM_NO:
            daemon._pending_question = None
            log_diag(f"discourse_dismiss_question: raw={text!r}")
            if daemon.fsm.state == DaemonState.ARMED:
                daemon._emit(daemon.fsm.complete("question_dismissed"))
            return (DispatchOutcome(status="aborted", state=daemon.fsm.state, tier="discourse", message="Dismissed"), "", False)

    if match.intent == DiscourseIntent.SPATIAL_CORRECTION and daemon.recent_actions:
        enriched = f"{text} [Spatial correction: {match.spatial_hint or 'adjust'}; last action: {daemon.recent_actions[-1]}]"
        return (None, enriched, True)
    if match.intent == DiscourseIntent.COMMIT_COMMAND:
        return (None, match.cleaned_text, False)
    return (None, text, False)


async def _maybe_surface_browser(must_be_visible: bool) -> None:
    if must_be_visible and sys.platform == "darwin":
        pref = resolve_effective_browser()
        await asyncio.to_thread(surface_macos_browser, pref.bundle_id or None)


async def _exec_browser_action(
    form: CommandForm, *, adapter: OSAdapter | None, browser_bridge: BrowserBridgeServer | None,
    probe: ContextProbe, safety: SafetyConfig, emit: Callable[[Any], None] | None = None,
) -> tuple[bool, str] | None:
    bridge_ok = browser_bridge is not None and browser_bridge.is_connected

    if form.action == CommandAction.OPEN_URL:
        url = str(form.params.get("url") or form.target).strip()
        if not url:
            return None
        if _sg.check_blindfold(ContextProbe(utterance=form.utterance, active_url=url), _sg.blindfold_config_from_safety(safety)).blocked:
            return (False, "sensitive_app_blindfold: blocked_target_url")
        if bridge_ok:
            from opendive_daemon.tab_actions import open_or_focus_site_via_bridge

            assert browser_bridge is not None
            return await open_or_focus_site_via_bridge(
                browser_bridge, url=url, utterance=form.utterance,
                safety=safety, probe=probe, must_be_visible=form.must_be_visible,
            )
        return ((r := await asyncio.to_thread(adapter.open_url, url)).ok, r.message) if adapter is not None else None

    if form.action == CommandAction.CLOSE_OTHER_TABS:
        if not bridge_ok:
            return None
        assert browser_bridge is not None
        keep_query = str(form.params.get("keep_query") or form.target).strip()
        res = await browser_bridge.call("close_other_tabs", {"keep_query": keep_query}, safety=safety, probe=probe)
        if res.get("ok") is False:
            return (False, f"No tab matched '{keep_query}' - kept all tabs open")
        await _maybe_surface_browser(form.must_be_visible)
        return (True, f"Closed {res.get('closed', 0)} other tab(s), kept {res.get('kept') or form.target or 'active tab'}")

    if form.action == CommandAction.FOCUS_TAB:
        from opendive_daemon.tab_actions import switch_tab_via_bridge
        from opendive_os.tab_switcher import step_browser_tab

        if form.target in _TAB_HOTKEY_CMDS:
            _emit_form_cue(emit, style="focus", label=form.target, target_id="form-focus")
            if bridge_ok and form.target in {"next_tab", "prev_tab"}:
                switched = await switch_tab_via_bridge(
                    browser_bridge, command=form.target, safety=safety, probe=probe, must_be_visible=form.must_be_visible,
                )
                if switched is not None:
                    return switched
            if form.target in {"next_tab", "prev_tab"} and sys.platform == "darwin":
                stepped = await asyncio.to_thread(step_browser_tab, "prev" if form.target == "prev_tab" else "next")
                if stepped.ok:
                    return (True, stepped.message)
            hk = await asyncio.to_thread(press_hotkey, resolve_platform_shortcut(form.target))
            return (hk.ok, hk.message)
        query = str(form.params.get("tab_query") or form.target).strip()
        prefer_other = bool(form.params.get("prefer_other", False))
        if not query:
            return None
        _emit_form_cue(emit, style="focus", label=query, target_id="form-focus")
        if bridge_ok:
            switched = await switch_tab_via_bridge(
                browser_bridge, query=query, prefer_other=prefer_other, safety=safety, probe=probe, must_be_visible=form.must_be_visible,
            )
            if switched is not None:
                return switched
        tab_res = await asyncio.to_thread(focus_browser_tab, query, prefer_other=True) if prefer_other else await asyncio.to_thread(focus_browser_tab, query)
        return (True, tab_res.message) if tab_res.ok else None

    if form.action == CommandAction.CLICK_DOM:
        if not bridge_ok or not _is_browser_probe(probe) or not (query := str(form.params.get("query") or form.target).strip()):
            return None
        assert browser_bridge is not None
        res = await browser_bridge.call("click_text", {"query": query}, safety=safety, probe=probe)
        return (True, f"Clicked '{res.get('label', form.target)}' via Turbo Browser DOM") if res.get("clicked") else None

    if form.action == CommandAction.TYPE_DOM:
        if not bridge_ok or not _is_browser_probe(probe):
            return None
        assert browser_bridge is not None
        typed = str(form.params.get("text") or form.target)
        if _sg.is_denied_shell_text(typed):
            return (False, "Blocked by DENY_TEXT safety policy")
        sel, qry = form.params.get("selector"), form.params.get("query")
        res = await browser_bridge.type_text(
            typed,
            selector=sel if isinstance(sel, str) else None, query=qry if isinstance(qry, str) else None,
            replace=bool(form.params.get("replace", False)), submit=bool(form.params.get("submit", False)),
            probe=probe, safety=safety,
        )
        return (True, "Typed text via Turbo Browser DOM") if res.get("ok") else None

    if form.action == CommandAction.YOUTUBE_ACTION:
        if not bridge_ok or not (act := str(form.params.get("action") or form.target).strip()):
            return None
        assert browser_bridge is not None
        res = await browser_bridge.call("youtube_action", {"action": act}, safety=safety, probe=probe)
        if act == "copy_description" and res.get("ok") and (txt := str(res.get("text") or "").strip()):
            if adapter is not None:
                await asyncio.to_thread(adapter.clipboard_write, txt)
            return (True, f"Copied video description ({len(txt)} chars)")
        return (True, str(res.get("detail") or f"Executed YouTube action '{act}'")) if res.get("ok") else None

    return None


async def execute_command_form(
    form: CommandForm, *, adapter: OSAdapter | None, browser_bridge: BrowserBridgeServer | None,
    probe: ContextProbe, safety: SafetyConfig, dry_run: bool = False,
    emit: Callable[[Any], None] | None = None,
) -> tuple[bool, str] | None:
    """Execute a filled CommandForm via Turbo Browser Bridge or OS adapter; return None to hand off."""
    if (bf := _sg.check_blindfold(probe, _sg.blindfold_config_from_safety(safety))).blocked:
        return (False, f"sensitive_app_blindfold: {bf.reason}")
    if form.method in {ExecutionMethod.VISION, ExecutionMethod.QA} or form.action in _HANDOFF_ACTIONS:
        return None
    if dry_run:
        return (True, f"[dry-run] {form.action.value}: {form.target or form.summary}")

    try:
        if form.action in _BROWSER_ACTIONS:
            return await _exec_browser_action(form, adapter=adapter, browser_bridge=browser_bridge, probe=probe, safety=safety, emit=emit)

        if form.action == CommandAction.SCROLL:
            direction = str(form.params.get("direction") or form.target or "down").lower()
            raw_amt = form.params.get("amount", 600)
            amount = int(raw_amt) if isinstance(raw_amt, (int, float)) and not isinstance(raw_amt, bool) else 600
            _emit_form_cue(emit, style="scroll_up" if direction == "up" else "scroll_down", label=f"Scroll {direction}", target_id="form-scroll")
            if browser_bridge is not None and browser_bridge.is_connected and _is_browser_probe(probe):
                res = await browser_bridge.call("scroll_page", {"direction": direction, "amount": amount}, safety=safety, probe=probe)
                if res.get("scrolled", True):
                    return (True, f"Scrolled {direction} via Turbo Browser")
            sc_res = await asyncio.to_thread(scroll_with_focus_restore, direction, amount)
            return (sc_res.ok, sc_res.message)

        if form.action in {CommandAction.OPEN_APP, CommandAction.FOCUS_APP} and adapter is not None:
            target = str(form.params.get("path") or form.params.get("app_name") or form.target or form.window).strip()
            if target:
                if _sg.check_blindfold(ContextProbe(utterance=form.utterance, active_app=target), _sg.blindfold_config_from_safety(safety)).blocked:
                    return (False, "sensitive_app_blindfold: blocked_target_app")
                _emit_form_cue(emit, style="focus", label=target, target_id="form-focus")
                os_res = await (asyncio.to_thread(adapter.open_app, target) if form.action == CommandAction.OPEN_APP else asyncio.to_thread(adapter.focus_app, target))
                return (os_res.ok, os_res.message)

        if form.action in {CommandAction.CLOSE_TAB, CommandAction.NEW_TAB}:
            if form.action == CommandAction.NEW_TAB and browser_bridge is not None and browser_bridge.is_connected and (url := str(form.params.get("url") or "").strip()):
                await browser_bridge.call("open_url", {"url": url}, safety=safety, probe=probe)
                return (True, f"Opened new tab {url}")
            hk_res = await asyncio.to_thread(press_hotkey, resolve_platform_shortcut("close_tab" if form.action == CommandAction.CLOSE_TAB else "new_tab"))
            return (hk_res.ok, hk_res.message)

        if (
            form.action == CommandAction.MEDIA
            and adapter is not None
            and (mcmd := _MEDIA_MAP.get(str(form.params.get("command") or form.target).strip().lower())) is not None
        ):
            m_res = await asyncio.to_thread(adapter.media_control, mcmd)
            return (m_res.ok, m_res.message)

        if (
            form.action == CommandAction.VOLUME
            and adapter is not None
            and (vcmd := _VOLUME_MAP.get(str(form.params.get("command") or form.target).strip().lower())) is not None
        ):
            raw_lvl = form.params.get("level")
            lvl = max(0, min(100, raw_lvl)) if isinstance(raw_lvl, int) and not isinstance(raw_lvl, bool) else (max(0, min(100, int(raw_lvl))) if isinstance(raw_lvl, str) and raw_lvl.isdigit() else None)
            v_res = await asyncio.to_thread(adapter.volume_control, vcmd, lvl)
            return (v_res.ok, v_res.message)

        if form.action == CommandAction.DICTATE and adapter is not None and (txt := str(form.params.get("text") or form.target)):
            if _sg.is_denied_shell_text(txt):
                return (False, "Blocked by DENY_TEXT safety policy")
            d_res = await asyncio.to_thread(adapter.inject_text, txt)
            return (d_res.ok, d_res.message)

        if form.action == CommandAction.CANCEL:
            return (True, "Active task cancelled")
    except BlindfoldBlockedError as exc:
        return (False, str(exc))
    except RuntimeError:
        return None
    return None


async def try_resolve_command_form(
    utterance: str, *, probe: ContextProbe, browser_bridge: BrowserBridgeServer | None,
    adapter: OSAdapter | None, apps: Sequence[AppEntry] = (), macros: MacrosFile | None = None,
    form_filler: CommandFormFiller | None = None, safety: SafetyConfig, dry_run: bool = False,
    human_approved: bool = False, emit: Callable[[Any], None] | None = None,
) -> tuple[CommandForm | None, tuple[bool, str] | None]:
    """Fetch bounded browser context, fill CommandForm (Layer 0 -> Layer 1), and execute if safe."""
    bridge_ok = browser_bridge is not None and browser_bridge.is_connected
    open_tabs: list[Mapping[str, Any]] = []
    dom_elements: list[Mapping[str, Any]] = []
    utt_low = utterance.lower()
    active_is_browser = _is_browser_probe(probe)
    if _utterance_targets_other_app(utterance, probe):
        log_diag(f"command_form_skip_foreign_app: utt={utterance!r} active={probe.active_app!r} -> Vision")
        return (None, None)
    explicit_browser = (
        any(tok in utt_low for tok in _BROWSER_QUERY_HINTS)
        if active_is_browser
        else bool(_fg.EXPLICIT_BROWSER_RE.search(utt_low))
    )

    if bridge_ok and (active_is_browser or explicit_browser):
        assert browser_bridge is not None
        want_dom = active_is_browser and (any(tok in utt_low for tok in _DOM_QUERY_HINTS) or not explicit_browser)
        with contextlib.suppress(Exception):
            async with asyncio.timeout(0.35):
                async def _get_tabs() -> list[Mapping[str, Any]]:
                    with contextlib.suppress(Exception):
                        r = await browser_bridge.call("list_tabs", {}, timeout_s=0.3, safety=safety, probe=probe)
                        raw = r.get("tabs", r.get("value"))
                        return [t for t in raw if isinstance(t, Mapping)] if isinstance(raw, list) else []
                    return []

                async def _get_dom() -> list[Mapping[str, Any]]:
                    with contextlib.suppress(Exception):
                        r = await browser_bridge.dom_snapshot(probe=probe, safety=safety, timeout_s=0.3)
                        return [e for e in r["elements"] if isinstance(e, Mapping)] if isinstance(r.get("elements"), list) else []
                    return []

                open_tabs, dom_elements = await asyncio.gather(_get_tabs(), _get_dom()) if want_dom else (await _get_tabs(), [])

    bridge_for_form = bridge_ok and (active_is_browser or explicit_browser)
    eff_browser = resolve_effective_browser().name
    form = fill_command_form_deterministic(
        utterance, probe=probe, browser_bridge_connected=bridge_for_form,
        default_browser=eff_browser, dom_elements=dom_elements, open_tabs=open_tabs, apps=apps, macros=macros,
    )
    if form is None and form_filler is not None:
        form = await form_filler.fill(
            utterance, probe=probe, browser_bridge_connected=bridge_for_form,
            default_browser=eff_browser, dom_elements=dom_elements, open_tabs=open_tabs,
            installed_apps=[a.name for a in apps] if apps else probe.installed_apps_sample,
        )
    if form is None:
        return (None, None)
    if form.action == CommandAction.FOCUS_TAB and form.target not in _TAB_HOTKEY_CMDS:
        tab_q = str(form.params.get("tab_query") or form.target).strip()
        if not _fg.should_allow_browser_tab_focus(tab_q, probe, utterance):
            return (None, None)
    if form.filled_by in {"tier1_local_llm", "tier1_cloud_llm"} and form.action == CommandAction.CLICK_DOM and not _dom_target_grounded(utterance, form.target or str(form.params.get("query") or "")):
        log_diag(f"command_form_reject_ungrounded_dom: utt={utterance!r} target={form.target!r} -> Vision")
        return (None, None)

    if form.action in {CommandAction.CLICK_DOM, CommandAction.TYPE_DOM}:
        dom_ref = str(form.params.get("query") or form.params.get("selector") or "")
        if _sg.check_name_floor_override(form.target) or _sg.is_destructive_target(
            form.target, dom_ref, action=form.action.value, submit=bool(form.params.get("submit", False))
        ):
            form = form.model_copy(update={"risk": RiskTier.RED})

    log_diag(f"command_form: filled_by={form.filled_by} action={form.action.value} method={form.method.value} window={form.window!r} target={form.target!r}")
    if (form.risk == RiskTier.RED and not human_approved) or form.action == CommandAction.ASK_USER or form.missing_info:
        return (form, None)
    res = await execute_command_form(form, adapter=adapter, browser_bridge=browser_bridge, probe=probe, safety=safety, dry_run=dry_run, emit=emit)
    return (form, res)


async def run_command_form_stage(
    utterance: str, goal: str, *, probe: ContextProbe, browser_bridge: BrowserBridgeServer | None,
    adapter: OSAdapter | None, form_filler: CommandFormFiller | None, safety: SafetyConfig, dry_run: bool = False,
    human_approved: bool = False, emit: Callable[[Any], None] | None = None,
) -> tuple[AgentRunResult | None, str]:
    """Run CommandForm resolution inside LiveAgentLoop; fall through to Vision on blind text misses."""
    form, res = await try_resolve_command_form(
        utterance, probe=probe, browser_bridge=browser_bridge, adapter=adapter,
        form_filler=form_filler, safety=safety, dry_run=dry_run, human_approved=human_approved, emit=emit,
    )
    if res is not None:
        if res[0]:
            return (AgentRunResult(status="ok", message=res[1], tier=ExecutionTier.TIER1_5, steps_taken=1, history=[res[1]]), goal)
        if "blindfold" in res[1].lower() or "sensitive_app" in res[1].lower():
            return (AgentRunResult(status="blocked", message=res[1], tier=ExecutionTier.TIER1_5, steps_taken=1, history=[res[1]]), goal)
        log_diag(f"command_form_fallthrough: reason={res[1]!r} -> escalating to visual planner")
        return (None, goal)
    if form is not None and form.risk == RiskTier.RED:
        msg = f"Confirm irreversible action: {form.action.value} {form.target or form.summary}".strip()
        pa = _rb.make_command_form_pending_action(form)
        return (AgentRunResult(status="needs_confirmation", message=msg, tier=ExecutionTier.TIER1_5, steps_taken=0, pending_action=pa), goal)
    if form is not None and (form.action == CommandAction.ASK_USER or form.missing_info):
        if form.filled_by == "tier0_deterministic" or bool(form.question_options):
            return (AgentRunResult(status="ask_user", message=form.missing_info or form.summary or "Could you clarify?", tier=ExecutionTier.TIER1_5, steps_taken=0, question_options=tuple(form.question_options)), goal)
        log_diag(f"command_form_skip_blind_ask: filled_by={form.filled_by} q={form.missing_info!r} -> escalating to visual planner")
        return (None, goal)
    if form is not None and form.method == ExecutionMethod.VISION and form.window and form.must_be_visible and adapter is not None and form.window.lower() != (probe.active_app or "").lower():
        goal = f"{goal}\n[Target window: {form.window}]"
    return (None, goal)


def try_execute_fastpath_via_bridge(
    daemon: HeadlessDaemon, plan: ActionPlan, probe: ContextProbe | None
) -> AdapterResult | None:
    """Prefer the connected MV3 browser bridge for fast-path OPEN_URL, WEB_SEARCH, and tab switching."""
    if daemon.dry_run or len(plan.steps) != 1:
        return None
    bridge = getattr(daemon.agent_loop, "browser_bridge", None) if daemon.agent_loop is not None else None
    if bridge is None or not bridge.is_connected:
        return None
    step = plan.steps[0]
    from opendive_daemon.dispatch_helpers import run_coro_sync
    from opendive_daemon.tab_actions import open_or_focus_site_via_bridge, switch_tab_via_bridge

    try:
        if step.kind in {ActionKind.OPEN_URL, ActionKind.WEB_SEARCH}:
            url = str(step.params.get("url") or step.target).strip()
            if not url.lower().startswith(("http://", "https://")):
                return None
            res = run_coro_sync(open_or_focus_site_via_bridge(bridge, url=url, utterance=plan.utterance, safety=daemon.config.safety, probe=probe))
            if res is not None:
                return AdapterResult(ok=res[0], code="ok" if res[0] else "open_url_error", message=res[1], data={"url": url})
            return None
        if step.kind == ActionKind.WINDOW_MANAGE and str(step.params.get("command") or step.target) in {"next_tab", "prev_tab"}:
            cmd = str(step.params.get("command") or step.target)
            res = run_coro_sync(switch_tab_via_bridge(bridge, command=cmd, safety=daemon.config.safety, probe=probe))
            if res is not None:
                return AdapterResult(ok=res[0], code="ok" if res[0] else "tab_switch_error", message=res[1])
            return None
        if step.kind == ActionKind.FOCUS_WINDOW and str(step.params.get("command") or "") == "focus_tab":
            q = str(step.params.get("tab_query") or step.target).strip()
            prefer_other = bool(step.params.get("prefer_other", False))
            res = run_coro_sync(switch_tab_via_bridge(bridge, query=q, prefer_other=prefer_other, safety=daemon.config.safety, probe=probe))
            if res is not None:
                return AdapterResult(ok=res[0], code="ok" if res[0] else "tab_not_found", message=res[1])
            return None
    except BlindfoldBlockedError as exc:
        return AdapterResult(ok=False, code="blindfold_blocked", message=str(exc))
    except Exception:
        return None
    return None


__all__ = ["execute_command_form", "handle_discourse_precheck", "run_command_form_stage", "try_execute_fastpath_via_bridge", "try_resolve_command_form"]
