"""Deterministic Tier-0/1/1.5 ActionPlan executor for OpenDive."""

from __future__ import annotations

import contextlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from opendive_os import (
    AdapterResult,
    AppEntry,
    MediaCommand,
    OSAdapter,
    VolumeCommand,
    WindowCommand,
    get_os_adapter,
)
from opendive_protocol.actions import ActionKind, ActionPlan, ContextProbe, MacrosFile, PlannedStep
from opendive_protocol.config import OpenDiveConfig, load_config, load_macros
from opendive_protocol.events import OverlayHighlightEvent, RiskTier, ScreenRect, TriggerSource
from opendive_router import (
    check_plan_safety,
    looks_like_app_launch,
    match_fastpath,
    should_escalate,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_ESCALATE_SYSTEM1 = 2

_MEDIA_ALIASES: dict[str, MediaCommand] = {
    "play": MediaCommand.PLAY,
    "resume": MediaCommand.PLAY,
    "pause": MediaCommand.PAUSE,
    "toggle": MediaCommand.TOGGLE,
    "play_pause": MediaCommand.TOGGLE,
    "playpause": MediaCommand.TOGGLE,
    "next": MediaCommand.NEXT,
    "previous": MediaCommand.PREVIOUS,
    "prev": MediaCommand.PREVIOUS,
    "stop": MediaCommand.STOP,
}

_VOLUME_ALIASES: dict[str, VolumeCommand] = {
    "mute": VolumeCommand.MUTE,
    "unmute": VolumeCommand.UNMUTE,
    "toggle_mute": VolumeCommand.TOGGLE_MUTE,
    "up": VolumeCommand.UP,
    "down": VolumeCommand.DOWN,
    "set": VolumeCommand.SET,
}

_WINDOW_ALIASES: dict[str, WindowCommand] = {
    "focus": WindowCommand.FOCUS,
    "minimize": WindowCommand.MINIMIZE,
    "maximize": WindowCommand.MAXIMIZE,
    "tile_left": WindowCommand.TILE_LEFT,
    "tile_right": WindowCommand.TILE_RIGHT,
    "close": WindowCommand.CLOSE,
}

_DEFAULT_VIEWPORT_RECT = ScreenRect(x=0.0, y=0.0, width=1280.0, height=800.0)
_DEFAULT_TYPE_RECT = ScreenRect(x=440.0, y=340.0, width=400.0, height=36.0)
_KineticStyle = Literal["scroll_down", "scroll_up", "slow_scroll", "window_manage", "focus", "type"]

_BASE_SHORTCUTS: dict[str, str] = {
    "next_tab": "ctrl+tab", "prev_tab": "ctrl+shift+tab",
    "zoom_in": "ctrl++", "zoom_out": "ctrl+-", "zoom_reset": "ctrl+0",
    "new_tab": "ctrl+t", "close_tab": "ctrl+w", "reopen_tab": "ctrl+shift+t",
    "browser_back": "alt+left", "browser_forward": "alt+right",
    "browser_reload": "ctrl+r", "browser_find": "ctrl+f",
    "undo": "ctrl+z", "copy": "ctrl+c", "scroll_top": "home", "scroll_bottom": "end",
}
_MACOS_SHORTCUT_OVERRIDES: dict[str, str] = {
    "new_tab": "cmd+t", "close_tab": "cmd+w", "reopen_tab": "cmd+shift+t",
    "browser_back": "cmd+[", "browser_forward": "cmd+]",
    "browser_reload": "cmd+r", "browser_find": "cmd+f",
    "undo": "cmd+z", "copy": "cmd+c",
    "zoom_in": "cmd++", "zoom_out": "cmd+-", "zoom_reset": "cmd+0",
}


def resolve_platform_shortcut(command: str) -> str:
    """Resolve a viewport/browser shortcut command to the platform-appropriate hotkey chord."""
    key = command.strip().lower()
    if sys.platform == "darwin" and key in _MACOS_SHORTCUT_OVERRIDES:
        return _MACOS_SHORTCUT_OVERRIDES[key]
    return _BASE_SHORTCUTS.get(key, key)


def _emit_step_animation(
    step: PlannedStep, *, step_idx: int, total_steps: int, emit: Callable[[Any], None] | None
) -> None:
    """Emit a Zero-Blue Bone Plate kinetic overlay cue for Tier-0 / Tier-1.5 fast-path steps."""
    if emit is None:
        return
    style: _KineticStyle | None = None
    label = step.target or step.summary
    bounds = step.target_bounds or _DEFAULT_VIEWPORT_RECT

    if step.kind == ActionKind.OPEN_APP:
        style, label = "focus", str(step.params.get("app_name") or step.target or "Open")
    elif step.kind == ActionKind.FOCUS_WINDOW:
        style = "focus"
        label = str(step.params.get("tab_query") or step.params.get("app_name") or step.target or "Focus")
    elif step.kind == ActionKind.DICTATE_TEXT:
        style, label, bounds = "type", "Type", step.target_bounds or _DEFAULT_TYPE_RECT
    elif step.kind == ActionKind.WINDOW_MANAGE:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        if raw_cmd == "scroll":
            direction = str(step.params.get("direction") or step.target or "down").strip().lower()
            style, label = ("scroll_up" if direction == "up" else "scroll_down"), f"Scroll {direction}"
        elif raw_cmd == "slow_scroll":
            direction = str(step.params.get("direction") or step.target or "down").strip().lower()
            style, label = "slow_scroll", f"Slow-scroll {direction}"
        elif raw_cmd == "scroll_top":
            style, label = "scroll_up", "Scroll up"
        elif raw_cmd == "scroll_bottom":
            style, label = "scroll_down", "Scroll down"
        elif raw_cmd in _WINDOW_ALIASES:
            style = "focus" if _WINDOW_ALIASES[raw_cmd] == WindowCommand.FOCUS else "window_manage"
            label = raw_cmd

    if style is None:
        return
    with contextlib.suppress(Exception):
        emit(
            OverlayHighlightEvent(
                target_id=f"tier0-{style}-{step_idx}",
                bounds=bounds,
                label=label,
                step_index=step_idx,
                total_steps=max(1, total_steps),
                style=style,
            )
        )


def _execute_step(step: PlannedStep, adapter: OSAdapter) -> AdapterResult:
    if step.kind == ActionKind.OPEN_APP:
        target = str(step.params.get("path") or step.params.get("app_name") or step.target)
        return adapter.open_app(target)

    if step.kind == ActionKind.FOCUS_WINDOW:
        if str(step.params.get("command") or "") == "focus_tab":
            from opendive_os.tab_switcher import focus_browser_tab
            from opendive_router.tier0_fastpath import BUILTIN_WEB_SHORTCUTS

            tab_query = str(step.params.get("tab_query") or step.target).strip()
            prefer_other = bool(step.params.get("prefer_other", False))
            tab_res = focus_browser_tab(tab_query, prefer_other=True) if prefer_other else focus_browser_tab(tab_query)
            if tab_res.ok:
                return tab_res
            shortcut = BUILTIN_WEB_SHORTCUTS.get(tab_query.lower())
            if shortcut is not None and not prefer_other:
                return adapter.open_url(shortcut[1])
            return tab_res
        app_name = str(step.params.get("app_name") or step.target)
        return adapter.focus_app(app_name)

    if step.kind in {ActionKind.OPEN_URL, ActionKind.WEB_SEARCH}:
        return adapter.open_url(step.target)

    if step.kind == ActionKind.MEDIA_CONTROL:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        media_cmd = _MEDIA_ALIASES.get(raw_cmd)
        if media_cmd is None:
            return AdapterResult(
                ok=False, code="invalid_command", message=f"Unsupported media command: {raw_cmd}"
            )
        return adapter.media_control(media_cmd)

    if step.kind == ActionKind.VOLUME_CONTROL:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        vol_cmd = _VOLUME_ALIASES.get(raw_cmd)
        if vol_cmd is None:
            return AdapterResult(
                ok=False, code="invalid_command", message=f"Unsupported volume command: {raw_cmd}"
            )
        raw_level = step.params.get("level")
        level: int | None = None
        if isinstance(raw_level, bool):
            level = None
        elif isinstance(raw_level, int):
            level = max(0, min(100, raw_level))
        elif isinstance(raw_level, str) and raw_level.isdigit():
            level = max(0, min(100, int(raw_level)))
        return adapter.volume_control(vol_cmd, level=level)

    if step.kind == ActionKind.WINDOW_MANAGE:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        if raw_cmd == "scroll":
            from opendive_os.native_actions import scroll_with_focus_restore

            direction = str(step.params.get("direction") or step.target or "down")
            raw_amt = step.params.get("amount", 960)
            amt = int(raw_amt) if isinstance(raw_amt, (int, float)) else 960
            region_raw = step.params.get("region")
            region = str(region_raw) if isinstance(region_raw, str) and region_raw.strip() else None
            return scroll_with_focus_restore(direction, amt, region=region) if region else scroll_with_focus_restore(direction, amt)
        if raw_cmd == "slow_scroll":
            from opendive_os.native_actions import slow_scroll

            direction = str(step.params.get("direction") or step.target or "down")
            raw_steps = step.params.get("steps", 12)
            steps = int(raw_steps) if isinstance(raw_steps, (int, float)) else 12
            region_raw = step.params.get("region")
            region = str(region_raw) if isinstance(region_raw, str) and region_raw.strip() else None
            return slow_scroll(direction, steps=steps, region=region) if region else slow_scroll(direction, steps=steps)
        if raw_cmd in _BASE_SHORTCUTS:
            if raw_cmd in {"next_tab", "prev_tab"} and sys.platform == "darwin" and type(adapter).__module__.startswith("opendive_os.") and type(adapter).__name__ != "FakeOSAdapter":
                from opendive_os.tab_switcher import step_browser_tab

                stepped = step_browser_tab("prev" if raw_cmd == "prev_tab" else "next")
                if stepped.ok:
                    return stepped
            from opendive_os.native_actions import press_hotkey

            return press_hotkey(resolve_platform_shortcut(raw_cmd))
        win_cmd = _WINDOW_ALIASES.get(raw_cmd)
        if win_cmd is None:
            return AdapterResult(
                ok=False, code="invalid_command", message=f"Unsupported window command: {raw_cmd}"
            )
        win_target_raw = step.params.get("target")
        win_target = str(win_target_raw) if win_target_raw is not None else None
        return adapter.window_manage(win_cmd, target=win_target)

    if step.kind == ActionKind.CLIPBOARD:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        if raw_cmd in {"read", "get", "paste"}:
            return adapter.clipboard_read()
        if raw_cmd in {"write", "set", "copy"}:
            return adapter.clipboard_write(str(step.params.get("text", "")))
        return AdapterResult(
            ok=False, code="invalid_command", message=f"Unsupported clipboard command: {raw_cmd}"
        )

    if step.kind == ActionKind.DICTATE_TEXT:
        text = str(step.params.get("text") or step.target)
        return adapter.inject_text(text)

    if step.kind == ActionKind.CANCEL:
        return AdapterResult(
            ok=True,
            code="cancelled",
            message="Active task cancelled",
            data={"command": str(step.params.get("command") or "cancel")},
        )

    return AdapterResult(
        ok=False,
        code="unsupported_action",
        message=f"ActionKind '{step.kind.value}' is not handled by Tier-0/1 executor",
    )


def execute_plan(
    plan: ActionPlan,
    adapter: OSAdapter | None,
    dry_run: bool = False,
    *,
    on_event: Callable[[Any], None] | None = None,
    emit: Callable[[Any], None] | None = None,
) -> AdapterResult:
    """Execute a Tier-0/1/1.5 ``ActionPlan`` via ``OSAdapter`` (no-op when ``dry_run=True``)."""
    if dry_run:
        return AdapterResult(
            ok=True,
            code="dry_run",
            message=f"[dry-run] {plan.summary}",
            data={
                "action_id": plan.action_id,
                "tier": plan.tier.value,
                "steps": [step.model_dump(mode="json") for step in plan.steps],
            },
        )

    if not plan.steps:
        return AdapterResult(
            ok=False, code="empty_plan", message="ActionPlan contains no executable steps"
        )

    if all(step.kind == ActionKind.CANCEL for step in plan.steps):
        return AdapterResult(
            ok=True,
            code="cancelled",
            message="Active task cancelled",
            data={"action_id": plan.action_id},
        )

    if adapter is None:
        return AdapterResult(
            ok=False,
            code="missing_adapter",
            message="An OSAdapter instance is required when dry_run=False",
        )

    sink = emit or on_event
    last_result = AdapterResult(ok=True, code="ok", message=plan.summary)
    total = len(plan.steps)
    for idx, step in enumerate(plan.steps, start=1):
        _emit_step_animation(step, step_idx=idx, total_steps=total, emit=sink)
        last_result = _execute_step(step, adapter)
        if not last_result.ok:
            return last_result
    return last_result


def _load_macros_safely(
    macros_path: Path | None,
    config: OpenDiveConfig,
    config_path: Path | None,
) -> MacrosFile:
    candidates: list[Path] = []
    if macros_path is not None:
        candidates.append(macros_path)
    if config_path is not None:
        cfg_macro = Path(config.macros_path)
        if not cfg_macro.is_absolute():
            cfg_macro = config_path.parent / cfg_macro
        candidates.append(cfg_macro)
    candidates.append(Path.cwd() / "macros.toml")
    candidates.append(Path.cwd() / "macros.example.toml")
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root / "macros.example.toml")

    for candidate in candidates:
        if candidate.is_file():
            try:
                return load_macros(candidate)
            except (OSError, ValueError):
                return MacrosFile()
    return MacrosFile()


def _resolve_adapter_safe(*, dry_run: bool) -> OSAdapter | None:
    try:
        return get_os_adapter()
    except ImportError:
        if dry_run:
            return None
        raise


def run_exec(
    utterance: str,
    *,
    dry_run: bool = False,
    as_json: bool = False,
    macros_path: Path | None = None,
    config_path: Path | None = None,
    adapter: OSAdapter | None = None,
    on_event: Callable[[Any], None] | None = None,
    emit: Callable[[Any], None] | None = None,
) -> tuple[int, str]:
    """Route and execute a single utterance through Tier-0 / Tier-1.5 fast-paths."""
    t0 = time.perf_counter()

    if config_path is not None:
        if not config_path.is_file():
            msg = f"Config file not found: {config_path}"
            if as_json:
                return EXIT_ERROR, json.dumps({"status": "error", "message": msg})
            return EXIT_ERROR, msg
        config = load_config(config_path)
    else:
        config = OpenDiveConfig()

    macros = _load_macros_safely(macros_path, config, config_path)
    min_score = float(config.router.tier0_rapidfuzz_min)

    plan = match_fastpath(
        utterance,
        macros=macros,
        apps=(),
        trigger_source=TriggerSource.CLI,
        min_score=min_score,
    )

    resolved_adapter = adapter
    if plan is None and looks_like_app_launch(utterance) and not should_escalate(utterance):
        if resolved_adapter is None:
            resolved_adapter = _resolve_adapter_safe(dry_run=dry_run)
        apps: list[AppEntry] = (
            resolved_adapter.list_installed_apps() if resolved_adapter is not None else []
        )
        if apps:
            plan = match_fastpath(
                utterance,
                macros=macros,
                apps=apps,
                trigger_source=TriggerSource.CLI,
                min_score=min_score,
            )

    if plan is None:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if as_json:
            payload = {
                "status": "escalate",
                "code": "ESCALATE_SYSTEM1",
                "utterance": utterance,
                "elapsed_ms": elapsed_ms,
            }
            return EXIT_ESCALATE_SYSTEM1, json.dumps(payload)
        return EXIT_ESCALATE_SYSTEM1, "ESCALATE_SYSTEM1"

    if not dry_run and resolved_adapter is None:
        resolved_adapter = get_os_adapter()

    if not dry_run:
        probe = ContextProbe(utterance=utterance, trigger_source=TriggerSource.CLI)
        if resolved_adapter is not None:
            with contextlib.suppress(Exception):
                win = resolved_adapter.get_active_window()
                probe = ContextProbe(utterance=utterance, trigger_source=TriggerSource.CLI, active_app=win.app_name, active_window_title=win.window_title, active_url=win.url)
        decision = check_plan_safety(plan, probe, config.safety)
        if decision.blocked_by_blindfold or decision.risk == RiskTier.RED or not decision.accepted:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            msg = f"Blocked by safety policy: {decision.reason}"
            if as_json:
                return EXIT_ERROR, json.dumps({"status": "rejected", "reason": decision.reason, "message": msg, "elapsed_ms": elapsed_ms})
            return EXIT_ERROR, msg

    result = execute_plan(plan, resolved_adapter, dry_run=dry_run, on_event=on_event, emit=emit)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if as_json:
        payload = {
            "status": "ok" if result.ok else "error",
            "dry_run": dry_run,
            "elapsed_ms": elapsed_ms,
            "plan": plan.model_dump(mode="json"),
            "result": {
                "ok": result.ok,
                "code": result.code,
                "message": result.message,
                "data": result.data,
            },
        }
        return (EXIT_OK if result.ok else EXIT_ERROR), json.dumps(payload)

    line = f"[{plan.tier.value}] {result.code}: {plan.summary} ({elapsed_ms:.2f} ms)"
    return (EXIT_OK if result.ok else EXIT_ERROR), line


__all__ = ["EXIT_ERROR", "EXIT_ESCALATE_SYSTEM1", "EXIT_OK", "execute_plan", "resolve_platform_shortcut", "run_exec"]
