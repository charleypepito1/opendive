"""OpenDive CLI entrypoint (`opendive exec`) and deterministic ActionPlan executor."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from opendive_os import (
    AdapterResult,
    AppEntry,
    MediaCommand,
    OSAdapter,
    VolumeCommand,
    WindowCommand,
    get_os_adapter,
)
from opendive_protocol.actions import ActionKind, ActionPlan, MacrosFile, PlannedStep
from opendive_protocol.config import OpenDiveConfig, load_config, load_macros
from opendive_protocol.events import TriggerSource
from opendive_router import (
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


def _execute_step(step: PlannedStep, adapter: OSAdapter) -> AdapterResult:
    if step.kind == ActionKind.OPEN_APP:
        target = str(step.params.get("path") or step.params.get("app_name") or step.target)
        return adapter.open_app(target)

    if step.kind == ActionKind.FOCUS_WINDOW:
        app_name = str(step.params.get("app_name") or step.target)
        return adapter.focus_app(app_name)

    if step.kind in {ActionKind.OPEN_URL, ActionKind.WEB_SEARCH}:
        return adapter.open_url(step.target)

    if step.kind == ActionKind.MEDIA_CONTROL:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        media_cmd = _MEDIA_ALIASES.get(raw_cmd)
        if media_cmd is None:
            return AdapterResult(
                ok=False,
                code="invalid_command",
                message=f"Unsupported media command: {raw_cmd}",
            )
        return adapter.media_control(media_cmd)

    if step.kind == ActionKind.VOLUME_CONTROL:
        raw_cmd = str(step.params.get("command") or step.target).strip().lower()
        vol_cmd = _VOLUME_ALIASES.get(raw_cmd)
        if vol_cmd is None:
            return AdapterResult(
                ok=False,
                code="invalid_command",
                message=f"Unsupported volume command: {raw_cmd}",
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
        win_cmd = _WINDOW_ALIASES.get(raw_cmd)
        if win_cmd is None:
            return AdapterResult(
                ok=False,
                code="invalid_command",
                message=f"Unsupported window command: {raw_cmd}",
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
            ok=False,
            code="invalid_command",
            message=f"Unsupported clipboard command: {raw_cmd}",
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
            ok=False,
            code="empty_plan",
            message="ActionPlan contains no executable steps",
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

    last_result = AdapterResult(ok=True, code="ok", message=plan.summary)
    for step in plan.steps:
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

    # First pass: avoid OS app scan when macros/exact/parametric rules already match.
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

    result = execute_plan(plan, resolved_adapter, dry_run=dry_run)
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


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``opendive`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="opendive",
        description="OpenDive desktop voice, gesture, and text agent CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    exec_parser = subparsers.add_parser(
        "exec",
        help="Execute a single command via the offline Tier-0 / Tier-1.5 fast-path.",
    )
    exec_parser.add_argument("utterance", help="Spoken or typed command to execute.")
    exec_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and validate the ActionPlan without touching host OS.",
    )
    exec_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )
    exec_parser.add_argument(
        "--macros",
        type=Path,
        default=None,
        help="Path to macros.toml manifest (falls back to macros.example.toml if present).",
    )
    exec_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.toml.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run the OpenDive daemon loop (headless audio or scripted commands).",
    )
    run_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Tauri overlay shell.",
    )
    run_parser.add_argument(
        "--ws",
        action="store_true",
        help="Run authenticated loopback WebSocket server for Tauri overlay sidecar.",
    )
    run_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Loopback WebSocket port (0 = ephemeral).",
    )
    run_parser.add_argument(
        "--no-stdin-watchdog",
        action="store_true",
        help="Disable stdin-EOF parent-death watchdog in --ws mode.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not execute host OS mutations.",
    )
    run_parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip opening the microphone duplex stream.",
    )
    run_parser.add_argument(
        "--latency-log",
        type=Path,
        default=None,
        help="Optional JSONL path for per-stage latency and RSS telemetry.",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.toml.",
    )
    run_parser.add_argument(
        "--macros",
        type=Path,
        default=None,
        help="Optional path to macros.toml.",
    )

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Audit host RAM, profile recommendation, macOS TCC, audio, cache, and MCP readiness.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON diagnostics.",
    )
    doctor_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.toml.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint registered as ``opendive``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "exec":
        code, output = run_exec(
            args.utterance,
            dry_run=bool(args.dry_run),
            as_json=bool(args.as_json),
            macros_path=args.macros,
            config_path=args.config,
        )
        stream = sys.stderr if code == EXIT_ERROR else sys.stdout
        print(output, file=stream)
        return code

    if args.command == "run":
        import asyncio

        from opendive_daemon.runner import run_headless_loop, run_ws_server_loop

        if args.ws:
            return asyncio.run(
                run_ws_server_loop(
                    config_path=args.config,
                    macros_path=args.macros,
                    latency_log=args.latency_log,
                    dry_run=bool(args.dry_run),
                    no_audio=bool(args.no_audio),
                    port=args.port,
                    stdin_watchdog=not bool(args.no_stdin_watchdog),
                )
            )
        return run_headless_loop(
            config_path=args.config,
            macros_path=args.macros,
            latency_log=args.latency_log,
            dry_run=bool(args.dry_run),
            no_audio=bool(args.no_audio),
        )

    if args.command == "doctor":
        from opendive_daemon.doctor import run_doctor

        cfg = load_config(args.config) if args.config is not None else OpenDiveConfig()
        report = run_doctor(cfg)
        print(report.to_json() if args.as_json else report.format_text())
        return EXIT_OK if report.ok else EXIT_ERROR

    parser.print_help()
    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
