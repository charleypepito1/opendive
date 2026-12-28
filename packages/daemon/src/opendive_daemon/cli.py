"""OpenDive CLI entrypoint (`exec`, `run`, `doctor`, `calibrate-clap`, `calibrate-router`)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from opendive_daemon.executor import (
    EXIT_ERROR,
    EXIT_ESCALATE_SYSTEM1,
    EXIT_OK,
    execute_plan,
    run_exec,
)
from opendive_protocol.config import OpenDiveConfig, load_config


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``opendive`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="opendive",
        description="OpenDive desktop voice, gesture, and text agent CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    exec_p = subparsers.add_parser(
        "exec", help="Execute a single command via the offline Tier-0 / Tier-1.5 fast-path."
    )
    exec_p.add_argument("utterance", help="Spoken or typed command to execute.")
    exec_p.add_argument("--dry-run", action="store_true", help="Validate plan without OS mutation.")
    exec_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    exec_p.add_argument("--macros", type=Path, default=None, help="Path to macros.toml.")
    exec_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")

    run_p = subparsers.add_parser(
        "run", help="Run the OpenDive daemon (headless audio or authenticated loopback WS sidecar)."
    )
    run_p.add_argument("--headless", action="store_true", help="Run without Tauri overlay.")
    run_p.add_argument("--ws", action="store_true", help="Run loopback WS server for Tauri sidecar.")
    run_p.add_argument("--port", type=int, default=None, help="Loopback WS port (0 = ephemeral).")
    run_p.add_argument("--no-stdin-watchdog", action="store_true", help="Disable stdin-EOF watchdog.")
    run_p.add_argument("--dry-run", action="store_true", help="Do not mutate host OS.")
    run_p.add_argument(
        "--mode",
        choices=("dry_run", "background", "drive", "guide"),
        default=None,
        help="Execution trust mode (dry_run|background|drive|guide).",
    )
    run_p.add_argument("--scope-app", default=None, help="Single-App Private Mode allow-list.")
    run_p.add_argument("--no-audio", action="store_true", help="Skip opening mic duplex stream.")
    run_p.add_argument("--latency-log", type=Path, default=None, help="JSONL latency log path.")
    run_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    run_p.add_argument("--macros", type=Path, default=None, help="Path to macros.toml.")

    doc_p = subparsers.add_parser(
        "doctor", help="Audit host RAM, profile, macOS TCC, audio, models cache, and MCP readiness."
    )
    doc_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    doc_p.add_argument("--ping", action="store_true", help="Probe local Ollama/LM Studio and 1x1 PNG vision support.")
    doc_p.add_argument("--fix", action="store_true", help="Auto-install hardware-matched local whisper.cpp STT model and report remaining setup steps.")
    doc_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")

    mcp_p = subparsers.add_parser(
        "mcp", help="Run OpenDive as a safety-gated MCP server for Claude Code, Codex, Cursor, and Antigravity."
    )
    mcp_p.add_argument("--http", action="store_true", help="Serve loopback 127.0.0.1 Bearer-authenticated HTTP instead of stdio.")
    mcp_p.add_argument("--port", type=int, default=0, help="Loopback HTTP port (0 = ephemeral).")
    mcp_p.add_argument("--gui-attached", action="store_true", help="Mark GUI overlay attached (detached stays dry-run).")
    mcp_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")

    notes_p = subparsers.add_parser("notes", help="Manage per-app Tier-2 planner hints (~/.config/opendive/app-notes.json).")
    notes_sub = notes_p.add_subparsers(dest="notes_cmd", required=True)
    notes_add = notes_sub.add_parser("add", help="Add a planner hint for an app.")
    notes_add.add_argument("app", help="Application name (e.g. Slack, Excel, Chrome).")
    notes_add.add_argument("note", help="Short hint injected into Tier-2 planning.")
    notes_sub.add_parser("list", help="List all per-app notes.")
    notes_rm = notes_sub.add_parser("remove", help="Remove notes for an app.")
    notes_rm.add_argument("app", help="Application name.")
    notes_rm.add_argument("--index", type=int, default=None, help="Optional 0-based note index.")

    replay_p = subparsers.add_parser("replay", help="Inspect a Six-Clocks JSONL trace file.")
    replay_p.add_argument("trace", type=Path, help="Path to JSONL trace log.")

    bench_p = subparsers.add_parser("bench", help="Run live Snappy v2 micro-benchmarks or summarize a JSONL trace.")
    bench_p.add_argument("trace", type=Path, nargs="?", default=None, help="Optional JSONL trace log to summarize.")
    bench_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    bench_p.add_argument("--iterations", type=int, default=20, help="Benchmark iterations.")
    bench_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON benchmark summary.")

    reh_p = subparsers.add_parser(
        "rehearsal", help="Run offline zero-download app-owned first-run rehearsal (Observe -> Verify)."
    )
    reh_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON rehearsal report.")
    reh_p.add_argument("commands", nargs="*", help="Optional rehearsal commands to run against the fixture.")

    clap_p = subparsers.add_parser(
        "calibrate-clap", help="Record room/keyboard/claps and tune [clap] thresholds."
    )
    clap_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    clap_p.add_argument("--apply", action="store_true", help="Write tuned [clap] into config.toml.")
    clap_p.add_argument("--dry-run", action="store_true", help="Print tuned thresholds only.")
    clap_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    clap_p.add_argument("--self-test", action="store_true", help="Run offline synthetic calibration.")
    clap_p.add_argument("--yamnet-model", type=Path, default=None, help="Path to yamnet ONNX.")

    rtr_p = subparsers.add_parser(
        "calibrate-router", help="Sweep per-model System-1 (directed, choice, margin) thresholds."
    )
    rtr_p.add_argument("--model", default="kev-4b-q4_k_m", help="Target System-1 model key.")
    rtr_p.add_argument("--cases", type=Path, default=None, help="Path to routing cases JSON.")
    rtr_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    rtr_p.add_argument("--apply", action="store_true", help="Write thresholds into config.toml.")
    rtr_p.add_argument("--dry-run", action="store_true", help="Print tuned thresholds only.")
    rtr_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    mode = rtr_p.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", default=True, help="Use offline fixtures.")
    mode.add_argument("--live", action="store_true", help="Query live SystemOneClient endpoints.")

    setup_p = subparsers.add_parser(
        "setup", help="Scan host PC hardware/models and run one-click guided setup installation."
    )
    setup_p.add_argument("--scan", action="store_true", help="Scan PC hardware, mics, and models (JSON).")
    setup_p.add_argument("--needs-setup", action="store_true", help="Print JSON needs_setup flag.")
    setup_p.add_argument("--test-mic", action="store_true", help="Record 3s from mic, measure level, and play back.")
    setup_p.add_argument("--duration", type=float, default=3.0, help="Mic test duration in seconds.")
    setup_p.add_argument("--install", action="store_true", help="Download models and write config (NDJSON).")
    setup_p.add_argument("--profile", default="free_hybrid", help="Profile to install.")
    setup_p.add_argument("--moonshine", default="small", help="Moonshine variant (small|tiny).")
    setup_p.add_argument("--voice-engine", default="whisper_server", help="Voice STT engine (whisper_server|moonshine|hybrid).")
    setup_p.add_argument("--include-moonshine", action="store_true", help="Also install optional Moonshine live captions.")
    setup_p.add_argument("--input-device", default=None, help="Preferred microphone name.")
    setup_p.add_argument("--allow-bluetooth-hfp", action="store_true", help="Allow Bluetooth HFP mic.")
    setup_p.add_argument("--provider-mode", default=None, help="Router provider mode.")
    setup_p.add_argument("--frontier-cap", type=float, default=0.0, help="Monthly Tier-3B frontier cap USD.")
    setup_p.add_argument("--install-ocu", action="store_true", help="Also install ocu via npm.")
    setup_p.add_argument("--visual-redactor", action="store_true", help="Enable BYO local ONNX visual privacy redactor.")
    setup_p.add_argument("--relax-blindfold", action="store_true", help="Relax Blindfold when local redactor weights are ready.")
    setup_p.add_argument("--visual-redactor-dir", default=None, help="Directory holding BYO ONNX visual redactor weights.")
    setup_p.add_argument("--secrets-stdin", action="store_true", help="Read optional JSON secrets from stdin.")
    setup_p.add_argument("--config", type=Path, default=None, help="Override config.toml output path.")
    setup_p.add_argument("--cache-dir", type=Path, default=None, help="Override model cache directory.")

    from opendive_daemon.scheduler import register_schedules_subparser
    from opendive_daemon.skills_cli import register_skills_subparser
    from opendive_daemon.workflow_bundles import register_workflows_subparser
    from opendive_daemon.writing_style import register_style_subparser

    for reg in (register_skills_subparser, register_workflows_subparser, register_style_subparser, register_schedules_subparser):
        reg(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint registered as ``opendive``."""
    from opendive_daemon.user_config import load_user_env_file

    load_user_env_file()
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
        print(output, file=sys.stderr if code == EXIT_ERROR else sys.stdout)
        return code

    if args.command == "run":
        from opendive_daemon.runner import run_headless_loop, run_ws_server_loop
        from opendive_protocol.events import ExecutionMode

        exec_mode = ExecutionMode(args.mode) if args.mode else None
        if args.ws:
            return asyncio.run(
                run_ws_server_loop(
                    config_path=args.config,
                    macros_path=args.macros,
                    latency_log=args.latency_log,
                    dry_run=bool(args.dry_run),
                    no_audio=bool(args.no_audio),
                    execution_mode=exec_mode,
                    scoped_app=args.scope_app,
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
            execution_mode=exec_mode,
            scoped_app=args.scope_app,
        )

    if args.command == "doctor":
        import json as _json

        from opendive_daemon.doctor import (
            build_doctor_dashboard,
            format_doctor_dashboard,
            run_doctor,
        )
        from opendive_daemon.doctor_ping import run_doctor_ping_sync
        from opendive_daemon.user_config import resolve_default_config_path

        if args.fix:
            from opendive_daemon.whisper_installer import install_whisper_local

            fix_res = install_whisper_local(log=print)
            if not fix_res.get("ok"):
                print(f"Whisper install error: {fix_res.get('error')}", file=sys.stderr)
                return EXIT_ERROR

        cfg_path = resolve_default_config_path(args.config)
        cfg = load_config(cfg_path) if cfg_path is not None else OpenDiveConfig()
        report = run_doctor(cfg)
        if args.ping or args.fix:
            ping_data = run_doctor_ping_sync()
            if args.as_json:
                merged = _json.loads(report.to_json())
                merged["dashboard"] = build_doctor_dashboard(cfg, report)
                merged["ping"] = ping_data
                print(_json.dumps(merged, indent=2))
            else:
                print(format_doctor_dashboard(cfg, report))
                print()
                print(report.format_text())
                print("\nLive Runtime & Vision Ping:")
                print(_json.dumps(ping_data, indent=2))
        else:
            if args.as_json:
                merged = _json.loads(report.to_json())
                merged["dashboard"] = build_doctor_dashboard(cfg, report)
                print(_json.dumps(merged, indent=2))
            else:
                print(format_doctor_dashboard(cfg, report))
                print()
                print(report.format_text())
        return EXIT_OK if report.ok else EXIT_ERROR

    if args.command == "mcp":
        import json as _json

        from opendive_daemon.agent_loop import LiveAgentLoop
        from opendive_daemon.headless import HeadlessDaemon
        from opendive_daemon.mcp_server import OpenDiveMcpServer, run_mcp_http, serve_mcp_stdio
        from opendive_daemon.user_config import (
            build_live_systemone_client,
            is_trusted_config_path,
            load_config_safe,
            resolve_default_config_path,
        )

        cfg_path = resolve_default_config_path(args.config)
        cfg = load_config_safe(cfg_path, trusted=is_trusted_config_path(cfg_path)) if cfg_path is not None else OpenDiveConfig()
        agent = LiveAgentLoop(config=cfg)
        daemon = HeadlessDaemon(
            config=cfg,
            systemone_client=build_live_systemone_client(cfg),
            dry_run=not bool(args.gui_attached),
            agent_loop=agent,
        )
        srv = OpenDiveMcpServer(daemon=daemon, gui_attached=bool(args.gui_attached))
        if args.http:
            httpd, url, token = run_mcp_http(srv, port=int(args.port))
            print(_json.dumps({"mcp_url": url, "bearer_token": token, "gui_attached": srv.gui_attached}), flush=True)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                httpd.server_close()
            return EXIT_OK
        return asyncio.run(serve_mcp_stdio(srv))

    if args.command == "notes":
        import json as _json

        from opendive_daemon.app_notes import AppNotesStore

        store = AppNotesStore()
        if args.notes_cmd == "add":
            items = store.add(str(args.app), str(args.note))
            print(_json.dumps({str(args.app).lower(): items}, indent=2))
            return EXIT_OK
        if args.notes_cmd == "list":
            print(_json.dumps(store.list_all(), indent=2))
            return EXIT_OK
        ok = store.remove(str(args.app), index=args.index)
        return EXIT_OK if ok else EXIT_ERROR

    if args.command == "replay":
        from opendive_daemon.telemetry import load_jsonl_records

        recs = load_jsonl_records(args.trace)
        for rec in recs:
            print(f"[{rec.get('stage')}] tier={rec.get('tier')} total={rec.get('total_ms')}ms utt={rec.get('utterance')!r}")
        return EXIT_OK

    if args.command == "bench":
        import json as _json

        if args.trace is not None:
            from opendive_daemon.telemetry import load_jsonl_records, summarize_six_clocks

            summary = summarize_six_clocks(load_jsonl_records(args.trace))
            print(_json.dumps(summary, indent=2))
            return EXIT_OK
        from opendive_daemon.bench import (
            dump_benchmark_json,
            format_benchmark_report,
            run_benchmark,
        )
        from opendive_daemon.user_config import resolve_default_config_path

        cfg_path = resolve_default_config_path(args.config)
        cfg = load_config(cfg_path) if cfg_path is not None else OpenDiveConfig()
        report = run_benchmark(cfg, iterations=int(args.iterations))
        print(dump_benchmark_json(report) if args.as_json else format_benchmark_report(report))
        return EXIT_OK

    if args.command == "rehearsal":
        from opendive_daemon.rehearsal import run_offline_rehearsal

        report = run_offline_rehearsal(commands=args.commands or None)
        print(report.to_json() if args.as_json else report.format_text())
        return EXIT_OK if report.ok else EXIT_ERROR

    if args.command == "calibrate-clap":
        from opendive_daemon.calibrate_clap import run_calibrate_clap

        report = run_calibrate_clap(
            config_path=args.config,
            apply=bool(args.apply),
            dry_run=bool(args.dry_run),
            as_json=bool(args.as_json),
            self_test=bool(args.self_test),
            yamnet_model_path=args.yamnet_model,
            output_fn=print,
        )
        return EXIT_OK if report.false_positives == 0 and report.true_positives == report.total_claps else EXIT_ERROR

    if args.command == "calibrate-router":
        from opendive_daemon.calibrate_router import TARGET_OOS_REJECTION, run_calibrate_router

        report = run_calibrate_router(
            model=str(args.model),
            cases_path=args.cases,
            config_path=args.config,
            apply=bool(args.apply),
            dry_run=bool(args.dry_run),
            as_json=bool(args.as_json),
            offline=not bool(args.live),
            output_fn=print,
        )
        return EXIT_OK if report.oos_rejection_rate >= TARGET_OOS_REJECTION else EXIT_ERROR

    if args.command == "setup":
        import json as _json

        from opendive_daemon.setup_wizard import run_mic_test, run_setup_install, scan_pc

        if args.test_mic:
            res = run_mic_test(input_device=args.input_device, duration_s=float(args.duration))
            print(_json.dumps(res), flush=True)
            return EXIT_OK if res.get("ok") else EXIT_ERROR

        if args.install:
            secrets: dict[str, str] | None = None
            if args.secrets_stdin:
                raw_stdin = sys.stdin.read().strip()
                if raw_stdin:
                    parsed = _json.loads(raw_stdin)
                    if isinstance(parsed, dict):
                        secrets = {str(k): str(v) for k, v in parsed.items()}
            try:
                run_setup_install(
                    profile=str(args.profile),
                    moonshine=str(args.moonshine),
                    voice_engine=str(args.voice_engine),
                    include_moonshine=bool(args.include_moonshine),
                    input_device=args.input_device,
                    allow_bluetooth_hfp=bool(args.allow_bluetooth_hfp),
                    provider_mode=args.provider_mode,
                    frontier_cap_usd=float(args.frontier_cap),
                    install_ocu=bool(args.install_ocu),
                    visual_redactor_enabled=bool(args.visual_redactor),
                    relax_blindfold_with_visual_redactor=bool(args.relax_blindfold),
                    visual_redactor_model_dir=args.visual_redactor_dir,
                    config_path=args.config,
                    cache_dir=args.cache_dir,
                    secrets=secrets,
                )
                return EXIT_OK
            except Exception as exc:
                from opendive_router.structured_router import scrub_secrets

                print(_json.dumps({"type": "error", "message": scrub_secrets(str(exc))}), flush=True)
                return EXIT_ERROR

        report = scan_pc(config_path=args.config, cache_dir=args.cache_dir)
        if args.needs_setup:
            print(_json.dumps({"needs_setup": report["needs_setup"], "audio_models_ready": report["audio_models_ready"]}))
        else:
            print(_json.dumps(report, indent=2))
        return EXIT_OK

    if args.command == "skills":
        from opendive_daemon.skills_cli import run_skills_cli
        return run_skills_cli(args)
    if args.command == "workflows":
        from opendive_daemon.workflow_bundles import run_workflows_cli
        return run_workflows_cli(args)
    if args.command == "style":
        from opendive_daemon.writing_style import run_style_cli
        return run_style_cli(args)
    if args.command == "schedules":
        from opendive_daemon.scheduler import run_schedules_cli
        return run_schedules_cli(args)

    parser.print_help()
    return EXIT_ERROR


__all__ = [
    "EXIT_ERROR",
    "EXIT_ESCALATE_SYSTEM1",
    "EXIT_OK",
    "build_parser",
    "execute_plan",
    "main",
    "run_exec",
]

if __name__ == "__main__":
    raise SystemExit(main())
