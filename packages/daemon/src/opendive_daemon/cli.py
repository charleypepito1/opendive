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
    run_p.add_argument("--no-audio", action="store_true", help="Skip opening mic duplex stream.")
    run_p.add_argument("--latency-log", type=Path, default=None, help="JSONL latency log path.")
    run_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")
    run_p.add_argument("--macros", type=Path, default=None, help="Path to macros.toml.")

    doc_p = subparsers.add_parser(
        "doctor", help="Audit host RAM, profile, macOS TCC, audio, models cache, and MCP readiness."
    )
    doc_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    doc_p.add_argument("--config", type=Path, default=None, help="Path to config.toml.")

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
    setup_p.add_argument("--input-device", default=None, help="Preferred microphone name.")
    setup_p.add_argument("--allow-bluetooth-hfp", action="store_true", help="Allow Bluetooth HFP mic.")
    setup_p.add_argument("--provider-mode", default=None, help="Router provider mode.")
    setup_p.add_argument("--frontier-cap", type=float, default=0.0, help="Monthly Tier-3B frontier cap USD.")
    setup_p.add_argument("--install-ocu", action="store_true", help="Also install ocu via npm.")
    setup_p.add_argument("--secrets-stdin", action="store_true", help="Read optional JSON secrets from stdin.")
    setup_p.add_argument("--config", type=Path, default=None, help="Override config.toml output path.")
    setup_p.add_argument("--cache-dir", type=Path, default=None, help="Override model cache directory.")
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
                    input_device=args.input_device,
                    allow_bluetooth_hfp=bool(args.allow_bluetooth_hfp),
                    provider_mode=args.provider_mode,
                    frontier_cap_usd=float(args.frontier_cap),
                    install_ocu=bool(args.install_ocu),
                    config_path=args.config,
                    cache_dir=args.cache_dir,
                    secrets=secrets,
                )
                return EXIT_OK
            except Exception as exc:
                print(_json.dumps({"type": "error", "message": str(exc)}), flush=True)
                return EXIT_ERROR

        report = scan_pc(config_path=args.config, cache_dir=args.cache_dir)
        if args.needs_setup:
            print(_json.dumps({"needs_setup": report["needs_setup"], "audio_models_ready": report["audio_models_ready"]}))
        else:
            print(_json.dumps(report, indent=2))
        return EXIT_OK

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
