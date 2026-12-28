# Changelog

All notable changes to OpenDive are documented in this file.

## [1.1.2] - 2026-12-28

### Highlights
- **Zero-LLM Intra-Task Local Visual Target Tracking:** Added `packages/daemon/src/opendive_daemon/local_visual_tracker.py` (pure-NumPy FFT ZNCC + Sobel double-angle full-window matcher, ~25 ms median on 2560x1600 Retina) wired directly into `VisualActionExecutor` so repeat target clicks (e.g. Aim Trainer or repeated icons/badges) run locally after the first vision call with 0 extra LLM calls.
- **Cross-Platform `$0`-Idle Screen Watcher:** Added `packages/daemon/src/opendive_daemon/screen_watcher.py` (*"let me know when this download/build finishes"*) using local RAM pixel-diff + OS-native OCR with 0 LLM calls while waiting, strict per-tick Blindfold enforcement, and automatic notify-only downgrade for destructive follow-ups.
- **Talk-Back Voice Mode & Safe Mid-Speech Speculative Execution:** Wired Apache-2.0 Kokoro-82M `int8` ONNX + WebRTC AEC3 into an opt-in HUD `Voice: Off/On` toggle (`talkback.py`) with instant barge-in/Blindfold cutoff, plus `speculative_speech.py` to pre-launch verified GREEN `open_app` prefixes mid-sentence after 2 stable partials (`>= 220 ms`).
- **OpenRouter Zero-Retention Fast Lane & Onboarding v2:** Added `openrouter_routing.py` (`data_collection: deny`, `zdr: true`, Fireworks ordering for DeepSeek V4.1 Flash / Haiku 4.5) alongside 1-click 3-role presets for Gemini Helium, Claude Code CLI, ChatGPT/Codex, and 100% Local Offline, plus per-task HUD receipts (`model_calls` + latency) and a click-through top-center Co-Work pill.
- **Spotlight Circle-to-Ask (`Ctrl+Shift+D`) & Self-Excluding Capture:** Upgraded Circle-to-Ask with spotlight cutout, corner resize, auto-listen voice, and ScreenCaptureKit self-exclusion on macOS so OpenDive sees through its own HUD without hiding it from recordings.
- **Verified In-App Auto-Updater, Local Cron Schedules & Sandboxed Mini Apps:** Added pure-Rust FIPS 180-4 SHA-256 `latest.json` update verification (`updater.rs` + Tray `Check for Updates...`), atomic `0600` local schedules (`scheduler.py` + `opendive schedules` CLI, unattended RED hard-blocked), and 6 instant `$0` CSP-locked zero-network/zero-IPC mini apps (`mini_apps.py` + `mini_app.rs`).
- **Security & Modularity Sweep:** Hardened Blindfold/RED/concurrency invariants, SPDX GPL/LGPL license checks, installer atomicity, and refactored the entire codebase to 0 file-size warnings across all 404 files (`1,703` pytest + `40` cargo test green).

## [1.1.1] - 2026-12-26

### Highlights
- **Streaming SSE Action Execution (`32.5%` faster TTFA):** Added incremental SSE JSON step parsing (`packages/mcp_agents/src/opendive_mcp/streaming_actions.py`) and pipelined early execution (`packages/daemon/src/opendive_daemon/visual_stream_turn.py`) so Step 1 fires the millisecond its JSON closes while Steps 2 to 4 stream live (`2,193 ms` vs `3,247 ms` avg on a live 4-step Gemini Helium task, saving `1,054 ms` on a base 2020 Mac M1 8 GB with 0 GPUs). Immediate SSE cancellation triggers on RED gates, Blindfold, abort, or drift.
- **Learn-Once `$0` Deterministic Workflow Replay (`0.39 ms` dispatch):** Added `packages/daemon/src/opendive_daemon/workflow_compiler.py` to record verified non-destructive multi-step desktop and browser runs, parameterize slots automatically, replay Run #2+ at Tier 0 with `0` LLM calls (`$0`), and self-heal via live Vision fallback with 2-strike auto-quarantine.
- **Split-Screen Co-Work & Voice Triggers:** Added `session_triggers.py` watch rules, 50/50 non-overlapping region cropping, zone-scoped physical override guards, non-focus-stealing browser bridge updates, draft-only email mode (`submit=false`, RED gate preserved), and spoiler-free visual Q&A (`"clue"` trigger).
- **CI Typecheck Speedup & Real-Product Website Refresh:** Extracted `visual_batch_runner.py` to cut Pyright CI from 30+ min timeouts down to `~22s`, and refreshed the website and README with real desktop UI screenshots and measured M1 8 GB benchmarks.

## [1.1.0] - 2026-12-26

### Highlights
- **Cross-Platform Standalone Installers & Website:** Added automated GitHub Actions release packaging (`.dmg`, `.app.tar.gz`, `-setup.exe`, `.zip`, `.deb`, `.tar.gz`, `OpenDive-browser-extension.zip`, and `SHA256SUMS.txt`), one-line verified install scripts (`scripts/install.sh` / `scripts/install.ps1`), and the redesigned OpenDive GitHub Pages website.

## [1.0.0-rc.1] - 2026-12-25

First public release candidate of OpenDive.

### Highlights
- **Direct OS & Browser First Architecture:** Native macOS AX / Windows UIA / Linux AT-SPI2 adapters, authenticated loopback OpenDive Turbo Chrome MV3 Browser Bridge (`apps/browser-extension` v0.3.0), `< 5 ms` offline Tier-0/1.5 app & macro fast-path, and on-demand RAM-only vision grounding with a light/dark-invariant local icon cache.
- **Tiny Local Router + Training Kit:** Optional permissive Apache-2.0 local GGUF router runtime (`opendive-qwen3-0.6b`, `Ministral-3-3B`, `Kev-4B`) with pre-grammar confidence gating and a reproducible Colab fine-tuning kit under `scripts/tiny_router/`.
- **NOCA-Style Multi-Step Execution:** Planner + Executor + Verifier loop with carried-over work budgets across RED approvals, loop/stall detection, safe read-only CLI inspection, and post-approval automatic target-app refocus on macOS, Windows, and Linux.
- **Companion Orb & Precision Rail UI:** Two-window Tauri v2 shell (`tauri-nspanel` v2.1 on macOS) with Bone Plate obsidian/amber theme, Floating Star-Blob listening HUD, crisp Precision Rail RED permission cards with inline editing, and Setup & Doctor workbench.
- **Per-User Writing Voice & Anti-Slop Engine:** Paste up to 15 of your own recent messages or emails in Setup to learn your personal tone, length, capitalization, and language mix locally (`~/.config/opendive/writing_style.toml`, `0600`), paired with built-in anti-slop and em-dash guardrails.
- **Security & Hygiene Hardening:**
  - Deterministic RED approvals across voice, tiny router, MCP, and browser extension `ref` actions.
  - Sensitive-App Blindfold + Incognito metadata scrubbing inside the MV3 browser extension.
  - Hardened `safe_cli` argument filtering, SHA-256 verification on Whisper model downloads, `0600` atomic config/secret writes, and `1,600+` passing Python & Rust unit tests.
