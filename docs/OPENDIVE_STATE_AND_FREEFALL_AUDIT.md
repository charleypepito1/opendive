# OpenDive — Complete State Audit & Freefall Comparison

**Purpose:** Ground-truth snapshot of everything OpenDive is and already implements today (verified against the codebase at `main`), alongside a factual comparison against [`walidboulanouar/freefall`](https://github.com/walidboulanouar/freefall) to guide roadmap planning.

---

## 1. What OpenDive Is

OpenDive is an **Apache-2.0, cross-platform (Windows 10/11, macOS 14–26+, Linux)** desktop voice, gesture, and text computer-use agent inspired by OpenAI Skydive.

Its core architectural bet is **event-driven lazy escalation instead of continuous cloud video/audio streaming**:
- Always-on audio perception (mic + AEC3 + double-clap + VAD + turn detection + streaming STT + TTS) runs **100% locally on CPU** within a `<= 750 MiB` RAM budget (`~597 MiB` steady RSS), with **zero `torch`, zero `transformers`, zero `scipy`, and zero GPL dependencies**.
- Commands only escalate as high as they need to go:
  1. **Tier 0 / 1.5 (`< 5 ms`, `$0`, offline):** Exact OS controls, app launching (`rapidfuzz`), web search templates, user macros, dictation.
  2. **Tier 1 (`400–800 ms`, System-1 router):** Fast intent/risk classification via `/v1/systemone` (`clef-flash`, `jev-1.14`, or local `Kev-4B`).
  3. **Tier 2 (`1.5–3.0 s/step`, Accessibility/DOM MCP):** Structured desktop/browser control via supervised `ocu mcp` (Windows UIA / macOS AX / Linux AT-SPI2) and `@playwright/mcp --no-webmcp`, pruned to `<= 1,500` tokens.
  4. **Tier 3A / 3B (`2.0–4.0 s/step`, Vision only on demand):** RAM-only active-window `1024×1024` square-letterboxed screenshot grounding (`<= 2 px` round-trip accuracy) + optional strictly budget-capped 2-strike frontier burst (default `$0.00/mo`).

---

## 2. Everything OpenDive ALREADY Has (Verified in Code)

To avoid confusion during planning, this inventory strictly separates **what runs live end-to-end today** from **what is built and unit-tested in packages but not yet hooked into the live daemon loop**.

### A. Wired End-to-End & Running Live Today

| Area | Implemented Components & Files | Key Capabilities |
|---|---|---|
| **Local Audio Engine** | `packages/audio_engine/src/opendive_audio/` (`duplex_stream.py`, `aec_bridge.py`, `clap_detector.py`, `speech_branch.py`, `smart_turn.py`, `moonshine_stt.py`, `feedback.py`) | 16 kHz mono full-duplex `sounddevice` stream; Bluetooth HFP guard (with user opt-in); macOS 26 CoreAudio zero-buffer & sample-rate watchdog; split `pywebrtc-audio` AEC3 pre-fork (NS+AGC2 in speech branch only); 3-stage DSP + 1D `[15600]` YAMNet double-clap FSM (`< 350 ms`, 2-phase recovery); Silero VAD v6.3 `[1, 576]`; standalone pure-NumPy Smart Turn v3.2 int8 ONNX; `moonshine-voice` `.ort` streaming STT (`SMALL_STREAMING` / `TINY_STREAMING`, dynamic `set_keyterms` with `keyterm_boost=2.0`); resident earcons + lazy zero-GPL Kokoro-82M `int8` ONNX TTS (`enable_cpu_mem_arena=False`). |
| **Tier 0 / 1.5 Fast-Path** | `packages/router_safety/src/opendive_router/` (`tier0_fastpath.py`, `parametric_fastpath.py`) | `< 5 ms` offline execution for media (`play/pause/next/prev`), volume (`mute/unmute/up/down/set N%`), cancel (`stop/cancel/abort`), `dictate <text>`, `open/launch/focus <app>` (`rapidfuzz >= 88`), `search <site> for <query>`, and custom TOML macros. Automatically escalates compound or destructive utterances. |
| **Cross-Platform OS Adapters** | `packages/os_adapters/src/opendive_os/` (`windows.py`, `macos.py`, `linux.py`, `app_index.py`) | Native Windows (Win32/UIA/`pycaw`/UIPI elevation guard), macOS (CoreServices/AppleScript/Quartz), Linux (Wayland-first + X11 cascade), and installed-app indexer for voice keyterms + app launching. |
| **System-1 Router & Safety Gate** | `packages/router_safety/src/opendive_router/` (`systemone_client.py`, `safety_gate.py`, `state_machine.py`) | Multi-provider `/v1/systemone` client (**Cloudflare `clef-flash`**, **TypeSafe `jev-1.14`**, **OpenRouter**, **local `llama-server` `Kev-4B`**) with per-model calibrated confidence+margin thresholds; deterministic code-owned **Green / Yellow (2s veto) / Red (hard confirmation)** policy; **Sensitive-App Blindfold** (1Password, Bitwarden, KeePass, Incognito/InPrivate, banking domains); 6-state Daemon FSM (`IDLE`, `ARMED`, `ROUTING`, `EXECUTING`, `AWAITING_CONFIRM`, `DICTATING`). |
| **Desktop Overlay Shell (Tauri v2)** | `apps/overlay-tauri/src-tauri/src/` (`lib.rs`, `panel_macos.rs`, `sidecar.rs`, `tray.rs`, `setup.rs`) + `apps/overlay-tauri/ui/` | Two transparent borderless windows: always click-through `overlay-canvas` (SVG target rings/boxes/pulses/arrows) + top-center dark monochrome 0px `hud-pill` (live 33 Hz voice oscilloscope waveform, transcript, `Ctrl+D`/`Cmd+D` inline command bar, Yellow veto countdown, Red approve/cancel modal, Q&A answer card, blindfold notice). macOS Fullscreen Spaces `NonactivatingPanel` (`tauri-nspanel` v2.1). Global `Ctrl+Space` hotkey, system tray menu, Windows `CREATE_NO_WINDOW` hidden sidecar, Windows Job Object + stdin-EOF `< 500 ms` zero-orphan teardown. |
| **Guided PC-Scanner Setup UI** | `apps/overlay-tauri/ui/setup.{html,css,js}`, `src-tauri/src/setup.rs`, `packages/daemon/src/opendive_daemon/` (`setup_wizard.py`, `hardware_probe.py`, `user_config.py`, `model_catalog.py`) | Auto-opens on first run (and via Tray → **Setup & Models…**). Scans OS, CPU, RAM, GPU/VRAM, storage drives (`C:\`, `R:\`, etc.), microphones, and model cache. One-click drive picker & custom download folder (`OPENDIVE_CACHE_DIR` persisted in `~/.config/opendive/.env`). **3-second Mic Test & Playback** ("hear yourself" + live dB meter/verdict). Plain-English AI router cards, optional Frontier Vision monthly cap (`$0/$2/$5/$10`), SHA-256 + ONNX-contract-verified streaming downloads, live sidecar reload on finish. |
| **CLI, Diagnostics & Calibration** | `packages/daemon/src/opendive_daemon/` (`cli.py`, `doctor.py`, `calibrate_clap.py`, `calibrate_router.py`, `ws_server.py`, `telemetry.py`) | `opendive exec`, `run` (`--headless` / `--ws`), `doctor`, `setup` (`--scan` / `--test-mic` / `--install`), `calibrate-clap`, `calibrate-router`. Authenticated loopback-only `ws://127.0.0.1:<port>/events` (`WsEnvelope v1.0`, strict JSON Schema). |

### B. Built & Unit-Tested in Packages, NOT Yet Wired Into the Live Daemon Loop

> **Important engineering truth:** Every module below already exists and passes unit tests in `packages/mcp_agents/` (285/285 tests green), **but** `HeadlessDaemon` in `packages/daemon/src/opendive_daemon/headless.py` currently stops at `status="escalated"` instead of invoking them live!

| Module | File | What Already Works in Isolation | What's Missing for Live Execution |
|---|---|---|---|
| **Tier-2 Planner LLM** | `packages/mcp_agents/src/opendive_mcp/planner_llm.py` | OpenAI-compatible `/v1/chat/completions` failover chain (`local llama-server :8080`, `groq_free` with 8K TPM guard, `openrouter_free`, paid no-training `gemini-flash-lite`, `deepseek`), strict Pydantic `PlannerStep`, `<untrusted_ui_state>` prompt-injection wrapper, unpaid-training block. | Needs live orchestration loop in `HeadlessDaemon`/`runner.py` calling `PlannerLlmClient` on escalated tasks. |
| **Desktop & Browser MCP Clients** | `packages/mcp_agents/src/opendive_mcp/` (`supervisor.py`, `watchdog.py`, `ocu_client.py`, `playwright_client.py`, `ax_pruner.py`) | Hardened persistent stdio JSON-RPC 2.0 supervisor with Windows Job Objects + POSIX process groups, `ocu mcp` (pointer fallbacks disabled, visual cursor off), `@playwright/mcp --no-webmcp` (`browser_run_code_unsafe` unconditionally denied), AX tree pruner (`<= 1,500` tok / `<= 250` nodes). | Needs live step execution loop (`observe AX/DOM -> plan -> emit OverlayHighlightEvent -> safety gate -> act -> loop`) wired into `HeadlessDaemon`. |
| **Tier-3A / 3B Vision Grounding** | `packages/mcp_agents/src/opendive_mcp/vision_tier3.py` | RAM-only window capture (`ScreenCaptureKit` / `mss`), `1024×1024` square letterbox + invertible coordinate un-mapping (`<= 2 px`), `2×2` small-target zoom refinement, `FrontierBurstBudget` (2-strike trigger, 3-shot window, monthly USD ledger). | Needs live trigger from Tier-2 when planner emits `vision_fallback`, plus live VLM HTTP call wiring. |
| **Screen-Aware Q&A & Mid-Task Steering** | `packages/mcp_agents/src/opendive_mcp/qa_steer.py` | Blindfold-first, AX/DOM-first, single RAM crop fallback Q&A emitting `QaAnswerEvent` + mid-task spoken steer context preservation. | Needs live routing hook in `HeadlessDaemon` when `intent == "screen_qa"` or user speaks while `EXECUTING`. |
| **Hardware Kill Switches (`mouse_guard`)** | `packages/mcp_agents/src/opendive_mcp/mouse_guard.py` | Windows `WH_MOUSE_LL` (`LLMHF_INJECTED`) + `WH_KEYBOARD_LL` and macOS `CGEventTap` for `> 40 px` physical mouse override and passive `2×Esc` abort. | Needs to be started inside `runner.py` during live `EXECUTING` / `AWAITING_CONFIRM` states to trigger `daemon.on_abort(...)`. |

---

## 3. Side-by-Side: OpenDive vs Freefall (`walidboulanouar/freefall`)

| Dimension | OpenDive (Today) | Freefall (`walidboulanouar/freefall`) |
|---|---|---|
| **Platforms** | **Windows 10/11, macOS 14–26+, Linux** (Tauri v2 + Python) | macOS 14+ only (Swift 6 + Python) |
| **License** | Apache-2.0 (strict permissive audit enforced in CI) | MIT |
| **Always-On Local Audio** | Split WebRTC AEC3, **double-clap** (YAMNet), Silero VAD, Smart Turn v3.2, Moonshine `.ort`, Kokoro-82M TTS, offline `< 5 ms` Tier-0 | Menu-bar mic capture → LLM multimodal loop (no double-clap or Tier-0 offline fast-path) |
| **Mainstream BYOM Support** | Cloudflare `clef-flash`, TypeSafe `jev-1.14`, OpenRouter, Groq, Gemini paid, DeepSeek, `llama-server` (`ollama` probed in `doctor` only) | **OpenAI, Anthropic Claude, Google Gemini, OpenRouter, Ollama, LM Studio, vLLM** out of the box |
| **Live Multi-Step Screen Agent** | Built & unit-tested in `packages/mcp_agents/`, **not yet wired into `HeadlessDaemon` live loop** | **Wired end-to-end live** (screenshot/AX → plan → click/type/scroll) |
| **Background / Non-Stealing Mode** | Disables `ocu` global pointer fallbacks + uses Playwright/AX/UIA, not yet exposed as an explicit user mode | Explicit **Background Mode** acting inside target windows without moving the physical cursor |
| **Dry-Run UX** | CLI `--dry-run` flag only | **Default dry-run mode on first run** showing exact click targets on screen before user flips to Live |
| **Demo Mode (Zero Keys)** | Standalone `ui/mock_player.html` (8 states) | Built-in **Demo Mode** inside onboarding (zero keys, zero network) |
| **MCP Direction** | **MCP Client** (consumes `ocu mcp` + `@playwright/mcp`) | **MCP Server** (lets Claude Code, Codex, Cursor drive Freefall safely) |
| **Privacy Controls** | **Blocklist Blindfold** (auto-pauses on password managers, incognito, banking) + RAM-only screenshots | **Single-App Scope Allow-List** (lock capture/control to one chosen app) + OS Keychain secrets |
| **Safety & Kill Switches** | Green/Yellow (2s veto)/Red confirmation, blindfold, `mouse_guard` (built, needs runner hook), `2×Esc` | Code-enforced confirmation gate on destructive actions + `2×Esc` kill switch |
| **Onboarding / Installer** | **PC-Scanner GUI** (hardware/GPU/drive picker `R:\`, 3s mic playback test, SHA-256 model downloader) | Native onboarding requesting macOS permissions, Keychain key entry, Demo + Dry-Run walkthrough |

---

## 4. What Freefall Has That OpenDive Doesn't Yet (Ranked Opportunities)

### Tier 1 — Highest Impact (Core Product Completeness & Instant Adoption)
1. **Wire OpenDive's Existing Tier-2 / Tier-3 / Q&A / `mouse_guard` Live Loop**
   - *Why:* This is OpenDive's biggest gap right now. The pieces (`PlannerLlmClient`, `OcuClient`, `PlaywrightClient`, `VisionTier3`, `qa_steer`, `mouse_guard`) are already written and tested — wiring them into `headless.py` / `runner.py` (with `OverlayHighlightEvent` reticles emitted on every step!) unlocks the full Skydive/Freefall experience on Windows + macOS + Linux.
2. **Mainstream BYOM + Auto-Detect Ollama & LM Studio**
   - *Why:* Most developers already have **Ollama** (`127.0.0.1:11434`), **LM Studio** (`127.0.0.1:1234`), **OpenAI**, **Anthropic**, or **Gemini** keys.
   - *Where:* Add Ollama (auto-query `/api/tags` to list already-pulled models!), LM Studio (`/v1/models`), OpenAI (`OPENAI_API_KEY`), and Anthropic (`ANTHROPIC_API_KEY`) to `planner_llm.py`, `hardware_probe.py` (Setup scan), and `setup.js`. Also allow a lightweight JSON fallback on `/v1/chat/completions` when a user doesn't have a `/v1/systemone` endpoint so *any* BYOM model can act as the router too!

### Tier 2 — High-Trust UX & Developer Virality
3. **Interactive Dry-Run / Live Mode Toggle + Visual Click Preview**
   - *Why:* Letting new users test commands safely with `overlay-canvas` reticles showing *where* OpenDive would click before clicking anything dramatically lowers fear of desktop agents.
   - *Where:* Tray toggle (`Dry-Run Mode` / `Live Control`), HUD pill indicator badge when in Dry-Run, and default Dry-Run option in Setup.
4. **Expose OpenDive as an MCP Server (`opendive mcp`)**
   - *Why:* Lets **Claude Code, Cursor, Codex, and Antigravity** control Windows/macOS/Linux apps *through* OpenDive's safety gate, blindfold, `2×Esc` kill-switch, and visual reticles.
   - *Where:* New `packages/daemon/src/opendive_daemon/mcp_server.py` + `opendive mcp` CLI subcommand (stdio JSON-RPC 2.0, thin bridge over the same executor + safety gate).
5. **Single-App Scope Lock (Allow-List)**
   - *Why:* Complements OpenDive's sensitive-app **blocklist** with a 1-click **allow-list** ("only read & act inside this app window").
   - *Where:* `SafetyConfig.scoped_app: str | None`, enforced in `safety_gate.py` and `qa_steer.py`, selectable from tray/HUD.

### Tier 3 — Polish & Security Hardening
6. **1-Click "Try Guided Demo" Inside Setup**
   - *Why:* Gives instant gratification right after installing, with zero keys required, showing the live HUD + overlay reticle loop in action.
7. **Native OS Secret Storage (Windows Credential Manager / macOS Keychain)**
   - *Why:* Currently optional API keys go to `~/.config/opendive/.env` (`0600`). Moving to native OS credential storage (or optional `keyring`) matches Freefall's macOS Keychain UX across all platforms.
8. **Explicit "Background Mode" Indicator (Zero Cursor Theft)**
   - *Why:* OpenDive already avoids global pointer hijacking via UIA/AX/Playwright, but making "Background Mode (won't steal your mouse)" explicit in UI & docs turns an architectural strength into a headline user feature.

---

## 5. What OpenDive Already Does Better (Keep & Protect)

1. **First-class Windows + macOS + Linux support** (Freefall is macOS-only).
2. **True always-on local CPU perception** (split WebRTC AEC3, double-clap arm/abort, Smart Turn v3.2, Moonshine `.ort`, zero-GPL Kokoro TTS, `< 5 ms` offline Tier-0 fast-path).
3. **Hardware-aware PC Scanner & Guided Installer UI** (drive picker for `R:\`, GPU/RAM detection, 3s mic record-and-playback check, SHA-256 + ONNX contract verification).
4. **Strict privacy & cost guardrails baked into code** (blindfold blocklist, RAM-only screenshots, unpaid-training rejection, `$0.00/mo` default frontier cap, 8K TPM guard, `<= 1,500` tok AX pruning, zero-orphan process-tree teardown).

---

## 6. Things to Look Closely At When Researching Freefall

When you inspect `walidboulanouar/freefall`, these are the highest-signal implementation details worth checking:
1. **How their Background Mode works under the hood** (pure AX/CGEvent targeting a specific PID vs offscreen window/virtual display, and whether there's a Windows UIA / `PostMessage` equivalent).
2. **Their agent loop prompt & observation format** (screenshot resolution, SoM/grid overlays vs AX tree, retry/recovery logic, step latency).
3. **Their MCP server tool surface** (exact tool names, confirmation handshake when an external agent like Claude Code requests a destructive action).
4. **Their onboarding & Dry-Run flow** (how they transition a user from first launch → Demo → Dry-Run → Live in under 60 seconds).
5. **Their voice loop** (how they handle push-to-talk vs VAD vs barge-in, and whether they use local STT or cloud realtime audio).
