# OpenDive - Master Execution Plan v1.1 (Multi-Agent Edition, Post-Audit)

**Repo:** `~/opendive` (standalone, Apache-2.0)  
**Target OS:** macOS (14–26+) & Windows (10/11) first-class; Linux (Wayland-first + X11) clean  
**Dev Host:** Apple M1, 8 GB RAM, macOS 26.4.1 (`uv` + Python 3.12, Node 26, `ollama 0.40.13`, `llama-server b12977` ready)  
**Companion Specs:** [SPEC.md](file:///Users/charley/.gemini-gemini-pro-2/antigravity-cli/brain/0380c68e-3516-4a5b-9923-4a5226adc09a/SPEC.md) · [SPIKE_PLAN.md](file:///Users/charley/.gemini-gemini-pro-2/antigravity-cli/brain/0380c68e-3516-4a5b-9923-4a5226adc09a/SPIKE_PLAN.md)

---

## 1. Agent Team Topology & Ownership Rules

| Role | Account / Model | Owns | Never Touches / Hard Rule |
|---|---|---|---|
| **Orchestrator (Lead)** | **Gemini Pro** | Phase gating, frozen contracts (`packages/shared_protocol/`), architecture & safety invariants, worker briefs, code review, merging worker slices, running `make check` & live hardware smoke tests | Never lets two workers edit the same files simultaneously; never starts Phase N+1 until Gate N is 100% green |
| **Core Engineering Workers** | **Gemini Ultra** (1–3 parallel slices per phase) | Heavy implementation: full-duplex audio + AEC3, YAMNet DSP/FSM, zero-torch Smart Turn v3 + Moonshine, OS adapters (macOS/Win/Linux), System-1 client + eval harness, MCP supervisor (`ocu` + Playwright), Tier-3 vision, Tauri Rust shell, unit test suites | Must follow frozen Pydantic/WS contracts verbatim; never invents undocumented API fields or adds AGPL/NC deps |
| **Visual / "Look" Worker** | **GPT Plus ($20 sub)** | All visual polish & UX feel: `overlay-canvas` SVG highlight rings/arrows/animations, `hud-pill` glassmorphism/typography/waveform/motion, `Cmd+D`/`Ctrl+D` inline input bar, Yellow 2s veto bar, Red Approve/Cancel modal, Q&A answer card, tray/app icons, README visuals | Works strictly against auto-exported `schemas/ws_events.schema.json` + self-contained 8-state `mock_player.html` (zero schema drift, zero Python/Rust coupling) |
| **Human (Charley)** | Owner | Approving plan/tweaks, supplying API keys when ready, macOS TCC permission clicks, and 3 post-build personalizations (room clap calibration, optional custom wake word, personal `macros.toml`) | - |

### Context Handoff Rule (How Orchestrator Briefs Every Worker)
Every worker task brief includes a self-contained **5-item packet**:
1. **Owned paths** (exact files/dirs the worker may create/edit - disjoint from sibling workers).
2. **Frozen contract snippet** (copied from `packages/shared_protocol/` or `SPEC.md`, never vague prose).
3. **Hard invariants** (exact API signatures: split AEC-only `EchoCanceller` before fork + NS/AGC in Branch B only, `FrameRechunker(160→512)` before Silero VAD, `15,600`-sample 1D `yamnet.onnx`, right-aligned/left-padded `smart-turn-v3.2` int8, `moonshine-voice` `.ort` + `Transcriber.add_audio()` + `set_keyterms()`, `criteria` in `/v1/systemone`, Apache-2.0/MIT/BSD-only deps, `<= 450` lines/file).
4. **Exact verification command** (`pytest ...`, `ruff check`, `pyright`, or visual mock-replay command).
5. **Definition of Done** (structured summary of files touched + test outputs returned to Orchestrator).

---

## 2. Locked Architecture Summary

- **Audio Core (Local CPU, `<= 750 MB` RSS, macOS 26 hardened):** Single `sounddevice` 16 kHz mono 10 ms full-duplex stream pinned to built-in/wired mic (avoids Bluetooth HFP plunge) + 2 s zero-buffer/`kAudioDevicePropertyNominalSampleRate` watchdog → **AEC3 + HP Filter ONLY (`EchoCanceller`) BEFORE the fork** (auto `chime_mute` fallback on split clocks) → bounded `ThreadPoolExecutor(max_workers=2)` (with `enable_cpu_mem_arena=False` if needed):
  - *Acoustic Branch (receives AEC-only audio - NO NS/AGC!):* 20 ms DSP impulse filter → `15,600`-sample (`0.975 s`) pre-trigger ring buffer → pinned 1D `[15600]` `yamnet.onnx` (classes `56/57/58` + contrastive veto) → Double-Clap FSM (`< 350 ms`).
  - *Voice Branch:* WebRTC NS + AGC2 → Strict activation gate (`IDLE → ARMED → EXECUTING`) → `FrameRechunker(160 → 512)` → `Silero VAD` + standalone **`Smart Turn v3.2` int8 ONNX (8.5 MB, right-aligned / left-padded 8.0 s `[1, 80, 800]` pure-NumPy log-mel, zero `torch`/`transformers`)** → `moonshine-voice` low-level `Transcriber.add_audio()` (`.ort` flatbuffer models + dynamic `set_keyterms(apps + macros)`) → resident earcons + **lazy-loaded Kokoro-82M ONNX TTS (unloads after 60 s idle)**.
- **4-Tier Execution Cascade (+ Optional Frontier Burst):**
  - **Tier 0 (<5 ms, 100% offline):** Exact/macro fast-path (`rapidfuzz >= 88` + `macros.toml`) for unambiguous launches, media, and `"search <site> for <query>"`.
  - **Tier 1 / 1.5 (<800 ms):** Batched `/v1/systemone` router (`criteria` schema, `<= 20` choices + `"other_or_unclear"`) → deterministic macOS/Windows/Linux OS adapters + parametric extractor.
  - **Tier 2 (1.5–3 s/step):** Supervised persistent `open-computer-use` (`ocu mcp`, `ALLOW_GLOBAL_POINTER_FALLBACKS` unset, Locked Use NEVER enabled) + `@playwright/mcp --no-webmcp` (`extension` / `cdp` / `managed` for Brave/Chrome/Edge/Safari fallback) with AX snapshots pruned to `<= 1,500` tokens.
  - **Tier 3A (2–4 s/step, on-demand only):** ScreenCaptureKit (macOS 26 via `ocu`/`fastgrab`) or `mss` (Win/X11) RAM-only active-window crop → **square `1024×1024` letterbox pad** (defeats `llama.cpp` non-square coordinate drift) + optional 2×2 zoom → `Qwen3-VL-2B` (1.9 GB on 8 GB local) / `Qwen3-VL-4B` (16+ GB) or no-training cloud VLM.
  - **Tier 3B (Optional 2-Strike Frontier Burst):** Budget-capped escalation (`monthly_cap_usd = 0.00` default; `$5–$10/mo` optional BYOK) to `gpt-6.1-terra` or `claude-haiku-5-5` (3-screenshot sliding window) if Tier 2/3A stalls twice.
- **Full Skydive UX, Safety & Process Hygiene:**
  - Voice ↔ Typing toggle (`Cmd+D`/`Ctrl+D` scoped to `hud-pill` focus/ARMED - NEVER OS-global), Dictation mode, Screen-aware Q&A overlay card, mid-task spoken steering.
  - **Two-window `tauri-nspanel` v2.1 shell:** `NonactivatingPanel` (`canJoinAllSpaces | fullScreenAuxiliary | stationary`, `Status` level, `windowResignKeyNotification` dismiss) floating cleanly over macOS 26 Fullscreen Spaces (`overlay-canvas` always click-through + `hud-pill` interactive) over authenticated `ws://127.0.0.1:<port>/events` + **stdin-EOF `< 500 ms` parent-death watchdog** (zero orphan mic processes).
  - **OS-global hotkey = `Ctrl+Space` ONLY**; `2×Esc` via passive listen-only tap (`CGEventTap` `kCGEventTapOptionListenOnly` / `WH_KEYBOARD_LL`) active ONLY during `EXECUTING` (Input Monitoring checked by `opendive doctor`).
  - **Self-abort-proof `mouse_guard.py`:** Windows `WH_MOUSE_LL` (`LLMHF_INJECTED` bit 0); macOS `eventSourceUserData` magic tag + `CGEventSource` 0.25 s local-event suppression override (prefer `ocu` AX primitives).
  - Fail-closed confidence+margin gate (`directed >= 0.75`, `p1 >= 0.80`, `p1 - p2 >= 0.25`), Green / Yellow (2 s veto) / Red (hard pause) policy, sensitive-app blindfold, `<untrusted_ui_state>` prompt-injection delimiters.
- **Profiles (1-line config switch, auto-recommended by `opendive doctor` based on host RAM):**
  - **Profile A (`free_hybrid`, $0/mo, default on 8 GB M1):** Local audio + Cloudflare Workers Free `clef-flash` + Groq → OpenRouter `:free` (`frontier_burst.monthly_cap_usd = 0.00`).
  - **Profile B (`paid_hybrid`, ~$4–$6/mo, best 8 GB daily driver):** Local audio + `clef-flash`/`jev-1.14` + paid no-training Gemini Flash-Lite / DeepSeek V4.1 Flash (+ optional `$5/mo` Tier-3B burst).
  - **Profile C (`local_8gb` / `local_16gb`, $0/mo offline):** On 8 GB: strict single-model residency (`keep_alive=0`) across `Kev-4B` Q4 (2.54 GB) / `Qwen3.5-4B` (3.4 GB) / `Qwen3-VL-2B` (1.9 GB). On 16–32 GB: `Kev-4B`/`clef-flash` Q8 + `Gemma 4 E4B` / `Qwen3.5-9B` + `Qwen3-VL-4B`.

---

## 3. Full Phase-by-Phase Execution Plan

### Pre-Phase: Hardware & API Validation Spikes (Throwaway, Before Creating Production Code)
*Goal: Prove all 5 core risks on real hardware in ~2.5 hours total before freezing Phase 0.*

- **Spike S1 (Ultra Worker A):** `sounddevice` 10 ms full-duplex pinned to built-in/wired mic + split AEC3-only (`EchoCanceller`) before fork + NS/AGC2 in Branch B + 2 s zero-buffer/`NominalSampleRate` watchdog (`0` xruns, `>= 12 dB` echo reduction, clap peaks preserved, `< 120 MB` RSS).
- **Spike S2 (Ultra Worker A, after S1):** Pinned 1D `[15600]` `yamnet.onnx` (`sess.get_inputs()[0].shape` asserted) double-clap gauntlet vs real room noise, typing, knocks, speech (`< 350 ms`, `>= 9/10` TP, `0` FP).
- **Spike S3 (Ultra Worker B, parallel with S2):** `FrameRechunker(160→512)` → `Silero VAD` + zero-torch `Smart Turn v3.2` int8 ONNX (8.5 MB, right-aligned/left-padded 8 s `[1, 80, 800]`) + `moonshine-voice` `.ort` `Transcriber.add_audio()` + `set_keyterms()` + lazy Kokoro-82M (combined steady-state RSS `<= 750 MB`).
- **Spike S4 (Ultra Worker C, parallel):** Live `/v1/systemone` probe across Cloudflare `clef-flash`, TypeSafe/OpenRouter `jev-1.14`, and local Ollama/llama-server (verify exact response envelopes + 20-case OOS calibration).
- **Spike S5 (Ultra Worker D, parallel):** Persistent `ocu mcp` (ScreenCaptureKit, `ALLOW_GLOBAL_POINTER_FALLBACKS` unset, Locked Use off) + `@playwright/mcp --no-webmcp` on Brave/macOS 26 (`extension`/`cdp`/`managed`), AX pruning `<= 1,500` tok, synthetic-tagged `mouse_guard` + macOS 0.25 s suppression override + passive listen-only `2×Esc` tap (`< 150 ms`), stdin-EOF teardown (`< 500 ms`).
- **Gate S:** Orchestrator reviews all 5 spike reports, patches `SPEC.md` with any empirical discoveries, and signs off Phase 0. *(Spike S6 - `tauri-nspanel` v2.1 Fullscreen Retina overlay on a **signed `.app` bundle**, NEVER `tauri dev` - runs right before Phase 5.)*

---

### Phase 0 - Repo Bootstrap, Frozen Contracts & Guardrails
- **Orchestrator (Pro):** Initialize `~/opendive` git repo (Apache-2.0), `uv` workspace root (`pyproject.toml`), `AGENTS.md`, `Makefile` (`make check`: `ruff`, `pyright`, `pytest`, file-size ratchet `<= 450/700L`, license audit).
- **Ultra Worker 1:** Implement `packages/shared_protocol/` (`events.py`, `systemone.py`, `actions.py`, `config.py`), auto-export **`schemas/ws_events.schema.json`**, build self-contained 8-state **`apps/overlay-tauri/ui/mock_player.html`** (validated against JSON Schema for GPT Plus), `config.example.toml`, `macros.example.toml`, and `tests/unit/test_schemas.py`.
- **Ultra Worker 2 (parallel):** Implement `scripts/download_models.py` (SHA256-pinned downloads into `~/.cache/opendive/models/` asserting 1D `[15600]` `yamnet.onnx`, `smart-turn-v3.2-cpu.onnx` int8, `.ort` Moonshine streaming models, Apache-2.0 Kokoro-82M) + unit tests.
- **Gate 0:** `make check` passes 100%; frozen schemas + `ws_events.schema.json` + `mock_player.html` locked for all downstream phases.

---

### Phase 1 - Cross-Platform OS Adapters, App Index & Tier 0/1.5 Fast-Path
- **Ultra Worker 1:** `packages/os_adapters/` (`base.py` protocol, `app_index.py` with `rapidfuzz`, `macos.py`) + macOS unit & live tests.
- **Ultra Worker 2 (parallel):** `windows.py` (UIA/Win32, `os.startfile`, `pycaw`, UIPI `ERROR_ELEVATION_REQUIRED` guard) + `linux.py` (`$XDG_SESSION_TYPE`, Wayland portals/`libei`/`ydotool`/clipboard cascade) + mocked unit tests for both.
- **Ultra Worker 3 (parallel):** `packages/router_safety/tier0_fastpath.py` + `parametric_fastpath.py` (TOML macro loader, `"search <site> for <query>"`, exact media/app grammar) + minimal `opendive exec` CLI.
- **Gate 1:** `opendive exec "open Twitter"`, `"search YouTube for lo-fi"`, `"mute"` run `< 100 ms` offline on host macOS; all 3 OS adapters pass mocked tests; `make check` green.

---

### Phase 2 - System-1 Router, Safety Policy Gate & Eval Harness
- **Ultra Worker 1:** `packages/router_safety/systemone_client.py` (Cloudflare Workers AI with `result` unwrap, TypeSafe Jev, OpenRouter Decisions, local Ollama/llama-server, 2.0 s timeout, ordered failover, per-model calibrated thresholds).
- **Ultra Worker 2 (parallel):** `packages/router_safety/safety_gate.py` (confidence+margin gate, Green/Yellow/Red classifier, deterministic destructive overrides, sensitive-app blindfold) + `state_machine.py` (`IDLE / ARMED / ROUTING / AWAITING_CONFIRM / EXECUTING / DICTATING`).
- **Ultra Worker 3 (parallel):** `tests/fixtures/routing/cases.json` (40+ cases: Tier 0/1/1.5/2/3, Q&A, dictation, Red destructive commands, 12 OOS background-chatter traps) + `tests/eval_harness.py`.
- **Gate 2:** Offline + live eval harness reports accuracy, OOS rejection `>= 95%`, p50/p95 latency; Red actions NEVER execute without explicit approval; `make check` green.

---

### Phase 3 - Local Full-Duplex Audio Engine (Voice + Double-Clap + Dictation)
- **Ultra Worker 1:** `packages/audio_engine/duplex_stream.py` (`sounddevice` 10 ms, pinned built-in/wired mic, 2 s zero-buffer + `NominalSampleRate` watchdog) + `aec_bridge.py` (AEC3-only `EchoCanceller` before fork + `chime_mute` fallback) + `feedback.py` (resident earcons + lazy-loaded Kokoro-82M ONNX TTS unloading after 60 s idle).
- **Ultra Worker 2 (parallel):** `packages/audio_engine/clap_detector.py` (DSP impulse filter + `15,600`-sample pre-trigger ring buffer + asserted 1D `yamnet.onnx` + contrastive veto + Double-Clap FSM) + synthetic & recorded audio fixture tests.
- **Ultra Worker 3 (parallel):** `packages/audio_engine/speech_branch.py` (Branch-B NS+AGC2 → `FrameRechunker(160→512)` → `Silero VAD` + zero-torch right-aligned/left-padded `Smart Turn v3.2` int8 ONNX + `moonshine-voice` `.ort` `Transcriber.add_audio()` + dynamic `set_keyterms(apps + macros)` + optional custom user `openWakeWord` `.onnx` + dictation mode) + headless `opendive run --headless` wiring in `packages/daemon/`.
- **Gate 3:** Live mic smoke test on 8 GB M1: double-clap arms `< 350 ms`, Tier-0 voice `< 350 ms`, Tier-1 voice `< 800 ms`, brand names accurate via `set_keyterms`, steady-state audio RSS `<= 750 MB`, Bluetooth audio unaffected, latency JSONL logged.

---

### Phase 4 - Tier-2 MCP Agents, Tier-3A/3B Vision, Q&A, Steering & `opendive doctor`
- **Ultra Worker 1:** `packages/mcp_agents/supervisor.py` (persistent stdio auto-restart + stdin-EOF `< 500 ms` teardown) + `ocu_client.py` (`open-computer-use`, `ALLOW_GLOBAL_POINTER_FALLBACKS` unset, Locked Use disabled, `<= 1,500` tok AX pruning, cursor sync) + `playwright_client.py` (`extension` / `cdp` / `managed`, mandatory `--no-webmcp`).
- **Ultra Worker 2 (parallel):** `packages/mcp_agents/planner_llm.py` (local `llama-server` GBNF with `keep_alive=0` on 8 GB + Groq 8K TPM guard → OpenRouter `:free` → paid Gemini/DeepSeek failover, `<untrusted_ui_state>` wrapper, screen-aware Q&A, mid-task spoken steering, optional budget-capped **Tier-3B 2-Strike Frontier Burst** defaulting to `$0.00/mo`) + `vision_tier3.py` (ScreenCaptureKit on macOS 26 / `mss` on Win+X11, **square `1024×1024` letterbox padding**, `Qwen3-VL-2B` on 8 GB, 5-point coordinate round-trip test).
- **Ultra Worker 3 (parallel):** `packages/mcp_agents/mouse_guard.py` (macOS `eventSourceUserData` tag + 0.25 s local-suppression override + passive listen-only `2×Esc` `CGEventTap`; Windows `WH_MOUSE_LL` `LLMHF_INJECTED` + `WH_KEYBOARD_LL`) + `packages/daemon/ws_server.py` (authenticated loopback WS + stdin-EOF parent-death watchdog) + `doctor.py` (RAM/profile recommender, macOS Accessibility + Screen Recording + **Input Monitoring**, audio, MCP checks) + `telemetry.py`.
- **Gate 4:** Live multi-step browser + native desktop tasks succeed; 5-point square-letterbox coordinate test exact (`<= 2 px`); mouse nudge & passive `2×Esc` abort `< 150 ms` without self-cancel; blindfold blocks sensitive apps; `opendive doctor` clean.

---

### Phase 5 - Two-Window `tauri-nspanel` v2.1 Shell & Visual Polish ("The Look")
*Pre-step: Run Spike S6 on a **locally signed `.app` build** (NEVER `tauri dev`) after installing Rust/Cargo.*

- **Ultra Worker 1 (Rust/Tauri Plumbing):** `apps/overlay-tauri/src-tauri/` - two `tauri-nspanel` v2.1 `NonactivatingPanel` windows (`canJoinAllSpaces | fullScreenAuxiliary | stationary`, `Status` level, `windowResignKeyNotification` dismiss): `overlay-canvas` (always click-through) + `hud-pill` (interactive); daemon sidecar with stdin-EOF pipe + WS token handoff; **OS-global `Ctrl+Space` ONLY** (`Cmd+D`/`Ctrl+D` scoped to `hud-pill` focus/ARMED); system tray; OS autostart; `scripts/macos_self_sign.sh` (persistent Keychain TCC signing).
- **GPT Plus ($20) "Look" Worker (UI/UX & Visual Craft - runs in parallel using Phase 0's `schemas/ws_events.schema.json` + 8-state `mock_player.html`!):** `apps/overlay-tauri/ui/` - designs and builds the full Skydive-grade visual layer:
  - `overlay-canvas`: smooth animated SVG target highlight rings, pulsing focus bounds, directional callout arrows, subtle step labels.
  - `hud-pill`: translucent glassmorphic floating pill, animated live audio waveform, crisp streaming transcript typography, seamless `Cmd+D`/`Ctrl+D` inline command bar, sleek Q&A answer card, Yellow 2-second animated countdown veto bar, Red Approve/Cancel confirmation modal, and clean macOS/Windows tray + app icon set.
- **Orchestrator (Pro):** Integrates GPT's UI bundle into Ultra's signed Tauri `.app`, validates against `ws_events.schema.json`, tests macOS 26 Fullscreen Space overlay + Retina coordinate accuracy (`<= 2 px`), click-through, kill switches, and zero-orphan teardown on force-quit.
- **Gate 5:** Signed `.app` floats over Fullscreen Spaces without focus theft, Retina highlights land on exact targets, zero click blocking outside `hud-pill`, kill switches abort `< 150 ms`, force-quit leaves zero orphan processes, TCC survives rebuilds.

---

### Phase 6 - Calibration Wizards, Docs & Open-Source Release Prep
- **Ultra Worker 1:** `opendive calibrate-clap` (10 s room noise + 5 claps + 5 s typing → auto-tunes `config.toml`) + `opendive calibrate-router` (threshold sweep against user phrases).
- **GPT Plus ($20) "Look" Worker (parallel):** Polished open-source `README.md` (architecture visual flow, quickstart cards for Profiles A/B/C, macOS & Windows setup guides, GIF/demo storyboard).
- **Orchestrator (Pro):** Full end-to-end verification pass (`make check`, clean-room install check, license hygiene audit, `docs/SECURITY.md` + `docs/CALIBRATION.md` review).
- **Gate 6:** Ready for daily driving + public Apache-2.0 release.

---

## 4. What Charley Handles Personally (After Build)
1. **Run `opendive calibrate-clap` (~5 min):** Records your real room, mic, and keyboard so double-claps have near-zero false triggers.
2. **Optional custom wake word (~30–45 min):** Train your own phrase (e.g., *"Hey Dive"*) in `openWakeWord`'s Colab notebook and drop the `.onnx` path into `config.toml` (keeps Apache-2.0 clean).
3. **Curate `macros.toml` + `opendive calibrate-router` (~15 min):** Add your personal bookmarks/workflows and lock thresholds for your chosen System-1 model.
