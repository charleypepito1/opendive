# OpenDive - Deep Context & Broad Research Handoff (Snappy End-to-End Architecture)

> **Audience:** Next AI Research Agent  
> **Phase:** **RESEARCH & ARCHITECTURE DESIGN PHASE ONLY** (do **not** rush into patching code before completing broad, first-principles research and aligning with Charley on the winning architecture).  
> **Repo:** `/Users/charley/opendive` (`https://github.com/charleypepito1/opendive`, branch `main`, HEAD `210f635`)  
> **Date:** 2026-12-16  

---

## 1. Mission & Why This Handoff Exists

OpenDive is an open-source, cross-platform (Windows 11 + macOS + Linux) **voice-first universal desktop & browser control agent** with a sleek, minimal floating HUD bar (inspired by **Skydive** and **Freefall**).

Across prior sessions, OpenDive accumulated a very strong foundation of individual subsystems (Tauri v2 transparent overlay shell, WebSocket v1.0 protocol, safety/blindfold state machine, audio pipeline, OS adapters, MCP clients, telemetry, and 309 passing tests). Tonight (`37019e0` → `210f635`), we wired all of those pieces together end-to-end so Charley could test the full product live on Windows 11.

**The blunt reality from live testing tonight:**
Even though all 5 checks in `opendive doctor` finally turned green (`whisper.cpp large-v3-turbo`, Corsair headset mic, `Kev-4B` on `llama-server`, `gpt-6.1-terra` via Codex CLI, `ocu`), **the live experience felt completely unusable**:
- Voice commands routinely hung for **~10 seconds** and frequently failed to catch the command (`Didn't catch that`).
- Typed commands took **~10+ seconds per step** before doing anything.
- While working, the HUD collapsed / gave **zero live visual feedback**, making it look frozen or dead.
- Too many cold subprocesses and overlapping layers are stacked in the hot path, causing us to go backwards from a responsive prototype into a sluggish chain of hops.

**Your job in this research phase:**
Step back, think **super wide and broad**, research the entire state of the art (voice/STT/VAD, computer-use VLMs, persistent runtimes, browser/OS control, Windows/macOS native capture & non-activating HUDs, and how real snappy products like Freefall, Skydive, Wispr Flow, Superwhisper, and Switchboard achieve sub-second responsiveness), and produce a **battle-tested, latency-budgeted architecture proposal** for re-wiring OpenDive into a genuinely **snappy, magical, reliable product**.

---

## 2. Product Vision & North-Star User Experience

Charley's vision is crystal clear - **OpenDive should feel effortless, fast, and capable of doing literally anything on the computer**, not just a handful of hardcoded regex shortcuts.

### Concrete North-Star Walkthrough (Charley's Own Example)
1. User hits a quick trigger (e.g., `Ctrl+Space` or voice/wake cue) and speaks naturally:
   - *"Open YouTube"* → opens/focuses YouTube immediately.
   - *"Scroll down"* → smooth, substantial scroll (not 5 mm micro-scrolls!).
   - *"Open that chess video right there"* → sees the screen, identifies the video visually/semantically, clicks it.
   - *"Scroll down and check the comments"* → scrolls directly to comments.
   - *"Scroll slowly through the comments"* → smooth continuous readable auto-scroll, instantly stoppable by voice/Esc/mouse movement.
   - *"Go to the description, copy it, and find the sources for this"* → expands description, copies text, opens a new tab, searches/synthesizes sources.
2. Works **computer-wide**, not just inside a sandboxed browser:
   - Real Chrome/Edge/Brave/Arc browser tabs (never hijacking into an empty Playwright incognito window!).
   - Native Windows/macOS apps (Discord, Slack, Spotify, VS Code, File Explorer, Settings, etc.).
3. **Voice Ergonomics & Control Cues:**
   - **Switchboard-grade voice accuracy:** Charley already uses **Switchboard** (local voice setup on the same machine) and says Switchboard's voice detection is *"far superior - I rarely have problems."* Investigating *why* Switchboard's STT/VAD pipeline works so much better (if accessible in `/Users/charley/switchboard` or `/Users/charley/junction` or via its architecture) is a **high-priority research lead**.
   - **Wake / Trigger + Optional "Goodbye Word":** Charley wants support for explicit hotkey activation (`Ctrl+Space` - when pressed, the system *knows* the speech is for OpenDive, never rejecting with ambient-chatter `low_directed_prob`), AND Charley's own idea of a **goodbye word (`"thank you"`)** at the end of a spoken command (e.g., `"can you open a new tab, thank you"`) to immediately signal end-of-command without waiting on slow silence timeouts and without sending `"thank you"` to the model.
4. **Minimal, Non-Intrusive HUD Bar:**
   - **Hard UX requirement:** The HUD window must be **just the bar** - slim, top-center, **never** blocking browser tabs, address bar, or page content when idle or listening.
   - **Always alive & communicative:** Every phase must show crisp, immediate visual feedback (`Listening…` + live partial words → `Transcribing…` → `Seeing screen…` → `Clicking "Chess Video"…` → `Done`), and highlight targets cleanly on screen.
5. **User-Friendly Diagnostics & Zero-Friction Setup:**
   - Users shouldn't have to manually start servers, hunt for binaries, or decode cryptic errors (`low_choice_prob`, `mss not installed`, `opendive not recognized`).
   - `opendive doctor` and the Setup UI must explain status in plain English with 1-click auto-fixes and auto-starting managed services.

---

## 3. Target Hardware, Environment & Hard Constraints

### Live Test Machine (Charley's Primary PC - Where It Must Shine)
- **OS:** Windows 11 (win32, AMD64)
- **RAM:** 64.0 GB
- **Python:** 3.12.15 (managed via `uv` in `C:\Users\Charley\opendive\.venv`)
- **Model Cache:** `E:\OpenDive\models` (14 cached artifacts already on disk):
  - `whisper\whisper-cli.exe` + DLLs + `ggml-large-v3-turbo-q5_0.bin` (~574 MB)
  - `moonshine\small-streaming-en\*.ort` (~136 MB total)
  - `silero\silero_vad.onnx` (2.1 MB)
  - `smart_turn\smart-turn-v3.2-cpu.onnx` (8.3 MB)
  - `systemone\Kev-4B-Q4_K_M.gguf` (2.89 GB)
  - `yamnet\yamnet_wave15600.onnx` (15.3 MB)
  - `kokoro\kokoro-v1.0.int8.onnx` + `voices-v1.0.bin` (115 MB)
- **Microphone:** `Headset Microphone (CORSAIR VOID...)` (USB / 2.4 GHz wireless gaming headset - Windows MME truncates name to `Headset Microphone (CORSAIR VOI`; WASAPI has full name).
- **Installed Tooling on Windows:** Rust/Cargo (builds `opendive-overlay.exe` in ~31s), Node.js / `npx`, `ocu` (`open-computer-use`), `llama-server` (WinGet `ggml.llamacpp`), `codex` CLI (signed in with Charley's **ChatGPT subscription**).
- **Unknown to verify with Charley / probe:** Exact GPU model & VRAM (NVIDIA CUDA vs AMD Vulkan vs Intel) - on a 64 GB RAM desktop PC with a Corsair gaming headset, there is very likely a discrete GPU that we haven't even leveraged yet for `whisper-server` or local vision/routing!

### Development Machine (Where Agents Edit & Push)
- **OS:** macOS (`darwin`, arm64, 8 GB RAM) at `/Users/charley/opendive`
- **Important workflow note:** `cargo`/`rustc` is **not** installed on this macOS host (`uv`, `node`, `npm`, `codex` are). Agents edit & verify Python/JS/schemas/tests via `make -C /Users/charley/opendive check`, then commit and push to `origin/main`, and Charley pulls & tests live on Windows 11.

### User Preferences & Non-Negotiable Constraints
1. **NO older models:** Charley explicitly forbade falling back to older models (e.g., `gpt-4o-mini`, `claude-3-5-*`).
2. **Model stance so far:** Charley has a ChatGPT subscription (linked via `codex` CLI), preferred **`gpt-6.1-terra`** over `gpt-6-luna` for computer use (noting Luna's computer use performed poorly in prior analysis), and is open to evaluating the genuinely fastest, most reliable, cost-effective modern models/runtimes (including OpenAI, Anthropic, Gemini, local GPU VLMs, etc.) **backed by real evidence and latency math - never fabricated benchmarks**.
3. **Permissive License Hygiene (Enforced by `scripts/check_licenses.py`):**
   - Apache-2.0 / MIT / BSD / ISC / PSF ONLY.
   - Zero `torch`, `transformers`, `scipy`, `kokoro-onnx`, GPL/AGPL/LGPL dependencies.
4. **Repo Guardrails (`make check`):**
   - `ruff check` (0 errors)
   - `pyright` strict (0 errors)
   - `pytest` (currently **309 passed**)
   - `scripts/check_sizes.py`: warn >450 lines, **hard fail >700 lines** per file (`apps/overlay-tauri/ui/js/*.js` and `src-tauri/src/*.rs` contract tests enforce **<=450 lines**).
   - `export_schema --check schemas/ws_events.schema.json` (strict `WsEnvelope` v1.0).
5. **Safety & Privacy Invariants (`docs/SECURITY.md`):**
   - Loopback-only WS (`127.0.0.1`, 256-bit per-launch bearer token).
   - Zero-orphan sidecar teardown (`StdinEofWatcher` < 500 ms).
   - Sensitive-app **Blindfold** (password managers, banking, private windows never screenshotted or sent to LLMs).
   - **RED destructive confirmation gate** (delete, send email/message, pay/checkout, privileged shell, clipboard paste gate, `DENY_TEXT`).
   - Physical kill switch (2×Esc + mouse override + `release_all_modifiers`).
   - RAM-only screenshots by default (zero unencrypted screenshots left on disk).

---

## 4. Complete Codebase Inventory (Current State at `210f635`)

### Existing Reference Docs in `/Users/charley/opendive/docs/` (READ THESE FIRST!)
- [docs/OPENDIVE_STATE_AND_FREEFALL_AUDIT.md](file:///Users/charley/opendive/docs/OPENDIVE_STATE_AND_FREEFALL_AUDIT.md) - Prior Freefall/OpenDive audit & gap analysis.
- [docs/ARCHITECTURE.md](file:///Users/charley/opendive/docs/ARCHITECTURE.md) - Original multi-tier architecture & dataflow.
- [docs/SPEC.md](file:///Users/charley/opendive/docs/SPEC.md) - Deep technical specification.
- [docs/SECURITY.md](file:///Users/charley/opendive/docs/SECURITY.md) - Threat model, Blindfold, Trust Ladder, and safety gates.
- [docs/HANDOFF.md](file:///Users/charley/opendive/docs/HANDOFF.md) & [docs/MASTER_PLAN.md](file:///Users/charley/opendive/docs/MASTER_PLAN.md) - Historical build plan.

### Packages & Key Files

| Package / App | Key Files & Current Role |
|---|---|
| **`apps/overlay-tauri/`** | Two-window Tauri v2 shell (`overlay-canvas` click-through full-screen + `hud-pill` compact floating bar). |
| `src-tauri/src/lib.rs` | Global `Ctrl+Space` hotkey, `resize_hud_pill` dynamic sizing, Tauri IPC commands. |
| `src-tauri/src/sidecar.rs` | Spawns `opendive run --ws --port 0` with piped stdin/stdout; now auto-discovers `.venv\Scripts\opendive.exe`. |
| `src-tauri/src/panel_macos.rs` | macOS `tauri-nspanel` NonactivatingPanel; **NOTE: Windows fallback uses regular `window.set_focus()`, which steals focus from the user's browser/app!** |
| `ui/js/hud_pill.js` (446L) | Minimal HUD strip, waveform, typing command bar, confirm cards, Q&A sheet, dynamic window sizing (`160×28` idle, `524×48` bar, `524×86` stacked, `540×300` sheet). |
| `ui/js/ws_client.js` | Strict `WsEnvelope` v1.0 loopback WS client + reconnect + focus listeners. |
| `ui/js/overlay_canvas.js` | Full-screen click-through highlight renderer (`ring`, `box`, `pulse`). |
| **`packages/audio_engine/`** | Full-duplex 16 kHz audio pipeline. |
| `duplex_stream.py` (455L) | `sounddevice` full-duplex stream, Bluetooth HFP filter (fixed to allow USB/wireless gaming headsets), same-hostapi output pairing, zero-buffer watchdog. |
| `aec_bridge.py` | Two-stage `pywebrtc_audio`: Branch A (AEC3+HPF for claps), Branch B (NS+AGC2 for VAD). |
| `speech_branch.py` | 320 ms pre-roll ring buffer -> `FrameRechunker` (512 samples) -> `SileroVadOnnx` (`vad_threshold=0.35`) -> `SmartTurnV3` endpointing (`silence_chunks_for_turn_check=16`, fallback `36`) -> `transcriber.finalize_stream()` + `strip_goodbye_word` (`"thank you"`). |
| `whisper_stt.py` | **MAJOR BOTTLENECK:** Spawns cold `whisper-cli.exe` subprocess on CPU per utterance, writes temp WAV, reloads 574 MB model every time! Recently added peak-normalization + `last_debug`. |
| `moonshine_stt.py` | Streaming ORT wrapper for Moonshine (`small-streaming-en` / `tiny-streaming-en`), currently only fallback when `whisper-cli` absent. |
| `clap_detector.py`, `feedback.py` | Double-clap detector (YAMNet ONNX), synthesized earcons, lazy Kokoro TTS. |
| **`packages/router_safety/`** | Fast-path, System-1 router, safety gate, FSM. |
| `tier0_fastpath.py` & `parametric_fastpath.py` | Sub-10 ms deterministic shortcuts (open app, scroll, browser tabs, zoom, media/volume, polite prefix stripping `"can you..."`). |
| `systemone_client.py` & `structured_router.py` | Failover client for local `llama-server` (`Kev-4B`) / Ollama / BYOM structured intent classification. |
| `safety_gate.py` & `state_machine.py` | Code-owned Blindfold, destructive regexes, `DENY_TEXT`, Name Floor Override, clipboard paste gate, 6-state FSM (`IDLE`, `ARMED`, `ROUTING`, `AWAITING_CONFIRM`, `EXECUTING`, `DICTATING`). |
| **`packages/os_adapters/`** | Native OS control. |
| `windows.py`, `macos.py`, `linux.py` | App launch/focus, URL open, clipboard, text injection, window enumeration. |
| `native_actions.py` | Cross-platform native `click_point`, `press_hotkey`, multi-tick `scroll_with_focus_restore` (`-120` WHEEL_DELTA pulses on Win32), `slow_scroll`, `remember_foreground_window` / `restore_non_hud_focus`. |
| `tab_switcher.py` | Native browser tab focus/switching across Chrome/Edge/Brave/Safari without spawning isolated Playwright. |
| **`packages/mcp_agents/`** | Vision grounding, planners, MCP clients, input guard. |
| `visual_planner.py` | Universal screenshot+AX planner; **MAJOR BOTTLENECK:** runs `codex exec -m gpt-6.1-terra -i screen.png --ephemeral ...` as a fresh CLI subprocess per step! Also supports OpenAI/Anthropic/Gemini/Ollama HTTP. |
| `vision_tier3.py` | Screenshot capture (ScreenCaptureKit/ocu on macOS; `mss` -> `PIL.ImageGrab` fallback on Windows), 1024×1024 letterbox transform + 2×2 zoom math, frontier burst budget. |
| `byom.py`, `line_parser.py`, `planner_llm.py` | Thin-HTTP multi-vendor client & line-based action parser. |
| `ocu_client.py`, `playwright_client.py`, `ax_pruner.py` | Desktop MCP (`ocu`) & Playwright MCP clients + `#1..#N` AX pruner. |
| `mouse_guard.py`, `mouse_hook.py` | 2×Esc + mouse physical override guard + `release_all_modifiers`. |
| **`packages/daemon/`** | Orchestration, CLI, setup, diagnostics. |
| `runner.py` (690L) | WS server loop, audio pump thread, dispatch threadpool, arm timeout, earcons. |
| `headless.py` (656L) | `HeadlessDaemon` FSM orchestration, Tier-0 -> System-1 -> `LiveAgentLoop` escalation. |
| `agent_loop.py` & `visual_executor.py` | Multi-step agent loop; **BOTTLENECK:** calls `observe_fn` (`ocu` AX scrape) sequentially *before* every visual screenshot step! |
| `local_llm_manager.py` | Auto-starts/stops `llama-server` for cached `Kev-4B-Q4_K_M.gguf`. |
| `doctor.py`, `doctor_ping.py`, `whisper_installer.py` | Plain-English 5-system Status Dashboard + `opendive doctor --fix` 1-click Whisper installer. |
| `diag_log.py` | Per-launch `~/.config/opendive/daemon.log` with `faulthandler` enabled. |
| `mcp_server.py` | Bidirectional MCP server (`opendive mcp` stdio + HTTP) for Claude Code / Codex / Cursor. |

---

## 5. Honest Post-Mortem of Tonight's Session (`37019e0` → `210f635`)

### What We Built & Fixed Tonight (13 Commits, All 309 Tests Passing)
- `c67f654`: Wired `LiveAgentLoop`, thin-HTTP BYOM/Ollama router, `opendive mcp`, AX `#1..#N` pruner, ChangeGate, `LiveInputGuard`, Four-Mode Trust Ladder, App Notes, Six Clocks telemetry.
- `a104a14`: Auto-start & zero-orphan teardown for local `llama-server` (`Kev-4B`) + plain-English readiness diagnostics.
- `7429bbd` / `27ed2a9` / `ecf3181`: Added `whisper.cpp` backend, 320 ms VAD pre-roll, native tab switcher, stripped polite prefixes (`"can you..."`), bypassed ambient `low_directed_prob` on explicit triggers, added `VisualPlannerClient` + `visual_executor.py` + `native_actions.py`, and `"thank you"` goodbye cue.
- `1e05e06` / `4345e2e`: Bypassed WebRTC NS+AGC2 distortion into Whisper, removed 40 random app names from `--prompt`, multi-tick Windows wheel scrolling, `opendive doctor --fix` scanning recent GitHub releases.
- `3ff1287`: Wired `gpt-6.1-terra` via `codex exec` (ChatGPT subscription), removed older model defaults, dynamically shrunk Tauri `hud-pill` window to just the bar.
- `cb49e62` / `5e4b495` / `6fd1f62` / `18b638c` / `210f635`: Fixed HUD stuck-ARMED deadlocks & stacked window height, escalated uncertain `Kev-4B` explicit commands directly to Vision Brain, built plain-English 5-item `opendive doctor` dashboard, fixed Bluetooth HFP filter rejecting Charley's Corsair VOID gaming headset + matched Windows PortAudio host APIs, added `daemon.log` + `faulthandler`, fixed Tauri sidecar `.venv\Scripts\opendive.exe` auto-discovery, and added `PIL.ImageGrab` Windows screenshot fallback.

### Brutally Honest Diagnosis: Why It Felt Slow & Unusable Live

| Symptom Charley Observed | Root Cause in Current Code | Exact Cost / Impact |
|---|---|---|
| **Voice hangs ~10s, frequently misses commands** | 1. `whisper_stt.py` spawns a **cold `whisper-cli.exe` subprocess on CPU** per utterance, reloading a 574 MB model from disk every single time.<br>2. `SpeechBranch` waits for `SmartTurn` silence (~0.5–1.2s) before even starting Whisper, with zero `"Transcribing…"` HUD indicator.<br>3. `whisper-cli.exe` runs synchronously inside `process_frame()` on `_executor`, blocking the audio pump for 3–8 seconds while dropping/queuing frames.<br>4. No streaming partial transcript shown while speaking, so the user has zero idea whether the mic is hearing them.<br>5. `"thank you"` goodbye word is only stripped *after* silence triggers `finalize_stream()` - it doesn't actually end listening early because there's no streaming interim transcript! | **4–10+ seconds** dead hang after speaking; terrible feel; frequent empty/missed commands. |
| **Typed/visual commands take ~10s+ per step** | 1. Every single step in `visual_planner.py` spawns a **brand-new `codex exec` Node/CLI process**, writes a temp PNG, boots the Codex harness, authenticates, runs a full agent turn, and exits.<br>2. `visual_executor.py` calls `await observe_fn(probe)` (`ocu` MCP desktop AX scrape) **sequentially before** calling the vision model on *every* step - adding several seconds of dead wait even when the screenshot alone is enough.<br>3. Before `LiveAgentLoop` even starts, `headless.py` first calls `Kev-4B` (`llama-server`) synchronously, waits for it to classify (or fail with `low_choice_prob`), and *then* escalates.<br>4. 1024×1024 uncompressed PNG encoding + disk temp file per step. | **8–15 seconds** *per single click/action*! A 3-step YouTube flow takes 30–45 seconds. |
| **HUD disappears / zero visual feedback while working** | 1. On Windows, `panel_macos.rs` fallback calls `window.set_focus()` on `Ctrl+Space` (stealing focus from the user's browser), then `restore_non_hud_focus()` tries to Alt-Tab / `SetForegroundWindow` back, causing window flicker/blur.<br>2. When `TypedCommandEvent` fires, `command = false` hides the input bar, and `run_visual_task` does not emit live step-status text (`"Looking at screen…"`, `"Clicking…"`) until *after* the 10s planner call completes.<br>3. `hud_pill.js` collapses/resizes between states while the daemon is mid-step, making the bar look dead. | User thinks OpenDive crashed or ignored them. |
| **Over-engineered tangled hot path** | Too many sequential layers: `WebRTC AEC3/NS` → `Silero VAD` → `SmartTurn` → `cold whisper-cli` → `Tier-0 regex` → `Kev-4B llama-server` → `ocu MCP` → `PIL screenshot` → `cold codex exec` → `Win32 focus restore`. | Every layer adds latency, failure modes, and debugging friction. |

---

## 6. Target Latency Budget ("What Snappy Actually Means")

Any proposed architecture **must** explicitly hit these end-to-end budgets on Charley's Windows 11 desktop (and degrade gracefully on macOS laptops):

| Interaction Phase | Tonight (Actual) | Target ("Snappy") |
|---|---|---|
| `Ctrl+Space` → HUD ready & listening (without stealing browser focus!) | ~300ms (steals focus) | **< 50 ms** (zero focus steal!) |
| Live speech → partial words appearing on HUD bar | Never (0 partials) | **< 250 ms** streaming partials |
| Stop speaking (or say `"thank you"`) → final transcript locked | **4,000–10,000 ms** | **< 300–500 ms** |
| Instant local actions (`scroll down`, `new tab`, `switch tab`, `volume`, `open app`) | Sometimes failed / routed slowly | **< 80 ms** after transcript |
| Visual / browser / multi-step agent - **first action on screen** | **10,000–15,000 ms** | **< 1,200–2,500 ms** |
| Subsequent steps in a multi-step flow (or batched multi-action plan) | **10,000+ ms/step** | **< 1,000–2,000 ms/step** (or **multi-action batching** in 1 call!) |
| HUD phase feedback (`Listening` → `Transcribing` → `Seeing screen` → `Clicking X`) | Blank / collapsed | **< 50 ms** continuous live status |

---

## 7. Broad Research Agenda (8 Deep-Dive Tracks)

**Instructions to the Research Agent:**
Go **wide and deep**. Use web search, inspect local Switchboard/Junction voice code if available on disk (check `/Users/charley/switchboard` or `/Users/charley/junction` only for read-only architectural reference if Charley permits / if present), inspect OpenDive's existing code & docs, and compare real-world architectures rigorously. **Never fabricate benchmarks** - distinguish clearly between verified specs, measured local numbers, and open hypotheses to benchmark on Charley's PC.

### Track 1: Ultra-Fast, Ultra-Accurate Voice & Endpointing (Switchboard-Grade & Beyond)
Research & compare ALL serious options for Windows 11 (64 GB RAM, likely discrete GPU) + macOS:
1. **Why is Switchboard's voice so much better than OpenDive's right now?**
   - Compare exact capture, buffering, VAD, model warm-loading, GPU acceleration, and prompt/decoding settings.
2. **Warm Local STT Engines (zero cold-start reload!):**
   - `whisper-server.exe` (from `whisper.cpp` - stays resident in RAM/VRAM with HTTP `/inference`, supports CUDA / Vulkan / DirectML / OpenBLAS).
   - `faster-whisper` (CTranslate2 INT8/FP16 - MIT license, stays warm in Python process, supports CUDA & CPU, built-in Silero VAD).
   - **Moonshine v2 / Moonshine Streaming** (already cached on Charley's PC as `.ort`! Why did Moonshine feel bad earlier - was it because WebRTC NS+AGC2 distorted the audio + missing pre-roll + Corsair mic rejected by `"headset"` bug?! Could Moonshine streaming provide **instant live partial transcripts + instant `"thank you"` detection**, optionally confirmed/upgraded by warm Whisper or Parakeet?).
   - **NVIDIA Parakeet-TDT-0.6B-v2/v3** (`onnx-asr` / `sherpa-onnx` - Apache-2.0, famously **20–50ms** on CPU/GPU and top of Open ASR Leaderboard!).
   - **SenseVoice / Sherpa-ONNX streaming Zipformer / Distil-Whisper**.
3. **Optional Ultra-Fast Cloud Streaming STT (for users who opt into cloud):**
   - Deepgram Nova-3 WebSocket streaming (~150–300 ms final), OpenAI Realtime / `gpt-4o-transcribe` streaming, Groq Whisper v3 Turbo (~200 ms HTTP).
4. **End-of-Turn & Trigger Ergonomics:**
   - **Push-to-Talk (hold hotkey)** vs **Toggle (`Ctrl+Space`)** vs **Wake-word + Goodbye-word (`"thank you"`)**: How can streaming partials detect `"thank you"` in real time (<200ms) and immediately fire the command without waiting for silence?
   - Audio capture architecture: Should we decouple VAD/STT from `pywebrtc_audio` AEC3+NS+AGC2 (or make AEC optional when no TTS is playing), and run STT on its own non-blocking worker so the audio ring buffer NEVER stalls?

### Track 2: Fast, Reliable Computer-Use Models & Persistent Runtimes
Research how the fastest modern desktop agents achieve **1–2s per action** AND high click/reasoning accuracy:
1. **Persistent Session vs Cold CLI Subprocess:**
   - **Critical question about Charley's ChatGPT subscription (`codex`):** Does `codex` expose a persistent JSON-RPC / stdio server mode (e.g., `codex app-server` or `codex mcp-server` or persistent session) that stays warm with zero per-step startup overhead? Or is direct API (`OPENAI_API_KEY` / Responses API / WebSocket) fundamentally required for 1–2s latency? Research the exact capabilities, latency, and ToS/official support of Codex CLI persistent modes vs direct APIs!
2. **Model Landscape Comparison (Modern Models ONLY - NO old `gpt-4o-mini` / `claude-3-5-*`):**
   - OpenAI (`gpt-6.1-terra`, Responses API `computer_use` / vision, Realtime/fast variants - verify exact current model IDs & capabilities via web search!).
   - Google Gemini (`gemini-2.5-flash` / `gemini-2.5-pro` / Gemini Computer Use / Live API - known for extremely fast vision TTFT and low cost).
   - Anthropic (`claude-haiku-5.5` / `claude-sonnet-*` Computer Use - verify exact current IDs & native coordinate grounding).
   - **Dedicated Grounding + Fast Planner Split (Two-Model Pattern used in top agents like OSWorld SOTA, Agent S2/S3, UI-TARS, OmniParser, Freefall/Skydive):**
     - e.g. Fast VLM planner OR dedicated lightweight local/cloud grounding model (**UI-TARS-1.5-7B**, **Qwen2.5-VL-7B**, **ShowUI / OS-Atlas / Fara-7B**, **OmniParser v2 + Set-of-Mark**) running on Charley's local GPU!
   - **Action Batching & Speculative Execution:** Instead of 1 screenshot → 1 click → wait 5s → 1 screenshot → 1 type, how do top computer-use agents emit **compound action sequences** (`click(search_box) + type("chess") + press("enter")`) in a single round-trip?

### Track 3: Browser + Desktop Hybrid Execution ("Do Anything on the PC")
Research how to control BOTH the user's real browser AND arbitrary desktop apps fast and reliably:
1. **Real Browser Control Without Isolated Playwright:**
   - **Chrome/Edge DevTools Protocol (CDP)** over loopback (`--remote-debugging-port` or Chrome DevTools MCP) vs **lightweight companion Browser Extension** (communicating over loopback WS/Native Messaging to OpenDive daemon - gives instant DOM access, exact element bounding boxes, tab list/switching, YouTube video titles, description extraction, comment scrolling, ZERO screenshots needed for 80% of browser tasks, works on the user's *logged-in* browser without restarting Chrome with special flags!).
   - Compare: Browser Extension vs CDP vs Windows UI Automation (UIA) vs Pure Vision. Which combination gives the best "just works out of the box" experience?
2. **Fast Native OS Control on Windows 11 & macOS:**
   - **Screen capture speed:** Benchmark/research **DXGI Desktop Duplication** (`dxcam` / `windows-capture` Rust crate inside Tauri!) vs `mss` vs `PIL.ImageGrab` on Windows 11 (DXGI is ~5–15ms vs PIL's ~60–150ms), and **ScreenCaptureKit** on macOS.
   - **Image wire format & resolution:** JPEG quality 75–85 at 1280×720 / 1024px max-edge (~40–80 KB) vs 1024×1024 PNG (~500 KB–2 MB) - massive speedup in both encoding AND model upload/vision token processing!
   - **Windows UI Automation (UIA):** Fast, scoped native Python/Rust UIA (`uiautomation` / `windows-rs` UIA inside Tauri) vs slow external Node `ocu` MCP process. Should we even keep `ocu` in the visual hot path, or drop it from visual steps completely?
   - **Coordinate & High-DPI accuracy:** Per-Monitor DPI Awareness v2 on Windows 11 (`SetProcessDpiAwarenessContext`), multi-monitor virtual desktop coordinates, verifying click coordinates accurately match `SendInput` / `SetCursorPos`.

### Track 4: Eliminating Router Bloat (Simplifying the Hot Path)
Critically examine our current 4-tier architecture:
- Right now: `Tier-0 regex` → `Kev-4B llama-server` → `SafetyGate` → `LiveAgentLoop` → `ocu` → `VisualPlanner`.
- **Research questions:**
  1. Do we even need `Kev-4B` in the hot path when the user explicitly pressed `Ctrl+Space`? What if explicit triggers go: **Deterministic Fast-Path (<5ms, expanded for common OS/browser/scroll/tab/media/search commands)** → **Direct Vision/Browser Agent (1 hop!)**?
  2. When IS a local 4B model genuinely useful? (Only for passive ambient-listening directedness filtering when always-on mic is enabled, or 100% offline mode?)
  3. How do we guarantee **deterministic safety** (Blindfold + RED destructive confirmation + `DENY_TEXT`) in code without relying on a flaky 4B classifier?

### Track 5: Non-Activating Overlay & Focus-Safe UX on Windows 11 + macOS
This was a subtle killer tonight! Research:
1. **Windows 11 Non-Activating Floating HUD:**
   - On macOS, `tauri-nspanel` uses `NSWindowStyleMaskNonactivatingPanel` so the HUD floats over fullscreen apps **without ever stealing focus** from Chrome/YouTube!
   - On Windows (`panel_macos.rs` fallback), Tauri calls `window.set_focus()`, which **steals focus from Chrome**, breaking keyboard shortcuts, scrolling, and focus restoration!
   - Research Win32 **`WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW`** (`SetWindowLongPtrW` + `SW_SHOWNOACTIVATE`) in Tauri v2 on Windows so voice-triggered HUD strips NEVER steal foreground focus, and only take focus when the user explicitly clicks the typing box (or types `Ctrl+D`)!
2. **Rust-Native Hot Path Opportunities:**
   - We ALREADY have a Rust Tauri binary (`opendive-overlay.exe`)! Research what belongs in Rust vs Python (e.g., global hotkey, push-to-talk key-up/key-down detection, DXGI screen capture, non-activating window chrome, live audio meter).

### Track 6: Best-in-Class Voice + Agent HUD UX Research
Study the UX patterns of **Freefall**, **Skydive**, **Wispr Flow**, **Superwhisper**, **Raycast**, and **Claude/OpenAI Computer Use overlays**:
- Exact visual state machine on the compact bar so the user NEVER wonders if it's dead:
  - `Idle`: tiny top-edge sliver (`160×28`, zero interference with Chrome tabs).
  - `Listening`: crisp slim pill with live audio waveform + **streaming words as you speak** + subtle `"Say 'thank you' or pause"` hint.
  - `Transcribing`: immediate pulse (<50ms after speech ends) so there's zero perceived freeze.
  - `Thinking / Seeing Screen`: live status text (`"Looking at YouTube…"`).
  - `Acting`: live step pill (`"Step 1/3 · Clicking 'Chess Endgame'"` + soft highlight ring on the target element BEFORE clicking + `Esc` instant stop).
  - `Done / Error`: concise 2.5s toast with exact latency (`1.1s`) or actionable plain-English error.
- **Continuous Voice Steering & Interruption:** Saying *"stop"*, *"faster"*, *"not that one, the one below it"* mid-task.

### Track 7: Cost, Privacy, Local GPU & Subscription Strategy
- Survey realistic user profiles (Zero-API-key ChatGPT sub user, Cheap fast API user like Gemini Flash / OpenAI API, Fully-local GPU user with 64 GB RAM + discrete GPU).
- Check actual current API pricing per 100 voice commands (with JPEG 720p screenshots + action batching) vs local GPU VRAM requirements for warm Whisper + local grounding/VLM.

### Track 8: Keep vs Optimize vs Cut Audit of Current OpenDive Code
Produce an explicit disposition table for every existing OpenDive module (`duplex_stream`, `aec_bridge`, `speech_branch`, `whisper_stt`, `moonshine_stt`, `smart_turn`, `tier0_fastpath`, `systemone_client`/`Kev-4B`, `ocu_client`, `playwright_client`, `visual_planner`, `visual_executor`, `native_actions`, `tab_switcher`, `hud_pill.js`, `sidecar.rs`, `panel_macos.rs`) classifying each as:
- **KEEP** (already solid)
- **REPLACE / RE-WIRE** (good idea, wrong runtime/implementation)
- **CUT FROM HOT PATH** (adds latency/complexity without earning its keep)

---

## 8. Expected Deliverables from the Research Agent

Do **not** start editing production code until you present a structured research report (saved to `docs/` and summarized concisely for Charley) containing:

1. **Executive Summary & Recommended "Snappy v2" Architecture Diagram** (end-to-end dataflow from mic/hotkey → action → HUD feedback, with exact ms budgets per stage).
2. **STT & Voice Deep-Dive Matrix** (comparing warm `whisper-server` GPU/CPU, `faster-whisper`, Parakeet-TDT ONNX, Moonshine streaming, cloud streaming, and lessons from Switchboard - with a clear #1 recommendation + fallback).
3. **Computer-Use Brain & Runtime Deep-Dive Matrix** (comparing persistent Codex session vs direct API `gpt-6.1-terra` vs `gemini-2.5-flash` vs Claude vs Planner+Local-Grounder hybrid, JPEG sizing, and multi-action batching).
4. **Browser + OS Execution Strategy** (real-browser extension / CDP vs UIA vs pure vision, DXGI capture, Windows `WS_EX_NOACTIVATE` focus-free overlay).
5. **Module-by-Module Keep / Re-wire / Cut Table** grounded in OpenDive's actual files.
6. **Phased Implementation & Benchmark Plan** - starting with a **measurable latency benchmark harness** so we verify every stage hits its ms target *before* shipping to Charley!
7. **2–4 Sharp Decisions for Charley** (e.g., GPU hardware check, push-to-talk vs toggle + `"thank you"` preference, subscription vs low-cost direct API vs local GPU tradeoff, optional browser extension opt-in).

---

## 9. Quick Verification Commands (For Reference)

```bash
# Fast full verification gate (lint + strict pyright + 309 tests + size/license/schema ratchets)
make -C /Users/charley/opendive check

# Inspect current OpenDive doctor output
uv --directory /Users/charley/opendive run opendive doctor
```
