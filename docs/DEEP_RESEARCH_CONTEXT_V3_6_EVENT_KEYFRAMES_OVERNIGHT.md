# OpenDive `v3.6` - Full Project Context, Deep Research Brief & Overnight Orchestrator Plan Request

**Prepared:** 2026-12-18  
**Repository:** `opendive` (`https://github.com/charleypepito1/opendive.git`, `main` @ `9f8c987`, tag `v3.5.0`)  
**Current Verification Gate:** `make check` green (**854 pytest passed**, `ruff` 0 errors, `pyright` 0 errors, `check_sizes.py` OK, `check_licenses.py` OK, `WsEnvelope v1.0` schema synced) + `cargo test` green (**7/7 passed**).  
**Target Research Engine:** Carbon Deep Research  
**Intended Consumer of Your Output:** An **autonomous Overnight Antigravity Orchestrator** running on Charley's Mac that will execute your resulting blueprint sprint-by-sprint overnight using **parallel Gemini coding workers (never Claude)**, consulting **GPT-6.3 Astra** for any HUD/UI work, and verifying `make check` + `cargo test` green after every single sprint!

---

## 1. Complete Project Context (Assume Zero Prior Memory)

### What OpenDive Is
**OpenDive** is an open-source, cross-platform (**Windows 11 + macOS Apple Silicon + Linux**) voice, gesture (double-clap), and typed desktop/browser computer-use agent built to rival and beat **OpenAI Skydive** and **Freefall** - faster, local-first, private, bilingual (**English + Québec French `fr-CA` / Franglais**), and BYOM (zero vendor lock-in).

### Exact Target Hardware (Charley's Real Machines)
| Machine | Specs | Constraints & Runtime Reality |
|---|---|---|
| **Rig A (macOS)** | **Apple M1, 8 GB Unified RAM**, macOS 26 Tahoe | Tight `8 GB` unified RAM (`<= 750 MiB` audio RSS ceiling), battery-sensitive when unplugged. Uses native Apple Speech (`20–55 ms`) + local `1.7B–2B` text router (`Qwen3-1.7B`), cloud Vision fallback (`gemini-2.5-flash-lite` / `gemini-3-flash` / Codex `gpt-6.1-terra`). |
| **Rig B (Windows 11)** | **NVIDIA RTX 2060 (6 GB VRAM, Turing `sm_75`)** + **64 GB DDR4 RAM** (models on `E:\OpenDive\models`; `C:` drive has only ~5 GB free) | Keeps `whisper-server.exe` CUDA 12.4 (`large-v3-turbo-q5_0`, ~1.1 GB VRAM, `385–508 ms`, Flash Attention ON) + local `Qwen3-4B` (`-ctk q8_0 -ctv q8_0`, ~2.5 GB VRAM) resident in 6 GB VRAM; 64 GB DDR4 supports idle CPU `Qwen3-30B-A3B` (`--n-gpu-layers 0`). |

### Hard Non-Negotiable Engineering Invariants (Gate S - Enforced by CI)
1. **Permissive Licenses ONLY:** MIT / Apache-2.0 / BSD strictly enforced by `scripts/check_licenses.py`. **BANNED:** `torch`, `transformers`, `scipy`, `kokoro-onnx` (pulls GPLv3 `phonemizer`/`espeakng-loader`), GPL, AGPL (e.g., Ultralytics YOLOv8), CPML, CC-BY-NC, CC-BY-4.0 weights. (`onnxruntime` MIT + Microsoft July 2026 `icon_detect_v3` YOLOv9-E MIT are explicitly ALLOWED; proprietary models like `Blink-4.3M` are strictly BYO user-supplied plugins, never bundled!)
2. **File Modularity Ratchet:** Every source file MUST stay `<= 450` lines soft target (`<= 700` hard fail; `apps/browser-extension/background.js <= 380` and `dom_pin.js <= 380`).
3. **Zero Anthropic / Claude Dependency:** Must work 100% with local open-weights models (`Qwen3` Apache-2.0), Google Gemini (`gemini-2.5-flash-lite` / `gemini-3-flash`), and/or OpenAI Codex CLI (`gpt-6.1-terra`).
4. **Zero Disk Persistence of Raw Screenshots & Strict Privacy:** Screenshots live strictly in RAM (`BytesIO` / `PIL.Image`), never written to disk unless explicit debug flag. `Blindfold` (password managers, Incognito/InPrivate, banking/auth URLs, password inputs) must purge/block capture immediately (unless user explicitly opted into BYO local ONNX pixel redaction and weights are loaded & verified).
5. **Zero Keylogging:** Any passive OS keyboard hook MUST inspect ONLY non-sensitive navigation/modifier chords (`F`, `Esc`, `Cmd+Tab`, `Alt+Tab`, `Ctrl+K`, etc.) - NEVER record or log alphanumeric typing!
6. **Zero-Blue Bone Plate Aesthetic (GPT-6.3 Astra):** Any UI/HUD surface must follow Braun / Teenage Engineering `01 - Bone Plate` (`#0c0c0c`, `#111111`, `#e8e6e3`, `#e0a33b`, `#f0705a`, `0px` corners, `Geist` + `Geist Mono`, **STRICTLY ZERO BLUE OR CYAN**).

### Complete Shipped Repository Map (`v3.5.0` GA @ `9f8c987`)
| Package / App | Key Shipped Modules & Capabilities |
|---|---|
| `packages/shared_protocol/` | Frozen Pydantic v2 (`extra="forbid"`) `WsEnvelope v1.0` (`events.py`, `actions.py`, `systemone.py`, `config.py`, `command_form.py`) + auto-exported `schemas/ws_events.schema.json`. Includes `SkillProposalEvent`, `SkillDecisionEvent`, `MacroSuggestionEvent`, `UndoResultEvent`, `OverlayHighlightEvent` (`style="preview"`), and BYO `visual_redactor` config fields. |
| `packages/os_adapters/` | `macos.py` + `macos_input.py` (AXUIElement + tagged `CGEvent`), `windows.py` + `windows_apps.py` (Start Menu + Desktop + `%LOCALAPPDATA%` Squirrel/Discord discovery + `ensure_windows_dpi_aware()` PerMonitorV2) + `windows_input.py` (UTF-16 surrogate `SendInput` + UIPI token check), `native_actions.py` (tagged Win32/macOS click/move/scroll/hotkey), `win_native_rpc.py`, `tab_switcher.py`, `app_index.py`. |
| `packages/audio_engine/` | Full-duplex `sounddevice` + split `pywebrtc-audio` AEC3/HPF pre-fork, 1D YAMNet clap FSM, Silero VAD v6.3 + Smart Turn v3.2 int8 + Moonshine `.ort`, direct ORT Kokoro-82M int8, native macOS `apple_speech_stt.py` (`20–55 ms` + `SFCustomLanguageModelData` X-SAMPA spec builder), Windows CUDA `warm_stt.py` (`whisper-server.exe` `385–508 ms`) + `whisper_stt.py` (`< 25`-token foreground glossary, `--max-context 0`), `call_detector.py` + `exec_interrupt.py` (`EXECUTING`-only hands-free voice interrupt gate). |
| `packages/router_safety/` | `tier0_fastpath.py`, `parametric_fastpath.py`, `tier0_bilingual.py`, `discourse_triggers.py` (EN/`fr-CA` lead-ins, ordinals `"yeah the first one"`, repairs), `phonetic_slot.py`, `phonetic_bilingual.py` (EN Metaphone + pure-Python `fr-CA` key + `aliases.toml`), `command_form_filler.py` + `command_form_compact.py` (6–10 tok wire schema), `gbnf_grammar.py` (flat Layer 1 target-ID GBNF + KV-prefix verifier), `skill_schema.py` (CaMeL closed-enum schemas), `bandit_router.py` (`experience.sqlite3` WAL + deterministic `Wilson-UCB` + decayed Wilson auto-rollback), `gepa_compiler.py` (offline `<= 320`-tok Pareto compiler), `safety_gate.py` (Blindfold + fail-closed BYO redactor relaxation), `state_machine.py` (7-state FSM incl. `HELD`). |
| `packages/mcp_agents/` | `fast_vision.py` (native Gemini `thinkingBudget:0` / `thinkingLevel:minimal`, JPEG Q74, Hybrid SoM `{"m": id}`/`{"xy": [x,y]}`), `visual_planner.py`, `vision_tier3.py`, `vision_helpers.py`, `visual_redactor.py` (RAM-only BYO ONNX `#0c0c0c` pixel redactor), `codex_app_server.py`, `byom.py`, `mouse_guard.py` + `mouse_hook.py` (real passive Win32 `WH_MOUSE_LL` + `WH_KEYBOARD_LL` & macOS `CGEventTap` + synthetic re-anchoring), `ocu_client.py`, `playwright_client.py`. |
| `packages/daemon/` | `headless.py`, `headless_dispatch.py`, `form_executor.py`, `agent_loop.py`, `visual_executor.py` (causal `pre_app -> post_app` focus tracking, 2×2 native recrop, ROI ChangeGate), `speculative_capture.py` (trigger-time RAM prefetch + exact `rgb_img.width / b.width` scale), `verification.py` (`OutcomeLedger`, `WhylineLog`, `VERIFIED_WEBMCP_RETURN`), `control_plane.py` (monotonic `(task_id, epoch)` `ActuatorGate`), `undo_stack.py`, `macro_learner.py`, `triage_gate.py` (Class A/B quarantine + CaMeL taint stripper), `override_compiler.py` (12 s modifier-chord compiler), `shadow_replay.py` (64-ep ring buffer + atomic TOML revisions), `idle_reflector.py`, `mog_grounder.py` (MIT `icon_detect_v3` ONNX + Zero-Blue Bone Plate SoM), `skills_cli.py`, `browser_bridge.py`, `setup_wizard.py` + `user_config.py`, `runner.py`, `ws_server.py`. |
| `apps/overlay-tauri/` | Rust Tauri v2 two-window non-activating shell (`overlay-canvas` + `hud-pill`, `canBecomeKey=false`), `capture_win.rs` (PerMonitorV2 WGC + BT.2390/Reinhard HDR + UIPI token check + WIC JPEG), `uia_win.rs` (bounded BFS `ControlViewWalker`), `setup.rs` + `setup.html`/`setup.js` (PC hardware scan + BYO redactor toggle), Bone Plate UI (`hud_pill.js`, `v34_surfaces.js` with `#skill-toast`, `#macro-toast`, `#hotkey-banner`, `#undo-pill`, `overlay_canvas.js` 180 ms Pre-Click Target Preview). |
| `apps/browser-extension/` | Pure JS MV3 extension (`background.js`, `dom_pin.js`, `dom_map.js` Shadow DOM + WebMCP, `webmcp_cache.js` `waitForToolsUntil`/`toolchange` SPA cache + safe declarative DOM macros). |

---

## 2. The `v3.6` Vision: Event-Driven Visual Memory + Pre-Grounded Spatial Awareness (Without 1 FPS Cloud Streaming)

### Charley's Core Insight
We want OpenDive to feel like it has **instant, continuous visual awareness** (like OpenAI Skydive / Gemini Live "watching your screen") - **without** the terrible cost, battery drain, and privacy leak of streaming 1 FPS video to a cloud VLM while you passively watch YouTube!

**The Hypothesis to Research & Architect:**
Instead of constant timer-based 1 FPS capture, use an **Event-Driven RAM-Only Keyframe Ring Buffer + Local Pre-Grounding Engine**:
1. **Event-Triggered Capture (Zero Waste During Passive Video Playback):**
   - While watching a YouTube video or reading passively: **0 user actions -> 0 captures -> 0% CPU/GPU/cloud cost**.
   - The moment a meaningful **state-change event** occurs - e.g., user presses a non-typing UI key (`F` exiting fullscreen, `Esc`, `Enter`, `Tab`, `Cmd/Alt+Tab`, `Cmd/Ctrl+L/T/W`), clicks the mouse, switches foreground window/app, or navigates/mutates a browser tab - wait a short **settle debounce** (~180–250 ms) and snap **1 lightweight frame into RAM** (strictly deduplicated via fast perceptual hash / low-res MAD so unchanged screens are dropped immediately!).
2. **Tiny RAM-Only Temporal Ring Buffer (e.g., 5–8 Keyframes, `<= 1.5–2.5 MB` RAM):**
   - Stores `{timestamp, trigger_event, app_id, window_title, etld_plus_1, jpeg_or_pil_img, optional_mog_marks, optional_dom_summary}` strictly in RAM (NEVER disk!).
   - Immediately **purged/zeroed in RAM** if `Blindfold` triggers (password manager, Incognito/InPrivate, password input, banking URL) unless user explicitly opted into BYO local ONNX pixel redaction (`visual_redactor.py`, already shipped!).
   - **Auto-pauses** during fullscreen exclusive games (DirectX/Vulkan/Metal) or when macOS is on low battery (`< 20%`) so gaming FPS and laptop battery are NEVER impacted!
3. **Zero-Latency Pre-Grounded Readiness + Temporal Multi-Frame Vision:**
   - **Before you even press the hotkey:** the latest settled keyframe + optional `< 40 ms` local MIT `icon_detect_v3` Set-of-Mark boxes / DOM map are ALREADY warm in RAM → **0 ms capture wait** when you speak!
   - **Temporal multi-frame reasoning ("what just happened?"):** When the user uses temporal references (*"what error just flashed?"*, *"click the button that was just there"*, *"go back to what I was watching a second ago"*, *"what changed?"*), OpenDive automatically selects the last **2–3 distinct keyframes `[T-2, T-1, NOW]`** (delta-compressed / JPEG Q70 `768px`–`1024px`) and passes them in one native multi-image call to `gemini-2.5-flash-lite` / `gemini-3-flash` / Codex!
4. **Live End-to-End Wiring of `v3.5.0` Modules (Completing the Loop Overnight!):**
   - In `v3.5.0`, we built and unit-tested `bandit_router.py`, `triage_gate.py`, `override_compiler.py`, `shadow_replay.py`, `phonetic_bilingual.py`, `idle_reflector.py`, `mog_grounder.py`, and `#skill-toast` as clean modular building blocks (`854` tests green!).
   - In `v3.6` overnight, we should ALSO wire them **live end-to-end** into `HeadlessDaemon`, `LiveAgentLoop`, `VisualActionExecutor`, `ws_server.py`, and `runner.py` (while keeping every file `<= 450` lines via clean controller helpers!) so Charley immediately experiences live learning, live `#skill-toast` proposals, live `Wilson-UCB` tier selection, live MoG Set-of-Mark clicking, AND live event-driven keyframe memory!

---

## 3. Six Deep Research Questions to Answer Rigorously

1. **Event-Driven Keyframe Triggers (macOS 26 Tahoe + Windows 11 + MV3 Browser):**
   - What is the lowest-overhead, zero-keylogging OS event set for **Windows 11** (`SetWinEventHook(EVENT_SYSTEM_FOREGROUND, EVENT_OBJECT_LOCATIONCHANGE?)`, `WH_MOUSE_LL` `WM_LBUTTONUP`, non-typing navigation chords/keys like `F`/`Esc`/`Enter`/`Tab` ONLY when NOT inside a text input / `IUIAutomationValuePattern`!) and **macOS 26 Tahoe** (`NSWorkspaceDidActivateApplicationNotification`, passive `CGEventTap` mouse-up + non-typing keys, ScreenCaptureKit)?
   - How do we detect **"user is typing prose in a text field"** vs **"user pressed `F` on YouTube to exit fullscreen"** WITHOUT keylogging (e.g., checking focused AX/UIA control role != `Edit`/`TextField`/`TextArea`/`Document`, plus a `>= 250 ms` debounce + max rate cap of `<= 1 frame / 500 ms`)?
   - How do we detect **fullscreen DirectX/Vulkan/Metal games** on Windows (`SHQueryUserNotificationState` `QUNS_RUNNING_D3D_FULL_SCREEN` / `QUNS_BUSY`) and macOS (`CGWindowList` / display capture check) so the passive capture loop sleeps at 0% overhead during gaming?

2. **Perceptual Deduplication, Debounce Timing & RAM Budget (`<= 2 MB` on 8 GB M1):**
   - What is the optimal settle debounce (`180–300 ms` after click/key/app-switch) + **second-beat capture** for slow animations/page loads (e.g., capture at `t+220 ms`, and if MAD vs previous > threshold, optional follow-up at `t+900 ms`)?
   - What fast pure-NumPy/PIL deduplicator (`32×32` grayscale MAD or `dHash` Hamming distance in `< 0.5 ms`) best avoids storing duplicate frames during scrolling/hovering/video playback while catching genuine UI transitions (modals, toasts, page changes, exiting fullscreen)?
   - Should the ring buffer store compressed in-RAM JPEG Q74 bytes (~40–80 KB/frame × 6 frames = ~360 KB total!) rather than raw uncompressed RGB `PIL.Image` (~6 MB/frame × 6 = 36 MB!) to protect Rig A's 8 GB M1 RAM?

3. **Pre-Grounding Strategy & Zero-Latency Handoff (`speculative_capture.py` Upgrade):**
   - Compare (a) **Lazy local pre-grounding** (store compressed JPEG in ring buffer on event; run MIT `icon_detect_v3` ONNX + DOM snapshot on trigger onset while user speaks) vs. (b) **Eager pre-grounding** (run `icon_detect_v3` on every settled keyframe). Which gives the best latency vs. battery/thermal trade-off on 8 GB M1 vs. RTX 2060?
   - How should `keyframe_ring.py` replace/upgrade `SpeculativeCaptureBuffer` so `VisualActionExecutor` gets an instant `0 ms` frame when the latest ring keyframe is `< 1.5 s` old and matches the active app/window, falling back to live capture only if stale?

4. **Multi-Frame Temporal Vision Grounding (`[T-2, T-1, NOW]`):**
   - When a user says *"what error just popped up?"*, *"click the button that was there a second ago"*, or *"what changed?"*, what exact bilingual (EN + `fr-CA`) deterministic temporal-cue detector should trigger multi-frame mode (`2–3` keyframes) vs. single-frame mode (`1` keyframe)?
   - What exact Gemini (`gemini-2.5-flash-lite` / `gemini-3-flash` with `mediaResolution: "LOW"` for historical frames `[T-2, T-1]` and `"MEDIUM"` for `NOW`!) and OpenAI Codex multi-image wire formatting maximizes temporal comprehension while keeping latency `< 1.2 s` and token cost minimal?

5. **Comparing Event-Driven Keyframes vs. Continuous Video / Gemini Live / OpenAI Realtime:**
   - Give an honest architectural comparison: when should OpenDive stay in **Event-Driven Keyframe Mode (default)** vs. an optional **Live Watch Mode** (`1 FPS` WebSocket stream to Gemini Live API - note we ALREADY have `packages/mcp_agents/src/opendive_mcp/gemini_live_client.py`!)?
   - Can the Event-Driven Keyframe Ring Buffer also serve as the **smart frame-gating front-end** for `gemini_live_client.py` (only pushing frames to Gemini Live when visual MAD/dHash changes > threshold, cutting Live video token burn by 70–90% during static screens)?

6. **End-to-End Live Wiring of `v3.5.0` Self-Improvement + `v3.6` Keyframe Ring (Zero File-Bloat Design):**
   - Because `headless.py`, `agent_loop.py`, `visual_executor.py`, and `ws_server.py` are already near the `450`-line limit, design the exact **clean facade/controller wiring modules** (`learning_runtime.py` `<= 320` lines, `keyframe_ring.py` `<= 280` lines, `keyframe_watcher.py` `<= 280` lines, `temporal_vision.py` `<= 220` lines) so wiring BOTH `v3.5.0` learning AND `v3.6` event-driven keyframes touches only `<= 10–15` lines in existing orchestrators!

---

## 4. Required Output Format - Overnight Autonomous Orchestrator Blueprint

**CRITICAL:** Your report will be handed directly to our **Antigravity Orchestrator** to execute **autonomously overnight** while Charley sleeps. Please format the final section as a crisp, unambiguous **Overnight Execution Handoff Spec** containing:

1. **Executive Architectural Verdict** (Event-Driven Keyframes vs. 1 FPS vs. Gemini Live smart-gated streaming; exact latency, RAM, and battery numbers for M1 8 GB and Win11 RTX 2060).
2. **Exact Module Map & File-Size Budget** (every new/modified file listed with exact path, responsibility, and target line count strictly `<= 450` lines).
3. **Exact Schemas, Constants & Algorithms** (ring buffer capacity, JPEG Q74 RAM storage math, `dHash`/MAD thresholds, settle debounce + gaming/battery/Blindfold pause logic, non-typing key heuristic, multi-frame `[T-2, T-1, NOW]` Gemini `mediaResolution` payload, and `learning_runtime.py` live wiring contract).
4. **Overnight Sprint Plan (Sprints 1–3, Parallel Gemini Worker Packets):**
   - For each sprint, split cleanly into **disjoint Worker A and Worker B file ownership** (zero overlapping file edits so two Gemini workers can run in parallel safely!).
   - Include exact **unit test & mock requirements** (isolated `tmp_path`, UTF-8 stdin Node tests for Windows compatibility, zero real-HOME/real-OS side effects).
   - Specify whether any HUD/UI change is needed (if so, note that the Orchestrator will consult **GPT-6.3 Astra** for Zero-Blue Bone Plate spec first).
   - End every sprint with the hard verification gate: `make check` (`ruff`, `pyright`, `pytest`, `check_sizes`, `check_licenses`, `export_schema --check`) + `cargo test --manifest-path apps/overlay-tauri/src-tauri/Cargo.toml` green before committing & pushing to `origin/main` and tagging `v3.6.0`!
