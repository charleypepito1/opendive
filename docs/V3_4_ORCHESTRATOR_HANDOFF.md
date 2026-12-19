# OpenDive v3.4 - Orchestrator Execution Playbook & Handoff

**Baseline:** `main` @ `18a94a0` (code tag `v3.3.0-command-form-discourse` @ `55241f2`, **721 pytest + 4 cargo tests passing**, clean working tree).  
**Primary Source Docs (READ BOTH BEFORE STARTING):**
1. `docs/DEEP_RESEARCH_CONTEXT_V3_3.md` - Full current architecture, exact hardware rigs, and live macOS findings.
2. `docs/DEEP_RESEARCH_AUDIT_V3_3_REPORT.md` - Complete 262-source late-2026 technical audit (2,239 lines).
3. `docs/VOICE_DISCOURSE_TRIGGERS.md` - EN + `fr-CA` state-aware voice trigger spec.
4. `AGENTS.md` - Hard CI / Gate S invariants.

---

## 1. Non-Negotiable Orchestration & Owner Rules

1. **You are the Orchestrator.** Sequence sprints cleanly - **do NOT batch colliding edits**. Prefer **fewer, deeply competent agents with rich, exact context** over many thin agents.
2. **Worker Model Policy:**
   - **All engineering / Rust / Python / JS / testing workers:** Use **Gemini / Antigravity workers** (`invoke_subagent(TypeName="self", Model="inherit")`). **NEVER invoke Claude / Anthropic workers** (Charley's Claude subscription ended).
   - **All UI / visual / frontend look-and-feel decisions:** Consult **GPT-6.3 Astra** (`codex exec -m gpt-6.3-astra`) with full design context before coding any new HUD/Setup/Toast/Preview surface.
3. **Locked-In Visual Aesthetic (NEVER Violate):**
   - Monochrome Braun / Teenage Engineering palette: `#0c0c0c` obsidian, `#111111` charcoal, `#e8e6e3` warm bone, `#e0a33b` warm amber accent, `#f0705a` coral alert, `0px` corners, `Geist` + `Geist Mono`, GPT-6.3 Astra's **`01 - Bone Plate`** language.
   - **STRICTLY ZERO BLUE OR CYAN anywhere in the HUD** (enforced in `tests/unit/test_question_card_ui.py`).
4. **Structured User Questions (Switchboard):**
   - Whenever asking Charley structured choices, reply with a ```` ```ask ```` JSON block:
     `{"title":"...","questions":[{"question":"...","multi":false,"options":[{"label":"...","desc":"..."}]}]}`.
5. **Hard CI & Platform Invariants (`AGENTS.md`):**
   - Every Python/Rust source file **`<= 450` lines** soft (`<= 700` hard fail via `scripts/check_sizes.py`).
   - `apps/browser-extension/background.js` **`<= 380` lines** (enforced by `tests/unit/test_phase0_browser_hud_setup.py`) and passes `node --check`.
   - **Permissive licenses ONLY (MIT / Apache-2.0 / BSD):** Verified by `scripts/check_licenses.py`. **REJECTED:** `Qwen2.5-VL-3B`, `Holo1-3B` (Qwen Research License), `Llama 3.2/4`, `Gemma 3`, `LFM 2.5/3`, legacy AGPL OmniParser `icon_detect`, hosted `openwakeword.com` paid weights, CC-BY-4.0 weights (`Parakeet`, `Kyutai`), `torch`, `transformers`, `scipy`, `kokoro-onnx`.
   - **Verification gate after EVERY sprint:** `make check` + `cargo test --manifest-path apps/overlay-tauri/src-tauri/Cargo.toml` 100% green.
   - **macOS rebuild & install:** Whenever Rust or Swift changes, run `bash scripts/macos_install_app.sh` (builds release, bundles `opendive-apple-speech`, signs with persistent `"OpenDive Dev"` cert `46B90AFEDE8F098F9F34875A752C7CB30C824842`, installs `/Applications/OpenDive.app`, deletes duplicate build bundle so Screen Recording TCC persists).
   - **Brave extension sync:** Whenever `apps/browser-extension/*` changes, copy updated files to `/Users/charley/Downloads/OpenDive-Browser-Extension/`.

---

## 2. Exact Hardware & Verified Model Matrix

| Rig | Hardware | Verified Apache-2.0 / MIT Models | Constraints |
|---|---|---|---|
| **Rig A (MacBook Pro)** | Apple M1, **8 GB RAM**, macOS 26 Tahoe | STT: Apple Neural Engine (`DictationTranscriber` / `SFSpeechRecognizer` + `contextualStrings`); Tier-1 Form: **`Qwen3-1.7B`** (`~1.1 GB Q4_K_M`, `/no_think`) or **`Qwen3.5-2B`** (`~1.3 GB Q4`); Vision: Cloud fast fallback | `<= 750 MiB` audio RSS; `<= 1.5 GB` LLM RAM; 68 GB/s bandwidth → **must compress Layer-1 output to 6–10 tokens** (`~130–210 ms` decode!). Avoid Gemma 4 E2B (PLE blows to 3.1 GB). |
| **Rig B (Win11 PC)** | **RTX 2060 (6 GB VRAM, Turing `sm_75`)** + **64 GB DDR4** | STT: `whisper-server` CUDA (`large-v3-turbo-q5_0`, ~1.1 GB); Tier-1 Form: **`Qwen3-4B-Instruct-2507`** (`~2.5 GB Q4_K_M`, non-thinking only); Opt-in offline Vision: **`Qwen3-VL-2B-Instruct`** (`1.11 GB Q4_K_M`, ~2.9 GiB VRAM) | ~4.2 GB usable LLM VRAM beside Whisper; **NO BF16 Tensor Cores on Turing** (`-fa on` + FP16 + `q8_0` KV only); NEVER use DDR4-offloaded `Qwen3-30B-A3B` for interactive `< 150 ms` turns (10× prefill drop). |
| **Cloud Fast Vision** | Stateless HTTP/2 keep-alive (NO Gemini Live for tool-calling!) | Primary: **`gemini-2.5-flash-lite`** (`thinkingBudget: 0`, `0.29–0.42 s` TTFT); Escalation: **`gemini-3-flash`** (`thinkingLevel: "minimal"`, `media_resolution: "medium"`) | **NEVER** pass both `thinkingBudget` and `thinkingLevel` (HTTP 400). JPEG Q72–75, 1024 px longest edge, Hybrid Set-of-Mark (`{"m":14}` or `{"xy":[x,y]}`). |

---

## 3. Already-Solved Audit Items (Do NOT Redo)

Already shipped and unit-tested in `v3.0–v3.3`:
- CSWSH exact `Origin` + `Host` + 256-bit `0600` pairing token + pinned manifest `"key"` + unified `.env` token path (`browser_bridge.py`, `lib.rs`).
- React native prototype setter + `execCommand('insertText')` + rAF readback (`dom_pin.js`).
- macOS `<= 16`-unit `CGEvent` chunking + private source + `0.0 s` suppression + `0x4F444956` tag (`macos_input.py`).
- Win32 `SendInput` UTF-16 surrogate pairs + UIPI process token integrity check (`windows_input.py`).
- Win11 `DWMWA_EXTENDED_FRAME_BOUNDS` + `R16G16B16A16Float` HDR flag (`capture_win.rs`).
- Initial `CommandForm`, `form_executor.py`, `discourse_triggers.py`, and Brave `list_tabs` / `close_other_tabs`.

---

## 4. Sequenced `v3.4` Execution Sprints (Execute In Order)

### Sprint 1 - Sub-Second Speed & Accuracy Core (macOS + Cross-Platform)
Run sequentially with 2 deeply competent Gemini workers (verify `make check` after each!):

1. **Worker 1A - Compact 6–10 Token `CommandForm`, Indirect Prompt Injection Fence & `< 1 s` Cloud Vision:**
   - Upgrade `command_form_filler.py`:
     - Support compact wire schema (`{"a":..., "r":..., "t":..., "w":...}`) expanded into full frozen `CommandForm` so M1 decode drops from ~630 ms → `~130–210 ms`.
     - Update preferred local Ollama/`llama-server` model priority to `qwen3:1.7b`, `qwen3.5:2b`, `qwen3:4b`, `qwen2.5:1.5b`, `qwen2.5:3b` with explicit `/no_think` / `think: false`.
     - Strictly delimit untrusted DOM/AX/tab text (`<untrusted_screen_context>...</untrusted_screen_context>`) from system instructions to defend against indirect prompt injection.
   - Upgrade cloud fast Vision (`packages/mcp_agents/src/opendive_mcp/byom.py` + `visual_planner.py` + `vision_helpers.py`):
     - Add first-class `gemini-2.5-flash-lite` (`thinkingBudget: 0`) and `gemini-3-flash` (`thinkingLevel: "minimal"`, `media_resolution: "medium"`, strictly mutually exclusive!) over persistent HTTP/2 `httpx.AsyncClient`.
     - Use JPEG Q72–75 at 1024 px longest edge (768 px compact dialogs).
     - Add Hybrid Set-of-Mark (SoM) marker overlay rendering (`{"m":14}` marker hit + `{"xy":[x,y]}` normalized `[0, 1000]` escape hatch) when AX/DOM rectangles are available.
   - Full unit tests (`make check` green).

2. **Worker 1B - Shadow-DOM + Occlusion Browser Map, WebMCP Tier-0 & Bilingual STT Phonetic/Context Biasing:**
   - Upgrade `apps/browser-extension/dom_pin.js` + `background.js` (keep `background.js <= 380` lines!):
     - Walk open `shadowRoot` (`ytd-*` YouTube components), same-origin iframes, and `contenteditable` roots with `isParentHighlighted` dedupe.
     - Run center-point `document.elementsFromPoint(cx, cy)` occlusion hit-testing so hidden controls behind modals/sticky bars are dropped.
     - Include ARIA states (`checked`/`selected`/`expanded`), scrollable containers (`[@scroll:feed 24%]`), Browser-Use `*NEW*` delta markers, and `navigator.modelContext` (WebMCP) Tier-0 tool discovery.
     - Serialize compactly (`<= 650` tokens, 55–65 ranked elements: `#14 btn "Subscribe" [sel=0] (780,420)`).
   - Upgrade bilingual STT robustness:
     - `apps/overlay-tauri/src-tauri/apple_speech_helper.swift` + `packages/audio_engine/src/opendive_audio/apple_speech_stt.py`: wire `req.contextualStrings` (~100 dynamic phrases from open Brave tabs + installed apps + bookmarks like `x.com`, `GitHub`, `Brave`, `Discord`).
     - `packages/audio_engine/src/opendive_audio/whisper_stt.py`: send dynamic sentence-framed `initial_prompt` (`<= 180` tokens) + `no_context=true`.
     - New `packages/router_safety/src/opendive_router/phonetic_slot.py` (`<= 250` lines): EN/`fr-CA` spoken self-repair stripping (`"wait no"`, `"I mean"`, `"pardon"`, `"euh non"`, `"plutôt"`) + slot-scoped Double Metaphone & lightweight French/Franglais phonetic matcher ONLY inside `target_domain`/`target_app`/`target_tab` (fixing `"eggs.com"` → `x.com` with `>= 0.84` similarity, `>= 0.12` margin, and zero freeform query hijacking!).
   - Full unit + Node.js tests (`make check` green), rebuild signed macOS app (`scripts/macos_install_app.sh`), sync Downloads extension.

### Sprint 2 - Windows 11 RTX 2060 (`sm_75`) Pre-Flight Hardening
1 deeply competent Gemini worker (`make check` + `cargo test` green):
- `apps/overlay-tauri/src-tauri/src/capture_win.rs`: verify `PerMonitorV2` DPI awareness, add Reinhard/ITU-R BT.2390 HDR→SDR tone-mapping when `R16G16B16A16Float` is active, add `150 ms` WGC static-frame timeout fallback, and verify elevation/UIPI token check emits explicit `PERM_DENIED` instead of black frames.
- `apps/overlay-tauri/src-tauri/src/uia_win.rs`: tighten `IUIAutomation2` to `ConnectionTimeout = 500 ms` / `TransactionTimeout = 1200 ms`, replace unbounded `FindAll` with depth-bounded `TreeWalker` (`depth <= 14`, `<= 250` nodes) + skeleton-first Electron pruning (`> 120` controls → landmark skeleton first) behind a `400 ms` Rust watchdog.
- `packages/daemon/src/opendive_daemon/local_llm_manager.py`, `whisper_installer.py`, `scripts/install_whisper_windows.ps1`: implement `CUDA 13 (driver 580+) → CUDA 12.6 (sm_75, driver 525+) → Vulkan → CPU` runtime probing, enforce `-fa on` + FP16 + `q8_0` KV cache (NEVER BF16 on Turing `sm_75`!).
- `apps/overlay-tauri/src-tauri/src/lib.rs` + `packages/shared_protocol/src/opendive_protocol/config.py`: switch Windows default hotkey from `Ctrl+Space` → `Win+Alt+Space` (avoiding PowerToys Peek / VS Code / Excel / IME collisions) + validate `RegisterHotKey` on startup and emit a conflict warning event to the HUD.

### Sprint 3 - Hands-Free Mid-Execution Voice, Transactional Undo, Personal Macros & Astra UI Polish
1. **Consult GPT-6.3 Astra first (`codex exec -m gpt-6.3-astra`)** on visual specs for:
   - Subtle 180 ms Pre-Click Target Preview ring (non-focus-stealing click-through overlay, warm bone/amber, zero blue)
   - Bone Plate Macro Suggestion Toast (`"Save as instant voice shortcut?"`)
   - Hotkey Conflict Banner & Undo confirmation pill
2. **Worker 3A - Hands-Free `EXECUTING`-Only Interrupt Gate:**
   - Open mic strictly during `state == EXECUTING` (drop immediately on `IDLE`, `PAUSED`, or active external call detected via macOS 26 `kAudioProcessPropertyIsRunning` → 50 ms debounced `IsRunningInput` read / Windows WASAPI `eCapture` `AudioSessionStateActive`).
   - Avoid macOS `VoiceProcessingIO`; pin capture to built-in/wired mic whenever Bluetooth A2DP playback is active; apply WebRTC AEC3 + ERLE playback-energy guard; stream into warm Apple Speech on macOS 26 or Silero VAD v6 + local self-trained Apache-2.0 KWS hook on Win11.
3. **Worker 3B - 10-Step Transactional Undo Stack, Auto-Suggested Personal Macros & Astra UI Implementation:**
   - New `packages/daemon/src/opendive_daemon/undo_stack.py` (`<= 220` lines): 10-step ring buffer of OpenDive's own actions (`"undo that"` / `"annule ça"` → reopen closed tab, `history.back()`, `execCommand('undo')`/`Cmd+Z`/`Ctrl+Z`).
   - New `packages/daemon/src/opendive_daemon/macro_learner.py` (`<= 250` lines): local SQLite log of `(app/domain, normalized_intent, action_chain)`; after 3 identical repeats, emits macro-suggestion toast event that compiles on 1 click/voice `"yes"` into a `< 5 ms` deterministic macro in `macros.toml`.
   - Ship Astra-approved zero-blue HUD surfaces + tests (`make check` + `cargo test` green), rebuild signed `OpenDive.app`, tag **`v3.4.0`**, and push to `origin/main`!
