# OpenDive - Full Project Context & Deep Research Audit Brief (`v3.3.0`)

**Prepared:** 2026-12-17  
**Repository:** `opendive` (`main` @ commit `55241f2`, tag `v3.3.0-command-form-discourse`)  
**Verification Gate:** `make check` green - **721 pytest passed**, **4 Rust `cargo test` passed**, `ruff` 0 errors, `pyright` 0 errors, `check_sizes.py` OK, `check_licenses.py` OK, `WsEnvelope v1.0` JSON Schema synced.  
**Purpose of This Document:** Give an external Deep Research pass complete, brutally honest context on OpenDive's architecture, exact shipped capabilities, real-world live-testing discoveries (Dec 16–17, 2026), exact target hardware, and open engineering/product questions so we can identify blind spots, better models, or architectural upgrades we missed.

---

## 1. Product Thesis & Hard Engineering Invariants

**What OpenDive is:** An open-source, cross-platform (**Windows 11 + macOS Apple Silicon + Linux**) voice, gesture, and typed desktop/browser computer-use agent built to compete with **OpenAI Skydive** and **Freefall** - faster, private, local-first, bilingual (**English + Québec French `fr-CA` / Franglais**), and zero vendor lock-in (**BYOM**).

**Why we don't want "just a wrapper around GPT Vision":**
- If every command sends a screenshot to a cloud VLM at 3–5 s/step, it burns user subscription caps/API bills and feels no better than Skydive.
- **Target split:** **80–90% of everyday commands finish in `< 250–350 ms` for `$0` locally** (deterministic Layer 0 + fast local text-only `CommandForm` + pinned MV3 Browser DOM bridge + native Windows UIA / macOS AX), escalating to a Vision model **only** on genuinely visual/spatial/unfamiliar tasks.

**Hard CI-Enforced Invariants (`AGENTS.md` / Gate S):**
1. **Permissive licenses ONLY:** Apache-2.0 / MIT / BSD strictly enforced by `scripts/check_licenses.py` (including SHA-256 pinned model downloads). **BANNED:** `torch`, `transformers`, `scipy` (+82 MB RSS), `kokoro-onnx` (pulls GPLv3+ `phonemizer`/`espeakng-loader`), AGPL, GPL, CPML, CC-BY-NC, and CC-BY-4.0 weights (e.g., Parakeet TDT v3 / Kyutai STT are outside the strict MIT/Apache-2.0 allowlist).
2. **Modularity ratchet:** Every source file `<= 450` lines soft target (`<= 700` hard fail, enforced by `scripts/check_sizes.py`; `apps/browser-extension/background.js <= 380`).
3. **Audio RSS ceiling:** `<= 750 MiB` on an 8 GB M1 MacBook Pro.
4. **Safety & Privacy:** All models are untrusted proposers. Deterministic Python/Rust/extension code enforces Blindfold (password managers, Incognito/InPrivate, banking/auth URLs, password inputs), monotonic `(task_id, epoch)` execution tokens, latched `HOLD` soft takeover, one-use epoch-bound RED approvals, and `mic_only_on_trigger` default privacy.
5. **AI Provider Reality:** Owner has ChatGPT subscription (`codex app-server` CLI auth), Gemini / Google access, and local Ollama/`llama-server` - **no Anthropic/Claude subscription**. All routing/fallbacks must work without Claude.

---

## 2. Exact Target Hardware (Charley's Real Machines)

| Machine | Specs | Role & Constraints |
|---|---|---|
| **MacBook Pro (Primary Live-Test Machine so far)** | **Apple M1, 8 GB Unified RAM**, macOS 26 Tahoe | Tight RAM budget (`8 GB` total). Native Apple Speech Neural Engine (`20–55 ms`) + local `1.5B` text router (~1 GB) work great; local 7B VLMs would swap/thrash. Cloud Vision fallback makes sense here. |
| **Windows 11 Desktop PC (Not Live-Tested Yet)** | **NVIDIA RTX 2060 (6 GB VRAM, Turing CC 7.5)** + **64 GB DDR4 RAM** | ~4.8–5.0 GB free VRAM (~336 GB/s GDDR6) + huge 64 GB DDR4 (~40–50 GB/s). Can keep `whisper-server` CUDA (`large-v3-turbo-q5_0`, ~1.1 GB) + `Qwen2.5-3B` CommandForm (~2.2 GB) resident in VRAM (~3.3 GB total) for `< 350 ms` $0 local execution; 64 GB DDR4 also enables sparse MoE (`Qwen3-30B-A3B`) or partial-offload 7B Vision (~3–4.5 s). |

---

## 3. Current Shipped Architecture (`v3.3.0-command-form-discourse`)

### A. Monorepo Map (5 Python Packages + Rust Tauri v2 Shell + MV3 Browser Extension)

1. **`packages/shared_protocol/`** - Frozen Pydantic v2 (`extra="forbid"`) contracts + JSON Schema export:
   - `events.py`: `WsEnvelope v1.0` events (`state_changed`, `status_update`, `transcript_update`, `action_result`, `overlay_highlight`, `confirm_request`, `plan_card`, `hold_state`, `question_card`, `a2ui_card`, `runtime_settings`, `mode_changed`).
   - `actions.py`, `systemone.py`, `config.py`.
   - `command_form.py` **(NEW in v3.3.0)**: Frozen `CommandForm` (`utterance`, `window`, `must_be_visible`, `action` [19 actions], `target`, `method` [`browser_bridge | os_adapter | vision | qa | control`], `params`, `confidence`, `filled_by`, `missing_info`, `question_options`, `risk`, `summary`).

2. **`packages/os_adapters/`** - Cross-platform OS actuation & non-clobbering text injection:
   - `macos.py` + `macos_input.py`: `AXUIElement` (`kAXSelectedTextAttribute` / `kAXValueAttribute`) → chunked `CGEventKeyboardSetUnicodeString` (`<= 16` UTF-16 units, private `CGEventSource`, `0.0s` suppression, `userData = 0x4F444956`), `open_url` / `open_app` / `focus_app` with automatic LaunchServices default-browser resolution + `open -b` + AppleScript `activate` & window unminimize (`tab_switcher.py`).
   - `windows.py` + `windows_input.py` + `win_native_rpc.py`: Win11 UIA ValuePattern/LegacyIAccessible → `SendInput` `KEYEVENTF_UNICODE` UTF-16 surrogate pairs `[high_down, low_down, high_up, low_up]` + UIPI process token integrity pre-check (`no_permission` on elevated targets) + loopback bearer HTTP RPC client to Tauri's Rust native worker.
   - `native_actions.py`: `click_point`, `move_pointer`, `press_hotkey`, `scroll_with_focus_restore` (auto-centers scroll cursor out of top chrome/Dock/edges and escapes left sidebar after sidebar clicks).
   - `linux.py`, `app_index.py` (`rapidfuzz`).

3. **`packages/audio_engine/`** - Low-RSS full-duplex audio & multi-backend STT:
   - `duplex_stream.py` + `aec_bridge.py`: Split `pywebrtc-audio` AEC3/HPF pre-fork, NS+AGC2 in Branch B.
   - `apple_speech_stt.py`: Native macOS Swift helper (`opendive-apple-speech`, Apple Neural Engine) with warm streaming session finalize (`prefer_stream_finalize=True`, live partial rescue) → **`20–55 ms` finalization**!
   - `whisper_stt.py` + `finalizer_worker.py`: Non-blocking async finalizer queue, resident `whisper-server` (`ggml-large-v3-turbo-q5_0`, MIT) for bilingual EN/`fr-CA`, `*sound effect*` / `♪...♪` hallucination filtering.
   - `speech_branch.py`: Silero VAD v6.3, Smart Turn v3.2 int8, sub-192 ms key-click transient drop, modality-gated goodbye cue handling.
   - `clap_detector.py` (1D YAMNet ONNX), `feedback.py` (direct ORT Kokoro-82M int8, Apache-2.0).

4. **`packages/router_safety/`** - Multi-tier deterministic + structured routing & safety:
   - `discourse_triggers.py` **(NEW in v3.3.0)**: Zero-LLM state-aware EN + `fr-CA` conversational triggers (`IDLE` action-verb-gated wake, `ARMED` lead-in strip & trailing `thank you`/`merci` EOU commit, `EXECUTING` calm `SOFT_STOP_DONE` vs `wait` `INTERRUPT_AND_LISTEN` vs `actually <cmd>` `INTERRUPT_AND_REDIRECT` vs `HARD_ABORT`, `PendingQuestion` ordinal picks `first one`/`le deuxième`, spatial self-corrections `not that one`/`celui à droite`, strict dictation guardrail).
   - `command_form_filler.py` **(NEW in v3.3.0)**:
     - **Layer 0 (`< 2 ms`):** Pure Python deterministic `CommandForm` filling (lead-in stripping, glued `openx.com`/domains, YouTube home/playlists/history, `close all tabs except <X>`, `"open brave on my screen"`, live DOM label fuzzy match `>= 85`, wrapping `tier0_fastpath` + `parametric_fastpath` + `tier0_bilingual`).
     - **Layer 1 (Local-First → Cloud Fallback, text-only JSON):** Probes Ollama (`:11434`, `think: false`, `format: "json"`), LM Studio (`:1234`), or `llama-server` (`:8080`) with 30 s cached availability; falls back to fast cloud endpoints (`gpt-4.1-mini`, `gemini-2.5-flash`, Groq, OpenRouter, DeepSeek - zero Claude required); forces `RiskTier.RED` on destructive utterances; returns `None` cleanly on timeout/offline so Vision never stalls.
   - `safety_gate.py`, `state_machine.py` (7-state FSM including `HELD`), `structured_router.py`, `systemone_client.py`.

5. **`packages/mcp_agents/`** - Vision grounding, BYOM, MCP supervisors & input guards:
   - `codex_app_server.py`: Persistent `codex app-server` reusing local ChatGPT login, breaking immediately on `opendive_actions` tool JSON (~2× faster than waiting for a second turn).
   - `visual_planner.py` + `vision_helpers.py` + `vision_tier3.py`: Normalized `[0, 1000]` letterbox coordinates with matte slate + high-contrast content-rect border (eliminated dark-mode downward click drift), strict out-of-content rejection, bounded 2×2 native recrop retry, ROI `ChangeGate`.
   - `byom.py`: Thin-HTTP multi-provider adapter + local runtime probing.
   - `gemini_live_client.py`, `ocu_client.py`, `playwright_client.py`, `ax_pruner.py`, `mouse_guard.py`, `mouse_hook.py`.

6. **`packages/daemon/`** - Orchestration, control plane, browser bridge & verification:
   - `headless.py` + `headless_dispatch.py` + `control_plane.py` + `context_binding.py` + `verification.py`: Monotonic `(task_id, epoch)` `ActuatorGate`, latched `HOLD` soft takeover with re-observe diff, one-use epoch-bound approvals, 90 s `PendingQuestion` follow-up memory, `Whyline` deterministic receipt log, `OutcomeLedger`.
   - `form_executor.py` **(NEW in v3.3.0)**: Wired into `HeadlessDaemon.on_utterance()` (discourse precheck) and `LiveAgentLoop.run_task()` (bounded `0.35 s` `list_tabs` + `dom_snapshot` fetch → Layer 0 → Layer 1 → direct Brave Bridge / OS Adapter execution or `ask_user` Bone Plate card or `[Target window: ...]` Vision handoff).
   - `visual_executor.py` + `speculative_capture.py`: Trigger-time Blindfold-safe screen pre-capture (`5–7 ms` obs), `[click, done]` fast 1-step verified completion (auto-drops `done` and retries via recrop if click misses), automatic pause if user switches foreground app mid-task.
   - `browser_bridge.py`: CSWSH-hardened `127.0.0.1:18766/browser` WebSocket server (exact `Origin == chrome-extension://ceokckepdjjfebjegdeeiiellnejnnid`, exact `Host`, 256-bit `0600` pairing token, dual Blindfold, live connect/disconnect HUD broadcasts).
   - `runner.py`, `ws_server.py`, `audio_runner.py`, `local_llm_manager.py`, `setup_wizard.py`, `hardware_probe.py`, `substrate.py`, `rehearsal.py`, `telemetry.py`.

7. **`apps/overlay-tauri/`** - Two-window focus-free native shell (Rust Tauri v2):
   - `lib.rs` (448 lines): `tauri-nspanel` macOS non-activating floating HUD + overlay-canvas, dynamic global `Esc` dismiss (`set_escape_dismiss` registers `Esc` *only* while an unfocused HUD card/active state is visible, unregisters when idle), configurable global hotkey (`Option+Space` macOS / `Ctrl+Space` Win11), unified `.env`-aware pairing token reader.
   - Windows 11 Rust native worker: `capture_win.rs` (`windows 0.62.2` WGC + in-memory WIC Q80 JPEG), `uia_win.rs` (MTA COM `IUIAutomationCacheRequest` + UIPI pre-check + background patterns), `native_rpc_win.rs` (loopback bearer HTTP RPC).
   - HUD UI (`index.html`, `js/hud_pill.js`, `js/plan_card.js`, `js/a2ui_cards.js`, `js/setup.js`): Monochrome Braun/Teenage Engineering aesthetic (`#0c0c0c` / `#e8e6e3` / `#e0a33b`, zero blue, `0px` corners), GPT-6.3 Astra `01 - Bone Plate` pop-out Question Card, Setup Wizard with PC hardware scan + honest quota disclosure.

8. **`apps/browser-extension/`** - Pure JS MV3 extension (`manifest.json` pinned RSA key `ceokckepdjjfebjegdeeiiellnejnnid`):
   - `background.js` (371 lines `<= 380`), `dom_pin.js`, `popup.html`, `popup.js`: Authenticated WS + `chrome.alarms` keepalive, extension-side Blindfold (blocks Incognito + sensitive URLs + password inputs), `documentId` + `origin` + `href` + `domRevision` pinning, React/Vue/Angular/contenteditable direct text injection + rAF readback, `open_url` (with window focus + unminimize), `focus_tab`, `list_tabs` (Blindfold-filtered), `close_other_tabs` (safe keep-query), `dom_snapshot`, `click_text`, `scroll_page`, `youtube_action`, A2UI `render_lens_highlights`.

---

## 4. Real-World Discoveries & Fixes From Live macOS Testing (Dec 16–17, 2026)

Every item below came directly from live end-to-end voice testing on Charley's M1 MacBook Pro (with real latency measurements from `~/.config/opendive/daemon.log`):

1. **STT Speed Breakthrough (4,300 ms → 20–55 ms):**
   - Initially, `ptt_release` tore down the warm Apple Speech recognizer and re-transcribed audio from scratch. Keeping the warm streaming `AppleSpeechTranscriber` session alive + rescuing live partial text dropped finalization from `4.3 s` to **`21–55 ms`**!
   - Added a sub-192 ms key-click/breath transient filter and Whisper `*sound effect*` hallucination filter.
2. **macOS Screen Recording TCC Persistence Across Rebuilds:**
   - Ad-hoc code signing invalidated macOS Screen Recording grants on every Tauri rebuild, AND having two `OpenDive.app` copies (`/Applications/` and `target/release/bundle/macos/`) confused macOS TCC.
   - **Fix:** Local self-signed `"OpenDive Dev"` certificate + `scripts/macos_install_app.sh` signs the bundle with the persistent SHA-1 identity, installs to `/Applications/OpenDive.app`, and deletes the duplicate build bundle. **Verified persistent across multiple rebuilds!**
3. **Dark-Mode Downward Click Bias:**
   - On dark-mode pages (YouTube, macOS Dock), pure black letterbox padding blended into the bottom of the screenshot so the VLM misjudged content boundaries and clicked too low (hitting the Dock instead of a button).
   - **Fix:** Matte slate padding (`#3a3d42`) + bright 1px content-rect border + exact `content_bounds` coordinates eliminated the bias.
4. **Vision Step Speed & Post-Click Over-Looping:**
   - Speculative trigger-time screen capture cut observation time to **`5–7 ms`**.
   - Breaking immediately in `codex_app_server` once `opendive_actions` tool JSON arrives cut LLM inference roughly in half (from ~7–9 s to `2.6–4.8 s`).
   - Fast `[click, done]` 1-step completion verifies screen change before accepting `done` (automatically drops `done` and retries via 2×2 native recrop if the click missed).
   - Auto-pauses cleanly if the user switches to another foreground app mid-task.
5. **1-Press Barge-In & Unfocused Global `Esc`:**
   - Pressing `Option+Space` while OpenDive was still verifying a previous action used to show `"Aborted by user"` and force a second/third press. Fixed directly in Python so 1 press cleanly cancels and starts listening immediately.
   - Non-activating NSPanel HUD cards didn't receive `window.keydown(Escape)`. Fixed via dynamic Rust global `Esc` shortcut registered *only* while a HUD card or active state is visible (zero collision with Vim/YouTube fullscreen/games when idle).
6. **Split-Brain Pairing Token Bug (Fixed in `v3.2.2`):**
   - Setup Wizard wrote `OPENDIVE_CACHE_DIR` to `~/.config/opendive/.env`. Python loaded `.env` and read `~/.cache/opendive/browser_bridge_token`, while Rust didn't read `.env` and served `~/.config/opendive/browser_bridge_token`, causing silent `4401` rejections from Brave. Unified both paths + added live `Bridge: On` HUD broadcasts.
7. **macOS `open <url>` Silent Background Tab Bug (Fixed in `1340ed9`):**
   - Calling `open https://www.youtube.com` from an `LSUIElement` menu-bar daemon while Brave was minimized, hidden, or had 0 windows opened the tab *inside* Brave without bringing Brave onto the user's screen - while reporting `"Opened URL"`.
   - Fixed by resolving the default browser bundle ID from LaunchServices plist + running `open -b <bundle_id>` + AppleScript `activate` & unminimize.
8. **Speech Gluing, Phonetic Mishears & Natural Phrasing Gaps:**
   - Apple Speech glued `"Open X"` + `".com"` → `"openx.com"` (fixed in Tier-1.5), misheard `"open x.com"` as `"open eggs.com"`, and natural phrases like `"It's OK for that can you open ..."`, `"Can you open brave on my screen"`, `"Can you close all the tabs but YouTube"`, and `"Can you go back to YouTube home"` missed narrow regexes and fell through to 4-second Vision.
   - **Resolved in `v3.3.0`:** Built unified 3-speed `CommandForm` + EN/`fr-CA` `discourse_triggers.py` + Brave `list_tabs` / `close_other_tabs`.
9. **Honest Current Live Reality on Charley's 8 GB M1 Mac:**
   - Ollama isn't running yet on the M1, so **Layer 1 (`CommandFormFiller`) is currently skipped (`0 ms`)** and anything missing Layer 0 still falls back to **ChatGPT Vision (`codex app-server`, `2.6–4.8 s`)**. Running `qwen2.5:1.5b` (~1 GB) on M1 or `qwen2.5:3b` on the RTX 2060 6 GB will activate Layer 1 locally.

---

## 5. Deep Research Audit Questions - What Did We Miss?

Please investigate the following 7 high-leverage questions against **late-2026 verified research, models, and OS/browser APIs**, explicitly separating **Verified Facts** from **Recommendations**, and respecting our **strict MIT / Apache-2.0 / BSD allowlist**:

### Q1. Hands-Free Mid-Execution Discourse Triggers (`"thank you"`, `"wait"`, `"stop"`) Under `mic_only_on_trigger`
- Right now, in `mic_only_on_trigger` mode, the hardware mic closes as soon as `ptt_release` finishes. So while OpenDive is `EXECUTING` (taking 2–4 s), saying `"thank you"` (soft stop) or `"wait"` (pause & listen) requires pressing `Option+Space` first.
- **Question:** What is the best low-CPU, zero-false-trigger pattern to allow hands-free `"thank you"` / `"wait"` / `"stop"` **strictly while `EXECUTING` is active** (and closing the mic the instant `IDLE` returns), without YouTube/speaker audio false-triggering it? Compare: (a) keeping `AppleSpeechTranscriber` / `whisper` open with AEC3 only during `EXECUTING`, vs (b) a tiny local keyword spotter (e.g., `openWakeWord` / ONNX KWS, Apache-2.0) running strictly during `EXECUTING`.

### Q2. Best Late-2026 Apache-2.0/MIT Models for Our Exact Two Rigs
- **Rig A:** Apple M1, **8 GB unified RAM** (wants `<= 1.5 GB` footprint for Layer 1 text-only JSON `CommandForm` slot-filling in `< 200 ms`, EN + `fr-CA` + Franglais).
- **Rig B:** Windows 11, **RTX 2060 (6 GB VRAM, Turing CC 7.5)** + **64 GB DDR4 RAM**.
- **Questions:**
  1. What is the single best late-2026 **MIT / Apache-2.0 small instruct model (`1B–4B`)** for strict JSON schema slot-filling (`CommandForm`) in EN + `fr-CA` under `< 150 ms` on RTX 2060 / `< 250 ms` on M1? (Compare `Qwen2.5-1.5B/3B`, `Qwen3-1.7B/4B` with `/no_think`, `Llama-3.2-3B` [note license! Llama Community License is NOT pure Apache-2.0], `SmolLM3`, `Phi-4-mini`, `Gemma 3` [note license!], etc. - **verify exact SPDX license!**)
  2. On Rig B (**6 GB VRAM + 64 GB DDR4**), is running a sparse **MoE** like `Qwen3-30B-A3B` (Apache-2.0, experts in DDR4, hot layers/KV in VRAM via `llama.cpp` `-ot`) actually faster/better for complex desktop planning than a resident 3B–4B VRAM model, or does prefill latency hurt interactive voice UX?
  3. For **local GUI Vision grounding** on Rig B (6 GB VRAM + 64 GB DDR4), can any Apache-2.0/MIT late-2026 model (`UI-TARS-1.5`, `Qwen2.5-VL-3B/7B`, `Qwen3-VL`, `OmniParser v2`, `OS-Atlas`, `ShowUI`, `UGround`, `Holo1`) deliver `< 1.5 s` accurate clicking on a Turing RTX 2060, OR is **AX/DOM numbered-element grounding + small text LLM + fast cloud Vision fallback** strictly superior?

### Q3. Eliminating Vision for 90%+ of Browser & Desktop Actions (Compact Interactive Element Maps)
- Right now `apps/browser-extension/background.js`'s `dom_snapshot` grabs up to 60 basic `a/button/input` nodes and `click_text` does basic substring/word matching.
- **Question:** What are the best proven techniques (from Browser-Use, Stagehand, Playwright ARIA snapshots, Vimium, Skyvern, OmniParser) to build a **compact, high-recall interactive DOM + Windows UIA + macOS AX tree representation (`<= 400–800` tokens)** that:
  - Captures shadow DOM (critical for YouTube Polymer/Lit web components like `ytd-*`), ARIA roles, and scroll-container context;
  - Lets a tiny 1.5B–3B local `CommandForm` model pick `[ref=#14]` deterministically in `< 200 ms` with zero screenshots;
  - Avoids stale-element misclicks via our existing `documentId + domRevision + elementFingerprint` pinning?

### Q4. Cutting Cloud Vision Fallback Latency From `3–4.5 s` Down to `< 1.2 s`
- When Vision *is* needed (non-DOM canvas, custom apps, spatial clicks like *"the red thumbnail on the right"*), `codex app-server` currently takes `2.6–4.8 s` per step.
- **Question:** What is the fastest, highest-accuracy late-2026 cloud Vision grounding pipeline (comparing Gemini 2.5 Flash / Gemini 2.5 Flash-Lite / Gemini Live, OpenAI `gpt-4.1-mini` / `gpt-5-mini`, image resolution/JPEG quality sweet spots, Set-of-Mark numbered boxes vs raw `[0, 1000]` coords, parallel speculative capture + prompt caching) that stays cheap/free-tier friendly?

### Q5. Phonetic & Bilingual (`EN` + `fr-CA`) STT Robustness (`"x.com"` → `"eggs.com"`, `"openx.com"`)
- Even with 25 ms Apple Speech, short domain/app names suffer phonetic confusions (`"x.com"` → `"eggs.com"`, `"open x.com"` → `"openx.com"`, Franglais *"ouvre mon playlist sur YouTube"*).
- **Question:** What are the best deterministic + STT-native techniques (Apple `SFSpeechRecognitionRequest.contextualStrings`, Whisper `initial_prompt` / hotwords, phonetic fuzzy matching like Double Metaphone / Soundex over user's installed apps + bookmarks + open browser tabs) that fix `"eggs.com"` / app-name mishears *without* ever hijacking valid user commands?

### Q6. Windows 11 RTX 2060 First-Live-Test Risk Audit
- Our Windows 11 Rust worker (`capture_win.rs`, `uia_win.rs`, `native_rpc_win.rs`) and `windows_input.py` (`SendInput` UTF-16 + UIPI check) have passed unit/contract tests on macOS, but have **not yet been live-tested on Charley's Windows 11 RTX 2060 desktop**.
- **Question:** What are the top real-world Windows 11 failure modes we should pre-check before/during first boot on RTX 2060 (CUDA 12/13 Turing CC 7.5 `whisper-server` builds, `windows 0.62.2` WGC on multi-monitor mixed-DPI / HDR / borderless games, UIA `IUIAutomationCacheRequest` hanging on Electron/Discord/Brave, Windows Defender SmartScreen flagging unsigned Tauri binaries, `Ctrl+Space` IME / PowerToys / VS Code collisions)?

### Q7. Product & UX Gaps vs Skydive / Freefall (What Makes OpenDive Feel 10× Better?)
- We already have: 25 ms voice, Bone Plate Question Card + follow-up memory, dynamic global `Esc`, 1-press barge-in, 3-speed `CommandForm`, Brave DOM bridge, Blindfold privacy, and EN/`fr-CA` Discourse Triggers.
- **Question:** What are the highest-leverage UX/product primitives we are still missing to genuinely beat Skydive and Freefall in daily real-world use? (e.g., **learned personal shortcuts/macros** auto-suggested after repeating a multi-step voice task twice, **instant undo stack** for browser/window actions, **subtle non-intrusive visual cursor/target preview** before clicking, **background multi-tab synthesis / Voice Fill Handle** vs keeping focus razor-sharp on speed & reliability first.)
