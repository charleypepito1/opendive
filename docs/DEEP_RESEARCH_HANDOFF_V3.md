# OpenDive - Deep Research Handoff (Snappy v2 Audit → v3 Trust, Control & Native Stack)

> **Audience:** Neon Deep Research (no local filesystem access - all project context, constraints, and codebase audit findings are embedded below).
> **Phase:** **DEEP RESEARCH ONLY.** Produce a rigorous, evidence-backed engineering blueprint that Charley will bring back to the coding agent to construct a phased action plan.
> **Rule:** Never fabricate benchmarks, crate versions, API flags, or licenses. Explicitly separate **verified facts/docs**, **architecture recommendations**, and **open questions to benchmark on Charley's hardware**.
> **Date:** 2026-12-16 | **Repo:** `/Users/charley/opendive` (`main`)

---

## 1. What OpenDive Is & Target Hardware

**OpenDive** is an **Apache-2.0, cross-platform (Windows 11 + macOS 14–26+ + Linux)** voice-first, gesture, and typed universal desktop & browser control agent with a minimal floating HUD bar (inspired by Skydive and Freefall).

Its core architectural thesis is **event-driven local perception + lazy escalation** (never continuous cloud video streaming unless the user opts into a live mode):
- **Primary live PC (must shine here):** Windows 11 desktop, **64 GB RAM**, **NVIDIA RTX GPU (6–8 GB VRAM)**, Corsair VOID wireless headset mic.
- **Secondary / dev machines (must remain first-class):** macOS Apple Silicon laptops (8 GB RAM baseline, `<= 750 MiB` audio RSS budget; macOS 14–26+) and Linux (Wayland/X11).
- **North-star UX:** Effortless, sub-second-feeling control across **both the user's real logged-in browser (Chrome/Edge/Brave/Arc)** and **arbitrary native desktop apps** (VS Code, Discord, Slack, Spotify, File Explorer, Settings, etc.) - with universal Vision fallback whenever structured DOM/AX isn't enough.
- **Primary AI Brain Stack (already locked in by Charley):**
  1. **Default ($0 API cost via ChatGPT sub):** Persistent warm-started `codex app-server --listen stdio://` (`gpt-6.1-terra`, inline JPEG data URLs, zero temp files, locked-down read-only sandbox).
  2. **Direct HTTP/2 Fast Lane (when API key set):** Persistent keep-alive HTTP/2 (`gpt-6.1-terra` with `reasoning_effort="none"`, Gemini, Claude, OpenRouter) + 1–4 step compound action batching.
  3. **Optional Realtime Live Mode:** `GeminiLiveClient` (`gemini-4-live` bidirectional WebSocket, `thinkingLevel=MINIMAL`, `NON_BLOCKING` tools, `<=1 fps` JPEG).
- **Voice trigger feel (locked in):** Dual-mode `Ctrl+Space` - short tap (`<250 ms`) toggles hands-free listening with live streaming captions + instant `"thank you"` early turn cutoff; hold (`>=250 ms`) acts as Push-to-Talk firing immediately on release.

---

## 2. Hard Non-Negotiable Constraints

Every recommendation MUST comply with these mechanically enforced CI invariants (`make check`):

1. **Permissive licenses ONLY (`scripts/check_licenses.py`):**
   - **Allowed:** Apache-2.0, MIT, BSD, ISC, PSF only (both code deps AND bundled/downloaded model weights).
   - **Forbidden:** GPL, AGPL, LGPL, CPML, CC-BY-NC, and **CC-BY-4.0 weights** without an explicit policy override. *(Concrete catch: `nvidia/parakeet-tdt-0.6b-v3` weights are **CC-BY-4.0**, so do NOT recommend Parakeet-v3 as default unless flagged as non-allowlisted; prefer MIT/Apache-2.0 engines like Moonshine `.ort`, `whisper.cpp`/`whisper-server`, Sherpa-ONNX Apache/MIT models, etc.)*
   - **Forbidden Python deps:** `torch`, `torchvision`, `torchaudio`, `transformers`, `scipy`, `kokoro-onnx` (pulls GPLv3+ `phonemizer`/`espeakng-loader`).
2. **Audio RSS & Runtime Hygiene:**
   - Audio core stays `<= 750 MiB` RSS on an 8 GB M1 (`onnxruntime` sessions with `intra_op_num_threads=1, inter_op_num_threads=1, enable_cpu_mem_arena=False`; pure NumPy DSP; split `pywebrtc-audio` AEC3/HPF pre-fork, NS+AGC2 in speech branch only).
3. **Modularity Ratchet (`scripts/check_sizes.py`):**
   - Soft warn `> 450` lines, **hard CI fail `> 700` lines** per `.py`/`.rs`/`.js`/`.ts`/`.css` file.
4. **Strict Wire Protocol (`WsEnvelope v1.0`):**
   - Frozen Pydantic v2 models with `extra="forbid"`, auto-exported to `schemas/ws_events.schema.json`.
5. **Security & Safety Invariants (`Code > Model`):**
   - Loopback-only IPC (`127.0.0.1` + per-launch bearer auth on HUD WS).
   - Zero-orphan process teardown on stdin-EOF (`< 500 ms`, Win32 Job Objects / POSIX `os.killpg`).
   - Deterministic **Sensitive-App Blindfold** (password managers, banking, Incognito/InPrivate never read/screenshotted/sent to LLMs) + optional **Single-App Scope Allow-List**.
   - **Green / Yellow (2s veto) / Red (explicit human approval required)** risk tiers + `DENY_TEXT` shell guard + Name Floor Override + clipboard paste confirmation.
   - Physical kill switches (`> 40 px` physical mouse override, passive listen-only `2×Esc`, double-clap, `release_all_modifiers()`).
   - RAM-only screenshots by default (zero unencrypted screenshots left on disk).
   - **Cross-platform parity:** Never drop Windows 11 or macOS or universal Vision fallback.
6. **Build workflow reality:**
   - Python/JS/schema/tests run on macOS (`uv`, Python 3.12+, `ruff`, `pyright`, `pytest` - currently **318 passed**).
   - Rust/Tauri (`apps/overlay-tauri/src-tauri`, Tauri v2, `Cargo.toml` currently has `tauri 2`, `tauri-plugin-global-shortcut 2`, `tauri-plugin-autostart 2`, `serde`, `serde_json`, macOS-only `tauri-nspanel 2.1`) is compiled & tested live on Windows 11.

---

## 3. Current Architecture ("Snappy v2" - Already Built & Unit-Tested)

All items below are already implemented in the working tree (318 tests green, pending commit & Windows 11 live test):

| Subsystem | Current Implementation |
|---|---|
| **Local Streaming Voice** | `DuplexAudioStream` (16 kHz `sounddevice`) → `SplitAecBridge` (`bypass_ns_for_stt=True` feeds raw clean PCM to STT while NS+AGC2 feeds VAD) → `SpeechBranch` (320 ms pre-roll, Silero VAD v6.3, Smart Turn v3.2 int8, `NoiseEscapeTracker` for PC fan steady-noise) → `HybridStreamingTranscriber` (Moonshine `.ort` live `<200 ms` partials + real-time `"thank you"` early cutoff + optional resident loopback `whisper-server` finalizer) + `force_finalize()` on PTT release. |
| **1-Hop Hot Path & Tier-0** | Explicit triggers (`Ctrl+Space`, double-clap, typed, CLI) hit `<1 ms` offline Tier-0/1.5 (`scroll`, `slow_scroll`, `new/close/reopen/next/prev tab`, `focus <x> tab`, `go back/forward`, `reload`, `undo`, `copy`, `zoom`, `open app/url`, `search <site> for <q>`, `again`/`a little more` 15s memory), then skip synchronous `Kev-4B` (`skip_systemone_on_explicit_trigger=True`) straight to Browser Bridge / Vision Brain while keeping deterministic Blindfold + RED regex checks. |
| **Turbo Browser Bridge (MV3)** | `apps/browser-extension/` (`manifest.json` + `background.js`) connects to daemon `BrowserBridgeServer` on `ws://127.0.0.1:18766/browser` with 20s keepalive. Handles `list_tabs`, `focus_tab`, `open_url`, `dom_snapshot`, `click_text`, `scroll_page`, `youtube_action` (`scroll_comments`, `copy_description`) in `<400 ms`. |
| **Warm Vision Brain** | `CodexAppServerClient` (`codex app-server --listen stdio://`, warm-started at daemon launch, inline base64 JPEG Q80 720p, dynamic tool `opendive_actions`, `reasoningEffort="none"`), plus persistent HTTP keep-alive BYOM (`VisualPlannerClient`) with 1–4 step compound action batching. Sequential `ocu` AX pre-scrape was removed from visual steps. |
| **Focus-Free HUD Shell** | Tauri v2 two-window shell: click-through `overlay-canvas` + top-center `hud-pill` (`160×28` idle sliver, expands on demand). macOS uses `tauri-nspanel` v2.1; Windows uses `panel_win.rs` (`WS_EX_NOACTIVATE \| WS_EX_TOOLWINDOW \| WS_EX_TOPMOST`, `SW_SHOWNOACTIVATE`, `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`). Global `Ctrl+Space` auto-detects `<250 ms` tap vs `>=250 ms` hold. Emits live `StatusUpdateEvent` phases (`thinking`, `seeing`, `acting`, `transcribing`). |
| **Safety & FSM** | 6-state `DaemonStateMachine` (`IDLE`, `ARMED`, `ROUTING`, `AWAITING_CONFIRM`, `EXECUTING`, `DICTATING`), `safety_gate.py` (Blindfold, `scoped_app`, destructive regexes, `DENY_TEXT`, Name Floor Override, clipboard paste gate), `PhysicalOverrideGuard` (`mouse_guard.py`), `LiveInputGuard` (`mouse_hook.py`), Four-Mode Trust Ladder (`dry_run`, `background`, `guide`, `drive`). |

---

## 4. Concrete Codebase Audit Findings (15 Verified Bugs & Gaps - All Confirmed Live)

Combining our direct audit of the unpushed Snappy v2 working tree with a second independent static audit of `b50abed` (cross-checked line-by-line against the unpushed tree; full details in `docs/RESEARCH_STATIC_AUDIT_B50ABED.md`), **15 concrete, statically verified landmines** are currently live:

### A. Truthful Outcomes, Contracts & Runtime Lifecycles
1. **Playwright MCP schema mismatch & discarded errors (`playwright_client.py:105,167-186` + `agent_backends.py:237-252`):**
   - Pins `@playwright/mcp@0.0.87` and sends `{"ref": ref}` for click/type (upstream `0.0.87` docs require `target`), AND `dispatch_mcp_step()` awaits `navigate/click/type_text/call_tool` then unconditionally returns `(True, "Clicked ...")` without checking `res.ok` / `isError` or app state!
2. **Event-loop tear-down across multi-turn MCP/Codex sessions (`dispatch_helpers.py:66-73`):**
   - `run_coro_sync()` enters a fresh `asyncio.run(coro)` per turn, closing the loop on exit while `McpStdioSupervisor` caches reader tasks across turns - creating a credible repeat-turn failure mode.
3. **Visual loop false-`ok`, discarded `ChangeGate`, & 96×60 blind spot (`visual_executor.py:150,303-309`, `vision_helpers.py:15,63`):**
   - Calls `change_gate.check(img)` and throws away the result; exhausting `max_steps` returns `status="ok"`. And `ChangeGate`'s 96×60 MAD threshold (`1.5`) misses small meaningful UI changes (33 max-changed thumbnail samples = `1.46 < 1.5`).
4. **Windows `inject_text()` stub & macOS clipboard clobber (`windows.py:200-201`, `macos.py:427-444`):**
   - `_LazyWin32Backend.send_unicode_text()` raises `RuntimeError("Win32 SendInput requires Windows UIA backend")`, breaking visual `type` and dictation on Windows 11.
   - `MacOSAdapter.inject_text()` uses `pbpaste`/`pbcopy` + `Cmd+V`, destroying non-text clipboard contents (images, files, RTF).
5. **macOS synthetic click self-abort & missing macOS `press_hotkey` (`native_actions.py:158-230`):**
   - `click_point()` passes `NULL` `CGEventSource` instead of stamping `OPENDIVE_SYNTHETIC_EVENT_TAG` (`0x4F444956`) + `suppression_interval=0.0`; `press_hotkey()` returns `hotkey_unavailable` on macOS.
6. **Synchronous STT finalization stalling the audio pump (`audio_runner.py:303-304`, `speech_branch.py:295-324`):**
   - `SpeechBranch._finalize()` runs `transcriber.finalize_stream()` (including `whisper-server` HTTP POST) synchronously inside `_pump_loop`.

### B. Pointer, Guide & Q&A Correctness Bugs
7. **Q&A backend positional argument inversion + dead vision fallback (`qa_steer.py:169,215` + `agent_backends.py:106-141`):**
   - `ScreenQaEngine` calls `text_llm(query, wrapped, source)` while `agent_backends.py` defines `_text_llm(system_p, ui_ctx, query)` - turning the user's question into the system prompt and `"dom"`/`"ax"` into the user message! And `capture_provider` is never passed, leaving Q&A screenshot fallback unreachable.
8. **Guide mode always highlights `obs.bounds[0]` (`agent_backends.py:91-100`):**
   - Pulses the first element in `obs.bounds` before answering, ignoring which element the user asked for.
9. **Letterbox clamping maps out-of-content padding onto real screen edges (`vision_tier3.py:268-288`):**
   - On 16:9 / Retina windows, 37.5%–43.75% of the `1024×1024` square is black padding; `unmap_normalized_point()` clamps padding coordinates onto the real window border instead of rejecting them. And `crop_zoom_quadrant()` is unused on the main visual path.

### C. Context Binding, Browser Security & Control Plane Gaps
10. **Late context probing & unpropagated OCU owner (`headless.py:484`, `agent_loop.py:203-231`):**
    - Active window is probed *after* transcription completes; `ActiveWindowInfo` lacks durable window/tab identity; OCU fallback picks the first non-OpenDive app when focus is ambiguous and doesn't propagate that owner to `dispatch_mcp_step`.
11. **Browser Bridge unauthenticated WS, unpinned `activeTab`, & Windows Blindfold hole (`browser_bridge.py`, `background.js`):**
    - `ws://127.0.0.1:18766/browser` has no auth/Origin check, acts on unpinned `activeTab` (no `windowId, tabId, origin, documentId, domRevision`), and checks Blindfold via `probe.active_url` which is **`None` on Windows**!
12. **No Execution Epochs, Latched `HOLD`, Soft Takeover, or One-Use Approvals (`headless.py` at 697/700 lines!):**
    - `headless.py` is 3 lines below `check_sizes.py`'s 700-line hard fail and must be decomposed first.
    - No `HOLD` state (mouse override wipes `task_context`), no final-actuator `(task_id, epoch)` check, no postcondition verification, and `confirm_red()` restarts `run_task()` from step 1 instead of redeeming a one-use epoch-bound step approval.

### D. Silent / Accessible Interaction, Literal Transport & Readiness Honesty
13. **HUD focus arms mic, blur erases drafts, Enter approves RED, hardcoded `Ctrl+Space` (`hud_pill.js:357-373,428-432`, `runner.py:304-307`, `lib.rs:190`):**
    - Clicking `"Type a command"` sends `HudFocusChangedEvent(true)` which arms speech; blurring `hud-pill` wipes unfinished typed text (`input.value = ""`); pressing `Enter` outside a button approves RED; Rust hardcodes `Ctrl+Space` ignoring `config.overlay.global_hotkey` (colliding with bilingual macOS input-source switching).
14. **Literal input mangling & Tier-0 fuzzy ties (`headless.py:446`, `parametric_fastpath.py:366`, `tier0_fastpath.py:297-327`):**
    - `strip_goodbye_word()` runs on typed/CLI commands too (`"search YouTube for Dido Thank You"` → `"Dido"`).
    - `SET_VOLUME_RE` misses polite prefixes (`"please set volume to 40%"`).
    - Tier-0 fuzzy launch matches 2-char queries (`"open AI"` → `"mail"` at WRatio 90) and silently picks the first alphabetical winner on ties (`"open studio"` → Android Studio vs VS Code).
15. **Dishonest Setup/Telemetry readiness (`lib.rs:127-143`, `telemetry.py`):**
    - `finish_setup_and_launch` logs sidecar restart failure yet still emits `sidecar-restarted`, closes Setup, and shows HUD as ready.
    - `LatencyRecord` defaults unobserved clocks (`app_response_ms`, `feedback_ms`) to `0.0` (indistinguishable from instantaneous) instead of explicit `measured | missing` markers + separate correctness ledgers (`already_true`, `tool_error`, `verified_transition`, `readback_missing`, `target_stale`, `no_permission`, `unknown`).

---

## 5. Product Paradigm Horizon ("Beyond a Voice-Controlled Cursor")

In parallel with Snappy v2/v3 execution engineering, Charley completed a 6-reviewer HCI & historical systems research catalog (`docs/RESEARCH_PRODUCT_PARADIGMS.md`) asking: **"What else could OpenDive be besides a better voice-controlled cursor?"**

The key insight is that the highest-leverage workflows **do not require blindly replaying clicks** - they transform what the user can work with directly, and they **share the exact same underlying engineering substrate** we are designing in Tracks 1–6:

### Top Prioritized Product Candidates (Paper-Test & Substrate-Design Targets)
1. **Priority 1 - Voice Fill Handle + Taught Terms (Zero-Click Structured Extraction):**
   - *Voice Fill Handle:* Show one example on a page (*"find image-input, input price, and model license; fill those columns from these 4 other tabs"*) → produces a **transient, field-provenanced intermediate table** with exact page/field links, explicit `"unavailable"` states, wrong-example marking, and **active disambiguation by example** (asking about the one row where candidate interpretations disagree).
   - *Taught Terms:* Teach user-approved, inspectable, provider-independent predicates with positive/negative counterexamples (*"when I say clean PR, I mean checks passed, no conflicts, no unresolved review comments"* or *"rooming mismatch"*). **Hard invariant:** learning a label NEVER grants execution permission; EN/`fr-CA` variants map explicitly without hidden broadening; unsupported fields stay `unknown`.
2. **Priority 2 - Live Lenses & Client-Owned Temporary Tools (Zero-Actuation Surfaces):**
   - *Live Lenses:* Read-only overlays anchored to **exact object IDs** on approved open work (*"only mark rows different from this list"*, *"read prices in CAD keeping original units visible"*), built strictly from **client-owned view primitives** (no model-generated executable UI - following SUPPLE / Google A2UI principles), marked stale automatically if the underlying object changes.
   - *Small Task-Shaped Tools:* Temporary local compare boards (clickable licenses, cost sliders, private-deployment toggles) where changing an assumption **recalculates typed values deterministically in local code** (never re-prompting an LLM; exposing formulas/units/missing facts because declarative what-if studies show only ~52% first-pass spec accuracy).
3. **Priority 3 - Explicit Project Capsules, Work Bookmarks & Contradiction Margin (Zero Ambient Surveillance):**
   - Save user-chosen exact quotes, source pointers/versions, and **reasons why** (*"ruled out because license doesn't fit"*) in an editable local capsule; answer *"which source made me rule this out?"* with exact evidence + `then-vs-now` staleness label.
   - 3-card *"Park this research"* work bookmark (`last verified result`, `unresolved question`, `next check`, each tied to 1 exact source) + explicit-request contradiction check against dated project decisions (silence beats weak matches).
4. **Priority 4 - Voice What-If Rehearsal Worlds & `Whyline` Evidence Receipts:**
   - Frozen-source side-by-side branch rehearsal (*"try strict cleanup, gentle cleanup, and French translation - show exact row diffs"*) with zero live effects (QLab audition analogy).
   - Honest `Whyline`-style *"why didn't it?"* receipts backed strictly by logged predicates/gates/verifiers - never LLM post-hoc rationalizations.
5. **Priority 5 - Evidenced Fact Instruments & Portable Inert Task Capsules (Mac ↔ Win11):**
   - Read-only peripheral fact strips (value + source + last-checked + freshness + link back; never pixel-scraping or indefinite background snooping).
   - Inspectable **inert data packets** passed between Mac and Windows 11 (`approved source refs`, `pending question`, `last verified result`, optional redacted draft) that **never inherit credentials, cookies, tokens, or replay authority**.

### Why This Directly Shapes Technical Research (Shared Substrate!)
Notice how the execution control plane and these product paradigms **converge on one architecture**:
- **Pinned Browser Document Identity (`windowId, tabId, origin, documentId, domRevision`)** powers BOTH safe clicking AND **Voice Fill Handle / Live Lenses / Project Capsule staleness**.
- **Deterministic Decision & Verification Logs (`Observe → Propose → Authorize → Apply → Verify`)** power BOTH safe actuation AND **`Whyline` Evidence Receipts**.
- **Two-Window Tauri Overlay (`overlay-canvas` + `hud-pill`) + Client-Owned Primitives** power BOTH action highlights/Edit-the-Plan cards AND **Live Lenses / Sourced Tables / Rehearsal Diffs** - all working on **Zero-Download Typed First Run** with zero desktop clicking required!

> **Epistemic Discipline to Respect:** Do **not** propose building all 18 catalog items at once. Every product surface must respect falsifiers ("drop anything whose only advantage is 'a model made it'") and use models strictly to **propose structure** while **scoped observations + exact source state** validate it.

---

## 6. Deep Research Tracks (8 Focused Areas)

Please research ALL 8 tracks deeply. Tracks **1, 2, and 3** were explicitly prioritized by Charley for native/browser engineering; Tracks **4–6** cover the control plane, bilingual voice, and cross-platform parity; Track **7** designs the **shared data & UI substrate** connecting the control plane to the top product paradigms above; Track **8** synthesizes phasing & decisions.

### Track 1: Non-Clobbering Direct Text Input & Readback Verification (Windows 11 + macOS)
**Goal:** Replace clipboard-clobbering paste and fix OpenDive's unimplemented Windows `inject_text()` with a rock-solid, cross-platform text insertion & readback hierarchy that **never destroys the user's clipboard** (images, files, rich text, plain text).

Research in detail:
1. **Browser DOM direct input (via MV3 extension):**
   - How to reliably insert/replace/append text across standard `<input>` / `<textarea>`, **React/Vue/Angular controlled inputs** (e.g., native value setter prototype + `InputEvent('input', { bubbles: true, inputType: 'insertText' })` + `change`), and **`contenteditable` / rich editors** (YouTube comments, Gmail, Slack web, Discord web, Notion, Lexical/ProseMirror/Draft.js) using `document.execCommand('insertText')` vs `beforeinput`/`InputEvent` vs Selection/Range APIs - what actually works reliably in Chromium in 2025/2026?
   - How to perform **deterministic readback verification** after insertion (value/textContent check, handling password fields safely without logging secrets).
2. **Windows 11 native apps (without stealing focus where possible, and with focus fallback):**
   - Exact fallback chain:
     1. UIA `IUIAutomationValuePattern::SetValue` (`IsReadOnly` check + readback via `CurrentValue`) - when does it work (Win32, WPF, WinUI3, UWP, basic Chromium inputs) vs when does it silently fail or fail to fire JS/framework state updates (Electron/Monaco/Discord/Slack)?
     2. UIA `LegacyIAccessiblePattern::SetValue` (`put_accValue`) - does it actually help on Electron/Win32 controls?
     3. Win32 `SendInput` with `KEYEVENTF_UNICODE` (UTF-16 surrogate-pair handling for emoji/accents like Québec French `é, è, ê, ç, à, œ`, chunking, `dwExtraInfo` tagging for `PhysicalOverrideGuard` `LLKHF_INJECTED` compatibility, and UIPI detection when `SendInput` returns `0`).
   - Exact readback verification on Windows via UIA `ValuePattern.CurrentValue` / `TextPattern.DocumentRange.GetText()` / `WM_GETTEXT`.
3. **macOS 14–26+ native apps (without clipboard clobber):**
   - `AXUIElementSetAttributeValue` with `kAXValueAttribute` (check `AXUIElementIsAttributeSettable` first!) and `kAXSelectedTextAttribute` (inserts at caret without replacing the entire field!) + readback via `AXUIElementCopyAttributeValue`.
   - `CGEventKeyboardSetUnicodeString` (chunking at <=20 UTF-16 code units per event, stamping `OPENDIVE_SYNTHETIC_EVENT_TAG` + `suppression_interval=0.0`) for Electron/web/custom views where AX isn't settable.
   - If a last-resort clipboard paste is ever truly unavoidable (e.g., 2,000-char dictation into an app that drops `CGEvent` Unicode), how to **losslessly snapshot & restore ALL NSPasteboard / Win32 clipboard formats** (or whether to require explicit user confirmation / avoid it entirely).

---

### Track 2: Hardened MV3 Browser Extension - Loopback Security, Pinned Identity & Blindfold
**Goal:** Upgrade `apps/browser-extension/` + `browser_bridge.py` from a prototype `activeTab` unauthenticated WebSocket into a production-hardened, race-free browser control plane.

Research in detail:
1. **Securing local loopback IPC (`ws://127.0.0.1:18766/browser` vs Chrome Native Messaging):**
   - **Security threat model:** Any webpage can try `new WebSocket("ws://127.0.0.1:18766/browser")` (Cross-Site WebSocket Hijacking / DNS rebinding), and any local process on the host could connect.
   - Compare architectures:
     - **Option A - Hardened Loopback WebSocket:** Strict HTTP `Origin` header check (`chrome-extension://<expected-id>` only - browsers forbid webpages from spoofing `Origin`!), reject missing/non-extension `Origin` headers, reject `Host` != `127.0.0.1:<port>`, PLUS a pairing secret / per-install token stored in `chrome.storage.local` (or entered/paired once via Setup UI / loopback HTTP pairing handshake). What are the pitfalls with unpacked extension IDs changing across machines unless `"key"` is set in `manifest.json`?
     - **Option B - Chrome Native Messaging (`chrome.runtime.connectNative`):** Eliminates open localhost port and CSWSH completely, OS-authenticated to exact `allowed_origins`, works even when service worker wakes up, BUT requires writing a Native Messaging host manifest + Windows Registry key / macOS `~/Library/Application Support/Google/Chrome/NativeMessagingHosts/` + knowing the extension ID.
     - **Option C - Hybrid / Pragmatic Recommendation:** Which gives the best security + zero-friction install for both unpacked dev builds and packaged releases on Windows 11 + macOS?
2. **Strict Pinned Browser Tab & Document Identity (`windowId`, `tabId`, `origin`, `documentId`, `domRevision`):**
   - How Chrome MV3 exposes `documentId` (`chrome.webNavigation.getFrame` / `chrome.scripting.executeScript` `InjectionResult.documentId` / `target: { tabId, documentIds: [...] }`) to guarantee a script ONLY executes in the exact document instance observed earlier (zero race across navigation/redirects!).
   - How to track a lightweight monotonic `domRevision` (or target-element fingerprint: tag, role, accessible name, href, bounding-box/ancestry hash + lightweight `MutationObserver` epoch counter in an isolated world) so DOM reorders/re-renders invalidate stale actions cleanly instead of clicking the wrong button/video.
   - Edge cases to handle deterministically: **cross-origin navigation**, **SPA `pushState` route changes** (where `documentId` stays identical but URL/page changed!), **discarded or frozen tabs** (`tab.discarded`, `tab.frozen`), **closed tabs**, **shadow DOM / YouTube custom elements (`ytd-*`)**, and **same-origin vs cross-origin iframes**.
3. **Extension-Side Blindfold Enforcement:**
   - Checking `tab.incognito`, `tab.url`, `tab.title`, and `window.location.origin` **inside the extension AND on the daemon side** before ANY `dom_snapshot` or DOM mutation executes (fixing the Windows `probe.active_url == None` hole immediately!).
   - MV3 Service Worker lifecycle reliability in Chrome 2025/2026 (WebSocket keepalive `< 30 s` idle rule + `chrome.alarms` fallback + reconnect backoff without leaking listeners).

---

### Track 3: Rust `Windows.Graphics.Capture` + WIC JPEG & `IUIAutomation` Background Mode in Tauri v2
**Goal:** Port Freefall-class native capture and cursor-free Windows Background Mode into `apps/overlay-tauri/src-tauri/` (while keeping `panel_win.rs` clean, compile-fast, and `<= 450` lines per file).

Research in detail:
1. **Rust `Windows.Graphics.Capture` (WGC) + WIC JPEG (`capture_win.rs`):**
   - Exact `windows` crate (MIT/Apache-2.0) version & minimal Cargo features needed in 2025/2026 for WGC (`Graphics_Capture`, `Graphics_DirectX_Direct3D11`, `Win32_Graphics_Direct3D11`, `Win32_Graphics_Imaging`, `Win32_System_WinRT_Graphics_Capture`, etc.).
   - **Window vs Monitor capture:** `IGraphicsCaptureItemInterop::CreateForWindow` vs `CreateForMonitor`, handling minimized/occluded/cloaked windows, DPI scaling (`SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)` + `DwmGetWindowAttribute(DWMWA_EXTENDED_FRAME_BOUNDS)`), disabling the yellow capture border (`IsBorderRequired = false` on Win11 22000+ with graceful fallback on Win10), and `IsCursorCaptureEnabled = false`.
   - **WGC vs DXGI Desktop Duplication (`IDXGIOutputDuplication`) vs GDI `BitBlt`:** Latency (single-frame capture ms), HDR/SDR tone-mapping pitfalls on Windows 11, compatibility with `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` on OpenDive's HUD, and when to keep a warm `Direct3D11CaptureFramePool` vs on-demand single-frame capture.
   - **In-memory WIC JPEG encoding (`IWICImagingFactory` → `CLSID_WICJpegEncoder` → `IStream`):** Exact resize (`IWICBitmapScaler` to 720p/1280px max edge) + Q80 JPEG encode directly to `Vec<u8>` in Rust (~3–10 ms, zero disk I/O, zero extra image crates needed!).
2. **Rust `IUIAutomation` Cursor-Free Background Mode (`uia_win.rs`):**
   - COM initialization requirements inside Tauri (`CoInitializeEx(COINIT_MULTITHREADED)` on a dedicated worker thread - NEVER on Tauri's STA UI thread!).
   - Fast scoped tree walking with `IUIAutomationCacheRequest` (batch-fetching `Name`, `ControlType`, `BoundingRectangle`, `IsEnabled`, `IsOffscreen`, `ValuePattern`, `InvokePattern`, `TogglePattern`, `SelectionItemPattern`, `ScrollPattern` in ONE cross-process COM round-trip instead of thousands of slow per-node calls!).
   - How far true **cursor-free Background Mode** works on Windows 11 via UIA patterns (`InvokePattern.Invoke`, `ValuePattern.SetValue`, `TogglePattern.Toggle`, `SelectionItemPattern.Select`, `ScrollPattern.Scroll`, `ExpandCollapsePattern`) vs when Chromium/Electron/custom apps require fallback to MV3 Browser Bridge or foreground Vision click.
   - Handling **UIPI / elevated windows** cleanly without hanging COM calls (setting `IUIAutomation::SetConnectionTimeout` / `SetTransactionTimeout`).
3. **IPC Architecture between Rust Tauri Shell and Python Daemon:**
   - Currently Tauri spawns Python daemon (`opendive run --ws --port 0`), and `hud-pill` talks to Python over loopback WS.
   - If Rust owns fast WGC capture + UIA tree/actions on Windows, what is the cleanest, lowest-latency IPC pattern so Python's `LiveAgentLoop` can call Rust's native Windows capabilities (e.g., loopback Unix domain socket / localhost HTTP+bearer / binary WS channel on existing daemon WS vs Rust exposing a tiny loopback RPC server handed to Python via env/stdin)? Compare latency, complexity, and zero-orphan teardown.

---

### Track 4: Control Plane - Execution Epochs, Latched `HOLD` (Soft Takeover), Bound Approvals & `Observe → Verify`
**Goal:** Design the exact state machine, data contracts, and HUD UX for Charley's trust & control upgrades from `HANDOFF_SNAPPY_V2.md` §3:

Research & design cleanly:
1. **Monotonic `(task_id, epoch)` Actuator Gate:**
   - Every task gets a `task_id` and starts at `epoch = 1`; any Stop, `HOLD`, voice correction, tab/window drift, or approval invalidation increments `epoch`.
   - Every mutation boundary (OS click/type/hotkey, MCP tool, Browser Bridge RPC) MUST pass `(task_id, expected_epoch)` through ONE centralized `ActuatorGate` that atomically re-checks `current_epoch == expected_epoch && state == EXECUTING` immediately before dispatching the side effect.
   - How to make this race-free across Python `asyncio` + `asyncio.to_thread` + Rust/MV3 extension boundaries (passing `epoch` into the MV3 RPC and verifying before `click()`!).
2. **Latched `HOLD` + Soft Takeover & Reacquisition (Ableton Pick-Up style):**
   - Add `HOLD` to `DaemonState` (instead of wiping `task_context` on `mouse_override` or human keyboard input).
   - When the user physically moves the mouse `> 40 px` or types on the keyboard during `EXECUTING`, immediately freeze execution, increment `epoch`, release modifiers, and latch `HOLD` (NEVER auto-resume silently!).
   - On explicit resume (`"continue"`, `"resume"`, or HUD button): re-observe current target state (tab/URL/DOM/AX/screen hash), diff against remaining steps, and **skip steps the user already completed manually** instead of blindly re-firing stale clicks.
3. **One-Use Epoch-Bound Approvals & Edit-the-Plan Card (OBS / Blender style):**
   - Bind every `PendingApproval` to `(approval_id, task_id, epoch, op, target_identity, params_hash, precondition_digest, expires_at_ms, consumed: bool)`.
   - On approval, execute **only that authorized step** (or remaining verified plan) instead of restarting `run_task()` from step 1.
   - Compact inspectable HUD card (`scope` / `target` / `pending change` / `verified evidence`) supporting **in-place local voice revision** (`"no, the one below it"`, `"the other tab"`, `"type X instead"`) that patches one slot, increments `epoch`, invalidates dependent approvals, and preserves prior verified steps.
4. **`Observe → Propose → Authorize → Apply → Verify` Contract & Separate Correctness Ledgers:**
   - Concrete, fast (`<150 ms`) postcondition verifiers per action class so OpenDive knows whether an action actually succeeded (and **first** evaluate reusing `@playwright/mcp@0.0.87` supported per-tab snapshot revisions / after-action diffs & fixing `ref`→`target` + `isError` inspection + persistent event loop before adding any new event bus):
     - `open_url` / `focus_tab` → active tab/URL/title match.
     - `type` → DOM/UIA/AX field value readback contains expected text.
     - `click` → DOM mutation / focus change / URL/title delta / targeted perceptual diff (fixing `ChangeGate`'s 96×60 blind spot!).
     - `scroll` → `window.scrollY` delta (DOM) or viewport pixel shift (Vision).
   - Separate correctness ledgers (`already_true`, `tool_error`, `verified_transition`, `readback_missing`, `target_stale`, `no_permission`, `unknown`) and explicit `measured | missing` telemetry flags (never `0.0` defaults).
5. **Trigger-Time Context Binding, Silent/Accessible Interaction & Offline App-Owned Rehearsal:**
   - Capture a short-lived target identity reference at **trigger onset** (process/HWND/CGWindowID/pinned tab) *before* speech completes or HUD opens - zero screenshots stored for focus memory; refuse/ask if owner cannot be recovered; propagate observed owner on `ObservationSnapshot`.
   - **Silent, inspectable first-run UX (keyboard, VoiceOver, Switch Control):** Clicking Type must NEVER arm the mic; leaving/blurring HUD preserves unfinished drafts; RED approval activates ONLY through the named control (never arbitrary `Enter` on container); configurable `global_hotkey` honoring `config.overlay.global_hotkey`; persistent readable results not racing a 2.6s timer.
   - **Zero-Download Typed First Run & Honest Capability Ladder:** Built-in offline typed rehearsal against an app-owned fixture (0 GB downloads, zero network/cloud fallback, explicit stage-by-stage readiness - never closing Setup as "Ready" when sidecar restart fails).

---

### Track 5: Bilingual EN / Québec French (`fr-CA`) + Code-Switched Voice & Mic Privacy
**Goal:** Support Charley's natural bilingual English + Québec French (`fr-CA`) and code-switched speech (`"va à l'onglet d'avant"`, `"descends d'une page"`, `"switch à l'autre tab"`, `"ferme l'onglet"`, `"merci"` goodbye cue) **strictly within OpenDive's Apache-2.0 / MIT / BSD license allowlist**, plus explicit mic privacy UX and non-blocking STT finalization.

Research in detail:
1. **Permissive-License Multilingual Local STT Matrix (Windows 11 RTX 6–8 GB VRAM + macOS 8 GB CPU):**
   - Remember: `nvidia/parakeet-tdt-0.6b-v3` is **CC-BY-4.0** (outside our allowlist).
   - Evaluate strictly **MIT / Apache-2.0 / BSD** options for bilingual EN + `fr-CA` + Franglais code-switching:
     - **`whisper.cpp` `whisper-server` with `ggml-large-v3-turbo` (MIT code + MIT model weights!):** Supports `language="auto"` (or per-utterance detection) and excels at Québec French & EN/FR code-switching. Research exact **CUDA / Vulkan GPU acceleration** flags & VRAM usage for `large-v3-turbo-q5_0` (~574 MB) on a 6–8 GB NVIDIA RTX GPU (typical inference latency for a 2–5 s command is likely ~80–250 ms on RTX - verify real numbers/flags like `--flash-attn`, `-ngl`, `/inference` multipart options!).
     - **Moonshine v2 multilingual models:** Check whether Moonshine ships an MIT/Apache French or multilingual streaming `.ort` model in 2025/2026, or if `small-streaming-en` is strictly English-only (meaning in bilingual mode we should either use an alternative streaming captioner or show audio waveform + fast GPU `whisper-server` chunked partials).
     - **Sherpa-ONNX / SenseVoice / Faster-Whisper (`CTranslate2` MIT):** Check exact licenses (both runtime AND weights!) and real-world EN/FR-CA code-switching accuracy vs `whisper-server`.
   - **Audio pump non-blocking fix:** Clean producer/consumer pattern to move `finalize_stream()` off `AudioPipelineRunner._pump_loop` so the audio ring buffer NEVER stalls during HTTP/GPU transcription, while preserving instant `"stop"` / `"arrête"` barge-in.
2. **Deterministic Bilingual EN / `fr-CA` / Franglais Tier-0 Grammar:**
   - Idiomatic Québec French + code-switched command patterns (`"ouvre YouTube"`, `"ferme l'onglet"`, `"onglet suivant"`, `"va à l'onglet d'avant"`, `"reviens en arrière"`, `"recharge la page"`, `"descends"`, `"descends d'une page"`, `"monte"`, `"monte en haut"`, `"descends en bas"`, `"switch à l'autre tab"`, `"ouvre un nouvel onglet"`, `"monte le son"`, `"baisse le volume"`, `"mets sur pause"`, `"annule"`, `"arrête"`), plus polite prefixes (`"peux-tu..."`, `"est-ce que tu peux..."`) and bilingual goodbye cues (`"merci"`, `"merci beaucoup"`, `"thank you"`).
   - Pitfalls with Unicode normalization (NFD/NFC accents, apostrophes `'` vs `’`, contractions `l'onglet`, `d'avant`).
3. **Explicit Mic Privacy State:**
   - Architectural separation between **Hardware Mic Open** (OS mic indicator lit - required only for always-on clap/wakeword) vs **Command-Gated Listening** vs **Mic-Only-On-Hold / On-Demand Mode** (where `DuplexAudioStream` is literally closed/stopped while `IDLE` and only opens when `Ctrl+Space` is pressed - how fast does PortAudio/WASAPI/CoreAudio open on Windows 11 & macOS, and what pre-roll/latency tradeoff does mic-only-on-demand have?).

---

### Track 6: Cross-Platform Hardening, Pointer Geometry, `GeminiLiveClient` Safety & Point-and-Talk
1. **macOS Synthetic Input & Hotkey Parity (`native_actions.py`):**
   - Exact `ctypes` Quartz sequence for `CGEventSourceCreate(kCGEventSourceStatePrivate)` + `CGEventSourceSetLocalEventsSuppressionInterval(src, 0.0)` + `CGEventSourceSetUserData(src, 0x4F444956)` applied to BOTH `click_point()` and a new macOS `press_hotkey()` implementation so macOS clicks/hotkeys never trigger `PhysicalOverrideGuard` false aborts or macOS's 250 ms human-input suppression window.
2. **Deterministic Pointer Contract & Same-Model Recrop (Deferring a Second Vision Model):**
   - Rejecting normalized coordinates falling inside letterbox black padding (via recorded content rectangle, not pixel color) instead of clamping onto real window edges; wiring bounded same-model native recrop (`crop_zoom_quadrant` / high-res crop) + semantic hit-testing (`AXUIElementCopyElementAtPosition`, `document.elementFromPoint`, UIA `ElementFromPoint`) before evaluating any second vision model.
   - Fixing Guide mode to highlight only the resolved target element (or abstain) and fixing the `ScreenQaEngine` positional arg inversion + vision capture provider wiring.
3. **Integrating `GeminiLiveClient` safely with OpenDive's Control Plane:**
   - How to route `NON_BLOCKING` `tool_call` frames from `gemini-4-live` through the exact same `ActuatorGate` (Blindfold + `(task_id, epoch)` + RED confirmation + Latched `HOLD`) and cancel/invalidate in-flight live turns cleanly on voice barge-in (`interrupted`) or mouse takeover.
4. **R&D Sketch - "Point-and-Talk" (`"click this one"`, `"open that"`):**
   - Lightweight design for capturing pointer screen coordinates `(x, y)` + timestamp when the user starts speaking (or says deictic words `"this"`, `"that"`, `"here"`, `"celui-là"`), resolving the semantic DOM element under the pointer via MV3 `document.elementsFromPoint(vx, vy)` (or UIA `ElementFromPoint` / macOS `AXUIElementCopyElementAtPosition`) so deictic voice commands resolve with near-100% precision and zero VLM guesswork.

---

### Track 7: Shared Substrate for "Beyond-Cursor" Product Paradigms (Zero-Click Value & Falsifier Design)
**Goal:** Design the minimal, reusable, client-owned data & rendering substrate so OpenDive's engineering work in Tracks 1–6 natively unlocks the top product paradigms from Section 5 **without building 18 bespoke features**:

Research in detail:
1. **Field-Provenanced Extraction & Active Disambiguation (Voice Fill Handle + Taught Terms):**
   - Minimal JSON schema for a **Sourced Record / Table** (`row_id`, `source_ref: {url, origin, documentId, domRevision, selector/xpath/quote_hash, captured_at}`, `field_value | "unavailable"`, `unit`, `confidence_note`) and **User-Approved Predicate** (inspectable boolean/filter AST stored independently of LLM provider, never granting action authority, with explicit EN/`fr-CA` alias mapping).
   - Practical **active disambiguation by example** pattern: when 2 candidate extraction rules or predicates fit the user's demonstration, how to pick and display the **single disagreeing row** for fast 1-click user resolution.
2. **Client-Owned View Primitives (Live Lenses + Local What-If Compare Boards):**
   - Following **Google A2UI / SUPPLE** client-owned component catalog principles: what minimal set of safe, locally-rendered Tauri/HTML/SVG primitives (`anchored_highlight`, `comparison_row`, `sourced_table`, `typed_slider_toggle`, `quote_link`, `stale_badge`) covers BOTH Live Lenses (anchored to pinned DOM/UIA object IDs via `overlay-canvas` or MV3 isolated overlay) AND local deterministic recalculation boards (zero arbitrary JS/HTML generation from LLMs!)?
   - How to keep lens overlays aligned on scroll/resize/SPA rerenders and cleanly mark them **stale** on `domRevision` mismatch instead of drifting onto wrong rows.
3. **Whyline Evidence Receipts & Explicit Project Capsules (Mac ↔ Win11 Inert Packets):**
   - Exact narrow audit-record schema emitted by the `ActuatorGate`, `SafetyGate`, `BrowserBridge`, and `PredicateEvaluator` so *"why didn't it?"* queries return deterministic logged facts (`predicate_failed`, `missing_field`, `blindfold_blocked`, `tab_identity_changed`, `approval_expired`) - and honestly emit `unknown` when unlogged.
   - Minimal portable JSON/Markdown **Project Capsule / Work Bookmark** format (`last_verified_result`, `unresolved_question`, `next_check`, `ruled_out_evidence[{quote, source_ref, reason, saved_at}]`) that is 100% inert data (zero cookies/tokens/code) for explicit user review and Mac ↔ Win11 transfer.
4. **Paper-Test / Storyboard Evaluation Protocol:**
   - Concrete design for the **zero-code storyboard falsifier** comparing `(1) chat reply` vs `(2) sourced table / inline lens` vs `(3) manual workflow` on synthetic records (missing fields, unit mismatch, changed source, borderline counterexample) so Charley can kill weak ideas before writing production code.

---

### Track 8: Phased Synthesis & Decision Tradeoffs
Synthesize all findings across Tracks 1–7 into:
1. **Immediate Pre-Test Bugfix List** (critical blockers to fix before or right after Charley's Win11 live test: e.g., Windows `inject_text()`, Windows Browser Blindfold + auth, macOS synthetic click tag, audio pump async finalize, `headless.py` split).
2. **Clean Subsystem Architecture & File Ownership Map** respecting OpenDive's `<= 450` line modularity rule (showing exact new modules & protocol event deltas for `WsEnvelope v1.0`).
3. **Latency & Reliability Budgets** per stage (realistic, verified ranges - never fabricated).
4. **Sharp Engineering & Product Decisions for Charley** (e.g., MV3 Hardened WS vs Native Messaging; Mic-Always-Open vs Mic-Only-On-Trigger default; `whisper-server` CUDA/Vulkan vs CPU fallback; WGC vs DXGI capture; which 1–2 zero-click product paradigms deserve a storyboard/prototype first).

---

## 7. Expected Output Format from Neon Deep Research

Please organize your final report into these exact sections so we can directly convert it into an OpenDive execution plan:
1. **Executive Summary & Unified Architecture Recommendations**
2. **Track 1 - Non-Clobbering Text Input & Readback (DOM / Windows UIA+SendInput / macOS AX+CGEvent)** (include exact fallback decision tree, edge cases, and code-level API details)
3. **Track 2 - Hardened MV3 Browser Bridge (Security, Pinned `documentId`/`domRevision`, Blindfold)** (include threat model comparison & exact protocol contract)
4. **Track 3 - Rust WGC + WIC JPEG & `IUIAutomation` Background Mode in Tauri v2** (include exact `windows` crate features, COM threading rules, DPI/HDR gotchas, and Rust↔Python IPC recommendation)
5. **Track 4 - Control Plane (Epochs, Latched `HOLD` + Soft Takeover, Bound Approvals, `Observe → Verify`, Edit-the-Plan HUD)** (include exact FSM transition table & `WsEnvelope v1.0` schema additions)
6. **Track 5 - Bilingual EN / Québec French (`fr-CA`) Local STT, Tier-0 Grammar & Mic Privacy** (strictly Apache/MIT/BSD verified with license table!)
7. **Track 6 - Cross-Platform Parity (macOS Quartz tagging), `GeminiLiveClient` Safety & Point-and-Talk R&D**
8. **Track 7 - Shared Substrate for Voice Fill Handle, Taught Terms, Live Lenses, Capsules & `Whyline` Receipts** (minimal schemas, client-owned primitives, staleness rules, and falsifier protocol)
9. **Track 8 - Recommended Phasing, Risk Register & 5–6 Sharp Decisions for Charley**
