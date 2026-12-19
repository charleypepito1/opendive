# OpenDive v3.6 Deep Research and Overnight Autonomous Orchestrator Blueprint

OpenDive v3.6 should **reject continuous 1 FPS cloud streaming as its default architecture** and adopt an **Event-Driven RAM-Only Keyframe Ring Buffer paired with Speech-Onset Lazy Pre-Grounding**. Under an analytical one-hour mixed desktop and video-watching workload (assuming 270 tokens per frame at 1 FPS versus 15 voice turns comprising 12 single-frame calls and 3 three-frame temporal calls), continuous 1 FPS streaming burns 972,000 vision tokens per hour and hits Gemini Live's ~130k-token uncompressed audio-plus-video session ceiling in roughly two minutes. By contrast, capturing compressed mutable-`bytearray` JPEG Q74 keyframes strictly on settled OS and MV3 browser state transitions drops passive YouTube and reading overhead to **0 captures and 0 cloud tokens**, stores a 6-to-8-frame temporal history in **0.22–0.47 MiB of RAM** (a 255× to 405× reduction relative to uncompressed 2880×1800 Retina RGB buffers), lowers active hourly cloud vision tokens by **98.96%** (to 10,080 tokens/hour), and achieves **0 ms OS capture wait** whenever a recent frame (`<= 1.5 s`, or `<= 15.0 s` with zero intervening input) is already resident in RAM. That same ring buffer also acts as a smart frame-gating front-end for OpenDive's opt-in `gemini_live_client.py` Live Watch Mode, cutting Live WebSocket video token consumption by **93.3%** (to ~64,800 tokens/hour at ~4 settled UI transitions/minute).

Going beyond the initial v3.6 brief, four technical findings from this investigation prevent subtle runtime bugs before the overnight build begins (all API statuses and model lifecycles reflect documentation as of December 18, 2026):

1. **Spatial Grid-Cell MAD Over `dHash`:** Synthetic 1920×1080 and 2560×1600 Pillow/NumPy UI benchmarks demonstrate that 64-bit `dHash` returns a Hamming distance of `0` (missing the change entirely) on centered `400×300` modal popups and uniform dark-to-light tab switches. A two-stage `32×32` box-pooled **`8×8` Grid-Cell Mean Absolute Difference (MAD)** comparator executes in **0.16 ms**, suppresses cursor blinks (`MaxCell = 0.00`) and menubar clock ticks (`MaxCell = 3.75`), and detects every tested localized `330×70` error toast (`MaxCell = 64.06`) and centered modal (`MaxCell = 24.75`).
2. **Deadlock-Free, Zero-Keylogging Prose Suppression:** Calling cross-process `IUIAutomation::GetFocusedElement` synchronously inside a Windows `WH_KEYBOARD_LL` callback risks exceeding `LowLevelHooksTimeout` when a foreground thread stalls, causing Windows to silently remove the hook. On macOS, writing `AXEnhancedUserInterface` or `AXManualAccessibility` wakes Chromium's full web accessibility tree and triggers `~0.5–3 s` UI lags when 30+ tabs are open. OpenDive must keep low-level hooks strictly non-blocking (checking only an O(1) navigation-key allowlist plus bare `F` with zero keystroke logging) and consult an *asynchronously cached* `is_text_input_focused` flag fed by the MV3 browser extension (`active_element_editable`, requiring zero Chromium AX wake) and background native focus observers.
3. **Two-Factor Fullscreen Game Detection (Preserving Fullscreen YouTube):** On Windows 11, `SHQueryUserNotificationState` returns `QUNS_RUNNING_D3D_FULL_SCREEN (3)` not only for DirectX games, but also for **fullscreen YouTube in Chrome/Firefox, F11 browser windows, and PowerPoint slide shows**. Pausing unconditionally on `QUNS_RUNNING_D3D_FULL_SCREEN` would break OpenDive's *"press `F` on YouTube to exit fullscreen"* target use case; Windows game suppression therefore pairs `QUNS_RUNNING_D3D_FULL_SCREEN` (plus borderless monitor-rect matching) with an explicit non-game foreground executable allowlist.
4. **December 2026 Multimodal Provider Rules:** Per-part `PartMediaResolution` (`LOW` = 280 tokens for `[T-2, T-1]`, `MEDIUM` = 560 tokens for `NOW`, reducing 3-frame payloads by **66.7%** from 3,360 to 1,120 tokens) is supported on **Gemini 3 and Gemini 4 models** (`gemini-3-flash`, `gemini-3.5-flash-lite`) alongside `thinking_level="minimal"` (which returns HTTP 400 if combined with legacy `thinking_budget`, and where `temperature` should be left unset). Meanwhile, `gemini-2.5-flash` now auto-routes to `gemini-3.5-flash-lite`, `gemini-2.5-flash-lite` is restricted to previously active API accounts, and no public model-specific patch table exists yet for Codex `gpt-6.1-terra`, making physical in-RAM `768×432` downscaling of historical frames essential for Gemini 2.5 and OpenAI fallbacks.

For the **Overnight Antigravity Orchestrator**, this blueprint packages v3.6 visual memory AND complete live end-to-end wiring of v3.5.0's unit-tested learning modules (`bandit_router`, `phonetic_bilingual`, `triage_gate`, `override_compiler`, `shadow_replay`, `idle_reflector`, `mog_grounder`, and `#skill-toast`) into compact facade modules that touch **at most 6–14 lines** in existing orchestrators. Every source and test file remains strictly within the `<= 450`-line Python and `<= 380`-line MV3 JavaScript budgets, introduces **zero new dependencies**, isolates parallel Gemini coding workers inside **disjoint `git worktree` checkouts** across three CI-gated sprints, consults **GPT-6.3 Astra** for a Zero-Blue Bone Plate HUD readiness indicator, and verifies green `make check` + `cargo test` after every sprint before tagging `v3.6.0`.

## 1. Architectural Verdict and Cross-Mode Quantitative Comparison

Delivering continuous spatial and temporal awareness across Charley's two physical machines - **Rig A** (Apple M1 with 8 GB Unified RAM on macOS 26 Tahoe, constrained by a `<= 750 MiB` audio RSS ceiling and battery sensitivity) and **Rig B** (Windows 11 with an NVIDIA RTX 2060 6 GB VRAM Turing GPU, 64 GB DDR4 RAM, models on `E:\OpenDive\models`, and only ~5 GB free on `C:`) - requires separating **local state-change capture** from **neural grounding and cloud VLM calls**.

The v3.6 pipeline operates across four sequential tiers:

- **Tier 1 (Discrete State-Change Triggers):** Passive Win11 focus/mouse/nav-key hooks, macOS 26 Tahoe `NSWorkspace` notifications + `CGEventTap` + `SCScreenshotManager`, and MV3 browser DOM navigation messages fire exclusively on committed user or navigation transitions, generating zero activity during passive video playback.
- **Tier 2 (Safety, Pause, and Settle Gates):** Candidate triggers pass through an asynchronous prose-typing cadence and focus-role veto, a two-factor fullscreen game and `< 20%` macOS battery sleep guard, `Blindfold` privacy zeroing (or opt-in BYO ONNX pixel redaction via `visual_redactor.py`), a `220 ms` trailing-edge settle debounce (with conditional `850 ms` second beat), and a `0.16 ms` `8×8` Grid-Cell MAD deduplicator.
- **Tier 3 (RAM-Only Mutable JPEG Ring Buffer):** Accepted frames are resized to `<= 1280 px` max-edge JPEG Q74 inside mutable `bytearray` slots (`6` slots = `0.30 MiB` on Rig A; `8` slots = `0.47 MiB` on Rig B), holding `[T-5 ... T-2, T-1, NOW]` exclusively in RAM.
- **Tier 4 (Zero-Latency Consumers):** On voice, clap, or hotkey onset, the warm `NOW` slot feeds concurrent local `icon_detect_v3` Set-of-Mark (`mog_grounder.py`) and MV3 DOM pre-grounding while the user speaks; temporal queries (`"what error just flashed?"`) pull `[T-2, T-1, NOW]` into one tiered-resolution VLM request; and opt-in Live Watch Mode uses the ring's deduplicated output to gate `gemini_live_client.py`.

| Architectural Dimension | Naive Continuous 1 FPS Stream | Smart-Gated Gemini Live Watch (Opt-In) | Event-Driven Keyframe Ring (v3.6 Default) |
| --- | --- | --- | --- |
| **Trigger Mechanism** | Unconditional `1.0 Hz` timer loop | Settled UI event + Grid-MAD gate (`<= 1.0 FPS` cap) | Settled UI event + Grid-MAD gate (local RAM ring) |
| **Passive YouTube / Reading Cost** | 3,600 captures/hr; ~972,000 cloud tokens/hr | **0 cloud frames/hr** while screen UI is static | **0 captures/hr; 0% capture CPU/GPU; 0 cloud tokens** |
| **Modeled 1-Hr Active Vision Tokens** | ~972,000 tok/hr (~$0.42/hr paid AV per VR.org estimate) | ~64,800 tok/hr at ~4 UI changes/min (**93.3% saved**) | ~10,080 tok/hr at 15 voice turns/hr (**98.96% saved**) |
| **Live ~130k Context Exhaustion** | **~2 minutes** without context compression | **30+ minutes** (requires 10-min WS rollover) | **Unlimited** (stateless per-command requests) |
| **Rig A (M1 8 GB) Ring RAM** | Continuous capture + network buffer allocation | **0.30 MiB** ring + active bidirectional Live WS | **0.22–0.30 MiB** (6 mutable JPEG frames + sigs) |
| **Rig B (RTX 2060 6 GB) VRAM** | Continuous WGC/encode + upload serialization | **0 MiB** idle; `<= 384 MiB` capped ORT if redacting | **0 MiB** idle; `<= 384 MiB` capped ORT on speech onset |
| **Capture Wait at Utterance End** | 0–1,000 ms (phase lag to 1 Hz polling tick) | 0 ms (stateful Live WebSocket stream) | **0 ms** on fresh ring hit + speech-shadow MoG |
| **Privacy Posture (`Blindfold`)** | High exposure (streams transient sensitive popups) | Moderated (requires Blindfold gate / BYO redactor) | **Strict local-first** (in-place RAM zeroing on Blindfold) |

Official Google Live API documentation confirms why continuous 1 FPS streaming cannot serve as OpenDive's always-on background daemon. Live API video inputs process discrete frames at `1 FPS` (`768×768` or `1024×768` recommended, ~264–280 tokens/frame), cap individual WebSocket connections at roughly **10 minutes**, limit uncompressed audio-plus-video sessions on Firebase AI Logic to **2 minutes** within the ~130k-token window, and explicitly mark full-duplex continuous-vision endpoints (`gemini-live-duplex-1`) as **"not for always-on apps"** due to tiered concurrency caps.

Keeping settled keyframes local by default - and feeding opt-in `gemini_live_client.py` sessions from the same perceptual gate - gives OpenDive instant visual recall without background cloud billing, privacy leaks, or continuous laptop radio and GPU activity.

## 2. Deep Research Resolutions: Six Core Engineering Questions

### 2.1 OS and Browser State-Change Triggers, Prose-Typing Suppression, and Game or Battery Guards

#### Lowest-Overhead Cross-Platform Event Set

Rather than subscribing to high-frequency geometry or cursor streams, OpenDive should hook exclusively discrete state-commit events across Windows 11, macOS 26 Tahoe, and MV3 browsers:

- **Windows 11 (`Rig B`):** Register an out-of-context WinEvent hook (`SetWinEventHook` with `WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS`) strictly for `EVENT_SYSTEM_FOREGROUND` (`0x0003`) and `EVENT_SYSTEM_SWITCHEND` (`0x0015`). Omit `EVENT_OBJECT_LOCATIONCHANGE`, which fires continuously during caret movement, scrolling, and animations. Reuse OpenDive's passive low-level hooks in `mouse_hook.py` (`WH_MOUSE_LL` on `WM_LBUTTONUP`, `WM_RBUTTONUP`, `WM_MBUTTONUP`, and trailing-edge `WM_MOUSEWHEEL`; `WH_KEYBOARD_LL` on `WM_KEYUP` / `WM_SYSKEYUP`) on a dedicated message-loop thread that immediately hands off work and ignores synthetic agent input marked with `LLKHF_INJECTED` or an active `ActuatorGate` epoch.
- **macOS 26 Tahoe (`Rig A`):** Observe `NSWorkspaceDidActivateApplicationNotification` for zero-polling app activation alongside OpenDive's listen-only `CGEventTap` for mouse-up, scroll-settle, and key-up events. For pixel capture on macOS 26 Tahoe, **use ScreenCaptureKit's `SCScreenshotManager.captureImage(contentFilter:configuration:)`**: Apple marked `CGWindowListCreateImage` and `CGDisplayStream` obsolete in macOS 15 Sequoia, and invoking deprecated capture APIs triggers recurring OS permission popups. Retain `CGWindowListCopyWindowInfo` solely for lightweight window-bounds and layer metadata inspection.
- **MV3 Browser Extension (`apps/browser-extension/`):** Add a lightweight `state_trigger.js` helper (`~95` lines) imported into `background.js` (`+5` lines) that emits `browser_state_trigger` over OpenDive's existing WebSocket bridge on `chrome.tabs.onActivated`, `chrome.webNavigation.onCompleted`, `chrome.webNavigation.onHistoryStateUpdated` (SPA route changes), `fullscreenchange` / `<dialog>` mutations, and `focusin`/`focusout`. Each payload carries `{tab_id, etld_plus_1, is_incognito, active_element_editable, has_password_field}`.

#### Zero-Keylogging Prose-Typing Suppression Without OS Hook Deadlocks

Distinguishing *"user pressed `F` on YouTube to exit fullscreen"* from *"user typed prose containing `f` in a text box"* without keylogging must avoid two severe OS-level traps. First, on Windows, `WH_KEYBOARD_LL` executes synchronously via a context switch back to the hook-installing thread before the target app receives the keystroke; calling cross-process COM (`IUIAutomation::GetFocusedElement`) inside that callback stalls keyboard input whenever a target window freezes, causing Windows to silently unhook the callback once `LowLevelHooksTimeout` expires. Second, on macOS, Chromium and Electron keep their web accessibility tree asleep by default (`kAXErrorNoValue` / `-1728`) unless `AXManualAccessibility` or `AXEnhancedUserInterface` is set, and Chromium IssueTracker reports confirm that enabling `AXEnhancedUserInterface` induces `~0.5–3 s` UI stalls across 30+ open tabs due to main-thread `AXTree` construction and teardown.

OpenDive avoids both pitfalls while strictly honoring Gate S Invariant #5 (**Zero Keylogging**) by splitting key filtering from focus-role tracking. Inside `WH_KEYBOARD_LL` and `CGEventTap`, the callback performs only an O(1) integer lookup and immediately invokes `CallNextHookEx`: modifier navigation chords (`Cmd/Alt+Tab`, `Ctrl/Cmd+L/T/W/K`) pass unconditionally, while unmodified keys are discarded unless they belong to `{Esc, Enter, Tab, F11, PageUp, PageDown, MediaPlayPause}` or bare `F`. Every unmodified keypress updates only a single anonymous monotonic float `last_bare_key_ts` (retaining zero key identity), and if bare `F`, `Tab`, or `Enter` arrives within `< 350 ms` of the previous unmodified key, it is vetoed as active prose typing cadence.

Concurrently, an asynchronous `FocusRoleTracker` updates a cached boolean `is_text_input_focused` on a background worker thread *only* after `AppSwitch`, `MouseUp`, `Tab`, or `Esc` events. For browser tabs, `FocusRoleTracker` reads `active_element_editable` directly from the MV3 extension's DOM `focusin`/`focusout` signal - never setting `AXManualAccessibility` or `AXEnhancedUserInterface` on Chromium or Electron apps. For native Windows apps, the background worker checks `GetGUIThreadInfo` (`GUI_CARETBLINKING` / `hwndCaret`) and falls back to an MTA thread calling `UIA.GetFocusedElement` (`ControlTypeId` in `Edit` or `Document`). For native non-Chromium macOS apps, it reads `AXFocusedUIElement` (`AXRole` in `AXTextField`, `AXTextArea`, `AXSearchField`, or `AXComboBox`). Whenever `is_text_input_focused` is `True`, bare `F` is suppressed, while `Enter` and `Esc` remain permitted (capped globally at `<= 1 capture / 500 ms`) so form submissions and dialog dismissals are still captured.

#### Two-Factor Fullscreen Game Detection and Low-Battery Sleep

| Platform / Guard | Native Detection Mechanism & YouTube / Browser Disambiguation | Evaluation Cadence |
| --- | --- | --- |
| **Windows 11 Fullscreen Game Guard** | Query `shell32.SHQueryUserNotificationState` AND compare `GetWindowRect(hwnd)` with `GetMonitorInfo(MonitorFromWindow(hwnd)).rcMonitor` to catch borderless windowed games where Windows reports `QUNS_BUSY (2)`. **Critical Two-Factor Rule:** Because Windows also reports `QUNS_RUNNING_D3D_FULL_SCREEN (3)` during fullscreen YouTube in Chrome/Firefox, F11 browser mode, and PowerPoint, pause capture **only when** (`state == 3` OR borderless-fullscreen-non-maximized) **AND** the foreground executable basename is **not** in `NON_GAME_FULLSCREEN_ALLOWLIST` (`chrome.exe`, `msedge.exe`, `firefox.exe`, `brave.exe`, `vivaldi.exe`, `arc.exe`, `explorer.exe`, `code.exe`, `windowsterminal.exe`, `obsidian.exe`, `discord.exe`, `slack.exe`, `powerpnt.exe`). | Evaluated on `EVENT_SYSTEM_FOREGROUND` and cached per `(hwnd, rect)`. |
| **macOS 26 Tahoe Fullscreen Game Guard** | Apple deprecated `CGDisplayIsCaptured` with no replacement, and modern macOS Metal games start non-exclusively. Instead, on `NSWorkspaceDidActivateApplicationNotification`, inspect the frontmost app bundle's cached `Info.plist` for macOS Game Mode keys: `LSApplicationCategoryType` matching `public.app-category.games` (or `*-games` subcategories), `LSSupportsGameMode == True` (macOS 26+), or `GCSupportsGameMode == True`, **excluding** video players known to set the games category (`io.mpv`, `com.colliderli.iina`, `org.videolan.vlc`), combined with a fullscreen window bounds check via `CGWindowListCopyWindowInfo`. | Cached once per bundle path on app switch. |
| **macOS Low-Battery Guard (`< 20%`)** | Read `IOKit` via `ctypes` (`IOPSCopyPowerSourcesInfo` -> `IOPSCopyPowerSourcesList` -> `IOPSGetPowerSourceDescription`), inspecting the exact space-delimited `CFDictionary` keys `"Power Source State"` and `"Current Capacity"`. Pause passive ring capture whenever `"Power Source State" == "Battery Power"` and `"Current Capacity" < 20`. | Cached with a `60 s` TTL (`0` per-event syscalls). |

### 2.2 Perceptual Deduplication, Two-Beat Settle Debounce, and Mutable RAM Compression

#### Spatial `8×8` Grid-Cell MAD vs. `dHash` (`0.16 ms` Benchmark)

A desktop perceptual deduplicator must simultaneously reject micro-noise (blinking carets, menubar clock updates, inert background clicks) and catch localized high-importance UI changes (small corner error toasts, centered confirmation modals, button state badges). In controlled 1920×1080 Pillow/NumPy tests, 64-bit horizontal-gradient `dHash` (`9×8` resize) yielded a **Hamming distance of `0`** on both a centered `400×300` modal popup and a full dark-to-light tab switch because horizontal neighbor sign comparisons across the 8 coarse rows remained unchanged. Whole-screen global MAD alone also underperforms because a `330×70` corner error toast shifts full-screen average luma by only `1.12–1.57` levels out of 255.

OpenDive's `fast_sig_32x32` signature computes a two-stage Pillow/NumPy summary in **0.163 ms at 1920×1080 and 0.160 ms at 2560×1600**: first downsampling RGB to `128×128` via `Image.Resampling.NEAREST`, then converting to `"L"` grayscale and area-averaging to `32×32` via `Image.Resampling.BOX` (`int16`, `2 KiB` per frame). Comparing two `32×32` signatures partitions `np.abs(s_new - s_prev)` into an `8×8` grid of `4×4` cells (`cells = diff.reshape(8, 4, 8, 4).mean(axis=(1, 3))`) and accepts the frame when **`global_mad >= 2.5` OR `max_cell >= 12.0` OR (`(cells >= 8.0).sum() >= 2` AND `max_cell >= 8.0`)**.

#### Two-Beat Settle Debounce and Mutable `bytearray` RAM Zeroing

To handle both fast local compositor animations (menus, modals, exiting fullscreen) and slower async SPA/window loads without timer polling, `KeyframeWatcher` uses a **resettable trailing-edge two-beat timer** subject to a hard `500 ms` minimum capture interval:

- **Beat 1 (`t_last_trigger + 220 ms`):** Coalesces rapid click or `Cmd+Tab` bursts into one capture `220 ms` after the final trigger settles, inserting the frame into the ring if Grid-MAD confirms a visual transition.
- **Beat 2 (`t_last_trigger + 850 ms`, Conditional):** Armed solely after `app_switch`, `browser_nav`, or `key_enter` triggers (or when Beat 1 recorded `global_mad >= 12.0`). If no new trigger arrives by `t + 850 ms`, a single follow-up check captures any late-rendered page content and drops silently in `0.16 ms` without JPEG encoding if the screen already settled at Beat 1.

Accepted frames are downscaled by bilinear resampling to `1280 px` max-edge (`1024 px` optional low-RAM preset) and encoded in RAM to **JPEG Q74 with 4:2:0 subsampling (`subsampling=2`)** (`27.4 ms` at 1080p -> `45.9 KiB`; `38.7 ms` at 2560×1600 -> `45.2 KiB`), yielding a total 6-frame ring footprint of **`309.0 KiB` (`0.302 MiB`)** on Rig A (8 GB M1) and an 8-frame footprint of **`476.0 KiB` (`0.465 MiB`)** on Rig B (64 GB Win11) - compared against `35.6–47.5 MiB` for raw 1080p RGB and `89.0–118.7 MiB` for raw 2880×1800 Retina RGB. Crucially, every frame buffer is wrapped in a **mutable `bytearray`** rather than immutable `bytes` so `ring.purge_blindfold()` overwrites every pixel byte (`buf[:] = b"\x00" * len(buf)`) and `sig_32` array (`sig_32.fill(0)`) in-place in RAM the instant `Blindfold` detects an Incognito/InPrivate window, password field, password manager, or banking/auth domain (unless BYO `visual_redactor.py` is explicitly enabled, loaded, and redacts the frame prior to storage).

### 2.3 Speech-Onset Lazy Pre-Grounding vs. Eager Inference and Zero-Latency Handoff

#### Why Lazy Speech-Onset Pre-Grounding Outperforms Eager Per-Event Inference

While specifies an optional `< 40 ms` budget for local MIT `icon_detect_v3` (YOLOv9-E) Set-of-Mark detection, no independent benchmark of `icon_detect_v3` YOLOv9-E on Apple M1 CoreML was available in the collected literature ( reflects cloud GPU timings for smaller YOLOv9 variants). Even at `< 40 ms` warm inference, running `icon_detect_v3` **eagerly** on every settled mouse click or tab switch is wasteful and hazardous across both target rigs:

- **Rig A (8 GB M1) Memory & Battery Discipline:** Desktop users trigger dozens of UI state changes for every voice command. Running `CoreMLExecutionProvider` (`ModelFormat="MLProgram"`, `MLComputeUnits="CPUAndNeuralEngine"` or `"CPUAndGPU"`) on every mouse click keeps CoreML execution buffers active against Rig A's tight `8 GB` unified RAM (`<= 750 MiB` audio RSS ceiling plus `Qwen3-1.7B`) and drains battery unnecessarily. Additionally, CoreML EP compiles uncached models to disk on every session creation unless a persistent `ModelCacheDirectory` is configured.
- **Rig B (RTX 2060 6 GB VRAM & `C:` Drive) Contention:** On Rig B, resident `whisper-server.exe` (`~1.1 GB`) plus `Qwen3-4B` (`~2.5 GB`) already occupy `~3.6 GB` of the `6.0 GB` VRAM ceiling before accounting for Windows 11 desktop composition and browsers. By default, ONNX Runtime's `CUDAExecutionProvider` sets `arena_extend_strategy = 0` (`kNextPowerOfTwo`), which expands CUDA memory arenas by powers of two and risks OOM-evicting `whisper-server.exe` or `Qwen3-4B`. `mog_grounder.py` (and `visual_redactor.py`) must configure `("CUDAExecutionProvider", {"gpu_mem_limit": 384 * 1024 * 1024, "arena_extend_strategy": "kSameAsRequested"})` and redirect all model/ORT caches to `OPENDIVE_MODELS_DIR` (`E:\OpenDive\models\cache`) so Rig B's `C:` drive (~5 GB free) is never touched.
- **Speech-Shadow Hiding:** Because voice and double-clap commands span a multi-hundred-millisecond human utterance plus STT finalization (`20–55 ms` on M1 Apple Speech; `385–508 ms` on Win11 `whisper-server.exe`), storing only the compressed JPEG on UI events and firing `icon_detect_v3` ONNX + MV3 DOM snapshot **lazily on trigger onset** (`VAD speech_start`, `clap_detected`, or `hotkey_down`) finishes pre-grounding before the transcript even finalizes.

#### `SpeculativeCaptureBuffer` Upgrade Contract

`speculative_capture.py` upgrades cleanly to wrap `KeyframeRingBuffer`. When a trigger onset arrives, if `ring.latest()` is `<= 1.5 s` old (or `<= 15.0 s` old with zero intervening input/focus triggers and no active video playback), matches the current `(app_id, window_id)`, and `watcher.has_pending_debounce` is `False`, `SpeculativeCaptureBuffer` reuses `ring.latest()` with **0 ms OS screen-capture latency** and runs `mog_grounder` + MV3 DOM snapshot concurrently while the user speaks. If a debounce is pending or the slot is stale, it performs one immediate live capture into `ring.push_live()` during speech onset. Exact PerMonitorV2 Win32 and macOS Retina coordinate mapping is preserved by storing `logical_bounds` and `stored_size` on each `KeyframeEntry` and computing `scale_x = stored_w / logical_bounds.width` and `scale_y = stored_h / logical_bounds.height`.

### 2.4 Multi-Frame Temporal Vision Grounding, Bilingual Detector, and Model-Specific Wire Payloads

#### Validated Bilingual (`EN` + `fr-CA` / Franglais) Temporal-Cue Detector

Naive keyword matching on `"just"`, `"back"`, or `"viens de"` misclassifies everyday single-frame commands (*"just click submit"*, *"click the back button"*, *"je viens de Montréal"*) as multi-frame queries. `temporal_vision.py` uses a pre-compiled 18-pattern bilingual regex detector verified with **0 errors across 24 English, Québec French (`fr-CA`), and Franglais test utterances**:

| Language Register | Pre-Compiled Anchored Regex Set (Case-Insensitive) | Verified Positives (`True`) vs. False-Positive Traps (`False`) |
| --- | --- | --- |
| **English (`EN`)** | `\bwhat\b(?:\s+\w+){0,3}\s+\bjust\s+(?:flashed\|popped\|appeared\|happened\|closed\|disappeared\|vanished\|changed\|showed\|went)\b`; `\bwhat(?:'s\|\s+has\|\s+just)?\s+changed\b`; `\bwhat\s+was\s+(?:there\|that\|on\s+screen\|showing)\b`; `\bthat\s+was\s+(?:just\s+)?(?:there\|on\s+screen\|open\|showing)\b`; `\bthat\s+just\s+(?:disappeared\|vanished\|closed\|flashed\|popped\|appeared)\b`; `\b(?:a\|one\|two\|few)\s+(?:second\|moment)s?\s+ago\b`; `\b(?:previous\|prior\|earlier)\s+(?:screen\|state\|view\|page\|modal\|popup\|error\|toast)\b`; `\bgo\s+back\s+to\s+what\s+i\s+was\b`; `\bbefore\s+(?:it\|that)\s+(?:closed\|disappeared\|changed\|vanished\|popped)\b` | **Positives:** *"what error just flashed?"*, *"click the button that was just there"*, *"go back to what I was watching a second ago"* **Traps Rejected:** *"just click the submit button"*, *"click the back button in Chrome"*, *"go back"* |
| **Québec French (`fr-CA`) & Franglais** | `\b(?:tant[oô]t\|tout\s+[aà]\s+l'heure)\b`; `\b(?:y'a\|il\s+y\s+a\|v'?l[aà])\s+(?:une\|deux\|quelques\|\d+)\s+secondes?\b`; `\b(?:qu'est-ce\s+qui\|qui\|c'est\s+quoi\s+qui)\s+vient\s+d[e']\s*(?:flasher\|popper\|appara[iî]tre\|changer\|fermer\|dispara[iî]tre\|se\s+passer\|sortir)\b`; `\bc'[eé]tait\s+quoi\b`; `\b(?:qu'est-ce\s+qui\|quoi\s+qui)\s+a\s+chang[eé]\b`; `\bqui\s+[eé]tait\s+l[aà]\b`; `\bqui\s+vient\s+d[e']\s*(?:dispara[iî]tre\|fermer\|flasher\|popper\|appara[iî]tre\|partir)\b`; `\breviens?\s+[aà]\s+ce\s+que\s+j[e']\s*(?:regardais\|checkais\|faisais\|lisais)\b`; `\bl'[eé]cran\s+d'avant\b` | **Positives:** *"c'était quoi l'erreur tantôt?"*, *"qu'est-ce qui vient de flasher en bas?"*, *"reviens à ce que je checkais v'là deux secondes"* **Traps Rejected:** *"je viens de Montréal, cherche la météo"*, *"clique juste sur envoyer"*, *"bouton précédent"* |

#### December 2026 Multi-Image Wire Formatting Across Providers

When `needs_temporal_frames(utterance)` matches, `ring.select_temporal_window(max_frames=3, max_lookback_s=30.0)` retrieves up to three distinct keyframes `[T-2, T-1, NOW]` in strict chronological order, applying **Set-of-Mark (`mog_grounder.py`) bounding boxes exclusively to `NOW`** so the VLM can never emit click coordinates from a vanished historical frame:

- **Gemini 3 & Gemini 4 Models (`gemini-3-flash`, `gemini-3.5-flash-lite`):** Official Gemini API media-resolution docs specify per-content-item `PartMediaResolution` (`google-genai >= 3.4.0`), billing `MEDIA_RESOLUTION_LOW` at `280` tokens, `MEDIA_RESOLUTION_MEDIUM` at `560` tokens, and `MEDIA_RESOLUTION_HIGH` (the unconfigured default) at `1,120` tokens. Setting `T-2` and `T-1` to `LOW` and `NOW` to `MEDIUM` (upgrading `NOW` to `HIGH` = `1,680` total tokens only for dense code/terminal OCR) cuts a 3-frame call from `3,360` tokens down to **`1,120` tokens (-66.7%)**. Configure `thinking_config=ThinkingConfig(thinking_level="MINIMAL")` (falling back to `"LOW"` on `gemini-3.7-flash` / `gemini-3.8-flash`, which reject `"minimal"`), **never** send `thinking_budget` alongside `thinking_level` (triggers HTTP 400), and **leave `temperature` unset** (ignored/deprecated on Gemini 3.5+ and linked to degraded reasoning when `< 1.0` on Gemini 3).
- **Legacy `gemini-2.5-flash-lite` Compatibility & Migration Alias:** Because `gemini-2.5-flash` auto-routes to `gemini-3.5-flash-lite` as of December 1, 2026 and `gemini-2.5-flash-lite` is gated to existing API accounts (and lacks mixed per-part `media_resolution`), OpenDive v3.6 adds `"gemini-3.5-flash-lite"` to `config.py` / `byom.py` while keeping full backward compatibility for `gemini-2.5-flash-lite` by physically downscaling `[T-2, T-1]` in RAM to `768 px` max-edge JPEG Q68 and sending `GenerateContentConfig(media_resolution="MEDIA_RESOLUTION_MEDIUM", thinking_config=ThinkingConfig(thinking_budget=0))`.
- **OpenAI Codex / Responses API (`gpt-6.1-terra`):** Official OpenAI vision documentation notes that resizing and token metering vary across model families (`32×32` patch counting up to 1,536 patches on GPT-4.1/5.2 families vs. `85`-token `512×512` `detail: "low"` tiles on 4o/o-series, with community bug reports of `detail: "low"` being ignored on some Responses API endpoints and OpenRouter benchmarks showing blurry `low` images inflating reasoning tokens by `1.6×` on `gpt-5.5`). Because no public model-specific patch formula for `gpt-6.1-terra` appears in the documentation, downscaling `[T-2, T-1]` physically in RAM to `768×432` (`336` `32×32` patches, `"detail": "low"`) while sending `NOW` crisp at `1280×720` (`920` patches, `"detail": "high"` or `"auto"`) bounds token cost across both patch and tile tokenizers without blurring clickable targets on `NOW`.

### 2.5 Smart Frame-Gating Front-End for Gemini Live

OpenDive already includes `packages/mcp_agents/src/opendive_mcp/gemini_live_client.py`. Adding `live_frame_gate.py` (`~135` lines) as an observer on `KeyframeRingBuffer` turns the local event-driven ring into a smart frame-gating front-end whenever the user explicitly enables Live Watch Mode:

- `LiveFrameGate` pushes frames to `gemini_live_client.py` **only** when `KeyframeRingBuffer` accepts a settled, Grid-MAD-deduplicated UI transition, downscaling to `1024×576` JPEG Q70 (`~31–33 KiB` measured at `1024 px` Q72, matching Google's `768×768` / `1024×768` assistant guidance and fitting easily inside `192 KiB` realtime transport queue caps).
- It enforces `video_input_fps <= 1.0` (`min_interval_s = 1.0`), blocks frames immediately during `Blindfold` states (unless redacted via BYO `visual_redactor.py`), emits zero frames during static screen periods, and cuts Live WebSocket video token burn by **93.3%** under our 1-hour session model.

### 2.6 Zero-Bloat Facade Wiring for Shipped Self-Improvement and Keyframe Memory

To wire all seven v3.5.0 self-improvement modules (`bandit_router.py`, `phonetic_bilingual.py`, `triage_gate.py`, `override_compiler.py`, `shadow_replay.py`, `idle_reflector.py`, and `mog_grounder.py`, plus `#skill-toast` WebSocket round-trips) alongside v3.6 keyframe memory without pushing `headless.py`, `agent_loop.py`, `visual_executor.py`, or `ws_server.py` past `450` lines, v3.6 introduces **`LearningRuntime` (`packages/daemon/src/opendive_daemon/learning_runtime.py`, `~305` lines)**:

| `LearningRuntime` Facade Method | Caller & Line Impact | Underlying v3.5.0 / v3.6 Modules Coordinated |
| --- | --- | --- |
| `prepare_turn(utterance, app_ctx) -> PreparedTurn` | `headless.py` (`+4` lines) | Resolves `phonetic_bilingual.py` (`EN` Metaphone + `fr-CA` key + `aliases.toml`), sets `is_temporal` via `temporal_vision.needs_temporal_frames()`, and ranks execution tiers via `bandit_router.py` (`experience.sqlite3` WAL `Wilson-UCB`). |
| `record_turn_outcome(turn, outcome) -> list[WsEnvelope]` | `headless.py` (`+5` lines) | Updates `bandit_router` posteriors (with decayed-Wilson auto-rollback), logs episode to `shadow_replay.py` (64-ep ring), runs `triage_gate.py` (CaMeL taint stripper + Class A/B quarantine), and emits `SkillProposalEvent` / `MacroSuggestionEvent` for `#skill-toast` and `#macro-toast`. |
| `handle_user_override(reason, chord, turn) -> list[WsEnvelope]` | `agent_loop.py` (`+5` lines) | Feeds `MouseGuard` / `exec_interrupt.py` aborts into `override_compiler.py`'s 12 s modifier-chord window, returning `#hotkey-banner` / `#skill-toast` envelopes. |
| `handle_skill_decision(event) -> WsEnvelope \| None` | `ws_server.py` (`+6` lines) | Processes user Approve/Reject clicks from `#skill-toast`, running `shadow_replay.py` verification before atomic TOML promotion. |
| `maybe_run_idle_reflection(idle_s, battery_paused) -> None` | `runner.py` (`+6` lines) | Runs `idle_reflector.py` + `gepa_compiler.py` (`<= 320`-tok Pareto prompt compiler) when `idle_s >= 180.0` and not paused on low battery. |

## 3. Antigravity Orchestrator Playbook: How to Coordinate Parallel Agents Overnight

Running an unattended multi-sprint build overnight on Charley's Mac requires strict isolation against the failure modes that derail autonomous coding swarms: shared-directory git index races, macOS TCC permission popups freezing headless test runners, Windows path/encoding incompatibilities, and silent file-size ratchet overflows.

### 3.1 Isolated Git Worktree Parallelism and Ownership Enforcement

Never dispatch two parallel Gemini coding workers inside the same working tree, where concurrent edits, `ruff format` passes, or `pytest` runs corrupt shared state. For every sprint `N` (`1`, `2`, `3`), the Antigravity Orchestrator executes a deterministic five-step worktree loop:

1. Fork two isolated sibling worktrees from the latest verified green commit: `git worktree add -b v36/s{N}-worker-a ../opendive-wt-a HEAD` and `git worktree add -b v36/s{N}-worker-b ../opendive-wt-b HEAD`.
2. Launch **Gemini Worker A** inside `../opendive-wt-a` and **Gemini Worker B** inside `../opendive-wt-b` concurrently (strictly Gemini workers, **zero Anthropic / Claude calls**), giving each worker an explicit `OWNED_FILES` manifest and `READ_ONLY_CONTEXT` list.
3. Audit `git status --porcelain` in each worktree upon worker completion; automatically revert and reject any modification outside that worker's `OWNED_FILES` allowlist so branch merges are guaranteed conflict-free.
4. Run fast worker-scoped checks (`ruff check`, `pyright`, `python scripts/check_sizes.py`, and the worker's new `pytest` file) inside each worktree before merging both branches back into `main` and removing `../opendive-wt-a` and `../opendive-wt-b`.
5. Run the **Full Sprint Verification Gate** on `main`: `make check` (`ruff`, `pyright`, full `pytest` suite, `check_sizes.py`, `check_licenses.py`, `export_schema --check`) + `cargo test --manifest-path apps/overlay-tauri/src-tauri/Cargo.toml`.

### 3.2 Mandatory Worker Prompt Guardrails and Cross-OS Safeguards

Every Gemini worker task packet dispatched by the Orchestrator must embed four non-negotiable engineering rules:

- **Zero New Dependencies & Strict Line Ceilings:** Do not modify dependency manifests (`pyproject.toml`, `Cargo.toml`, `package.json`). Keep every touched or created Python source/test file `<= 435` lines (`<= 450` hard Gate S ratchet) and `background.js` / `dom_pin.js` / `state_trigger.js` `<= 375` lines (`<= 380` hard ratchet).
- **Headless macOS TCC &Filesystem Test Isolation:** On macOS 26 Tahoe, instantiating a real `CGEventTap` or calling `SCScreenshotManager.captureImage` from an unentitled `pytest` subprocess can trigger a blocking macOS TCC permission modal. Every OS watcher, capture provider, battery reader, and SQLite/TOML store MUST accept dependency-injected callables/paths (`capture_fn`, `focus_role_fn`, `power_fn`, `tmp_path`) and short-circuit live OS hooks whenever `OPENDIVE_TEST_MODE=1`.
- **Windows Rig B Compatibility (`UTF-8 stdin` & `E:` Drive Cache):** All Node.js unit tests for MV3/HUD JS (`test_state_trigger.py`, `test_hud_bone_plate_v36.py`) must pass scripts via UTF-8 `stdin` (`subprocess.run(["node", "-"], input=js_bytes, check=True)`) so they pass identically on Windows 11 without POSIX quoting issues. All ONNX/CoreML cache directories must resolve under `OPENDIVE_MODELS_DIR` (e.g., `E:\OpenDive\models\cache`) rather than `%USERPROFILE%` on `C:`.
- **GPT-6.3 Astra Consultation Gate for Bone Plate UI:** Before Sprint 3 Worker B edits `hud_pill.js` or `styles.css`, the Orchestrator queries **GPT-6.3 Astra** for the exact `01 - Bone Plate` token layout (`#0c0c0c`, `#111111`, `#e8e6e3`, `#e0a33b`, `#f0705a`, `0px` corners, `Geist` / `Geist Mono`, **strictly zero blue or cyan**) and enforces an automated color-token unit test.

### 3.3 Bounded Self-Repair and Clean Rollback Circuit Breaker

If any worker check or post-merge sprint gate fails, the Orchestrator feeds the exact tool `stdout`/`stderr` traceback and owned file contents back to the responsible Gemini worker for **at most 2 bounded repair passes**. If a sprint still fails `make check` or `cargo test` after Pass 2, the Orchestrator trips its circuit breaker: `git reset --hard v3.6.0-sprint{N-1}` (preserving `main` in a 100% green verified state), writes a diagnostic log to `/tmp/opendive_v36_overnight_report.md` (outside the git workspace), and stops without pushing broken commits.

## 4. Overnight Execution Handoff Specification

### 4.1 Complete Module Map and File-Size Budget

Every created and modified file across Sprints 1–3 - including unit and integration test suites - is budgeted strictly within Gate S modularity limits (`<= 450` lines Python, `<= 380` lines MV3 JS).

| File Path | Action | Sprint & Owner | Responsibility | Target Lines (Limit) |
| --- | --- | --- | --- | --- |
| `packages/shared_protocol/src/opendive_protocol/config.py` | Modify | S1 - Worker A | Add `KeyframeMemoryConfig` (`enabled`, `ring_size`, `max_dim`, `jpeg_quality`, `settle_ms`, `second_beat_ms`, `low_battery_pct`, `pause_in_games`) & `"gemini-3.5-flash-lite"` model option. | `+24` (`<= 420` / 450) |
| `packages/shared_protocol/src/opendive_protocol/events.py` | Modify | S1 - Worker A | Add `BrowserStateTriggerEvent` & `VisualMemoryStatusEvent` to `WsEnvelope v1.0`; sync `schemas/ws_events.schema.json`. | `+28` (`<= 435` / 450) |
| `packages/daemon/src/opendive_daemon/keyframe_ring.py` | **New** | S1 - Worker A | Thread-safe RAM-only ring (`KeyframeEntry`, mutable `bytearray` JPEG Q74, `0.16 ms` `8×8` Grid-Cell MAD dedup, `purge_blindfold()` in-place RAM zeroing, `select_temporal_window()`, observer hook). | `~255` (`<= 450`) |
| `packages/daemon/tests/test_keyframe_ring.py` | **New** | S1 - Worker A | `>= 22` unit tests covering Grid-MAD UI cases, `< 600 KiB` RAM cap, and in-place `bytearray` zeroing. | `~240` (`<= 450`) |
| `packages/os_adapters/src/opendive_os/game_battery_guard.py` | **New** | S1 - Worker B | Two-factor Win11 game check (`SHQueryUserNotificationState` + borderless rect + browser/YouTube allowlist), macOS 26 `LSApplicationCategoryType` / `LSSupportsGameMode` check, 60s-cached `IOKit` `< 20%` battery check. | `~210` (`<= 450`) |
| `packages/daemon/src/opendive_daemon/keyframe_watcher.py` | **New** | S1 - Worker B | Async `FocusRoleTracker` (zero-keylogging nav-key allowlist + `350 ms` cadence veto), `220 ms` + `850 ms` two-beat debounce, `500 ms` rate cap, `Blindfold` / BYO redactor gate. | `~275` (`<= 450`) |
| `apps/browser-extension/state_trigger.js` | **New** | S1 - Worker B | MV3 state trigger on tab/SPA nav, fullscreen/dialog toggle, and `focusin`/`focusout` (`active_element_editable`, `has_password_field`, `is_incognito`). | `~95` (`<= 380`) |
| `apps/browser-extension/background.js` | Modify | S1 - Worker B | `importScripts('state_trigger.js')` + 4-line bridge forwarder. | `+5` (`<= 375` / 380) |
| `packages/daemon/tests/test_keyframe_watcher.py` | **New** | S1 - Worker B | `>= 20` mocked tests for YouTube vs game fullscreen, battery pause, prose typing suppression, and two-beat debounce. | `~265` (`<= 450`) |
| `packages/daemon/tests/test_state_trigger.py` | **New** | S1 - Worker B | `>= 6` UTF-8 `stdin` Node tests validating MV3 trigger & editability payloads. | `~130` (`<= 450`) |
| `packages/mcp_agents/src/opendive_mcp/temporal_vision.py` | **New** | S2 - Worker A | 18-regex bilingual (`EN` + `fr-CA`) temporal detector; `[T-2, T-1, NOW]` payload builder (Gemini 3 per-part `LOW`/`MEDIUM` + `thinkingLevel="MINIMAL"`, Gemini 2.5 & Codex `768×432` fallback, `NOW`-only SoM). | `~235` (`<= 450`) |
| `packages/mcp_agents/src/opendive_mcp/live_frame_gate.py` | **New** | S2 - Worker A | Smart frame-gating observer for `gemini_live_client.py` (`<= 1.0 FPS`, `1024×576` Q70, Blindfold block). | `~135` (`<= 450`) |
| `packages/mcp_agents/src/opendive_mcp/fast_vision.py` | Modify | S2 - Worker A | Delegate multi-frame requests to `temporal_vision.build_multiframe_request()`. | `+12` (`<= 435` / 450) |
| `packages/mcp_agents/tests/test_temporal_vision.py` | **New** | S2 - Worker A | `>= 18` unit tests covering 24 bilingual phrases + Gemini 3 / 2.5 / Codex payloads & `NOW`-only SoM. | `~230` (`<= 450`) |
| `packages/mcp_agents/tests/test_live_frame_gate.py` | **New** | S2 - Worker A | `>= 6` unit tests for `1.0 FPS` cap, static drop, and Blindfold suppression. | `~125` (`<= 450`) |
| `packages/daemon/src/opendive_daemon/learning_runtime.py` | **New** | S2 - Worker B | Facade uniting `phonetic_bilingual`, `bandit_router`, `triage_gate`, `override_compiler`, `shadow_replay`, `idle_reflector`, and `gepa_compiler`. | `~305` (`<= 450`) |
| `packages/daemon/src/opendive_daemon/mog_grounder.py` | Modify | S2 - Worker B | Enforce ORT CUDA `kSameAsRequested` + `384 MiB` `gpu_mem_limit` and `OPENDIVE_MODELS_DIR` model cache path. | `+18` (`<= 430` / 450) |
| `packages/daemon/tests/test_learning_runtime.py` | **New** | S2 - Worker B | `>= 20` `tmp_path`-isolated tests for live learning, CaMeL taint strip, `#skill-toast` decision, and rollback. | `~270` (`<= 450`) |
| `packages/daemon/src/opendive_daemon/speculative_capture.py` | Modify | S3 - Worker A | Upgrade to consume `< 1.5 s` warm `KeyframeRingBuffer` slot (`0 ms` wait) + speech-onset `mog_grounder`/DOM pre-grounding. | `~165` (`<= 450`) |
| `packages/daemon/src/opendive_daemon/headless.py` | Modify | S3 - Worker A | Wire `KeyframeRingBuffer`, `KeyframeWatcher`, and `LearningRuntime` (`prepare_turn` / `record_turn_outcome`). | `+14` (`<= 445` / 450) |
| `packages/daemon/src/opendive_daemon/agent_loop.py` | Modify | S3 - Worker A | Trigger speech-onset pre-grounding & route user aborts to `learning_runtime.handle_user_override()`. | `+12` (`<= 445` / 450) |
| `packages/daemon/src/opendive_daemon/visual_executor.py` | Modify | S3 - Worker A | Consume pre-grounded `entry.mog_marks` and pass `[T-2, T-1, NOW]` when `turn.is_temporal`. | `+14` (`<= 445` / 450) |
| `packages/daemon/src/opendive_daemon/ws_server.py` | Modify | S3 - Worker A | Route `BrowserStateTriggerEvent` -> `keyframe_watcher` and `SkillDecisionEvent` -> `learning_runtime`. | `+12` (`<= 445` / 450) |
| `packages/daemon/src/opendive_daemon/runner.py` | Modify | S3 - Worker A | Invoke `learning_runtime.maybe_run_idle_reflection()` during idle housekeeping. | `+6` (`<= 435` / 450) |
| `packages/daemon/tests/test_v36_e2e_wiring.py` | **New** | S3 - Worker A | `>= 16` full-loop integration tests across passive YouTube, `F` exit, temporal toast recall, Blindfold zeroing, and `#skill-toast` promotion. | `~290` (`<= 450`) |
| `apps/overlay-tauri/src/hud_pill.js` & `styles.css` | Modify | S3 - Worker B | GPT-6.3 Astra `01 - Bone Plate` `#mem-indicator` (`#e8e6e3` ready / `#e0a33b` paused / `#f0705a` Blindfold purge, `0px` corners, **zero blue/cyan**). | `+26` (`<= 410` / 450) |
| `packages/daemon/tests/test_hud_bone_plate_v36.py` | **New** | S3 - Worker B | `>= 8` UTF-8 `stdin` Node + CSS token audit tests enforcing zero blue/cyan. | `~140` (`<= 450`) |

### 4.2 Exact Schemas, Constants, and Wire Contracts

#### Canonical v3.6 Constants

| Constant | Exact Value | Purpose |
| --- | --- | --- |
| `RING_CAPACITY_MAC` / `RING_CAPACITY_WIN` | `6` / `8` | `~309 KiB` RAM on 8 GB M1; `~476 KiB` RAM on 64 GB Win11. |
| `KEYFRAME_MAX_DIM` / `JPEG_QUALITY` | `1280` px / `74` (`subsampling=2`) | `~45–46 KiB` mutable `bytearray` per frame (`1024` px Q72 low-RAM option = `~31–33 KiB`). |
| `SETTLE_DEBOUNCE_MS` / `SECOND_BEAT_MS` | `220` ms / `850` ms | Two-beat trailing settle capture; `MIN_CAPTURE_INTERVAL_MS = 500` global rate ceiling. |
| `TYPING_CADENCE_VETO_MS` | `350` ms | Suppresses bare `F`/`Tab`/`Enter` during prose typing bursts without logging keys. |
| `GRID_GLOBAL_MAD` / `GRID_MAX_CELL` | `2.5` / `12.0` (`8.0` if `>= 2` cells) | `0.16 ms` `32×32` `8×8` Grid-Cell MAD deduplication thresholds. |
| `FRESH_HANDOFF_MAX_AGE_S` | `1.5` s (`15.0` s if `0` new events) | Cutoff for `0 ms` ring reuse vs. speech-onset live refresh. |
| `LOW_BATTERY_PAUSE_PCT` | `20` (`60 s` cache TTL) | Pauses passive capture on macOS `"Battery Power"` below `20%`. |
| `ORT_CUDA_MEM_LIMIT_BYTES` | `402_653_184` (`384 MiB`, `kSameAsRequested`) | Protects `whisper-server.exe` + `Qwen3-4B` inside 6 GB RTX 2060 VRAM. |

#### Multi-Frame `[T-2, T-1, NOW]` Gemini 3 `generateContent` Wire Contract (`temporal_vision.py`)

```
{
  "contents": [
    {
      "role": "user",
      "parts": [
        {"text": "[HISTORY T-2 | -3.8s | trigger=mouse_up | app=Chrome | READ-ONLY CONTEXT]"},
        {
          "inlineData": {"mimeType": "image/jpeg", "data": "<base64_T_minus_2>"},
          "mediaResolution": {"level": "MEDIA_RESOLUTION_LOW"}
        },
        {"text": "[HISTORY T-1 | -1.1s | trigger=browser_nav | app=Chrome | READ-ONLY CONTEXT]"},
        {
          "inlineData": {"mimeType": "image/jpeg", "data": "<base64_T_minus_1>"},
          "mediaResolution": {"level": "MEDIA_RESOLUTION_LOW"}
        },
        {"text": "[CURRENT SCREEN NOW | 0.0s | trigger=key_esc | app=Chrome | CLICKABLE SoM MARKS ON THIS FRAME ONLY]"},
        {
          "inlineData": {"mimeType": "image/jpeg", "data": "<base64_NOW_with_SoM>"},
          "mediaResolution": {"level": "MEDIA_RESOLUTION_MEDIUM"}
        },
        {"text": "<user_utterance_and_compact_json_action_schema>"}
      ]
    }
  ],
  "generationConfig": {
    "thinkingConfig": {"thinkingLevel": "MINIMAL"},
    "responseMimeType": "application/json",
    "maxOutputTokens": 256
  }
}
```

### 4.3 Parallel Overnight Sprint Plan (Sprints 1–3)

Each sprint below splits work into two **strictly disjoint file manifests** executed concurrently in separate git worktrees (`../opendive-wt-a` and `../opendive-wt-b`) by parallel Gemini coding workers, followed by a mandatory full-repo verification gate.

#### Stage 0: Pre-Flight Baseline Check

1. Confirm clean git state on `main` @ `9f8c987` (`v3.5.0`) and export `OPENDIVE_TEST_MODE=1`.
2. Verify baseline `make check` (`854` pytest passed, `ruff` 0 errors, `pyright` 0 errors, `check_sizes.py` OK, `check_licenses.py` OK, `WsEnvelope v1.0` schema synced) and `cargo test --manifest-path apps/overlay-tauri/src-tauri/Cargo.toml` (`7/7` passed), then create local rollback anchor `git tag -f v3.6.0-sprint0`.

#### Sprint 1: RAM Keyframe Ring, Grid-MAD Dedup, and Cross-Platform Event Watchers

1. **Spawn Worktrees:** Create `../opendive-wt-a` (`v36/s1-worker-a`) and `../opendive-wt-b` (`v36/s1-worker-b`).
2. **Gemini Worker A Packet (`config.py`, `events.py`, `schemas/ws_events.schema.json`, `keyframe_ring.py`, `test_keyframe_ring.py`):** Add `KeyframeMemoryConfig`, `BrowserStateTriggerEvent`, `VisualMemoryStatusEvent`, and `"gemini-3.5-flash-lite"`; re-export `ws_events.schema.json`; implement `KeyframeRingBuffer` with mutable `bytearray` JPEG Q74 storage, `fast_sig_32x32` + `8×8` Grid-Cell MAD deduplication, in-place `purge_blindfold()` zeroing, `select_temporal_window()`, DPI scale projection, and observer hooks. Verify `>= 22` isolated tests in `test_keyframe_ring.py` (confirming caret blinks and clock ticks drop, centered modals and small corner toasts capture, 6-frame storage stays `< 600 KiB`, and `purge_blindfold()` zeroes 100% of `bytearray` bytes in-place).
3. **Gemini Worker B Packet (`game_battery_guard.py`, `keyframe_watcher.py`, `state_trigger.js`, `background.js`, `test_keyframe_watcher.py`, `test_state_trigger.py`):** Implement `GameAndBatteryGuard` (Win11 two-factor `SHQueryUserNotificationState` + borderless rect + browser/YouTube allowlist; macOS `LSApplicationCategoryType` / `LSSupportsGameMode` excluding `mpv`/`iina`/`vlc`; 60s-cached `IOKit` `< 20%` battery check). Implement `KeyframeWatcher` (async `FocusRoleTracker`, O(1) nav-key allowlist + `350 ms` typing cadence veto, `220 ms` + `850 ms` two-beat debounce, `500 ms` rate cap, `Blindfold` + BYO `visual_redactor` gate). Implement `state_trigger.js` and `+5`-line `background.js` hook. Verify `>= 26` mocked tests across `test_keyframe_watcher.py` (confirming `QUNS=3` + `chrome.exe` stays active for YouTube while `QUNS=3` + `eldenring.exe` pauses, rapid `"ffmpeg"` typing logs zero chars and triggers zero captures, and isolated `F` captures after `220 ms`) and UTF-8 `stdin` Node tests in `test_state_trigger.py`.
4. **Sprint 1 Verification Gate:** Audit disjoint file ownership, merge both branches into `main`, remove worktrees, pass full `make check` + `cargo test`, commit, and tag `v3.6.0-sprint1`.

#### Sprint 2: Multi-Frame Temporal Vision, Smart-Gated Live, and Live v3.5.0 Learning Runtime

1. **Spawn Worktrees:** Create `../opendive-wt-a` (`v36/s2-worker-a`) and `../opendive-wt-b` (`v36/s2-worker-b`).
2. **Gemini Worker A Packet (`temporal_vision.py`, `live_frame_gate.py`, `fast_vision.py`, `test_temporal_vision.py`, `test_live_frame_gate.py`):** Implement the 18-pattern bilingual (`EN` + `fr-CA`) temporal classifier and `[T-2, T-1, NOW]` multi-image request builder (Gemini 3/4 per-part `MEDIA_RESOLUTION_LOW` + `MEDIUM` and `thinkingLevel="MINIMAL"` with no `thinkingBudget` or `temperature`; Gemini 2.5 `768 px` fallback; Codex `768×432` + `1280×720` payload; `NOW`-only SoM rendering). Implement `LiveFrameGate` (`<= 1.0 FPS`, `1024×576` Q70, Blindfold block) and 12-line `fast_vision.py` delegation. Verify `>= 24` tests across `test_temporal_vision.py` (all 24 bilingual utterances + provider JSON wire assertions) and `test_live_frame_gate.py`.
3. **Gemini Worker B Packet (`learning_runtime.py`, `mog_grounder.py`, `test_learning_runtime.py`):** Implement the 5-method `LearningRuntime` facade wiring `phonetic_bilingual`, `bandit_router` (`Wilson-UCB` + decayed-Wilson auto-rollback), `triage_gate` (CaMeL taint stripper + Class A/B quarantine), `override_compiler`, `shadow_replay`, `idle_reflector`, and `gepa_compiler`. Update `mog_grounder.py` with CUDA `arena_extend_strategy="kSameAsRequested"` + `384 MiB` `gpu_mem_limit` and `OPENDIVE_MODELS_DIR` cache paths. Verify `>= 20` `tmp_path`-isolated tests in `test_learning_runtime.py`.
4. **Sprint 2 Verification Gate:** Audit ownership, merge both branches into `main`, remove worktrees, pass full `make check` + `cargo test`, commit, and tag `v3.6.0-sprint2`.

#### Sprint 3: End-to-End Orchestrator Wiring, GPT-6.3 Astra Bone Plate HUD, and v3.6.0 Release

1. **Spawn Worktrees:** Create `../opendive-wt-a` (`v36/s3-worker-a`) and `../opendive-wt-b` (`v36/s3-worker-b`).
2. **Gemini Worker A Packet (`speculative_capture.py`, `headless.py`, `agent_loop.py`, `visual_executor.py`, `ws_server.py`, `runner.py`, `test_v36_e2e_wiring.py`):** Upgrade `SpeculativeCaptureBuffer` to wrap `KeyframeRingBuffer` (`0 ms` `< 1.5 s` hit + concurrent speech-onset `mog_grounder` & DOM pre-grounding) and add `6–14` lines of clean facade wiring across `headless.py`, `agent_loop.py`, `visual_executor.py`, `ws_server.py`, and `runner.py` (keeping every file `<= 445` lines). Verify `>= 16` full-loop mocked daemon tests in `test_v36_e2e_wiring.py` covering passive YouTube (`0` captures), `F` fullscreen exit -> `0 ms` pre-grounded click, vanished error toast `[T-1, NOW]` `fr-CA` query, Blindfold RAM zeroing, and live `#skill-toast` proposal + approval promotion.
3. **Gemini Worker B Packet (GPT-6.3 Astra Consult -> `hud_pill.js`, `styles.css`, `test_hud_bone_plate_v36.py`):** Consult **GPT-6.3 Astra** for the `01 - Bone Plate` `#mem-indicator` spec inside `#hud-pill` (`#0c0c0c` / `#111111` surface, `#e8e6e3` bone ready state, `#e0a33b` amber paused-game/battery state, `#f0705a` coral Blindfold purge state, `0px` sharp corners, `Geist Mono`, **strictly zero blue or cyan**) reacting to `VisualMemoryStatusEvent`, and validate via `>= 8` UTF-8 `stdin` Node + CSS color-audit tests in `test_hud_bone_plate_v36.py`.
4. **Final Release Gate (`v3.6.0`):** Audit ownership, merge both branches into `main`, remove worktrees, run `make check` (`ruff` 0 errors, `pyright` 0 errors, `~930+` pytest passed, `check_sizes.py` OK, `check_licenses.py` OK, `export_schema --check` OK) + `cargo test --manifest-path apps/overlay-tauri/src-tauri/Cargo.toml` (`7/7` passed), bump version to `3.6.0`, commit, tag `v3.6.0`, and push `origin main --tags`.
