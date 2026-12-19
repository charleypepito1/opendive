# OpenDive v3 Engineering Blueprint: Trust, Control, and Native Stack

> **Source:** Gemini Deep Research (`https://share.gemini.google/vVQbi6ybanlF`)  
> **Captured:** 2026-12-16  
> **Note:** Sections 1–3, start of Section 4 (Track 3), end of Section 8 (Track 7), and Section 9 (Track 8) are captured below. Middle sections (rest of Track 3, Track 4 Control Plane, Track 5 Bilingual Voice, Track 6 Cross-Platform/Pointer/GeminiLive) were clipped during copy-paste and can be appended if needed.

---

OpenDive's Snappy v2 working tree establishes the right architectural thesis - event-driven local perception, lazy escalation to warm vision brains, and a focus-free two-window HUD - yet 15 statically verified codebase defects currently block safe, truthful live execution on Windows 11 and macOS. Resolving those defects and evolving OpenDive into a trustworthy v3 platform requires unifying four engineering pillars: non-clobbering direct text injection with deterministic readback across DOM, Windows UIA/SendInput, and macOS AX/CGEvent; a CSWSH-hardened MV3 browser bridge pinned to Chrome's `documentId`, route URL, and a lightweight `domRevision`; a dedicated Rust `windows 0.62` native capture and `IUIAutomation` worker inside Tauri v2; and a centralized `ActuatorGate` enforcing monotonic `(task_id, epoch)` tokens, latched `HOLD` soft takeover, one-use bound approvals, and honest `Observe → Verify` outcome ledgers.

This exact control plane also serves as the shared substrate for OpenDive's highest-leverage "beyond-cursor" product paradigms without building bespoke infrastructure. Pinned browser document identity powers both race-free clicking and field-provenanced Voice Fill Handle tables; deterministic gate and verifier logs power both safe actuation and honest Whyline-style receipts; and a client-owned six-primitive declarative catalog (grounded in Google A2UI and SUPPLE principles) renders both Edit-the-Plan cards and read-only Live Lenses with zero model-generated executable code. For Charley's bilingual English and Québec French (`fr-CA`) workflow under OpenDive's strict Apache-2.0/MIT/BSD license allowlist, late-2026 verification reveals a decisive constraint: official Moonshine v2 streaming STT does not ship a French model (French is TTS-only), while `parakeet-tdt-0.6b-v3` and Kyutai STT carry CC-BY-4.0 weights outside the allowlist. Resident `whisper.cpp` (`whisper-server`) with `ggml-large-v3-turbo-q5_0` (MIT) and `Qwen3-ASR-0.6B` via `sherpa-onnx` int8 (Apache-2.0) are therefore the primary allowlisted bilingual finalizers to benchmark directly on Charley's RTX hardware.

Every section below explicitly separates Verified Facts and Documentation, Architecture Recommendations, and Open Questions to Benchmark on Charley's Hardware so the coding agent can convert this blueprint directly into a CI-compliant phased execution plan (`<= 450` lines soft target per file, `<= 700` hard fail).

---

## 1. Executive Summary and Unified Architecture Recommendations

The unifying design principle of OpenDive v3 is **one shared substrate for actuation safety and zero-click perception**. Instead of maintaining separate plumbing for browser control, Windows/macOS native automation, bilingual voice capture, and structured research overlays, v3 routes every perception snapshot and every side effect through three isolated planes connected by frozen `WsEnvelope v1.0` contracts (`extra="forbid"`).

Placing `ActuatorGate` as the single mandatory choke point across Codex, BYOM visual loops, Playwright MCP, MV3 Browser Bridge, Rust UIA, and `GeminiLiveClient` resolves OpenDive's fragmented safety posture. Every model remains strictly an untrusted proposer, while deterministic Python, Rust, and isolated-world extension code enforce Blindfold rules, process integrity checks, epoch freshness, and postcondition readbacks.

| Subsystem | Verified v2 Gap or Risk | v3 Architectural Resolution | License and CI Compliance |
|---|---|---|---|
| **Text Input and Readback** | Win32 `inject_text()` raises `RuntimeError`; macOS clobbers non-text clipboard | Three-tier non-clobbering chain: DOM native setter or `execCommand('insertText')`; Win11 UIA `ValuePattern` to `SendInput` UTF-16 surrogate pairs; macOS `kAXSelectedTextAttribute` to chunked `CGEvent` (`<= 16` UTF-16 units) plus readback | Native OS APIs only; zero banned Python dependencies |
| **MV3 Browser Bridge** | Unauthenticated localhost WS (CSWSH vulnerable); unpinned `activeTab`; Windows `active_url == None` bypasses Blindfold | Exact `Origin` and `Host` validation plus 256-bit pairing token (optional Native Messaging in Phase 3); `chrome.scripting.executeScript` `documentIds`, `href`, and `domRevision` pinning; dual extension and daemon Blindfold | Pure JS/MV3; zero external dependencies |
| **Windows Native Capture and UIA** | Python-only capture; no background UIA actuation; no UIPI pre-check | Rust `windows 0.62.2` (MIT OR Apache-2.0) inside Tauri v2: WGC plus in-memory WIC JPEG (`capture_win.rs`) and MTA COM `IUIAutomationCacheRequest` (`uia_win.rs`) over loopback bearer HTTP RPC | Dual MIT OR Apache-2.0; each `.rs` file `<= 450` lines |
| **Control Plane and Safety** | `headless.py` at 697/700 lines; no epochs, `HOLD`, or bound approvals; Playwright `ref` vs `target` mismatch and discarded `isError` | Split `headless.py`; single `ActuatorGate` with `(task_id, epoch)`; Latched `HOLD` soft takeover; one-use approvals; persistent `asyncio` loop; ROI `ChangeGate`; honest `measured \| missing` ledgers | Frozen `WsEnvelope v1.0` (`extra="forbid"`) |
| **Bilingual EN / fr-CA Voice** | Synchronous `finalize_stream()` stalls audio pump; Moonshine v2 lacks French STT; goodbye stripping mangles typed text | Non-blocking STT finalizer queue; `whisper-server` (`large-v3-turbo-q5_0`, MIT) plus benchmark `Qwen3-ASR-0.6B` (`sherpa-onnx` int8, Apache-2.0); bilingual Tier-0 grammar; Mic-Only-On-Trigger default | 100% MIT / Apache-2.0 code and weights; `<= 750 MiB` M1 audio core |
| **Beyond-Cursor Substrate** | Risk of bespoke feature sprawl or unsafe LLM-generated UI injection | Sourced Record schema, 3-valued `read_only_label` Predicate AST, A2UI-style 6-primitive client catalog, deterministic Whyline receipts, and inert Mac↔Win11 capsules gated by zero-code storyboard falsifiers | Pure JSON and local client rendering; zero executable model UI |

---

## 2. Track 1 - Non-Clobbering Text Input and Readback (DOM / Windows UIA+SendInput / macOS AX+CGEvent)

### Verified Facts and Documentation

**Browser DOM Direct Input (Chromium 2025–2026)**
Standard `<input>` and `<textarea>` controls inside React controlled components patch the element instance's value setter to keep React's internal `_valueTracker` synchronized. Assigning `el.value = text` directly updates both the DOM and the tracker simultaneously, so when an input event subsequently fires, React compares the DOM value against its tracker, finds no difference, and suppresses `onChange`. Calling the unmodified browser prototype setter via `Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value)` - strictly selecting `HTMLInputElement.prototype`, `HTMLTextAreaElement.prototype`, or `HTMLSelectElement.prototype`, because applying the input setter to a textarea throws an error - mutates the DOM while leaving React's tracker stale. Dispatching a bubbling `InputEvent('input', { bubbles: true, inputType: 'insertText', data })` and a bubbling `Event('change', { bubbles: true })` then forces React state reconciliation. Vue `v-model` and Angular form controls read `el.value` on input, so the same prototype-setter routine works cleanly across all three frameworks; checkboxes and radio buttons should be toggled via `el.click()` so framework handlers receive native click semantics.

Rich `contenteditable` editors (ProseMirror, TipTap, Lexical, Slate, Draft.js, Notion, Confluence, YouTube comments, Gmail, Slack web, Discord web) maintain an internal document model and treat the DOM solely as a rendering surface. Mutating `innerHTML`, manipulating Selection/Range nodes directly, or dispatching untrusted synthetic `InputEvent`s fails because the editor either ignores untrusted events or overwrites unmanaged DOM mutations on its next render cycle. Although MDN marks `document.execCommand()` as deprecated and non-standard, no replacement standard exists for programmatic editing commands, and Chromium continues to support `document.execCommand('insertText', false, text)` while preserving the native undo buffer. Focusing the `contenteditable` element, selecting and deleting existing content when replacing, and invoking `document.execCommand('insertText', false, line)` line by line (sending Enter between newline-separated paragraphs) remains the most reliable DOM-level insertion strategy for ProseMirror, TipTap, Lexical, Slate, and Notion. Note from MDN that `execCommand()` return values can be unreliable outside user gestures and may or may not trigger `beforeinput`/`input` synchronously depending on browser state, making post-insertion readback mandatory. For canvas-backed or code editors that still reject `execCommand` (such as Monaco or CodeMirror), the only working alternatives are calling the editor's own JS API in `world: 'MAIN'` (isolated content scripts cannot see page JS objects) or using `chrome.debugger` (`Input.insertText`), which displays a visible Chrome debugging banner while attached.

**Windows 11 Native Applications (UIA and Win32 SendInput)**
`IUIAutomationValuePattern::SetValue` requires `CurrentIsEnabled == TRUE` and `IUIAutomationValuePattern::CurrentIsReadOnly == FALSE`, and supports readback via `CurrentValue`. Three documented platform behaviors restrict relying on it alone: third-party or Electron providers frequently advertise `ValuePattern` yet silently ignore `SetValue`; Chromium defers constructing its accessibility tree until queried by assistive software (or launched with `--force-renderer-accessibility`); and Chromium/Chrome unconditionally pulls the window into the foreground on both `ValuePattern::SetValue` and `LegacyIAccessiblePattern::SetValue`, failing completely when minimized. For classic Notepad, WPF, and WinForms controls, `IUIAutomationLegacyIAccessiblePattern::SetValue` (MSAA proxy) avoids focusing background windows, making it a practical second tier before foreground keystroke injection.

For Win32 `SendInput` with `KEYEVENTF_UNICODE`, BMP characters - including all Québec French accents and ligatures (`é, è, ê, ë, à, â, ç, œ, ù, û, ô, î, ï, «, »`) - map to single 16-bit UTF-16 code units (`wVk = 0`, `wScan = code_unit`, `dwFlags = KEYEVENTF_UNICODE`, paired with `KEYEVENTF_UNICODE | KEYEVENTF_KEYUP`). Supplementary Unicode code points (`U+10000..U+10FFFF`, such as emoji) must be decomposed into high (`0xD800..0xDBFF`) and low (`0xDC00..0xDFFF`) UTF-16 surrogates and injected in the verified four-event order `[high_down, low_down, high_up, low_up]` within a single `SendInput` array call. Events should always be submitted as a batched `INPUT[]` array so human input cannot interleave, and because `SendInput` does not clear already-depressed modifiers, the caller must inspect `GetAsyncKeyState` and release held keys beforehand. Windows automatically sets `LLKHF_INJECTED` (`0x00000010`) in `KBDLLHOOKSTRUCT.flags` and forwards `KEYBDINPUT.dwExtraInfo` to `WH_KEYBOARD_LL` hooks (which must return well inside Windows 10/11's 1000 ms `LowLevelHooksTimeout` ceiling or be silently unhooked). Crucially, Microsoft's `SendInput` documentation states that when User Interface Privilege Isolation (UIPI) blocks injection into an elevated window, neither the return value nor `GetLastError()` indicates UIPI blocking. Comparing target and caller process token integrity levels before sending input - and failing cleanly with `no_permission` (`E_ACCESSDENIED`) - is therefore required.

**macOS 14–26+ Native Applications (AX, CGEvent, and NSPasteboard)**
On macOS, `AXUIElementSetAttributeValue` supports `kAXSelectedTextAttribute` (inserting or replacing strictly at the current caret) and `kAXValueAttribute` (replacing the entire field), verifiable through `AXUIElementCopyAttributeValue`. Electron apps on macOS expose their full accessibility tree once an assistive client sets `AXManualAccessibility = true` on the target `AXUIElement` application reference. Because `kAXSelectedTextAttribute` fails on some web views (such as Safari), callers must check `AXUIElementIsAttributeSettable` first and verify via readback.

When falling back to `CGEventKeyboardSetUnicodeString`, macOS enforces an undocumented hard ceiling of 20 characters (`UniChar` UTF-16 code units) per `CGEvent`, silently truncating any longer buffer. Every synthetic event must also be created from a private `CGEventSource` (`kCGEventSourceStatePrivate = -1`) with `CGEventSourceSetLocalEventsSuppressionInterval(src, 0.0)` - overriding macOS's default 0.25-second local hardware event suppression - and stamped with `CGEventSourceSetUserData(src, 0x4F444956)` (`kCGEventSourceUserData = 42`).

Regarding clipboard snapshot/restore, lossless clipboard preservation is structurally unreliable on macOS and leaky on both OSes. macOS `NSPasteboard` allows source apps to register lazy "promised" representations whose owner callbacks are invalidated immediately upon `clearContents()`, while eagerly materializing large multi-format clipboard payloads causes severe memory spikes. On Windows, copying files places `CF_HDROP` path lists and apps register case-insensitive custom formats that Chromium/Electron may not enumerate cleanly. If an explicit user-approved clipboard paste is ever used as a last resort, both OSes expose standard markers to prevent clipboard history tools and cloud sync from recording transient text: `org.nspasteboard.TransientType` and `org.nspasteboard.AutoGeneratedType` (written alongside the string inside one `NSPasteboardItem` committed via `writeObjects([item])`) on macOS, and `ExcludeClipboardContentFromMonitorProcessing` plus `CanIncludeInClipboardHistory = DWORD(0)` and `CanUploadToCloudClipboard = DWORD(0)` on Windows. Both OSes also carry password-manager privacy markers (`org.nspasteboard.ConcealedType` on macOS; `ExcludeClipboardContentFromMonitorProcessing`, `Clipboard Viewer Ignore`, and `CanIncludeInClipboardHistory = 0` on Windows) that OpenDive must treat as a strict do-not-touch boundary.

### Architecture Recommendations: Fallback Decision Tree

| Priority | Target Surface | Insertion Mechanism | Pre-Checks and Guardrails | Deterministic Readback Verifier |
|---|---|---|---|---|
| **Tier 1A** | Browser `<input>`, `<textarea>`, `<select>` | Native prototype value setter + bubbling `InputEvent('input')` and `Event('change')` | Verify pinned `documentId`, `href`, `domRevision`, and Blindfold; redact logs if `type === 'password'` | Re-read `el.value` after `requestAnimationFrame` (catches React state rollback) |
| **Tier 1B** | Browser `contenteditable` (ProseMirror, Lexical, YouTube, Gmail, Slack/Discord web) | Focus target, optional selectAll/delete in replace mode, then `document.execCommand('insertText', false, line)` per line with Enter | Verify `document.activeElement` is inside target; track `execCommand` boolean return | Re-read `el.textContent` after `requestAnimationFrame`; if unchanged, escalate to Tier 1C |
| **Tier 1C** | Browser Canvas, Monaco, or CodeMirror (Tier 1B readback failed) | Foreground OS Unicode injection (Tier 2B on Win11 / Tier 3B on macOS) into focused pinned tab | Confirm tab is foreground and pinned; avoid `chrome.debugger` banner unless user enables debug mode | Re-query DOM text or 128×128 native-res ROI diff around caret |
| **Tier 2A** | Windows 11 Native (Win32, WPF, WinUI3, UWP) | Rust `IUIAutomationValuePattern::SetValue` (replace mode), falling back to `LegacyIAccessiblePattern::SetValue` (background-safe for Win32/WPF) | Pre-check UIPI process token integrity level; verify `CurrentIsEnabled && !CurrentIsReadOnly`; skip for Chromium/Electron caret-append | `ValuePattern.CurrentValue`, `TextPattern.DocumentRange.GetText(2048)`, or `WM_GETTEXT` |
| **Tier 2B** | Windows 11 Caret-Append, Electron, and Fallback | Win32 `SendInput` (`KEYEVENTF_UNICODE`): chunk `<= 64` UTF-16 code units per call, preserving `[high_down, low_down, high_up, low_up]` surrogate order; `dwExtraInfo = 0x4F444956` | Pre-check UIPI token IL (return `no_permission` if target is elevated); call `release_all_modifiers()` first; assert `nSent == expected` | UIA `CurrentValue` or `TextPattern.GetText` readback within 80 ms; else report `readback_missing` |
| **Tier 3A** | macOS Native (AppKit, SwiftUI, Electron with `AXManualAccessibility`) | `AXUIElementIsAttributeSettable` then `kAXSelectedTextAttribute` (caret insert/replace) or `kAXValueAttribute` (full replace) | Set `AXManualAccessibility = true` once per Electron PID; never log `AXSecureTextField` content | `AXUIElementCopyAttributeValue` (`kAXValueAttribute` or `kAXSelectedTextAttribute`) |
| **Tier 3B** | macOS Native Fallback (Custom Views, WebViews) | `CGEventKeyboardSetUnicodeString` chunked at `<= 16` UTF-16 code units (below 20-unit truncation limit, never splitting a surrogate pair), private source, 0.0s suppression, `userData = 0x4F444956` | Call `release_all_modifiers()` first; 2–5 ms inter-chunk yield for Electron renderers | AX readback; if unavailable, local ROI diff |
| **Tier 4 (Blocked by Default)** | Emergency Long-Dictation Paste (`> 500` chars where Tier 2B/3B drops characters) | Never automatic. Require explicit user confirmation, refuse if existing clipboard carries `ConcealedType` or Windows privacy markers, stamp `TransientType` / `ExcludeClipboardContentFromMonitorProcessing` + `CanIncludeInClipboardHistory=0`, restore only if `changeCount` / `GetClipboardSequenceNumber()` is unchanged | Eliminates silent clipboard clobber and prevents secret leakage into Win+V, cloud sync, or Maccy | Same OS readback as Tier 2/3 |

Whenever a masked field (`input[type="password"]`, UIA `IsPassword == TRUE`, or macOS `AXSecureTextField`) is encountered, Blindfold blocks access by default. If a user explicitly scopes an exception to a non-blindfolded masked field, the verifier must check length delta only and record `value_redacted: true` without ever persisting the text string.

### Open Questions to Benchmark on Charley's Hardware
1. Win11 `SendInput` chunk size and pacing: 32 vs 64 UTF-16 code units (0 ms vs 3 ms inter-batch delay) with Québec French diacritics and emoji in VS Code (Monaco), Discord, and Slack.
2. macOS `CGEventKeyboardSetUnicodeString` stability: 16-unit chunks with 2 ms yield across Chrome, Arc, and VS Code on macOS 14–26+.
3. Win11 UIA background matrix: File Explorer search, Windows Settings, Spotify, Discord, VS Code, Notepad.

---

## 3. Track 2 - Hardened MV3 Browser Bridge (Security, Pinned `documentId`/`domRevision`, Blindfold)

### Verified Facts and Documentation

**Local Loopback WebSocket Security Threat Model (CWE-1385 / CSWSH)**
WebSockets are exempt from both the Same-Origin Policy and CORS. Empirical 2025 exploitation research confirmed that Chrome's Private Network Access does not block Cross-Site WebSocket Hijacking (CSWSH) against private or localhost IP addresses. Without strict handshake validation, any website open in any browser tab can call `new WebSocket("ws://127.0.0.1:18766/browser")` and gain full bidirectional control over OpenDive's browser bridge (CVE-2026-25253, CVE-2023-0957, CVE-2018-14732).

**Document Pinning (`documentId`), Service Worker Lifecycles, and WebMCP**
Since Chrome 106, `chrome.scripting.executeScript` returns a unique `documentId` string on every `InjectionResult` and accepts `target: { tabId, documentIds: [expectedDocumentId] }` (mutually exclusive with `frameIds`). Pinning `documentIds` guarantees Chromium refuses to execute a mutation if the frame navigated or reloaded after observation. SPA `history.pushState` transitions preserve `documentId` while changing URL and DOM, so `window.location.origin`, `window.location.href`, and a DOM revision counter must also be validated. `executeScript({ target: { tabId, allFrames: true } })` returns distinct `{ frameId, documentId }` pairs for every accessible frame.

On MV3 service worker reliability, Chrome terminates idle service workers after 30 seconds (wiping all module-scope JS globals), kills single handlers running past 5 minutes, and aborts `fetch()` calls exceeding 30 seconds. Since Chrome 116, sending or receiving messages over an active WebSocket resets the 30-second idle timer, and since Chrome 120, `chrome.alarms` allows a minimum period of 30 seconds. Leaving DevTools attached prevents unloading, masking lifecycle bugs until tested cold with DevTools closed.

WebMCP (`navigator.modelContext`) entered Chrome origin trial in Chrome 149–156; Firefox and Safari have not committed yet, so OpenDive treats WebMCP as optional progressive enhancement only.

### Architecture Recommendations

**Hybrid Security Roadmap (Option C - Pragmatic Dual-Stage Choice)**

| Criterion | Option A: Hardened Loopback WS (Phase 0–2 Default) | Option B: Chrome Native Messaging Shim (Phase 3 Packaged Upgrade) |
|---|---|---|
| Blocks Web CSWSH and DNS Rebinding | Yes - exact `Origin == chrome-extension://<pinned_id>` + `Host == 127.0.0.1:<port>` + 256-bit pairing token | Yes - zero TCP ports; OS-enforced `allowed_origins` |
| Blocks Local Rogue Processes | Yes - constant-time verification of 256-bit token stored in `chrome.storage.local` and daemon `0600` file | Yes - Chrome spawns host binary directly |
| Zero-Friction Unpacked Dev (Chrome/Edge/Brave/Arc) | Excellent - pin dev RSA `"key"` in `manifest.json`, pair token once in Setup | High friction - requires per-browser registry keys and manifests |
| Payload Cap | Configurable (e.g., 4 MiB max frame) | Hard 1 MiB Chrome Native Messaging limit |
| Lifecycle Ownership | Daemon owns WS server; extension auto-reconnects via `chrome.alarms` | Chrome spawns host shim, which forwards to Tauri daemon |

Implement Option A immediately in Phase 0: commit a deterministic dev RSA public key in `apps/browser-extension/manifest.json` (`"key"`), enforce exact `Origin` and `Host` checks in `browser_bridge.py` (rejecting absent or non-matching origins), require an `auth_hello` frame carrying a 256-bit per-install pairing token within 2 seconds (closing with WS `4401` on mismatch), and return the daemon's authoritative Blindfold policy snapshot in `auth_ack`. Add an optional Native Messaging shim in Phase 3 solely for signed installers.

### Open Questions to Benchmark on Charley's Hardware
1. SPA `MutationObserver` noise filtering on YouTube, Gmail, and Discord web tabs.
2. Multi-browser concurrency (Chrome, Edge, Brave simultaneously) keying connections by `(browser_instance_id, window_id)`.

---

## 4. Track 3 - Rust WGC + WIC JPEG and `IUIAutomation` Background Mode in Tauri v2 *(Partial - middle clipped)*

### Verified Facts and Documentation
Latest verified `windows` crate release on crates.io is `windows = "0.62.2"` (edition 2021, MSRV Rust 1.82, dual-licensed `MIT OR Apache-2.0`). Companion WinRT helper types (`windows-future`, `windows-collections`) ship as separate crates in 0.62. Invoking `windows 0.62.2` directly avoids transitive overhead and gives full control over Windows 10 borderless fallback and in-memory WIC encoding.

Confirmed 2026 `windows 0.62` manifest features: `Foundation`, `Foundation_Metadata`, `Graphics_Capture`, `Graphics_DirectX`, `Graphics_DirectX_Direct3D11`, `Win32_Foundation`, `Win32_Security`, `Win32_System_Com`, `Win32_System_Threading`, `Win32_System_WinRT_Graphics_Capture`, `Win32_UI_Accessibility`, `Win32_UI_WindowsAndMessaging` (plus standard D3D11/DXGI/DWM/WIC/HiDPI features to verify via `cargo check` on Win11).

*[Note: Remainder of Section 4 (Track 3), Section 5 (Track 4 Control Plane), Section 6 (Track 5 Bilingual Voice), and Section 7 (Track 6 Cross-Platform/Pointer/GeminiLive) were clipped in paste.]*

---

## 8. Track 7 - Shared Substrate for "Beyond-Cursor" Product Paradigms *(From Taught Term onward)*

### 1. Taught Term (User-Approved Predicate AST)
Store each taught label as an inspectable boolean/filter AST (`all | any | not` over `{field, op: eq|neq|lt|lte|gt|gte|contains|is_missing, value}`) evaluated with 3-valued Kleene logic (`true`, `false`, `unknown`) so missing fields remain `unknown` and never silently pass. Bind explicit multilingual aliases (`aliases: { "en": ["clean PR"], "fr-CA": ["PR propre"] }`) without hidden semantic broadening, store positive examples and negative counterexamples, and enforce an immutable `authority: "read_only_label"` invariant in Python code so teaching a term can never grant click, submit, or merge permission.

For active disambiguation by example, when a user demonstrates one example row on Tab 1, propose up to three candidate extraction rules or predicates, run them locally across Tabs 2–5, locate the single cell with maximum disagreement across candidates, and prompt with one 1-click choice card.

### 2. Client-Owned Six-Primitive Trusted Catalog (Live Lenses and Local What-If Boards)
Following A2UI's flat adjacency-list blueprint, models may emit only references to these six locally rendered primitives validated with Pydantic `extra="forbid"`:

| Primitive | Render Host | Purpose | Alignment, Staleness, and Safety Invariant |
|---|---|---|---|
| `anchored_highlight` | MV3 isolated Shadow DOM (browser) or Tauri `overlay-canvas` (native) | Marks specific rows or fields matching a Live Lens predicate | Browser overlay tracks `ResizeObserver`, scroll, and `IntersectionObserver`; flips automatically to `stale_badge` on `domRevision` or `href` mismatch |
| `sourced_table` | Tauri HUD expandable card | Displays Voice Fill Handle multi-tab extractions | Every cell links directly back to its `source_ref` tab and quote; `unavailable` renders as an explicit neutral pill, never blank or inferred |
| `comparison_row` | Tauri HUD card | Side-by-side row diff for Voice What-If Rehearsal Worlds | Frozen source snapshot; zero live side effects during audition |
| `typed_slider_toggle` | Tauri HUD card | Local what-if parameter control (e.g., USD→CAD FX rate, license filter) | Evaluates pure local deterministic code - never re-prompts an LLM on slider move; exposes exact formula, original units, and missing-fact count |
| `quote_link` | Tauri HUD card | Clickable exact quote and timestamp for Project Capsules | Displays a then-vs-now badge comparing `captured_at_ms` and current `quote_hash` |
| `stale_badge` | Inline overlay or HUD card | Flags that underlying DOM or window state mutated since capture | Forces explicit user re-check before acting on stale data |

### 3. Deterministic Whyline Receipts and Portable Inert Project Capsules
Every check inside `SafetyGate`, `ActuatorGate`, `BrowserBridge`, `Verifier`, and `PredicateEvaluator` appends a narrow structured audit event: `{ event_id, task_id, epoch, step_index, component, outcome, reason_code, evidence_fields }`, where `reason_code` is strictly constrained to a closed enum (`predicate_failed`, `missing_field`, `blindfold_blocked`, `tab_identity_changed`, `epoch_stale`, `approval_expired`, `uipi_no_permission`, `readback_mismatch`, `out_of_content_bounds`, `unknown`). Answering "why didn't it?" queries only this log - never calling an LLM to guess - and honestly returns `unknown` if no logged record exists.

For cross-device continuity between Mac and Windows 11, define a portable JSON + Markdown Project Capsule / Work Bookmark format (`capsule_id`, `saved_at_ms`, `last_verified_result`, `unresolved_question`, `next_check`, `ruled_out_evidence[{quote, source_ref, reason, saved_at_ms}]`, optional `redacted_draft`). A strict schema validator rejects any export or import containing cookies, tokens, authorization headers, executable code, or replayable action lists.

### 4. Zero-Code Storyboard Falsifier Protocol
Before writing production Track 7 UI code, run a 45-minute zero-code HTML/paper storyboard test comparing (A) standard chat reply, (B) Sourced Table / Live Lens, and (C) manual tab-switching across four adversarial fixtures:
1. **Missing-Field Trap**
2. **Unit-Mismatch Trap**
3. **Mutated-Source Trap**
4. **Borderline Counterexample Trap**

**Kill Criterion:** Drop any candidate surface that fails to beat (A) on silent-error detection OR fails to beat (C) on task speed and cognitive load.

---

## 9. Track 8 - Recommended Phasing, Risk Register, and 6 Sharp Decisions for Charley

### Phased Execution Roadmap (Mapping All 15 Verified Audit Findings)

| Phase | Scope and Exact Audit Bugs Resolved | Exit Gate and CI Verification |
|---|---|---|
| **Phase 0: Pre-Live-Test Blockers (1–2 Days)** | **Bugs 1, 2, 4, 5, 6, 7, 8, 11, 13, 14, 15:** Split `headless.py` (697/700 lines); implement Win32 `SendInput` UTF-16 surrogate pairs + UIPI check (`windows.py`); fix macOS `CGEvent` private source + `0x4F444956` tag + `press_hotkey` (`native_actions.py`); add MV3 WS exact `Origin`/`Host` + 256-bit pairing token + extension-side Blindfold (`browser_bridge.py`, `background.js`); decouple `finalize_stream()` from audio pump (`audio_runner.py`); fix `@playwright/mcp` `ref`→`target` + `isError` + persistent daemon event loop; fix `ScreenQaEngine` kwargs + `capture_provider` + Guide `bounds[0]`; fix HUD type-arms-mic, blur-wipe, Enter-RED, configurable hotkey, modality-gated `strip_goodbye_word()`, 2-char fuzzy launch, and honest Setup readiness | `make check` green (`ruff`, `pyright`, `check_sizes.py <= 450` soft, `check_licenses.py`, `pytest`); live Win11 smoke test passes typing, Blindfold, and browser actions |
| **Phase 1: Trust and Control Plane Core - v3.0 (1–2 Weeks)** | **Bugs 3, 9, 10, 12:** `ActuatorGate` with monotonic `(task_id, epoch)`; 7-state FSM with Latched `HOLD` soft takeover & re-observe diff; One-Use Epoch-Bound Approvals & Edit-the-Plan HUD card; Trigger-Time `TriggerContextRef` & `ObservationSnapshot` owner propagation; Pinned MV3 `documentId` + `href` + `domRevision` + element fingerprint; ROI `ChangeGate` + honest `max_steps_exhausted` + `TimingSample(measured \| missing)`; exact letterbox content-rect rejection + bounded same-model native recrop; offline app-owned typed first-run rehearsal | Automated chaos tests verify mid-action mouse takeover (`HOLD`), SPA `pushState` drift (`target_stale`), expired approval replay rejection, and zero-download offline rehearsal |
| **Phase 2: Native Windows Rust Stack and Bilingual Voice - v3.1 (2–3 Weeks)** | Rust `capture_win.rs` (WGC + best-effort `IsBorderRequired=false` + WIC JPEG) + `uia_win.rs` (MTA COM + `IUIAutomationCacheRequest` + timeouts + UIPI pre-check) + `native_rpc_win.rs` (loopback HTTP+bearer); resident `whisper-server` CUDA/Vulkan `ggml-large-v3-turbo-q5_0` (`language=auto`) + head-to-head `Qwen3-ASR-0.6B` benchmark; bilingual EN/`fr-CA`/Franglais Tier-0 grammar; explicit `mic_only_on_trigger` privacy mode; safe `GeminiLiveClient` epoch + non-wedging `FunctionResponse` bridge | Win11 RTX live latency benchmarks recorded; bilingual EN/`fr-CA` suite achieves `>= 95%` Tier-0 precision; macOS M1 audio RSS stays `<= 750 MiB` |
| **Phase 3: Shared Beyond-Cursor Substrate - v3.2 (Post-Falsifier)** | Run zero-code storyboard falsifier first; if validated, ship Sourced Record schema + 3-valued `read_only_label` Taught Terms + A2UI 6-primitive client catalog + deterministic Whyline Receipt viewer + Inert Mac↔Win11 Project Capsules + Point-and-Talk R&D + optional Chrome Native Messaging shim for signed installers | Storyboard falsifier kill criteria cleared; zero model-generated executable HTML/JS; zero credentials in exported capsules |

### Clean Subsystem File Ownership Map (`<= 450` Line Soft Budget)
*(Note: blueprint paths map to OpenDive's monorepo package layout under `packages/*`)*
- `packages/daemon/src/opendive_daemon/control_plane.py` (~320 lines): `ActuatorGate`, `ExecutionEpoch`, `PendingApproval`, Latched `HOLD`, soft-takeover diff
- `packages/daemon/src/opendive_daemon/context_binding.py` (~220 lines): Trigger-time `TriggerContextRef` and Point-and-Talk cursor/element resolver
- `packages/daemon/src/opendive_daemon/verification.py` (~280 lines): Postcondition verifiers, ROI `ChangeGate`, correctness ledgers, Whyline receipts
- `packages/daemon/src/opendive_daemon/headless.py` (~380 lines): High-level orchestration and WS dispatch wiring only
- `packages/audio_engine/src/opendive_audio/finalizer_worker.py` (~260 lines): Non-blocking STT finalization queue and `whisper-server` / `Qwen3-ASR` client
- `packages/router_safety/src/opendive_router/tier0_bilingual.py` (~300 lines): EN/`fr-CA`/Franglais normalization, polite-prefix stripping, modality-gated goodbye handling
- `apps/browser-extension/background.js` + `dom_pin.js` (~350 + ~280 lines): Authenticated WS + `chrome.alarms`, extension-side Blindfold, `documentId`/`domRevision` pinning, DOM text injection
- `apps/overlay-tauri/src-tauri/src/capture_win.rs` (~320 lines): `windows 0.62.2` WGC, `DWMWA_EXTENDED_FRAME_BOUNDS`, in-memory WIC Q80 JPEG
- `apps/overlay-tauri/src-tauri/src/uia_win.rs` (~360 lines): Dedicated MTA COM `IUIAutomationCacheRequest`, UIPI pre-check, background pattern dispatch
- `apps/overlay-tauri/src-tauri/src/native_rpc_win.rs` (~220 lines): Loopback `127.0.0.1:0` bearer-authenticated HTTP/1.1 RPC to Python daemon

### Realistic Latency and Reliability Budgets
- Tier-0 Bilingual Command Match: `< 5 ms` (verified local CPU)
- MV3 Pinned DOM Action + Readback: `< 150–250 ms` (benchmark with `domRevision` + rAF readback)
- Rust WGC Single Frame + WIC 720p Q80 JPEG: `< 15–35 ms` warm / `< 60 ms` cold (benchmark on Win11 RTX)
- Rust UIA CacheRequest Snapshot: `< 40–100 ms` (bounded by 1500 ms `TransactionTimeout`)
- Local Bilingual STT Finalizer (2–5 s clip): `< 150–300 ms` on RTX (benchmark CUDA & Vulkan + M1)
- Cold Mic Stream Open (`mic_only_on_trigger`): `< 100 ms` + HUD ready cue (benchmark Corsair VOID & MacBook)

### Risk Register
- **Critical - CSWSH hijack of local browser bridge:** Exact `Origin` + `Host` check and 256-bit pairing token in Phase 0; reject missing `Origin`.
- **High - Silent UIPI blocking on elevated Windows apps:** Pre-check process token integrity levels before `SendInput` or UIA mutations; emit explicit `no_permission`.
- **High - Gemini Live dropped `toolCallCancellation` or mic wedge:** Local epoch supremacy on barge-in and mandatory `FunctionResponse` emission for every `fc.id`.
- **High - Silent license drift in downloaded STT weights:** Enforce SHA-256 + SPDX allowlist verification in `check_licenses.py` and the model downloader.
- **Medium - Windows 10 `IsBorderRequired` crash (`E_NOINTERFACE`):** Feature-check via `ApiInformation::IsPropertyPresent`; treat border toggle as best-effort.
- **Medium - HDR washed-out screenshots on Windows 11:** Detect HDR output color space; use `DXGI_FORMAT_R16G16B16A16_FLOAT` + tone mapping when HDR is active.

### 6 Sharp Engineering and Product Decisions for Charley
1. **Browser Bridge Transport (Phase 0 vs Phase 3):** Hardened Loopback WS now, Native Messaging in Phase 3 packaged installers?
2. **Default Microphone Privacy Mode:** `mic_only_on_trigger` default + opt-in `standby_gated`, or keep `standby_gated` default on private Win11?
3. **Bilingual Local STT Allowlist Boundary:** Strictly MIT/Apache-2.0 only (`whisper-server` + `Qwen3-ASR-0.6B`), or add an opt-in user-downloaded CC-BY-4.0 plugin slot?
4. **Windows Capture Backend:** Commit to Rust WGC + in-memory WIC JPEG (`windows 0.62.2`) with PrintWindow/BitBlt fallback (skipping DXGI Desktop Duplication)?
5. **Bilingual macOS Default Global Hotkey:** `Option+Space` on macOS and `Ctrl+Space` on Win11 via `config.overlay.global_hotkey`?
6. **First Track 7 Paradigm to Storyboard-Test:** `Voice Fill Handle + Sourced Table`, `Live Lenses`, or both?
