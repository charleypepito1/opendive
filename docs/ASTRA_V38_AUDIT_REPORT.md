# OpenDive v3.8 - Astra Audit Report

**Agent 1D · Tracks 7 & 8 · December 19, 2026**

| Audit scope | Result |
|---|---|
| Branch | `feat/v38-astra-swarm` |
| Audited revision | `a2fee36d57b8c88de806218df62283590d362eee` |
| Coverage | All 23 requested files and their execution, safety, browser, telemetry and capture dependencies |
| Critical findings | **8 P0** |
| High-impact findings | **11 P1** |
| Hardening findings | **5 P2** |
| Method | Read-only source inspection, synthetic Python and JavaScript reproductions, mechanical Gate S checks |

File references use the audited revision. Concurrent swarm edits were appearing during inspection, particularly in the overlay, cascading planner and native RPC files. Wave 2 should reconcile those changes before patching.

### Source path key

| Prefix | Repository directory |
|---|---|
| `D/` | `packages/daemon/src/opendive_daemon/` |
| `M/` | `packages/mcp_agents/src/opendive_mcp/` |
| `O/` | `packages/os_adapters/src/opendive_os/` |
| `S/` | `packages/router_safety/src/opendive_router/` |
| `P/` | `packages/shared_protocol/src/opendive_protocol/` |
| `R/` | `apps/overlay-tauri/src-tauri/src/` |
| `E/` | `apps/browser-extension/` |
| `U/` | `apps/overlay-tauri/ui/js/` |

---

## Executive Summary

The most consequential failures occur where independently implemented execution paths cross safety, capture and coordinate boundaries.

| Priority | Highest-leverage change | Evidence |
|---|---|---|
| 1 | Bind RED approval to one immutable, verified action | A synthetic end-to-end confirmation approved **Send** and subsequently executed **Delete**. |
| 2 | Enforce one capture and publication policy across every vision backend | Three screenshot paths write to disk. Native permission denial can escalate into full-display capture. An in-flight worker can repopulate purged memory. |
| 3 | Enforce cancellation, target identity and execution mode immediately before every mutation | UIA denial falls through to physical input. Background mode can move the global pointer. A failed focus click can still inject text and press Enter. |
| 4 | Preserve frame identity and coordinate transforms through every crop, retry and verification | A synthetic left-monitor target at `(-400,600)` became `(-224,626)` during nested recropping. A moved window passed stencil verification with zero drift. |
| 5 | Remove synchronous waits and duplicate observations from the visual loop | A 10 ms asyncio callback ran at **666 ms** during a synthetic stalled-prefetch test. Ordinary nonterminal clicks also incur at least 500 ms of configured settling delays. |

**Release recommendation - block v3.8 desktop automation release until P0 fixes and their regression tests pass.**

The Windows application-specific scenarios below are derived from verified execution paths. Physical Windows 11 flicker, GPU behavior, real application compatibility and production latency percentiles still require hardware validation.

---

# P0 Critical Bugs

## P0-01 - RED approval can authorize a different action

**Evidence**

- `D/visual_executor.py:155-160,367-382`
- `D/v37_runtime_wiring.py:249-272`
- `D/headless_dispatch.py:76-80,153-171,215-220,250-251`
- `D/control_plane.py:156-180`

Visual and Direct-Hit confirmation results omit `pending_step`. The daemon consequently constructs an escalated plan around the original utterance. Approval redeems that plan and restarts execution with `human_approved=True`.

The approval gate supports parameter hashes, but this redemption call supplies no hash. It also evaluates the original context probe.

**Reproduced with the actual daemon and a mock visual planner**

```text
First planner response     press Enter, label=Send, destructive=true
Daemon response            awaiting_confirm
Stored gated step          None
User decision              approve
Second planner response    press Enter, label=Delete, destructive=true
Mock actuator received     Delete
Final status               executed
```

Direct-Hit has an additional failure. An approved `needs_confirmation` decision still fails the subsequent `status != "hit"` check and escalates to another planner.

**Surgical fix**

Store an immutable pending action containing backend, operation, arguments, target identity, bounds, approved label and observation epoch. Redeem its canonical parameter hash against a fresh target and privacy probe. Execute that exact action once. Any changed target or parameters must require a new decision.

---

## P0-02 - Browser and visual fast paths bypass RED policy

**Evidence**

- `S/safety_gate.py:46-61,83-86,191-195`
- `S/command_form_filler.py:119-120,135-145,271-278`
- `D/form_executor.py:197-214,346-380`
- `D/agent_loop.py:328-334`
- `D/browser_bridge.py:430-435`
- `E/dom_map.js:296-300,326-331`
- `D/visual_executor.py:73-81,155-160`
- `D/agent_backends.py:330-362`

The deterministic form derives risk from the utterance. Its resolved DOM label can independently require RED confirmation.

**Reproduced**

| Input | Resolved control | Form risk | UI label policy |
|---|---|---|---|
| `click Send` | Send | GREEN | RED |
| `click Submit` | Submit | GREEN | RED |

The extension calls `best.el.click()` before returning the selected label. A RED form that returns `(form, None)` can also fall through into the independent fast DOM executor.

Additional bypasses exist in visual execution.

- `type` with `submit=True` presses Enter without independently classifying submission.
- `step.label or step.target_ref` allows a benign label to conceal a destructive reference.
- `ctrl-v` is accepted by `O/native_actions.py:129-147,389-405` but fails the paste detector requiring `ctrl+v`.
- Legacy vision grounding clicks the newly resolved label without another RED check.

**Surgical fix**

Split resolution from mutation. Apply the same action policy to the actual resolved target, reference, normalized hotkey and submission intent. Require an approved pinned reference before any destructive DOM operation. Make RED outcomes terminal throughout dispatch.

---

## P0-03 - UIA denial and timeout fall through to global physical clicks

**Evidence**

- `D/v37_runtime_wiring.py:282-318`
- `D/agent_loop.py:338-342`
- `R/uia_win.rs:157,170-179,197-203,215-221,354-371`
- `D/agent_backends.py:415-418`
- `P/config.py:153-154`

Only successful UIA invocation returns immediately. Every unsuccessful result reaches the physical-click fallback.

The live caller supplies no `before_img`, so the optional Direct-Hit stencil check is skipped.

**Reproduced with mocked native RPC**

| UIA result | Read-only fixture observed |
|---|---|
| `blindfold_blocked` | Physical click dispatched |
| `no_permission` | Physical click dispatched |
| `element_disabled` | Physical click dispatched |
| `uia_timeout` | Physical click dispatched |

The Rust worker receives queued actions independently of the caller's 1,800 ms receive deadline. A timed-out invocation remains eligible for execution, creating a second-action risk when Python falls back.

Both Direct-Hit and visual execution permit global input in `BACKGROUND`, even though Drive requires opt-in and the MCP backend explicitly rejects unavailable background actions.

**Surgical fix**

- Terminate on denial, disabled targets and privacy errors.
- Treat an actuation timeout as an unknown outcome requiring observation.
- Permit physical input only under the appropriate execution authorization.
- Pass HWND, target fingerprint, cancellation generation and deadline through the UIA queue.
- Check those values immediately before invocation.
- Permit fallback only for an explicitly unsupported capability with a freshly verified target.

---

## P0-04 - Capture denial can expand into full-display capture

**Evidence**

- `R/capture_win.rs:353-364,379-398`
- `D/speculative_capture.py:54-86,119-123`
- `D/visual_executor.py:142-146`
- `D/agent_loop.py:164-178,346-359`
- `D/v36_runtime_wiring.py:278-299`
- `D/agent_backends.py:254-267,308-319`
- `M/vision_tier3.py:124-127,149-150,231-240`
- `M/vision_helpers.py:297-317`

Rust correctly returns `PERM_DENIED` for an elevated target. Python converts all unsuccessful RPC responses and exceptions into `None`. Multiple callers then invoke `capture_active_window_ram(None)`.

That fallback captures a complete display and constructs bounds covering the entire returned image. Single-App masking consequently permits the entire fallback image.

The default Windows desktop BitBlt path also reads composited desktop pixels within the requested rectangle, allowing overlapping windows into the capture. Explicit OCR crop requests enter the desktop capture branch before the HWND permission check.

A separate masking defect applies desktop coordinates to an already cropped image using origin `(0,0)`.

**Reproduced**

A window-local image with desktop bounds `(-1600,0,1600,1000)` became entirely black under the current scoped mask.

**Additional configuration failure**

`vision.enabled=False` gates speculative capture only. A synthetic `LiveAgentLoop.run_task()` still called capture and the visual planner.

**Surgical fix**

Introduce typed capture outcomes. Preserve permission, scope, unsupported and transient-error distinctions. Require an authorized target identity and bounds for every fallback, including Q&A and OCR. Use window-isolated capture for scoped operation. Pass the actual image origin to masking and enforce vision configuration at planner dispatch.

---

## P0-05 - Blindfold purge and redaction are vulnerable to stale workers

**Evidence**

- `D/keyframe_watcher.py:80-86,161-164,244-259,294-311`
- `D/speculative_capture.py:269-292,324-329`
- `D/v36_runtime_wiring.py:183-191,200-207,278-299,329-342`
- `D/v37_runtime_wiring.py:138-157`
- `D/desktop_gbuffer.py:304-309,342-348`
- `D/keyframe_ring.py:261-283`
- `E/state_trigger.js:82-103`
- `S/safety_gate.py:135-145`
- `M/visual_redactor.py:318-336`
- `M/visual_planner.py:315-320`
- `M/temporal_vision.py:242-265`

Four independently verified failures combine here.

1. Speculative capture pushes the original image into the ring before masking, redaction and generation validation.
2. Browser privacy events purge the ring without atomically invalidating speculative frames and G-Buffer workers.
3. Background-tab navigation can overwrite the single global incognito/password state.
4. Optional relaxed Blindfold disables the policy when the redactor is ready. An inference failure returns the original image with `applied=False`, which the visual executor accepts.

The keyframe watcher also captures before running its sensitive-context check. Temporal frame selection filters by age only. Historical Gemini frames retain their stored JPEG bytes.

**Reproduced**

```text
Start speculative capture
Pause capture worker
Clear speculative buffer and purge ring
Release worker
Result: ring contains one newly committed frame
```

A separate synthetic incognito-tab event followed by an unrelated normal-tab navigation cleared the global incognito flag.

**Surgical fix**

Use a shared privacy generation across all capture workers, caches and senders. Check privacy before acquisition and immediately before commit or transmission. Purge every derived store together. Store only sanitized frames, retain tab/document identity, filter historical frames by authorized scope and fail closed on required redaction errors.

Apply the same policy to Gemini Live. `D/runner.py:144-149` attaches its frame gate without a Blindfold callback, and `M/live_frame_gate.py:91-93,137-144` accepts and forwards such frames.

---

## P0-06 - Password-region OCR, private window titles and key identities escape privacy boundaries

**Evidence**

- `R/uia_win.rs:309-317,326-328,361-363`
- `R/ocr_win.rs:190-214`
- `O/native_ocr.py:213-230`
- `D/desktop_gbuffer.py:222-233,293-303,327-340`
- `O/windows_apps.py:154-165`
- `D/v36_runtime_wiring.py:383-396`
- `D/v37_runtime_wiring.py:342-359`
- `M/mouse_hook.py:49-53,163-172,380-383`
- `D/keyframe_watcher.py:184-209`
- `M/temporal_vision.py:162-173`

UIA suppresses known password names but treats failed password-property queries as `false`. OCR independently processes visible pixels. G-Buffer deduplication uses overlap and center-distance heuristics that do not guarantee exclusion of text inside sensitive controls.

**Reproduced**

```text
Password control bounds    (100,100,400,40)
OCR word bounds            (110,110,60,15)
G-Buffer summary           [REDACTED] and SYNTHETIC
```

The fixture demonstrates a protected-region filtering failure. No real password was captured.

Visible background window titles are also included in planning context without per-window Blindfold screening.

Finally, the keyboard hook admits bare `F`. A successful trigger persists as `key_f`, reaches `VisualMemoryStatusEvent.reason` and can enter temporal model headers. The ordinary-letter filter also prevents most typing cadence signals from reaching the watcher.

**Surgical fix**

- Collect sensitive rectangles before UIA pruning.
- Mask protected pixels before OCR and reject intersecting words and lines before deduplication.
- Treat unavailable password metadata conservatively.
- Filter window titles before caching and formatting.
- Remove printable-key triggers and retain coarse state-change metadata only.

---

## P0-07 - RAM-only screenshots and content-free logging invariants are violated

### Screenshot persistence

| Path | Verified write |
|---|---|
| `R/capture_win.rs:86-89`, `R/panel_macos.rs:385-396` | Temporary `od_cap_*.jpg` created through macOS `screencapture` |
| `M/vision_tier3.py:173-195,212-222` | Python macOS fallback writes a temporary display JPEG |
| `M/visual_planner.py:246-258,274-278,364-379` | Codex fallback writes `screen.png` and `last_msg.txt` |
| `M/vision_tier3.py:241-245` | Optional debug screenshot persistence |

Deleting temporary files afterward violates the requested 100% RAM-only invariant. The Codex fallback is reachable after an empty response or app-server error.

### Diagnostic persistence

- `D/runner.py:253,263-266,320-334` serializes incoming and outgoing event payloads.
- `D/audio_runner.py:255-258,354-356` records transcript text and dispatch messages.
- `D/v37_runtime_wiring.py:290,317` records resolved UIA/OCR labels.
- `D/form_executor.py:315,347-350` records utterances and form targets.
- `D/visual_executor.py:95,374` exposes URLs and action text.
- `D/diag_log.py:18-29,45-55` writes and flushes these entries to `daemon.log`.
- `D/headless.py:346`, `D/telemetry.py:108-113,125-130` persist dictation when latency logging is enabled.

**Surgical fix**

Use in-memory ScreenCaptureKit/window capture and inline Codex image transport. Disable file-only vision fallbacks under the RAM-only policy.

Replace payload logging with an allowlist of event type, outcome code, provider, duration, counts and opaque IDs. Exclude utterances, labels, URLs, typed text, model responses and arbitrary exception bodies at the logging boundary.

---

## P0-08 - Abort, HOLD and target verification do not cover actual input dispatch

**Evidence**

- `D/headless.py:192-214,225-248`
- `D/headless_dispatch.py:198-203`
- `D/agent_loop.py:320-342,367-376,424-429`
- `D/visual_executor.py:61-88,367-378`
- `O/native_actions.py:331-339,357-373`
- `D/ws_server.py:407-426`
- `D/runner.py:320-345`

The daemon supplies an epoch-aware `abort_check`. Several downstream paths lose it or evaluate it too early.

Form execution and Direct-Hit receive no cancellation callback. MCP dispatch can occur after an awaited planner call without rechecking. Visual execution checks before stencil capture, then dispatches on a worker that ignores cancellation except during slow scrolling.

Windows ignores the return value of `SetCursorPos`, sleeps 20 ms and emits global mouse events without confirming the actual position. Windows can constrain cursor movement to a clipping rectangle under the documented [SetCursorPos contract](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setcursorpos).

**Reproduced**

```text
abort_check() = true
Target focus click returns failure
inject_text() still called
Enter still dispatched
Executor returns success
```

A separate control-path defect serializes typed commands and abort requests on the same WebSocket. The receive loop awaits the entire command callback before reading the next message.

**Surgical fix**

Check epoch, HOLD, mode, foreground identity and target validity inside the actuator immediately before each effect. Propagate failed focus, typing and submission results. Validate cursor positioning and readback. Keep the WebSocket receiver responsive using supervised command tasks and serialized mutation dispatch.

---

# P1 High-Impact Latency / Reliability / DPI Fixes

## P1-01 - Foveated crop followed by native recrop uses the wrong coordinate space

**Evidence**

- `D/visual_executor.py:201-205,285-300,348-351,395-401`
- `D/v37_runtime_wiring.py:362-378`
- `M/foveated_escalation.py:151-173`
- `M/vision_tier3.py:358-379`

The foveated transform describes a cropped bitmap. The executor retains the full `base_img`. On retry, `crop_zoom_quadrant()` calculates its center using the crop-local transform against the full bitmap, then adds the crop origin again when constructing the new bounds.

**Reproduced with an actual synthetic image**

| Measurement | Result |
|---|---|
| Window bounds | `(-1600,0,1600,1000)` |
| Target | `(-400,600)` |
| First foveated prediction | `(500,500)` |
| First inverse transform | `(-400,600)` |
| Retry inverse transform | `(-224,626)` |
| Error | **176 px horizontally, 26 px vertically** |

The retry image excluded the marked target.

**Fix**

Carry each bitmap together with its exact transform and source-frame identity. For a fresh full-frame recrop, convert the previous normalized point to desktop coordinates, then into the new bitmap's local coordinates. Reject mismatched source identities.

---

## P1-02 - Stencil verification accepts moved windows and skips retry clicks

**Evidence**

- `D/v37_runtime_wiring.py:321-339`
- `M/pixel_stencil_guard.py:39-47,64-75,135-142`
- `D/visual_executor.py:235-256,371-378`

Both stencil patches use the same historical window bounds. A moved window with identical contents can therefore produce identical patches while its absolute target has moved.

The helper returns `None` when live capture fails. The executor proceeds to click. Recrop-after-miss dispatch has no stencil verification.

**Reproduced:** identical before/after images with different desktop origins passed with zero measured drift.

**Fix**

Compare both frame identities and bounds first. Reject moved windows unless the action is explicitly reprojected and revalidated. Extract patches with their respective transforms. Apply the same guard to Direct-Hit, retry clicks and coordinate-based typing.

---

## P1-03 - G-Buffer freshness is app-only and survives scene mutations

**Evidence**

- `D/v37_runtime_wiring.py:40,76-108,168-173,282-318,348-355`
- `D/desktop_gbuffer.py:289-309`
- `D/direct_hit_resolver.py:148-155,189-225`

A snapshot is considered fresh for 1.5 seconds when the application name matches. HWND, PID, window title, bounds, browser document and scene revision are excluded.

UIA and OCR independently resolve the foreground window. Their results are merged under the original probe identity. Successful clicks do not invalidate the snapshot.

A label alone can also admit a zero-area element.

**Reproduced**

- Switching between two windows of the same executable retained a fresh snapshot.
- A zero-area `Play` control resolved as a Direct-Hit candidate centered at `(0,0)`.

An OBS settings popup or Discord modal can therefore reuse the previous window's coordinates.

**Fix**

Key snapshots by stable window/document identity, geometry and generation. Pin UIA and OCR to the same HWND. Reject invalid physical rectangles, invalidate after mutations and prevent older observer results from overwriting newer snapshots.

---

## P1-04 - Browser fast path steals foreign-app and compound commands

**Evidence**

- `D/form_executor.py:314-316,328-331`
- `D/agent_loop.py:328-334`
- `D/browser_bridge.py:40,430-435`
- `E/dom_map.js:296-300,326-331`
- `E/background.js:134-136,185-203`

The form stage correctly identifies some foreign-app commands, but returning `None` immediately exposes them to the independent browser fast path.

The DOM matcher accepts one shared word with a score of 20.

**Reproduced with a synthetic Brave page containing one Play button**

| Extracted query | Result |
|---|---|
| `play on geforce now` | Play clicked |
| `discord and click play` | Play clicked |

The deterministic form also discards the snapshot pin and resolved reference when executing `click_text`. Without a pin, the extension resolves the active tab again.

**Fix**

Classify target application and compound intent once before selecting any fast path. Suppress every browser shortcut for foreign-app commands. Preserve tab/document identity, element reference and fingerprint through execution. Require an unambiguous match.

---

## P1-05 - Browser bridge crosses asyncio event loops unsafely

**Evidence**

- `D/runner.py:260,274-283`
- `D/dispatch_helpers.py:98-124,148-164`
- `D/browser_bridge.py:242-245,309-310,362-372`

The browser server runs on the runner loop. Live-agent execution runs on a separate persistent daemon loop.

`BrowserBridgeServer.call()` creates a future on the calling loop. The WebSocket receiver calls `set_result()` directly from the server loop.

**Reproduced with two real asyncio loops and a fake WebSocket**

```text
RuntimeError: Non-thread-safe operation invoked on an event loop
other than the current one
```

A simulated send failure additionally left one entry in `_pending`.

**Fix**

Own the connection, pending map and futures on one event loop. Marshal complete RPC calls onto that loop using `run_coroutine_threadsafe()` and await the wrapped result. Remove pending entries in `finally` and fail outstanding requests on disconnect.

---

## P1-06 - Visual observation blocks asyncio and repeats expensive work

**Evidence**

| Blocking operation | Location | Verified cost or behavior |
|---|---|---|
| Prefetch wait | `D/speculative_capture.py:300-310` | Synchronous `Event.wait()` up to 600 ms |
| Native HTTP capture | `O/win_native_rpc.py:99,125-130` | Synchronous HTTP with 3-second default timeout |
| Capture and encoding | `D/visual_executor.py:285-300,371,392` | Runs directly on the agent event loop |
| Local model discovery | `M/cascading_vision.py:60-68,180-187` | Runs during planner construction |
| Runtime discovery | `M/byom.py:83-94` | Three sequential synchronous HTTP probes |
| macOS foreground inspection | `O/macos.py:263-267` | Synchronous `osascript` with 1-second timeout |
| Native recognition | `D/v37_runtime_wiring.py:76-100` | UIA followed by independently captured OCR |

**Measured synthetic result:** a scheduled 10 ms asyncio callback executed at 666 ms while the prefetch event remained unset.

The visual loop also encodes a full annotated frame before replacing it with a foveated frame on the first step.

**Fix**

Use asynchronous prefetch completion, bounded capture workers and cached runtime discovery. Select foveation before encoding. Coalesce matching capture, OCR and stencil observations while preserving the target and privacy guarantees.

---

## P1-07 - Fixed settling delays, stale batches and retry control flow

**Evidence**

- `D/visual_executor.py:118,235-256,315-328,340-361,388-416`

A normal nonterminal click waits 80 ms before verification and at least 420 ms afterward. The following iteration acquires another frame.

Other execution defects compound the delay.

- Later batch actions reuse the original transform after `cur_img` changes.
- Rejected padding coordinates use `continue`, allowing dependent actions to run.
- Recrop responses bypass normal `ask_user` and `wait` handling.
- Recrop planner exceptions escape the normal planner error handler.
- An unexpected app switch returns `status="ok"`.

`D/headless_dispatch.py:238-242` translates that final status into an executed action.

**Reproduced:** a batch containing an invalid click, Enter and Done dispatched Enter and returned success with recrop retries exhausted.

**Fix**

Replace unconditional settling with bounded change detection and reuse the latest verified frame. End the current batch on failed preconditions, unexpected geometry changes or missing effects. Route retry responses through the normal action dispatcher. Represent pauses explicitly.

---

## P1-08 - Multi-monitor overlay, scrolling and window management use incompatible bounds

**Evidence**

| Component | Defect |
|---|---|
| `D/visual_executor.py:245,363` | Negative highlight coordinates clamped to zero |
| `D/agent_backends.py:334` | Legacy highlight coordinates have the same clamp |
| `R/lib.rs:227-231` | Overlay canvas covers the primary monitor only |
| `U/overlay_canvas.js:167-175,207-210` | Desktop values passed directly to SVG/CSS |
| `O/native_actions.py:99-126,413-421` | Scroll correction uses primary-screen dimensions |
| `O/windows.py:183-186` | Window tiling uses primary-monitor dimensions |
| `O/windows_apps.py:22-38` | DPI initialization marked complete before success |
| `R/capture_win.rs:140-141` | DPI-awareness result ignored |

**Reproduced:** a cursor at `(-400,600)` with a `1920×1080` primary monitor resolved to `(960,540)` for automatic scrolling.

### Coordinate contract to preserve

| Stage | Required representation |
|---|---|
| `R/capture_win.rs:193-199,311-315,388-405` | Signed desktop bounds and actual encoded dimensions |
| `R/ocr_win.rs:190-201` | Desktop coordinates derived independently on X and Y |
| `R/uia_win.rs:311-316` | Signed UIA desktop rectangles |
| `D/speculative_capture.py:65-74` | Encoded-image pixels per desktop unit |
| `M/foveated_escalation.py:151-173` | Crop-local pixels with explicit desktop origin |
| `M/vision_tier3.py:317-334` | Inverse letterbox transform into desktop coordinates |
| `O/native_actions.py:331-369` | Verified native desktop coordinates |
| Overlay | Monitor-local CSS coordinates derived from monitor origin and scale |

The encoded-image ratio already incorporates downscaling. Applying another blanket monitor DPI multiplier would introduce a new displacement.

**Fix**

Preserve signed desktop coordinates throughout execution. Track separate X/Y image ratios. Use target-monitor work areas for scrolling and tiling. Convert to CSS coordinates exclusively at the overlay boundary. Verify actual DPI-awareness context.

---

## P1-09 - Window matching and background-tab focus report false success

**Evidence**

- `O/windows_apps.py:110-143`
- `O/windows.py:171-186,397-413`
- `O/tab_switcher.py:55-88,168-171`
- `D/v37_runtime_wiring.py:226-243`
- `D/visual_executor.py:274-281,415-416`

Window enumeration stops at the first substring match. A Brave window titled with “OBS Studio” can win before `obs64.exe`.

The tab-switching script reports success even when neither UIA selection nor invocation is supported. It ignores foreground activation results and permits a second pass matching any visible application window.

`show_window()` interprets the Win32 return value as operation success. Microsoft documents that [ShowWindow returns previous visibility](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showwindow).

The visual executor can subsequently adopt whichever application became foreground.

**Fix**

Rank executable identity and registered aliases before title matches. Detect owned dialogs and verify the resulting HWND, minimized state or selected tab. Require an expected navigation destination before adopting a new foreground context.

---

## P1-10 - Native capture synchronization and worker lifetime defects

**Evidence**

- `R/capture_win.rs:144-152,210-241,289-310,392-400`
- `R/ocr_win.rs:148-156,168-188`
- `R/uia_win.rs:170-203,283-291,303-324`
- `R/native_rpc_win.rs:94-106,136-169`

### GDI

The capture code reads DIB memory immediately after GDI operations. Microsoft requires synchronization before direct access to bitmap bits through [CreateDIBSection](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-createdibsection).

Normal-path DC and bitmap cleanup is present. No persistent GDI handle leak was established.

### COM and WinRT

OCR initializes COM with `CoInitializeEx`, tolerates `RPC_E_CHANGED_MODE` and uses WinRT objects without an explicit WinRT initialization scope. WGC can run before the WIC COM scope is entered.

Microsoft specifies per-thread Windows Runtime initialization through [RoInitialize](https://learn.microsoft.com/en-us/windows/win32/api/roapi/nf-roapi-roinitialize).

The OCR engine is created per request. No shared-engine data race was observed.

### Worker lifetime

Native RPC creates a detached thread per connection. Shutdown signals the listener without joining request workers. UIA sibling enumeration can fill the queue before the traversal watchdog is checked again.

**Fix**

Add checked `GdiFlush()` before DIB reads, validate selected objects and use RAII guards. Establish dedicated initialized MTA/WinRT workers with balanced teardown. Bound connection concurrency, UIA queue lengths and sibling traversal. Join workers during shutdown.

---

## P1-11 - Prompt history and malformed planner output bypass intended boundaries

**Evidence**

- `M/ax_pruner.py:142-160`
- `M/visual_planner.py:215-237,309-331,341-357`
- `M/fast_vision.py:118-139`
- `D/visual_executor.py:73-81,97-103,381`
- `O/tab_switcher.py:168-171`
- `M/cascading_vision.py:155-166`

AX text receives explicit untrusted-tag escaping. History is concatenated directly into the prompt.

A page-controlled tab title can enter history through `Switched to {label}`. Typed content also enters history through the first 40 characters of the injected text.

The planner parser accepts partial output using `raw_decode()` and silently discards non-object batch members.

**Reproduced**

| Model response | Current behavior |
|---|---|
| `[null, {"action":"press","text":"enter"}]` | Executes the remaining valid action |
| Valid action followed by trailing content | Accepted |
| `[]` | Rejected |

Gemini retries empty responses with larger token limits without distinguishing blocked responses from token exhaustion. Three consecutive local errors disable the local layer for the remaining lifetime of that client.

**Fix**

Use structured, sanitized action history and wrap external strings as untrusted data. Validate the entire JSON response and batch atomically. Retry only eligible failures within a total deadline. Give the local circuit breaker a cooldown and recovery probe.

---

# P2 Polish & Hardening Items

## P2-01 - Overlay visibility churn

`U/overlay_canvas.js:8-14,152-165,196-205` clears the previous target before registering its replacement. Replacing the sole target therefore produces a hide/show sequence.

`R/panel_win.rs:70-85,112-123` performs native visibility changes and ignores capture-exclusion failures.

**Fix:** replace targets atomically, debounce empty transitions and check display-affinity results. The concurrent swarm overlay edit already introduces atomic replacement and delayed hiding at its working-tree lines `185-198,255-266`. Preserve and regression-test that implementation.

The visibility churn is verified. Its contribution to the reported physical Windows flicker remains unmeasured.

## P2-02 - Coordinate endpoints can resolve outside the window

`M/vision_tier3.py:299-333` accepts the inclusive maximum content edge and clamps coordinates to `orig_width` and `orig_height`.

A normalized X coordinate of `1000` mapped to `0` for a window spanning `[-1600,0)`, one desktop pixel beyond its rightmost valid coordinate.

**Fix:** define half-open pixel bounds and validate rounded native coordinates before dispatch.

## P2-03 - macOS Direct-Hit OCR is unreachable through normal wiring

`R/lib.rs:369-371,404-405` supplies native RPC credentials on macOS. `R/native_rpc_win.rs:212-215` advertises Windows-only OCR. `R/ocr_win.rs:123-128` returns unsupported elsewhere.

`O/native_ocr.py:213-236` prioritizes any RPC client over Apple Vision. `D/v37_runtime_wiring.py:148-151,216-219` and `D/agent_loop.py:338-342` normally provide no fallback image.

**Fix:** select OCR by advertised capability and platform. Supply an authorized in-memory image to the Apple Vision backend and verify its runtime availability.

## P2-04 - HOLD resume can report completion without continuing work

`D/headless.py:79,237-248,302-310` snapshots `_remaining_steps`, which is initially empty. `D/headless_dispatch.py:212-213` records agent history after the agent call returns.

Resume can consequently report `soft_takeover_all_steps_satisfied` despite interrupted work. The nonempty branch also reports resumed status without scheduling execution.

**Fix:** checkpoint completed actions after each verified mutation. Persist the remaining goal and dependencies. Resume through a new observation and execution epoch, requiring fresh approval when necessary.

## P2-05 - Gate S size and license checks provide incomplete assurance

### File-size ratchet

The read-only size check completed successfully with five warnings.

| File | Lines |
|---|---:|
| `M/vision_tier3.py:492` | 492 |
| `packages/audio_engine/src/opendive_audio/duplex_stream.py:455` | 455 |
| `tests/test_live_agent_and_freefall_features.py:463` | 463 |
| `tests/test_voice_and_tab_fixes.py:467` | 467 |
| `tests/unit/test_mouse_guard_ws_doctor.py:462` | 462 |

`scripts/check_sizes.py:9-10,37-42` warns above 450 and fails above 700. The five files exceed the repository's stated 450-line target.

### License hygiene

The license script passed. No forbidden heavyweight Python package was identified in the audited lockfile.

The stated Apache/MIT/BSD-only contract in `AGENTS.md:30` is stricter than the implemented denylist in `scripts/check_licenses.py:41-44,87-112`.

Verified locked distributions include:

| Distribution | Lockfile | Installed metadata |
|---|---|---|
| certifi 2026.11.20 | `uv.lock:48-49` | `certifi-2026.11.20.dist-info/METADATA:8` - MPL-2.0 |
| tqdm 4.70.2 | `uv.lock:1340-1341` | `tqdm-4.70.2.dist-info/METADATA:6` - MPL-2.0 AND MIT |
| typing-extensions 4.16.0 | `uv.lock:1352-1353` | `typing_extensions-4.16.0.dist-info/METADATA:9` - PSF-2.0 |

Metadata paths are relative to the inspected `.venv/lib/python3.12/site-packages/`.

**Fix:** reconcile these existing dependencies with the repository policy, distinguish SPDX `AND` from `OR`, and enforce the intended positive allowlist. Split oversized files along existing module responsibilities.

---

# Wave 2 Fix Plan

## Phase 1 - Safety and privacy release blockers

### Owner A - Approval and execution control

**Files:** `D/headless.py`, `D/headless_dispatch.py`, `D/control_plane.py`, `D/dispatch_helpers.py`, `S/safety_gate.py`

- [ ] Implement immutable, backend-specific pending actions and mandatory redemption hashes.
- [ ] Revalidate identity, epoch, scope and privacy immediately before redemption.
- [ ] Remove task-wide approval replay.
- [ ] Normalize paste combinations and classify implicit submission.
- [ ] Restore HOLD checkpointing and real continuation.
- [ ] Add approval-substitution, stale-target, double-redemption and cancellation tests.

**Closes:** P0-01, shared policy for P0-02/P0-08, P2-04.

### Owner B - Privacy and visual memory

**Files:** `D/speculative_capture.py`, `D/keyframe_ring.py`, `D/keyframe_watcher.py`, `D/v36_runtime_wiring.py`, `M/visual_redactor.py`, `M/live_frame_gate.py`, `M/temporal_vision.py`, `M/mouse_hook.py`

- [ ] Implement shared privacy generation and atomic commit validation.
- [ ] Check privacy and scope before acquiring screenshots.
- [ ] Store sanitized frames only.
- [ ] Invalidate every cache and pending worker during purge.
- [ ] Track browser privacy by active tab/document identity.
- [ ] Remove printable-key identity from triggers and downstream metadata.
- [ ] Test purge during paused capture and concurrent observer refresh.

**Closes:** P0-04, P0-05, key-identity portion of P0-06.

### Owner C - Browser resolution and dispatch

**Files:** `D/form_executor.py`, `D/browser_bridge.py`, `S/command_form_filler.py`, `E/background.js`, `E/dom_map.js`, `E/state_trigger.js`

- [ ] Separate target resolution from DOM mutation.
- [ ] Preserve pin, document revision, element reference and fingerprint.
- [ ] Apply Owner A's approval policy to actual resolved controls.
- [ ] Suppress browser shortcuts for compound and foreign-app commands.
- [ ] Marshal RPC lifecycle onto the browser server loop.
- [ ] Test active-tab replacement, disconnect, timeout and RED labels.

**Closes:** P0-02, P1-04, P1-05.

### Owner D - Logging and responsive control transport

**Files:** `D/runner.py`, `D/ws_server.py`, `D/audio_runner.py`, `D/diag_log.py`, `D/telemetry.py`

- [ ] Replace raw event and transcript logging with safe structured metadata.
- [ ] Apply the same content policy to latency records.
- [ ] Keep abort and HOLD processing responsive during typed commands.
- [ ] Supply privacy callbacks to live-frame wiring.
- [ ] Add synthetic secret-canary tests covering every logging sink.

**Closes:** logging portion of P0-07, transport portion of P0-08.

## Phase 2 - Native capture, coordinates and visual execution

### Owner E - Native Windows and macOS capture

**Files:** `R/capture_win.rs`, `R/ocr_win.rs`, `R/uia_win.rs`, `R/native_rpc_win.rs`, `R/panel_macos.rs`, `O/win_native_rpc.py`, `O/native_ocr.py`

- [ ] Preserve typed capture denials and reject unauthorized crop requests.
- [ ] Implement in-memory macOS capture with window identity and point-space bounds.
- [ ] Add GDI synchronization and checked resource guards.
- [ ] Initialize WinRT on dedicated workers with bounded queues.
- [ ] Attach deadlines, target identity and cancellation generations to UIA actions.
- [ ] Exclude sensitive pixels before OCR and propagate protected rectangles.
- [ ] Test resource counts, hung providers, stale queues and permission denial.

**Closes:** native portions of P0-03 through P0-07, P1-10, P2-03.

### Owner F - Desktop perception and Direct-Hit

**Files:** `D/desktop_gbuffer.py`, `D/direct_hit_resolver.py`, `D/v37_runtime_wiring.py`

- [ ] Bind snapshots to HWND/PID, geometry and scene generation.
- [ ] Reject stale commits, invalid geometry and protected-region OCR.
- [ ] Filter background titles before storing or formatting them.
- [ ] Invalidate after successful mutations.
- [ ] Treat UIA denials and uncertain outcomes as terminal.
- [ ] Integrate Owner A's immutable approval and cancellation contract.
- [ ] Require verified stencil evidence for physical fallback.

**Closes:** P0-03, perception portion of P0-06, P1-02, P1-03.

### Owner G - Visual executor and agent integration

**Files:** `D/agent_loop.py`, `D/visual_executor.py`, `D/agent_backends.py`

- [ ] Enforce vision-enabled, scope and mode checks across all paths.
- [ ] Recheck cancellation inside action workers and after awaited planning.
- [ ] Pass complete target identity to Direct-Hit and visual dispatch.
- [ ] Integrate Owner C's compound routing decision.
- [ ] Maintain immutable source-frame/transform pairs.
- [ ] Replace unconditional settling and duplicate capture with verified frame reuse.
- [ ] Stop dependent actions after a failed prerequisite.
- [ ] Unify normal and retry action handling.

**Closes:** integration portions of P0-01 through P0-08, P1-01, P1-02, P1-06, P1-07.

### Owner H - Vision math and planner transport

**Files:** `M/vision_tier3.py`, `M/vision_helpers.py`, `M/foveated_escalation.py`, `M/pixel_stencil_guard.py`, `M/visual_planner.py`, `M/fast_vision.py`, `M/cascading_vision.py`, `M/byom.py`

- [ ] Remove temporary-file capture and Codex image transport.
- [ ] Implement composable transforms, signed origins and half-open boundaries.
- [ ] Validate separate before/after stencil geometries.
- [ ] Make model discovery asynchronous and cached.
- [ ] Validate complete JSON responses atomically.
- [ ] Sanitize history, classify empty-response reasons and recover the local circuit breaker.
- [ ] Split `vision_tier3.py` below 450 lines.

**Closes:** vision portions of P0-04/P0-07, P1-01, P1-02, P1-06, P1-11, P2-02.

### Owner I - OS input, window management and overlay

**Files:** `O/native_actions.py`, `O/windows.py`, `O/windows_apps.py`, `O/tab_switcher.py`, `R/lib.rs`, `R/panel_win.rs`, `U/overlay_canvas.js`

- [ ] Verify DPI context, cursor placement, foreground identity and target-monitor work area.
- [ ] Preserve signed coordinates through native execution.
- [ ] Rank process identity and owned dialogs ahead of title substrings.
- [ ] Confirm real window and tab postconditions.
- [ ] Convert desktop coordinates to monitor-local CSS coordinates.
- [ ] Preserve concurrent overlay debounce changes and verify capture exclusion.

**Closes:** native input portion of P0-08, P1-08, P1-09, P2-01.

## Phase 3 - Required regression matrix

| Environment | Required verification |
|---|---|
| Windows 11, mixed 100%/150%/200% DPI | Left, right and above-primary monitors. Move windows between monitors during planning. Verify click, stencil, scroll, highlight and nested recrop. |
| GeForce NOW | Direct-Hit OCR, animated background, ambiguous labels, recrop misses and delayed transitions. |
| OBS Studio | Settings dialogs, owned popups, overlapping windows and repeated same-process mutations. |
| Brave, Discord and Steam | Foreign-app commands, duplicate labels, background tabs, incognito transitions and compound focus-then-click commands. |
| PowerShell and elevated windows | UIPI refusal without expanded capture or physical fallback. |
| macOS 26 Apple Silicon | In-memory Retina capture, secondary displays, Apple Vision OCR, privacy denial and focus restoration. |
| Cancellation | Abort during inference, native RPC, pre-click verification, text injection, UIA queueing and same-socket typed execution. |
| Privacy | Synthetic secrets in titles, OCR regions, dictation, planner history, exception messages, temporal frames and diagnostic sinks. |
| Performance | Record p50/p95 trigger-to-observation, observation-to-inference, inference-to-dispatch and dispatch-to-feedback. Count captures and encodes per action. |
| Gate S | Run `make check`, verify schema synchronization, check the 450-line target, audit dependency metadata and monitor native handle/thread counts across repeated capture cycles. |

## Verification status

**Completed:** source inspection, isolated confirmation replay, UIA fallback, OCR exclusion, stale-cache and purge races, nested crop math, stencil movement, browser matching, cross-loop futures, malformed planner output, cancellation, disabled vision, prefetch blocking, file-size checks and installed-license inspection.

**Outstanding:** live Windows and macOS application testing, GPU flicker attribution, real latency distributions, native handle stress tests and the complete `make check` gate.

No repository files were modified during this audit.