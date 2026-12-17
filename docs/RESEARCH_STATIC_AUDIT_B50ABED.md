# OpenDive — Static Code Audit (`b50abed`) & Snappy v2 Working-Tree Cross-Check

> **Status:** Researched engineering findings & disposition baseline (**not** implementation authorization).
> **Origin:** Independent static code & pinned-interface audit of `main` (`b50abed`), cross-checked line-by-line against the current unpushed Snappy v2 working tree in `/Users/charley/opendive`.
> **Evidence Discipline:** Explicitly distinguishes **Code** (verified reachable path/bug in current source), **External** (upstream documented guarantee/experiment in original scope), and **Unmeasured** (runtime latency, live macOS/Win11 permissions, VoiceOver/Switch Control behavior, comparative model quality).
> **Date:** 2026-12-16

---

## Executive Verdict & Ranking

1. **Verified App Outcomes (Priority #1):** Fix truthful browser/MCP results, verify the `@playwright/mcp@0.0.87` tool schema (`ref` vs `target`), fix `asyncio.run` per-turn loop closure on persistent supervisors, and prove one verified outcome on a scoped target before tuning models or adding a new event bus.
2. **Silent, Inspectable Interaction (Pursue):** Separate typing from mic arming, preserve typed drafts on blur/leave, restrict RED approval to the explicit named control, make `global_hotkey` configurable (avoiding bilingual macOS `Ctrl+Space` input-source collision), and keep status/results inspectable without racing a short timer.
3. **Trigger-Time Context Binding (Pursue Narrowly):** Capture a short-lived target identity reference at trigger onset (not after transcription), propagate observed owner identity on `ObservationSnapshot`, and fix the `ScreenQaEngine` positional argument inversion bug (`query`/`context`/`source` vs `system_p`/`ui_ctx`/`query`).
4. **Offline Practice & Honest Capability Readiness (Pursue):** Never report "Ready" on failed sidecar restart or mere file existence; add a zero-download, network-independent typed rehearsal on an app-owned fixture; separate mic-signal-detected from full-duplex live readiness; fix polite-prefix normalization for numeric volume (`"please set volume to 40%"`).
5. **Literal Transport & Scoped App-Name Disambiguation (Conditional):** Stop stripping `"thank you"` from typed/CLI literal payloads (`"search YouTube for Dido Thank You"`), reject 2-char fuzzy matches (`"open AI"` → `"mail"`) and surface fuzzy ties (`"open studio"` → Android Studio vs VS Code) explicitly as clarification instead of silently picking alphabetically first; only consider an explicit user-approved app alias glossary afterward.
6. **Second Vision Model (Defer):** Fix deterministic pointer/reticle bugs first — Guide pulsing `obs.bounds[0]` unconditionally, `unmap_normalized_point()` clamping out-of-content letterbox padding onto real window edges, and `ChangeGate` 96×60 averaging hiding small meaningful transitions — then test same-model native recrop before adding any second vision model.

---

## Cross-Check Against Unpushed Snappy v2 Working Tree

Every static finding from `b50abed` was checked directly against the current uncommitted Snappy v2 working tree:

| # | Audit Finding (`b50abed`) | Exact Current Location | Status in Unpushed Snappy v2 Tree |
|---|---|---|---|
| **1a** | `dispatch_mcp_step` ignores Playwright `McpCallResult.ok` / `isError` and unconditionally returns `(True, "Clicked ...")` | `packages/daemon/src/opendive_daemon/agent_backends.py:237-252` | **STILL LIVE** |
| **1b** | `PlaywrightClient` pins `@playwright/mcp@0.0.87` and sends `{"ref": ref}` vs upstream `target` schema | `packages/mcp_agents/src/opendive_mcp/playwright_client.py:105,167-186` | **STILL LIVE** (verify live `tools/list` contract) |
| **1c** | `run_coro_sync` spawns a fresh `asyncio.run()` per turn, closing the loop underneath persistent supervisor reader tasks | `packages/daemon/src/opendive_daemon/dispatch_helpers.py:66-73` | **STILL LIVE** (multi-turn repeat failure risk) |
| **1d** | Visual loop discards `change_gate.check(img)`, sleeps fixed delays, and returns `status="ok"` when exhausting `max_steps` | `packages/daemon/src/opendive_daemon/visual_executor.py:150,299-309` | **STILL LIVE** (sleeps shortened to `0.08s`/`0.18s`, still discards `ChangeGate` and returns `ok` on max steps) |
| **1e** | `ChangeGate` 96×60 MAD threshold `1.5` misses small meaningful changes (33 max-changed samples = `1.46 < 1.5`) | `packages/mcp_agents/src/opendive_mcp/vision_helpers.py:14-16,63-64` | **STILL LIVE** |
| **2a** | Clicking `"Type a command"` emits `HudFocusChangedEvent(focused=True)`, which arms speech in `runner.py` | `apps/overlay-tauri/ui/js/hud_pill.js:370-373` + `packages/daemon/src/opendive_daemon/runner.py:304-307` | **STILL LIVE** |
| **2b** | Blur / leaving command bar wipes unfinished draft (`resignKey` → `setCommand(false)` → `input.value = ""`) | `apps/overlay-tauri/ui/js/hud_pill.js:357-368` | **STILL LIVE** |
| **2c** | Pressing `Enter` outside a button while `hud-pill` is focused approves a `RED` confirmation | `apps/overlay-tauri/ui/js/hud_pill.js:428-432` | **STILL LIVE** |
| **2d** | Global hotkey `Ctrl+Space` hardcoded in Rust, ignoring `config.overlay.global_hotkey` (macOS bilingual input-source collision risk) | `apps/overlay-tauri/src-tauri/src/lib.rs:190` | **STILL LIVE** |
| **3a** | Context probe is read *after* transcription (`_build_probe` in `on_utterance`), `ActiveWindowInfo` lacks durable window/tab ID, and OCU fallback picks first non-OpenDive app without propagating owner to `dispatch_mcp_step` | `packages/daemon/src/opendive_daemon/headless.py:134-153,484` + `agent_loop.py:203-231` | **STILL LIVE** |
| **3b** | **CRITICAL BUG:** `ScreenQaEngine._answer_from_text` calls `text_llm(query, wrapped, source)` while `agent_backends.py` defines `_text_llm(system_p, ui_ctx, query)` — **inverting `query` into system prompt and `"dom"`/`"ax"` into user query!** Plus `capture_provider` is omitted so Q&A vision fallback is dead. | `packages/mcp_agents/src/opendive_mcp/qa_steer.py:169,215` + `packages/daemon/src/opendive_daemon/agent_backends.py:106-141` | **STILL LIVE** |
| **4a** | `finish_setup_and_launch` logs sidecar restart error, then still emits `sidecar-restarted`, closes wizard, and shows HUD | `apps/overlay-tauri/src-tauri/src/lib.rs:127-143` | **STILL LIVE** |
| **4b** | `SET_VOLUME_RE` matches `cleaned` instead of polite-prefix `normalized`, so `"please set volume to 40%"` misses Tier-1.5 | `packages/router_safety/src/opendive_router/parametric_fastpath.py:264,366` | **STILL LIVE** |
| **4c** | Setup mic test runs sequential record/playback (ignoring playback errors) instead of testing simultaneous duplex pair; legacy `whisper-cli` writes temp WAV (mitigated when `warm_whisper` server is active, still true on CLI fallback) | `packages/daemon/src/opendive_daemon/setup_wizard.py` + `whisper_stt.py` | **PARTIALLY MITIGATED** (`warm_whisper` uses in-memory WAV; CLI fallback still writes disk; mic test still sequential) |
| **5a** | `strip_goodbye_word()` runs unconditionally on typed/CLI commands too (`"search YouTube for Dido Thank You"` → `"Dido"`) | `packages/daemon/src/opendive_daemon/headless.py:446` | **STILL LIVE** |
| **5b** | Tier-0 fuzzy launch only skips `< 2` chars (`"open AI"` → `"mail"` at WRatio 90) and silently picks first alphabetical winner on ties (`"open studio"` → Android Studio vs VS Code) | `packages/router_safety/src/opendive_router/tier0_fastpath.py:297-327` | **STILL LIVE** |
| **5c** | Whisper CLI stores `keyterms` without passing them; Moonshine 0.1.6 `set_keyterms` works (`boost=2` helps listed terms with small general-word tradeoff) | `packages/audio_engine/src/opendive_audio/whisper_stt.py`, `warm_stt.py`, `moonshine_stt.py` | **STILL LIVE** |
| **6a** | Guide mode blindly highlights `obs.bounds[0]` before answering, regardless of which element was asked about | `packages/daemon/src/opendive_daemon/agent_backends.py:91-100` | **STILL LIVE** |
| **6b** | `unmap_normalized_point()` clamps out-of-content letterbox padding points onto real window edges (37.5%–43.75% non-content area) instead of rejecting padding points; `crop_zoom_quadrant()` is unused on the main visual path | `packages/mcp_agents/src/opendive_mcp/vision_tier3.py:268-288,317-350` | **STILL LIVE** |

---

## Independent Test & Telemetry Reality Check

- **Existing tests prove wiring, not real outcomes:**
  - The visual E2E test uses a fake screenshot, canned planner steps, and mocked native input — it does not prove which real control fired or real latency.
  - The Guide test asserts only that *a* highlight pulse was emitted, not that it pointed at the queried target.
  - The sidecar contract test launches dry-run in a controlled environment — it does not verify packaged signing, live macOS/Win11 permissions, or VoiceOver / Switch Control operability in WKWebView/WebView2.
- **Telemetry zero-default ambiguity:**
  - `LatencyRecord` defaults missing stage timings (`app_response_ms`, `feedback_ms`) to `0.0`, making "not observed" indistinguishable from "instantaneous."
  - Future telemetry should carry `(attempt_id, target_id, epoch)` with explicit `measured | missing` markers and separate provider latency from verified app-state lag — **never** logging raw text, audio, or screenshots to collect clocks.
- **Separate Correctness Ledgers Required:** Track `already_true`, `tool_error`, `verified_transition`, `readback_missing`, `target_stale`, `no_permission`, and `unknown` separately before optimizing latency.

---

## Key Quantitative / External Priors Recorded by the Audit

- **Playwright MCP `v0.0.87`:** Already provides per-tab snapshot revisions and compact after-action diffs (or `"None"`) — evaluate reusing supported replies as bounded observations before building a custom event bus.
- **CB-Whisper Table 5:** Naïve decoder prompting improved named-entity recall (`83.4% → 93.3%`) while degrading general mixed WER (`4.9% → 5.8%`) — supports isolating slot-level entity resolution from global transcript rewriting.
- **Moonshine 0.1.6 `set_keyterms`:** 500-utterance Small sample (100 terms): `boost=2` reduced listed-word error (`9.69% → 7.06%`) with slight non-listed increase (`4.70% → 4.85%`); `boost=4` degraded non-listed to `5.47%`.
- **Visual Recrop vs Second Model:**
  - *ScreenSpot-Pro* (OS-Atlas-7B): `18.9% → 40.2%` with tailored recrop (`4.0% → 15.1%` on icons) — supports wiring bounded native recrop + content-rect rejection *before* adding a second vision model.
  - *GUI-Actor 2B* verifier reranking: `36.7% → 41.8%` on ScreenSpot-Pro, `88.6% → 89.3%` on V2, at ~8.87 GB safetensors on disk with heavy ML deps conflicting with OpenDive's dependency policy.
  - Prefer deterministic hit-testing (`AXUIElementCopyElementAtPosition`, `document.elementFromPoint`, UIA `ElementFromPoint`) + exact content rectangles (`ScreenCaptureKit` / WGC) as first-line verification before considering an abstain-only local verifier.
