# OpenDive Snappy v2 — Session Handoff (Ready for Windows 11 Live Test)

> **Date:** 2026-12-16  
> **Repo:** `/Users/charley/opendive` (`main`)  
> **Gate:** `make check` green — `ruff` 0, `pyright` 0, **318 passed**, sizes/licenses/schema OK.

---

## 1. Locked-In Decisions from Charley
- **Live PC Hardware:** Windows 11 desktop, 64 GB RAM, **NVIDIA RTX (6–8 GB VRAM)**, Corsair VOID headset mic.
- **Primary Brain Stack:**
  1. **Default ($0 API cost on ChatGPT sub):** Persistent warm-started `codex app-server --listen stdio://` (`gpt-6.1-terra`, inline JPEG data URLs, zero temp files, fixed to work natively on Windows 11).
  2. **Direct HTTP/2 Fast Lane (when API key set):** Persistent keep-alive HTTP/2 (`gpt-6.1-terra` with `reasoning_effort="none"`, Gemini, Claude, OpenRouter) + 1–4 step compound action batching.
  3. **Realtime Live Mode (`gemini-4-live`):** Bidirectional WebSocket client (`thinkingLevel=MINIMAL`, `NON_BLOCKING` tools, `contextWindowCompression`, `sessionResumption`, `<=1 fps` JPEG).
- **Voice Trigger Feel:** **Both equally (auto-detect Tap vs Hold on `Ctrl+Space`)** — short tap (`<250 ms`) toggles hands-free listening with live Moonshine captions + instant `"thank you"` early cutoff; holding (`>=250 ms`) acts as Push-to-Talk firing immediately on key release.
- **Browser Control:** **Turbo Browser Mode (local MV3 extension over `ws://127.0.0.1:18766/browser`) + Vision fallback.**

---

## 2. What Was Implemented & Verified This Session

| Subsystem | Files | Key Changes |
|---|---|---|
| **Streaming Local Voice** | `packages/audio_engine/src/opendive_audio/` (`warm_stt.py`, `noise_escape.py`, `speech_branch.py`, `moonshine_stt.py`, `aec_bridge.py`) + `packages/daemon/src/opendive_daemon/` (`audio_bootstrap.py`, `audio_runner.py`) | Promoted Moonshine `.ort` live captions + real-time `"thank you"` cutoff; added resident loopback `whisper-server` (`HybridStreamingTranscriber`, zero cold `whisper-cli.exe` reload); added Freefall-style steady-noise escape for PC fans; added `bypass_ns_for_stt=True` (clean raw PCM when no TTS playing); added `force_finalize()` for PTT release. |
| **1-Hop Hot Path & Tier-0** | `packages/daemon/src/opendive_daemon/` (`headless.py`, `executor.py`, `runner.py`) + `packages/router_safety/src/opendive_router/parametric_fastpath.py` | Explicit triggers (`Ctrl+Space`/clap/typed) skip synchronous `Kev-4B` (`skip_systemone_on_explicit_trigger=True`) while keeping 100% deterministic Blindfold + RED confirmation gates; stopped auto-starting 2.89 GB `llama-server` on cloud/hybrid profiles; expanded `<1 ms` Tier-0 shortcuts (`go back`, `reload`, `reopen tab`, `undo`, `copy`, `scroll to top/bottom`, etc.). |
| **Warm Vision Brain** | `packages/mcp_agents/src/opendive_mcp/` (`codex_app_server.py`, `gemini_live_client.py`, `visual_planner.py`, `vision_helpers.py`) + `packages/daemon/src/opendive_daemon/` (`visual_executor.py`, `agent_loop.py`) | Ported & Windows-enabled persistent `codex app-server` JSON-RPC client (warm-started in background at launch); removed sequential `ocu` pre-scrapes from visual steps; switched to in-memory 720p JPEG Q80; added 1–4 step compound action batching + persistent HTTP keep-alive + optimistic `StatusUpdateEvent` HUD progress. |
| **Focus-Free Windows HUD & Tap/Hold** | `apps/overlay-tauri/src-tauri/src/` (`panel_win.rs`, `panel_macos.rs`, `lib.rs`) + `apps/overlay-tauri/ui/` (`index.html`, `js/hud_pill.js`, `js/ws_client.js`) | Win32 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST` + `SW_SHOWNOACTIVATE` (zero Chrome focus theft) + `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` (HUD invisible in screenshots); auto-detect `<250 ms` Tap vs `>=250 ms` Hold on `Ctrl+Space`; live `status_update` phase labels without HUD collapsing. |
| **MV3 Turbo Browser Bridge** | `apps/browser-extension/` (`manifest.json`, `background.js`, `README.md`) + `packages/daemon/src/opendive_daemon/browser_bridge.py` | Local loopback `ws://127.0.0.1:18766/browser` extension (20s keepalive, zero telemetry) handling YouTube comment scroll, description expand+copy, visible link/video clicks in `<400 ms` with Blindfold enforcement. |
| **Protocol, Bench & Tests** | `packages/shared_protocol/` (`events.py`, `config.py`), `schemas/ws_events.schema.json`, `packages/daemon/src/opendive_daemon/bench.py`, `tests/test_snappy_v2.py` | Added `StatusUpdateEvent` & `VoiceTriggerEvent` to `WsEnvelope v1.0`; added `opendive bench` live micro-benchmark; added 9 new Snappy v2 test suites (**318 total passing**). |

---

## 3. Pending When Charley Gets Back / Next Session
1. **High-leverage differentiators extracted from Charley's ChatGPT Space critique (next sprint after Win11 live test):**
   - **Execution Epochs + Latched Hold + In-Place Voice Correction:** Assign monotonic `(task_id, epoch)` checked at the single final actuator gate (zero stale clicks after Stop/correction); latch `HOLD` on user mouse/keyboard takeover (never quietly auto-resume); support in-place local revision (`"no, the one below it"`, `"the other tab"`) keeping prior verified steps.
   - **Observe → Propose → Authorize → Apply → Verify contract:** Verify real postconditions (active tab/URL change, DOM/AX field readback) instead of assuming click/type succeeded; prefer direct DOM input / UIA `ValuePattern` / settable AX value so user's clipboard (images/text) is never clobbered.
   - **Strict Pinned Browser Tab & Document Identity:** Upgrade `apps/browser-extension/background.js` + `browser_bridge.py` from `activeTab` to explicit pinned `(windowId, tabId, origin, documentId, domRevision)` — refuse/re-ask on cross-origin navigation, discarded/frozen tabs, or DOM reorder instead of silently acting on the wrong tab.
   - **Bilingual EN / Québec French (`fr-CA`) + Code-Switched Tier-0:** Add deterministic offline EN/FR-CA commands (`"va à l'onglet d'avant"`, `"descends d'une page"`, `"switch à l'autre tab"`, `"ferme l'onglet"`), plus multilingual `whisper` model support (not `.en`-only) when French is enabled.
   - **Explicit Mic Privacy State:** Distinguish hardware mic-open vs command-gated state and allow optional mic-only-on-hold mode.
   - **License Catch from Page 2:** `nvidia/parakeet-tdt-0.6b-v3` weights are **CC BY 4.0** (outside OpenDive's Apache-2.0/MIT/BSD allowlist) — keep our default local STT on **MIT Moonshine `.ort` + MIT `whisper-server`** (no CC-BY-4.0 weights without an explicit license policy decision).
   - **UX & Trust Polish from Page 2:**
     - *Edit-the-Plan Card (OBS / Blender style):* Compact inspectable card (`scope` / `target` / `pending change` / `verified evidence`) where `"no, the one below"` edits one slot and invalidates dependent approvals without restarting the job.
     - *Soft Takeover & Reacquisition (Ableton Pick-Up style):* On user mouse/keyboard takeover, latch `HOLD`; on explicit resume, re-read target state and skip steps the user already completed instead of re-firing stale actions.
     - *One-Use Epoch-Bound Approvals & Zero-Download Typed First Run:* Bind every approval to `(op, target, params, precondition, epoch, expiry)`; keep typed + Guide + MV3 Browser working with zero mandatory GB downloads.
     - *Later R&D:* "Point-and-talk" (bind `"this one"` to the semantic DOM element under pointer at spoken timestamp).
   - **Keep cross-platform (Windows 11 + macOS) + Vision fallback:** Apply these Mac-originated ideas cross-platform (don't drop Windows 11 or universal Vision fallback!).
2. **Commit & push** when ready (`git status` currently holds all verified Snappy v2 changes uncommitted on `main`).
3. **Windows 11 live test checklist (once home):**
   ```powershell
   git pull
   uv sync
   uv run opendive bench
   cd apps\overlay-tauri && cargo tauri build   # verifies panel_win.rs + tap/hold Ctrl+Space
   ```
   - Optional 10-second Turbo Browser install: `chrome://extensions` → Developer mode → **Load unpacked** → `apps\browser-extension`.
   - Test north-star flow: `Ctrl+Space` tap (`"scroll down, thank you"`), `Ctrl+Space` hold (PTT `"open YouTube"`), YouTube video click, comment scroll, description copy.
4. **Next high-leverage upgrades after live Win11 benchmark:**
   - Port Freefall's Rust `Windows.Graphics.Capture` + WIC JPEG (`capture_win.rs`) and `IUIAutomation` cursor-free Windows Background Mode (`uia.rs` / `background.rs`) into `apps/overlay-tauri/src-tauri/` once `panel_win.rs` compiles and tests clean on Windows 11.
   - Wire `GeminiLiveClient` into a toggleable Live Mode in the HUD/daemon if Charley wants continuous streaming voice+vision.
