# OpenDive Architecture

This document describes the package-by-package architecture, real-time audio signal flow, four-tier execution cascade, square-letterbox visual grounding, two-window `tauri-nspanel` v2.1 shell, and loopback WebSocket protocol (`v1.0`) implemented in `~/opendive`.

---

## 1. Monorepo Package Map

OpenDive is organized as a Python 3.12+ `uv` workspace plus a Rust/Tauri v2 desktop overlay shell. Every source file is mechanically kept `<= 450` lines (hard fail `> 700` lines via `scripts/check_sizes.py`).

| Package / Directory | Python Import / Crate | Responsibilities |
|---|---|---|
| `packages/shared_protocol/` | `opendive_protocol` | Single source of truth for frozen Pydantic v2 contracts (`extra="forbid"`): `events.py` (WS v1.0), `systemone.py` (`/v1/systemone` request/response normalizer), `actions.py` (`ActionPlan`, `MacrosFile`, `ContextProbe`, `SensitiveBlindfoldConfig`), `config.py` (`OpenDiveConfig`, hardware profiles), and `export_schema.py` (`make schema`). |
| `packages/os_adapters/` | `opendive_os` | Cross-platform OS control abstraction (`base.py`) with concrete adapters for `macos.py` (CoreServices/AppleScript/Quartz), `windows.py` (Win32/UIA/`pycaw`/UIPI guard), `linux.py` (`$XDG_SESSION_TYPE` Wayland-first + X11 cascade), and `app_index.py` (`rapidfuzz` installed-app resolver). |
| `packages/audio_engine/` | `opendive_audio` | Local CPU full-duplex perception (`<= 750 MiB` RSS; `~597 MiB` steady): `duplex_stream.py` (`sounddevice` + Bluetooth HFP guard + CoreAudio watchdog), `aec_bridge.py` (split `pywebrtc-audio` AEC3), `clap_detector.py` (DSP + 1D YAMNet FSM), `speech_branch.py`, `smart_turn.py` (pure-NumPy Slaney log-mel + int8 ONNX), `moonshine_stt.py` (`.ort` streaming STT + optional user `.onnx` wake word), and `feedback.py` (resident earcons + lazy zero-GPL Kokoro-82M `int8` ONNX TTS). |
| `packages/router_safety/` | `opendive_router` | `tier0_fastpath.py` + `parametric_fastpath.py` (`< 5 ms` offline matcher), `systemone_client.py` (multi-provider async `/v1/systemone` client with ordered failover), `safety_gate.py` (code-owned confidence+margin gate, blindfold, deterministic Green/Yellow/Red overrides), and `state_machine.py` (7-state Daemon FSM including `HELD`). |
| `packages/mcp_agents/` | `opendive_mcp` | Persistent stdio JSON-RPC 2.0 subprocess supervisor (`supervisor.py`, `start_new_session=True`, stdin-EOF `os.killpg`), hardened `ocu_client.py` (`ocu mcp`), hardened `playwright_client.py` (`@playwright/mcp --no-webmcp`), `ax_pruner.py` (`<= 1,500` tok + `<untrusted_ui_state>` escaping), `planner_llm.py`, `vision_tier3.py`, `qa_steer.py`, and `mouse_guard.py`. |
| `packages/daemon/` | `opendive_daemon` | `cli.py` (`opendive exec`, `run`, `doctor`, `calibrate-clap`, `calibrate-router`), `headless.py` & `runner.py` (orchestrator wiring), `ws_server.py` (authenticated `127.0.0.1` WS + `StdinEofWatcher`), `doctor.py` (preflight diagnostics), and `telemetry.py` (JSONL latency/RSS recorder). |
| `apps/overlay-tauri/` | `opendive-overlay` | Two-window Tauri v2 shell (`src-tauri/src/{lib,panel_macos,sidecar,tray}.rs`) + zero-build-drift HTML/CSS/JS frontend (`ui/`) + 8-state standalone `ui/mock_player.html` validated against `schemas/ws_events.schema.json`. |
| `schemas/` | - | Auto-generated `ws_events.schema.json` (never hand-edited; verified in CI by `make check`). |
| `scripts/` | - | `download_models.py` (SHA-256 + ONNX I/O contract verifier), `check_sizes.py`, `check_licenses.py`, and `macos_self_sign.sh`. |

---

## 2. Full-Duplex Local Audio Engine & Split AEC3

OpenDive runs all always-on audio perception locally on CPU with **zero `torch`, zero `transformers`, and zero `scipy`** (removing `scipy` alone saves `~82 MiB` RSS). Every `onnxruntime.InferenceSession` enforces:

```text
intra_op_num_threads = 1
inter_op_num_threads = 1
execution_mode = ORT_SEQUENTIAL
enable_cpu_mem_arena = False   # enables deterministic -159.6 MiB reclamation on Kokoro unload
```

### 2.1 Why Split AEC3 (Branch A vs Branch B)?

WebRTC Noise Suppression (NS) treats sharp percussive hand claps as transient noise (`-7.8` to `-20.1 dB` attenuation), and AGC2 clips loud post-silence claps. OpenDive therefore **splits processing strictly after Stage-1 AEC3 + HPF**:

```mermaid
flowchart LR
    SD["sounddevice 16 kHz mono int16 (blocksize=160 / 10 ms, indata[:, 0])"] --> S1["Stage 1 Pre-Fork: pywebrtc-audio AEC3 + HPF ONLY (NS=False, AGC=False, stream_delay_ms=75)"]
    S1 -->|"Branch A (Percussive)"| A1["Inline 20 ms Pure-NumPy DSP (+12 dB SNR, +5 dB Rising-Edge Guard, Decay < 150 ms)"]
    A1 --> A2["16,000-Sample Ring -> 15,600-Sample 1D YAMNet ONNX (2-Phase 0/-10 ms Recovery)"]
    A2 --> A3["Double-Clap FSM (150-450 ms Pair Gap + 220 ms Quiet Window + 600 ms Cooldown)"]

    S1 -->|"Branch B (Speech)"| B1["WebRTC NS (level=1) + AGC2 (AEC=False, HPF=False)"]
    B1 --> B2["Activation Gate (Voice Hotkey / Double-Clap / Optional User .onnx Wake Word)"]
    B2 --> B3["FrameRechunker (160 -> 512) + 64-Sample Rolling Context -> Silero VAD v6.3 [1, 576]"]
    B3 --> B4["Smart Turn v3.2 int8 ONNX (Right-Aligned 8.0 s [1, 80, 800], Pre-Sigmoided Logits)"]
    B4 --> B5["Moonshine Streaming .ort (SMALL_STREAMING, keyterm_boost=2.0, set_keyterms)"]
```

### 2.2 Stage-by-Stage Signal Invariants

1. **Full-Duplex Stream & CoreAudio Watchdog (`duplex_stream.py`):**
   - Opens `sounddevice.Stream(samplerate=16000, channels=1, dtype="int16", blocksize=160)`.
   - **Bluetooth HFP Guard:** On macOS, rejects `'blue'` / `'blea'` CoreAudio transports and headset name tokens, pinning the built-in (`'bltn'`) or wired USB microphone so stereo A2DP headphones never drop into mono HFP mode.
   - **Zero-Buffer & Sample-Rate Watchdog:** Detects stalled callbacks (`zero_buffer_watchdog_s = 2.0`) and CoreAudio `kAudioDevicePropertyNominalSampleRate` (`'nsrt'`) / `kAudioHardwarePropertyDefaultInputDevice` (`'dIn '`) changes. CoreAudio C listeners **only** set a `threading.Event`; PortAudio teardown/reopen always runs on a Python worker thread.
2. **Stage 1 Pre-Fork AEC3 (`aec_bridge.py`):**
   - Runs `pywebrtc_audio.AudioProcessor(sample_rate=16000, num_channels=1, echo_cancellation=True, high_pass_filter=True, noise_suppression=False, auto_gain_control=False, stream_delay_ms=75)` on 1-D `(160,)` arrays (`indata[:, 0]`).
   - Uses empirical `stream_delay_ms = 75` (never PortAudio's raw `st.latency` sum of `206–270 ms`). Supports `aec_mode = "webrtc" | "chime_mute" | "off"` (auto-recommending `chime_mute` for split USB-mic + Bluetooth-speaker clocks).
3. **Branch A - Three-Stage Double-Clap Detector (`clap_detector.py`):**
   - **Stage 1 (Inline Pure-NumPy DSP, `< 0.002 ms`):** 20 ms rolling RMS exceeding adaptive ambient floor by `dsp_db_threshold` (`+12 dB`) **and** a `+5 dB` rising-edge guard over prior 30 ms RMS (prevents room reverb tails from falsely aborting `QUIET_CONFIRM`), fast decay `< 150 ms`, and high-frequency energy ratio `>= 0.08`. Adaptive local-floor SNR ensures double-talk claps survive AEC3 attenuation during TTS playback.
   - **Stage 2 (Pinned 1D `[15600]` YAMNet ONNX, `3.41 ms` p50, `+37.3 MiB` RSS):** Waits `80 ms` post-peak, slices `15,600` samples from a `16,000`-sample circular ring buffer, applies bounded double-talk peak AGC (`peak < 0.25 -> 0.45`, max `10×`), and invokes `sess.run(["scores"], ...)` by name (`outputs[2]` is `scores [1, 521]`). Includes **2-phase (`0 ms` / `-10 ms`) stride-2 recovery** on Clap #2 fallback.
   - **Asymmetric Contrastive Veto & Stage-3 FSM:** Clap #1 checks Stage-1 DSP + Silero VAD `<= 0.50` + steady non-clap veto (`Speech/Applause/Typing <= 0.35`); Clap #2 enforces `max(idx 56, 58) >= 0.35` and `contrastive_margin >= 0.15` while explicitly **excluding AudioSet class `461` (`Slap, smack`)** from the competing veto list. Two verified claps `150–450 ms` apart followed by `220 ms` quiet confirmation (`~305 ms` p50 end-to-end, `< 350 ms` ceiling) emit `ClapEvent` and enter `600 ms` cooldown.
4. **Branch B - Speech, Turn-Taking & Streaming STT (`speech_branch.py`, `smart_turn.py`, `moonshine_stt.py`):**
   - Applies WebRTC NS (`ns_level=1`) + AGC2 strictly inside Branch B.
   - Never routes ambient speech when `IDLE`; gated on the OS voice hotkey (`Option+Space` macOS / `Win+Alt+Space` Windows / `Ctrl+Space` Linux), double-clap, or an optional user-trained `.onnx` wake-word model (`OptionalWakeWordDetector`).
   - `FrameRechunker(160 -> 512)` prepends a 64-sample rolling context to form `[1, 576]` chunks for `silero_vad.onnx` v6.3 (MIT).
   - `smart-turn-v3.2-cpu.onnx` (BSD-2-Clause, `8.3 MiB` int8) runs over a pure-NumPy 80-bin Slaney Whisper log-mel spectrogram of **128,000 samples (8.0 s) strictly right-aligned (left-padded with zeros)** producing `[1, 80, 800]`. Output `logits` are **already sigmoid-activated (`[0, 1]`)**.
   - `moonshine-voice` loads `.ort` flatbuffer models ONLY (`ModelArch.SMALL_STREAMING` default at `~553 MiB` steady RSS, or `TINY_STREAMING` at `~260 MiB` steady RSS; `.onnx` files under `moonshine/` are rejected by `download_models.py` and `doctor`). Dynamic `set_keyterms(apps + macros)` with `keyterm_boost = 2.0` boosts app and macro recognition without distorting normal speech.
5. **Audio Feedback (`feedback.py`):**
   - Resident pure-NumPy earcons (`arm`, `confirm`, `unclear`, `abort`, `blindfold`, `-18 dBFS`, `< 1 MiB` RAM).
   - Lazy-loaded Apache-2.0 `kokoro-v1.0.int8.onnx` (`88.1 MiB`) + `voices-v1.0.bin` (`26.9 MiB`) run directly through `onnxruntime` (3 inputs: `tokens`, `style`, `speed`) with a zero-GPL pure-Python IPA digraph mapper, unloading after `kokoro_unload_idle_s = 60` s idle.

---

## 3. Daemon State Machine & 4-Tier Execution Cascade

### 3.1 Finite State Machine (`packages/router_safety/state_machine.py`)

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ARMED: Voice Hotkey / Double-Clap / Optional WakeWord / Cmd+D
    IDLE --> DICTATING: Dictation Hotkey or "dictate ..."
    ARMED --> IDLE: 8s Silence Timeout / Esc / Cancel
    ARMED --> ROUTING: Smart Turn v3 End-of-Utterance or Typed Enter
    ROUTING --> IDLE: Low Confidence / OOS / Blindfold Block
    ROUTING --> EXECUTING: Green Action Approved
    ROUTING --> AWAITING_CONFIRM: Yellow (2s Veto Timer) or Red (Hard Pause)
    AWAITING_CONFIRM --> EXECUTING: Yellow Timer Expires or Red Explicit Approve
    AWAITING_CONFIRM --> HELD: Physical Mouse Takeover
    AWAITING_CONFIRM --> IDLE: Veto / Cancel / Esc / Timeout
    EXECUTING --> HELD: Physical Mouse Takeover (>40px)
    EXECUTING --> IDLE: Completed or Aborted (2xEsc, Hotkey, Double-Clap, Corner Fling)
    EXECUTING --> ROUTING: Mid-Task Spoken Steer (Cancels Step, Preserves Context)
    HELD --> EXECUTING: Explicit User Resume
    HELD --> AWAITING_CONFIRM: Explicit Resume to Pending Gate
    HELD --> IDLE: Cancel Hold
    DICTATING --> IDLE: Dictation Stop Phrase / Esc / Silence Timeout
```

### 3.2 Lazy Four-Tier Escalation Cascade

1. **Tier 0 (`tier0_fastpath.py`, `< 5 ms`, offline):**
   - Exact media (`pause`, `play`, `next track`, ...), volume (`mute`, `unmute`, `volume up/down`), cancel (`stop`, `cancel`, `abort`), `^dictate <text>$`, user `macros.toml`, and `^(open|launch|switch to|focus) <app>$` matched against `AppIndex` with `rapidfuzz >= 88`.
   - Any conjunction (`and`, `then`, `after`, `before`), UI pronoun/verb (`this`, `that`, `click`, `reply`, `delete`, `send`, `submit`), or question prefix escalates immediately so compound commands never misfire.
2. **Tier 1.5 (`parametric_fastpath.py`, `< 5 ms`, offline):**
   - Built-in `search (google|youtube|github|x|twitter|reddit|docs) for <query>`, `set volume to <N>%`, and user `open_url_template` macros with `{query}` URL-encoded via `quote_plus` (longest trigger prefix wins; `http`/`https` schemes only).
3. **Tier 1 (`systemone_client.py` + `os_adapters/`, `400–800 ms`):**
   - Batched `/v1/systemone` request sending deterministic `ContextProbe` + 5 questions (`is_directed_command`, `intent` with `<= 20` choices + `"other_or_unclear"`, `has_arguments`, `needs_tier2_agent`, `risk_level`).
   - Always uses `"criteria"` (never `"options"`/`"levels"`), unwraps Cloudflare's `{"success": true, "result": {...}}` envelope, normalizes `score.probabilities` from both `dict[str, float]` and `list[float]`, and derives `top1_prob` and `margin` directly in the parser.
   - Ordered provider failover (`cloudflare`, `typesafe`, `openrouter`, `local_llama`) with per-provider timeouts (`2.0 s` cloud / `3.5 s` local) and per-model calibrated thresholds (`router.model_thresholds`).
4. **Tier 2 (`packages/mcp_agents/`, `1.5–3.0 s/step`):**
   - Persistent supervised `ocu mcp` (native macOS AX / Windows UIA / Linux AT-SPI2) and `@playwright/mcp@0.0.87 --no-webmcp` (`managed` default, `extension` for Chrome/Edge, or `cdp` reading Chromium 136+ `DevToolsActivePort`).
   - `ax_pruner.py` prioritizes headers (`3`) → interactive/ref/bounds/focused nodes (`2`) → landmark context (`1`) → labeled non-decorative nodes (`0`), dropping decorative bloat to strictly stay `<= 1,500` tokens and `<= 250` nodes (respecting Groq's 8,000 TPM limit) before wrapping in `<untrusted_ui_state>...</untrusted_ui_state>`.
   - `planner_llm.py` emits a strict Pydantic `PlannerStep` (`click`, `type`, `press`, `scroll`, `navigate`, `vision_fallback`, `done`, `ask_user`) across the configured failover chain (local `llama-server` / Groq / OpenRouter `:free` / paid no-training Gemini or DeepSeek).
5. **Tier 3A & Tier 3B (`vision_tier3.py`, `2.0–4.0 s/step`, on-demand only):**
   - Triggered ONLY when Tier 2 reports no actionable AX/DOM target (`vision_fallback`).
   - **Tier 3A:** RAM-only active-window capture → square `1024×1024` letterbox grounding → local `Qwen3-VL-2B` (8 GB) / `Qwen3-VL-4B` (16+ GB) or no-training cloud VLM.
   - **Tier 3B (2-Strike Frontier Burst):** If Tier 3A stalls `frontier_burst_strikes` (default `2`) times consecutively **and** `frontier_burst_monthly_cap_usd > 0.0` (defaults to `$0.00/mo` disabled), `FrontierBurstBudget` authorizes a frontier VLM call with a 3-screenshot sliding window and persists monthly spend in a local JSON ledger.

---

## 4. Square `1024×1024` Letterbox Visual Grounding

`vision_tier3.py` defeats `llama.cpp` / VLM non-square aspect-ratio coordinate drift and HiDPI/Retina scaling errors via an exact invertible affine transform (`LetterboxTransform`):

1. **RAM-Only Screen Capture (`capture_active_window_ram`):**
   - **macOS (`darwin`):** Strictly ScreenCaptureKit-first (`ocu` native capture callback or `fastgrab`). `mss` is **never** imported or called on macOS.
   - **Windows & Linux X11:** `ocu` capture callback or `mss` (PipeWire portal on Wayland).
   - Screenshots remain strictly in volatile RAM (`PIL.Image` / `io.BytesIO` PNG bytes) unless `safety.save_debug_artifacts = true`.
2. **Forward Letterbox (`letterbox_pad_image`):**
   - Computes uniform scale `s = min(canvas_size / orig_w, canvas_size / orig_h)` (`canvas_size = 1024`), LANCZOS-resizes the active-window crop to `(new_w, new_h)`, and pastes it centered onto a black `1024×1024` RGB canvas with integer offsets `(pad_x, pad_y)`.
3. **Inverse Un-Mapping (`unmap_normalized_point`):**
   - Given VLM `[0, 1000]` normalized coordinates `(nx, ny)`:
     ```text
     canvas_x  = (clamp(nx, 0, 1000) / 1000.0) * canvas_size
     crop_x    = clamp((canvas_x - pad_x) / scale, 0, orig_w)
     logical_x = window_origin_x + (crop_x / display_scale)
     ```
     (and identically for `y`). This maps Retina `2×` captures back to exact logical OS points (`<= 2 px` round-trip accuracy).
4. **2×2 Zoom Refinement (`crop_zoom_quadrant`):**
   - When `vision.zoom_crop_enabled = true` and a target is smaller than `32 px`, crops a `50% × 50%` quadrant centered on the initial prediction, updates `sub_bounds` in logical OS space, and re-letterboxes onto `1024×1024` so the second-pass `[0, 1000]` prediction un-maps straight to global OS coordinates.

---

## 5. Two-Window Tauri v2 Shell & `tauri-nspanel` v2.1

`apps/overlay-tauri/` separates visual highlights from interactive controls across two independent transparent borderless windows:

- **`overlay-canvas` (`OverlayCanvasPanel`):** Sized to the full active monitor, click-through (`set_ignore_cursor_events(true)` / `set_ignores_mouse_events(true)`) whenever idle, and dynamically enabled only during Spotlight Circle-to-Ask selection (`Ctrl+Shift+D`), immediately restoring click-through on release or `Escape`. Renders SVG target highlight rings, boxes, pulse effects, Co-Work status pill, directional arrows, and step callouts without intercepting normal desktop clicks.
- **`hud-pill` (`HudPillPanel`):** Compact floating glassmorphic HUD (Companion Orb or Precision Rail preset) with `can_become_key_window = true`. Hosts the live audio waveform, streaming transcript, `Cmd+D`/`Ctrl+D` inline command bar (scoped strictly to pill focus / `ARMED`), Q&A answer card, Yellow 2 s countdown veto bar, and Red Approve/Cancel/Revise modal.
- **macOS Fullscreen Spaces (`src-tauri/src/panel_macos.rs`):**
  - Converts both windows into `NonactivatingPanel`s via `tauri-nspanel` v2.1 using `NSWindowStyleMaskNonactivatingPanel` (`1 << 7`), `PanelLevel::Status` (`NSStatusWindowLevel = 25`), `hides_on_deactivate = false`, and `CollectionBehavior::CanJoinAllSpaces | FullScreenAuxiliary | Stationary` (never combining `CanJoinAllSpaces` with `MoveToActiveSpace`).
  - Because `tauri-nspanel` bypasses Tauri's standard `onFocusChanged`, `HudPillPanelEventHandler` hooks AppKit `window_did_resign_key` and `window_did_become_key` directly to emit `hud-resign-key` and `hud-focus-changed` events.
- **Zero-Orphan Sidecar Lifecycle (`src-tauri/src/sidecar.rs`):**
  - Spawns `opendive run --ws --port 0` (override binary via `OPENDIVE_DAEMON_BIN`; optional `OPENDIVE_NO_AUDIO=1`, `OPENDIVE_DRY_RUN=1`, or `OPENDIVE_SKIP_SIDECAR=1`).
  - Reads the single-line `WsHandshake` JSON (`ws_url`, `host`, `port`, `token`, `protocol_version`) from stdout line 1, validates strict `127.0.0.1` loopback and `protocol_version == "1.0"`, and holds `ChildStdin` open in `SidecarState`.
  - On exit or crash, dropping `ChildStdin` closes the pipe immediately; the Python daemon's `StdinEofWatcher` tears down audio and kills all MCP subprocess groups within `< 500 ms`.

---

## 6. Loopback WebSocket Protocol (`v1.0`)

The wire contract is defined once in `packages/shared_protocol/src/opendive_protocol/events.py` and auto-exported to `schemas/ws_events.schema.json` via `make schema`. Both daemon and UI validate frames strictly (`extra="forbid"`).

### 6.1 Transport & Handshake

- **Bind:** `ws://127.0.0.1:<port>/events` (non-loopback hosts raise `ValueError`; `port = 0` selects an ephemeral OS port).
- **Auth:** Per-launch 256-bit random URL-safe bearer token (`secrets.token_urlsafe(32)`), passed via `Authorization: Bearer <token>` or `?token=<token>` and checked in constant time (`hmac.compare_digest`). Unauthorized connections are closed with WebSocket code `4401`.
- **Envelope (`WsEnvelope`):**
  ```json
  {
    "protocol_version": "1.0",
    "seq": 42,
    "timestamp_ms": 1735689600000,
    "event": { "type": "tier0_flash", "command": "mute", "action_summary": "Mute system volume", "latency_ms": 3.4, "risk": "green" }
  }
  ```

### 6.2 Core Event Catalog (Full 33-Event Schema in `schemas/ws_events.schema.json`)

The table below lists the primary control events; see `schemas/ws_events.schema.json` (exported from `packages/shared_protocol/src/opendive_protocol/events*.py`) for the complete 33-event contract including `status_update`, `hold_state`, `plan_card`, `runtime_settings`, `visual_memory_status`, `circle_ask`, `voice_trigger`, `resume_hold`, `revise_plan`, `set_mode`, `skill_decision`, and `browser_state_trigger`.

| Direction | `event.type` | Purpose |
|---|---|---|
| Daemon → Overlay | `state_changed` | FSM transition (`state`, `previous_state`, `reason`, `trigger_source`, `blindfold_active`, `blindfold_reason`). |
| Daemon → Overlay | `audio_level` | Live HUD waveform telemetry (`rms_db`, `peak`, `bands`, `vad_prob`, `is_speech`). |
| Daemon → Overlay | `transcript_update` | Streaming partial or final Moonshine/typed text (`text`, `is_final`, `source`, `latency_ms`). |
| Daemon → Overlay | `tier0_flash` | Instant offline badge for Tier-0 commands (`command`, `action_summary`, `latency_ms`, `risk`). |
| Daemon → Overlay | `overlay_highlight` | Draws SVG ring/box/pulse + optional directional arrow on `overlay-canvas` (`target_id`, `bounds`, `label`, `arrow_from`, `step_index`, `total_steps`, `style`, `ttl_ms`). |
| Daemon → Overlay | `overlay_clear` | Clears one highlight (`target_id`) or all highlights (`null`). |
| Daemon → Overlay | `confirm_request` | Shows Yellow countdown veto bar (`countdown_ms`) or Red explicit modal (`action_id`, `risk`, `title`, `summary`, `details`, `target_bounds`). |
| Daemon → Overlay | `qa_answer` | Renders screen-aware or general answer card (`query`, `answer`, `source`, `speaking_tts`, `citations`). |
| Daemon → Overlay | `blindfold_status` | Toggles lock indicator when a sensitive app/window/URL blocks inspection. |
| Daemon → Overlay | `action_result` | Terminal result (`action_id`, `status`, `message`, `tier`, `latency_ms`). |
| Overlay → Daemon | `typed_command` | Submits inline `hud-pill` or CLI text into the shared routing pipeline. |
| Overlay → Daemon | `confirm_decision` | Reports `approve`, `veto`, or `cancel` for a pending `action_id`. |
| Overlay → Daemon | `abort_request` | Immediate kill-switch cancellation (`user_click`, `hotkey`, `double_esc`, `mouse_override`, `double_clap`). |
| Overlay → Daemon | `hud_focus_changed` | Reports `hud-pill` key focus transitions from AppKit's native `NSPanel` delegate. |

To develop or review overlay UI states without running Python or Rust, open `apps/overlay-tauri/ui/mock_player.html` in a browser to replay all 8 schema-verified scenarios directly.
