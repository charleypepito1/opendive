# OpenDive - Complete Engineering Specification (v1.2 Post-Spike Lock)

**Status:** Research & Design Lock v1.2 (Gate S Passed - all S1–S5 empirical spike findings baked in)  
**Target Repository:** `~/opendive` (standalone open-source monorepo)  
**License:** Apache-2.0 (strict permissive core dependencies: MIT / BSD / Apache-2.0 only)  
**Target Platforms:** macOS (14–26+) and Windows (10/11) first-class; Linux (Wayland-first + X11 fallback) cleanly supported  
**Primary Dev Host Audited:** Apple M1, 8 GB unified RAM, macOS 26.4.1

---

## 1. Product Vision & Skydive Capability Matrix

OpenDive is an event-driven, near-zero-cost ($0–$6/mo) open-source desktop voice, gesture, and text computer-use agent inspired by OpenAI Skydive. Instead of streaming continuous desktop video + raw audio to cloud GPUs ($4.62–$42.74/hr), OpenDive runs always-on perception locally on CPU and escalates lazily across four execution tiers (Tier 0 → Tier 1/1.5 → Tier 2 → Tier 3).

| Skydive Capability | OpenDive Design | Target Latency | Reality / Limits |
|---|---|---|---|
| **App/URL launch, window focus, media, clipboard** | Tier 0 offline fast-path + Tier 1 OS adapters | **<250 ms** (Tier 0) / **400–700 ms** (System-1) | Faster than Skydive, works 100% offline |
| **Parametric quick actions** (*"search YouTube for X"*) | Tier 0 / Tier 1.5 regex + `rapidfuzz` app/macro resolver | **<250 ms** (offline) / **<800 ms** (System-1) | Deterministic, zero LLM spend |
| **Double-clap gesture** (arm / media / abort) | DSP impulse filter → `15,600`-sample rolling buffer → YAMNet ONNX → Double-Clap FSM | **<350 ms** | Calibrated per room/mic via `opendive calibrate-clap` |
| **Multi-step browser automation** | Persistent `@playwright/mcp` (`extension` / `cdp` / `managed`) + pruned YAML AX tree | **1.5–3.0 s/step** | Works on Brave, Chrome, Edge, Arc + managed Chromium fallback |
| **Native desktop app control** | Persistent `open-computer-use` (`ocu mcp`) over macOS AX / Windows UIA / Linux AT-SPI2 | **1.5–3.0 s/step** | Deterministic refs; no screenshots unless Tier 3 triggers |
| **Visual grounding on unlabelled/canvas UI** | Tier 3A: ScreenCaptureKit (macOS) / `mss` (Win/X11) active-window square-letterboxed crop + 2×2 zoom → local `Qwen3-VL-2B` (8 GB) / `Qwen3-VL-4B` (16+ GB) or no-training cloud VLM; plus optional budget-capped Tier 3B 2-Strike Frontier Burst | **2.0–4.0 s/step** | Invoked only when Tier 2 finds no AX/DOM element; Tier 3B defaults to `$0.00/mo` cap |
| **Voice ↔ Typing toggle** (`Cmd+D` / `Ctrl+D`) | Interactive `hud-pill` text input shares exact same routing & execution pipeline as voice | **<100 ms** | Essential for quiet rooms, offices, and exact strings/URLs |
| **Voice dictation** (*"dictate ..."* or hotkey) | Moonshine streaming STT directly into focused text field (via clipboard/input injection) | **<300 ms/phrase** | Local CPU, zero cloud audio |
| **Screen-aware Q&A overlay** (*"what's on my screen?"*) | Reads active AX/DOM first (falls back to single window crop) → floating answer card + optional Kokoro TTS | **1.0–2.5 s** | No slow full-voice readout required |
| **Visual overlay (target highlights, status pill)** | Two-window Tauri v2 shell: always-click-through `overlay-canvas` + compact interactive `hud-pill` | **<16 ms frame** | HiDPI/Retina-aware; coordinates with `ocu` cursor |
| **Barge-in, mid-task steering & kill switches** | Physical mouse delta (>40 px), Double-Escape, Global Hotkey (`Ctrl+Space`), Double-Clap, or spoken interrupt | **<150 ms abort** | Code-owned task cancellation; supports *"stop, click the second one"* steering |
| **Real-time continuous video tasks** (live games, mid-stroke drawing) | **Explicit Non-Goal** | - | Deliberately traded away to eliminate continuous cloud video cost |

---

## 2. System Architecture

### 2.1 End-to-End Dataflow

```mermaid
flowchart TD
    MIC["Mic + Speaker Full-Duplex (sounddevice 16kHz mono 10ms, pinned built-in/wired mic + 2s zero-buffer watchdog)"] --> AEC["AEC3 + HP Filter ONLY (pywebrtc-audio EchoCanceller - NO NS/AGC before fork!)"]
    AEC --> CLAP_DSP["Branch A: 20ms DSP Impulse Filter"]
    CLAP_DSP -->|"peak +12dB, decay <150ms"| YAMNET["15,600-sample Pre-Trigger Ring -> YAMNet ONNX [15600] (classes 56/57/58)"]
    YAMNET --> CLAP_FSM["Double-Clap FSM (150-450ms pair + 250ms quiet)"]
    CLAP_FSM -->|"Arm / Abort / Media"| STATE["Daemon State Machine (IDLE / ARMED / EXECUTING / AWAITING_CONFIRM / DICTATING)"]

    AEC --> SPEECH_NS["Branch B: WebRTC NS + AGC2 + Activation Gate (Ctrl+Space / Double-Clap / Optional WakeWord)"]
    SPEECH_NS --> RECHUNK["FrameRechunker (160 -> 512 samples) -> Silero VAD"]
    RECHUNK --> TURN["Standalone Smart Turn v3.2 int8 ONNX (8.5MB, right-aligned/left-padded 8s [1,80,800])"]
    TURN --> STT["moonshine-voice Transcriber (.ort + dynamic set_keyterms(apps + macros))"]

    TYPED["Typed Command (Cmd+D / Ctrl+D in focused hud-pill or CLI)"] --> T0
    STT --> T0["Tier 0: Local Exact/Macro Fast-Path (<5ms offline, rapidfuzz + macros.toml)"]

    T0 -->|"High-confidence exact match"| SAFETY
    T0 -->|"Natural / ambiguous / multi-step"| PROBE["Deterministic Context Probe (OS, active app/window, app index, recent actions)"]
    PROBE --> SYS1["System-1 Router (/v1/systemone: Clef-flash / Clef-omni / Jev / local Kev-4B)"]
    SYS1 --> SAFETY["Deterministic Code-Owned Safety Gate (Confidence+Margin, Sensitive-App Blindfold, Green/Yellow/Red)"]

    SAFETY -->|"Green / Approved"| EXEC_SPLIT{"Execution Tier"}
    EXEC_SPLIT -->|"Tier 1 / 1.5"| OS_ADAPT["Native OS Adapters (macOS / Windows / Linux) + Parametric Fast-Path"]
    EXEC_SPLIT -->|"Tier 2"| MCP_AGENT["Planner LLM + Supervised MCP (ocu mcp + @playwright/mcp)"]
    MCP_AGENT -->|"No AX/DOM target"| VISION["Tier 3A: ScreenCaptureKit/mss Square-Letterbox Crop (1024x1024) -> VLM Grounding"]
    VISION -->|"2-Strike Stall (if budget > $0)"| BURST["Tier 3B: Optional Budget-Capped Frontier Burst (gpt-6.1-terra / claude-haiku-5-5)"]
    EXEC_SPLIT -->|"Q&A / Dictation"| QA_DICT["Overlay Answer Card (+ lazy-loaded Kokoro-82M TTS) / Direct Text Injection"]

    STATE <-->|"Authenticated ws://127.0.0.1:<port>/events + stdin-EOF watchdog"| TAURI["Tauri v2 Shell (tauri-nspanel overlay-canvas + hud-pill + Tray + Ctrl+Space)"]
```

### 2.2 Daemon State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ARMED: Hotkey / Double-Clap / WakeWord / Cmd+D
    IDLE --> DICTATING: Dictation Hotkey
    ARMED --> IDLE: 8s silence timeout / Esc
    ARMED --> ROUTING: Smart Turn v3 end-of-utterance or Enter
    ROUTING --> IDLE: Low confidence / OOS (soft chime)
    ROUTING --> EXECUTING: Green action
    ROUTING --> AWAITING_CONFIRM: Yellow (2s veto timer) or Red (hard pause)
    AWAITING_CONFIRM --> EXECUTING: Yellow timer expires OR Red explicit Confirm
    AWAITING_CONFIRM --> IDLE: Veto / Cancel / Mouse override / Esc / Timeout
    EXECUTING --> IDLE: Action completed / Aborted (mouse >40px, 2xEsc, Hotkey, Double-Clap)
    EXECUTING --> ROUTING: Mid-task spoken steer (cancels current step, preserves task context)
    DICTATING --> IDLE: Dictation hotkey / Esc / Silence timeout
```

---

## 3. Verified Technical Contracts (Frozen Interfaces)

### 3.1 Full-Duplex Local Audio Engine (`packages/audio_engine/`)
*Supersedes Plan 1/2's Pipecat + PyAudio design with a leaner, higher-precision native engine hardened for macOS 26 & Windows.*

- **Audio I/O & macOS 26 CoreAudio Stability (`duplex_stream.py`):**
  - Single `sounddevice.Stream(samplerate=16000, channels=1, dtype="int16", blocksize=160)` (10 ms frames). `sounddevice 0.5.6` bundles PortAudio wheels for macOS ARM64 and Windows x64 - zero system `portaudio` install friction.
  - **Bluetooth HFP Protection (macOS):** Never blindly follow macOS default input onto a Bluetooth headset mic (which drops stereo A2DP headphones into phone-call HFP quality). Query CoreAudio `kAudioDevicePropertyTransportType` (`'tran'`) to reject `'blue'` / `'blea'` directly alongside headset name tokens, pinning the built-in (`'bltn'`) or wired USB mic.
  - **macOS 26 Zero-Buffer / Rate-Change Watchdog:** Monitor incoming frames with a **2-second zero-buffer / stalled-callback watchdog** (`2.34 s` verified recovery) plus CoreAudio `AudioObjectAddPropertyListener` for `kAudioDevicePropertyNominalSampleRate` (`'nsrt'`) and `kAudioHardwarePropertyDefaultInputDevice`. **Thread-safety invariant:** the CoreAudio C listener MUST only set a `threading.Event` and NEVER close/reopen PortAudio on the CoreAudio dispatch thread.
- **Split Echo Cancellation & Noise Suppression (`aec_bridge.py`):**
  - **CRITICAL:** Never run WebRTC Noise Suppression (NS) or AGC2 before the Branch A / Branch B fork - NS kills percussive hand claps (`-7.8` to `-20.1 dB`) and AGC2 clips loud post-silence claps!
  - **Before the fork (Stage 1):** Use `pywebrtc-audio==0.2.0` **`AudioProcessor(sample_rate=16000, num_channels=1, echo_cancellation=True, high_pass_filter=True, noise_suppression=False, auto_gain_control=False, stream_delay_ms=75)`** (verified `25.52 dB` live ERLE / `32.01 dB` synthetic). **1-D array invariant:** `pywebrtc_audio` strictly requires 1-D `(160,)` arrays - always slice `indata[:, 0]` from `sounddevice`'s `(160, 1)` buffer. Do **not** calibrate `stream_delay_ms` from PortAudio's raw `st.latency` sum (`206–270 ms`); empirical M1 acoustic delay is `~73 ms`.
  - **Branch A (`clap_detector.py`):** Receives the AEC+HPF-only signal directly. Note S1 empirical double-talk finding: during active TTS playback, AEC3 attenuates claps `-27.5` to `-30.6 dB` while leaving `+17..22 dB` SNR above the local post-AEC3 noise floor, so Stage 1 MUST use adaptive local-floor SNR (not a fixed amplitude floor).
  - **Branch B (`speech_branch.py`):** Applies `AudioProcessor(echo_cancellation=False, high_pass_filter=False, noise_suppression=True, auto_gain_control=True, ns_level=1)` ONLY inside the speech branch.
  - Config supports `aec_mode = "webrtc" | "chime_mute" | "off"` (auto-detecting residual echo to recommend `chime_mute` on split USB-mic + Bluetooth-speaker clocks).
- **Threading, Pure-NumPy & RSS Budget (`<= 750 MiB` - Verified `~597 MiB` steady):**
  - **Zero `scipy` in the production audio daemon:** Spike S1 measured `scipy` adds `~82 MB` RSS (`44.16 MB` clean vs `126.25 MB`). All DSP, log-mel, and audio math in the daemon MUST be pure `numpy` + `pywebrtc_audio` + `onnxruntime`.
  - The PortAudio `int16` C callback uses a pre-allocated ring buffer + inline `< 0.002 ms` Stage-1 DSP (verified `max 0.051 ms` callback, `0` xruns across `6,039` callbacks, `~0.55–1.0%` live idle CPU); heavy ONNX sessions run on a bounded `ThreadPoolExecutor(max_workers=2)`.
  - **Mandatory ORT SessionOptions:** `intra_op_num_threads=1`, `inter_op_num_threads=1`, `execution_mode=ORT_SEQUENTIAL`, and **`enable_cpu_mem_arena=False`** (required to reclaim `-159.6 MiB` on Kokoro unload; `arena=True` reclaimed `0 MiB` in Spike S3).
  - **Lazy-Loaded Zero-GPL Kokoro-82M TTS:** Earcon chimes stay resident in RAM (`< 1 MB`). **CRITICAL S3 LICENSE CATCH:** Do **NOT** depend on PyPI `kokoro-onnx` (it unconditionally imports GPLv3+ `phonemizer` + GPL-3.0 `espeakng-loader`). Load Apache-2.0 **`kokoro-v1.0.int8.onnx`** (`88.08 MiB`, NEVER `310 MiB` fp32!) + `voices-v1.0.bin` (`26.91 MiB`) directly via `onnxruntime` (3 inputs: `tokens`, `style`, `speed`) paired with a permissive G2P (or OS native TTS fallback), unloading after 60 s idle (optionally in a short-lived worker subprocess for 100% deterministic macOS `libmalloc` reclamation).
- **Clap Detection (`clap_detector.py` - Verified `10/10` TP, `0` FP, `305 ms` p50):**
  - **Stage 1 (DSP Pre-Filter, `< 0.002 ms` inline pure NumPy):** 20 ms rolling RMS exceeding adaptive ambient floor by `dsp_db_threshold` (`+12 dB`) **AND a `+5 dB` rising-edge guard over 30 ms prior RMS** (prevents quiet-room reverb tails from falsely aborting `QUIET_CONFIRM`), fast decay `< 150 ms`, and high-frequency ratio check.
  - **Stage 2 (Pinned 1D `[15600]` YAMNet ONNX, `3.41 ms` p50, `+37.28 MiB` RSS):** Continuous `16,000`-sample (`1.0 s`) circular `float32` ring buffer. On DSP peak at `t`, wait `80 ms`, slice `15,600` samples (`[t - 895ms : t + 80ms]`), apply mild double-talk peak AGC (`peak < 0.25 -> 0.45`, capped `10×` / `+20 dB`), and run pinned Apache-2.0 `bragigmbh/yamnet-onnx` (`yamnet_wave15600.onnx`, `sha256=eeb6971b...`, asserted 1D `[15600]` input). **Always query `sess.run(["scores"], ...)` by name** (`outputs[2]` is `scores [1, 521]`; `outputs[0]` is `embeddings`). Include **2-phase (`0 ms` / `-10 ms`) stride-2 recovery** inside the `16,000`-sample ring buffer on Clap #2 fallback (`8/10 -> 10/10` TP, `6.84 ms` max).
  - **Asymmetric Contrastive Veto:** Gate Clap #1 on Stage-1 DSP + Silero VAD `<= 0.50` + steady non-clap veto (`Speech/Typing/Applause <= 0.35`); enforce strict `max(idx 56, 58) >= 0.35` + `contrastive_margin >= 0.15` on Clap #2 (when both claps sit inside `[t2 - 895ms : t2 + 80ms]`). **Exclude co-activating `461` (`Slap, smack`)** from the competing veto list!
  - **Stage 3 (Double-Clap FSM):** Two verified claps separated by `150–450 ms`, followed by **`220 ms` quiet confirmation** (`308.5 ms` max end-to-end latency = `+41.5 ms` safety margin under `< 350 ms`; rejects triple-claps & applause with `0` FP), then `600 ms` cooldown.
  - **Stage 4 (Optional Cloud Verifier):** Borderline scores (`0.35–0.60`) may optionally query Cloudflare `clef-omni` with the 1 s WAV clip when enabled.
- **Speech Branch (`speech_branch.py` - Verified `553.2 MiB` steady RSS, zero `torch`/`transformers`):**
  - Activation-gated (NEVER routes raw ambient speech directly to actions).
  - **`FrameRechunker(160 → 512)` → `silero_vad.onnx` v6.3 (MIT, `0.095 ms` p50):** Prepend a **64-sample rolling `_context` buffer** to each 512-sample chunk (`input` shape `[1, 576]`, `state [2, 1, 128]`, 0-D scalar `sr = int64(16000)`).
  - **Standalone `Smart Turn v3.2` int8 ONNX (`smart-turn-v3.2-cpu.onnx`, 8.28 MiB BSD-2-Clause, `48.2 ms` p50):** Pure-NumPy 80-bin Slaney Whisper log-mel extractor over **128,000 samples (8.0 s) strictly RIGHT-ALIGNED (left-padded with zeros)** + `zero_mean_unit_var_norm` → `input_features [1, 80, 800]`. **IMPORTANT:** output tensor `logits` is **already sigmoid-activated (`[0, 1]`)** - do NOT apply sigmoid twice!
  - **`moonshine-voice==0.1.6` (MIT streaming `.ort` flatbuffer models ONLY - rejects `.onnx`):** Explicitly pin **`ModelArch.SMALL_STREAMING`** (`135.87 MiB`, `49.7 ms` p50, `553.2 MiB` steady RSS; `ModelArch.TINY_STREAMING` `43.30 MiB` / `259.9 MiB` steady as low-RAM fallback) - **NEVER** call `get_model_for_language("en")` without `wanted_model_arch` (defaults to `MEDIUM_STREAMING`, blowing the cap at `898 MiB`!). Use low-level `Transcriber` + `add_audio(chunk, 16000)` (NEVER `MicTranscriber`) with `options={"keyterm_boost": "2.0"}` (sweet spot; `>= 5.0` distorts words) and dynamic `set_keyterms(apps + macros)` between phrases.
  - **Optional Wake Word:** Supports loading a user-trained `openWakeWord` `.onnx` path from config; NEVER bundles CC BY-NC-SA default wake-word weights.

### 3.2 Tier 0 Offline Fast-Path & Tier 1.5 Parametric Extractor
Runs synchronously in `<5 ms` with zero network calls whenever the daemon is in `ARMED` (or typed input):

- **Strict Unambiguous Patterns Only** (so natural/multi-step requests never misfire):
  - Media/System exact commands: `pause`, `play`, `resume`, `mute`, `unmute`, `volume up`, `volume down`, `next track`, `previous track`, `stop` / `cancel`.
  - Dictation prefix: `^dictate <text>$` (routes directly to dictation injection without System-1 latency).
  - Exact app/bookmark launch: `^(open|launch|switch to|focus) <target>$` matched against scanned installed apps + user `macros.toml` via `rapidfuzz` (`score >= 88` for Tier 0 bypass, and no trailing clauses like `"and send..."`).
  - Parametric search macros: `^search (google|youtube|github|x|twitter|reddit|docs) for <query>$` and user-defined TOML templates (`"open_url_template"`).
- **Fallback:** Anything containing conjunctions (`"and"`, `"then"`), pronouns referencing UI (`"this"`, `"that"`, `"reply"`, `"click"`), questions, or `rapidfuzz < 88` falls straight through to the **System-1 Router**.

### 3.3 Exact `/v1/systemone` Contract (`packages/shared_protocol/systemone.py`)

**Request Rules (Verified against Cloudflare Clef & TypeSafe Jev):**
- ALWAYS use **`"criteria"`** for `choice` (dict) and `score` (ordered list of strings). NEVER `"options"` or `"levels"`.
- Keep every `choice` to **`<= 20` keys** (Cloudflare Clef hard max is 26) and ALWAYS include `"other_or_unclear"`.
- Normalize `noul` per provider: omit `criteria` on Cloudflare Workers AI (where `noul` requires only `instructions`), allow optional `{"true", "false"}` on providers that accept it.

```json
{
  "model": "clef-flash",
  "state": {
    "utterance": "find my unread GitHub notifications and open the newest PR",
    "trigger_source": "voice",
    "os": "darwin",
    "session_type": "aqua",
    "active_app": "Brave Browser",
    "active_window_title": "Pull Requests - GitHub",
    "recent_actions": []
  },
  "questions": {
    "is_directed_command": {
      "type": "noul",
      "instructions": "Is the user giving a direct command, dictation request, or question to the desktop assistant (including commands starting with 'dictate', 'open', 'search', 'delete', 'send', 'copy', or questions) rather than casual third-party conversation or filler?"
    },
    "intent": {
      "type": "choice",
      "instructions": "Select the user's primary desktop action or intent.",
      "criteria": {
        "open_app_or_url": "Launch, open, or switch focus to an installed application or website",
        "web_search": "Search a website or search engine for a specific query",
        "window_or_media": "Control audio volume, mute/unmute, play/pause/skip media, or manage/tile windows",
        "clipboard_action": "Copy, cut, paste, read, transform, or search clipboard contents",
        "dictate_text": "Dictate or type user-spoken text into the currently focused text field",
        "multi_step_task": "Interact with UI elements, create/edit notes or files, delete files, send emails/messages, submit forms/payments, or execute multi-step workflows across apps or browser",
        "question_or_chat": "Answer a question about what is on screen or general knowledge without changing UI",
        "other_or_unclear": "Casual third-party background chatter, non-directed conversation, or unintelligible filler"
      }
    },
    "has_arguments": {
      "type": "noul",
      "instructions": "Does the utterance include a free-form parameter such as a search query, filename, URL, or dictated text?"
    },
    "needs_tier2_agent": {
      "type": "noul",
      "instructions": "Does fulfilling this request require inspecting UI elements, reading page/window contents, or performing clicks/typing inside an app?"
    },
    "risk_level": {
      "type": "score",
      "instructions": "Rate the destructive or external impact of executing this command.",
      "criteria": [
        "Safe read-only, media control, Q&A, or app/URL launch",
        "Modifies local state or types text reversibly inside a local app",
        "Sends external messages/posts, deletes files, runs mutating shell commands, submits forms/payments, or changes OS settings"
      ]
    }
  }
}
```

**Response Normalization (`systemone_client.py` - Verified Live in Spike S4/S4b):**
- Canonical internal model parses `answers[q]`:
  - `noul` → `float` (`0.0–1.0`, normalizing both `{"type": "noul", "noul": float}` and scalar floats)
  - `choice` → `choice: str`, `confidence: float`, `probabilities: dict[str, float]`, `top1_prob: float`, `top2_prob: float`, `margin: float` (**CRITICAL S4 CATCH:** `llama-server` returns chance-adjusted `confidence = (top1 - 1/K)/(1 - 1/K)`, NOT `top1_prob` - ALWAYS gate on parser-derived `top1_prob` and `margin`!)
  - `score` → `score: float` (expected ordinal value `[0, N-1]`), `level_index: int` (`argmax`), `probabilities: list[float]` (**MUST normalize BOTH string-keyed `dict[str, float]` `{"0": ..., "1": ...}` and `list[float]`!**)
- Provider adapters:
  - **Cloudflare Workers AI:** `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/clef-flash` (unwrap top-level `{"success": true, "result": {...}}` envelope; support `@cf/cloudflare/clef-omni` for multimodal/audio).
  - **TypeSafe Direct:** `POST https://api.typesafe.ai/v1/systemone` (`model: "jev-1.14.0"`).
  - **OpenRouter:** `POST https://openrouter.ai/api/v1/decisions` (`model: "typesafe/jev-1.14"`).
  - **Local `llama-server` (`>=b11671`, preferred on 8 GB M1) / Ollama (`>=0.35.1`):** `POST http://127.0.0.1:<port>/v1/systemone` (`ggml-org/Kev-4B-GGUF:Q4_K_M`, `3.03 GB` / `2.83 GiB`, Apache-2.0, launched with **`-np 5 -c 2048 -cram 0`** for `3530 MiB` peak RSS and `~2.25 s` 5-question batch latency on 8 GB M1; `clef-flash` Q8_0 on 16+ GB).
- Per-provider timeout (`3.5 s` local / `2.0 s` cloud) + ordered fallback chain + **per-model calibrated thresholds** stored in `config.toml` (cloud default `(0.75, 0.80, 0.25)`; verified local `Kev-4B-Q4_K_M` calibrated point **`(directed_min=0.50, choice_min=0.45, margin_min=0.15)`** achieving `14/15` intent top-1, `3/3` Red-risk recall, and `5/5` OOS rejection). **Safety invariant:** always evaluate `risk_level` independently of `intent == "other_or_unclear"`.

### 3.4 Safety, Privacy & Prompt-Injection Invariants (`packages/router_safety/`)

1. **Confidence & Margin Gate (Fail Closed):**
   - Accept routed action ONLY if `is_directed_command >= cfg.directed_min` (default `0.75`), `top1_prob >= cfg.choice_min` (default `0.80`), AND `(top1_prob - top2_prob) >= cfg.margin_min` (default `0.25`), AND `choice != "other_or_unclear"`.
   - Otherwise play soft "unclear" chime + show brief pill hint (`"Didn't catch that - try again?"`) and take ZERO action.
2. **Deterministic Three-Tier Risk Gate (Code > Model):**
   - Hard deterministic rules ALWAYS override a low model `risk_level` score (e.g., any MCP action touching Submit/Send/Delete/Pay/Publish buttons, shell execution, or OS settings forces **Red**).
   - **Green:** Execute immediately + 15 ms earcon chime.
   - **Yellow:** Highlight target on `overlay-canvas` + show 2-second countdown veto bar on `hud-pill` (cancel via mouse nudge, Esc, double-clap, or click).
   - **Red:** Hard pause until user explicitly clicks **Approve** on `hud-pill`, presses `Enter` with pill focused, or speaks `"confirm"`.
3. **Sensitive-App Blindfold (Hard Code Block):**
   - Regex blocklist on `active_app`, `active_window_title`, and browser URL: `1Password`, `Bitwarden`, `KeePass`, `Keychain Access`, `Private Browsing` / `Incognito`, banking/brokerage domains, SSH/GPG pinentry, plus user-added patterns.
   - When active: hard-block Tier-2 AX/DOM reads, Tier-3 screenshots, and Q&A screen capture; display lock icon on `hud-pill`.
4. **Prompt Injection Hygiene:**
   - Every AX tree and browser snapshot is wrapped in `<untrusted_ui_state>...</untrusted_ui_state>` with explicit system instructions treating all UI text as inert data, never executable instructions.
   - `@playwright/mcp` ALWAYS launches with `--no-webmcp`.
5. **Zero-Retention & No-Training Default:**
   - Raw microphone PCM and Tier-3 screenshots stay in volatile RAM only; zero disk writes unless `debug.save_artifacts = true`.
   - `allow_unpaid_training_providers = false` by default (blocks unpaid Google AI Studio outside EU/UK/EEA unless user explicitly opts in).
6. **Hardware Kill Switches & Physical Override (`mouse_guard.py`):**
   - **Self-Cancellation Prevention:** Never naively poll cursor delta without distinguishing synthetic vs. physical input!
     - **Windows:** Low-level hook `WH_MOUSE_LL` ignoring events with `LLMHF_INJECTED` (bit 0) set.
     - **macOS:** Inspect `CGEventSourceStateID` (hardware HID state vs. private synthetic state) AND stamp OpenDive's own synthetic `CGEvent`s with a magic `eventSourceUserData` tag so `mouse_guard.py` ignores its own clicks/drags.
   - **Defeating macOS's 0.25 s `CGEventSource` Input-Suppression Bug:** Prefer `ocu` Accessibility primitives (which never trigger a suppression window), and configure any synthetic `CGEventSource` to explicitly permit physical local hardware mouse/keyboard events during both suppression states (and focus target windows via Accessibility / set `kCGMouseEventNumber` before synthetic clicks on macOS 26+).
   - **Safe Hotkey Scoping (Never Break Other Apps):**
     - OS-global hotkey: **`Ctrl+Space` ONLY** (configurable).
     - `Cmd+D` / `Ctrl+D`: scoped strictly to `hud-pill` focus (or while `ARMED`), never hijacking browser Bookmark or IDE Select Next Occurrence.
     - **Double-Escape:** Listen-only passive tap (`macOS CGEventTap` with `kCGEventTapOptionListenOnly` / Windows `WH_KEYBOARD_LL`) active **ONLY while `state == EXECUTING`**, never consuming Escape for other apps. **CRITICAL S5 CATCH:** On macOS 26, `CGEventTapCreate` on combined mouse+keydown returns non-NULL even when Input Monitoring is denied (silently dropping `kCGEventKeyDown`!). `opendive doctor` and `mouse_guard.py` MUST explicitly check `CGPreflightListenEventAccess()` (or probe a `kCGEventKeyDown`-only tap) directly.
   - Any physical human mouse movement `> 40 px`, passive `2×Esc`, `Ctrl+Space`, or Double-Clap cancels the active Tier 2/3 task in `< 150 ms` and flushes pending MCP calls.

### 3.5 Tier 2 & Tier 3 Execution (`packages/mcp_agents/`)

- **Persistent Supervised MCP Subprocesses (`supervisor.py` - Verified in Spike S5):**
  - Keeps `open-computer-use mcp` (`ocu mcp`, `open-computer-use@1.1.7` MIT bundles darwin-arm64 `.app` via npm - no brew needed) and `@playwright/mcp@0.0.87` (Apache-2.0) alive across steps via Python `mcp>=2.3.0` (snake_case Pydantic fields: `server_info`, `input_schema`, `is_error`, `mime_type`), with `start_new_session=True`, exponential-backoff auto-restart, health pings, and **stdin-EOF parent-death `os.killpg` teardown** (verified `16.9 ms` `ocu` / `118.6 ms` Playwright+Chromium, `0` orphans).
  - **`ocu` Mandatory Safety & Hygiene Env:** Explicitly strip **`OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS`**, set **`OPEN_COMPUTER_USE_DISABLE_APP_AGENT_PROXY=1`** (mandatory - prevents detached `ppid=1` `__open-computer-use-app-agent` orphan daemon!), set **`OPEN_COMPUTER_USE_VISUAL_CURSOR=0`** when OpenDive renders its own overlay (or emit `notifications/turn-ended`), and **NEVER** enable `ocu`'s macOS "Locked Use" unlock feature. Prefer `ocu`'s bounded `query` and `get_app_state(..., include_screenshot=False, max_tree_nodes=...)` tools.
  - **Playwright Browser Modes (Config `browser.mode`) & Tool Allowlist:**
    1. `managed` (**Zero-friction default on hosts without Chrome or on Brave:** `--no-webmcp --isolated` + bundled Playwright Chromium; verified live 3-step HN extraction with `11,042 -> 1,408` token pruning).
    2. `extension` (Chrome / Edge ONLY - `--extension --no-webmcp`; note Playwright's `channelSessions.js` hardcodes `chrome*`/`msedge*` and does NOT map Brave).
    3. `cdp` (opt-in Brave/Chrome attach; note Chromium 136+ / Brave 159 returns `HTTP 404` on `/json/version` - read WS endpoint from `DevToolsActivePort` or launch a dedicated `--remote-debugging-port` profile).
    - **Security Hardening:** Explicitly **deny `browser_run_code_unsafe`** in OpenDive's MCP tool allowlist.
- **AX Snapshot Pruning:** Prune `ocu` and Playwright snapshots to `<= 1,500` tokens (keeping interactive roles, labels, bounds, refs, and focused region) before sending to cloud free tiers (respecting Groq's 8,000 TPM limit).
- **Tier-3A On-Demand Visual Grounding (`vision_tier3.py`):**
  - Invoked ONLY when Tier 2 reports no actionable AX/DOM element (e.g., canvas app, legacy Win32/game menu, custom WebGL widget).
  - **Screen Capture Backend (No `mss` on macOS 26!):** On macOS 15–26, use **ScreenCaptureKit** (via `ocu`'s native macOS capture or a lightweight ScreenCaptureKit helper such as `fastgrab`), NOT `mss` (legacy `CGWindowListCreateImage` triggers recurring prompts/breakage). Keep `mss` for Windows and Linux X11, with PipeWire portal on Wayland. All captures stay RAM-only.
  - **Square-Letterbox Padding (Defeating `llama.cpp` Non-Square Drift):** Letterbox-pad every active-window crop onto a **square `1024×1024` canvas** (black padding) before sending to `Qwen3-VL` / `UI-TARS`, parse `[0, 1000]` normalized coordinates, and mathematically un-map padding offsets + Retina scale back to exact logical OS points (verified with a 5-point synthetic target test in Phase 4). Support optional 2×2 zoom crop for `<32 px` icons.
  - Uses Apache-2.0 `Qwen3-VL-2B` (1.9 GB) on 8 GB local hosts, `Qwen3-VL-4B` / `UI-TARS-1.5-7B` on 16+ GB local hosts, or configured no-training cloud VLM.
- **Tier-3B Optional Budget-Capped Frontier Burst (2-Strike Auto-Rescue):**
  - If a Tier-2/3A loop stalls twice on the same step ("2-Strike"), optionally escalate to a frontier computer-use API (`gpt-6.1-terra` or `claude-haiku-5-5`) with a 3-screenshot sliding window.
  - Strictly gated by `frontier_burst.monthly_cap_usd = 0.00` by default (so Profile A stays `$0.00/mo`; power users who plug in a key can set e.g. `$5.00–$10.00/mo` with hard local spend tracking).

### 3.6 Two-Window Tauri v2 Shell (`apps/overlay-tauri/`, Phase 5)
*Upgraded from Plan 1/2's single-window design AND hardened with `tauri-nspanel` for macOS Fullscreen Spaces.*

- **macOS Fullscreen Spaces (`tauri-nspanel` v2.1):** Convert both windows into `NonactivatingPanel`s (`NSWindowStyleMaskNonactivatingPanel`, `CollectionBehavior::CanJoinAllSpaces | CollectionBehavior::FullScreenAuxiliary | Stationary`, `Status` window level - NEVER combine `CanJoinAllSpaces` with `MoveToActiveSpace`). Because `tauri-nspanel` bypasses Tauri's default `onFocusChanged`, bind a native panel delegate listening to `windowResignKeyNotification` to emit clean dismiss events.
- **Window 1 - `overlay-canvas`:** Full active-monitor transparent borderless panel, **`set_ignore_cursor_events(true)` ALWAYS**. Draws animated SVG target rings, arrows, and active-step callouts over screen bounds received from daemon.
- **Window 2 - `hud-pill`:** Compact floating top-center transparent interactive panel. Displays state dot/waveform, live partial Moonshine transcript, `Cmd+D`/`Ctrl+D` inline text input (scoped to pill focus/ARMED, not OS-global), Q&A answer card, Yellow 2 s countdown veto bar, and Red Approve-or-Cancel modal.
- **Process Lifecycle (Zero Orphan Leak):** Tauri launches the Python daemon with an open **stdin pipe**; daemon monitors stdin EOF and tears down audio + kills MCP subprocesses within **`< 500 ms`** if Tauri crashes or is force-quit.
- **Local WebSocket IPC & Zero-Drift Schema Handoff:**
  - Strict loopback bind (`ws://127.0.0.1:<port>/events`) authenticated with a 256-bit random per-launch bearer token.
  - Phase 0 auto-exports **`schemas/ws_events.schema.json`** from `packages/shared_protocol/events.py` plus a self-contained **`mock_player.html`** with 8 scripted scenarios (`IDLE`, `ARMED` waveform, Tier-0 flash, SVG ring + arrow, Yellow 2 s countdown, Red modal, Q&A card, Blindfold block) so the UI worker builds with zero schema drift.

---

## 4. Hardware-Aware Deployment Profiles & Model Residency

`opendive doctor` detects host RAM and enforces residency caps so an 8 GB machine never swap-thrashes:

| Profile | Target RAM | Audio + Tier 0 | System-1 Router | Tier-2 Planner | Tier-3 Vision | Monthly Cost (6k cmds) |
|---|---|---|---|---|---|---|
| **`free_hybrid` (Profile A)** | **8 GB+** (Default on 8 GB M1) | Local CPU (~500 MB) | Cloudflare Workers Free (`clef-flash`, ~5.7k/day) | Groq Free → OpenRouter `:free` ($10 one-time deposit optional) | OpenRouter `:free` VLM or on-demand local `Qwen3-VL-2B` | **$0/mo** |
| **`paid_hybrid` (Profile B)** | **8 GB+** (Best 8 GB daily driver) | Local CPU (~500 MB) | Cloudflare `clef-flash` ($0) or TypeSafe `jev-1.14` ($0.13) | Paid Gemini Flash-Lite or DeepSeek V4.1 Flash (no-training) | Paid Flash-Lite or on-demand local `Qwen3-VL-4B` | **~$4–$6/mo** |
| **`local_8gb` (Profile C-Lite)** | **8 GB** (Air-gapped) | Local CPU (~597 MiB steady, lazy Kokoro `int8`) | On-demand local `Kev-4B` Q4 (`3.03 GB`, `-np 5 -c 2048 -cram 0`, `3530 MiB` RSS) | On-demand local `Qwen3.5-4B` Q4 (3.4 GB, `keep_alive=0`) - strictly 1 LLM resident | On-demand **`Qwen3-VL-2B` (1.9 GB)** (never 4B–7B on 8 GB!) | **$0/mo** |
| **`local_16gb` (Profile C-Full)** | **16–32 GB** (Air-gapped) | Local CPU (~500 MB) | Local `Kev-4B` Q4 or `clef-flash` Q8_0 | Local `Gemma 4 E4B` Q5_K_P (6.3 GB) or `Qwen3.5-9B` via `llama-server` GBNF | On-demand `Qwen3-VL-4B` / `UI-TARS-1.5-7B` | **$0/mo** |

---

## 5. Repository Structure (`~/opendive`) & Quality Gates

```text
opendive/
├── pyproject.toml                  # uv workspace root (Python 3.12+)
├── Makefile                        # make check (ruff, pyright, pytest, license-check, size-check)
├── AGENTS.md                       # Concise contributor/agent map & invariants
├── LICENSE                         # Apache-2.0
├── config.example.toml             # Full documented config + profiles A/B/C
├── macros.example.toml             # User-extensible Tier 0/1.5 shortcuts
├── docs/
│   ├── ARCHITECTURE.md
│   ├── SECURITY.md                 # Threat model, TCC/UIPI/Wayland, prompt injection, privacy
│   └── CALIBRATION.md              # Room/mic clap + router threshold calibration guide
├── packages/
│   ├── shared_protocol/            # Frozen Pydantic v2 models (events, systemone, actions, config)
│   ├── os_adapters/                # macos.py, windows.py, linux.py + app_index.py (rapidfuzz)
│   ├── audio_engine/               # sounddevice duplex, aec_bridge, clap_detector, smart_turn, moonshine, feedback
│   ├── router_safety/              # tier0_fastpath, systemone_client, safety_gate, state_machine
│   ├── mcp_agents/                 # supervisor, ocu_client, playwright_client, planner_llm, vision_tier3, mouse_guard
│   └── daemon/                     # main, ws_server, cli (exec/run/doctor/calibrate-clap/calibrate-router), telemetry
├── apps/
│   └── overlay-tauri/              # Phase 5: Two-window Tauri v2 shell (overlay-canvas + hud-pill + tray)
├── scripts/
│   ├── macos_self_sign.sh          # Stable Keychain Code Signing cert for macOS TCC persistence
│   └── download_models.py          # Pinned ONNX fetch with SHA256 verification (~/.cache/opendive/models)
├── spikes/                         # Throwaway pre-Phase-0 spike scripts (kept isolated from core)
└── tests/
    ├── unit/                       # Fast mocked tests for all packages + all 3 OS adapters
    ├── fixtures/audio/             # Synthetic & recorded WAVs (double-claps, typing, knocks, speech)
    ├── fixtures/routing/           # 40+ labeled cases (Tier 0/1/1.5/2/3, Red, Q&A, dictation, OOS traps)
    └── eval_harness.py             # Precision/recall, OOS rejection, p50/p95 latency & RAM reporter
```

**Engineering Guardrails (Mechanical Checks via `make check`):**
- Source files kept modular (`<= 450` lines target, hard fail `> 700` lines).
- Zero personal data / live tokens in repo; all unit tests run against temp config/cache dirs (`HOME` isolated) and ephemeral localhost ports (`port=0`).
- License audit script verifying zero AGPL / CPML / CC-BY-NC dependencies in core (`pyproject.toml` + model manifest).

---

## 6. Phase-Gated Implementation Roadmap (Post-Spikes)

- **Pre-Phase (Spikes S1–S6):** Run the 6 deep technical spikes in [SPIKE_PLAN.md](file:///Users/charley/.gemini-gemini-pro-2/antigravity-cli/brain/0380c68e-3516-4a5b-9923-4a5226adc09a/SPIKE_PLAN.md) to eliminate all hardware/API unknowns before committing production code.
- **Phase 0 - Bootstrap & Frozen Contracts:** `~/opendive` uv workspace, `shared_protocol`, `config.example.toml`, `download_models.py` (SHA256-pinned), `make check`. **Gate 0:** 100% schema/config/license checks pass.
- **Phase 1 - OS Adapters + App Index + Tier 0/1.5 Fast-Path:** macOS + Windows + Linux adapters, startup app scanner (`rapidfuzz`), TOML macros, `opendive exec`. **Gate 1:** `"open Twitter"`, `"search YouTube for lo-fi"`, `"mute"` execute in `<100 ms` offline; all 3 OS adapters unit-tested.
- **Phase 2 - System-1 Router + Safety Gate + Eval Harness:** `systemone_client.py` (Cloudflare / Jev / OpenRouter / local Ollama+llama-server), confidence+margin gate, Green/Yellow/Red policy, sensitive-app blindfold, 40+ case eval harness. **Gate 2:** Offline + live eval reports accuracy, OOS rejection `>= 95%`, and Red actions NEVER fire without confirmation.
- **Phase 3 - Local Full-Duplex Audio Engine (Voice + Double-Clap + Dictation):** `sounddevice` duplex stream, `pywebrtc-audio` AEC3, `15,600`-sample YAMNet double-clap FSM, Silero VAD + standalone Smart Turn v3 + Moonshine streaming STT, earcons + Kokoro TTS. **Gate 3:** Live headless smoke test (`opendive run --headless`) arms on double-clap `<350 ms`, executes Tier-0 voice command `<350 ms` and Tier-1 `<800 ms`, logs per-stage latencies & peak RAM `<750 MB`.
- **Phase 4 - Tier-2 MCP Agents + Tier-3 Vision + Q&A + Steering:** Persistent `ocu mcp` & `@playwright/mcp` (`extension`/`cdp`/`managed`), pruned AX snapshots (`<=1,500` tok), planner LLM failover chain, screen-aware Q&A, Tier-3 cropped VLM fallback, 30 Hz physical mouse override (`<150 ms` abort), mid-task steering, `opendive doctor`. **Gate 4:** Multi-step browser + native desktop tasks succeed deterministically; mouse nudge aborts in `<150 ms`; sensitive-app blindfold blocks reads.
- **Phase 5 - Two-Window Tauri v2 Shell, Tray & Packaging:** `overlay-canvas` (click-through highlights) + `hud-pill` (transcript, `Cmd+D`/`Ctrl+D` typing, Q&A card, Yellow/Red controls), global hotkeys, system tray, autostart, `macos_self_sign.sh` + Windows packaging docs. **Gate 5:** Retina/HiDPI highlights land on exact targets, zero click blocking outside pill, kill switch aborts active runs immediately.
- **Phase 6 - Calibration Wizards & Open-Source Polish:** `opendive calibrate-clap`, `opendive calibrate-router`, full README/docs for Profiles A/B/C, macOS & Windows quickstart guides, release checklist.
