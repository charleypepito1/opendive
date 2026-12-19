# OpenDive

**Event-driven, near-zero-cost ($0–$6/mo) open-source desktop voice, gesture, and text computer-use agent.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)
[![Platforms: macOS | Windows | Linux](https://img.shields.io/badge/Platforms-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey.svg)](#platform-setup)

Inspired by OpenAI Skydive, OpenDive replaces continuous cloud video and raw audio streaming ($4–$42/hr) with a **local CPU perception engine** (`<= 750 MiB` RSS; verified `~597 MiB` steady on an 8 GB Apple M1) that escalates lazily across four deterministic execution tiers:

- **Tier 0 / 1.5 (`< 5 ms` match, `< 250 ms` end-to-end, 100% offline):** Exact app/URL launches, media/volume/window controls, dictation prefix, and parametric search macros (`macros.toml` + `rapidfuzz`).
- **Tier 1 (`400–800 ms`):** Batched `/v1/systemone` intent + risk router (Cloudflare `clef-flash`, TypeSafe `jev-1.14`, OpenRouter, or local `Kev-4B` via `llama-server`) driving native macOS / Windows / Linux OS adapters.
- **Tier 2 (`1.5–3.0 s/step`):** Persistent supervised MCP agents (`open-computer-use` / `ocu mcp` for native apps + `@playwright/mcp --no-webmcp` for browsers) operating on pruned Accessibility/DOM trees (`<= 1,500` tokens).
- **Tier 3A / 3B (`2.0–4.0 s/step`, on-demand only):** RAM-only active-window square `1024×1024` letterbox visual grounding (`Qwen3-VL-2B`/`4B` or no-training cloud VLM), plus an opt-in budget-capped Tier-3B 2-Strike Frontier Burst (`$0.00/mo` default cap).

Every destructive action, confidence threshold, sensitive-app blindfold, and physical kill switch (`> 40 px` mouse nudge, passive `2×Esc`, `Ctrl+Space`, double-clap) is **enforced deterministically in code**, never left to model discretion.

---

## Architecture Overview

```mermaid
flowchart TD
    MIC["Full-Duplex 16 kHz Audio (sounddevice, pinned built-in/USB mic)"] --> AEC["Stage 1: Split AEC3 + HPF ONLY (pywebrtc-audio, stream_delay_ms=75)"]
    AEC --> CLAP_DSP["Branch A: 20 ms Pure-NumPy DSP + Rising-Edge Guard"]
    CLAP_DSP --> YAMNET["15,600-Sample 1D YAMNet ONNX (2-Phase Recovery + Contrastive Veto)"]
    YAMNET --> CLAP_FSM["Double-Clap FSM (150-450 ms Gap + 220 ms Quiet Window)"]
    CLAP_FSM -->|"Arm / Abort / Media"| FSM["Daemon FSM (IDLE / ARMED / ROUTING / AWAITING_CONFIRM / EXECUTING / DICTATING)"]

    AEC --> SPEECH_NS["Branch B: WebRTC NS + AGC2 + Activation Gate"]
    SPEECH_NS --> VAD["FrameRechunker (160 to 512) -> Silero VAD v6.3 -> Smart Turn v3.2 int8"]
    VAD --> STT["Moonshine Streaming .ort (SMALL_STREAMING + Dynamic set_keyterms)"]

    TYPED["Typed Command (Cmd+D / Ctrl+D in focused hud-pill or CLI)"] --> T0
    STT --> T0["Tier 0 / 1.5 Offline Fast-Path (< 5 ms, rapidfuzz + macros.toml)"]

    T0 -->|"Exact / Macro Match"| SAFETY
    T0 -->|"Natural / Ambiguous / Multi-Step"| SYS1["System-1 Router (/v1/systemone: Clef / Jev / Local Kev-4B)"]
    SYS1 --> SAFETY["Code-Owned Safety Gate (top1_prob + margin, Blindfold, Green / Yellow / Red)"]

    SAFETY -->|"Green / Approved"| TIERS{"Execution Cascade"}
    TIERS -->|"Tier 1 / 1.5"| OS["Native OS Adapters (macOS / Windows / Linux)"]
    TIERS -->|"Tier 2"| MCP["Supervised MCP (ocu mcp + @playwright/mcp --no-webmcp, <= 1500 tok AX)"]
    MCP -->|"No AX/DOM Element"| VLM["Tier 3A: RAM-Only 1024x1024 Letterbox -> Qwen3-VL / Cloud VLM"]
    VLM -->|"2-Strike Stall (cap > $0)"| BURST["Tier 3B: Budget-Capped Frontier Burst ($0.00/mo Default)"]
    TIERS -->|"Q&A / Dictation"| QA["Floating Answer Card (+ Lazy Kokoro-82M int8 TTS) / Direct Text Injection"]

    FSM <-->|"Loopback ws://127.0.0.1:<port>/events (256-bit Bearer + stdin-EOF < 500 ms)"| TAURI["Tauri v2 Shell (overlay-canvas click-through + hud-pill + Ctrl+Space)"]
```

Deep architectural details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Capability Comparison & Target Latency

| Capability | OpenDive Implementation | Target Latency | Notes |
|---|---|---|---|
| **App/URL launch, focus, media, volume, clipboard** | Tier 0 offline fast-path + Tier 1 native OS adapters | **< 250 ms** (Tier 0) / **400–800 ms** (System-1) | 100% offline for Tier 0; zero LLM spend |
| **Parametric quick actions** (*"search YouTube for lo-fi"*) | Tier 1.5 regex + user `macros.toml` `open_url_template` | **< 250 ms** (offline) / **< 800 ms** (System-1) | Deterministic longest-prefix trigger matching |
| **Double-clap gesture** (arm / abort / media) | Split AEC3 → DSP impulse filter → 1D `[15600]` YAMNet → FSM | **< 350 ms** (`305 ms` p50 verified) | Calibrated per room via `opendive calibrate-clap` |
| **Multi-step browser automation** | Persistent `@playwright/mcp --no-webmcp` (`managed` / `extension` / `cdp`) | **1.5–3.0 s/step** | AX snapshots pruned to `<= 1,500` tokens; `browser_run_code_unsafe` denied |
| **Native desktop app control** | Persistent `open-computer-use` (`ocu mcp`) over AX / UIA / AT-SPI2 | **1.5–3.0 s/step** | Deterministic refs; no screenshots unless Tier 3 triggers |
| **Visual grounding on canvas / unlabelled UI** | Tier 3A: ScreenCaptureKit (macOS) / `mss` (Win/X11) square `1024×1024` letterbox + 2×2 zoom | **2.0–4.0 s/step** | RAM-only; optional Tier-3B 2-Strike Frontier Burst defaults to `$0.00/mo` |
| **Voice ↔ Typing toggle** (`Cmd+D` / `Ctrl+D`) | Inline `hud-pill` command bar sharing the exact routing & safety pipeline | **< 100 ms** | Scoped to `hud-pill` focus / `ARMED`; never hijacks other apps |
| **Voice dictation** (*"dictate ..."* or hotkey) | Moonshine streaming `.ort` STT directly into the focused field | **< 300 ms/phrase** | Local CPU; zero cloud audio |
| **Screen-aware Q&A overlay** (*"what's on my screen?"*) | Active AX/DOM first (fallback single window crop) → `hud-pill` answer card + optional Kokoro-82M TTS | **1.0–2.5 s** | Lazy-loaded Apache-2.0 `kokoro-v1.0.int8.onnx`, unloads after 60 s idle |
| **Visual overlay & highlights** | Two-window Tauri v2 shell (`tauri-nspanel` v2.1 on macOS): click-through `overlay-canvas` + interactive `hud-pill` | **< 16 ms/frame** | Floats over macOS Fullscreen Spaces without stealing focus |
| **Barge-in, mid-task steering & kill switches** | Physical mouse nudge (`> 40 px`), passive `2×Esc`, `Ctrl+Space`, double-clap, or spoken steer | **< 150 ms abort** | Self-abort-proof (`0x4F444956` macOS tag / `LLMHF_INJECTED` Win32) |
| **Continuous real-time video** (live games, mid-stroke drawing) | **Explicit Non-Goal** | - | Deliberately excluded to avoid continuous cloud video cost |

---

## Hardware-Aware Deployment Profiles

`opendive doctor` inspects host RAM and recommends a profile automatically. Switch profiles with a single line (`profile = "..."`) in `~/.config/opendive/config.toml` (copied from [config.example.toml](config.example.toml)).

| Profile | Target RAM | Audio Engine RSS | System-1 Router | Tier-2 Planner | Tier-3 Vision | Est. Cost (6k cmds/mo) |
|---|---|---|---|---|---|---|
| **`free_hybrid`** *(Profile A - Default)* | **8 GB+** | `<= 750 MiB` (`~597 MiB` steady) | Cloudflare Workers Free (`clef-flash`) + local fallback | Groq Free → OpenRouter `:free` | OpenRouter `:free` VLM or on-demand `Qwen3-VL-2B` | **$0/mo** |
| **`paid_hybrid`** *(Profile B - Daily Driver)* | **8 GB+** | `<= 750 MiB` (`~597 MiB` steady) | Cloudflare `clef-flash` or TypeSafe `jev-1.14` | Paid Gemini Flash-Lite / DeepSeek (no-training) | Paid Flash-Lite or on-demand `Qwen3-VL-4B` | **~$4–$6/mo** |
| **`local_8gb`** *(Profile C-Lite - Air-Gapped)* | **8 GB** | `<= 750 MiB` (`~597 MiB` steady) | Local `Kev-4B` Q4 (`-np 5 -c 2048 -cram 0`, `3530 MiB` peak RSS) | On-demand `Qwen3.5-4B` Q4 (`keep_alive=0`, 1 LLM resident) | On-demand `Qwen3-VL-2B` (`1.9 GB`) | **$0/mo** |
| **`local_16gb`** *(Profile C-Full - Air-Gapped)* | **16–32 GB** | `<= 750 MiB` (`~597 MiB` steady) | Local `Kev-4B` Q4 or `clef-flash` Q8_0 | Local `Gemma 4 E4B` Q5_K_P or `Qwen3.5-9B` | On-demand `Qwen3-VL-4B` / `UI-TARS-1.5-7B` | **$0/mo** |

> **Low-RAM fallback:** On hosts with `< 6 GB` RAM or tight memory budgets, set `moonshine_arch = "tiny_streaming"` under `[audio]` (and pass `--moonshine tiny` to `download_models.py`) to drop steady audio RSS from `~553–597 MiB` down to `~260 MiB`.

### Profile Quickstarts

<details>
<summary><strong>Profile A - <code>free_hybrid</code> ($0/mo, default on 8 GB hosts)</strong></summary>

```bash
# 1. Install dependencies & download SHA256-pinned audio models
uv sync
uv run python scripts/download_models.py --profile free_hybrid

# 2. Configure credentials (never commit keys to disk in the repo)
export CLOUDFLARE_ACCOUNT_ID="<your-cf-account-id>"
export CLOUDFLARE_API_TOKEN="<your-cf-workers-ai-token>"
export GROQ_API_KEY="<optional-groq-free-key>"
export OPENROUTER_API_KEY="<optional-openrouter-key>"

# 3. Copy example config & verify host readiness
mkdir -p ~/.config/opendive
cp config.example.toml ~/.config/opendive/config.toml
cp macros.example.toml ~/.config/opendive/macros.toml
uv run opendive doctor --config ~/.config/opendive/config.toml
```

</details>

<details>
<summary><strong>Profile B - <code>paid_hybrid</code> (~$4–$6/mo, best 8 GB daily driver)</strong></summary>

Set `profile = "paid_hybrid"` in `~/.config/opendive/config.toml` and export your no-training provider keys:

```bash
uv sync
uv run python scripts/download_models.py --profile paid_hybrid

export CLOUDFLARE_ACCOUNT_ID="<your-cf-account-id>"
export CLOUDFLARE_API_TOKEN="<your-cf-workers-ai-token>"
export TYPESAFE_API_KEY="<optional-typesafe-jev-key>"
export GEMINI_API_KEY="<optional-paid-no-training-gemini-key>"
export DEEPSEEK_API_KEY="<optional-deepseek-key>"
```

Optionally raise `[vision].frontier_burst_monthly_cap_usd` from `0.0` (e.g., `5.0`) to opt into Tier-3B 2-Strike Frontier Burst rescue.

</details>

<details>
<summary><strong>Profile C-Lite - <code>local_8gb</code> ($0/mo, 100% air-gapped on 8 GB RAM)</strong></summary>

Downloads the pinned audio stack **plus** Apache-2.0 `Kev-4B-Q4_K_M.gguf` (`3.03 GB` / `2.83 GiB`) into `~/.cache/opendive/models/systemone/`:

```bash
uv sync
uv run python scripts/download_models.py --profile local_8gb

# Start llama-server with Gate-S verified 8 GB flags (3530 MiB peak RSS, ~2.25 s 5-question batch)
llama-server \
  -m ~/.cache/opendive/models/systemone/Kev-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -np 5 -c 2048 -cram 0
```

Set `profile = "local_8gb"` in `~/.config/opendive/config.toml`. Keep strictly one local LLM resident at a time (`keep_alive=0`) and use `Qwen3-VL-2B` (`1.9 GB`) for on-demand Tier-3A vision.

</details>

<details>
<summary><strong>Profile C-Full - <code>local_16gb</code> ($0/mo, 100% air-gapped on 16–32 GB RAM)</strong></summary>

```bash
uv sync
uv run python scripts/download_models.py --profile local_16gb

# Run local System-1 (Kev-4B Q4 or clef-flash Q8_0) on loopback llama-server
llama-server \
  -m ~/.cache/opendive/models/systemone/Kev-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -np 5 -c 2048 -cram 0
```

Set `profile = "local_16gb"` in `~/.config/opendive/config.toml` to enable `Qwen3-VL-4B` / `UI-TARS-1.5-7B` for Tier-3A grounding alongside a local `Gemma 4 E4B` or `Qwen3.5-9B` Tier-2 planner.

</details>

---

## Platform Setup

### macOS (14–26+, Apple Silicon & Intel)

1. **Install Python workspace & SHA256-pinned models:**
   ```bash
   git clone https://github.com/opendive-ai/opendive.git ~/opendive
   cd ~/opendive
   uv sync
   uv run python scripts/download_models.py --profile free_hybrid
   uv run opendive doctor
   ```
   *(Optional for Tier-2 MCP agents: ensure `node` / `npx` and `open-computer-use` (`ocu`) are on `PATH`.)*

2. **Grant the 3 macOS TCC permissions** (verified automatically by `opendive doctor`):
   - **Accessibility** (`AXIsProcessTrusted`) - *System Settings → Privacy & Security → Accessibility*: required for native app control (`ocu`) and window automation.
   - **Screen & System Audio Recording** (`CGPreflightScreenCaptureAccess`) - *System Settings → Privacy & Security → Screen & System Audio Recording*: required for on-demand ScreenCaptureKit Tier-3A captures (OpenDive **never** uses legacy `mss` on macOS).
   - **Input Monitoring** (`CGPreflightListenEventAccess`) - *System Settings → Privacy & Security → Input Monitoring*: required for passive listen-only `2×Esc` and physical mouse override during `EXECUTING`. *(On macOS 26, `CGEventTapCreate` can return non-NULL while silently dropping `kCGEventKeyDown` if Input Monitoring is missing; OpenDive probes `CGPreflightListenEventAccess()` directly.)*
   - **Microphone** - prompted automatically when starting voice mode.

3. **Build & persistently sign `OpenDive.app` (avoid `tauri dev` TCC resets!):**

   > **Warning:** Running `tauri dev` emits ad-hoc signed binaries whose CDHash changes on every rebuild, causing macOS TCC to silently reset Accessibility, Input Monitoring, Microphone, and Screen Recording grants after every edit (`tauri-apps/tauri#5566`). Always build a release bundle and sign it with a persistent local Keychain Code Signing certificate (`ai.opendive.overlay`):

   ```bash
   # One-time: create & import a persistent local Code Signing certificate ("OpenDive Dev")
   scripts/macos_self_sign.sh --create-cert
   # Trust the certificate for Code Signing in Keychain Access if prompted

   # Build the two-window Tauri v2 overlay bundle (uses tauri-nspanel v2.1)
   cd apps/overlay-tauri && cargo tauri build && cd ../..

   # Sign & strictly verify the bundle so TCC permissions persist across rebuilds
   scripts/macos_self_sign.sh apps/overlay-tauri/src-tauri/target/release/bundle/macos/OpenDive.app
   ```

4. **Bluetooth HFP Protection:**
   Opening a Bluetooth headset microphone on macOS forces stereo A2DP headphones into low-bitrate phone-call HFP mode and degrades AEC3. OpenDive queries CoreAudio `kAudioDevicePropertyTransportType` (`'tran'`) to reject `'blue'` / `'blea'` transports and headset name tokens (`airpods`, `bluetooth`, `hfp`, `hands-free`, `headset`), automatically pinning the built-in (`'bltn'`) or wired USB microphone. Pin a specific mic explicitly via `[audio].input_device` in `config.toml`.

### Windows (10 / 11)

1. **Install Python workspace & pinned models:**
   ```powershell
   git clone https://github.com/opendive-ai/opendive.git $HOME\opendive
   cd $HOME\opendive
   uv sync
   uv run python scripts/download_models.py --profile free_hybrid
   uv run opendive doctor
   ```
   `sounddevice` ships bundled PortAudio x64 wheels - no separate PortAudio installation is needed.

2. **Native UIA / Win32 & Physical Mouse Override:**
   - The Windows OS adapter uses Win32 (`user32` / `os.startfile`) + `pycaw` (with `nircmd`/PowerShell fallback) for Tier-1 media, volume, window tiling, and clipboard control, and `ocu mcp` over UIA for Tier-2 native desktop automation.
   - `mouse_guard.py` uses `WH_MOUSE_LL` and ignores events with `LLMHF_INJECTED` (bit 0, `0x00000001`) or `LLMHF_LOWER_IL_INJECTED` (bit 1, `0x00000002`) set so OpenDive's own synthetic clicks never self-abort.

3. **UIPI / Elevation Note:**
   Windows User Interface Privilege Isolation (UIPI) blocks a standard-privilege process from injecting input into elevated (Administrator) windows (e.g., Task Manager, UAC prompts, admin terminals). OpenDive detects `ERROR_ACCESS_DENIED` (5), `ERROR_ELEVATION_REQUIRED` (740), and `HRESULT_E_ACCESSDENIED` cleanly and returns a structured `elevation_required` error instead of crashing or hanging.

### Linux (Wayland-First + X11 Fallback)

1. **Install Python workspace & pinned models:**
   ```bash
   git clone https://github.com/opendive-ai/opendive.git ~/opendive
   cd ~/opendive
   uv sync
   uv run python scripts/download_models.py --profile free_hybrid
   uv run opendive doctor
   ```

2. **Session Detection (`$XDG_SESSION_TYPE`):**
   `packages/os_adapters/src/opendive_os/linux.py` inspects `$XDG_SESSION_TYPE` (`wayland` vs `x11`) and cascades cleanly through available desktop tools:
   - **Volume / Media:** `wpctl` (PipeWire) → `pactl` (PulseAudio) → `amixer`; `playerctl` for MPRIS media transport.
   - **Window Management & Clipboard:** Wayland compositors (`hyprctl` on Hyprland, `swaymsg` on Sway, `wl-copy`/`wl-paste`) with automatic X11 fallback (`xdotool`/`wmctrl`/`xclip`/`xsel`).
   - **Tier-3A Screen Capture:** PipeWire screen-cast portal on Wayland, `mss` on X11 (RAM-only).

---

## CLI Command Reference

Run all commands via `uv run ...` (or directly with `.venv/bin` on `PATH`):

| Command | Purpose |
|---|---|
| `opendive exec "<utterance>" [--dry-run] [--json] [--config PATH] [--macros PATH]` | Run a single command through the `< 5 ms` offline Tier-0 / Tier-1.5 fast-path (`exit 0` = executed, `exit 2` = `ESCALATE_SYSTEM1`). |
| `opendive run --headless [--no-audio] [--dry-run] [--latency-log PATH] [--config PATH] [--macros PATH]` | Start the headless daemon loop (full-duplex audio, clap FSM, Moonshine STT, System-1 routing, and JSONL latency/RSS telemetry). |
| `opendive run --ws [--port 0] [--no-stdin-watchdog] [--no-audio] [--dry-run] [--config PATH]` | Start the authenticated loopback WebSocket daemon (`ws://127.0.0.1:<port>/events`) with stdin-EOF `< 500 ms` watchdog for the Tauri overlay sidecar. |
| `opendive doctor [--json] [--config PATH]` | Audit host RAM & recommended profile, Python 3.12+ & license hygiene, macOS TCC (Accessibility, Screen Recording, Input Monitoring), Bluetooth HFP mic guard, model cache, MCP binaries (`ocu`, `npx`, `node`), and local LLM servers. |
| `opendive calibrate-clap [--config PATH] [--apply] [--dry-run] [--json] [--self-test]` | Interactive room acoustics wizard (10 s room noise + 5 claps + 5 s typing) that sweeps and writes tuned `[clap]` thresholds into `config.toml` (use `--self-test` for synthetic offline verification). See [docs/CALIBRATION.md](docs/CALIBRATION.md). |
| `opendive calibrate-router [--model NAME] [--cases PATH] [--config PATH] [--apply] [--dry-run] [--json] [--offline\|--live]` | Sweeps per-model `(directed_min, choice_min, margin_min)` thresholds (requiring `>= 95%` OOS rejection) and writes `[router.model_thresholds.<model>]` with `--apply`. See [docs/CALIBRATION.md](docs/CALIBRATION.md). |
| `uv run python scripts/download_models.py --profile <name> [--moonshine small\|tiny] [--list\|--verify\|--dry-run]` | Download or verify SHA-256 hashes and ONNX I/O tensor contracts for pinned models in `~/.cache/opendive/models` (or `$OPENDIVE_CACHE_DIR/models`). |
| `make check` | Single quality gate: `ruff check`, `pyright`, `pytest`, file-size ratchet (`scripts/check_sizes.py`), license audit (`scripts/check_licenses.py`), and WS JSON Schema sync check (`make schema`). |
| `open apps/overlay-tauri/ui/mock_player.html` | Open the self-contained 8-state overlay sandbox (`IDLE`, `ARMED` waveform, Tier-0 flash, SVG ring + arrow, Yellow 2 s countdown, Red modal, Q&A card, Blindfold block) in any browser - zero Python or Rust required. |

Quick smoke test right after `uv sync`:

```bash
uv run opendive exec "search youtube for lo-fi beats" --dry-run --json
make check
```

---

## Permissive License & Dependency Hygiene

OpenDive is licensed under **Apache-2.0** ([LICENSE](LICENSE)) and mechanically enforces strict permissive dependency hygiene on every `make check` via `scripts/check_licenses.py` and `opendive doctor`:

- **Permissive licenses ONLY:** Apache-2.0, MIT, and BSD dependencies and model weights only. Zero GPL, AGPL, LGPL, CPML, or CC-BY-NC packages or bundled weights.
- **Zero-GPL TTS:** Instead of PyPI `kokoro-onnx` (which pulls GPLv3+ `phonemizer` and GPL-3.0 `espeakng-loader`), OpenDive loads Apache-2.0 **`kokoro-v1.0.int8.onnx`** (`88.1 MiB`, 3 inputs: `tokens`, `style`, `speed`) and `voices-v1.0.bin` directly via `onnxruntime` with a lightweight pure-Python IPA digraph mapper (zero `espeak`), unloading after 60 s idle.
- **Zero bundled non-commercial wake-word weights:** Default `openWakeWord` weights are CC-BY-NC-SA and are **never** bundled or downloaded. Users who want a custom wake word can train their own `.onnx` model and point `[audio].wakeword_model_path` to it (see [docs/CALIBRATION.md](docs/CALIBRATION.md)).
- **Zero heavy ML runtimes in the audio core:** `torch`, `torchvision`, `torchaudio`, `transformers`, and `scipy` (`+82 MB` RSS) are explicitly forbidden in `pyproject.toml` and checked at CI time. All DSP, Slaney Whisper log-mel, and ONNX inference run in pure `numpy` + `pywebrtc-audio` + `onnxruntime`.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - Package-by-package design, split AEC3 audio pipeline, 4-tier execution cascade, square `1024×1024` letterbox grounding, `tauri-nspanel` v2.1 Fullscreen Spaces, and WebSocket protocol v1.0.
- [docs/SECURITY.md](docs/SECURITY.md) - Threat model, fail-closed safety gates, sensitive-app blindfold, prompt-injection isolation, `ocu` / Playwright hardening, self-abort-proof kill switches, and zero-orphan process containment.
- [docs/CALIBRATION.md](docs/CALIBRATION.md) - Step-by-step guides for `calibrate-clap`, `calibrate-router`, optional custom `openWakeWord` training, and `macros.toml` + Moonshine `set_keyterms` tuning.
- [config.example.toml](config.example.toml) & [macros.example.toml](macros.example.toml) - Annotated reference configuration and offline macro templates.
