<p align="center">
  <img src="docs/assets/hero_banner.png" alt="OpenDive - Voice-first desktop computer use" width="100%">
</p>

<p align="center">
  <strong>Open-source alternative to OpenAI Skydive for macOS, Windows, and Linux.</strong><br>
  Voice-first desktop computer use that reads directly into your OS and browser first. Vision only when needed.
</p>

<p align="center">
  <a href="https://charleypepito1.github.io/opendive/"><img src="https://img.shields.io/badge/Website-OpenDive-f59e0b?style=for-the-badge" alt="Website"></a>
  <a href="https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.dmg"><img src="https://img.shields.io/badge/Download-macOS%20(.dmg)-18181b?style=for-the-badge&logo=apple&logoColor=white" alt="Download for macOS"></a>
  <a href="https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64-setup.exe"><img src="https://img.shields.io/badge/Download-Windows%20(.exe)-18181b?style=for-the-badge&logo=windows&logoColor=white" alt="Download for Windows"></a>
  <a href="https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.deb"><img src="https://img.shields.io/badge/Download-Linux%20(.deb)-18181b?style=for-the-badge&logo=linux&logoColor=white" alt="Download for Linux"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-e09f42.svg" alt="License: Apache-2.0"></a>
  <a href="https://github.com/charleypepito1/opendive/releases/latest"><img src="https://img.shields.io/github/v/release/charleypepito1/opendive?color=e09f42&label=Release" alt="Latest Release"></a>
  <a href="https://github.com/charleypepito1/opendive/actions/workflows/ci.yml"><img src="https://github.com/charleypepito1/opendive/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="docs/SECURITY.md"><img src="https://img.shields.io/badge/Safety-Code--Owned%20RED%20%2B%20Blindfold-2f6f46.svg" alt="Safety"></a>
</p>

<p align="center">
  <a href="https://charleypepito1.github.io/opendive/">Website</a> &middot;
  <a href="#download">Download</a> &middot;
  <a href="#why-opendive">Why OpenDive</a> &middot;
  <a href="#how-it-works">How It Works</a> &middot;
  <a href="#safety-privacy-and-control">Safety &amp; Privacy</a> &middot;
  <a href="#per-user-writing-voice">Writing Voice</a> &middot;
  <a href="#build-from-source">Build from Source</a> &middot;
  <a href="https://github.com/charleypepito1/opendive/releases/latest">All Releases</a>
</p>

---

## See It in Action

<table>
  <tr>
    <td width="50%" valign="top">
      <p align="center">
        <img src="docs/assets/hud_orb_listening.png" alt="OpenDive Companion Orb Listening HUD" width="100%">
      </p>
      <p align="center">
        <strong>Companion Orb Listening HUD</strong><br>
        <sub>Floating top-center pill over fullscreen spaces. Hold hotkey, tap-to-toggle, double-clap, or switch seamlessly to typing.</sub>
      </p>
    </td>
    <td width="50%" valign="top">
      <p align="center">
        <img src="docs/assets/hud_permission_card.png" alt="OpenDive Precision Rail RED Permission Card" width="100%">
      </p>
      <p align="center">
        <strong>Precision Rail RED Approval</strong><br>
        <sub>Hard pause before sending messages, emails, deleting files, or submitting payments. Approve by click, voice, or edit inline - then OpenDive refocuses the target app cleanly.</sub>
      </p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/setup_writing_voice.png" alt="OpenDive Per-User 15-Message Writing Voice Trainer" width="84%">
  <br>
  <strong>Per-User Writing Voice &amp; Anti-Slop Setup</strong><br>
  <sub>Paste up to 15 of your own messages or emails during setup so OpenDive learns how <em>you</em> write. Stored 100% locally in your personal config, never hardcoded or uploaded.</sub>
</p>

---

## Why OpenDive?

Most desktop computer-use assistants stream continuous screenshots or live video to expensive frontier cloud models. That makes everyday actions slow, noisy, and costly.

**OpenDive flips the architecture:**

1. **Direct OS & Browser First, Vision Last:** OpenDive connects directly into your computer via native Accessibility trees (macOS AX / Windows UIA / Linux AT-SPI2), an authenticated loopback Browser Turbo MV3 bridge (live DOM refs), an offline app & macro fast-path (`< 5 ms`), and an optional tiny local router (`0.6B` / `3B` GGUF) + contrast-invariant local icon cache.
2. **RAM-Only Vision Only When Needed:** When an app has unlabelled canvas UI or truly needs eyes, OpenDive captures a single volatile RAM-only frame and sends it to the vision brain you configure. You get fast everyday execution from **$0 local-first**, and the smarter the brain you hook up, the smarter complex multi-step plans get.
3. **Real Multi-Step Execution (NOCA-Style):** Plans, executes, and verifies multi-step workflows (like reading unread threads, closing blocking popups, drafting replies in your voice, and continuing cleanly after RED approval) with carried-over work budgets and loop/stall protection.
4. **Honest Scope:** If you want continuous 30 fps live-video gameplay or mid-stroke canvas drawing, OpenDive is not built for that. If you want fast, affordable, genuinely useful voice-driven desktop control with hard code-owned safety boundaries, OpenDive is built for you.

---

## Download

Standalone desktop installers bundle the native Tauri v2 HUD, the self-contained OpenDive daemon, and the optional Turbo Browser Bridge extension - **no Python, `uv`, or Rust installation required**.

| Platform | Recommended Installer | Portable Archive |
|---|---|---|
| **macOS (Apple Silicon)** | [OpenDive-macos-arm64.dmg](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.dmg) | [OpenDive-macos-arm64.app.tar.gz](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.app.tar.gz) |
| **Windows (64-bit)** | [OpenDive-windows-x64-setup.exe](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64-setup.exe) | [OpenDive-windows-x64.zip](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64.zip) |
| **Linux (x64)** | [OpenDive-linux-x64.deb](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.deb) | [OpenDive-linux-x64.tar.gz](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.tar.gz) |
| **Browser Extension (Optional)** | [OpenDive-browser-extension.zip](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-browser-extension.zip) | [SHA256SUMS.txt](https://github.com/charleypepito1/opendive/releases/latest/download/SHA256SUMS.txt) |

### One-Line SHA-256 Verified Installers

```bash
# macOS (Apple Silicon) & Linux (x64)
curl -fsSL https://raw.githubusercontent.com/charleypepito1/opendive/main/scripts/install.sh | bash
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/charleypepito1/opendive/main/scripts/install.ps1 | iex
```

### Code Signing & Checksum Verification

Community releases are currently **unsigned / ad-hoc signed** open-source builds (no paid Apple Developer ID or Authenticode EV certificate yet). Verify every download against [SHA256SUMS.txt](https://github.com/charleypepito1/opendive/releases/latest/download/SHA256SUMS.txt):

```bash
# Verify checksum (macOS / Linux)
shasum -a 256 -c SHA256SUMS.txt --ignore-missing

# macOS Gatekeeper (after dragging OpenDive.app to /Applications)
xattr -dr com.apple.quarantine /Applications/OpenDive.app
```

- **Windows SmartScreen:** Click **More info** -> **Run anyway**, or verify first with `Get-FileHash OpenDive-windows-x64-setup.exe -Algorithm SHA256`.
- **macOS TCC permissions:** On first launch, Setup walks you through enabling **Accessibility**, **Screen Recording**, **Input Monitoring**, and **Microphone**.

---

## Build from Source

### Prerequisites

- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** (for optional `@playwright/mcp` browser automation)
- **Rust toolchain** (only if building the native Tauri v2 desktop overlay from source)

### macOS (14 - 26+, Apple Silicon & Intel)

```bash
# 1. Clone and install workspace dependencies
git clone https://github.com/charleypepito1/opendive.git ~/opendive
cd ~/opendive
uv sync

# 2. Download SHA256-pinned local audio models & verify host readiness
uv run python scripts/download_models.py --profile free_hybrid
uv run opendive doctor

# 3. Build, persistently self-sign, and install /Applications/OpenDive.app
# (Persistent signing prevents macOS TCC from resetting permissions on rebuilds)
bash scripts/macos_install_app.sh
```

On first launch, the Setup & Doctor window walks you through:
- Granting macOS **Accessibility**, **Screen Recording**, **Input Monitoring**, and **Microphone** permissions
- Choosing your STT engine and optional cloud or local AI brain
- Training your personal **Writing Voice** from up to 15 sample messages
- Optionally loading the **OpenDive Turbo Browser Bridge** (`apps/browser-extension`) in Chrome/Brave

### Windows 11 (and Windows 10)

```powershell
# 1. Clone and install workspace dependencies
git clone https://github.com/charleypepito1/opendive.git $HOME\opendive
cd $HOME\opendive
uv sync

# 2. Download SHA256-pinned local audio models & run Doctor
uv run python scripts/download_models.py --profile free_hybrid
uv run opendive doctor

# 3. Build and launch the native Tauri overlay + daemon
powershell -ExecutionPolicy Bypass -File scripts\launch_opendive.ps1 -Rebuild
```

### Linux (Wayland-First + X11 Fallback)

```bash
git clone https://github.com/charleypepito1/opendive.git ~/opendive
cd ~/opendive
uv sync
uv run python scripts/download_models.py --profile free_hybrid
uv run opendive doctor
uv run opendive run --headless
```

### 30-Second Offline Smoke Test (No API Keys Needed)

```bash
uv run opendive exec "search youtube for lo-fi beats" --dry-run --json
make check
```

---

## How It Works

```mermaid
flowchart LR
    IN["Voice / Hotkey / Double-Clap / Typed"] --> AUDIO["Local Audio Core<br/>Split AEC3 + YAMNet + Silero + Moonshine/Whisper"]
    AUDIO --> T0["Tier 0 / 1.5 Fast-Path<br/>&lt; 5 ms offline apps, macros, media"]
    T0 -->|"Exact match"| SAFE["Code-Owned Safety Gate<br/>Confidence + Blindfold + Green/Yellow/Red"]
    T0 -->|"Natural / Multi-step"| ROUTE["Tiny Local Router / System-1<br/>Direct intent + risk classification"]
    ROUTE --> SAFE
    SAFE -->|"Approved"| EXEC["Structured Execution First<br/>OS Adapters + Native AX/UIA + Browser DOM Bridge"]
    EXEC -->|"Canvas / Unlabelled UI"| VIS["On-Demand RAM-Only Vision<br/>Single-frame grounding + local icon cache"]
    SAFE <-->|"Authenticated 127.0.0.1 WS"| HUD["Tauri v2 Overlay<br/>Companion Orb + Precision Rail + Setup"]
```

### Execution Cascade

| Tier | Mechanism | Typical Latency | Cost |
|---|---|---|---|
| **Tier 0 / 1.5** | Offline `rapidfuzz` app index + `macros.toml` + native OS media/volume/window controls | **< 250 ms** (`< 5 ms` match) | **$0** |
| **Tier 1 / Local Router** | Local GGUF router (`opendive-qwen3-0.6b` / `Ministral-3-3B` / `Kev-4B`) or fast `/v1/systemone` endpoint | **250 - 800 ms** | **$0 - low** |
| **Tier 2 (Direct OS & DOM)** | Native AX / UIA / AT-SPI2 (`ocu mcp`), OpenDive Turbo MV3 Browser Bridge, and `@playwright/mcp --no-webmcp` (`<= 1,500` tok pruned tree) | **0.8 - 2.5 s/step** | **Low** |
| **Tier 3 (On-Demand Vision)** | RAM-only active-window capture + local light/dark-invariant icon cache + your configured cloud or local VLM | **1.5 - 3.5 s/step** | **Only when needed** |

Deep architectural details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Safety, Privacy, and Control

OpenDive enforces a strict **Code > Model** boundary. No model or web page can override safety rules:

| Boundary | Deterministic Code Guarantee |
|---|---|
| **RED Approvals** | Sending messages/emails, deleting files, submitting payments/orders, and privileged OS changes **always** hard-pause on the Precision Rail card until you click **Yes, do it** or approve by voice. Target app refocuses automatically after approval. |
| **Sensitive-App Blindfold** | Password managers (`1Password`, `Bitwarden`, `KeePassXC`, `Keychain Access`), private/incognito browser windows, `pinentry`, and banking domains automatically block AX/DOM reads, screenshots, and Q&A. |
| **RAM-Only Audio & Vision** | Raw 16 kHz microphone audio and on-demand screenshots stay strictly in volatile RAM (`save_debug_artifacts = false` default). Incognito browser metadata is scrubbed inside the extension before leaving the browser. |
| **Prompt-Injection Isolation** | Untrusted UI/DOM snapshots are pruned (`<= 1,500` tokens) and wrapped in fixpoint-escaped `<untrusted_ui_state>` tags. `@playwright/mcp` runs with mandatory `--no-webmcp` and unconditional `browser_run_code_unsafe` denial. |
| **Hardware Kill Switches** | Moving the physical mouse (`> 40 px`), passive listen-only `2xEsc`, global hotkey (`Option+Space` macOS / `Win+Alt+Space` Windows / `Ctrl+Space` Linux), or double-clap aborts execution in `< 150 ms` without self-aborting on synthetic clicks. |
| **Loopback IPC & Zero Orphans** | Daemon WebSocket binds strictly to `127.0.0.1` with a per-launch 256-bit bearer token (`hmac.compare_digest`). Stdin-EOF watchdog terminates all child process groups within `< 500 ms` on exit or crash. |

Full threat model and security policy: [SECURITY.md](SECURITY.md) and [docs/SECURITY.md](docs/SECURITY.md).

---

## Per-User Writing Voice

When you ask OpenDive to answer messages or emails, it never has to sound like generic AI:

- Open **Setup & Doctor -> Writing voice** and paste up to **15 of your own recent messages or emails**.
- OpenDive analyzes length, capitalization, punctuation, greeting/sign-off style, and language mix locally, saving a personal profile to `~/.config/opendive/writing_style.toml` (`0600` permissions, per-user, never hardcoded or shared).
- Built-in **Anti-Slop guardrails** block robotic openers (*"I hope this email finds you well"*, *"Certainly!"*) and strip em-dashes before sending.

---

## Hardware Profiles

`opendive doctor` inspects your machine and picks a profile automatically. Switch anytime in `~/.config/opendive/config.toml` (template: [config.example.toml](config.example.toml)):

| Profile | Target RAM | Audio Core RSS | Router / Brain Stack | Est. Cost |
|---|---|---|---|---|
| **`free_hybrid`** *(Default)* | 8 GB+ | `<= 750 MiB` (`~597 MiB` steady) | Local audio + free cloud router/planner (Groq / Cloudflare / OpenRouter) | **$0/mo** |
| **`paid_hybrid`** *(Daily Driver)* | 8 GB+ | `<= 750 MiB` | Local audio + fast local router + BYO Gemini / DeepSeek (no-training) | **Low (pay-as-you-go)** |
| **`local_8gb`** *(Air-Gapped)* | 8 GB | `<= 750 MiB` | Local GGUF router (`llama-server -np 5 -c 2048 -cram 0`) + on-demand `Qwen3-VL-2B` | **$0/mo** |
| **`local_16gb`** *(Air-Gapped)* | 16 - 32 GB | `<= 750 MiB` | Local 3B/4B router + local planner + on-demand `Qwen3-VL-4B` | **$0/mo** |

> **Tip for 8 GB hosts:** Set `moonshine_arch = "tiny_streaming"` under `[audio]` (with `--moonshine tiny`) to lower steady audio RSS to `~260 MiB`.
> **Train your own tiny router:** OpenDive includes a reproducible Unsloth Colab notebook and dataset generator under `training/` for fine-tuning permissive Apache-2.0 `Qwen3-0.6B` or `Ministral-3-3B` local desktop routers.

---

## CLI Reference

| Command | Description |
|---|---|
| `uv run opendive exec "<cmd>" [--dry-run] [--json]` | Run a single utterance through the `< 5 ms` offline fast-path |
| `uv run opendive run --headless [--no-audio]` | Run the headless voice/routing daemon |
| `uv run opendive run --ws [--port 0]` | Run the authenticated loopback WebSocket sidecar daemon |
| `uv run opendive doctor [--json]` | Audit RAM, macOS TCC permissions, Bluetooth HFP mic guard, models, and MCP tools |
| `uv run opendive calibrate-clap [--apply]` | Calibrate room acoustics for double-clap detection ([docs/CALIBRATION.md](docs/CALIBRATION.md)) |
| `uv run opendive calibrate-router [--apply]` | Sweep confidence/margin thresholds for your router model |
| `make check` | Full verification gate: `ruff`, `pyright`, `pytest` (1,600+ tests), file-size ratchet, license audit, WS schema sync |
| `open apps/overlay-tauri/ui/mock_player.html` | Interactive 8-state HUD sandbox in any browser (zero Python/Rust needed) |

---

## Permissive License & Dependency Hygiene

OpenDive is licensed under **Apache-2.0** ([LICENSE](LICENSE)) and enforces permissive-only dependencies mechanically on every `make check` (`scripts/check_licenses.py`):

- **Apache-2.0 / MIT / BSD only:** Zero GPL, AGPL, LGPL, CPML, or CC-BY-NC packages or bundled weights.
- **Zero-GPL Local TTS:** Loads Apache-2.0 `kokoro-v1.0.int8.onnx` (`88 MiB`) directly through `onnxruntime` with a pure-Python IPA mapper (no `kokoro-onnx` / `phonemizer` / `espeak`).
- **Zero heavy ML bloat in the audio core:** `torch`, `transformers`, and `scipy` are forbidden in `pyproject.toml`; all audio DSP and ONNX inference run in pure `numpy` + `pywebrtc-audio` + `onnxruntime`.

---

## Documentation & Contributing

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - Full package map, split AEC3 pipeline, 4-tier cascade, and WebSocket protocol v1.0
- [docs/SECURITY.md](docs/SECURITY.md) - Threat model, fail-closed gates, Blindfold, MCP hardening, and hardware kill switches
- [docs/CALIBRATION.md](docs/CALIBRATION.md) - Room clap calibration, router calibration, custom wake-word, and macro tuning
- [SECURITY.md](SECURITY.md) - Vulnerability reporting and supported security guarantees
- [CONTRIBUTING.md](CONTRIBUTING.md) - Developer setup, `make check`, architectural invariants, and PR workflow
- [CHANGELOG.md](CHANGELOG.md) - Release history
