![OpenDive - Control your computer by voice](docs/assets/hero_banner.png)

<p align="center">
  <strong>An open-source alternative to OpenAI Skydive for macOS, Windows and Linux.</strong><br>
  Say what you want to do, or type it when you're somewhere quiet. Runs on an old 8 GB Mac M1 with 0 GPUs.
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://charleypepito1.github.io/opendive/">Website</a> ·
  <a href="https://github.com/charleypepito1/opendive/releases/latest">Latest release</a> ·
  <a href="docs/FIRST.md">Ten things to say first</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/MCP.md">MCP server</a> ·
  <a href="docs/getting-started.md">Setup guide</a>
</p>

## Download

| macOS | Windows | Linux |
| :---: | :---: | :---: |
| [Apple Silicon (.dmg)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.dmg) | [x64 (.exe)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64-setup.exe) | [x64 (.deb)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.deb) |

Community builds are unsigned or ad hoc signed. [Verify your download](docs/getting-started.md#verify-your-download) before opening it. First launch opens a **1-click 3-role preset picker** (*Voice*, *Everyday Brain*, *Deep Thinker*) supporting **Google Gemini**, **existing Claude Pro/Max & ChatGPT Plus/Pro plans**, **OpenRouter / OpenAI / Anthropic / Groq / DeepSeek**, or **100% Local Ollama/llama-server**. New here? Try [Ten things to say first](docs/FIRST.md) or click **Try Demo** in Setup.

## OpenDive vs. traditional screenshot loops (1x real-time, old 2020 Mac M1)

Left: traditional screenshot -> cloud-VLM loop (`gemini:gemini-helium` called on every click). Right: OpenDive Learn-Once Local Pixel Memory (`icon_cache.py` learns Target #1 once, then relocates all 30 targets locally on the M1 CPU in **`20.8 ms` median, `0` LLM calls, `$0`**, finishing 30/30 at **`212ms` official Aim Trainer average** while the traditional loop still has 27 left). Zero DOM cheats, zero PyTorch, zero multi-GB local model downloads.

![Traditional Cloud VLM loop vs OpenDive Learn-Once Aim Trainer at 1x real-time](docs/assets/vs_aim_trainer.gif)

## Measured on an old 2020 Mac M1 (8 GB RAM, 0 GPUs)

Every number below was measured on a base 8 GB Apple M1 MacBook with zero external GPUs. Newer Apple Silicon (M2/M3/M4) and Windows/Linux RTX PCs push local routing and desktop execution even faster. Full methodology in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Capability | Measured Result | Why It Matters |
| :--- | :--- | :--- |
| **Learn-Once Pixel Memory (`Aim Trainer`)** | **`212 ms` official avg** (`30/30` in `7.24 s`, `~283` clicks/min) | 1 Vision call for Target #1, then `30` pure-NumPy local matches (`20.8 ms` median, `$0`, `0` PyTorch). |
| **SSE Streaming Vision (`Chimp Test`)** | **`7/7` levels (`49/49` clicks, `0` strikes)**, up to `-1,509 ms` TTFA | Step 1 executes the millisecond its JSON closes while Steps 2 to 10 stream live (`1` frame/level, `0` DOM cheats). |
| **4-Step Form SSE Streaming** | **`2,193 ms` vs `3,247 ms`** (`-1,054 ms` / `32.5%` faster) | Instant stream cancellation if any step hits a RED approval gate or Blindfold. |
| **Zero-Token Workflow Replay** | **`0.39 ms` dispatch · `0` tokens (`$0`)** | Verified multi-step tasks compile locally (`opendive workflows export/import`) and self-heal via Vision if UI changes. |
| **Local Voice, Voice Lock & Co-Work** | **`61 ms` warm Apple Speech** + 50/50 split-screen + Circle-to-Ask (`Ctrl+Shift+D`) | Move your mouse freely to play Wordle while OpenDive drafts on the other half (top-left corner fling or `2x Esc` to abort); optional on-device speaker lock ignores background audio. |

![OpenDive v1.1.1 live Chimp Test 7/7 levels at 1x real-time](docs/assets/live_chimp_m1.gif)

## Real desktop UI

![Real OpenDive desktop UI screenshots](docs/assets/proof_real_product.png)

## MCP Server & Diagnostics

- **Drive your desktop from Claude Code, Codex, Cursor, or Antigravity:** OpenDive ships a built-in safety-gated MCP server (`uv run opendive mcp`) exposing `opendive_observe`, `opendive_run_task`, `opendive_act`, `opendive_point`, and `opendive_decide` with detached dry-run safety. See [docs/MCP.md](docs/MCP.md).
- **Check your setup without calling a model:** Run `uv run opendive doctor --json` (or `--ping`) and see the [troubleshooting & macOS post-update TCC guide](docs/getting-started.md#check-your-setup).

## How much stays on your computer?

OpenDive runs local speech recognition, `< 5 ms` shortcuts, `$0` compiled workflow replays, pure-NumPy local pixel matching, and native OS accessibility inspection on your machine. Sensitive apps (password managers, banking tabs, incognito windows) trigger automatic Blindfold protection. If a control has no readable label, your configured vision model receives a single RAM-only frame.

[Choose a local or cloud setup](docs/getting-started.md#choose-your-models) · [Benchmarks](docs/BENCHMARKS.md) · [MCP Server](docs/MCP.md) · [Privacy & Security](docs/SECURITY.md) · [Architecture](docs/ARCHITECTURE.md) · [Calibration](docs/CALIBRATION.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache 2.0](LICENSE)
