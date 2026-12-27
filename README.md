![OpenDive - Control your computer by voice](docs/assets/hero_banner.png)

<p align="center">
  <strong>An open-source alternative to OpenAI Skydive for macOS, Windows and Linux.</strong><br>
  Say what you want to do, or type it when you're somewhere quiet. Runs on an old 8 GB Mac M1 with 0 GPUs.
</p>

<p align="center">
  <a href="https://charleypepito1.github.io/opendive/">Website</a> ·
  <a href="https://github.com/charleypepito1/opendive/releases/latest">Latest release</a> ·
  <a href="docs/getting-started.md">Setup guide</a> ·
  <a href="docs/getting-started.md#build-from-source">Build</a>
</p>

## Download

| macOS | Windows | Linux |
| :---: | :---: | :---: |
| [Apple Silicon (.dmg)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.dmg) | [x64 (.exe)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64-setup.exe) | [x64 (.deb)](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.deb) |

Community builds are unsigned or ad hoc signed. [Verify your download](docs/getting-started.md#verify-your-download) before opening it.

## Real desktop UI

![Real OpenDive desktop UI screenshots](docs/assets/proof_real_product.png)

## Measured on an old 2020 Mac M1 (8 GB RAM, 0 GPUs)

Every number below was measured on a base 8 GB Apple M1 MacBook with zero external GPUs. Newer Apple Silicon (M2/M3/M4) and Windows/Linux RTX PCs push local routing and desktop execution even faster.

| Capability | Measured Result | Why It Matters |
| :--- | :--- | :--- |
| **SSE Streaming Actions** | **`2,193 ms` TTFA vs `3,247 ms` batch** (`-1,054 ms` / `32.5%` faster) | Step 1 executes the millisecond its JSON closes while Steps 2 to 4 stream live (live Gemini Helium 4-step avg, up to `1,325 ms` saved). Instant stream cancel on RED gates or Blindfold. |
| **Learn-Once `$0` Replay** | **`0.39 ms` dispatch · `0` LLM calls (`$0`)** | Verified multi-step tasks compile locally across native apps + browser and self-heal via live vision if UI changes. |
| **Split-Screen Co-Work** | **50/50 non-overlapping zones + live voice triggers** | Pin OpenDive to draft emails on the right while you work or play Wordle on the left, and say `"clue"` anytime for a spoiler-free hint. |
| **Hardware Footprint** | **Base 8 GB Mac M1 · `0 GPUs`** | Native macOS AX / Windows UIA / Linux AT-SPI2 + optional browser DOM bridge instead of continuous video streaming or multi-H200 clusters. |

![OpenDive v1.1.1 SSE Streaming and Learn-Once Replay benchmark](docs/assets/proof_sse_benchmark.png)

## Try it

Open the app, finish setup and say **"Search YouTube for lo-fi beats."** OpenDive builds that search directly on your computer without calling an LLM.

For multi-step workflows, try **"Open Discord and answer Alex."** OpenDive reads the conversation, drafts a reply in your personal Writing Voice (learned locally from up to 15 of your own messages), and stops on a RED approval card so you can review, edit, or press `Esc` twice to cancel.

For split-screen co-work, try **"Put my email on the right and draft replies for unread messages. Leave them in drafts. On the left open Wordle, and if I say clue give me a spoiler-free hint."**

## How much stays on your computer?

OpenDive runs local speech recognition, `< 5 ms` shortcuts, `$0` compiled workflow replays, and native OS accessibility inspection on your machine. Sensitive apps (password managers, banking tabs, incognito windows) trigger automatic Blindfold protection. If a control has no readable label, your configured vision model receives a single RAM-only frame.

[Choose a local or cloud setup](docs/getting-started.md#choose-your-models). Cloud providers can receive task details, including text from your screen. [Read the privacy and safety guide](docs/SECURITY.md).

[Architecture](docs/ARCHITECTURE.md) · [Calibration](docs/CALIBRATION.md) · [Contributing](CONTRIBUTING.md) · [Report a vulnerability](SECURITY.md) · [Changelog](CHANGELOG.md) · [Apache 2.0](LICENSE)
