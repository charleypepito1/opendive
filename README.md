![OpenDive — Control your computer by voice](docs/assets/hero_banner.png)

<p align="center">
  <strong>An open-source alternative to OpenAI Skydive for macOS, Windows and Linux.</strong><br>
  Say what you want to do, or type it when you're somewhere quiet.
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

## Try it

Open the app, finish setup and say **“Search YouTube for lo-fi beats.”** OpenDive can build that search directly on your computer. Try **“Open GitHub”** or **“Switch to Brave”** if Brave is running.

For a task with more steps, try **“Open Discord and answer Alex.”** With a planner configured, OpenDive can read the conversation and draft a reply. Review the text on the approval card, edit it or cancel.

<p align="center">
  <img src="docs/assets/hud_orb_listening.png" width="460" alt="Voice command to open Discord and answer Alex"><br>
  <img src="docs/assets/hud_permission_card.png" width="460" alt="A Discord reply with Edit, Cancel and approval controls">
</p>

## How much stays on your computer?

OpenDive can recognize speech locally and handle shortcuts without calling a language model. For other tasks, it can read app controls and browser elements. If it needs a screenshot, your configured vision model can receive it.

[Choose a local or cloud setup](docs/getting-started.md#choose-your-models). Cloud providers can receive task details, including text from your screen. [Read the privacy and safety guide](docs/SECURITY.md).

[Architecture](docs/ARCHITECTURE.md) · [Calibration](docs/CALIBRATION.md) · [Contributing](CONTRIBUTING.md) · [Report a vulnerability](SECURITY.md) · [Changelog](CHANGELOG.md) · [Apache 2.0](LICENSE)
