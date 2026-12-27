# Getting started with OpenDive

[Download the desktop app](../README.md#download) or [build from source](#build-from-source). The packaged app includes the desktop overlay and the background service. You can skip the Python and Rust setup.

## Verify your download

Get the installer and [SHA256SUMS.txt](https://github.com/charleypepito1/opendive/releases/latest/download/SHA256SUMS.txt) from the [same release](https://github.com/charleypepito1/opendive/releases/latest). Compare the full hash for your filename before opening it. A mismatch means you should discard the file. A matching hash checks file integrity. It doesn't verify the publisher's identity.

| Platform | Installer | Calculate the SHA-256 hash in your downloads folder |
| --- | --- | --- |
| Apple Silicon | [.dmg](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.dmg) | `shasum -a 256 OpenDive-macos-arm64.dmg` |
| Windows x64 | [.exe](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64-setup.exe) | `Get-FileHash .\OpenDive-windows-x64-setup.exe -Algorithm SHA256` |
| Linux x64 | [.deb](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.deb) | `sha256sum OpenDive-linux-x64.deb` |

Prefer an archive? Download the [Mac app](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-macos-arm64.app.tar.gz), [Windows ZIP](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-windows-x64.zip) or [Linux tarball](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-linux-x64.tar.gz). Use its filename in the verification command.

## First launch

1. Open the disk image and drag OpenDive to Applications on macOS. On Windows, run the installer. On Debian-based Linux, open the package with your software installer.
2. Launch OpenDive and follow setup. On macOS, review the requests for Accessibility, Screen Recording, Input Monitoring and Microphone access.
3. Try typing **“Open YouTube”** first. Then use the microphone to say **“Search YouTube for lo-fi beats.”** If typing works but speech doesn't, check the input device and microphone permission.
4. For direct access to browser controls, unzip the optional [browser extension](https://github.com/charleypepito1/opendive/releases/latest/download/OpenDive-browser-extension.zip). In Chrome or Brave, open Extensions, enable Developer mode, choose **Load unpacked** and select the folder containing `manifest.json`.

## Choose your models

Simple shortcuts can run directly. Tasks that need reasoning or visual interpretation depend on the models you configure. Check the [example configuration](../config.example.toml) for provider settings.

| Profile | When to use it |
| --- | --- |
| `free_hybrid` | Local audio with hosted services for some requests. Provider limits apply. |
| `paid_hybrid` | Local audio with paid hosted models. |
| `local_8gb` or `local_16gb` | Run models on your computer. Pick the profile for your available memory and configure the local model servers. |

A local model still needs network access for tasks like searching the web. With a hosted model, task text and screenshots can leave your computer. Review [security and privacy](SECURITY.md) before using sensitive apps.

## Personalize replies

In Writing Voice, add up to 15 examples of messages you've written. Choose examples that show how you greet people, how much detail you give and how you sign off. Leave out sensitive information. Check the recipient and wording before approving a send.

![Writing Voice setup with sample messages](assets/setup_writing_voice.png)

## Check your setup

Run the local preflight check without calling any cloud model:

```bash
# Machine-readable JSON report (check "healthy": true and each check status)
uv run opendive doctor --json

# Also probe local Ollama/LM Studio and vision readiness
uv run opendive doctor --ping
```

### Troubleshooting & macOS post-update permissions

| Symptom | Fix |
| :--- | :--- |
| **macOS permissions look ON after updating `OpenDive.app`, but `doctor` warns** | Replacing an unsigned/ad-hoc `.app` invalidates the old macOS TCC entry. Open **System Settings > Privacy & Security**, select **OpenDive** under **Accessibility**, **Screen & System Audio Recording**, and **Input Monitoring**, remove the stale entry with **`-`**, click **`+`** to re-add `/Applications/OpenDive.app`, and relaunch. |
| **macOS says OpenDive is damaged or from an unidentified developer** | Clear quarantine once after verifying `SHA256SUMS.txt`: `xattr -dr com.apple.quarantine /Applications/OpenDive.app`. |
| **Typing works, voice does not respond** | Check Microphone permission in OS privacy settings, run `uv run opendive doctor --json`, and verify the active input device in Setup -> Voice & mic. |
| **Browser commands fall back to screenshots** | Confirm the optional Turbo Browser Extension is loaded in Brave/Chrome (`Load unpacked`) and shows connected on `127.0.0.1`. |

## Build from source

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/). The native overlay also requires Rust and the Tauri build dependencies for your platform. Optional Playwright browser automation requires Node.js.

```sh
git clone https://github.com/charleypepito1/opendive.git
cd opendive
uv sync
uv run opendive exec "search youtube for lo-fi beats" --dry-run --json
```

The dry run prints the proposed search without opening the browser. For voice control, download the models for your chosen profile and check the setup.

```sh
uv run python scripts/download_models.py --profile free_hybrid
uv run opendive doctor
```

| Platform | Start from the repository root |
| --- | --- |
| macOS | `bash scripts/macos_install_app.sh` builds and installs the app |
| Windows PowerShell | `.\scripts\launch_opendive.ps1 -Rebuild` builds and starts the overlay |
| Linux | `uv run opendive run --headless` starts the service without the overlay |

For command options, run `uv run opendive --help`. See [calibration](CALIBRATION.md) for clap detection and router tuning, [example macros](../macros.example.toml) for shortcuts and [contributing](../CONTRIBUTING.md) for the development checks.
