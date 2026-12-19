# OpenDive - At-Home Testing & Fresh-Chat Handoff

**Status:** Phases 0–6 complete and committed on `main` (`make check` passing: 280/280 unit & contract tests, `ruff`, `pyright`, size/license/schema ratchets green).

Start any fresh chat by pointing it at `AGENTS.md` and this file (`docs/HANDOFF.md`).

---

## What Is Already Verified

- **Spikes S1–S5 (Gate S):** Passed on Apple M1 (8 GB, macOS 26.4.1); all empirical discoveries are locked into `docs/SPEC.md` and enforced in code.
- **Python Workspace (`packages/*`):** Full-duplex `sounddevice` + CoreAudio Bluetooth HFP guard/watchdog, split `pywebrtc-audio` AEC3 (Branch A) / NS+AGC2 (Branch B), 1D `[15600]` YAMNet clap FSM, zero-torch `Silero VAD` + `Smart Turn v3.2` int8 + `Moonshine .ort`, direct ORT zero-GPL Kokoro-82M `int8`, Tier-0/1/1.5 OS adapters (macOS/Win/Linux), multi-provider `/v1/systemone` router + safety gate + blindfold, supervised `ocu mcp` + `@playwright/mcp --no-webmcp`, AX pruner (`<= 1,500` tok), Tier-2 planner failover, Tier-3A square `1024x1024` letterbox grounding (`<= 2 px`) + Tier-3B `$0.00`-default burst, `mouse_guard`, authenticated loopback WS server + stdin-EOF `< 500 ms` watchdog, `doctor`, `calibrate-clap`, and `calibrate-router`.
- **Two-Window Overlay (`apps/overlay-tauri/`):** `tauri-nspanel` v2.1 Rust shell (`src-tauri/`), Skydive-grade `hud-pill` + `overlay-canvas` UI (`ui/`), preserved 8-state `ui/mock_player.html`, and `scripts/macos_self_sign.sh`.

## What Remains to Run Live at Home

1. **Quick Sanity Check:**
   ```bash
   cd ~/opendive
   make check
   uv run opendive doctor
   ```

2. **Download Pinned Local Audio Models (~260 MiB into `~/.cache/opendive/models`):**
   ```bash
   uv run python scripts/download_models.py --profile free_hybrid
   ```

3. **Preview Overlay UI Immediately (No Rust Needed Yet):**
   Open `apps/overlay-tauri/ui/mock_player.html` in a browser to inspect all 8 protocol states, or launch the live WS sidecar:
   ```bash
   uv run opendive run --ws --port 0 --no-audio --dry-run
   ```

4. **Build, Self-Sign & Run Spike S6 on the Real Tauri `.app` (Requires Rust):**
   - Install Rust if not yet installed (`rustup`):
     ```bash
     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
     ```
   - Build the `.app` bundle (never judge Fullscreen Space / TCC behavior in `tauri dev` - see `tauri-apps/tauri#5566`):
     ```bash
     cd ~/opendive/apps/overlay-tauri/src-tauri && cargo tauri build --bundles app
     ```
   - Create persistent Keychain cert once and sign the `.app`:
     ```bash
     cd ~/opendive
     ./scripts/macos_self_sign.sh --create-cert
     ./scripts/macos_self_sign.sh apps/overlay-tauri/src-tauri/target/release/bundle/macos/OpenDive.app
     ```
   - Grant macOS TCC permissions once to the signed `.app` (and confirm with `uv run opendive doctor`):
     - **Accessibility**
     - **Screen & System Audio Recording**
     - **Input Monitoring** (required for passive listen-only `2xEsc` & physical mouse override)
   - Verify **Spike S6** live: float `overlay-canvas` + `hud-pill` over a macOS Fullscreen Space without focus theft, confirm `Ctrl+Space` is the only global hotkey, confirm `Cmd+D` stays scoped to `hud-pill`, and confirm force-quitting `.app` leaves zero orphan Python/MCP processes.

5. **Optional Tier-2 Native MCP Tooling:**
   ```bash
   npm install -g open-computer-use
   ```
   (`@playwright/mcp` runs on-demand via `npx` in zero-setup `managed` mode by default.)

6. **Personal Room & Workflow Calibration (5–15 min):**
   - Copy `config.example.toml` → `config.toml` and `macros.example.toml` → `macros.toml`.
   - Run real-mic double-clap calibration:
     ```bash
     uv run opendive calibrate-clap --config config.toml --apply
     ```
   - Optional: add API keys (Cloudflare Workers AI / Groq / OpenRouter) or start local `llama-server` (`Kev-4B-Q4_K_M` with `-np 5 -c 2048 -cram 0`) and run:
     ```bash
     uv run opendive calibrate-router --live --config config.toml --apply
     ```
   - Live headless mic smoke test:
     ```bash
     uv run opendive run --headless --config config.toml --macros macros.toml --latency-log /tmp/opendive-latency.jsonl
     ```
