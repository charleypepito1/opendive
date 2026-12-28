# AGENTS.md

Canonical map for contributors and AI coding agents working in `opendive`.
Keep this file concise (<=120 lines); deep specifications live in `docs/SPEC.md` and `docs/ARCHITECTURE.md`.

## Fast Verification Gates

- **Single gate:** `make check` (`ruff check`, `pyright`, `pytest`, file-size ratchet, license hygiene audit, schema sync check).
- **Regenerate WS JSON Schema:** `make schema` (exports `schemas/ws_events.schema.json` from `packages/shared_protocol`).
- **Bootstrap env:** `uv sync` (Python 3.12+ workspace; zero `torch`, zero `transformers`, zero `scipy` in audio core).

## Repository Map

| Path | Owns |
|---|---|
| `packages/shared_protocol/` | Frozen Pydantic v2 contracts (`events.py`, `systemone.py`, `actions.py`, `config.py`) + JSON Schema export |
| `packages/os_adapters/` | Cross-platform OS adapters (`macos.py`, `windows.py`, `linux.py`) + `rapidfuzz` app index (`app_index.py`) |
| `packages/audio_engine/` | Full-duplex `sounddevice` + split `pywebrtc-audio` AEC3/NS + 1D YAMNet clap FSM + Silero/Smart Turn v3.2/Moonshine `.ort` + direct ONNX Kokoro-82M `int8` |
| `packages/router_safety/` | Tier-0 fast-path, `/v1/systemone` multi-provider router, confidence+margin gate, Green/Yellow/Red policy, blindfold, state machine |
| `packages/mcp_agents/` | Persistent `ocu mcp` & `@playwright/mcp --no-webmcp` supervisor, AX pruner (`<=1,500` tok), planner LLM, Tier-3A/3B vision, `mouse_guard` |
| `packages/daemon/` | CLI (`exec`, `run`, `doctor`, `setup`, `bench`, `calibrate-clap`, `calibrate-router`), authenticated loopback WS server, stdin-EOF watchdog, telemetry |
| `apps/overlay-tauri/` | Two-window `tauri-nspanel` v2.1 shell (`overlay-canvas` + `hud-pill`) + 8-state `ui/mock_player.html` |
| `apps/browser-extension/` | Chrome/Brave MV3 Turbo Browser Bridge extension (DOM snapshot, click/type, tabs, Blindfold scrubbing) |
| `schemas/` | Auto-exported `ws_events.schema.json` (do not hand-edit; run `make schema`) |
| `scripts/` | SHA256-pinned `download_models.py`, mechanical ratchets (`check_sizes.py`, `check_licenses.py`), `macos_self_sign.sh` |
| `tests/` | Isolated unit suites (`HOME` / `OPENDIVE_CACHE_DIR` temp-isolated, ephemeral `port=0`), fixtures, eval harness |

## Hard Engineering Invariants (Gate S Verified)

1. **Modularity:** Keep every source file `<= 450` lines (hard fail `> 700` lines, enforced by `scripts/check_sizes.py`).
2. **Permissive licenses ONLY:** Apache-2.0 / MIT / BSD only (`scripts/check_licenses.py`). **NEVER** add `torch`, `transformers`, `scipy` (audio RSS +82 MB), `kokoro-onnx` (pulls GPLv3+ `phonemizer` + `espeakng-loader`), AGPL, CPML, or CC-BY-NC deps/weights.
3. **Audio split & RSS (`<= 750 MiB` on 8 GB M1):**
   - Stage 1 pre-fork = `pywebrtc_audio.AudioProcessor(echo_cancellation=True, high_pass_filter=True, noise_suppression=False, auto_gain_control=False, stream_delay_ms=75)` on 1-D `(160,)` `indata[:, 0]`. NS+AGC2 runs in Branch B only.
   - All ORT sessions use `intra_op_num_threads=1, inter_op_num_threads=1, enable_cpu_mem_arena=False`.
   - Pin `bragigmbh/yamnet-onnx` 1D `[15600]` (`sess.run(["scores"], ...)` - `outputs[2]`), `quiet_window_ms=220`, `+5 dB` rising-edge guard, 2-phase `-10 ms` stride-2 recovery, exclude `Slap, smack (461)`.
   - Pin `silero_vad.onnx` v6.3 (64-sample rolling context -> `[1, 576]`), `smart-turn-v3.2-cpu.onnx` int8 (right-aligned/left-padded 8 s `[1, 80, 800]`, output already sigmoid-activated), `moonshine-voice` `ModelArch.SMALL_STREAMING` `.ort` (`keyterm_boost="2.0"`), and direct ORT Apache-2.0 `kokoro-v1.0.int8.onnx` (88 MiB).
4. **System-1 & Safety:** Always send `"criteria"` (`<= 20` choices + `"other_or_unclear"`). Gate on parser-derived `top1_prob` and `margin` (never raw chance-adjusted `confidence`). Normalize `score.probabilities` from both `dict[str, float]` and `list[float]`. Evaluate `risk_level` independently of `intent == "other_or_unclear"`. Local `llama-server` uses `-np 5 -c 2048 -cram 0`.
5. **MCP & OS Hygiene:** Launch `ocu mcp` with `OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS` unset, `OPEN_COMPUTER_USE_DISABLE_APP_AGENT_PROXY=1`, `OPEN_COMPUTER_USE_VISUAL_CURSOR=0`. Launch `@playwright/mcp --no-webmcp` (`managed` default), deny `browser_run_code_unsafe`. Check `CGPreflightListenEventAccess()` directly on macOS 26 for `2×Esc`. Use `start_new_session=True` + `os.killpg` on stdin-EOF (`< 500 ms`, `0` orphans).
6. **Zero secrets or personal data:** Never commit live keys, personal paths, or raw recordings. Tests must never touch real `HOME`, real user configs, or fixed ports.
