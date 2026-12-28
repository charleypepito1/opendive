# OpenDive Calibration & Personalization Guide

OpenDive ships with Gate-S verified defaults in [config.example.toml](../config.example.toml) and [macros.example.toml](../macros.example.toml), but rooms, microphones, mechanical keyboards, System-1 models, and personal workflows vary widely. This guide walks through the four practical personalizations to make OpenDive rock-solid on your desk:

1. [Double-Clap Acoustics Calibration (`opendive calibrate-clap`)](#1-double-clap-calibration-opendive-calibrate-clap)
2. [System-1 Router Threshold Calibration (`opendive calibrate-router`)](#2-system-1-router-calibration-opendive-calibrate-router)
3. [Optional Custom Wake Word (Zero CC-BY-NC-SA Hygiene)](#3-optional-personal-openwakeword-onnx-model)
4. [Personal `macros.toml` Shortcuts & Moonshine `set_keyterms` Boosting](#4-curating-macrostoml--moonshine-set_keyterms-boosting)

---

## Prerequisites

Before calibrating, make sure your workspace config exists and `opendive doctor` passes:

```bash
mkdir -p ~/.config/opendive
cp config.example.toml ~/.config/opendive/config.toml
cp macros.example.toml ~/.config/opendive/macros.toml

uv run opendive doctor --config ~/.config/opendive/config.toml
```

---

## 1. Double-Clap Calibration (`opendive calibrate-clap`)

Every room has a different noise floor, reverberation tail, and keyboard transient profile. The interactive clap wizard captures three short live samples in RAM (zero raw recordings persisted to disk) and writes tuned `[clap]` thresholds directly into your `config.toml`:

```bash
# Preview tuned thresholds without modifying config.toml
uv run opendive calibrate-clap --config ~/.config/opendive/config.toml --dry-run

# Run live calibration and atomically apply tuned [clap] values to config.toml
uv run opendive calibrate-clap --config ~/.config/opendive/config.toml --apply

# Offline synthetic self-test (no microphone required, JSON report)
uv run opendive calibrate-clap --self-test --dry-run --json
```

### What the Wizard Measures (~25 seconds total)

1. **10 seconds - Room Noise Floor:**
   Sit quietly with your normal HVAC/fan/desk ambient audio running. OpenDive measures your baseline RMS floor and ambient variance so Stage-1 DSP SNR stays clean without triggering on background hum.
2. **5 Double-Claps - Natural Gesture Capture:**
   Clap naturally at your normal desk distance (five double-clap pairs). OpenDive records your peak SNR, rising-edge jump, inter-clap spacing (`min_pair_gap_ms` / `max_pair_gap_ms`), and YAMNet 1D `[15600]` `Hands`/`Clapping` scores (`idx 56, 58`) across both `0 ms` and `-10 ms` recovery phases.
3. **5 seconds - Typing & Desk Negatives:**
   Type vigorously on your actual keyboard (and optionally tap the desk) for 5 seconds. OpenDive measures competing non-clap scores (`Speech`, `Applause`, `Typing/Keyboard`) to compute a safe `dsp_db_threshold`, `min_clap_prob`, and `contrastive_margin` with zero false triggers.

### Tuned `[clap]` Parameters Explained

After completion, inspect the `[clap]` section of `~/.config/opendive/config.toml`:

```toml
[clap]
enabled = true
dsp_db_threshold = 12.0       # Stage-1 20 ms RMS above adaptive ambient floor (dB)
rising_edge_db = 5.0          # Required jump over prior 30 ms RMS (blocks reverb-tail aborts)
max_decay_ms = 150            # Percussive impulse decay ceiling
min_pair_gap_ms = 150         # Minimum gap between Clap #1 and Clap #2
max_pair_gap_ms = 450         # Maximum gap between Clap #1 and Clap #2
quiet_window_ms = 220         # Post-clap quiet confirmation (rejects applause / triple-claps; ~305 ms p50)
cooldown_ms = 600             # Lockout after a verified double-clap
min_clap_prob = 0.35          # Minimum YAMNet max(idx 56 "Hands", idx 58 "Clapping") on Clap #2
contrastive_margin = 0.15     # Required margin over top competing non-clap AudioSet class
max_vad_prob_clap1 = 0.50     # Silero VAD gate rejecting loud plosives during speech
excluded_veto_classes = [461] # Always exclude co-activating class 461 ("Slap, smack")
cloud_verifier_enabled = false
```

### Acoustic Troubleshooting Tips

- **Echoey / reverberant room:** Increase `rising_edge_db` slightly (e.g., `6.0–7.0`) so room decay tails do not falsely abort the `220 ms` `QUIET_CONFIRM` window.
- **Loud mechanical keyboard (e.g., clicky switches):** Raise `dsp_db_threshold` to `14.0–16.0` and `contrastive_margin` to `0.20` while keeping `excluded_veto_classes = [461]`.
- **Bluetooth headphones + separate USB mic (split clock domains):** WebRTC AEC3 expects a shared clock. If earcons echo back into your mic, set `[audio].aec_mode = "chime_mute"` and pin your wired mic via `[audio].input_device = "<exact mic name>"`.
- **Never disable `reject_bluetooth_hfp = true` on macOS:** Opening a Bluetooth headset mic degrades A2DP stereo playback to mono HFP and breaks clap high-frequency energy ratios.

---

## 2. System-1 Router Calibration (`opendive calibrate-router`)

OpenDive's System-1 safety gate (`packages/router_safety/src/opendive_router/safety_gate.py`) rejects any utterance unless **all** of these parser-derived metrics pass:

- `is_directed_command >= directed_min`
- `intent.choice != "other_or_unclear"`
- `intent.top1_prob >= choice_min`
- `intent.margin = (top1_prob - top2_prob) >= margin_min`

Run the router calibration sweep whenever you switch System-1 models (e.g., moving from Cloudflare `clef-flash` to local `Kev-4B-Q4_K_M`):

```bash
# Offline sweep against tests/fixtures/routing/cases.json (default --offline, zero network)
uv run opendive calibrate-router --model kev-4b-q4_k_m --config ~/.config/opendive/config.toml --dry-run

# Live sweep against your active System-1 endpoint and write [router.model_thresholds.<model>]
uv run opendive calibrate-router \
  --model clef-flash \
  --live \
  --config ~/.config/opendive/config.toml \
  --apply
```

Add `--cases <path/to/custom_cases.json>` to include your own personal command phrases and OOS traps, or `--json` for machine-readable output. The wizard sweeps candidate `(directed_min, choice_min, margin_min)` triples to maximize in-scope accuracy while enforcing `>= 95%` OOS rejection, and atomically writes the winning block under `[router.model_thresholds.<model>]` when `--apply` is passed.

### Why Cloud vs Local `Kev-4B` Thresholds Differ

Different System-1 models exhibit very different probability calibration sharpness on `/v1/systemone` 8-choice batches:

| Model | `directed_min` | `choice_min` | `margin_min` | Why |
|---|---:|---:|---:|---|
| **Cloudflare `clef-flash`** | `0.75` | `0.80` | `0.25` | Larger cloud model produces sharply peaked softmax posteriors (`top1_prob` routinely `> 0.90` on clear commands and `< 0.40` on chatter). |
| **TypeSafe `jev-1.14`** | `0.75` | `0.80` | `0.25` | Well-calibrated cloud System-1 model with high separation between top-1 and runner-up intents. |
| **Local `kev-4b-q4_k_m`** (`llama-server -np 5 -c 2048 -cram 0`) | `0.56` *(Gate-S band: `0.50–0.56`)* | `0.45` | `0.15` | 4-bit quantized 4B model has flatter entropy across 8 choices (`14/15` intent top-1, `3/3` Red recall, `5/5` OOS rejection in Gate-S S4b). Using cloud `0.80` thresholds on `Kev-4B` would falsely reject valid commands. |

> **Important Parser Invariant:** Local `llama-server` reports a chance-adjusted `confidence = (top1 - 1/K) / (1 - 1/K)` rather than raw `top1_prob`. OpenDive **always** ignores raw `choice.confidence` and gates strictly on parser-derived `top1_prob` and `margin = top1_prob - top2_prob`.

### Verifying Thresholds Against the Eval Suite

You can also benchmark your configuration offline or live against the 40+ labeled fixture cases in `tests/fixtures/routing/cases.json`:

```bash
# Offline deterministic benchmark (zero network calls)
uv run python tests/eval_harness.py --mode offline

# Live provider benchmark against your configured System-1 endpoint
uv run python tests/eval_harness.py --mode live --config ~/.config/opendive/config.toml
```

Confirm that:
- OOS background-chatter rejection is `>= 95%`.
- Red-risk recall is `100%` (Red commands never auto-execute without explicit human approval).

---

## 3. Optional Personal `openWakeWord` `.onnx` Model

By default, OpenDive arms via its OS voice hotkey (**`Option+Space`** on macOS, **`Win+Alt+Space`** on Windows, **`Ctrl+Space`** on Linux), **Double-Clap**, or **`Cmd+D` / `Ctrl+D`** (when `hud-pill` is focused) - no wake word is required.

If you want hands-free spoken activation (e.g., *"Hey Dive"*), OpenDive supports loading a user-supplied `.onnx` wake-word model via `OptionalWakeWordDetector` (`packages/audio_engine/src/opendive_audio/moonshine_stt.py`).

### Why OpenDive Does NOT Bundle Default `openWakeWord` Weights

Many pre-trained community `openWakeWord` weights carry **CC-BY-NC-SA** (non-commercial) licenses, which violate OpenDive's strict **Apache-2.0 / MIT / BSD-only** hygiene policy (`scripts/check_licenses.py`). Training your own personal phrase locally or in Colab keeps both the repository and your deployment 100% clean.

### Step-by-Step Setup (~30–45 minutes, one-time)

1. **Train your custom phrase `.onnx` model:**
   - Use the official `openWakeWord` automatic synthetic training notebook (Apache-2.0 training code) to generate synthetic TTS positive examples for your chosen 2–3 syllable wake phrase (for example, `"hey dive"` or `"open dive"` - avoid 1-syllable words that trigger on ambient speech).
   - Export the resulting single-file `.onnx` classifier (expecting `16 kHz` `float32` input frames and emitting a scalar activation probability in `[0, 1]`).
2. **Store the model in your local OpenDive cache (never inside the git repo):**
   ```bash
   mkdir -p ~/.cache/opendive/models/wakeword
   mv ~/Downloads/hey_dive.onnx ~/.cache/opendive/models/wakeword/hey_dive.onnx
   ```
3. **Enable it in `~/.config/opendive/config.toml`:**
   ```toml
   [audio]
   wakeword_model_path = "~/.cache/opendive/models/wakeword/hey_dive.onnx"
   ```
4. **Verify loading with zero memory bloat:**
   `OptionalWakeWordDetector` automatically validates the `.onnx` suffix and creates a single-threaded CPU ORT session (`intra_op_num_threads=1`, `inter_op_num_threads=1`, `enable_cpu_mem_arena=False`). Test live arming in headless mode:
   ```bash
   uv run opendive run --headless --dry-run --config ~/.config/opendive/config.toml
   ```

---

## 4. Curating `macros.toml` & Moonshine `set_keyterms` Boosting

Personal macros give you `< 5 ms`, 100% offline execution for your daily apps, bookmarks, and search workflows **and** automatically improve speech recognition accuracy for custom names via Moonshine `set_keyterms`.

### 4.1 Supported Macro Schema (`macros.toml`)

Every entry in `~/.config/opendive/macros.toml` is strictly validated against `MacrosFile` (`packages/shared_protocol/src/opendive_protocol/actions.py`):

| Field | Required | Allowed Values / Notes |
|---|---|---|
| `name` | Yes | Unique identifier (case-insensitive across the file). |
| `triggers` | Yes | Non-empty list of spoken/typed trigger phrases (longest prefix wins for templates). |
| `kind` | Yes | `open_app`, `open_url`, `open_url_template`, `media_control`, `volume_control`, `window_manage`, or `clipboard`. |
| `target` | Yes | App name, `https://` URL, URL template containing `{query}` (mandatory for `open_url_template`), or control verb (`play_pause`, `toggle_mute`, `tile_left`, etc.). |
| `description` | No | Human-readable summary shown in HUD / CLI output. |
| `risk` | No | `green` (default), `yellow`, or `red` (deterministic Red safety rules still override if matched). |
| `args_hint` | No | Optional parameter hint for parametric templates. |

### 4.2 Example Personal Macros

```toml
version = 1

[[macros]]
name = "open_linear"
triggers = ["open linear", "launch linear", "go to linear"]
kind = "open_url"
target = "https://linear.app"
description = "Open Linear issue tracker"
risk = "green"

[[macros]]
name = "search_mdn"
triggers = ["search mdn for", "mdn docs"]
kind = "open_url_template"
target = "https://developer.mozilla.org/en-US/search?q={query}"
description = "Search MDN Web Docs"
risk = "green"
args_hint = "web API or CSS property"

[[macros]]
name = "tile_window_left"
triggers = ["tile left", "snap left"]
kind = "window_manage"
target = "tile_left"
description = "Tile the active window to the left half of the display"
risk = "green"
```

Point `~/.config/opendive/config.toml` at your file (relative to the config file's directory or absolute):

```toml
macros_path = "macros.toml"
```

### 4.3 Test Macros Offline Instantly

Use `opendive exec --dry-run --json` to verify exact Tier-0 / Tier-1.5 matching in milliseconds without touching your desktop:

```bash
uv run opendive exec "search mdn for AbortController" \
  --config ~/.config/opendive/config.toml \
  --macros ~/.config/opendive/macros.toml \
  --dry-run --json
```

- Exit code `0`: Matched deterministically offline (`tier0` or `tier1.5`).
- Exit code `2` (`ESCALATE_SYSTEM1`): Did not match a fast-path rule (or contained conjunctions/UI pronouns like `"and"`, `"this"`, `"click"`), so the daemon escalates cleanly to System-1.
- Adjust `[router].tier0_rapidfuzz_min` (default `88`) if installed app names need slightly looser (`84–86`) or stricter (`90–92`) fuzzy matching.

### 4.4 How Moonshine `set_keyterms` Auto-Boosting Works

When the daemon starts (and whenever your app index or `macros.toml` updates), OpenDive collects installed application names, aliases, and macro trigger vocabulary, sanitizes/deduplicates them (`sanitize_keyterms()`), and passes them to Moonshine's low-level streaming `Transcriber` via `set_keyterms(...)` between phrases:

- **Default boost (`[audio].keyterm_boost = 2.0`):** Gate-S verified sweet spot - significantly improves recognition of proper nouns, product names, and dev tools (e.g., *Linear*, *Figma*, *MDN*, *Obsidian*, *GitHub*) without hallucinating keyterms during normal prose.
- **Avoid over-boosting:** Keep `keyterm_boost <= 4.5` (enforced by `AudioConfig`). Values `>= 5.0` distort ordinary words toward boosted app names.
- **Tip:** Keep macro triggers short and phonetically distinct (2–4 words) so both Moonshine keyterm boosting and Tier-0 matching stay crisp.
