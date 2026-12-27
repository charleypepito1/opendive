# Benchmarks

Every number below was measured on a real **2020 Apple M1 MacBook (8 GB unified RAM, 0 external GPUs)** running macOS, with the exact method, model, and caveats stated plainly. Newer Apple Silicon (M2/M3/M4) and Windows/Linux RTX PCs push local routing, pixel matching, and desktop execution even faster.

## Summary (2020 Apple M1, 8 GB, 0 GPUs)

| Benchmark | Path / Feature | Measured Result | Model & Cost |
| :--- | :--- | :--- | :--- |
| **Human Benchmark Aim Trainer (30 targets)** | Learn-Once Local Pixel Memory (`icon_cache.py`) | **`212 ms` official avg** (`30/30` in `7.24 s`, `~283` clicks/min, `20.8 ms` median local match) | 1 Gemini Helium call for Target #1, then **30 local matches (`$0`, `0` LLM calls)** |
| **Human Benchmark Chimp Test (7 levels)** | Incremental SSE Streaming Vision (`streaming_actions.py`) | **`7/7` levels (`49/49` clicks, `0` strikes)**, reaching `NUMBERS 11`; Step 1 fired **`733 - 1,509 ms` early** | Gemini Helium SSE (`1` frame/level, `0` DOM cheats) |
| **4-Step Multi-Field Form (TTFA)** | Incremental SSE Streaming vs Full-Batch Wait | **`2,193 ms` vs `3,247 ms`** (`-1,054 ms` / **`32.5%` faster** to first action, 3 warm trials) | Gemini Helium SSE (`:streamGenerateContent?alt=sse`) |
| **Repeat Multi-Step Workflow** | Learn-Once Workflow Compiler (`workflow_compiler.py`) | **`0.39 ms` dispatch overhead** across native desktop + browser with live Vision self-heal | **`0` LLM calls (`$0`)** after Run #1 |
| **Local Voice Shortcuts** | Warm On-Device Apple Speech + Tier-0 Planner | **`61 ms` median** (`30/30` correct plans across 3 clips, `p95 428 ms`, `max 453 ms`) | Local CPU only (`$0`) |

---

## 1. Aim Trainer: Traditional Cloud VLM vs OpenDive Learn-Once Pixel Memory

- **Task:** Official [Human Benchmark Aim Trainer](https://humanbenchmark.com/tests/aim) (click 30 moving bullseye targets as fast as possible).
- **Zero cheats:** No DOM coordinate inspection, no hardcoded RGB color filter, no PyTorch, and no multi-gigabyte local VLM download.
- **How OpenDive runs it:**
  1. Target #1 is located once by `gemini:gemini-helium` Vision (`1,843 ms`), which saves a `48x48` grayscale patch into OpenDive's pure-NumPy `icon_cache.py` (unsigned Sobel gradient magnitude + contrast-polarity-invariant double-angle orientation).
  2. All 30 remaining targets are relocated locally on the M1 CPU (`20.8 ms` median match, `46.4 ms` median end-to-end frame-to-click loop) with `0` LLM calls (`$0`).
  3. **Official score displayed by `humanbenchmark.com/tests/aim`:** **`212 ms`** average time per target (`7.24 s` total for 30 targets, `~283` clicks/min).
- **Side-by-side baseline:** Running the exact same `gemini:gemini-helium` model in a traditional screenshot -> cloud-VLM -> click loop clicks `~4` targets in the same time window OpenDive finishes all `30/30`.

![Traditional Cloud VLM vs OpenDive Learn-Once Aim Trainer (1x real-time)](assets/vs_aim_trainer.gif)

---

## 2. Chimp Test: Streaming SSE Actions (Early Step 1 Execution)

- **Task:** Official [Human Benchmark Chimp Test](https://humanbenchmark.com/tests/chimp) (after clicking tile `1`, all remaining numbers turn into blank white squares and must be clicked in order from memory).
- **Zero cheats:** Pure `1024x1024` single-frame JPEG screenshot per level, zero DOM peeking.
- **Measured live take (`gemini:gemini-helium` over `:streamGenerateContent?alt=sse`, `v1.1.1`):**

| Level | Tiles | SSE Step 1 Fired | Full Batch Close | Saved via SSE | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 4 | `1,916 ms` | `3,044 ms` | `1,128 ms` | Cleared |
| 2 | 5 | `2,960 ms` | `3,693 ms` | `733 ms` | Cleared |
| 3 | 6 | `2,975 ms` | `3,822 ms` | `847 ms` | Cleared |
| 4 | 7 | `1,698 ms` | `2,839 ms` | `1,141 ms` | Cleared |
| 5 | 8 | `1,687 ms` | `2,955 ms` | `1,268 ms` | Cleared |
| 6 | 9 | `2,759 ms` | `4,106 ms` | `1,348 ms` | Cleared |
| 7 | 10 | `2,231 ms` | `3,741 ms` | `1,509 ms` | Cleared (`NUMBERS 11`, `0/3` strikes) |

![OpenDive v1.1.1 live Chimp Test 7/7 levels (1x real-time)](assets/live_chimp_m1.gif)

---

## 3. Live 4-Step SSE TTFA & Learn-Once `$0` Replay

- **Task:** 4-field fictional intake form planned live by `gemini:gemini-helium` (3 warm trials after 1 warmup, `99256f4` / `v1.1.1`).
  - Trial 1: `1,729 ms` vs `2,332 ms` (`-603 ms`)
  - Trial 2: `2,428 ms` vs `3,661 ms` (`-1,233 ms`)
  - Trial 3: `2,423 ms` vs `3,749 ms` (`-1,325 ms`)
  - **3-trial warm average:** `2,193 ms` vs `3,247 ms` (`-1,054 ms` / **`32.5%` faster to first action**).
- **Safety guarantee:** If Step 1 hits a RED confirmation gate, Blindfold app, abort, or drift, OpenDive cancels the remaining SSE stream immediately.
- **Learn-Once Replay (`ab9e6b2` / `v1.1.1`):** Verified non-destructive multi-step workflows compile locally (`0600`) with parameterized slots and replay on Run #2+ in **`0.39 ms` dispatch overhead** with `0` LLM calls (`$0`), falling back to live Vision with 2-strike auto-quarantine if the UI changes.

## 4. Warm On-Device Voice Shortcuts (Apple M1)

- **Setup:** 30 replays of 3 recorded commands (`Open Spotify`, `Open GitHub`, `Search YouTube for lo-fi beats`) with on-device Apple Speech already warm on a 2020 M1 Mac.
- **Result:** `30/30` correct plans; median **`61 ms`** (`Open Spotify` `48 ms`, `Open GitHub` `54 ms`, `Search YouTube` `65 ms`; overall `p95 428 ms`, `max 453 ms`).
- **Scope note:** Measures audio-end finalization to planned action; excludes microphone capture, end-of-speech silence detection, OS app launch, and network page load.

## Reproduce Locally

```bash
# Run built-in local micro-benchmarks
uv run opendive bench --json

# Check host readiness without calling any cloud model
uv run opendive doctor --json
```
