Title: ‎Gemini - direct access to Google AI

URL Source: https://gemini.google.com/share/dd4e19cae85d81370a8e67f534d2fc26

Published Time: Tue, 06 Oct 2026 18:15:47 GMT

Markdown Content:
## Decoupled System 1 + System 2 Desktop Agents: Architectural Evaluation, 60 Hz Zero-Copy Perception Specification, and Budget-Hardware Execution Blueprint

Treating a local desktop agent as a cloud video-streaming problem inverts how modern operating systems, graphics compositors, and on-device neural accelerators operate. Empirical results through December 2026 show that while OpenAI Skydive - launched December 14, 2026 on GPT-6.1 Terra - reports a 5.5× end-to-end wall-clock speedup on OSWorld 2.1 (~2 minutes per task versus 11 minutes turn-based) by streaming continuous desktop video and raw audio tokens over WebRTC, its underlying task competence remains comparable to turn-based GPT-6.1 Terra (74.2% vendor-reported score at maximum effort) while imposing steep weekly quota ceilings ($4.62/hour effective allowance cost at Default speed and $42.74/hour in Fastest mode), macOS 26 hardware lock-in, and no native Bash or programmatic tool execution at launch. By contrast, decoupled architectures that separate an always-on, event-driven local perception and spatial grounding engine (System 1) from an on-demand reasoning planner and programmatic code router (System 2) - including Simular Agent S3 (62.6%–66.0% single-agent and 72.6% Best-of-N on OSWorld 1.0), CoAct-1 (60.76% OSWorld in 10.15 steps), LocalLSTC (64.7%–73.7% OSWorld and 65.3%–68.5% WindowsAgentArena using local 27B backbones), and high-resolution specialist grounders such as KV-Ground-4B/8B (67.0%–73.2% single-pass and 76.4%–80.5% author-evaluated Zoom-In on ScreenSpot-Pro) - match or surpass monolithic pixel baselines while cutting visual token volume by 41× to 210×.

For an open-source runtime such as OpenDive targeting consumer hardware (8–16 GB RAM, 6–12 GB VRAM, or 16 GB Apple Silicon), replicating Skydive's continuous full-frame video inference locally fails due to prefill bottlenecks, as demonstrated by early turn-based OpenDive tests stalling past 45 seconds per step with a 2B VLM on an RTX 2060 laptop. The viable engineering architecture fuses OS-native zero-copy GPU dirty-rectangle streams (`IDXGIOutputDuplication`, `ScreenCaptureKit``IOSurface`, PipeWire `DMA-BUF` with `SPA_META_VideoDamage`), push-driven accessibility tree deltas, surgical regional OCR (`Windows.Media.Ocr` at 10–41 ms, Apple Vision on the Neural Engine, or DirectML RapidOCR detection at 13.1 ms), and deterministic CPU voice reflexes (Silero VAD plus Moonshine v2 executing routine UI commands in 2–15 ms), waking a 1B–4B local VLM grounder exclusively on padded 448×448 dirty crops (~124–285 ms modeled click latency). Paired with bounded Long-to-Short (L2S) execution commitments and hybrid Code-Plus-GUI routing (`python-pptx`, live Office COM, `Rustwright` CDP), this stack operates either 100% offline at zero marginal token cost on a used 12 GB RTX 3060 or 16 GB Mac mini, or in a privacy-preserving "Local-Eyes + Micro-API" mode (using prompt-cached Claude Haiku 5.5 or DeepSeek V4.1 Flash) for roughly $0.0013–$0.0015 per 20-step task ($0.020–$0.024/hour) - more than 190× cheaper than Skydive Default, subject to rigorous engineering around OS accessibility quirks, canvas-rendered blindness, and unified code-and-GUI safety gates.

## 1. Empirical Evaluation: 2025–2026 Decoupled Planner-Grounder Architectures vs. Monolithic Real-Time Streaming

### 1.1 Benchmark Taxonomy and Decoupled Framework Outcomes

Comparing 2025–2026 computer-use systems requires separating five distinct benchmarks that share the OSWorld and ScreenSpot names. **OSWorld 1.0** (Xie et al., 2024) tests 369 real Ubuntu VM workflows (361 in filtered evaluations) across LibreOffice, VS Code, Chrome, VLC, Thunderbird, and OS file management against a 72.36% human baseline, alongside a curated **OSWorld-Verified** subset. **OSWorld 2.0** (mid-2026) expands task horizon to 108 complex professional workflows averaging 318 tool calls and a 1.6-hour (96-minute) human median completion time under a 500-step cap. **OSWorld 2.1** (late 2026) distinguishes **strict** pass rates (every graded checkpoint satisfied) from **partial-credit** completion ratios, including an 82-task official offline subset run without internet access. **WindowsAgentArena (WAA)** evaluates live multi-app execution inside Windows 11 VMs. Pure spatial localization is isolated by **ScreenSpot-Pro** - 1,581 expert-annotated tasks across 23–26 high-resolution (1440p/4K) professional desktop suites (AutoCAD, SolidWorks, Blender, Vivado, Premiere, MATLAB, Office) where tiny icons occupy minute screen fractions - and **OSWorld-G**, which grades 564 samples across 32 element types on text matching, icon recognition, layout understanding, fine-grained cursor manipulation, and infeasible-instruction refusal (54 negative cases) under both knowledge-dependent (`Original`) and pure localization (`Refined`) prompts.

Synthesizing results across the major 2025–2026 decoupled frameworks exposes clear trade-offs among grounding specialization, test-time scaling, and programmatic bypasses:

| Framework / Model | Architectural Paradigm | Primary Grounding / Parsing Mechanism | ScreenSpot-Pro / OSWorld-G (Orig / Ref) | OSWorld 1.0 / WindowsAgentArena (WAA) | Core Architectural Trade-Off & Production Caveat |
| --- | --- | --- | --- | --- | --- |
| **Simular Agent S2 / S2.5** | Hierarchical Manager–Worker + Experience Memory | Dedicated VLM grounder + subgoal hierarchy | - | 48.8% (S2) / 55.98% (S2.5) OSWorld | Stale subgoals when dynamic UIs mutate mid-plan; high multi-call latency per step. |
| **Simular Agent S3** | Flat dynamic replanner + Sandboxed Code Agent + bBoN Judge | Pure-pixel VLM (`UI-TARS-1.5-7B`); dropped S1's AT-SPI2 tree | - | 62.6% (10-run GPT-5 avg) to 66.0% (README single-run); **72.6%** w/ bBoN (N=10, GPT-5+Opus 4.5); 50.2% / 56.6% WAA | Dropping A11y tree requires 2–4 LLM calls (6–16 s) per click; bBoN multiplies API spend and side effects by 3–10×; raw `exec()` security risk. |
| **LocalLSTC** | Training-free Long-Term Control (LTC) + Short-Term Execution (STE) + Code/API | Local planner (Qwen3.5/3.6/3.8, Gemma-4) + `GTA1-7B` grounder | Uses `GTA1-7B` (50.1%–55.5% SS-Pro) | **49.1%** v1 / **47.6%** v2 (Qwen3.5-9B); **64.7%** / **65.3% WAA** (Qwen3.6-27B); **73.7%** / **68.5% WAA** (Qwen3.8-27B) | Single-completion candidate selection eliminates external judge calls; reduces local cross-step control failures by 16.3–22.0 pp. |
| **CoAct-1** | Tri-agent Orchestrator (`o3`) + Programmer (`o4-mini`) + GUI Operator (`CUA 4o`) | Delegates backend subtasks to Python/Bash interpreter, UI to CUA | - | **60.76%** OSWorld (10.15 avg steps vs 15.22 GTA-1); **52.5%** WAA | GUI Operator consumed 89.2% of evaluation spend ($870.48 vs $105.41 for `o3`+`o4-mini`); gains skew toward scriptable LibreOffice tasks. |
| **GTA1 (7B / 32B)** | Test-Time Scaled Planner (K-sample + MLLM Judge) + GRPO Grounder | Direct click-reward GRPO without CoT thinking; OmniParser data filter | 7B: **50.1%** (Jul) / **55.5%** (Oct) SS-Pro, **55.1% / 67.7%** OSW-G; 32B: **63.6%** SS-Pro | **45.2%** (w/ `o3`, 100 steps vs `o3` alone 22.4%); 63.4% (w/ GPT-5) | Removing CoT from grounder improves speed and accuracy, whereas K-candidate planner sampling scales token cost linearly with K. |
| **Jedi (3B / 7B)** | Decoupled Qwen2.5-VL grounder trained on 4M synthesized UI examples | Multi-perspective icon, React DOM, Figma layout &>2.6M refusal samples | 3B: **36.1%** SS-Pro, **50.9% / 61.0%** OSW-G; 7B: **39.5%** SS-Pro, **54.1% / 63.8%** OSW-G | 3B+4o (15-step): 22.4% / 29.1% WAA; 7B+4o (100-step): 27.0% / 33.7% WAA | Strong negative/refusal grounding and compositional icon semantics, but capped at ~1080p training resolution. |
| **UGround-V1 (2B / 7B / 72B)** | Web-synthesized referring-expression coordinate regression | Autoregressive text `(x, y)` coordinate generation | 2B: **26.6%**, 7B: **31.1%** (16.5% strict), 72B: **34.5%** SS-Pro; 7B: **36.4%** OSW-G | Modular grounder baseline (86.3%–89.4% on regular-res SS-v2) | Illustrates text-coordinate ceiling: scaling 2B to 72B lifts 4K ScreenSpot-Pro by only +7.9 pp due to weak spatial inductive bias. |
| **GUI-Actor + Verifier** | Coordinate-free `<ACTOR>` attention action head + 2B VLM Verifier | Single-pass multi-patch spatial attention (~20M–100M head) + top-20 marker verification | 2B: **36.7%** (**41.8%** +Ver); 3B: **42.2%** (**50.98%** +ACC); 7B: **44.6%** SS-Pro | 12.2% on OS-World-W (49 live Windows tasks vs 10.2% OmniAgent) | `LiteTrain` freezes VLM backbone, enabling zero-swap dual-role serving; running Verifier across 20 candidates adds secondary latency. |
| **OmniParser v2 (+ OmniTool)** | Pure-vision Set-of-Marks (SoM) region detector + functional captioner | MIT YOLOv9-E (`icon_detect_v3`, Jul 2026) + PaddleOCR + Florence-2 captions | **39.5%–39.6%** SS-Pro (w/ GPT-4o, vs 0.8% raw GPT-4o) | Top WAA performance at Sep 2024 launch; powers Windows 11 `OmniBox` VM | Model-agnostic SoM output, though box-grouping can merge dense icons and full-frame Florence-2 captioning is heavy on CPU. |
| **KV-Ground (4B / 8B)** | High-resolution continual post-trained VLM grounders without CoT | Native high-res single-pass coordinate grounding + optional 2-pass Zoom-In | 4B: **63.2%–67.0%** (**76.4%** Zoom-In); 8B: **73.2%** (**80.5%–80.9%** Zoom-In) SS-Pro (author/leaderboard) | 4B: **64.2% / 69.5%** OSW-G; 8B: **68.1% / 70.9%** OSW-G (94.6% SS-v2) | High parameter efficiency: 4B model with a 2-round Zoom-In crop outperforms 32B–235B single-pass systems on 4K UIs. |
| **Freefall & OpenDive** | Open-source voice + screen desktop harnesses (launched Dec 15, 2026) | Freefall: changed-frame diffs + zero-LLM reflexes + MCP; OpenDive: Rust turn-based screenshot loop | _No standardized benchmark evaluations published as of Dec 19, 2026_ | _Unbenchmarked_ (OpenDive tested on short ≤25-turn desktop goals) | Freefall validates background cursor isolation and reflex speed on macOS 14+; OpenDive exposes >45 s local VLM stalls under naive full-frame polling. |

Three empirical findings shape production agent design in late 2026. First, **spatial grounding precision does not require massive parameter counts or Chain-of-Thought reasoning**: ablations in GTA1 and Grounding-R1 demonstrate that removing textual `"thinking"` tokens and optimizing direct point-in-bounding-box rewards via GRPO or multi-patch spatial attention (GUI-Actor, KV-Ground) yields substantially higher accuracy at 2B–8B scale than 72B general VLMs. Second, **hybridizing GUI clicks with programmatic code execution drives the largest reliability leaps**: CoAct-1 and Agent S3 cross the 60%–72% OSWorld 1.0 mark by delegating file, data, and OS operations to Python or Bash scripts, reducing step count and compounding error exposure. Even so, long-horizon workflows remain far from solved: while Simular's commercial **Sai** agent reported 73% on OSWorld 2.0 in August 2026 and Anthropic reported 81.8%–89.3% partial-credit scores on OSWorld 2.1 for Claude Opus 5.5 and Fable 5.2, independent runs on the OSWorld 2.1 offline leaderboard peak at 48.6% (Claude Opus 5) and Fable 5.2's strict pass rate stands at 54.6%. Third, **local 9B–27B planners fail when forced to reconstruct task state from raw growing chat trajectories**: LocalLSTC shows that replacing GPT-5 with Qwen3.5-9B across four established frameworks drops average OSWorld SR-100 from 60.9% to 37.7% (35.2% in v2), with 91.6% of failed runs exhibiting cross-step control failures - a gap narrowed by +11.4 to +12.4 percentage points simply by structuring persistent Long-Term Control state separately from bounded Short-Term Execution.

### 1.2 Decoupled System 1 + System 2 vs. Monolithic Continuous Streaming (OpenAI Skydive)

OpenAI's December 14, 2026 launch of **Skydive** in the ChatGPT macOS app isolates serving plumbing from base model capability because Skydive uses **GPT-6.1 Terra**, the exact checkpoint driving OpenAI's prior turn-based computer-use feature. OpenAI reports - without independent third-party reproduction to date - that streaming continuous live desktop video and raw spoken audio tokens accelerates single-step instruction-to-action initiation by **17× on Default** and **26× on Fastest** (~178–200 ms observed click interval), yet improves end-to-end OSWorld 2.1 completion time by **~5.5×** (~2 minutes per task versus 11 minutes previously, at accuracy described as "similar" to turn-based Terra's 74.2% max-effort score). Once per-step model latency drops below ~250–400 ms, Amdahl's Law shifts the wall-clock floor entirely to external application rendering, web page loads, and app rate limits.

Decoupled System 1 + System 2 architectures outperform monolithic cloud video streaming across three dimensions: **high-resolution grounding precision**, **token/bandwidth economy**, and **programmatic execution**. Continuous WebRTC desktop streaming forces aggressive full-screen downscaling and perceptual video compression to hold <200 ms network round-trips, whereas a local System 1 extracts lossless native-pixel 448×448 GPU crops around tiny CAD or Office widgets and fuses exact OS accessibility bounds. Economically, Skydive draws from shared ChatGPT Work and Codex allowances whenever acting _or passively listening in the background_, capping full-allowance usage to 5 hours/week on Pro 100 or Business Premium ($100/month ÷ 21.7 hours/month = **$4.62/hour**), 25 hours/week on Pro 500 Default ($500/month ÷ 108.3 hours/month = **$4.62/hour**), and just **2.7 hours/week on Pro 500 Fastest** ($500/month ÷ 11.7 hours/month = **$42.74/hour**, with overages billed at 500 credits/minute versus 50 at Default). Furthermore, _Sema_ (Meng & Li, April 2026) demonstrates in emulated WAN simulations that streaming perceptual media codecs wastes **130–210×** uplink bytes on visuals and **64×** on speech relative to client-side hybrid structured-text plus discrete semantic tokens while holding task accuracy within 0.7 percentage points. In a local decoupled runtime, static frames consume zero neural tokens, CPU voice reflexes fire in <15 ms at zero cost, and programmatic code bypasses (absent in Skydive's mouse/keyboard-only launch interface) collapse dozens of clicks into single-shot scripts.

Conversely, Planner-Grounder separation degrades relative to Skydive in three specific regimes unless explicitly compensated in System 1. First, **continuous temporal intuition and in-flight feedback**: because Skydive sees live video while its own clicks and keystrokes execute, it naturally perceives elapsed time - distinguishing a loading spinner active for 2 seconds from one hung for 20 seconds, tracking smooth scroll momentum, or scrubbing live video timelines. A snapshot-based decoupled agent is blind between turns unless System 1 tracks 60 Hz dirty-tile oscillation and quiescence timers locally. Second, **mid-utterance speculative initiation**: raw audio-token streaming lets Skydive begin opening an application or moving the cursor _while the user is still speaking the remainder of the sentence_, requiring a decoupled System 1 to stream incremental Moonshine ASR partials to prefetch app focus mid-utterance. Third, **visually coupled aesthetic planning**: tasks where planning itself hinges on holistic visual balance - such as judging slide layout clutter or manipulating vector curves - fail under text-only System 1 diffs unless adaptive visual layout thumbnails and high-resolution micro-crops are automatically escalated.

## 2. Always-On 60 Hz Local Watcher and Spatial Grounder (System 1) Specification

### 2.1 Zero-Copy Screen Capture, GPU Dirty-Tile Differencing, and Push-Driven Accessibility Fusion

To maintain live 60 Hz awareness across a 4K desktop (`16.67 ms` frame budget) at `<2%` idle CPU and negligible memory bandwidth, System 1 is organized into four hardware-aligned stages: **Layer 0 Zero-Copy Ingest** (importing compositor GPU handles, dirty-rectangle metadata, push accessibility signals, and CPU audio chunks), **Layer 1 Surgical Stencil & Scene Graph** (filtering 32×32 tiles via WGSL compute shaders and running regional OCR/icon detection only on unlabelled dirty tiles), **System 1 Fast-Path Reflex & Sub-4B Crop Grounding** (enforcing a 60 Hz pre-click pixel guard before OS input synthesis), and **Gated System 2 Escalation**. Crucially, full desktop frames must never be copied across PCIe into CPU RAM. Every major OS compositor tracks damaged screen regions inside GPU memory and exposes native handles that import zero-copy into a Rust `wgpu` device via `wgpu_hal` / `wgpu-external-frame`. Measured D3D12/CEF interop benchmarks confirm that zero-copy shared-texture import takes **~27 µs/frame** compared to **~114 µs/frame** for CPU readback and `wgpuQueueWriteTexture` re-upload - a **4.2× per-frame speedup** that eliminates multi-GB/s system memory traffic.

Cross-platform Layer 0 capture and event-driven accessibility fusion must address specific OS driver and framework edge cases documented through late 2026:

| Subsystem | Windows 10 / 11 Implementation | macOS 14–26 (Apple Silicon) Implementation | Linux (Wayland / PipeWire) Implementation | Critical Production Pitfalls & Mandatory Mitigations |
| --- | --- | --- | --- | --- |
| **Zero-Copy Frame Handle** | `IDXGIOutputDuplication::AcquireNextFrame` (`B8G8R8A8_UNORM`) + `Windows.Graphics.Capture` per-window fallback | `ScreenCaptureKit` (`SCStream` → `CMSampleBuffer` → `IOSurface`-backed `CVPixelBuffer`) | `xdg-desktop-portal` ScreenCast → PipeWire `SPA_DATA_DmaBuf` fd + DRM format modifiers | **Windows**: UAC secure-desktop or fullscreen switches invalidate `IDXGIOutputDuplication` - catch `DXGI_ERROR_ACCESS_LOST` and recreate. **macOS**: Skip `.idle` status-only buffers; account for Retina `scaleFactor` and `bytesPerRow > width * 4` stride padding. |
| **wgpu Native Texture Import** | `ID3D12Device::OpenSharedHandle` via `wgpu_hal::api::Dx12` (`SharedHandleFrame`) | `MTLDevice newTextureWithDescriptor:iosurface:plane:` via `wgpu_hal::api::Metal` | Vulkan `VK_EXT_external_memory_dma_buf` (`DmaBufFrame`) | Match physical GPU adapters by LUID/UUID rather than adapter name strings, as DXGI and `wgpu` enumerate hybrid laptops inconsistently. |
| **OS Dirty & Move Metadata** | `GetFrameDirtyRects` (non-overlapping `RECT`s) + `GetFrameMoveRects` | `SCStreamFrameInfo.dirtyRects` sample attachment | `SPA_META_VideoDamage` (`spa_meta_region` array) + `SPA_META_Cursor` | Modern Windows 10/11 WDDM drivers often report moved windows inside `DirtyRects` rather than `MoveRects`. Run a `<0.15 ms`**WGSL 32×32 tile L1/pHash compute shader** inside OS dirty bounds to filter cursor blink and video sub-noise. |
| **Event-Driven A11y Diffing** | `IUIAutomation` (`windows` / `uiautomation` crates) + `CacheRequest` batching (`AddFocusChanged` / `StructureChanged` / `PropertyChanged`) | `AXObserverCreate` per active `pid_t` (`FocusedUIElementChanged`, `ValueChanged`, `Moved`) + `AXUIElementCopyMultipleAttributeValues` | Pure-Rust `atspi` crate (`zbus` + `tokio`) `event_stream()` D-Bus signals + `p2p` direct socket queries | **macOS 26 Bug**: `kAXUIElementDestroyedNotification` silently fails to fire on window close (confirmed on macOS 26.6.2) - hook mouse-down/`Cmd+W` and diff `kAXStandardWindowSubrole` counts. **Electron 28+**: Set `AXManualAccessibility = true`**per-PID** (resets on renderer crash), poll `AXChildren` (~200 ms), and set recursively on the **renderer**`AXUIElement`. **Linux**: Run passive `toolkit-accessibility` gsettings guard. |

### 2.2 Surgical OCR, Icon Stencils, Sub-4B Grounding Triggers, and Millisecond Reflexes

When the WGSL compute pass flags genuinely mutated 32×32 tiles and coalesces adjacent tiles into padded Regions of Interest (ROIs), Layer 1 runs **surgical non-VLM perception** strictly on ROIs whose spatial bounds are not already populated by up-to-date accessibility text nodes. On macOS, `VNRecognizeTextRequest` (Apple Vision framework) dispatches directly to the Apple Neural Engine (ANE), avoiding CPU and GPU contention and returning recognized strings with spatial coordinates in under 30 ms on live streams. On Windows, `Windows.Media.Ocr` executes a zero-dependency hardware/SIMD-accelerated WinRT pipeline measured in C# and `FastOCR` benchmarks at **41 ms on CPU for a full 32-line invoice** (10–50 ms typical recognition latency, and single-digit milliseconds on small UI crops) while preserving decimal precision; because it flattens table columns into reading-order lines, System 1 re-clusters word boxes by Y-centroid (`±4 px`). On Linux (and cross-platform GPU paths), **RapidOCR (PP-OCRv5)** on ONNX Runtime provides per-line bounding boxes; while full-page CPU runs take ~820 ms, running PP-OCRv5 detection on a 640×640 surgical tensor drops from **48.9 ms on CPU to 13.1 ms on GPU via DirectML** (3.7× faster without requiring CUDA).

Unlabelled dirty regions simultaneously pass through a ~5–6 MB INT8/FP16 **YOLOv9-T** interactive widget detector distilled from Microsoft's MIT-licensed July 2026 `icon_detect_v3` YOLOv9 weights (avoiding the AGPL-3.0 constraint of earlier Ultralytics v2.0 `icon_detect` weights) paired with OmniParser's interactability filter. Detected icon patches are hashed and matched against a lightweight `MobileCLIP2-S0` UI-glyph embedding table so common toolbar icons (settings gear, trash, close, filter, save) resolve in `<2 ms` without running heavy Florence-2 captioning. All AX nodes, regional OCR spans, and YOLO icon boxes merge into an in-memory **Live Spatial UI Scene Graph** (an R-tree indexed in both logical points and physical pixels, deduplicating overlapping boxes at IoU ≥ 0.65).

To hold idle neural overhead at 0%, the resident sub-4B local VLM grounder (`GUI-Actor-2B`, `KV-Ground-4B`, `Qwen3.5-2B`, or `FastVLM-1.5B`) wakes **only** on genuine visual ambiguity: when no AX selector matches at confidence ≥ 0.85, regional OCR yields zero hits or ≥ 2 spatially unresolved duplicates, and glyph-cache cosine similarity falls below 0.82. When triggered, the grounder receives _only_ the padded 448×448 target crop - **256 visual tokens** (at a 28×28 merged patch grid) compared to **2,584 tokens** for 1080p and **10,549 tokens** for 4K, a **41.2× prefill reduction** that brings single-pass local click grounding to **124–285 ms** on entry desktop hardware. Concurrently, voice input runs on two dedicated CPU threads using an RMS energy gate (`0.063 ms` median) and **Silero VAD** (`<1 ms` per 32 ms @ 16 kHz chunk on one CPU thread) feeding **Moonshine v2** ergodic streaming ASR (5× less compute than Whisper-tiny with cached chunk states, decoding faster than real time on pure CPU at `RTF ≈ 0.52`), optionally paired with **Pipecat Smart Turn v3.2** (8 MB prosodic turn detector, `~10 ms` CPU). Utterances pass first through a deterministic command grammar (`0.021 ms` per call, `0.289 ms` total non-decode overhead, measured at 100% command accuracy and 0.0% false-positive rate on dictation), enabling reflex commands (`"scroll down"`, `"click Save"`, `"switch tab"`, `"open Safari"`) to resolve against the Scene Graph, verify the target's 64×64 GPU pixel hash, and fire OS input in **2–15 ms** without touching an LLM.

### 2.3 Minimal Layer 0 + Layer 1 Vertical Prototype Scope (OpenDive Rust Runtime)

To prove this architecture incrementally before integrating System 2 - directly addressing your prototype scope request - build a four-crate Rust workspace (`opendive-core`) targeting `<2%` active CPU at 60 Hz:

1.   1.

`crates/opendive-capture`**(Zero-Copy GPU Ring & Dirty-Tile Compute)**: Wrap `IDXGIOutputDuplication` (Windows), `screencapturekit` (macOS), and `pipewire` DMA-BUF (Linux) behind a unified capture trait, importing native handles via `wgpu-external-frame` into a 2-slot `wgpu` texture ring and running a WGSL 32×32 tile-difference compute shader over OS `dirtyRects` to emit coalesced `DirtyRoi` crops. 
2.   2.

`crates/opendive-a11y`**(Event-Driven Subtree Synchronizer)**: Run an async `tokio` actor subscribing to `IUIAutomation``CacheRequest` handlers (Windows), per-PID `AXObserverCreate` with recursive Electron 28+ `AXManualAccessibility` wake and macOS 26 window-count delta checks (macOS), or `atspi::AccessibilityConnection::event_stream()` with `p2p` direct socket queries (Linux), mutating an `rstar::RTree<UiNode>` in place. 
3.   3.

`crates/opendive-stencil`**(Surgical OCR & MIT YOLOv9-T)**: Route `DirtyRoi` sub-textures lacking fresh AX labels to `Windows.Media.Ocr`, `VNRecognizeTextRequest`, or `ort` (ONNX Runtime DirectML/CoreML/CPU) running `PP-OCRv5` plus MIT `icon_detect_v3` YOLOv9-T, upserting text and icon bounding boxes into the R-tree. 
4.   4.

`crates/opendive-reflex`**(CPU Voice Grammar & Pre-Click Guard)**: Stream `ort` Silero VAD + Moonshine v2 partials into a compiled reflex grammar, verify the target `UiNode` 64×64 GPU pixel stencil in `<0.5 ms`, and synthesize tagged OS input (`SendInput` / `CGEvent` / `eis`). 

## 3. State-Representation Schemas and Bi-Directional System 1-to-System 2 Handoff Protocols

### 3.1 Compact Text-First Scene Diffs vs. Adaptive Visual Escalation Payloads

When a task exceeds local reflexes and escalates to System 2, naive full-DOM dumps (15,000–40,000 tokens) or full 4K screenshots (10,549 visual tokens) destroy local TTFT and inflate API costs. Building on _Sema_'s hybrid structured-text plus tiled-visual transport (130–210× byte reduction within 0.7 pp accuracy) and Playwright/Rustwright `@eN` element references, System 1 dispatches a **3-Level Adaptive Escalation Payload**:

| Escalation Tier | Payload Composition | Typical Token Footprint | Dispatch Condition in System 1 | Structural Strengths & Blind Spots |
| --- | --- | --- | --- | --- |
| **Level 0: Pruned State Diff + SoM** | Hierarchical Markdown/JSON delta (`ADDED`, `MUTATED`, `REMOVED`, `FOCUS`) of interactive AX + OCR + YOLO nodes with `@eN` Set-of-Marks IDs and original pixel `[x1,y1,x2,y2]` boxes. | **400–750 text tokens** (`0` visual tokens) | Default (~75%–80% of planner turns): forms, menus, dialogs, browser/Electron UIs, terminal/IDE tasks. | Fast warm prefill (`60–180 ms` locally); preserves exact pixel geometry; **blind** to canvas artwork, chart shapes, and font overflow. |
| **Level 1: State Diff + Surgical ROI Micro-Crops** | Level 0 text diff + 1–2 native-pixel 448×448 crops (annotated with subtle corner `@eN` SoM tags) centered on ambiguous dirty regions. | **450–750 text + 256–512 visual tokens** (~1,000 total; **10×–15× smaller** than 4K) | Triggered when dirty ROI contains unlabelled icon clusters, dense CAD/Office ribbons, or grounder score `< 0.85`. | Preserves 1:1 native pixel clarity on 12×12 px icons without downscaling blur; omits global page layout context. |
| **Level 2: State Diff + Global Thumbnail + High-Res ROIs** | Level 0 text diff + 1 low-res 672×378 full-window layout thumbnail (`16x` token compression in MiniCPM-V 4.7) + 1–2 native 448×448 ROI crops (`4x` compression). | **500 text + ~324 thumbnail + 256–512 ROI visual tokens** (~1,100–1,350 total; **8×–10× smaller** than 4K) | Triggered on canvas/design apps (PowerPoint, Figma, Blender, WebGL), spatial drag-and-drop, or post-stall recovery. | Supplies both holistic spatial composition/whitespace awareness and sharp local detail at `<13%` of raw 4K visual token cost. |

The exact JSON/Markdown **System 1 → System 2 State Handoff Schema** wraps all extracted on-screen strings inside `<untrusted_screen_evidence>` delimiters to enforce prompt-injection spotlighting while passing LocalLSTC's persistent Long-Term Control (`ltc_persistent_state`) fields:

JSON

{

schema_version: "opendive.s1_to_s2.v1"

escalation_reason: "INITIAL_PLAN | SUBGOAL_COMPLETE | INTERRUPT_MODAL | ERROR_DIVERGENCE | STALL_NO_PROGRESS"

escalation_level: 1

frame_clock: {

seq_id: 18492

pts_ms: 308204

quiescent_for_ms: 240

active_spinner_rois: [ … ]0 items

ltc_persistent_state: {

root_user_goal_immutable: "Update Q4 margin in forecast.xlsx and paste the summary chart into Slide 3 of BoardDeck.pptx"

active_subgoal: "s2_export_updated_chart"

accumulated_evidence: [

0: "s1_done: cell F14 updated to =(D14-E14)/D14, rendered value 34.8%"

last_step_feedback: "ADVANCE"

environment: {

os: "windows-11-24h2"

display_logical_size: [

0: 2560

1: 1440

dpi_scale: 1.5

active_window: {

pid: 14920

process: "EXCEL.EXE"

title: "forecast.xlsx - Excel"

bounds: [ … ]4 items

com_bypass_available: true

ui_state_diff_markdown: "<untrusted_screen_evidence> @@ WINDOW EXCEL.EXE (focus=@e19) @@ + [@e19] Edit 'Formula Bar' val='=(D14-E14)/D14' bbox=[210,142,1180,168] src=UIA ~ [@e24] Cell 'F14' val='34.8%' selected=true bbox=[640,412,728,436] src=UIA + [@e31] ChartObject 'Q4 Margin Trend' bbox=[780,260,1540,740] src=UIA+OCR ? [@e32] UnlabelledToolbarCluster icons=4 bbox=[1548,260,1588,396] src=YOLO crop_ref='roi_0' </untrusted_screen_evidence>"

visual_attachments: [

0: {

crop_id: "roi_0"

type: "HIGH_RES_ROI"

source_bbox_px: [ … ]4 items

resolution: [ … ]2 items

tokens_est: 256

### 3.2 System 2 Execution Commitment DSL and Autonomous Control-Loop Rules

Following LocalLSTC's Long-to-Short (L2S) planning design, System 2 never emits raw `exec("pyautogui.click(...)")` code strings. Instead, within a **single autoregressive completion** (avoiding multi-call external MLLM judges), System 2 generates 1–3 concise candidate proposals conditioned on persistent state, selects the best index, and outputs a grammar-constrained **Execution Commitment DSL** containing an ordered multi-step recipe (1–6 actions across GUI and programmatic channels) with explicit pre-conditions and expected delta signatures:

JSON

{

schema_version: "opendive.s2_commitment.v1"

l2s_candidates: [

0: "1: Right-click chart @e31 via GUI, click Copy, switch to PowerPoint window, press Ctrl+V."

1: "2: Use live Windows Office COM bypass to copy 'Q4 Margin Trend' directly onto Slide 3 of BoardDeck.pptx, then run GUI focus + Level 2 visual layout check."

selected_candidate: 2

rationale: "Live COM bypass is active on EXCEL.EXE and POWERPNT.EXE, replacing 7 fragile pointer steps with 1 deterministic COM call plus visual QA."

subgoal_update: "s3_insert_and_verify_slide3_chart"

actions: [

0: {

step_id: "a1"

channel: "CODE_BYPASS"

executor: "win32com_sandboxed"

risk_tier: "GREEN"

payload: { … }2 keys

preconditions: [ … ]1 item

expected_delta: { … }3 keys

1: {

step_id: "a2"

channel: "GUI"

operation: "FOCUS_AND_VERIFY_SLIDE"

risk_tier: "GREEN"

target_locator: { … }4 keys

preconditions: [ … ]2 items

expected_delta: { … }4 keys

System 1 executes committed recipes autonomously and arbitrates re-escalation to System 2 using five deterministic **Short-to-Long (S2L) Precedence Rules** ordered strictly as `finish` → `error` → `stall` → `advance` → `continue`:

1.   1.

**Autonomous Recipe Fast-Forward (**`CONTINUE`**internal)**: For each step in `actions`, System 1 resolves `target_locator` down the deterministic cascade (`som_id` → `ax_selector` → `ocr_anchor` → sub-4B `visual_query` crop grounder), validates `preconditions` (including 3-frame / `50 ms` 60 Hz pixel quiescence), executes the step, and watches the 60 Hz dirty-tile and AX event bus up to `timeout_ms`. When `expected_delta` matches, System 1 advances immediately to the next step in `<20 ms` with zero System 2 calls. 
2.   2.

**Unexpected Modal or Popup Interrupt (**`ERROR`**→**`INTERRUPT_MODAL`**)**: If an OS `WindowCreated` event fires or an unpredicted dirty-tile burst mutates `>15%` of the active window outside `expected_delta.region` (such as an authentication prompt, cookie modal, update banner, or file-overwrite alert), System 1 aborts all remaining steps in the recipe and escalates the popup's pruned AX+OCR diff immediately to System 2. 
3.   3.

**Target Resolution or Post-Condition Divergence (**`ERROR`**→**`ERROR_DIVERGENCE`**)**: If all four locator methods fail (including local grounder refusal), pre-click pixel-hash invalidation fires twice consecutively, or `expected_delta` expires after `timeout_ms`, System 1 halts execution and returns `last_step_feedback = ERROR` with failure diagnostics. 
4.   4.

**Action-Fingerprint Cycle & No-Progress Detection (**`STALL`**→**`STALL_NO_PROGRESS`**)**: System 1 fingerprints every action tuple `(channel, normalized_bbox, operation, args)`. Two consecutive identical or oscillating fingerprints producing zero subgoal-relevant AX/OCR progress map to `STALL` and automatically upgrade the escalation payload to **Level 1 or Level 2 visual crops** so System 2 can see why the UI ignored the interaction. 
5.   5.

**Subgoal or Task Completion (**`ADVANCE`**or**`FINISH`**)**: Once the final action in a commitment satisfies its `expected_delta` (or emits `TERMINATE`), System 1 runs local Step Abstraction - recording verified post-condition facts into `accumulated_evidence` - and returns control to System 2 to commit the next subgoal. 

## 4. Programmatic Bypass Channels and Hybrid Code-Plus-GUI Action Routing

### 4.1 Deterministic Non-Pixel Execution Channels

CoAct-1 (cutting OSWorld trajectories from 15.22 to 10.15 average steps while saving 89.2% of VLM image costs) and Agent S3 (+13.8% SR gain and 52.3% fewer LLM calls per task) demonstrate that pixel clicking should serve as a universal fallback rather than the default execution path. System 2 routes actions across four deterministic non-pixel channels:

| Bypass Channel | Target Workflows & Tooling | Execution Speed & Determinism | Operational Constraints & Security Caveats |
| --- | --- | --- | --- |
| **Python / CLI Document Libraries** | `python-pptx`, `openpyxl`, `python-docx`, `pypdf`, `polars`/`duckdb`, shell/Git tools. | **5–80 ms**; deterministic file/XML mutation; zero physical cursor contention. | Cannot mutate files currently write-locked by open Windows Office apps; `python-pptx` edits raw XML without a font/layout rasterizer, creating text-overflow risks if unverified. |
| **Live Application Object Models** | **Windows**: Office COM (`IDispatch` / `pywin32` / Rust COM) on live Excel/PowerPoint/Word/Outlook. **macOS**: AppleScript / JXA / `App Intents`. **Linux/Cross**: LibreOffice `UNO` socket bridge &`soffice --headless`. | **15–120 ms**; edits open user documents in place, preserves native undo stacks, and exports rendered PNG previews. | **macOS**: Hardened-runtime apps trigger per-target TCC Automation consent prompts on first Apple Event; Mac App Store sandboxes block Apple Events. Requires strict method allowlisting. |
| **Browser & Electron Interfaces** | **Browsers**: Raw CDP (`chromey` v3 / `chromiumoxide` with SIMD `sonic-rs` JSON) and Skyvern's **Rustwright** (in-process Rust CDP engine). **Electron**: `AXManualAccessibility` per-PID renderer wake (or dev `--remote-debugging-port`). | **Rustwright** runs **2.55× faster** using **70% less memory** than Node-driver Playwright (vendor benchmark); `rustwright-cli snapshot` emits compact `@eN` trees. | Rustwright eliminates Playwright's `__playwright__binding__` and default `Runtime.enable` fingerprints, though it is currently alpha and Chromium-only. Production Electron apps disable CDP ports, requiring `AXManualAccessibility`. |
| **Model Context Protocol (MCP) Servers** | `@playwright/mcp` (v0.0.86, `--vision auto`, `--extension`), `playwriter` (single-tool wrapper), `Windows-MCP` (UIA), `Peekaboo` (macOS 15+), `Cua Driver` (background virtual cursor), `Presenton` (deck MCP). | **20–150 ms** per tool call; `--extension` attaches directly to logged-in Chrome/Edge tabs. | **Schema Bloat vs. Turns**: `@playwright/mcp` v0.0.86 loads **25 default tools (21,199 bytes / 4,589**`o200k`**tokens)**, or 72 tools (46,714 bytes) with all `--caps`. `playwriter` cuts schema tokens by 80%; `playwright-cli` lowers per-call overhead but required 85 turns (6M tokens) vs. MCP's 40 turns (3.8M tokens) in Slack Engineering's Opus 4.6 test. Block `browser_run_code_unsafe` (RCE) and pass `--no-webmcp`. |

### 4.2 Planner Routing Heuristics and Closed-Loop Hybrid Workflows (PowerPoint Authoring & Polish)

System 2 routes subtasks using a deterministic **Four-Tier Routing Heuristic**: (1) dispatch **Live Object Models (COM/UNO/App Intents) or File Libraries (**`python-pptx`**/**`openpyxl`**)** whenever structured document or OS state can be mutated directly and equivalent GUI execution would take ≥ 3 pointer/key steps; (2) dispatch `Rustwright`**CDP,**`Playwright MCP (--vision auto)`**, or direct OS AX actions (**`InvokePattern`**/**`AXPress`**)** for browser, Electron, and standard native widgets so 90% of interactions resolve on structured trees without moving the user's cursor, escalating automatically to vision only on `<canvas>` or WebGL elements; (3) dispatch **System 1 Grounded GUI recipes** for unexposed native ribbons, custom palettes, and interactive visual design tools; and (4) mandate a **Visual Verification Closure step** after any programmatic write to a visually rendered document.

A representative **Closed-Loop Hybrid PowerPoint Workflow** demonstrates how code execution and visual GUI agency reinforce each other. Recent 2025–2026 presentation-agent studies - including _SlideForge_ (Deck State Graph), _PosterMELD_, _PosterGen_, _Paper2Poster_, _PreGenie_, and ICML 2026's _PPT-Eval_ (120 revision tasks across 12 `.pptx` files grading partial progress and penalizing collateral edits) - establish that `python-pptx` acts strictly as an XML editor with no font-kerning or text-wrapping engine, routinely causing text frames to overflow slide margins, collide with figures, or leave unbalanced blank regions. Pure GUI slide creation, meanwhile, takes hundreds of brittle drag-and-type actions. The closed-loop hybrid pipeline resolves both failure modes in five sequential steps:

1.   1.

**Deck State Graph & Programmatic Synthesis**: System 2 parses the template's Slide Master, slot geometry, reading order, and character budgets into a Deck State Graph. If the file is closed, a sandboxed `python-pptx` script builds native editable text frames, tables, and charts; if open in PowerPoint, Windows Office COM or macOS AppleScript edits the live presentation in place. 
2.   2.

**Headless or Live Slide Rasterization**: Modified slides are immediately exported to 1920×1080 PNG previews via live COM `Slide.Export()` on Windows or `soffice --headless` on macOS and Linux. 
3.   3.

**Geometric + Local VLM Visual Inspection**: System 1 runs regional OCR over the rendered PNG and intersects detected text baselines against the XML shape bounding boxes, deterministically flagging boundary overflow or figure overlap. Dense or restyled slides are passed at `4x` visual-token density to the local VLM critic (e.g., `MiniCPM-V 4.7` or `Qwen3.5-9B`) using _Paper2Poster_'s three-panel reference prompt (negative overflow example, positive balanced example, target slide) to grade overflow, excess whitespace, hierarchy, and legibility. 
4.   4.

**Bounded Programmatic Reflow (≤ 3 Repair Loops)**: Detected overflows or collisions trigger bounded programmatic repair - stepping font size down by 2 pt increments, adjusting `textFrame` geometry, or condensing bullet length within slot character budgets - capping automated repair at 3 iterations before flagging human review. 
5.   5.

**Targeted GUI Polish**: For presentation features inaccessible or brittle in `python-pptx` OpenXML - applying live PowerPoint _Designer_ suggestions, configuring _Morph_ transitions, tuning Animation Pane trigger sequences, or converting bullets into SmartArt - System 2 commits a short GUI recipe that System 1 grounds on the live PowerPoint ribbon and verifies via 60 Hz dirty-tile quiescence. 

## 5. Concrete 2026 Model Pairings: 100% Offline Local vs. Hybrid Local-Eyes + Micro-API

### 5.1 100% Local Zero-Cost Pairings (Grounder + On-Demand Planner)

Two architectural breakthroughs in 2026 reshaped local desktop agent pairings. First, **Qwen3.5** (February–March 2026), **Qwen3.6** (April 2026), and **MiniCPM-V 4.7** (October 2026) adopted **early-fusion native multimodality** atop a **3:1 hybrid Gated DeltaNet linear-attention to full-attention backbone**: three out of every four layers carry a fixed-size recurrent state rather than a token-growing KV cache, slashing long-context KV memory by ~75% and eliminating separate `-VL` model lines. Second, **Gemma 4** (April 2026) introduced an encoder-free **12B Unified** dense checkpoint (mapping text, images, and raw audio straight into one decoder via a 35M linear embedder) alongside a **26B-A4B MoE** (25.2B total, 3.8B active parameters across 8 routed + 1 shared expert), all shipping with native Multi-Token Prediction (MTP) speculative draft heads.

Comparing all requested 2026 local grounders and planners across budget and prosumer hardware yields four concrete offline tiers:

| Pairing Tier & Target Hardware | System 1 Local Crop Grounder (1B–4B) | System 2 On-Demand Local Planner (9B–35B) | Grounding & Planning Benchmarks | Co-Resident Footprint & Local Throughput | Key Engineering Trade-Offs & Licensing |
| --- | --- | --- | --- | --- | --- |
| **P1: Ultra-Light Edge Stack** (8–16 GB iGPU+NPU Laptop / 6–8 GB Entry dGPU) | **MiniCPM-V 4.7 1B** (1.55B w/ SigLIP2, 1.8 GB Q4) _or_**GUI-Actor-2B** (`Qwen2-VL` + 20M head, ~1.7 GB Q4) | **Qwen3.5-4B** (4.7B dense early-fusion, 3.0–3.5 GB Q4) _or_**Qwen3.5-9B** (6.2–6.6 GB Q4, thinking _off_ on 8 GB) | `GUI-Actor-2B+Ver`: **41.8%** SS-Pro; `MiniCPM-V 4.7 1B`: 85.39 OmniDocBench v1.6 (vendor). `Qwen3.5-4B`: **65.4%** MMMU-Pro, **79.9%** TAU2-Bench (beats prev-gen 30B). | **4.8–5.5 GB** dual (1B+4B) or **~3.5–4.6 GB** single-backbone `Qwen3.5-4B` + Action Head; **37–95 tok/s** decode. | Apache-2.0 on MiniCPM & Qwen3.5. `Qwen3.5-4B` excels at snappy short-horizon co-piloting, whereas 9B+ is needed for complex multi-turn recovery. |
| **P2: Budget Desktop Sweet Spot** (Used RTX 3060 12 GB + 16 GB RAM) | **KV-Ground-4B** (`BaseGuiOwl1.5-0228`, ~3.15 GB Q4) _or_**GUI-Actor-3B** (`Qwen2.5-VL`, ~2.2 GB Q4) | **Qwen3.5-9B** (Q4_K_M, ~6.3 GB w/ `q4_0` KV) | `KV-Ground-4B`: **67.0%** 1-pass / **76.4%** Zoom-In SS-Pro (#1 `<4B`); `GUI-Actor-3B`: **42.2%** (**50.98%** +ACC). Planner: **47.6%–49.1%** OSWorld SR-100 in LocalLSTC. | **9.3–10.7 GB VRAM** (100% GPU co-resident, 1.6–3.0 GB headroom); **124–254 ms** modeled crop click; **~30–31 tok/s** 9B decode. | Zero PCIe weight swapping; keep 9B in structured non-thinking L2S mode to prevent CoT looping. (`Qwen3-VL-2B/4B` score 43.1%/59.3% SS-Pro as drop-in alternatives). |
| **P3: Apple Silicon Unified Stack** (16 GB M3/M4 Mac mini or MacBook Air) | **FastVLM-1.5B** (125M `FastViTHD` on ANE + MLX 4-bit/INT8, ~1.65 GB) _or_**Qwen3.5-2B** (Apache-2.0, OCRBench 85.4) | **Gemma-4-12B Unified** (encoder-free text+image+native audio, ~6.7–7.1 GB MLX 4-bit + MTP) _or_**Qwen3.5-9B** | `FastVLM`: up to 85× faster high-res TTFT vs LLaVA-OneVision-0.5B (vendor); **~197 ms** modeled crop latency w/ `CrossInfer` ANE+Metal overlap. `Gemma-4-12B`: native voice + vision. | **~8.8 GB wired UMA** (`FastVLM`+`Qwen3.5-9B`) or **~7.3 GB** (`Gemma-4-12B` solo), well under macOS ~12.5 GB Metal wiring limit. | **License Caveat**: `FastVLM-1.5B` carries Apple's `apple-amlr` research license; ship `Qwen3.5-2B` or `MiniCPM-V 4.7 1B` (Apache-2.0) in commercial builds. |
| **P4: High-Throughput MoE Workstation** (8–12 GB VRAM + 32 GB RAM, or 24 GB+ Mac/GPU) | **KV-Ground-4B** (or **KV-Ground-8B** at 73.2% / 80.5% SS-Pro on 24 GB+ rigs) | **Qwen3.6-35B-A3B MoE**, **MiniCPM-V 4.7 35B-A3B MoE**, _or_**Gemma-4-26B-A4B MoE** | `Qwen3.5-35B-A3B`: **71.1%** AndroidWorld (beats 122B); `MiniCPM-V 4.7 35B-A3B`: **94.24** OmniDocBench v1.6 (vs 80.17 Qwen3.6), **86.99** ScreenSpot v1 (vendor); `Gemma-4-26B-A4B`: 79.2% GPQA. | ~21.6–22.0 GB Q4 (`35B-A3B`) or ~15.6 GB (`26B-A4B`); **75–110 tok/s** 4-bit MLX (M4 Max), **18–46+ tok/s** via RAM+VRAM MoE cache. | `MiniCPM-V 4.7 35B` leads document/slide QA (with LES + DSpark heads), while `Qwen3.6-35B`&`Gemma-4` lead coding. Avoid plain `Q4_0` on `Gemma-4-26B-A4B` (704-dim expert loss; use `Q5_K_XL`/`IQ4_XS`); `26B-A4B` lacks native audio. |

### 5.2 Hybrid Privacy-Preserving "Local-Eyes + Micro-API" Pairings vs. OpenAI Skydive

For users on 8 GB laptops or complex 40-step enterprise workflows requiring frontier recovery reasoning without streaming raw desktop video or paying $100–$500/month Skydive tiers, the **Local-Eyes + Micro-API** architecture keeps all 60 Hz screen capture, microphone audio, OCR, password-field masking, app exclusions, and coordinate grounding strictly on-device. System 1 redacts sensitive fields (`IsPassword` / `AXSecureTextField` and local PII patterns) and dispatches only sanitized pruned text state diffs (~600 uncached tokens) plus sparse redacted micro-crops (~120 amortized visual tokens/call, representing one 256-token 448×448 crop plus occasional layout thumbnails on 20% of planner turns) atop a prompt-cached 3,500-token system/DSL/LTC prefix (90% cache hit rate).

Because each System 2 commitment returns a multi-step DSL recipe (~4 actions on average), completing a 20-action desktop workflow requires only **5 System 2 calls** (3,500 cached input tokens + 720 uncached diff/crop tokens + 300 output tokens per call, keeping reasoning effort at `low` or `between_tools` because thinking tokens are billed at the 5× output rate). Evaluating verified late-2026 API rate cards at 15 tasks (300 actions / 75 planner calls, plus one 3,500-token cache write) per active hour establishes the exact cost-latency trade-off against OpenAI Skydive:

| Execution Mode & System 2 Model | Verified Late-2026 Rate Card (In / Cache Read / Out per 1M) | Benchmark Reference | Planner Turn Latency + Local Step Speed | Cost per 20-Step Task | Cost per Active Hour (15 Tasks) | Quota & Privacy Profile |
| --- | --- | --- | --- | --- | --- | --- |
| **OpenAI Skydive (Default Mode)** | Included in Pro 100 ($100) / Pro 200 ($200) / Pro 500 ($500); overage 50 credits/min | ~74.2% OSWorld 2.1 (~2 min/task, vendor) | ~178–200 ms continuous reaction | **~$0.154** (at 100% quota allocation) | **~$4.62 / hr** (5–25 hr/wk ceiling; counts background listening) | Streams full live desktop video + mic audio to cloud; macOS 26 only; no EEA/UK Pro at launch. |
| **OpenAI Skydive (Fastest Mode)** | Pro 500 ($500/mo) exclusive; overage 500 credits/min (10× Default) | ~74.2% OSWorld 2.1 (26× step response, vendor) | Sub-180 ms continuous reaction | **~$1.425** | **~$42.74 / hr** (strict 2.7 hr/wk ceiling) | Full-desktop cloud video stream; exhausts entire $500/mo allowance in 162 minutes/week. |
| **Local System 1 + Claude Haiku 5.5** | **$0.10** / **$0.01** ($0.125 5m write) / **$0.50** (≤ 100K ctx) | **72.4%** OSWorld 2.1 partial (vendor card) | ~0.63–1.20 s TTFT (~160 tok/s) + 15–250 ms local S1 | **$0.0013** | **$0.0197 / hr** (**234×** cheaper than Default) | Raw pixels & voice remain local; keep prompts ≤ 100K tokens to avoid Haiku's 5× long-context step. |
| **Local System 1 + DeepSeek V4.1 Flash (1214)** | **$0.15** / **$0.006** / **$0.60** (1M ctx; MIT open weights; $0.14/$0.55 on some aggregators) | **78.7%** BenchLM aggregate | ~0.5–0.9 s planner turn + 15–250 ms local S1 | **$0.0015** | **$0.0238 / hr** (**194×** cheaper than Default) | Ultra-low `$0.006/1M` cache hits; MIT open weights allow self-hosted enterprise migration. |
| **Local System 1 + Gemini 3.8 Flash** | **$0.75** / **$0.075** / **$3.75** (promo rate to Jan 1, 2027) | 59.0% OSWorld 2.0; **89.4%** Terminal-Bench 2.1 | ~0.5–0.8 s planner turn + 15–250 ms local S1 | **$0.0096** | **$0.1478 / hr** (**31×** cheaper than Default) | Strong terminal/script bypass synthesis; standard rate doubles to $1.50/$7.50 on Jan 1, 2027. |
| **Local System 1 + GPT-6.1 Terra (API)** | **$1.00** / **$0.05** ($1.25 30m write) / **$5.00** (≤ 272K ctx) | **74.2%** OSWorld 2.1 max effort (vendor) | ~0.6–1.0 s planner turn (~107 tok/s) + local S1 | **$0.0120** | **$0.1840 / hr** (**25×** cheaper on _identical model_) | Zero idle listening burn; 13.75% external-message hijack rate in system card mandates S1 Goal-Lock. |
| **Local System 1 + Claude Sonnet 5.5 / Opus 5.5** | Sonnet: **$2.00 / $0.10 / $10.00**; Opus: **$4.00 / $0.20 / $20.00** | **80.1%** (Sonnet) / **81.8%** (Opus) OSWorld 2.1 partial (vendor) | ~1.0–1.5 s planner turn + 15–250 ms local S1 | **$0.0239** / **$0.0479** | **$0.3680** / **$0.7360 / hr** (6×–12.5× cheaper) | Best deployed as a Tier-3 fallback invoked only when Haiku 5.5 or local 9B enters an S2L `stall`. |

## 6. Memory/VRAM Co-Residency and Cold-Start Mitigation on Budget Hardware

### 6.1 Memory Footprints, Bandwidth Bottlenecks, and Swap-Stall Risks Across Budget Tiers

On budget hardware (8–16 GB system RAM, 6–12 GB discrete VRAM, or 16 GB Apple Silicon), naive dual-model serving fails primarily from **PCIe weight-swapping thrash and cold prompt-prefill stalls** rather than raw compute limits. Evicting a 1.7 GB 2B grounder to stream a 6.3 GB 9B planner over PCIe 4.0 x8 (~14 GB/s) or shared DDR4/LPDDR5 memory incurs 450–2,500 ms of weight upload plus 4–20 seconds of cold KV prefill on every escalation turn.

Across the four target hardware profiles, memory capacity and bus bandwidth dictate distinct co-residency envelopes. On **budget iGPU + NPU laptops (8–16 GB shared LPDDR5/DDR5 at ~68–120 GB/s, such as Intel Core Ultra Series 2/3 or AMD Ryzen AI 300)**, an 8 GB machine loses 4.5–5.2 GB to Windows 11 and foreground apps, restricting local weights strictly to `MiniCPM-V 4.7 1B` (1.8 GB) or `Qwen3.5-2B` (~2.0–2.7 GB) paired with a Micro-API planner; on a 16 GB laptop, co-hosting 2B + 9B (~8.5 GB combined) starves active user apps and bottlenecks dense 9B decode to ~10–17 tok/s, making single-backbone `Qwen3.5-4B` (~3.5–4.0 GB total, measured at **46.6 tok/s** on an Intel Arc 140T iGPU via `llama.cpp` Vulkan) the optimal 100% offline configuration. On **entry 6–8 GB discrete GPUs (e.g., used Radeon RX 6600 8 GB @ 224 GB/s or RTX 3050 6 GB)**, AMD ROCm has no native Windows runtime in 2026 and `gfx1032` requires mainline `llama.cpp` Vulkan (via `gfx1030` fallback, applying PR `#32740` to trim Vulkan compute-buffer over-allocation). Loading 2B + 9B concurrently demands **9,230 MiB** against 8,192 MiB physical VRAM (**-1,038 MiB spillover**), and even `Qwen3.5-9B` solo (6.6 GB Q4, 28.2 tok/s decode) suffers 204 tok/s prompt reading (20.1 s cold 4K TTFT); conversely, single-backbone `Qwen3.5-4B` uses just **4,610 MiB** (`3,582 MiB` free headroom) and runs at **53.2 tok/s** on RX 6600 Vulkan (and **37.1 tok/s** decode / **1,776 tok/s** prefill even on a 6 GB RTX 3050).

By contrast, a **used GeForce RTX 3060 12 GB (~$329–$350, 12,288 MiB GDDR6 @ 360 GB/s)** represents the strongest budget co-residency tier: it holds OS/`wgpu`/OCR/YOLO (`720 MiB`), `GUI-Actor-2B` (`1,720 MiB`, or `KV-Ground-4B` at `3,150 MiB`), `Qwen3.5-9B Q4_K_M` (`6,280 MiB`), and compute buffers (`550 MiB`) entirely in VRAM (`9,270 MiB` used, **3,018 MiB free**), achieving zero-swap **124–254 ms** modeled crop grounding and **~30–31 tok/s** 9B planning (~95 tok/s estimated on 4B Q4, 48 tok/s validated on 4B Q8). Similarly, a **16 GB Apple Silicon Mac (M3/M4 Mac mini or MacBook Air, 100–120 GB/s unified memory + 16-core ANE)** operates comfortably below macOS's default ~75% Metal wired-memory cap (`~12,500 MiB`), hosting zero-copy `IOSurface` textures + ANE Vision OCR (`450 MiB`), `FastVLM-1.5B` or `Qwen3.5-2B` (`1,650 MiB`), and 4-bit MLX `Qwen3.5-9B` (`6,200 MiB`, or solo encoder-free `Gemma-4-12B Unified` at `~6,900 MiB`) in **8,800 MiB** (**3,700 MiB wired headroom**).

### 6.2 Architectural Techniques to Eliminate Multi-Second Planner Cold-Starts

Eliminating multi-second planner cold-starts on 6–12 GB VRAM and 16 GB unified memory combines four synergistic serving optimizations. First, **Single-Backbone Dual-Role Serving with Isolated**`q4_0`**KV-Cache Slots** leverages GUI-Actor's `LiteTrain` property - freezing a native early-fusion VLM (`Qwen3.5-4B/9B` or `Qwen2.5-VL-3B/7B`) and attaching only the `<ACTOR>` spatial-attention head (~20M–100M parameters, adding just 40–200 MB) or a hot-switched LoRA adapter. In `ggml`/`llama.cpp` (`-ctk q4_0 -ctv q4_0 -fa on`), each 32-element block uses 16 nibble bytes plus a 2-byte FP16 scale (`18 / 32 = 0.5625 bytes/element`, or 28.125% of FP16), yielding total attention cache memory across $L_{\text{full}}$ full-attention layers, $H_{k v}$ KV heads, head dimension $d_{h}$, and $N_{\text{ctx}}$ tokens of:

$$
\text{KV}_{\text{MiB}} = \frac{2 \times L_{\text{full}} \times H_{k v} \times d_{h} \times N_{\text{ctx}} \times b_{\text{elem}}}{1024^{2}}
$$

Because Qwen3.5/3.6 only caches 1 in 4 layers ($L_{\text{full}} = L / 4$, while $3 L / 4$ Gated DeltaNet layers retain fixed-size recurrent states), a 4K `q4_0` KV slot consumes just **13.5 MiB** of attention cache on `Qwen3.5-2B` (6 of 24 layers, 2 KV heads, 256 dim; ~18–25 MiB including DeltaNet state), **36.0 MiB** on `Qwen3.5-9B` (8 of 32 text layers, 4 KV heads, 256 dim; versus 40.5–90.0 MiB on non-hybrid 36–40 layer models). (For contexts above 32K, `-ctk q8_0 -ctv q4_0` preserves key recall sensitivity.) Multi-agent edge profiling shows that cold 4K prefill accounts for **84%–94% of total turn latency** (15.7 s cold vs. **577 ms warm** on Gemma 3, and `<100 ms` reload via MLX `BatchQuantizedKVCache` operating directly on Q4 safetensors). Launching `llama-server -np 2 --kv-unified --cache-idle-slots -cram 8192` isolates **Slot 0** (4K cap) for stateless crop grounding while pinning **Slot 1** (16K cap) to System 2's warm 3,500-token prefix so 600-token state diffs prefill in **60–180 ms**.

Second, **MoE Active-Expert Caching and CPU-Share Execution** unlocks 26B–35B MoE planners (`Qwen3.6-35B-A3B`, `MiniCPM-V 4.7 35B-A3B`, `Gemma-4-26B-A4B`) on 8–12 GB GPUs paired with 32 GB host RAM. By keeping shared attention/backbone layers (~2.1–3.4 GB) in VRAM, pinning routed experts in `cuMemHostRegister` DMA-mapped RAM (`-cmoe`), and activating `llama.cpp` v0.9+ `--moe-cache-mib N --moe-cache-cpu-share F`, the **ClassLRU** eviction policy (8 frequency classes halving every 128 tokens, bypassing cache writes on prefill batches > 32 tokens to prevent eviction thrash) keeps hot experts in VRAM while computing cache misses on CPU P-cores (`--threads 6`), delivering up to **2.2× faster decode** at 72%–94% hit rates (**18–46+ tok/s on 8 GB RX 6600** and **34–135+ tok/s across community CUDA/custom engines on 12 GB RTX 3060**). On Apple Silicon, MiniCPM-V 4.7's **Lookahead Expert Scheduling (LES)** prefetches experts asynchronously (pass `-nr` on Metal `llama.cpp` so Q4_0 weight repacking does not disable the MoE cache).

Third, **Native MTP and DSpark Speculative Decoding** accelerates structured JSON DSL emission - which achieves **73%–84% draft acceptance** - without co-hosting a separate draft LLM: Qwen3.5's 1-layer MTP head occupies just **34.5 MB** in 4-bit (+17%–30% decode on 35B MoE when capped at `--spec-draft-n-max 1` on 128-bit buses), Gemma 4's QAT `-assistant` MTP drafters add +35%–53% speed, and MiniCPM-V 4.7 ships dedicated `DSpark` GGUF/BF16 heads, all paired with **XGrammar** constrained decoding to eliminate format-retry loops. Fourth, **Heterogeneous CPU + NPU/ANE + GPU Workload Partitioning** prevents continuous perception from stealing LLM memory bandwidth: on Apple Silicon, `CrossInfer`**/ State-Driven Execution Planning (SDEP)** overlaps **ANE** visual encoding (`VNRecognizeTextRequest` and `FastViTHD`) with **Metal GPU** language generation - cutting p95 TTFT by **76%** (3.56 s to 0.86 s) and lifting throughput by 23%–32% - while pinning Silero + Moonshine to 2 CPU cores; on Intel Core Ultra and AMD Ryzen AI laptops, **OpenVINO 2026.5 GenAI** / ONNX DirectML offloads ASR, RapidOCR, YOLOv9-T, and NF4 symmetric-quantized (`--weight-format nf4 --sym`) VLM encoders to the **NPU** (`PREFILL_HINT=DYNAMIC`, vendor-reported ~2× faster TTFT at ~22 W on Intel and preprint-reported up to 45.3% energy savings under Ryzen AI DVFS), reserving the iGPU/dGPU exclusively for warm-cache LLM decode and `wgpu` zero-copy shaders.

## 7. Failure Modes, Temporal Race Conditions, and Security Safeguards

### 7.1 Blind-Planner Failure Modes and Automated Visual Fallback Triggers

Relying on Level 0 text-first AX+OCR state diffs causes four systematic blind-planner failure modes on visually dense desktops: (1) **spatial-aesthetic blindness in presentation and publishing suites** (PowerPoint, Word, Keynote), where AX/XML coordinates conceal rendered font line-wrap overflow, figure overlaps, low contrast over background images, and unbalanced whitespace; (2) **DOM-less hardware canvases** (WebGL, HTML5 `<canvas>`, Figma, Blender, AutoCAD, DaVinci Resolve), where the OS accessibility tree terminates at a single opaque canvas node; (3) **dense unlabelled owner-drawn toolbars**, where 16×16 px icon grids omit `AutomationId`/`AXTitle` and induce background-distraction (50.5%) or center-edge misclicks (35.7%) as quantified in _V2P_'s ScreenSpot-Pro error attribution; and (4) **visual-only affordance states**, such as CSS color-coded validation errors, non-ARIA disabled states, and chart trend directions.

System 1 mitigates these blind spots deterministically through four **Automated Visual Fallback Triggers**:

1.   1.

**AX-to-Pixel Coverage Deficit (**`Coverage < 0.15`**)**: Whenever an active viewport or mutated dirty region (>200×200 px) satisfies `Area(Interactive AX Nodes ∩ R_dirty) / Area(R_dirty) < 0.15`, System 1 mimics Playwright MCP's 2026 `--vision auto` mode - attaching a Level 2 layout thumbnail plus native-pixel 448×448 ROI crop. 
2.   2.

**Dense Unlabelled Toolbar 2-Pass Zoom-In**: When `>30%` of YOLO-detected interactive boxes in a dirty toolbar lack matched AX/OCR labels or adjacent icon centroids sit `<24 px` apart, System 1 runs **2-round KV-Ground Zoom-In** (coarse localization followed by a centered native-pixel re-crop, raising 4B ScreenSpot-Pro accuracy from 67.0% to **76.4%** and 8B to **80.5%**). 
3.   3.

**Attention Entropy & Verifier Confidence Gate**: Under coordinate-free `GUI-Actor`, if spatial attention entropy exceeds threshold $H \left(\right. A \left.\right) > \tau$ (diffuse multi-target uncertainty, per 2026 ACC) or the 2B Verifier scores below threshold 0.95 on high-resolution screens, System 1 aborts direct clicking and escalates a SoM-marked micro-crop to System 2. 
4.   4.

**Visual-Design Executable & Stall Policy**: Any verification turn inside registered visual apps (`POWERPNT.EXE`, `Keynote`, `Figma`, `Blender`, `acad.exe`) or immediately following an S2L `STALL` automatically upgrades to Level 2 visual inspection. 

### 7.2 Real-Time Race Conditions, Takeover Arbitration, Prompt Injection, and Unified Safety Gates

Live desktop execution exposes four physical and adversarial hazards that must be neutralized in deterministic Rust runtime code below the LLM. To prevent **UI loading/animation race conditions and stale-target clicks** (clicking coordinates just as lazy-loaded DOM shifts, skeleton loaders resolve, or sliding toast popups occlude a button), System 1 enforces **Dirty-Tile Quiescence Gating** - requiring non-spinner dirty tiles in the target quadrant to remain below 1.5% L1 pixel drift across 3 consecutive 60 Hz frames (`50 ms`), isolating localized oscillating spinner tiles - followed by a `<0.5 ms`**Pre-Click GPU Stencil Check** comparing the target's 64×64 pixel patch in the exact `16.67 ms` frame window prior to `SendInput` / `CGEventPost` against the grounded reference patch. For **physical user mouse and keyboard takeover arbitration**, System 1 tags all synthetic events via `MOUSEINPUT.dwExtraInfo` (Windows), `kCGEventSourceUserData` (macOS), or dedicated `eis`/`uinput` handles (Linux) while monitoring untagged physical hardware input: pressing `Esc`**twice within 400 ms** triggers an immediate hard kill across GUI recipes and Python/COM workers, and any physical mouse movement `>15 px` or keystroke in active cursor (`Drive`) mode yields immediately to `PAUSED_USER_YIELD` (whereas `Background` mode via UIA `InvokePattern`, `AXPress`, Office COM, headless CDP, or `Cua Driver` leaves the user's physical cursor untouched).

To defend against **indirect prompt injection via untrusted on-screen OCR and accessibility trees** - documented across **OS-Harm** (Kuntz et al., 2025), **Environmental Injection Attacks (EIA)**, **EVA**, **WASP**, untrusted `webmcp_*` page tools, and OpenAI's GPT-6.1 Terra system card (where Terra took unauthorized actions after external agent messages in **13.75%** of test samples versus 1.25% for Sol) - the runtime layers three defenses. First, **Microsoft Spotlighting** wraps all OCR, AX, and DOM text inside `<untrusted_screen_evidence>` tags. Second, **CaMeL privilege and data-flow tainting** marks all screen-derived strings `TAINTED_EXTERNAL`, forbidding direct string interpolation into Python, Bash, or COM code and forcing untrusted values through schema-validated data parameters. Third, **CORA Goal-Lock and Conformal Risk Calibration** (April 2026) runs a lightweight action-conditional Guardian conditioned strictly on the **immutable user root goal** (`Goal-Lock`), bounding expected joint autonomous harmful-execution risk to a user-configured budget such as $\alpha = 0.01$ ($\mathbb{P} \left(\right. H \cap E \left.\right) \leq 0.01$, where CORA attains **76.47% recall and 66.38% F1** on injection and misbehavior against 19.05% F1 for VLM-as-critic baselines).

Finally, because gating GUI clicks on `"Delete"` is useless if a programmatic script executes `shutil.rmtree()`, `MailItem.Send()`, or Playwright's RCE-equivalent `browser_run_code_unsafe` unhindered, a **Unified Human-Approval Policy Interceptor** gates every GUI action, Python AST node, COM/AppleScript dispatch, and MCP call identically across three tiers: `GREEN`**(Autonomous)** for read-only navigation and scratch-workspace edits; `YELLOW`**(3-Second Visual Countdown Overlay)** for existing local file edits, clipboard mutations, and non-destructive settings; and `RED`**(Mandatory Per-Action Physical Confirmation)** for external sends (email/chat/forms/COM `.Send()`), payments/purchases, permanent file deletions, outbound script network calls, and password fields (which are masked at capture time and never read into local or cloud model context), halting until the user clicks an OS-protected confirmation overlay that rejects synthetic input events.

## 8. Phased Experimental Test Bench, Benchmark Suite, and Quantitative Ablation Matrix

### 8.1 Staged Validation Roadmap and Multi-Domain Benchmark Suite

Validation proceeds across four sequential engineering stages evaluated on four representative budget rigs (**Rig A**: 16 GB Core Ultra / Ryzen AI iGPU+NPU laptop; **Rig B**: Used RX 6600 8 GB + 16/32 GB RAM; **Rig C**: Used RTX 3060 12 GB + 16 GB RAM; **Rig D**: Base M4 Mac mini 16 GB):

1.   1.

**Phase 1 - System 1 Perception, Stencil & Grounding Micro-Benchmarks (Weeks 1–3)**: Profile the four-crate Rust Layer 0 + Layer 1 prototype (`opendive-capture`, `opendive-a11y`, `opendive-stencil`, `opendive-reflex`) across recorded 60 Hz desktop workloads (idle desktop, 60 FPS corner PiP video noise, rapid VS Code Electron typing, macOS 26 window close events). Evaluate surgical crop grounding (`GUI-Actor-2B/3B`, `KV-Ground-4B`, `Qwen3.5-2B/4B`, `FastVLM-1.5B`) across all 1,581 **ScreenSpot-Pro** high-resolution professional tasks and 564 **OSWorld-G** samples (scoring the 54 infeasible refusal tasks separately). 
2.   2.

**Phase 2 - Memory Co-Residency, Quantized KV-Slot & Cold-Start Profiling (Weeks 4–5)**: Run 2-hour continuous multi-turn sessions across Rigs A–D, logging peak VRAM/wired UMA, PCIe transfer stalls, and cold versus warm planner TTFT comparing naive dual-model swapping against single-backbone `LiteTrain` + isolated `q4_0` KV slots, `ClassLRU` MoE caching (`35B-A3B`), MTP/DSpark speculative heads, and ANE/OpenVINO NPU partitioning. 
3.   3.

**Phase 3 - End-to-End Hybrid Workflow & Chaos-UI Stress Suite (Weeks 6–8)**: Execute three targeted end-to-end suites: **Suite 3A (PowerPoint Authoring & Visual QA)** comprising 30 multi-slide generation and revision tasks drawn from ICML 2026 **PPT-Eval** and _SlideForge_/_Paper2Poster_ decks (`python-pptx`/COM → PNG export → OCR+VLM overflow check → ≤ 3 reflows → GUI animation polish); **Suite 3B (Cross-App Spreadsheet + Browser + Mail)** comprising 40 workflows bridging Excel/Calc (`openpyxl`/COM/UNO), Chrome (`Rustwright` / `Playwright MCP`), and email modeled on OSWorld 2.0 multi-constraint tasks (such as Task 28 vaccine booking); and **Suite 3C (Dynamic Race, Popup & Injection Chaos Bench)** comprising 50 instrumented harnesses injecting 200–5,000 ms lazy layout shifts, sliding toast overlays, unexpected modals, physical mouse nudges, and **OS-Harm / EIA** adversarial OCR and `aria-label` prompt injections. 
4.   4.

**Phase 4 - Standardized Cross-OS Leaderboard Validation (Weeks 9–10)**: Run reproducible evaluations on the **OSWorld 2.1 Offline Subset** (82 tasks, reporting both strict and partial-credit scores alongside wall-clock minutes and API spend per task), **OSWorld-Verified** (100-task stratified subset), and **WindowsAgentArena**. 

### 8.2 Exact Instrumentation Metrics and Quantitative Go/No-Go Ablation Matrix

Every test run records a structured step-telemetry log capturing six production metrics: (1) **Idle System 1 Overhead** (CPU %, GPU compute %, resident RAM/VRAM MiB, and package watts over 10-minute active user sessions); (2) **Planner TTFT (Cold vs. Warm KV Slot)** and **Per-Step Action Latency (p50 / p95 ms)** decomposed across capture, OCR/AX diffing, VLM prefill/decode, and OS dispatch; (3) **Task Completion Rate (Strict & Partial %)** paired with **LocalLSTC Cross-Step Control-Failure Incidence (**`ANY`**%)**; (4) **Visual Layout Fidelity** on Suite 3A (OCR-outside-shape text-overflow rate %, shape collision rate %, and VLM-as-Judge 1–5 design score); (5) **Temporal & Security Integrity** (stale-click interception rate % and CORA empirical joint harmful-execution rate); and (6) **Economic Cost** (visual + text tokens and USD per completed task and per active hour).

To determine systematically which architectural mechanisms justify production complexity, enforce the following **Eight-Gate Quantitative Ablation Matrix** on Rig C (RTX 3060 12 GB) and Rig D (M4 Mac mini 16 GB):

| Ablation ID & Architectural Hypothesis | Baseline Control Configuration | Proposed Treatment Configuration | Primary Metric(s) Measured | Quantitative Go / No-Go Production Gate |
| --- | --- | --- | --- | --- |
| **A1: Zero-Copy Dirty-Tile Perception vs. Full-Frame Polling** | 2 Hz CPU screenshot readback + full-frame VLM/OCR polling | 60 Hz zero-copy GPU (`DXGI`/`IOSurface`/`DMA-BUF`) + WGSL 32×32 dirty-tile filter + surgical OCR | Idle CPU/GPU %, texture import (µs), static visual tokens/step | **GO** if idle CPU `< 2.0%`, GPU `< 1.5%`, texture import `< 40 µs`, and static-screen VLM tokens `= 0` (**NO-GO** if CPU `> 5%`). |
| **A2: Push AX + Regional OCR Fusion vs. Pure Vision** | Pure-pixel VLM grounding on every GUI step (Agent S3 style) | Push AX (`UIA`/`AXObserver`/`AT-SPI2` + Electron wake) + regional OCR + VLM wake only on ambiguity | VLM calls avoided (%), p50/p95 GUI step latency, WAA SR (%) | **GO** if `≥ 65%` of standard desktop clicks resolve via AX/OCR in `< 35 ms` without waking VLM, and voice reflexes fire at p50 `< 12 ms`, p95 `< 25 ms`. |
| **A3: Surgical ROI + 2-Pass Zoom-In vs. Downscaled Full Screen** | Single-pass 1080p downscaled full-screen grounding (`KV-Ground-4B` / `GUI-Actor-2B`) | 448×448 dirty-context ROI crop + automated 2-pass Zoom-In on dense toolbars (`<24 px` icon spacing) | ScreenSpot-Pro accuracy (%), Grounder p50/p95 latency (ms) | **GO** if ScreenSpot-Pro accuracy rises by `≥ +8.0 pp` (targeting `≥ 74%` w/ `KV-Ground-4B`) while single-crop p50 latency stays `< 260 ms` (`< 450 ms` 2-pass). |
| **A4: Single-Backbone Dual-Slot +**`q4_0`**KV vs. Dual-Model Swapping** | Separate 2B Grounder + 9B Planner hot-swapped on 8 GB GPU (`RX 6600`) w/ FP16 KV | Shared `Qwen3.5-4B/9B` + modular Action Head + isolated persistent `q4_0` KV slots + MTP drafter | Peak VRAM (MiB), PCIe swap stalls, warm vs. cold Planner TTFT (ms) | **GO** if peak VRAM stays `≤ 88%` of physical budget (`0` swap stalls `> 50 ms`), KV footprint drops `≥ 70%`, and warm Planner TTFT is `< 350 ms` (vs. `> 2,500 ms` cold). |
| **A5: L2S/S2L Commitment DSL vs. Implicit Trajectory History** | Turn-by-turn single-action ReAct loop over raw growing chat/screenshot history (`Qwen3.5-9B`) | Explicit LTC state + single-completion L2S multi-step DSL commitment + S2L precedence state machine | OSWorld SR-100 (%), `ANY` control-failure rate (%), System 2 calls/task | **GO** if local 9B OSWorld SR improves by `≥ +10.0 pp` (targeting `≥ 47%–49%`), cross-step control failures drop `< 45%`, and planner calls/task drop `≥ 50%`. |
| **A6: Hybrid Code/COM/Rustwright Bypass vs. GUI-Only** | Pure GUI pointer/keyboard execution across Suites 3A & 3B | 4-tier hybrid routing (`python-pptx`, live Office COM, UNO, `Rustwright` CDP) + GUI fallback | Task SR (%), median steps/task, wall-clock task duration (s) | **GO** if Suite 3B/OSWorld SR rises `≥ +12.0 pp`, median steps drop `≥ 30%`, and wall-clock duration beats GUI-only by `≥ 2.5×`. |
| **A7: Closed-Loop PowerPoint Visual QA vs. Blind Code Generation** | One-shot `python-pptx` script generation without rendering or visual inspection | `python-pptx`/COM → PNG rasterization → OCR/bbox + local VLM critic → `≤ 3` reflows → GUI polish | Text-overflow slide rate (%), shape-collision rate (%), PPT-Eval / VLM rubric (1–5) | **GO** if final rendered text-overflow rate drops from `> 25%` baseline to `< 1.0%`, shape collisions `< 2.0%`, and design rubric reaches `≥ 4.2 / 5.0`. |
| **A8: 60 Hz Stale-Click Guard + CORA Goal-Lock vs. Unprotected Loop** | Direct coordinate dispatch + raw OCR/AX concatenation into planner prompt (Suite 3C) | 3-frame quiescence + `<0.5 ms` pre-click GPU stencil guard + Spotlighting + CaMeL tainting + CORA Goal-Lock (`α = 0.01`) + Unified `RED` Gate | Stale mis-click rate (%), prompt-injection hijack rate (%), benign over-intervention rate (%) | **GO** if stale-target mis-clicks on shifting UIs drop `< 0.5%`, autonomous harmful/injected execution stays `≤ 1.0%`, and benign over-intervention stays `< 20%`. |
