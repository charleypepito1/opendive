Gemini
Sign in
OpenDive v3.3.0 Technical Audit
OpenDive v3.3.0 Deep Technical Audit: Late-2026 Architecture, Model Licensing, and Live-Test Risk Mitigation

OpenDive v3.3.0 enters a desktop-agent landscape reshaped in December 2026 by OpenAI Skydive's WebRTC live-streaming computer use and MIT-licensed open-source challengers such as Freefall and Vercel Labs' agent-desktop. OpenDive's cross-platform Rust/Tauri core, mic_only_on_trigger privacy posture, and strict MIT/Apache-2.0/BSD allowlist differentiate it directly from Skydive's macOS-only $100–$500/month metered subscription. However, this seven-track audit identifies critical late-2026 OS regressions, weight-licensing traps, latency bottlenecks, and Windows 11 first-live-test hazards that v3.3.0 missed. The most urgent defects include macOS 26 Tahoe's broken kAudioProcessPropertyIsRunningInput listener and SpeechTranscriber's lack of custom vocabulary hinting, Gemini 2.5 Flash's default dynamic thinking budget imposing a 35× Time-to-First-Token (TTFT) penalty, Windows 11 Smart App Control hard-blocking unsigned binaries with no override button, and Cross-Site WebSocket Hijacking (CSWSH) exposure on unauthenticated localhost browser bridges.
scaler.com
+ 13

Across Rig A (macOS 26 Tahoe, M1 8 GB RAM, <=750 MiB audio RSS, <=1.5 GB LLM RAM, <250 ms EN + fr-CA slot-filling) and Rig B (Windows 11, RTX 2060 6 GB Turing sm_75, 64 GB DDR4, <150 ms slot-filling), three architectural pivots deliver the highest reliability and latency gains within OpenDive's <=450-line soft file budget. First, replace monolithic LLM routing with a tiered cascade: deterministic Tier-0 HassIL grammars (<5 ms) and WebMCP tool discovery, Tier-1 resident dense Apache-2.0 models (Qwen3-1.7B or Qwen3.5-2B on Rig A; Qwen3-4B-Instruct-2507 on Rig B) constrained to 6–10 token JSON outputs, and Tier-2 speculative cloud Vision (Gemini 2.5 Flash-Lite or Gemini 3 Flash minimal, <1.0 s) with optional offline Qwen3-VL-2B-Instruct on Rig B. Second, compress DOM, UIA, and AX snapshots into 400–800 token skeleton-first maps pinned by documentId + domRevision + fingerprint. Third, harden low-level actuation - contentEditable/React input injection, clipboard privacy markers, Win32 UIPI and HDR capture handling, and localhost bridge authentication - before running the first live Windows 11 test.
developer.chrome.com
+ 13

One evidence-calibration caveat applies throughout this audit: several late-2026 speed and grounding numbers - including OpenAI Skydive's 17×/26× multipliers, Google's Gemini 3.5 Flash OSWorld-Verified score, Opensky's 7-button local VLM timing, Stagehand's token benchmark, and community llama.cpp RTX 2060 throughput reports - originate from vendor announcements, single-developer evaluations, or forum posts rather than independent peer-reviewed suites. Each non-primary figure is attributed inline so OpenDive's team can verify exact hardware thresholds via local profiling before locking v3.4 defaults.
latent.space
+ 4

Q1: Hands-Free Mid-Execution Discourse Triggers Under Privacy Mode

Supporting hands-free mid-execution interrupts ("thank you", "wait", "stop", "merci", "attends", "arrête") strictly during EXECUTING without speaker false triggers or breaching Rig A's <=750 MiB audio RSS cap hinges on solving OS echo-cancellation traps before choosing between open ASR and local keyword spotting (KWS).

Verified Late-2026 Facts

WebRTC Acoustic Echo Cancellation (AEC3) removes speaker playback from microphone audio by comparing a synchronized system-playback reference fed into ProcessReverseStream() against mic frames in ProcessStream() (verify that the exact bundled WebRTC APM crate/wrapper carries a clean BSD-3-Clause license before vendoring). On macOS, calling AVAudioEngine.inputNode.setVoiceProcessingEnabled(true) (VoiceProcessingIO) is reported by audio-recorder developers as a dead end for tap-only capture and adds a hidden reference input stream onto built-in output devices. More disruptively, activating a Bluetooth headset's microphone on macOS forces the link out of high-quality A2DP into low-bitrate Hands-Free Profile (HFP), noticeably degrading YouTube or music playback and causing static or pops. Core Audio Process Taps (AudioHardwareCreateProcessTap + CATapDescription, introduced in macOS 14.2) capture system playback without a kernel audio driver, but require kTCCServiceAudioCapture ("System Audio Recording") and an NSAudioCaptureUsageDescription entry in Info.plist - calling private TCC preflight functions without that plist key aborts the process. Note also that a late-2026 macOS 27.0 bug report documented dual-source clock-drift silence padding during Bluetooth HFP reconnects with Core Audio taps, making explicit reconnect reset handling essential.
recall.ai
+ 8

Active-call detection also exhibits a major macOS 26 regression that OpenDive v3.3.0 would hit if watching per-direction Core Audio properties. Verified on macOS 26.6.2, Core Audio property listeners registered on kAudioProcessPropertyIsRunningInput and kAudioProcessPropertyIsRunningOutput never fire; only kAudioProcessPropertyIsRunning emits callbacks, requiring apps to listen on IsRunning, coalesce bursts over ~50 ms, and re-read IsRunningInput/IsRunningOutput. Similarly, kAudioDevicePropertyDeviceIsRunningSomewhere is device-global and ignores input/output scoping. On Windows, WASAPI IMMDeviceEnumerator::EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, ...) combined with IAudioSessionManager2 and IAudioSessionControl2::GetProcessId reliably identifies AudioSessionStateActive microphone sessions. From the Device-Directed Speech Detection (DDSD) literature, Cornell et al. report a 56% false-reject reduction during device playback via implicit AEC, Apple Machine Learning Research (NeurIPS 2024 AFM workshop) reports a 20–40% false-alarm reduction at 10% fixed false rejects by modeling prior turn context, and Krishna et al. report an 8.4% false-accept improvement when fusing minimal prosodic cues (pitch, voicing, jitter, shimmer).
statspace.app
+ 9

Comparing candidate listening engines reveals sharp memory and licensing constraints. On macOS 26+, Apple's SpeechAnalyzer + DictationTranscriber runs completely on-device inside the network-sandboxed localspeechrecognition XPC daemon (com.apple.speech.localspeechrecognition.sb, verified with zero network traffic via lsof and nettop across 257 test clips) with no 1-minute duration limit, keeping OpenDive's own process RSS low. By contrast, holding whisper.cpp open on Rig A strains the 750 MiB audio RSS ceiling: large-v3-turbo-q5_0 is ~547 MiB on disk and ~1.0 GB in VRAM/RAM, while small fp16 peaks at 873 MB on CPU. Whisper also hallucinates subtitle boilerplate ("Thank you for watching!") on quiet audio or music unless strictly gated by VAD, minimum speech duration, and <|nospeech|> token probability. Moonshine v2 Streaming (MIT, 34M–245M, ~33 MB runtime with ONNX Runtime) is fast, but does not support French STT (French is TTS-only; older non-English non-streaming Moonshine weights carry the non-commercial Moonshine Community License).
github.com
+ 9

For local KWS, openWakeWord (Apache-2.0 runtime) pairs three ONNX graphs (~3.5 MB combined: mel ~1.09 MB, Google Apache-2.0 speech embedding ~1.33 MB, and phrase head ~1.27 MB), executing every 80 ms (~42 M MACs for the shared backbone, +50 k MACs per additional phrase head) within ~50–100 MB RAM including a Python process on a Raspberry Pi. License trap: Models trained through the hosted openwakeword.com service require a $150 single-word or $1,500 permanent commercial license; OpenDive must train custom phrases locally using the open-source synthetic data pipeline. Even then, built-in openWakeWord v0.1 models are English-only, and short monosyllables like "stop" or "wait" suffer elevated false-accept rates against TV/YouTube audio (community testing observed ~2 false triggers/hour on Formula 1 broadcasts even for "Alexa") unless paired with AEC, VAD, and a second-stage verifier. openWakeWord's author recommends microWakeWord (Apache-2.0) for lightweight streaming wake-word detection. Two faster KWS options fail OpenDive's strict allowlist: wakewordlab (22× lower CPU compute than openWakeWord, 37.5 ms cadence) is non-commercial only, and sherpa-onnx-kws-zipformer-gigaspeech-3.3M lacks confirmed commercial clearance on GigaSpeech data (its LibriSpeech fallback is CC-BY-4.0). Permissive auxiliary audio components include Silero VAD v5/v6 (MIT, ~2 MB), Pipecat Smart Turn v3 (BSD-2-Clause, ~8 MB int8 ONNX CPU, as little as ~10–12 ms CPU, 23 languages including English and French), and 3D-Speaker CAM++ (Apache-2.0, ~26–27 MB ONNX, 192-dim embeddings; note WeSpeaker CAM++ and NVIDIA TitaNet-L exports are CC-BY-4.0 and excluded). Speaker verification models require >=1.5 s audio windows (refusing <0.5 s) and remain vulnerable to replay/cloning spoofing, disqualifying them as sub-second "stop" triggers or hard security boundaries.
github.com
+ 24

Architecture Option (Active Strictly During EXECUTING)

	

License Compliance

	

Est. App Audio RSS (M1 8 GB)

	

EN + fr-CA Coverage

	

Speaker/YouTube False-Trigger Risk

	

Mid-Execution Correction Support




A1: Open whisper.cpp + AEC3

	

MIT / Apache-2.0 (verify WebRTC APM BSD-3)

	

High (~600–900+ MiB with small/turbo; risks >750 MiB cap)
reddit.com
+ 2

	

Full EN + fr-CA

	

Medium-High (hallucinates on residual playback without tight VAD + `<

	

nospeech




A2: macOS 26 SpeechAnalyzer (DictationTranscriber) + CoreAudio Tap AEC3

	

Apple OS Framework (no bundled weights)

	

Very Low (model runs in Apple XPC daemon)
github.com

	

Full EN + fr-CA

	

Low-Medium (with AEC3 + playback-energy gating; no Whisper music hallucinations)

	

Full (real-time .volatileResults streaming)
developer.apple.com




B1: Self-Trained openWakeWord / microWakeWord + Silero VAD + AEC3

	

Apache-2.0 + MIT (only if self-trained locally)
github.com
+ 2

	

Very Low (~50–100 MB Python baseline; smaller in native ONNX Runtime)
outspoken.cloud
+ 1

	

Requires bilingual synthetic training per phrase
github.com
+ 1

	

Low for disyllabic phrases ("hold on", "attends", "merci"); High for bare "stop"
reddit.com
+ 1

	

Interrupt only (requires handoff to STT after trigger)




Recommended Hybrid: AEC3 + Silero VAD + Energy Guard -> XPC DictationTranscriber (macOS 26) or Self-Trained KWS (Win 11)

	

Strictly MIT / Apache-2.0 / BSD

	

Well under 750 MiB cap

	

Full EN + fr-CA

	

Lowest (multi-stage echo suppression + discourse filter)

	

Interrupt + seamless follow-up capture

more_horiz
OpenDive v3.4 Recommendations
1.

Strictly scope microphone lifetime to state == EXECUTING (audio/exec_interrupt.rs, <=250 LOC): Open the capture stream only when a multi-step action begins and drop the handle immediately on IDLE, PAUSED, or active external call detection (via macOS 26 kAudioProcessPropertyIsRunning -> IsRunningInput polling or Windows WASAPI eCapture AudioSessionStateActive).
statspace.app
+ 1

2.

Use explicit loopback AEC3 and avoid macOS VoiceProcessingIO: Feed WASAPI Loopback (Windows) or Core Audio Process Tap (macOS 14.2+) into WebRTC AEC3 (ProcessReverseStream -> ProcessStream). Whenever Bluetooth A2DP playback is active on macOS, pin microphone capture to the built-in or wired mic rather than the Bluetooth headset mic to avoid forcing an HFP audio-quality downgrade. Layer an Echo-to-Residual Energy Ratio (ERLE) guard that dynamically raises the trigger threshold whenever loopback RMS is high relative to post-AEC residual energy.
recall.ai
+ 3

3.

Split interrupt detection cleanly by platform: On macOS 26 (Rig A), stream Silero VAD v6-gated audio into a warm XPC SpeechAnalyzer + DictationTranscriber instance (modelRetention: .processLifetime) and match .volatileResults against a scoped bilingual interrupt lexicon ("stop", "wait", "hold on", "thank you", "never mind", "arrête", "attends", "merci", "laisse faire"), allowing "wait, click the second one" to pause and re-plan in one turn. On Windows 11 (Rig B), run Silero VAD v6 (MIT, 2 MB) + locally self-trained Apache-2.0 openWakeWord or microWakeWord heads targeting disyllabic bilingual triggers ("stop now", "hold on", "thank you", "attends", "merci", "arrête"); upon firing, pause immediately and - for "wait"/"attends" - route the next utterance through GPU whisper-server gated by Pipecat Smart Turn v3 (BSD-2-Clause, ~10–12 ms).
github.com
+ 5

Q2: Late-2026 Model Selection, Hybrid MoE vs. Resident VRAM, and Local GUI Vision

Model licensing shifted decisively in 2026: Google released Gemma 4 under plain Apache-2.0, Alibaba shipped Qwen3, Qwen3.5, and Qwen3-VL under Apache-2.0, and Microsoft retrained OmniParser v2's detector (icon_detect_v3) under MIT - yet several popular 2024–2025 models remain legally excluded under OpenDive's strict MIT/Apache-2.0/BSD allowlist.
medium.com
+ 5

2.1 Strict SPDX License Audit and Best 1B–4B Instruct Models

Verifying individual Hugging Face model cards rather than family names prevents licensing violations and exposes a major memory trap in Google's Gemma 4 Edge ("E") series. Although Gemma 4 E2B (~2.3B effective parameters) and Gemma 4 E4B (~4.5B effective parameters) ship under clean Apache-2.0, both use Per-Layer Embeddings (PLE) plus a 262,144-token vocabulary that cannot be quantized down to 4 bits; consequently, E2B holds 4.65B–5.44B total weights and consumes 2.8 GB (Q4_0) to 3.1–3.2 GB (Q4_K_M) in RAM/VRAM - breaching Rig A's 1.5 GB LLM budget - while E4B holds 8B total weights and consumes 5.3 GB Q4_K_M (+1.0 GB mmproj), leaving insufficient VRAM headroom on Rig B alongside Whisper. On Rig B (RTX 2060 6 GB), reserving ~1.0 GB VRAM for whisper-server large-v3-turbo-q5_0 and ~0.8 GB for Windows compositor overhead leaves roughly 4.2 GB usable VRAM for the local LLM, KV cache, and compute buffers.
luxand.com
+ 6

Model

	

Params (Active / Total)

	

Verified SPDX License

	

4-Bit GGUF Weight Size

	

EN + fr-CA & Tool-Calling Assessment

	

Rig A (<=1.5 GB)

	

Rig B (<=4.2 GB Usable VRAM)




Qwen3-0.6B

	

0.6B dense

	

Apache-2.0
medium.com

	

~0.52 GB
promptquorum.com

	

119 langs; /no_think; fastest M1 fallback under RAM pressure

	

Yes (Fast Tier)

	

Smaller than needed




Qwen3-1.7B

	

1.7B dense

	

Apache-2.0
medium.com

	

~1.10 GB (968 MB MLX 4-bit)
llamaperf.com

	

119 langs; /no_think; tiny KV cache; strong short structured JSON
insiderllm.com
+ 1

	

Yes (Primary Winner)

	

Yes




Qwen3.5-2B

	

1.94B text

	

Apache-2.0
futureagi.com
+ 1

	

~1.30 GB Q4 (caution: Ollama defaults Q8 at 2.7 GB)
luxand.com
+ 1

	

Native tool calling; disable thinking (budget=0); Noema QuantReady cuts KL divergence 1.15×
reddit.com
+ 1

	

Yes (Co-Winner)

	

Yes




Qwen3-4B-Instruct-2507

	

4B dense

	

Apache-2.0
dev.to

	

~2.37 GiB (UD-Q4_K_XL) / ~2.50 GB (Q4_K_M)
llamaperf.com
+ 1

	

Non-thinking only (zero reasoning latency spikes); 119 langs; tiny KV footprint; strong tool calling
dev.to
+ 2

	

No (>1.5 GB)

	

Yes (Primary Winner)




Qwen3.5-4B

	

4.66B dense

	

Apache-2.0
dev.to
+ 1

	

~2.60 GB GGUF (~3.10 GB w/ 8K ctx)
localanalysis.ai
+ 1

	

Newer than Qwen3-4B; thinks by default unless disabled; benchmark FP16 Gated DeltaNet speed on sm_75
dev.to
+ 1

	

No

	

Yes (Runner-Up)




Phi-4-mini

	

3.8B dense

	

MIT
futureagi.com
+ 1

	

~2.50 GB
promptquorum.com

	

Native tool tokens; English-skewed, thinner French support
premai.io
+ 1

	

No

	

Yes (EN-biased)




SmolLM3-3B

	

3B dense

	

Apache-2.0
twoody.com
+ 1

	

~2.0–2.2 GB (~3.2 GB w/ ctx)
twoody.com

	

Supports tool calling; thinner community GGUF/quant ecosystem
futureagi.com
+ 1

	

No

	

Yes




Gemma 4 E2B / E4B

	

2.3B/5.4B & 4.5B/8B

	

Apache-2.0 (Apr 2026)
opensource.googleblog.com
+ 1

	

2.8–3.1 GB (E2B) / 5.3 GB (E4B)
luxand.com

	

Unquantized PLE inflates RAM; E2B beats Qwen3.5-2B in quality on 3 benchmarks but prefills 1.24–1.31× slower
cloudinsight.cc
+ 1

	

No (PLE RAM trap)

	

E2B fits; E4B breaches headroom




Qwen2.5-VL-3B-Instruct

	

3B

	

REJECTED (Qwen Research License)
promptquorum.com
+ 2

	

~3.2 GB
promptquorum.com

	

Non-commercial research license (text Qwen2.5-3B license unverified here and superseded by Qwen3/3.5)

	

Disqualified

	

Disqualified




Gemma 3 / 3n

	

1B–4B

	

REJECTED (Gemma Terms of Use)
orcarouter.ai
+ 1

	

~2.5–3.3 GB

	

Custom use restrictions and pass-through terms
roboflow.com

	

Disqualified

	

Disqualified




Llama 3.2 (1B/3B) / Llama 4

	

1B–3B+

	

REJECTED (Llama Community License)
codersera.com
+ 1

	

~2.0 GB (3B)
promptquorum.com

	

700M MAU threshold and branding clauses
codersera.com
+ 1

	

Disqualified

	

Disqualified




LFM 2.5 / LFM 3 (1.7B)

	

1.7B

	

REJECTED (LFM Open License v1.0)
reddit.com
+ 1

	

~1.1 GB

	

Excludes commercial entities >=$10M annual revenue
orcarouter.ai

	

Disqualified

	

Disqualified

more_horiz

(Note: Community testers praise Mistral's Ministral 3 3B Instruct 2512 for non-English/French tool calling, but its exact SPDX license was not independently verified in the audited sources and must be checked on its Hugging Face card before considering inclusion.)
futureagi.com
+ 1

An analytical memory-bandwidth check explains why output-token compression is mandatory to clear <250 ms on Rig A. Apple's M1 provides 68 GB/s unified memory bandwidth. Using the standard bandwidth-ceiling approximation (tok/s ≈ effective bandwidth ÷ weight size), a 1.1 GB Qwen3-1.7B Q4_K_M checkpoint operating at ~75–80% effective bandwidth (~52 GB/s) tops out around ~47 tok/s (~21 ms/token). Emitting a verbose 30-token JSON CommandForm would take ~630 ms in decode alone - breaching 250 ms before prompt prefill even starts. Enforcing a tight GBNF grammar that caps CommandForm output to 6–10 tokens ({"a":2,"r":14} or {"c":"nav","v":"x.com"}) reduces estimated M1 decode time to ~130–210 ms; combined with KV-cache prefix reuse on the static system prompt, Rig A clears <250 ms when paired with Tier-0 HassIL rules (<5 ms) for fixed commands.
llmcheck.net
+ 4

On Rig B (RTX 2060 6 GB), Qwen3-4B-Instruct-2507 (Q4_K_M, 2.5 GB, Apache-2.0) is the strongest resident pick. Because it supports only non-thinking mode, it guarantees predictable per-turn latency, and its weights plus KV cache fit cleanly inside the ~4.2 GB VRAM budget left beside whisper-server. No independent RTX 2060 6 GB benchmark for Qwen3-4B-Instruct-2507 was found in the sources; reference community data shows Qwen3-4B Q4_K_M hitting 85.0 tok/s decode / 5,288 tok/s prefill on an NVIDIA L4, 99.2 tok/s on an RX 5700 XT 8 GB, and an estimated ~60 tok/s on RTX-class GPUs - placing an 8-token warm-prefix JSON pick well under 150 ms once validated locally with llama-bench.
dev.to
+ 4

2.2 Sparse MoE Qwen3-30B-A3B in DDR4 vs. Resident 3B–4B VRAM Model

Community llama.cpp benchmarks clearly rule out DDR4-offloaded Qwen3-30B-A3B (Apache-2.0, 17.7–18.6 GB Q4_K_M/UD-Q4_K_XL) for interactive <150 ms grounding on Rig B, even with 64 GB DDR4 RAM. While -ngl 99 -ot ".ffn_.*_exps.=CPU" keeps VRAM footprint down to ~2.6 GB on an RTX 2060 6 GB laptop, offloading routed experts to DDR4 severely bottlenecks both prefill and decode:
medium.com
+ 2

Qwen3-30B-A3B Execution Mode (Community llama-bench / Live Reports)

	

Prefill pp512 (tok/s)

	

Decode tg128 (tok/s)

	

Estimated 800-Token Grounding Turn




Full VRAM Baseline (Unsloth UD-Q4_K_XL, no CPU offload)
reddit.com

	

3,494.4

	

160.1

	

~0.29 s (impossible on 6 GB VRAM)




Hybrid GPU + RAM (-ot ".ffn_.*_exps.=CPU")
reddit.com

	

339.5 (~10.3× drop)

	

23.8

	

~2.78 s (2.36 s prefill + 0.42 s decode)




RTX 2060 6 GB + DDR4 (-ot exps=CPU, laptop / desktop community tests)
reddit.com
+ 1

	

Not reported (RAM-bound)

	

~11.0 (range 8–19)

	

>3.0 s (>20× over 150 ms budget)




CPU-Only Quad-Channel DDR4-3000 (ik_llama, Threadripper 1950X)
reddit.com

	

100.2

	

17.6

	

~8.55 s

more_horiz

Even on a tuned desktop reporting 20.8 tok/s median decode via Quantprobe, DDR4-bound prompt evaluation (~100–340 tok/s) turns a single 800-token DOM snapshot into a 2.4–8.0 second wait - over 16× slower than Rig B's 150 ms interactive target. Community evaluations also observe that Qwen3-30B-A3B's reasoning reliability feels closer to a 10–12B dense model than a 30B dense model. Recommendation: Keep Qwen3-4B-Instruct-2507 100% resident in RTX 2060 VRAM for interactive turns, and reserve Qwen3-30B-A3B (or Qwen3.6-35B-A3B, Apache-2.0) strictly as an opt-in asynchronous background worker in 64 GB DDR4 for non-interactive jobs.
github.com
+ 2

2.3 Local GUI Vision Grounding on RTX 2060 6 GB vs. AX/DOM + Text LLM + Cloud Vision

Local GUI Vision / Grounding Model

	

Verified SPDX License

	

Size / VRAM Footprint

	

<1.5 s Feasibility on RTX 2060 6 GB?

	

Audit Verdict




Qwen3-VL-2B-Instruct

	

Apache-2.0
promptquorum.com
+ 2

	

1.11 GB Q4_K_M weights (~2.9 GiB VRAM at 8K ctx incl. 1 GiB buffers; 1.9 GB Ollama)
promptquorum.com
+ 1

	

Promising (~1.14 s in Opensky's 7-button test, 7/7 accuracy) - single-dev benchmark (hardware unspecified); must verify on sm_75
htx.com

	

Best Apache-2.0 opt-in offline vision fallback on Rig B




Qwen3-VL-4B-Instruct

	

Apache-2.0
promptquorum.com
+ 1

	

3.3 GB Q4 download (+ KV/mmproj)
promptquorum.com
+ 1

	

No (2.33 s in Opensky benchmark; tight VRAM beside Whisper)
htx.com

	

Too slow for interactive fallback




OmniParser v2 (icon_detect_v3 + icon_caption)

	

MIT (Updated July 2026): icon_detect_v3 (YOLOv9-E) & Florence-2 icon_caption are MIT; legacy icon_detect (Ultralytics YOLOv8) remains AGPL-3.0-only
huggingface.co
+ 2

	

Dual-stage (YOLOv9-E + Florence-2)

	

Full pipeline: No (0.6 s on A100, 0.8 s on RTX 4090; no RTX 2060 benchmark, expected >2 s). Detector-only (icon_detect_v3) is far lighter
huggingface.co

	

Never bundle legacy AGPL icon_detect; optionally use MIT icon_detect_v3 solely for Set-of-Mark boxes




UI-TARS-1.5-7B

	

Apache-2.0
essamamdani.com
+ 1

	

~8–16 GB VRAM required
essamamdani.com

	

No (exceeds 6 GB VRAM)

	

Requires offloading; too slow




Holo1 / Holo1.5

	

7B: Apache-2.0; 3B: REJECTED (inherits Qwen Research License from Qwen2.5-VL-3B); 72B: non-commercial
github.com
+ 1

	

7B exceeds 6 GB VRAM w/ Whisper

	

No

	

3B legally barred; 7B too heavy




Qwen2.5-VL-3B-Instruct

	

REJECTED (Qwen Research License)
promptquorum.com
+ 2

	

3.2 GB
promptquorum.com

	

Disqualified by license (7B is Apache-2.0 but exceeds 6 GB w/ Whisper)
promptquorum.com

	

Do not use




ShowUI-2B / OS-Atlas / UGround-V1

	

ShowUI-2B: MIT on Apache-2.0 Qwen2-VL-2B; OS-Atlas: Apache-2.0 (4B uses InternVL-2, verify base); UGround-V1: Qwen2-VL base (weights SPDX unverified in sources)
huggingface.co
+ 4

	

~1.5–3 GB (2B–4B)

	

No independent RTX 2060 speed benchmark found; Qwen2-VL is deprecated on Ollama
promptquorum.com

	

Superseded by Qwen3-VL-2B-Instruct

more_horiz

Recommendation: Retain AX/DOM numbered grounding + resident small text LLM as the primary path (<200 ms, deterministic, immune to layout shift), escalating to Cloud Vision (<1.0 s) for unlabeled canvas/icon widgets, and offering Qwen3-VL-2B-Instruct (Apache-2.0) strictly as an opt-in offline privacy fallback on Rig B.
aismith.dev
+ 3

Q3: Compact High-Recall DOM, Windows UIA, and macOS AX Element Maps

Keeping interactive perception maps within 400–800 tokens is essential for both latency and accuracy on 1.5B–4B models. Raw e-commerce or SPA HTML routinely runs 100k–114k tokens. In Stagehand's September 2026 browser benchmark (vendor evaluation), default Playwright MCP accessibility snapshots consumed a median 97k tokens/task (75% success, 31 s), whereas Stagehand v4's hybrid pruned DOM + AX extension snapshot cut consumption by 67% to 32k tokens/task while reaching 100% success in 18 s. Stagehand's companion format comparison further found that its pruned DOM + AX tree costs 1.58×–2.45× (median 1.74×) Browser-Use's tokens per page, while Browser-Use's pure indexed interactive DOM missed active <option> selection state on 3 read tasks. On dense desktop Electron apps such as Slack, Vercel Labs' Apache-2.0 Rust CLI agent-desktop demonstrated that a two-stage skeleton-first snapshot (snapshot --skeleton followed by snapshot --root) shrinks JSON accessibility payloads by 79%, from ~17.3 KB down to ~3.6 KB.
bytetunnels.com
+ 3

Verified Architectural Patterns Across Frameworks

Four verified design primitives combine cleanly to solve Shadow DOM traversal, modal deltas, and stale-target crashes (note: primary implementation details for Vimium's hint-scoring heuristics and Skyvern's DOM pruner were not documented in the audited late-2026 sources, though their core viewport hit-test and vision-assisted concepts are directly covered by the frameworks below):

Browser-Use (buildDomTree.js & ClickableElementProcessor): Recursively walks document.body, open shadowRoot trees (capturing YouTube's ytd-* Web Components), same-origin iframe.contentDocument, and contenteditable="true" editors; immediately skips its own HIGHLIGHT_CONTAINER_ID to prevent self-indexing; propagates isParentHighlighted downward so child icon spans never create duplicate click refs; and hashes every interactive node via a 3-part signature (parent branch path + key attributes + XPath) to highlight newly mounted modals/dropdowns with *[32]*.
agentdevhub.com

D2Snap (arXiv 2508.04412) & Playwright ARIA Snapshots: D2Snap retains interactive elements intact while running post-order hierarchical merging of redundant container wrappers (div/section/main) so layout grouping survives without markup bloat; Playwright's ariaSnapshot() supplies compact role, accessible name, and checked/selected/expanded states.
arxiv.org
+ 2

Vercel Labs agent-desktop (Apache-2.0, Rust): Uses snapshot-scoped refs (@s8f3k2p9:e8), enforces headless AX/UIA actuation by default (--headed only when physical pointer input is required), and fails safely with STALE_REF or AMBIGUOUS_TARGET rather than clicking displaced coordinates.
medium.com
+ 2

WebMCP (navigator.modelContext, Chrome 149–156 Origin Trial, W3C TPAC Oct 2026): Lets websites expose callable JSON-Schema tools directly in the active tab (imperatively or via declarative HTML form attributes), cutting agent computational overhead by ~67% in early benchmarks while reusing existing browser auth.
developer.chrome.com
+ 3

OpenDive v3.4 Recommendations: Unified <=800-Token Map & Pinning Contract

Split perception across three focused modules (ext/dom_map.ts, desktop/ax_uia_map.rs, core/ref_pin.rs, each <=350 LOC):

1.

Check WebMCP first (Tier 0): Inspect navigator.modelContext and declarative form tool attributes in Chromium browsers before walking the DOM; if a matching tool schema exists, pass it directly to the local LLM.
developer.chrome.com
+ 1

2.

Build a viewport-pruned, occlusion-tested DOM map (ext/dom_map.ts): Traverse document.body, open shadowRoot (ytd-*), same-origin iframes, and contenteditable roots with Browser-Use's HIGHLIGHT_CONTAINER_ID and isParentHighlighted guards. Retain interactive HTML/ARIA controls (preserving checked, selected, expanded, and input value attributes that pure Browser-Use indices omit) plus scrollable containers (scrollHeight > clientHeight, emitting scroll percentage [@scroll:feed 24%]). Drop elements outside viewport ± 150 px and run a center-point document.elementsFromPoint(cx, cy) hit-test to eliminate controls hidden behind modals or sticky bars. Cap at 55–65 ranked elements (prioritizing Browser-Use *NEW* delta nodes, active dialog subtrees, and primary viewport controls) serialized in ~9 tokens/line (~500–650 tokens total): #14 btn "Subscribe" [sel=0] (780,420) *NEW*.
agentdevhub.com
+ 2

3.

Apply skeleton-first pruning on dense desktop apps (desktop/ax_uia_map.rs): On macOS AX (after programmatically setting AXManualAccessibility = true on Electron PIDs) and Windows UIA (via bounded TreeWalker), detect dense windows (>120 controls such as Slack/Discord/VS Code). Emit a shallow landmark skeleton (~150 tokens) first and expand only the focused or utterance-relevant container into the remaining ~500-token budget.
electronjs.org
+ 1

4.

Enforce documentId + domRevision + fingerprint pinning (core/ref_pin.rs): Mint a random documentId per navigation or HWND+PID, increment domRevision on a 50 ms debounced MutationObserver (web) or snapshot counter (desktop), and compute a 64-bit fingerprint = fnv1a(tag/controlType + role + normalizedName + parentBranchPath + siblingIndex + 16px-quantized-bbox). When the local LLM returns {"r":14,"a":"click"}, check documentId and domRevision; if domRevision advanced (e.g., live video counter or feed update), permit execution only if exactly one live node matches fingerprint and passes a fresh hit-test / IsOffscreen == false check. Otherwise emit STALE_REF and re-snapshot automatically instead of mis-clicking.
flaviocopes.com
+ 1

Q4: Cutting Cloud Vision Fallback Latency From 2.6–4.8 s to <1.2 s

OpenDive v3.3.0's 2.6–4.8 s cloud Vision fallback latency stems primarily from three avoidable configuration traps: default hidden reasoning tokens, oversized image uploads/patch multipliers, and capturing screenshots after STT finalization.

Verified Late-2026 Facts

On Google's direct API, Gemini 2.5 Flash defaults to thinkingBudget: -1 (dynamic thinking). Artificial Analysis measured Gemini 2.5 Flash TTFT at 14.94 s with reasoning enabled versus 0.43 s with thinkingBudget: 0 - a 35× latency penalty - while Gemini 2.5 Flash-Lite (thinking disabled by default) recorded 0.29 s TTFT, the fastest across Artificial Analysis's catalog. On OpenRouter, Gemini 2.5 Flash-Lite averaged 0.36 s (Priority) / 0.42 s (Standard) TTFT and 1.04 s (Priority) / 1.19 s (Standard) end-to-end latency at 164–185 tok/s. Google AI Studio offers a Free Tier for Flash-Lite (with the explicit caveat that free-tier prompts may be used to improve Google products); paid-tier pricing is $0.10/1M input, $0.40/1M output, and $0.01/1M cached input, with no product-improvement data reuse.
openrouter.ai
+ 3

Lifecycle and parameter hygiene also matter in late 2026. Google scheduled Gemini 2.5 Flash for Vertex AI discontinuation on October 16, 2026, migrating production search/agent endpoints toward Gemini 3.5 Flash (preview June 24, 2026; native computer use, 78.4 self-reported OSWorld-Verified, Google-stated 289 tok/s, $1.50/$9.00 per 1M), Gemini 3.6 Flash, and GA Gemini 3.7 Flash. Gemini 3 Flash (gemini-3-flash-preview, $0.50 in / $3.00 out, $0.05 cached, Free Tier on AI Studio) uses thinkingLevel: minimal rather than thinkingBudget - passing both parameters in the same request returns an HTTP 400 error. Gemini 3 and 4 models also introduce per-image media_resolution: low (280 tokens), medium (560 tokens), high (1,120 tokens), and ultra_high, compared with Gemini 2.5's flat 258 tokens per standard page/tile.
openrouter.ai
+ 9

On OpenAI's non-Claude alternatives, GPT-5 mini (High) averaged 34.18 s TTFT on Azure, while non-reasoning GPT-4.1 mini ($0.40/$1.60, $0.10 cached) measured 1.34 s p50 / 4.34 s p95 TTFT on OrcaRouter and 2.01 s on Artificial Analysis - already exceeding a 1.2 s E2E budget before image transmission. GPT-4.1 nano ($0.10/$0.40) achieves <500 ms TTFT, and GPT-5.4 mini ($0.75/$4.50) falls in the 500 ms–2 s TTFT band. Crucially, starting with GPT-4.1 and GPT-5, OpenAI replaced 512-px tiles with 32×32-pixel patches (up to 1,536 base tokens) and multiplies patch counts by 1.62× for mini and 2.46× for nano; thus a 1024×1024 screenshot bills ~1,659 tokens on gpt-4.1-mini/gpt-5-mini and ~2,519 tokens on nano (unless forced to detail: low at 85 tokens, which blurs small UI buttons).
artificialanalysis.ai
+ 5

Finally, do not use Gemini Live API for tool-calling Vision fallback. A 30-session October 2026 bug study on gemini-3.8-live and LiveKit issue #2249 documented that toolCallCancellation is never emitted on interrupted tool calls, dropped functionResponse calls permanently wedge microphone input silently, and speaker echo frequently trips server-side VAD. Stateless HTTP/2 keep-alive requests are both cleaner and more reliable.
discuss.ai.google.dev
+ 1

OpenDive v3.4 Recommendations: <1.2 s Cloud Vision Blueprint
1.

Primary Endpoint Routing (vision/cloud_fast.rs, <=220 LOC): Default to gemini-2.5-flash-lite (free-tier compatible with an explicit data-usage disclosure toggle; $0.10/$0.40 paid) for fast visual disambiguation, escalating to gemini-3-flash (thinkingLevel: minimal) or GA gemini-3.7-flash / gemini-3.5-flash only on low-confidence responses or dense multi-pane UIs. Always explicitly enforce thinkingBudget: 0 (2.5 series) or thinkingLevel: minimal (3.x series).
openrouter.ai
+ 5

2.

Speculative Window Capture & Smart Resolution Control: Trigger active-window capture and downscaling to 1024 px longest edge (768 px on compact dialogs) immediately upon VAD speech-end onset - before STT finishes - removing capture and JPEG quality 72–75 encoding from the critical path. Because vision APIs bill by pixel dimensions or media_resolution rather than file size, JPEG 72–75 trims upload wire time without hurting button legibility; pair this with Gemini media_resolution: medium (560 tokens) for full windows and low (280 tokens) for region crops.
apicostcalc.com
+ 2

3.

Hybrid Set-of-Mark (SoM) + [0, 1000] Coordinate Escape Hatch: ICLR 2026 and late-2026 grounding evaluations confirm that selecting from numbered Set-of-Mark tags outperforms raw coordinate regression on smaller MLLMs, while normalized [0, 1000] coordinates handle unlabeled canvas targets. Render high-contrast numeric markers onto the offscreen screenshot from available AX/UIA rectangles (or MIT icon_detect_v3 boxes on Rig B) and constrain output to a 4–8 token JSON object: {"m":14} (marker hit) or {"xy":[512,340]} (normalized fallback).
proceedings.iclr.cc
+ 2

4.

Warm HTTP/2 Connections + Prefix Caching: Keep a persistent TLS/HTTP/2 pool open and pin the static system prompt + JSON schema prefix to capture Google's 90% cache-read discount ($0.01/1M on Flash-Lite). Under an illustrative engineering latency budget - 0 ms speculative capture + ~80–120 ms warm HTTP/2 upload (depending on ISP) + 360–430 ms measured TTFT + ~30–40 ms 6-token decode at 164–185 tok/s - p50 cloud fallback lands in the ~0.5–0.6 s range, well below 1.2 s.
openrouter.ai
+ 2

Q5: Phonetic and Bilingual (EN + fr-CA) STT Robustness

Eliminating "x.com" -> "eggs.com", "openx.com", and Franglais mishears ("ouvre Discord", "va sur GitHub", "ouvre ex point com") without hijacking ordinary commands requires fixing a macOS 26 API mismatch, reframing Whisper prompts, and restricting phonetic rewrites strictly to typed intent slots.

Verified Late-2026 Facts

On macOS 26 Tahoe, SDK audits and Apple's Speech documentation reveal a crucial divergence: SpeechTranscriber does not accept vocabulary hints, whereas DictationTranscriber explicitly supports AnalysisContext.contextualStrings and SFCustomLanguageModelData (.customizedLanguage) (and legacy SFSpeechRecognizer accepts SFSpeechRecognitionRequest.contextualStrings, capped at ~100 phrases). Using SpeechTranscriber for short command dictation therefore silently forfeits Apple's on-device domain biasing.
github.com
+ 3

On Windows (whisper.cpp / whisper-server), HTTP params.prompt maps directly to wparams.initial_prompt (truncated at ~224 tokens). In single-developer hold-to-talk dictation testing, a raw comma-separated term list (Claude, PostgreSQL, Qwen) barely improved proper-noun recall, whereas sentence-framed prompts ("The following words are spelled exactly as shown: ...") substantially improved spelling accuracy because Whisper conditions on prior prose context. Setting no_context = true (condition_on_previous_text=False) prevents hallucinated carry-over loops on short utterances, and reading the focused window title/class at hotkey press enables dynamic context biasing. Stock whisper.cpp still lacks built-in trie hotword boosting (open issue #1979). Looking beyond Whisper on Rig B, two Apache-2.0 multilingual ASR models merit evaluation for v3.5: Qwen3-ASR-0.6B (Apache-2.0, 52 languages/dialects incl. EN & FR, 92 ms TTFT, runs int8 via sherpa-onnx) and Granite Speech 4.1 / 5.0 2B (Apache-2.0, 6 languages incl. EN & FR, with native keyword-list biasing for names and jargon on 4.1 2B). By contrast, Kyutai STT and Parakeet TDT v3 are CC-BY-4.0 and SenseVoice uses a restrictive FunASR license, disqualifying all three. (While one blog test noted a French fine-tuned Whisper small checkpoint hit 2% WER vs. 17% for large-v3-turbo, that test covered only five sentences and requires broader fr-CA validation before replacing large-v3-turbo-q5_0.)
github.com
+ 8

For post-STT fuzzy matching, permissive packages include RapidFuzz (MIT), jellyfish (BSD: Soundex, Metaphone, Jaro-Winkler, Damerau-Levenshtein), and metaphone (BSD: Double Metaphone). However, standard American Soundex and English Metaphone distort French/Québécois phonology (silent final consonants, qu/c -> k, eau/au -> o, and "x" pronounced /iks/ in fr-CA vs. /ɛks/ in English), and no dedicated MIT/BSD French FONEM crate was verified in the audited sources. Meanwhile, spontaneous English and French disfluency studies (including the CID and PFC French corpora) demonstrate that roughly 80% of speaker self-repairs are resolved by deleting the reparandum and interregnum preceding explicit editing terms ("wait no", "I mean", "actually", "pardon", "euh non", "je veux dire", "plutôt") before command parsing.
github.com
+ 8

OpenDive v3.4 Recommendations: Four-Stage Bilingual Pipeline
1.

Use DictationTranscriber (shortDictation preset) on macOS 26 (stt/macos_dictation.swift, <=250 LOC): Populate AnalysisContext.contextualStrings[.general] up to Apple's ~100-term cap (30 open-tab domains + 40 installed apps + 30 pinned bookmarks/aliases) and compile an SFCustomLanguageModelData profile for high-collision short domains (x.com, github.com, localhost) and Franglais verbs.
github.com
+ 2

2.

Send dynamic sentence-framed initial_prompt + no_context=true to Windows whisper-server: Build a punctuated <=180-token prompt at trigger time combining focused window metadata with top user domains/apps (e.g., "Voice commands in English and français québécois. Exact spellings: x.com, YouTube, Discord, Brave, VS Code, Notion, GitHub, {focused_window_terms}.").
reddit.com
+ 2

3.

Run deterministic pre-slot cleanup (<=140 LOC): Strip spoken self-repairs around EN/fr-CA editing terms ("open eggs, wait no, open GitHub" -> "open GitHub") and split glued verb-domain tokens ("openx.com", "ouvreyoutube.com") whenever a command prefix (open|go to|launch|ouvre|va sur) is concatenated directly to a token containing a known TLD or installed app name.
ufal.mff.cuni.cz
+ 1

4.

Resolve phonetics strictly inside typed slots (stt/phonetic_slot.rs, <=250 LOC): Never rewrite raw transcripts globally. Parse the CommandForm first (HassIL or local LLM), then run fuzzy phonetic matching only inside target_domain, target_app, and target_tab slots against an index carrying three keys per bookmark/app/tab: ASCII-folded lowercase, Double Metaphone (BSD), and a lightweight ~40-line French/Franglais phonetic key (normalizing ph->f, qu/c->k, eau/au->o, ou->u, ch->S, dropping silent trailing e/s/t/x, and mapping spoken domain prefixes ex/eggs/ix/ixe + dot com / point com -> x.com). Enforce three anti-hijack guardrails: (a) skip rewriting if the raw slot already matches an installed app, open tab, or history domain, or sits inside a freeform query slot ("search eggs" stays untouched); (b) require composite similarity >=0.84; and (c) require a top-1 vs. runner-up margin >=0.12 (otherwise display a 1-second micro-choice pill).
aclanthology.org
+ 2

Q6: Windows 11 RTX 2060 First-Live-Test Risk Audit

No crate-specific regressions unique to Rust windows 0.62.2 surfaced in the audited sources; instead, the five critical first-live-test hazards stem from underlying CUDA 12/13 Turing limits, Win32 WGC/DPI/HDR behavior, UIA COM timeouts, Windows 11 Smart App Control, and Ctrl+Space global hotkey collisions.

Risk Area

	

Verified Late-2026 Failure Mode

	

Severity

	

Concrete Pre-Test Mitigation




1. CUDA 12/13 Turing sm_75 (whisper-server & llama.cpp)

	

CUDA 13.0–13.5 dropped Maxwell/Pascal/Volta, making Turing (sm_75) the minimum supported floor and requiring NVIDIA driver branch 580+ (branch 525+ for CUDA 12). Turing lacks native BF16 Tensor Cores (FP16/INT8 only). Stock whisper.cpp Windows releases lack prebuilt Vulkan fallback and hit CUBLAS mismatches.
gpusmith.com
+ 7

	

Critical

	

Implement Whisper.net-style runtime probing (cudaRuntimeGetVersion): try CUDA 13 -> CUDA 12.6 (-arch=sm_75) -> Vulkan -> CPU. Bundle cublas64/cudart64 and VC++ 2022 Redistributable. Pass -fa on + FP16 compute + q8_0 KV cache to llama.cpp (never BF16).
arnon.dk
+ 4




2. WGC on Multi-Monitor Mixed-DPI, HDR, & Borderless Games

	

GetWindowRect includes ~7–8 px invisible Win11 resize borders versus DWMWA_EXTENDED_FRAME_BOUNDS; PER_MONITOR_AWARE v1 disagrees with physical coordinates on mixed-DPI setups. HDR displays output R16G16B16A16_FLOAT scRGB frames that clip in naive SDR encoders. Elevated games or dual-GPU mismatches yield black frames, and WGC can stall on completely static desktops.
github.com
+ 6

	

High

	

Declare PerMonitorV2 in the app manifest and compute click boxes exclusively from DWMWA_EXTENDED_FRAME_BOUNDS. Capture R16G16B16A16Float on HDR monitors and tone-map (ITU-R BT.2390 EETF or Reinhard) to SDR before JPEG. Set IsBorderRequired = false (effective unpackaged on Win11 26200). Add a 150 ms WGC frame timeout falling back to DXGI Desktop Duplication for static screens, and compare process tokens to report PERM_DENIED instead of silent black frames.
github.com
+ 6




3. UIA IUIAutomationCacheRequest Hangs (Electron / Discord / Brave)

	

IUIAutomation2::TransactionTimeout defaults to 20 seconds (ConnectionTimeout = 2 s). FindAll(TreeScope_Subtree) hangs on WebViews/Electron and dumps 17+ KB trees. ValuePattern.SetValue silently fails on non-compliant controls, while Chrome's LegacyIAccessiblePattern.SetValue forcibly steals focus (WAI) and fails when minimized.
learn.microsoft.com
+ 5

	

Critical

	

Query IUIAutomation2 at init and lower ConnectionTimeout = 500 ms and TransactionTimeout = 1200 ms. Run UIA on a dedicated COINIT_MULTITHREADED worker behind a 400 ms Rust watchdog. Replace FindAll with depth-bounded TreeWalker (depth <=14, <=250 nodes) and minimal IUIAutomationCacheRequest (AutomationElementMode_None). Drive Brave/Chrome through the browser extension rather than UIA.
learn.microsoft.com
+ 3




4. Windows Defender SmartScreen & Smart App Control (SAC)

	

On clean Windows 11 installs, Smart App Control blocks unsigned downloaded executables outright with NO "Run anyway" button. Antivirus tools can also quarantine unsigned SendInput/hook automation binaries.
github.com
+ 2

	

Critical (Release) / Medium (Local Dev)

	

For releases: sign both inner .exe sidecars (whisper-server, llama-server) and the NSIS/MSI installer via Azure Artifact Signing ($9.99/mo, formerly Trusted Signing) using Tauri v2 signCommand + dotnet tool install -g --prerelease sign (not deprecated Azure.CodeSigning) with mandatory RFC 3161 timestamping (note SmartScreen reputation still starts at zero and builds over days/weeks). For local first-live-test: build locally (no Mark-of-the-Web) and exclude target/ in Defender.
github.com
+ 3




5. Ctrl+Space Hotkey Collisions

	

Globally intercepted outside File Explorer by PowerToys Peek, and collides with Microsoft Pinyin / CJK IMEs, VS Code / JetBrains IntelliSense, Excel column select, games (LCtrl+Space), and macOS multi-language Input Source switching (critical for EN + fr-CA users).
stackoverflow.com
+ 3

	

High

	

Remove Ctrl+Space as the default trigger. Default Windows to Win+Alt+Space or double-tap/hold Right Ctrl (and Option+Space or Fn/Globe hold on macOS). Validate RegisterHotKey return codes on startup and surface a conflict banner (like WSnip).
github.com

more_horiz
Q7: Product/UX Gaps vs. OpenAI Skydive & Freefall - Plus Missed Architectural Blind Spots
Late-2026 Competitive Baseline

OpenAI launched Skydive on December 14, 2026 inside the macOS 26+ ChatGPT and Codex apps, streaming 30 FPS desktop video and live mic audio over WebRTC to GPT-6.1 Terra. OpenAI claims 17× Default / 26× Fastest response-time speedups (up to ~300 clicks/min in Fastest mode, ~2 minutes vs. 11 minutes on OSWorld 2.1, and reaction times beating the 273 ms human median). Within 24 hours, the MIT-licensed Freefall (walidboulanouar/freefall, macOS 14+, surging from 2.6k day-1 stars to 6.3k–12.4k stars in late-December trackers) and Opensky appeared alongside OpenDive.
scaler.com
+ 5

Hands-on reviews immediately exposed two structural Skydive weaknesses that OpenDive can exploit. First, metered quota anxiety: Pro 100 ($100/mo) grants only 5 hours/week and Pro 500 ($500/mo) grants just 2.7 hours/week on Fastest mode, while silently draining shared ChatGPT/Codex limits whenever the mic is open. Second, dangerous eagerness: ZDNET's reviewer watched Skydive publish article edits without confirmation and fire prematurely mid-instruction. Meanwhile, Freefall earned rapid adoption via four sharp primitives: Dry-run pre-click target previews, Background mode by default (headless AX clicking without hijacking the user's mouse), 1 ms built-in local commands, and a built-in MCP Server enabling IDEs like Cursor and Codex to drive the desktop.
zdnet.com
+ 5

Highest-Leverage UX Primitives: Build Now vs. Ruthlessly Defer

Product / UX Primitive

	

Leverage vs. Skydive & Freefall

	

Verdict

	

Implementation Scope (<=450 LOC/file)




Subtle Pre-Click Target Preview + Human-Yield Pause

	

Matches Skydive's visual trust overlays & Freefall's Dry-run while eliminating "dangerously eager" misclicks.
scaler.com
+ 2

	

BUILD NOW (P0)

	

Non-focus-stealing click-through highlight ring (~180 ms preview on state-changing clicks; opt-in Deliberate/Dry-Run mode). Instant pause on physical input (LLKHF_INJECTED == 0 / non-private CGEvent).
scaler.com
+ 2




Headless-First Actuation + Smart Turn v3 Endpointing + Double-Esc Kill

	

Beats Skydive by never stealing the mouse on AX/DOM clicks and never interrupting mid-sentence.
medium.com
+ 3

	

BUILD NOW (P0)

	

Default to headless AX/UIA/DOM actions (--headed pointer fallback only for canvas/games). Gate execution on Pipecat Smart Turn v3 (BSD-2-Clause, ~10–12 ms) + confirm gate on send/pay/publish/delete.
medium.com
+ 3




Auto-Suggested Personal Macros (Log-and-Promote -> HassIL)

	

Compiles repeated multi-step tasks into <5 ms zero-LLM voice commands.
github.com
+ 1

	

BUILD NOW (P1)

	

Log (app/domain, normalized_intent, ref_chain) locally in SQLite; after 3 identical repeats, surface a toast "Save as instant voice shortcut?" emitting a deterministic Apache-2.0 HassIL rule (<=250 LOC).




Scoped Transactional Undo Stack ("undo that" / "annule ça")

	

Directly lowers voice-action anxiety without heavy OS snapshotting.
repository.gatech.edu

	

BUILD NOW (P1)

	

Maintain a 10-step ring buffer of OpenDive's own actions: reopen closed tab, history.back(), execCommand('undo') / Cmd+Z / Ctrl+Z on dictated text, and reverse local file moves (<=220 LOC).




Built-In Cross-Platform MCP Server Facade

	

Matches Freefall's top developer hook - plus Windows 11 support, which Skydive and Freefall currently lack.
rohitsharma.live
+ 2

	

BUILD NOW (P1)

	

Expose OpenDive's snapshot, act, and preview primitives over stdio MCP (<=180 LOC) behind explicit per-session consent.




Background Multi-Tab Synthesis / "Voice Fill Handle"

	

High demo flash, high failure rate (tab drift, token bloat, expanded prompt-injection surface).
stagehand.dev
+ 1

	

DEFER (v3.5+)

	

Protect sub-second single-focus speed and reliability first. Track Google's A2UI (v0.8 preview, Q4 2026 v1.0 target) later only for declarative, client-owned confirmation cards.
a2ui.sh
+ 1

more_horiz
Six Architectural Blind Spots OpenDive v3.3.0 Missed
1.

Localhost WebSocket Hijacking (CSWSH, CWE-1385) and Chrome MV3 30-Second Service Worker Death: If OpenDive's extension talks to the Rust daemon over ws://127.0.0.1:<port> without exact-match Origin: chrome-extension://<pinned-id> validation and a randomized per-session handshake/first-frame token, any malicious webpage can hijack the socket and drive the desktop - the exact bug class exploited in CVE-2026-25253 (Moltbot/OpenClaw), and Chrome's Private Network Access still does not block CSWSH against private/localhost IPs. Simultaneously, Chrome terminates idle MV3 service workers after 30 seconds, wiping module globals (masked whenever DevTools is open). Fix: Prefer Chrome Native Messaging (stdio restricted by allowed_origins + a pinned public "key" in manifest.json so unpacked builds keep a stable extension ID); if keeping WebSockets, enforce exact Origin + random bearer token, ping every 20–25 s (Chrome 116+ extends SW lifetime on active WS traffic), and persist state in chrome.storage.session.
safeguard.sh
+ 10

2.

React Controlled-Input and Rich-Text (contentEditable) Actuation Failures: Direct el.value = text silently fails on React controlled inputs because React patches the instance setter and updates its private value tracker, causing onChange to skip. Likewise, innerHTML and synthetic input events vanish on ProseMirror, TipTap, Slate, and Lexical editors (Notion, Slack, Confluence, Gumroad). Fix (ext/text_insert.ts, <=120 LOC): For <input>/<textarea>/<select>, invoke the native prototype setter (Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, text), matching the exact prototype) followed by bubbling input and change events; for [contenteditable="true"], focus and call document.execCommand('insertText', false, text) line-by-line (deprecated, yet still the universal path that updates ProseMirror/Lexical models and preserves undo history); for Monaco/CodeMirror, fall back to privacy-marked clipboard paste instead of chrome.debugger (which displays an intrusive debugging banner).
dev.to
+ 6

3.

macOS CGEvent 20-Character Truncation, 250 ms Input Suppression, and macOS 26 Global Monitor Crash: CGEventKeyboardSetUnicodeString carries an undocumented 20-character limit that silently truncates longer strings. CGEventSourceSetLocalEventsSuppressionInterval defaults to 0.25 seconds, suppressing physical mouse/keyboard input after each posted event and breaking instant human yield. On macOS 26, NSEvent.addGlobalMonitorForEvents also crashes with a Bus error inside GlobalObserverHandler. Fix: Chunk Unicode CGEvent posts in <=20-code-unit loops; create a kCGEventSourceStatePrivate source with suppression interval 0.0 and tag injected events with a magic kCGEventSourceUserData (field 42) so OpenDive's CGEventTap (replacing NSEvent.addGlobalMonitorForEvents) cleanly separates physical human input from agent actuation.
stackoverflow.com
+ 4

4.

Windows SendInput UTF-16 Surrogate Pairs and Silent UIPI Drops: Sending non-BMP Unicode (emojis/symbols above U+FFFF) via KEYEVENTF_UNICODE requires splitting into UTF-16 surrogate pairs and posting [high_down, low_down, high_up, low_up] in one batched SendInput array (never cInputs = 1). Critically, when User Interface Privilege Isolation (UIPI) blocks injection into an elevated window, SendInput fails silently - neither its return value nor GetLastError() reports UIPI blocking. Fix: Compare target process integrity tokens before actuation to fail explicitly with PERM_DENIED, and inspect LLKHF_INJECTED (0x10) inside WH_KEYBOARD_LL to trigger instant human yield.
stackoverflow.com
+ 7

5.

Clipboard-Borrow Privacy Leaks and Lazy Promise Destruction: Borrowing the OS clipboard to paste dictated text leaks private utterances into Windows Win+V Clipboard History / Cloud Clipboard and macOS clipboard managers (e.g., Maccy), while naively copying all NSPasteboard types forces lazy promised data (multi-megabyte app objects) to materialize and breaks them on restore. Fix: Stamp org.nspasteboard.TransientType + org.nspasteboard.AutoGeneratedType (macOS) and ExcludeClipboardContentFromMonitorProcessing + CanIncludeInClipboardHistory = DWORD(0) + CanUploadToCloudClipboard = DWORD(0) (Windows) onto every borrowed paste. Skip reading/restoring items carrying ConcealedType or Windows private-clipboard flags, and verify changeCount / clipboard sequence numbers before restoring so newer user copies are never clobbered.
github.com
+ 9

6.

Indirect Prompt Injection via Screen, DOM, and Ambient Audio: Cybernews's Freefall review and late-2026 audio-agent security research warn that untrusted webpage text, adversarial aria-label strings, or ambient audio can hijack screen-watching/listening agents even after initial task approval. Fix: Strictly delimit untrusted DOM/AX/OCR payloads from system instructions (also stopping local LLMs from answering dictated questions instead of transforming them), forbid untrusted page text from invoking OS-level shell/file/clipboard tools without explicit confirmation, and auto-pause capture over a configurable sensitive-app/domain blocklist (password managers, banking, medical portals).
arxiv.org
+ 5

Prioritized Implementation Roadmap for OpenDive v3.4

To ship these upgrades cleanly within the <=450-line file budget and de-risk the Windows 11 first live test, execute nine sequential milestones across three sprints:

1.

Harden browser IPC (ext/bridge_auth.ts + native_messaging.rs, ~180 LOC): Pin Chrome extension "key", migrate to Chrome Native Messaging or enforce exact Origin + random session token, and move MV3 state into chrome.storage.session.
secra.es
+ 3

2.

Harden Windows UIA (win/uia_walker.rs, ~280 LOC): Lower IUIAutomation2 timeouts (500 ms / 1200 ms), move calls onto a dedicated MTA thread with a 400 ms watchdog, and switch FindAll to bounded TreeWalker + skeleton-first Electron pruning.
medium.com
+ 3

3.

Harden Windows WGC & CUDA probing (win/wgc_capture.rs, ~260 LOC; win/cuda_probe.rs, ~150 LOC): Enable PerMonitorV2, DWMWA_EXTENDED_FRAME_BOUNDS, R16G16B16A16Float HDR tone-mapping, IsBorderRequired = false, 150 ms DXGI fallback, elevation checks, CUDA 13 -> CUDA 12.6 (sm_75) -> Vulkan -> CPU probing, and a non-colliding default hotkey replacing Ctrl+Space.
github.com
+ 6

4.

Patch OS input & clipboard safety (platform/input_safe.rs & platform/clipboard_borrow.rs, ~240 LOC each): Implement 20-char CGEvent chunking, 0.0 s suppression interval, CGEventTap (replacing crashing macOS 26 NSEvent monitor), Win32 UTF-16 surrogates + UIPI token checks, and macOS/Windows transient clipboard privacy markers.
github.com
+ 6

5.

Lock strictly permissive local models & GBNF grammars: Ship Qwen3-1.7B / Qwen3.5-2B Q4_K_M (Rig A) and Qwen3-4B-Instruct-2507 Q4_K_M (Rig B) with 6–10 token GBNF JSON schemas, plus opt-in Qwen3-VL-2B-Instruct offline fallback on Rig B.
dev.to
+ 3

6.

Deploy unified DOM/AX/UIA maps & DOM text insertion (ext/dom_map.ts, ext/text_insert.ts, core/ref_pin.rs, <=350 LOC each): Combine WebMCP Tier-0 discovery, Shadow DOM + delta hashing, ARIA states, documentId + domRevision + fingerprint pinning, and React/execCommand('insertText') insertion.
developer.chrome.com
+ 4

7.

Cut cloud Vision fallback under 1.2 s (vision/cloud_fast.rs, ~220 LOC): Route to gemini-2.5-flash-lite (thinkingBudget: 0) and gemini-3-flash (thinkingLevel: minimal, media_resolution: medium), trigger speculative JPEG-72 capture on VAD speech-end, and use hybrid Set-of-Mark + [0, 1000] coordinates.
openrouter.ai
+ 3

8.

Upgrade bilingual EN + fr-CA STT (stt/macos_dictation.swift + stt/phonetic_slot.rs, ~250 LOC each): Switch macOS 26 short commands to DictationTranscriber + AnalysisContext.contextualStrings, send sentence-framed initial_prompt + no_context=true on Windows whisper-server, strip EN/fr-CA self-repairs, and add slot-scoped Double Metaphone + French phonetic matching.
github.com
+ 4

9.

Ship EXECUTING-only interrupt gate, UX polish, & release signing (audio/exec_interrupt.rs, ~240 LOC): Wire loopback AEC3 + ERLE guard + Silero VAD v6 + macOS 26 IsRunning-aware XPC DictationTranscriber / Windows self-trained Apache-2.0 openWakeWord/microWakeWord + Smart Turn v3 endpointing, pre-click target preview + human-yield pause, scoped 10-step undo stack, HassIL macro suggestions, stdio MCP facade, and Azure Artifact Signing in CI.
scaler.com
+ 8

Sources & References (262)
scaler.com
[1]
OpenAI Skydive Explained: How ChatGPT Learned to Watch Your
latent.space
[2]
OpenAI's Skydive makes for 10x-26x faster Realtime Computer Use
rohitsharma.live
[3]
OpenAI Skydive Explained: Real-Time Computer Use, Pricing
medium.com
[4]
Vercel agent-desktop: Rust Computer Use for AI Agents - Medium
zdnet.com
[5]
I tried OpenAI's stunning Skydive agent - it's fast, dangerously eager
statspace.app
[6]
Which app made that beep? Tracing system sounds on macOS
github.com
[7]
Voice input: project-aware vocabulary hints for speech-to-text #27752
github.com
[8]
Add configurable on-device ASR with language and contextual
openrouter.ai
[9]
Gemini 2.5 Flash API - Pricing, Quickstart & Provider Comparison
intuitionlabs.ai
[10]
Reasoning Tokens and Thinking Budgets: Cost vs Accuracy
github.com
[11]
bug(windows): unsigned release binaries are blocked by Smart App
safeguard.sh
[12]
CWE-1385 Missing Origin Validation in WebSockets (CSWSH)
blog.includesecurity.com
[13]
Cross-Site WebSocket Hijacking Exploitation in 2025
christian-schneider.net
[14]
Cross-Site WebSocket Hijacking (CSWSH)
developer.chrome.com
[15]
WebMCP | AI in Chrome - Chrome for Developers
github.com
[16]
OHF-Voice/hassil: Intent parsing for Home Assistant - GitHub
dev.to
[17]
Best Open-Source Structured Data Extraction Models for Financial
openrouter.ai
[18]
Gemini 2.5 Flash Lite - API Pricing & Benchmarks - OpenRouter
htx.com
[19]
OpenAI Skydive Got Reverse-Engineered Right After Launch ... - HTX
luxand.com
[20]
On-Device LLM Benchmarks - Tool Calling on 30+ Open Models
stagehand.dev
[21]
Why Playwright MCP uses so many tokens (and how to fix context
agentdevhub.com
[22]
How Browser-Use Reads Live Web Pages - AgentDevHub
github.com
[23]
Clipboard managers save every dictation: mark our temporary paste
learn.microsoft.com
[24]
SendInput function (winuser.h) - Win32 apps | Microsoft Learn
dev.to
[25]
Why input.value = 'x' doesn't fill a React form (and what actually works)
github.com
[26]
Review: clipboard text QUILL borrows for a paste is recorded by
github.com
[27]
WSnip/README.md at master - hjc4869 - GitHub
reddit.com
[28]
Qwen 3 Performance: Quick Benchmarks Across Different Setups
digitalapplied.com
[29]
Gemini 3.5 Flash Computer Use: Agentic Automation - Digital Applied
recall.ai
[30]
Acoustic echo cancellation: What you need to know | Recall.ai Blog
github.com
[31]
GitHub - BozhengLong/meetrec: One-click meeting recorder in your
stackoverflow.com
[32]
VoiceProcessingIO Audio Unit adds an unexpected input stream to
support.apple.com
[33]
If sound quality is reduced when using Bluetooth headphones with
mjtsai.com
[34]
Why Is Bluetooth Sound Quality Bad on My Mac? - Michael Tsai
recadio.com
[35]
Why Is Bluetooth Sound Quality Bad on My Mac - Recadio
reddit.com
[36]
Fix for sudden downgraded Bluetooth audio when ... - Reddit
statspace.app
[37]
Per-app volume on macOS without an audio driver - Stat Space
github.com
[38]
core-audio-tap + Bluetooth HFP: both stems padded with exact
github.com
[39]
macOS: "Audio Input In Use" / "Active Audio Input" never ... - GitHub
learn.microsoft.com
[40]
About WASAPI - Win32 apps | Microsoft Learn
pub.dev
[41]
win32_gui library - Dart API - Pub.dev
learn.microsoft.com
[42]
Is it possible to get status or event when Device Microphone is using
autohotkey.com
[43]
Stop Windows Beep - AutoHotkey Community
opc.csdn.net
[44]
Virtual Audio Cable 64位虚拟音频线缆工具实战应用
arxiv.org
[45]
Selective Attention System (SAS): Device-Addressed Speech ... - arXiv
machinelearning.apple.com
[46]
Device-Directed Speech Detection for Follow-up Conversations
github.com
[47]
oliv/benchmark/dictation-transcriber.md at main - GitHub
issoh.co.jp
[48]
SpeechAnalyzerの使い方｜iOS 26/27の音声認識APIとSwift実装 - 一創
reddit.com
[49]
Subgen update: now on whisper.cpp (NVIDIA, Intel/AMD iGPUs
pypi.org
[50]
topai-faster-whisper - PyPI
shattered.io
[51]
Whisper.cpp einrichten: Version 1.9.6, 12 Schritte [2026] - shattered.io
reddit.com
[52]
Notes from building a two-stage local dictation pipeline (whisper.cpp
news.ycombinator.com
[53]
New models and developer products | Hacker News
github.com
[54]
Moonshine AI - GitHub
micdrop.dev
[55]
Best Open Source Speech to Text Models in 2026: 10 Ranked
github.com
[56]
GitHub - agent-sh/parlar: Voice conversation mode for coding agents
github.com
[57]
GitHub - dscripka/openWakeWord: An open-source audio wake
github.com
[58]
openWakeWord/notebooks/training_models.ipynb at main - GitHub
outspoken.cloud
[59]
Raspberry Pi Wake Word Detection (Python + openWakeWord)
github.com
[60]
ubermorgenland/wakewordlab: On-device wake word detection
openwakeword.com
[61]
Commercial License - OpenWakeWord
community.home-assistant.io
[62]
[Tool] openwakeword-train - train your own wake words locally
reddit.com
[63]
How do you do offline wake word detection when the user ... - Reddit
home-assistant.io
[64]
Year of the Voice - Chapter 4: Wake words - Home Assistant
blog.platypush.tech
[65]
The state of voice assistant integrations in 2024 - Platypush
community.home-assistant.io
[66]
Year of the Voice - Chapter 4: Wake words - Page 9 - Blogs
context7.com
[67]
microWakeWord (ohf-voice/micro-wake-word) - Context7
github.com
[68]
What licence do the pre-trained keyword spotting models have
ruoqijin.com
[69]
ASR in 2025-2026: A Deep Dive into Speech Recognition
menuagentic.com
[70]
Changelog - Agentic AI Wiki
opengauntlet.com
[71]
Text-to-Speech Systems Compared - OpenGauntlet
github.com
[72]
pipecat-ai/smart-turn - GitHub
huggingface.co
[73]
README.md · pipecat-ai/smart-turn-v3 at ... - Hugging Face
huggingface.co
[74]
nikioth/titanet-large-coreml - Hugging Face
huggingface.co
[75]
CAM++ 3D-Speaker 200k speakers (192-dim) - ONNX export
github.com
[76]
GitHub - modelscope/3D-Speaker: A Repository for Single
github.com
[77]
MODEL_SELECTION.md - Core-AI-Framework-Lab - GitHub
localai.io
[78]
Voice Recognition - LocalAI
arxiv.org
[79]
Stealthy Concurrent Audio Prompt Injections against Multimodal
vocal.com
[80]
Automatic Speaker Verification (ASV) Spoofing Attacks
developer.apple.com
[81]
Speech - Forums - Apple Developer
github.com
[82]
Embeddings Manager Memory Leak in 0.17.1 fills up ... - GitHub
openwakeword.com
[83]
OpenWakeWord - Train Custom Wake Words for Home Assistant
ssrubin.com
[84]
"Fixing" macOS Bluetooth Headphone Audio Quality Issues with
medium.com
[85]
Qwen3: The Hybrid Reasoning Model That Changes What - Medium
futureagi.com
[86]
Small Language Models for Agentic AI (2026) - Future AGI
huggingface.co
[87]
microsoft/OmniParser-v2.0 - Hugging Face
github.com
[88]
microsoft/OmniParser: A simple screen parsing tool towards pure
opensource.googleblog.com
[89]
Gemma 4: Expanding the Gemmaverse with Apache 2.0
promptquorum.com
[90]
Run Qwen2.5-VL & Qwen3-VL Locally 2026: Ollama Setup Guide
orcarouter.ai
[91]
Gemma 4: Every Size in the Family Explained - OrcaRouter
canitrun.dev
[92]
Gemma 4 E2B VRAM Requirements: Runs on 8 / 12 / 16 GB GPUs
cloudinsight.cc
[93]
Gemma 4 Hardware Requirements: RAM, VRAM and GPU
snehal.ai
[94]
Gemma 4: Everything You Need to Know About Google's Most
insiderllm.com
[95]
What Can You Actually Run on 4GB VRAM? - InsiderLLM
promptquorum.com
[96]
Local LLM on a Laptop (2026): 8GB, 16GB & Apple Silicon
llamaperf.com
[97]
Qwen3 benchmarks: tokens per second by GPU - llamaperf
premai.io
[98]
15 Best Lightweight Language Models Worth Running in 2026
twoody.com
[99]
What LLM can I run locally? Free calculator for Mac and PC - Twoody
reddit.com
[100]
Gemma 4 E2B and Qwen 3.5 2B on a Raspberry Pi 5 with Ollama
reddit.com
[101]
Noema QuantReady: Gemma 4 E2B and Qwen3.5 2B with up to 2x
reddit.com
[102]
Best sub-3B models for a low-spec HP t620 Thin Client 16GB RAM?
reddit.com
[103]
We did years of research so you don't have to guess your GGUF
localanalysis.ai
[104]
Kann ich Qwen3.5 4B lokal ausführen? Speicher, Tempo und
edubruell.github.io
[105]
Local Models with tidyllm - GitHub Pages
reddit.com
[106]
Optimizing Qwen3.6 / Qwen3.8-27B on 16GB VRAM ... - Reddit
d-central.tech
[107]
Local LLM Agent-Capability - Tool-Calling Reliability by Model
news.smol.ai
[108]
Model: chatgpt | AINews
codersera.com
[109]
Gemma 4 Guide: E2B, E4B, 26B MoE & 31B Open Weights (2026)
dev.to
[110]
Qwen Is Faster Without Drafting, Gemma Has Better Quality
huggingface.co
[111]
Qwen/Qwen2.5-VL-3B-Instruct · License - Hugging Face
github.com
[112]
README.md - xocialize/qwen25vl-mlx-swift - GitHub
roboflow.com
[113]
Gemma Model License and Pricing - Roboflow
cloudinsight.cc
[114]
Gemma 4 Complete Guide 2027: Google's Open Source Models
orcarouter.ai
[115]
LFM3 vs Qwen3.8-27B: 16x Gap, 9% on Instruction Following
llmcheck.net
[116]
Gemma 4 E2B on M1: ~44 tok/s (est.), RAM & Setup | LLMCheck
news.ycombinator.com
[117]
Show HN: LLMs can generate valid JSON 100% of the time
willitrunai.com
[118]
Qwen 3 4B VRAM: needs 8.1GB at Q4_K_M - Will It Run AI
reddit.com
[119]
[GUIDE] Running Qwen-30B (Coder/Instruct/Thinking) with CPU
reddit.com
[120]
Qwen3-30B-A3B 是大多数人一直在等的: r/LocalLLaMA - Reddit
reddit.com
[121]
Thread for CPU-only LLM performance comparison : r/LocalLLaMA
github.com
[122]
GitHub - FedericoTs/quantprobe: Run a 110B on a 2016 PC with 16
quelllm.fr
[123]
Meilleur LLM local pour coder : Devstral, Qwen3-Coder | QuelLLM.fr
huggingface.co
[124]
wangkanai/qwen3-vl-2b-instruct - Hugging Face
huggingface.co
[125]
Qwen/Qwen3-VL-2B-Instruct - Hugging Face
zxo.com
[126]
Qwen3-VL-2B-Instruct GGUF (unsloth): Sizes, VRAM, Commands
huggingface.co
[127]
wangkanai/qwen3-vl-4b-instruct - Hugging Face
freakyjolly.com
[128]
Best Local Vision and Video LLMs for Consumer GPUs (2026)
github.com
[129]
cua/libs/cua-driver/docs/perception-third-party-notices.md at main
essamamdani.com
[130]
Computer-Use & Desktop AI Agents (Skydive & OSS) - Essa Mamdani
eesel.ai
[131]
Alternatives à Qwen-UI-Agent : 8 agents GUI utilisables en 2026
github.com
[132]
Awesome-CUA-iOS/docs/models.md at main - GitHub
modelscope.cn
[133]
Holo1.5: Foundational Models for Computer Use Agents - ModelScope
huggingface.co
[134]
LibreYOLO/LibreShowUI2b · Hugging Face
huggingface.co
[135]
Salesforce/grounding_dataset · Datasets at Hugging Face
github.com
[136]
UGround/README.md at main - OSU-NLP-Group - GitHub
huggingface.co
[137]
osunlp/UGround-V1-7B - Hugging Face
github.com
[138]
[ICLR'25 Oral] UGround: Universal GUI Visual Grounding ... - GitHub
aismith.dev
[139]
AI Browser Automation: DOM vs Accessibility Tree vs Vision | AISmith
arxiv.org
[140]
Exploring DOM Downsampling for LLM-Based Web Agents - arXiv
bytetunnels.com
[141]
LLM-Powered Data Extraction: Schema-Driven Scraping with
stagehand.dev
[142]
6 ways to translate a web page into LLM context using Python
arxiv.org
[143]
Exploring DOM Downsampling for LLM-Based Web Agents - arXiv
renderscreenshot.com
[144]
Screenshot vs DOM vs Accessibility Tree: Token Costs
flaviocopes.com
[145]
A deep dive into agent-desktop - Flavio Copes
dev.to
[146]
Let AI Agents Use Your Computer's Apps, Without Screenshots
flowtivity.ai
[147]
What Is WebMCP? Making Your Website Agent-Ready in 2026
accessibilitychecker.org
[148]
Site Capabilities for Agents: WebMCP as a W3C Standard
w3c-cg.github.io
[149]
WebMCP Technical Notes - GitHub Pages
tdcommons.org
[150]
Clicked Is Not Committed: Correlating Browser and Computer-Use
electronjs.org
[151]
Accessibility - Electron
aistudio.google.com
[152]
Gemini 2.5 Flash-Lite - Google AI Studio
docs.cloud.google.com
[153]
Agent Search release notes | Google Cloud Documentation
therundown.ai
[154]
Gemini 3 Flash Review: Specs, Pricing & Migration - The Rundown AI
hai.stanford.edu
[155]
Artificial Intelligence Index Report 2 0 2 6 - Stanford HAI
blog.google
[156]
Build with Gemini 3 Flash: frontier intelligence that scales with you
llmgateway.io
[157]
Gemini 3 Flash (Preview) API Pricing, Providers & Benchmarks
aistudio.google.com
[158]
Media resolution - Gemini API | Google AI Studio
docs.cloud.google.com
[159]
Image understanding | Gemini platform | Google Cloud Documentation
aistudio.google.com
[160]
Document understanding - Gemini API - Google AI Studio
artificialanalysis.ai
[161]
GPT-5 mini: API Provider Performance Benchmarking & Price Analysis
economize.cloud
[162]
OpenAI gpt-4.1-mini Pricing - Economize Cloud
artificialanalysis.ai
[163]
GPT-4.1 mini - Intelligence, Performance & Price Analysis
orcarouter.ai
[164]
GPT-4.1 Mini API - Pricing & Benchmarks - OpenAI - OrcaRouter
llmgateway.io
[165]
How to Choose the Right LLM for Your Use Case in 2026
apicostcalc.com
[166]
How Image Tokenization Works - API Cost Calculator
discuss.ai.google.dev
[167]
toolCallCancellation never sent for an interrupted tool call on gemini
github.com
[168]
toolChoice:'none' drops tool calls without emitting a functionResponse
github.com
[169]
Antigravity-Manager/CHANGELOG_EN.md at main - GitHub
proceedings.iclr.cc
[170]
ref-adv: exploring mllm visual reasoning - ICLR Proceedings
arxiv.org
[171]
Context-Efficient 3D Annotation with MLLMs via Tri-Planes - arXiv
arxiv.org
[172]
NorthCUA Technical Report - arXiv
developer.apple.com
[173]
Recognizing speech in live audio | Apple Developer Documentation
github.com
[174]
[FEATURE] Meeting Domain vocabulary hints for Whisper ... - GitHub
pub.dev
[175]
whisper_ggml 1.9.2 | Flutter package - Pub.dev
github.com
[176]
fono/CHANGELOG.md at main · bogdanr/fono - GitHub
github.com
[177]
Using hotwords to "bias" transcription (or limit the vocabulary in
aclanthology.org
[178]
Improving Speech Recognition with Jargon Injection - ACL Anthology
researchgate.net
[179]
(PDF) Qwen3-ASR Technical Report - ResearchGate
marktechpost.com
[180]
Best Open Speech Recognition (ASR) Models in 2026 - MarkTechPost
github.com
[181]
licensure/licenses.csv at main - GitHub
pypi.org
[182]
jellyfish - PyPI
arxiv.org
[183]
Steganographic Backdoor Attacks in NLP: Ultra-Low Poisoning and
aclanthology.org
[184]
ACL 2013 51st Annual Meeting of the Association for Computational
ufal.mff.cuni.cz
[185]
Speech Reconstruction – Overview of State-of-the-art Systems
mt-archive.net
[186]
Processing Self Corrections in a speech to speech system
journals.openedition.org
[187]
Auto-interruptions et disfluences en français parlé dans quatre
research.dial.uclouvain.be
[188]
Automatic Detection and Annotation of Disfluencies in Spoken
researchgate.net
[189]
(PDF) Automatic Detection and Annotation of Disfluencies in Spoken
manual.manticoresearch.com
[190]
Integration > Apache Superset - Manticore Search Manual
gpusmith.com
[191]
CUDA Compute Capability Table: Every GPU, sm_75 to sm_121
reddit.com
[192]
Running a P40, P100, V100, M40 or MI50? Here's the last CUDA
linuxcapable.com
[193]
How to Install NVIDIA CUDA Toolkit on Ubuntu 26.04, 24.04, and
github.com
[194]
[CUDA] cannot compile for sm60 with CUDA 13 toolkit #7000 - GitHub
reddit.com
[195]
I forked ik_llama.cpp and built my own quant format for "landfill" GPUs
scrieb.com
[196]
How to run OpenAI Whisper on Windows 10 and 11 - Scrieb
github.com
[197]
Releases · ggml-org/whisper.cpp - GitHub
arnon.dk
[198]
Matching CUDA arch and CUDA gencode for various NVIDIA
github.com
[199]
install.ps1 - unslothai/unsloth - GitHub
nuget.org
[200]
Whisper.net 1.9.1 - NuGet
docs.shel.sh
[201]
fp16 vs. bf16 - sHEL
github.com
[202]
即時翻譯擷取改用Windows.Graphics.Capture，把「不抓到自己的疊
github.com
[203]
fbugri-rgb/PaneCast: Cast individual application windows ... - GitHub
github.com
[204]
Wobbly Windows - ramensoftware/windhawk-mods - GitHub
screensnap.pro
[205]
OBS Black Screen on Windows: 8 Fixes (2026)
yostream.io
[206]
OBS Black Screen on Game Capture: 9 Fixes That Work - Yostream
visioforge.com
[207]
Changelog and Release Notes - VisioForge Help
github.com
[208]
NeuralScreen/TECHNICAL.md at main - perseval-BLR - GitHub
agent-browser.dev
[209]
Windows | agent-desktop
learn.microsoft.com
[210]
IUIAutomation2::get_TransactionTimeout (uiautomationclient.h)
autohotkey.com
[211]
UIAutomation with a focus on Chrome - Page 21 - AutoHotkey
stackoverflow.com
[212]
Windows UIAutomation sometimes hangs other apps - Stack Overflow
stackoverflow.com
[213]
IUIAutomationValuePattern SetValue has no effect - Stack Overflow
issuetracker.google.com
[214]
LegacyIAccessiblePattern.SetValue should not focus the window
learn.microsoft.com
[215]
IUIAutomationCacheRequest (uiautomationclient.h) - Win32 apps
learn.microsoft.com
[216]
Trusted Signing: SmartScreen "unrecognized app" on correctly
keyq.cloud
[217]
Windows Code Signing with Azure Trusted Signing: End-to-End Guide
stackoverflow.com
[218]
Ctrl + Space not showing any suggestion in VS Code - Stack Overflow
superuser.com
[219]
Ctrl+Space not working anywhere? - Super User
github.com
[220]
Peek Activation key interferes with other applications instead of
learn.microsoft.com
[221]
Ctrl + Spacebar not registering - Microsoft Q&A
cybernews.com
[222]
Freefall AI agent emergesafter OpenAI Skydive launch - Cybernews
goodailist.com
[223]
Good AI List - Open Source AI
pcmag.com
[224]
OpenAI Wants to Replace Your Mouse, Keyboard With Skydive
gadgetsnow.indiatimes.com
[225]
OpenAI Skydive Could Give My Father His Computer Back By Voice
blog.markkulab.net
[226]
Control Your Mac by Voice with Freefall, Preview Actions Before
learn.microsoft.com
[227]
KBDLLHOOKSTRUCT (winuser.h) - Win32 apps - Microsoft Learn
github.com
[228]
CGEventTypes.h - GitHub
repository.gatech.edu
[229]
Error Correction Techniques for Handwriting, Speech, and other
a2ui.sh
[230]
Introduction to A2UI: The Future of Agent-Generated UI
agentpatterns.ai
[231]
A2UI: Framework-Agnostic Generative UI Standard for Agents
secra.es
[232]
WebSocket Security: CSWSH, Hijacking and Pentesting - Secra
developer.chrome.com
[233]
The extension service worker lifecycle - Chrome for Developers
dev.to
[234]
Manifest V3 Service Workers: Why Your Chrome Extension Keeps
developer.chrome.com
[235]
Native messaging - Chrome for Developers
developer.chrome.com
[236]
Manifest - key | Chrome Extensions
plasmo.com
[237]
How to Create a Consistent ID for Your Chrome Extension - Plasmo
developer.chrome.com
[238]
What's new in Chrome 116 for Extensions | Blog
reddit.com
[239]
A quick tip for dealing with Manifest V3 Service Worker sleeping issues
arafatcro.com
[240]
A/B test variation won't stick on a React input? | Arafatcro
dev.to
[241]
The Only Way to Programmatically Insert Text Into Rich Text Editors
steadytype.app
[242]
Auto typing Chrome extensions: what works in web editors
stackoverflow.com
[243]
Changing input text of a React app using javascript - Stack Overflow
stackoverflow.com
[244]
execCommand() is now obsolete, what's the alternative?
developer.mozilla.org
[245]
Document: execCommand() method - Web APIs | MDN
stackoverflow.com
[246]
CGEventKeyboardSetUnicodeStr
apple.stackexchange.com
[247]
Is it possible to keystroke special characters in AppleScript?
developer.apple.com
[248]
CGEventSourceSetLocalEventsS
stackoverflow.com
[249]
Using SendInput to send unicode characters beyond U+FFFF
stackoverflow.com
[250]
SendInput won't send basic Unicode to some windows
learn.microsoft.com
[251]
Surrogates and Supplementary Characters - Win32 apps
stackoverflow.com
[252]
What is wrong with my use of SendInput function? - Stack Overflow
stackoverflow.com
[253]
SendInput() function doesn't work inside game (C++) - Stack Overflow
stackoverflow.com
[254]
Replacing latest item with second-latest item in NSPasteboard
nspasteboard.org
[255]
NSPasteboard.org: Identifying and Handling Transient or Special
learn.microsoft.com
[256]
Clipboard Formats - Win32 apps - Microsoft Learn
stackoverflow.com
[257]
How can I copy something to the Clipboard without it showing up in
reddit.com
[258]
hidden privacy flags, how copied files really work, and why focus
awesomecopy.app
[259]
How NSPasteboard Works - Apple's Clipboard API Explained
dev.to
[260]
Keeping Passwords and API Keys Out of a Clipboard History on
github.com
[261]
Review: Clipboard Collector appends and saves every system-wide
startupdefense.io
[262]
Voice Assistant Manipulation Threats and Security Insights
Report unsafe content
Opens in a new window