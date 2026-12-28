# OpenDive Security & Threat Model

OpenDive is built on a single foundational rule: **Code > Model**. No language model, browser DOM node, accessibility tree label, or third-party MCP server is trusted to enforce safety boundaries on its own. Every confidence gate, destructive-action block, sensitive-app blindfold, prompt-injection delimiter, subprocess sandbox, and hardware kill switch is implemented deterministically in Python/Rust code.

---

## 1. Threat Model & Trust Boundaries

| Surface | Threat | Code-Owned Mitigation |
|---|---|---|
| **Ambient audio & background speech** | False activation or misrouted casual conversation triggering OS actions | Strict activation gate (`IDLE` never routes ambient speech) + fail-closed System-1 `top1_prob` & `margin` gate + `"other_or_unclear"` rejection. |
| **Destructive or external actions** | Model under-estimates risk of deleting files, sending messages, submitting payments, or changing OS settings | Deterministic regex & MCP target overrides (`safety_gate.py`) evaluate risk **first**, forcing **Red** (hard pause requiring explicit human approval) regardless of model score. |
| **Sensitive windows (passwords, banking, incognito)** | Tier-2 AX/DOM inspection or Tier-3 screenshots leaking credentials or private browsing sessions | Hard code-owned **Sensitive-App Blindfold** blocks AX/DOM reads, screenshots, and Q&A before model gating or execution. |
| **Indirect prompt injection via web pages / UI labels** | Malicious web page text or WebMCP tools hijacking the Tier-2 planner LLM | `<untrusted_ui_state>` delimiters with iterative tag escaping (`ax_pruner.py`), mandatory `@playwright/mcp --no-webmcp`, unconditional denial of `browser_run_code_unsafe`. |
| **Runaway or hijacked MCP agents** | Agent seizing pointer globally, bypassing screen lock, or leaking orphan background daemons | Hardened `ocu mcp` env (`ALLOW_GLOBAL_POINTER_FALLBACKS` unset, `DISABLE_APP_AGENT_PROXY=1`, Locked Use stripped), `start_new_session=True` + `os.killpg` stdin-EOF `< 500 ms` teardown. |
| **Audio / screen privacy & cloud training** | Raw microphone PCM or screenshots persisting to disk or being used to train third-party models | Volatile RAM-only PCM & screenshots (`save_debug_artifacts = false` default); `allow_unpaid_training_providers = false` default. |
| **Loss of human physical control** | Synthetic clicks triggering macOS 0.25 s input suppression or self-canceling the mouse override guard | Self-abort-proof `mouse_guard.py` (`0x4F444956` tag + `0.0 s` suppression interval on macOS; `LLMHF_INJECTED` on Windows) + passive listen-only `2×Esc` + global voice hotkey (`Option+Space` macOS / `Win+Alt+Space` Windows / `Ctrl+Space` Linux). |
| **Local IPC spoofing** | Untrusted local process connecting to the daemon WebSocket to inject commands | Strict `127.0.0.1` loopback bind + per-launch 256-bit bearer token (`hmac.compare_digest`, close `4401`) + strict `WsEnvelope` (`extra="forbid"`). |
| **Supply chain & license contamination** | Unverified model downloads or GPL/AGPL/CC-BY-NC dependencies sneaking into Apache-2.0 builds | SHA-256 + ONNX I/O contract verification (`scripts/download_models.py`) + mechanical `scripts/check_licenses.py` and `opendive doctor` enforcement. |

---

## 2. Fail-Closed Confidence & Margin Gate

Implemented in `packages/router_safety/src/opendive_router/safety_gate.py` (`evaluate_systemone`) and `packages/shared_protocol/src/opendive_protocol/systemone.py`:

1. **Risk Evaluated First (Independent of OOS):** `_classify_systemone_risk()` inspects `result.risk_level` and deterministic destructive utterance rules **before** checking whether `intent == "other_or_unclear"` so a destructive command can never silently slip past risk classification.
2. **Parser-Derived `top1_prob` & `margin` Only:** Local `llama-server` returns a chance-adjusted `confidence = (top1 - 1/K) / (1 - 1/K)` rather than raw probability. OpenDive **never** gates on raw `choice.confidence`; the normalizer computes `top1_prob`, `top2_prob`, and `margin = top1_prob - top2_prob` directly from the normalized probability distribution.
3. **Fail-Closed Acceptance Criteria:** A System-1 decision is accepted **only** if all four checks pass against the active model's calibrated thresholds (`router.model_thresholds.<model>`):
   - `is_directed_command >= thresholds.directed_min`
   - `intent.choice != "other_or_unclear"` (always present in the `<= 20`-choice `"criteria"` schema)
   - `intent.top1_prob >= thresholds.choice_min`
   - `intent.margin >= thresholds.margin_min`
   - Any failure plays the soft `unclear` earcon and executes **zero** actions.

---

## 3. Deterministic Green / Yellow / Red Policy

Every `ActionPlan` passes through `check_plan_safety()` prior to execution, where deterministic code overrides always supersede a permissive model score:

| Risk Tier | Trigger Rules | Execution Behavior |
|---|---|---|
| **Green** | Read-only Q&A, media/volume control, app/URL launch, and no destructive signal | Executes immediately + `confirm` earcon (`-18 dBFS`). |
| **Yellow** | Reversible local state mutations, `dictate_text`, or `risk_level.level_index == 1` | Highlights target on `overlay-canvas` + opens a **2-second countdown veto bar** (`safety.yellow_veto_ms = 2000`) on `hud-pill`. Any mouse nudge, `Esc`, double-clap, or Veto click cancels execution. |
| **Red** | Model `risk_level.level_index >= 2` or `score >= 1.5`, **OR** deterministic match on `DESTRUCTIVE_PATTERNS` / `MCP_DESTRUCTIVE_TARGET_RE` | **Hard pause (`accepted = False` until `human_approved = True`).** Never auto-executes. Requires explicit Approve click on `hud-pill`, `Enter` with `hud-pill` focused, or spoken `"confirm"`. |

Deterministic Red patterns (`safety_gate.py`) cover:
- **Destructive file ops:** `delete`, `erase`, `wipe`, `format`, `shred`, `destroy`, `purge`, `empty trash`, `rm -rf` / `rm -f` / `rm -r`.
- **External communications & publishing:** `send email/mail/message/dm/text/slack/reply/tweet`, `reply all`, `post ...`, `publish`.
- **Financial & form submission:** `submit payment/order/form/transfer/application`, `pay $...`, `checkout`, `purchase`, `wire money`, `transfer money/funds`, `place order`.
- **Privileged shell & OS/credential changes:** `sudo`, `chmod`, `chown`, `killall`, `pkill`, `shutdown`, `reboot`, `mkfs`, `dd if=`, `change password`, `system settings/preferences`, `reset keychain`, `disable firewall/sip/gatekeeper`.
- **Interactive MCP targets (`MCP_DESTRUCTIVE_TARGET_RE`):** Any Tier-2/3 step whose target mentions `submit`, `send`, `delete`, `erase`, `wipe`, `pay`, `publish`, `purchase`, `checkout`, `confirm order`, or `wire`.

---

## 4. Sensitive-App Blindfold

Implemented in `check_blindfold()` (`safety_gate.py`) and enforced both at routing time (`evaluate_systemone`) and pre-execution (`check_plan_safety`):

- Matches `ContextProbe.active_app`, `active_window_title`, and `active_url` against built-in defaults (`default_sensitive_patterns()` in `config.py`) plus any user-added regexes in `[safety].sensitive_patterns`:
  - **Password managers & keychains:** `1Password`, `Bitwarden`, `KeePass` / `KeePassXC`, `Keychain Access`.
  - **Private browsing windows:** `Private Browsing`, `Incognito`, `InPrivate`.
  - **Credential prompts:** `pinentry` (SSH / GPG).
  - **Banking & brokerage domains:** `chase.com`, `wellsfargo.com`, `bankofamerica.com`, `citibank.com`, `schwab.com`, `fidelity.com`, `vanguard.com` (extensible in `config.toml`).
- When active:
  - Hard-blocks **Tier 2** (`MCP_BROWSER`, `MCP_DESKTOP`), **Tier 3A/3B** (`VISION_GROUND`), and **Q&A** (`QA_ANSWER`) screen/AX/DOM reads.
  - Emits `BlindfoldStatusEvent(active=True, ...)` to display the lock indicator on `hud-pill` and plays the `blindfold` earcon.

---

## 5. Prompt-Injection Hygiene & MCP Hardening

### 5.1 Untrusted UI State Isolation (`ax_pruner.py` & `planner_llm.py`)
- Every Accessibility tree and browser DOM snapshot is pruned to `<= 1,500` tokens / `<= 250` nodes and wrapped in `<untrusted_ui_state>...</untrusted_ui_state>`.
- `_escape_untrusted_tags()` runs in a fixpoint loop neutralizing any embedded `<untrusted_ui_state>` or `</untrusted_ui_state>` strings (including case variations and nested breakout attempts) into HTML entities before wrapping.
- `PLANNER_SYSTEM_PROMPT` instructs the planner to treat everything inside `<untrusted_ui_state>` strictly as inert data and emit only a schema-validated JSON `PlannerStep`.

### 5.2 `@playwright/mcp` Hardening (`playwright_client.py`)
- **Mandatory `--no-webmcp`:** `build_playwright_args()` fails closed (`PlaywrightConfigError`) if `mcp.playwright_no_webmcp` is `False`, preventing arbitrary web pages from exposing untrusted WebMCP tools to the agent.
- **Unconditional `browser_run_code_unsafe` Denial:** Both `PlaywrightClient` and `McpStdioSupervisor` deny `browser_run_code_unsafe` (plus any additional entries in `[mcp].denied_tools`), raising `ToolDeniedError` before any JSON-RPC frame is written and filtering denied tools out of `list_tools()`.
- **Safe default mode:** Defaults to `browser_mode = "managed"` (`--no-webmcp --isolated` in bundled Chromium) so OpenDive never attaches to your personal browser profile unless you explicitly opt into `extension` or `cdp`.

### 5.3 `open-computer-use` (`ocu mcp`) Hardening (`ocu_client.py`)
`build_ocu_env()` constructs a sanitized environment for every `ocu mcp` subprocess:
- **Strips `OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS`** (unset by default when `ocu_allow_global_pointer_fallbacks = false`), keeping actions scoped to native Accessibility primitives.
- **Sets `OPEN_COMPUTER_USE_DISABLE_APP_AGENT_PROXY=1`** (`ocu_disable_app_agent_proxy = true`), preventing `ocu` from spawning a detached `ppid=1` `__open-computer-use-app-agent` orphan daemon.
- **Sets `OPEN_COMPUTER_USE_VISUAL_CURSOR=0`** (`ocu_visual_cursor = false`) when OpenDive renders its own `overlay-canvas` highlights.
- **Unconditionally strips any "Locked Use" / unlock env variables** matching `^(?:OPEN_COMPUTER_USE|OCU)_.*(?:LOCKED_USE|LOCK_USE|UNLOCK)` so macOS Locked Use is never enabled.

---

## 6. Privacy, Zero-Retention & Provider Data Controls

- **Volatile RAM-Only Audio & Vision:** Raw 16 kHz microphone PCM frames, circular clap ring buffers, and Tier-3A/3B active-window screenshots exist strictly in volatile RAM and are never written to disk unless the user explicitly enables `[safety].save_debug_artifacts = true`.
- **No Unpaid Training Providers by Default:** `[safety].allow_unpaid_training_providers = false` blocks endpoints tagged `is_unpaid_training` or matching unpaid training hints (`aistudio`, `ai_studio`, `google_ai_studio`, `:unpaid`, `free_training`) unless explicitly opted in.
- **Zero-Default Frontier Burst Cap:** `[vision].frontier_burst_monthly_cap_usd = 0.0` disables Tier-3B frontier cloud escalation completely unless the user explicitly configures a positive USD cap.
- **Strict URL Scheme Validation:** OS adapters (`macos.py`, `windows.py`, `linux.py`) and `parametric_fastpath.py` allow only single-line `http://` and `https://` URLs (rejecting `file://`, `javascript:`, control characters, and shell metacharacters).

---

## 7. Self-Abort-Proof Hardware Kill Switches & Hotkey Scoping

Implemented in `packages/mcp_agents/src/opendive_mcp/mouse_guard.py` and `apps/overlay-tauri/src-tauri/src/lib.rs`:

1. **Physical Mouse Override (`> 40 px`, `< 150 ms` abort):**
   - Active **only** while `DaemonState == EXECUTING`.
   - **macOS:** OpenDive stamps its own synthetic `CGEvent`s with magic tag **`OPENDIVE_SYNTHETIC_EVENT_TAG = 0x4F444956`** (ASCII `"ODIV"`) via `CGEventSourceSetUserData()` and ignores `kCGEventSourceStatePrivate` (`-1`) events, so synthetic clicks never self-abort.
   - **Defeating macOS's 0.25 s Suppression Bug:** `configure_macos_synthetic_event_source()` calls `CGEventSourceSetLocalEventsSuppressionInterval(source, 0.0)` so macOS does not silently drop physical human mouse/keyboard input for 250 ms after synthetic events; OpenDive also prefers `ocu` Accessibility primitives that never trigger suppression windows.
   - **Windows:** `WH_MOUSE_LL` checks `is_windows_injected_mouse_flags()` and ignores events with `LLMHF_INJECTED` (`0x00000001`, bit 0) or `LLMHF_LOWER_IL_INJECTED` (`0x00000002`, bit 1) set.
2. **Passive Listen-Only `2×Esc` (`400 ms` window):**
   - Uses `kCGEventTapOptionListenOnly` (`1`) on macOS and `WH_KEYBOARD_LL` on Windows, armed **only** during `EXECUTING`. It **never** consumes or swallows Escape for foreground applications.
   - **macOS 26 Input Monitoring Caveat:** On macOS 26, `CGEventTapCreate` on combined mouse+key masks can return non-NULL while silently dropping `kCGEventKeyDown` when Input Monitoring is denied. `check_macos_input_monitoring()` and `opendive doctor` explicitly call `CGPreflightListenEventAccess()` directly.
3. **Minimal Global Hotkey Footprint:**
   - **OS-global voice hotkey:** Defaults to `Option+Space` on macOS, `Win+Alt+Space` on Windows, and `Ctrl+Space` on Linux (configurable via `[overlay].global_hotkey` in `config.toml`, registered via `tauri-plugin-global-shortcut`).
   - **Dynamic HUD `Escape` dismiss:** Registered only while an interactive HUD card is visible and unregistered immediately upon dismissal, so foreground apps keep normal `Escape` handling.
   - **`Cmd+D` / `Ctrl+D` (Voice / Typing toggle):** Scoped strictly to `hud-pill` focus or `ARMED` state in the frontend - never registered globally, so browser Bookmark and IDE Multi-Cursor shortcuts keep working untouched.
4. **Double-Clap Abort:** A verified double-clap during `EXECUTING` or `AWAITING_CONFIRM` immediately triggers task cancellation.

---

## 8. Loopback IPC Auth & Zero-Orphan Process Containment

### 8.1 Authenticated Loopback WebSocket (`ws_server.py`)
- `LoopbackWsServer` refuses any host other than `127.0.0.1` (`ValueError`).
- Generates a fresh 256-bit random URL-safe bearer token (`secrets.token_urlsafe(32)`) on every launch and verifies `Authorization: Bearer <token>` or `?token=<token>` via constant-time `hmac.compare_digest()`. Unauthorized clients are immediately closed with code `4401`.
- Rejects binary frames, frames exceeding `1 MiB`, non-client event types, or any unknown JSON field (`WsEnvelope` `extra="forbid"`).

### 8.2 Stdin-EOF `< 500 ms` Zero-Orphan Teardown (`sidecar.rs`, `ws_server.py`, `supervisor.py`)
- Tauri launches `opendive run --ws --port 0` with an open `stdin` pipe (`ChildStdin`). If the Tauri shell exits normally, crashes, or is force-killed (`SIGKILL`), the OS immediately closes the write end of the pipe.
- The Python daemon's `StdinEofWatcher` detects EOF (20 ms poll / POSIX `selectors.DefaultSelector`) and tears down the audio stream and all MCP subprocesses within **`< 500 ms`**.
- Every MCP subprocess (`ocu mcp`, `@playwright/mcp`) is spawned with `start_new_session=True` in its own POSIX process group; `terminate_process_group()` sends `os.killpg(pgid, SIGTERM)` followed by `SIGKILL` + `psutil` child cleanup so zero orphan mic or Chromium processes survive.

---

## 9. Platform Permissions, Signing & Supply-Chain Hygiene

- **macOS TCC Signing:** Always sign release `.app` bundles with `scripts/macos_self_sign.sh` (`CFBundleIdentifier = ai.opendive.overlay`) instead of running `tauri dev`, preventing ad-hoc CDHash churn from resetting TCC grants (`tauri-apps/tauri#5566`).
- **Windows UIPI:** OpenDive runs at standard user privilege and never attempts to bypass UAC/UIPI; attempts to control elevated windows fail cleanly with `elevation_required`.
- **Pinned Artifacts & Zero-Copyleft Audit:** `scripts/download_models.py` enforces exact byte sizes, SHA-256 digests, ONNX tensor contracts, and permissive licenses (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`). `make check` runs `scripts/check_licenses.py` to guarantee zero GPL/AGPL/LGPL/CPML/CC-BY-NC dependencies or bundled weights.

### Reporting Security Issues

If you discover a security vulnerability in OpenDive (prompt-injection bypass, blindfold bypass, IPC authentication flaw, or subprocess escape), please report it privately via GitHub Security Advisories rather than opening a public issue.
