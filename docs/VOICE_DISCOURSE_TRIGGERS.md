# OpenDive Voice Discourse Triggers Spec (EN + fr-CA)

Zero-LLM, deterministic conversational trigger words and state-aware cues designed to make OpenDive feel fluid and natural without needing AI inference for turn-taking, stopping, pivoting, or micro-adjustments.

## Core Design Principle: State-Aware Semantics

The same natural phrase means different things depending on the daemon's live state (`IDLE`, `ARMED`, `EXECUTING`, `AWAITING_CONFIRM` / `PendingQuestion`), so OpenDive responds like a human collaborator:

| Phrase | When `IDLE` (Standby) | When `ARMED` (Listening) | When `EXECUTING` (Acting/Seeing) | When `AWAITING_CONFIRM` / `PendingQuestion` |
|---|---|---|---|---|
| `"can you ..."` / `"tu peux ..."` | Wake + start command (gated by action verb) | Strip prefix cleanly before Tier-0 / DOM bridge | Ignored unless barge-in enabled | Treated as follow-up clarification |
| `"thank you"` / `"merci"` | Ignored | **EOU Commit**: cut silence wait, strip cue, execute NOW | **Job-Done Stop**: cleanly stop loop (`All good — stopped`) | Dismisses answered card |
| `"wait"` / `"hold on"` / `"attends"` | Ignored | Pause / extend listen window (+2.5 s) | **Interrupt & Listen**: stop current action AND stay `ARMED` for next command | Pause countdown / stay listening |
| `"actually ..."` / `"no wait ..."` | Ignored | Replace partial utterance before it | **Interrupt & Redirect**: cancel current task + immediately run the new command | Replace / clarify choice |
| `"stop"` / `"cancel"` / `"arrête"` | Ignored | Abort listening → `IDLE` | Hard abort → `IDLE` | Reject / dismiss → `IDLE` |

---

## The 7 Deterministic Trigger Categories

### 1. Wake & Attention Prefixes (`IDLE → ARMED`, stripped in `ARMED`)
- **Explicit wake (always safe in standby):** `"hey opendive"`, `"opendive"`, `"ok opendive"`
- **Conversational wake (intent-gated to avoid false wakes during calls/videos):**
  - **EN:** `"can you"`, `"could you"`, `"would you"`, `"hey can you"`, `"please can you"`
  - **fr-CA:** `"tu peux"`, `"peux-tu"`, `"est-ce que tu peux"`, `"pourrais-tu"`
  - **Guardrail:** In always-on standby, conversational wake only fires when followed within ~1.5 s by a known desktop/browser action verb (`open`, `click`, `scroll`, `go`, `close`, `play`, `pause`, `search`, `type`, `switch`, `show`, `mute`, `volume`, `ouvre`, `clique`, `descends`, `monte`, `ferme`, `cherche`, `écris`) and AEC3/playback energy does not indicate speaker bleed.
- **In `ARMED`:** All polite/filler lead-ins (`"can you"`, `"could you"`, `"hey"`, `"ok"`, `"okay"`, `"please"`, `"just"`, `"um"`, `"like"`, `"tu peux"`, `"peux-tu"`, `"s'il te plaît"`) are stripped deterministically before Tier-0, Tier-1.5, and Brave DOM bridge matching.

### 2. End-of-Command Instant Commit Cues (`ARMED → Dispatch immediately`)
Cuts off the 600–800 ms end-of-speech VAD wait the instant the cue appears at the end of a streaming partial, strips the cue, and dispatches:
- **EN:** `"thank you"`, `"thanks"`, `"please"` (trailing), `"go ahead"`, `"do it"`, `"that's it"`, `"now"` (trailing)
- **fr-CA:** `"merci"`, `"merci beaucoup"`, `"s'il te plaît"`, `"vas-y"`, `"c'est bon"`

### 3. Job-Done Soft Stop Cues (`EXECUTING → Clean OK Stop`)
Stops a running loop cleanly when OpenDive already succeeded and is doing unnecessary extra verification steps — shows calm confirmation (`All good — stopped`) instead of a harsh red abort:
- **EN:** `"thank you"`, `"thanks"`, `"that's good"`, `"all good"`, `"you're good"`, `"perfect"`, `"got it"`, `"that's enough"`, `"that's it"`, `"done"`, `"stop there"`, `"nice"`
- **fr-CA:** `"merci"`, `"c'est bon"`, `"parfait"`, `"correct"`, `"c'est correct"`, `"t'es bon"`, `"arrête là"`

### 4. Interrupt & Pivot / Listen Cues (`EXECUTING → Cancel + Stay ARMED`)
Stops what OpenDive is doing right now and immediately listens for the next/corrected command without needing to press `Option+Space`:
- **Standalone pause-and-listen:**
  - **EN:** `"wait"`, `"wait a second"`, `"hold on"`, `"hang on"`, `"pause"`, `"one sec"`, `"hold up"`
  - **fr-CA:** `"attends"`, `"attends une seconde"`, `"minute"`, `"une seconde"`, `"hold on"`
- **Inline redirect (cancel + run new command immediately):**
  - **EN:** `"wait <cmd>"`, `"no wait <cmd>"`, `"actually <cmd>"`, `"scratch that <cmd>"`, `"no, <cmd>"`, `"instead <cmd>"`
  - **fr-CA:** `"attends <cmd>"`, `"non attends <cmd>"`, `"finalement <cmd>"`, `"plutôt <cmd>"`

### 5. Hard Abort / Cancel Cues (Any Active State → `IDLE`, Mic OFF)
- **EN:** `"stop"`, `"cancel"`, `"abort"`, `"never mind"`, `"nevermind"`, `"forget it"`, `"drop it"`, `"dismiss"`
- **fr-CA:** `"arrête"`, `"annule"`, `"laisse faire"`, `"oublie ça"`

### 6. Instant Micro-Adjustments, Repair & Spatial Corrections (0 ms / Guided Retry)
- **Undo / Back:** `"undo"`, `"undo that"`, `"go back"`, `"back"` / `"annule ça"`, `"reviens"`
- **Repeat / Nudge (uses 15 s action memory):**
  - `"again"`, `"one more time"`, `"keep going"`, `"more"`, `"a little more"`, `"a bit more"`, `"a lot more"`, `"slower"`, `"faster"`, `"other way"`
  - `"encore"`, `"continue"`, `"un peu plus"`, `"plus vite"`, `"plus lentement"`, `"l'autre bord"`
- **Wrong-Target Self-Correction (feeds last-click exclusion + direction hint):**
  - `"not that one"`, `"wrong one"`, `"the one above"`, `"the one below"`, `"the one on the right"`, `"the one on the left"`, `"higher"`, `"lower"`
  - `"pas celui-là"`, `"celui d'en haut"`, `"celui d'en bas"`, `"celui à droite"`, `"celui à gauche"`, `"plus haut"`, `"plus bas"`

### 7. Confirm / Question Card Quick Picks (`AWAITING_CONFIRM` / `PendingQuestion`)
- **Approve:** `"yes"`, `"yeah"`, `"yep"`, `"do it"`, `"confirm"`, `"go ahead"`, `"send it"` / `"oui"`, `"ouais"`, `"vas-y"`, `"confirme"`
- **Deny:** `"no"`, `"nope"`, `"cancel"`, `"don't"`, `"dismiss"` / `"non"`, `"annule"`
- **Ordinal Option Selection (for Bone Plate Question Card):**
  - `"first"`, `"first one"`, `"option one"`, `"number one"`, `"second"`, `"second one"`, `"third"`, `"third one"`, `"last one"`
  - `"le premier"`, `"premier"`, `"le deuxième"`, `"deuxième"`, `"le troisième"`, `"le dernier"`

### 8. Dictation / Literal Guardrail
When inside `"dictate ..."`, `"type ..."`, `"write ..."`, or `"écris ..."`, inner words like `"can you"`, `"wait"`, or `"thank you"` are treated as **literal text** (never stripped or executed as control commands), matching the existing modality-gated `strip_goodbye_word()` invariant.

---

## Architecture Notes for Implementation
1. **Single deterministic module:** `packages/router_safety/src/opendive_router/discourse_triggers.py` (`<= 300` lines, pure Python, 0 ms, 100% unit-tested across all 4 states + EN/fr-CA).
2. **Barge-in mic listener during `EXECUTING` (opt-in / low-CPU):** Keep lightweight streaming STT or keyword spotting listening *only* while `EXECUTING` is active (even in `mic_only_on_trigger` mode, or controlled by a toggle `"Voice Stop & Wait while acting"`) so you can say `"thank you"`, `"wait"`, or `"stop"` hands-free mid-action without touching `Option+Space`.
3. **Training / Calibration Harness:** Add a deterministic eval suite (`tests/unit/test_discourse_triggers.py`) covering 100+ real EN/fr-CA phrases + negative false-trigger cases (casual conversation, YouTube dialogue, dictation literals).
