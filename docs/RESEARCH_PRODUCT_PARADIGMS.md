# OpenDive — Product Paradigms & HCI Research Catalog ("Beyond a Voice-Controlled Cursor")

> **Status:** Research catalog & falsifier bank (**not** a build plan; do **not** add all 18 to the roadmap).
> **Origin:** Six-reviewer historical/HCI pass across early speech systems, programming-by-example, forgotten HCI, professional instruments, local AI, calm/spatial computing, personal information systems, and portable agents.
> **Scope discipline:** Deliberately excludes mid-task cancellation (tracked independently in the control-plane / Snappy v3 research). No repo edits, Mac experiments, installs, or provider spending from this catalog alone — storyboard and paper-test falsifiers first.
> **Date:** 2026-12-16

---

## Core Thesis & Historical Guardrails

**The strongest pattern:** The most interesting historical systems did not merely help users issue the same commands faster — they **changed what users could work with**:
- An **example** became a repeatable transformation.
- A **lens** became a new view of the current page.
- A **fragment** became an addressable object.
- A **room/capsule** became a place to leave an unfinished task.

Today's models make it easier to express and resolve intent, **but they do not magically supply missing app APIs, valid permissions, reliable facts, or the right workflow.**

**The Siri / CALO caveat:** SRI traces Siri to CALO (an assistant that could learn and explain), while Apple's 2011 launch scoped to supported tasks rather than arbitrary desktop control. That history does not prove the original team solved unlimited desktop automation or that only model quality held Siri back — integration breadth, ambiguous requests, privacy, reliability, and platform incentives still govern what works. Borrow the ambition without assuming every request should be automated.

### Top 3 Places to Look First
1. **Voice Fill Handle (A) + Taught Terms (B):** Show one example → *"do that for all of these."* Output a reviewable, sourced intermediate table with exceptions — not a replay of clicks.
2. **Live Lenses (D):** *"Show only things that changed since yesterday"* or *"mark rows missing from my list"* directly on top of open work — no chat transcript to reconcile.
3. **Project Objects That Remember Why (J/K/P):** Explicitly save reasons, exact sources, and unresolved questions in one project; ask *"which source made me rule this out?"* and get exact evidence, not a vague reconstruction.

*(Also worth paper-testing: **Voice What-If Rehearsal (G)** and **Portable Inert Project Briefs (L)** across machines.)*

---

## 1. Let the User Teach the Computer, Not Just Prompt It

### A. Voice Fill Handle ★
- **Historical mechanism:** *Eager* anticipated repeated actions and visually indicated what came next; *Vegemite* demonstrated teaching a spreadsheet-like tool to fill a cross-site column. Both operated in bounded environments rather than arbitrary modern sites.
- **OpenDive version:** *"Here's a model page. Find the image-input option, the input price, and the model license. Now fill those columns from these four other tabs."* Produces a **transient, sourced table** with exact page/field provenance, an explicit `"unavailable"` state, and a way to mark a wrong example. Candidate interpretations are distinguished by the **one row where they disagree** (active disambiguation by example), not a vague clarification prompt.
- **What changed vs what didn't:** Models translate loose requests into column proposals; app schemas and evidence still govern reliability. Never invent unlisted prices, pull from an unapproved personal tab, or blindly replay clicks.
- **Paper test & falsifier:** 10 synthetic records with common + missing cases + differing units. Compare manual copy/paste vs one-shot chat vs explainable sourced table. **Drop if verification takes as long as manual work.**

### B. Teach a Term, Not a Macro ★
- **Historical mechanism:** *PLOW* learned web procedures from narrated demonstrations; *PUMICE* taught undefined concepts via conversation + demonstration. SRI warned that an observed demonstration can fit multiple intentions.
- **OpenDive version:** *"When I say clean PR, I mean checks passed, no conflicts, and no unresolved review comments. These two count; that one doesn't."* Or teach *"rooming mismatch"* on synthetic lists. Reuse the definition to filter, count, explain, or build a handoff.
- **Hard invariants:** Store the user-approved, inspectable condition **independently of provider and executor**. **Learning a label NEVER grants permission to take action.** Language variants (e.g., EN / `fr-CA`) map as explicit candidate aliases to the same definition — no hidden broadening. Unsupported fields remain `unknown`.
- **Paper test & falsifier:** 5 positive + 5 negative fixtures including one borderline counterexample. Compare teaching/review time & correctness vs manual filter. **Delete or narrow if it makes silently different judgments across contexts.**

### C. "Make What I Just Did Reusable"
- **Historical mechanism:** Ableton *Capture MIDI* defers the decision to capture until after an interesting performance on an armed track. Pair with PBD — **not** an always-on screen recorder.
- **OpenDive version:** Inside an explicitly armed, narrowly scoped surface, keep a short local buffer of **only semantic actions with observed outcomes**. Afterward: *"turn that into a reusable recipe"* drafts a parameterized workflow (`find selected issue → read checks → generate summary`). User approves generic steps and parameters.
- **Hard invariants:** Zero raw screen, clipboard, audio, typed payloads, credentials, or inherited approvals. Show gaps explicitly instead of guessing.
- **Paper test & falsifier:** Replay a mock task with one wrong turn and one sensitive field; compare teach-before vs reconstruct-after. **Drop if capture burden or mistake extraction outweighs reuse.**

---

## 2. Give Work New Surfaces Instead of Sending Everything to Chat

### D. A Lens You Can Talk To ★
- **Historical mechanism:** Xerox PARC *Toolglass & Magic Lenses* (movable overlays transforming underlying objects) and Engelbart's *NLS* (alternative views of the same structure).
- **OpenDive version:** *"Only mark rows different from this list"*, *"Show before/after commitments in this issue"*, *"Read these prices in CAD while keeping original units visible."* Renders a **read-only temporary view anchored to exact object IDs** on approved rows, clickable back to source.
- **Hard invariants:** Use **known client-owned view primitives** (highlights, comparison rows, exact quote links) — **no model-generated executable UI**. Semantic DOM/AX access avoids pixels on supported docs. If the underlying object changes, **mark the lens stale or re-resolve**.
- **Paper test & falsifier:** Mocked lens vs side-by-side diff vs chat with two equal names, a unit conversion, and a rerender. Count misses & focus switches; **reject if alignment needs broad capture or creates more errors.**

### E. Turn a Fragment Into an Instrument ★
- **Historical mechanism:** Weiser & Brown *Calm Technology*, MSR clipping-list multitasking study, VoiceOver hot spots, ETC Magic Sheets, Apple Dashboard Web Clip (except clipping an **evidenced fact**, not a pixel rectangle).
- **OpenDive version:** *"Keep the first failing test and this PR's review state in the corner until I close the project."* Tiny read-only strip showing **value, source, last-checked time, freshness**, and link back. Can show `unknown` and stop without snooping elsewhere.
- **Hard invariants:** No always-on screenshots, no automatic follow-up tasks, no indefinite monitoring. Source refresh is a separately approved future capability (note: OS WidgetKit refresh is budgeted — never promise instantaneous refresh).
- **Difference from Lens:** A lens transforms the active view; an instrument holds a selected fact while attention is elsewhere.
- **Paper test & falsifier:** Compare status dot vs shrinking thumbnail vs semantic strip vs manual switching with one stale and one inaccessible source. Measure glances, missed transitions, false alerts, and staleness awareness.

### F. Make a Little Temporary App, Not Just an Answer
- **Historical mechanism:** Kay & Goldberg *Personal Dynamic Media*, *Object Lens*, *Dynamic HomeFinder* (sliders beat prose for fine adjustments), *SUPPLE*, *DynaVis*, Google *A2UI* (client-owned component catalog).
- **OpenDive version:** *"Give me a compare board with clickable licenses, cost sliders, and a toggle for private deployments."* Composes **safe, locally rendered controls** over approved research objects.
- **Hard invariants:** Changing an assumption **recalculates typed values locally** (not re-prompting an LLM from scratch). Keep provenance, units, formulas, and missing facts visible. Export ordinary data; temporary tool **cannot** install plugins or invoke browser/OS actions.
- **Research caveat:** A declarative what-if study found only ~52% of initial generated specs were correct (~80% after targeted repair) — never trust a pretty generated panel; always expose formulas, units, and exact source rows.
- **Paper test & falsifier:** Compare static note vs spreadsheet template vs temporary board on one real decision. **Drop if normal Sheets already wins or only visual novelty remains.**

---

## 3. Let the User Explore Outcomes, Not Just Issue Commands

### G. Voice What-If Branches & Rehearsal ★
- **Historical mechanism:** *TRIPS (1998)* spoken planning in a bounded simulator; *QLab* audition routing (separating rehearsal output from the live show); *Side Views* & *Juxtapose*.
- **OpenDive version:** *"Try a strict cleanup, a gentle cleanup, and a French translation on this copy. Show me exactly which rows each would change."* Or *"What does this Mac workflow lose with Screen Recording disabled?"* Source stays frozen; each branch produces a real sandbox diff or explicitly hypothetical model; shared decisions/locked values propagate across branches.
- **Hard invariants:** Zero live-site effects, updates, or messages; never claim a simulated external system behaves identically to live.
- **Paper test & falsifier:** 10-row fixture + 1 deliberate translation trap + 1 manual edit between review and proposed apply. Compare time to right choice & missed loss vs reviewing a verbal plan.

### H. Ask "Why Didn't It?" and Get Evidence, Not a Rationalization
- **Historical mechanism:** CMU *Whyline* (tracing actual executed events, NOT an LLM explaining its own motives).
- **OpenDive version:** *"Why wasn't this room on the mismatch list?"* → shows actual predicate & facts (`checked same-party-size vs same-number-of-rooms`, duplicates removed, or unavailable source) + local preview of the alternate rule on frozen rows. For actions: *"No approval for revised destination"* or *"Could not verify tab identity."*
- **Hard invariants:** **Never fabricate a reason** if the adapter did not record evidence. Log narrow decisions & provenance, not full raw screen content.
- **Paper test & falsifier:** 8 wrong/unavailable outcomes with known causes; compare Whyline receipt card vs raw logs vs generic assistant explanation. **Confident-sounding unfaithful explanations are worse than explicit `unknown`.**

### I. Optional Sonification for Structure (Not Alerts)
- **Historical mechanism:** Apple Audio Graphs, NASA sonification.
- **OpenDive version:** User-invoked 2-second audio contour (*"Let me hear which builds had latency spikes"*) linked to an accessible chart + exact values. Exploratory only — never sole signal for errors, payments, or danger; never automatic.
- **Falsifier:** Compare noisy vs quiet charts against sparkline / spoken numbers; drop if it adds no useful perception.

### Q. Give Spoken Answers a Browsable Index
- **Historical mechanism:** MIT *SpeechSkimmer*, *Audio Notebook*.
- **OpenDive version:** After a long task, deliver a 3-heading spoken index; *"expand the caveat"* or *"show sources for the second one"* opens just that section of the written result. Every depth level references the same evidence; critical warnings stay audible.
- **Falsifier:** Compare scrubbing a long reply vs ordinary doc vs spoken index on caveat retrieval time and omissions.

### R. Budget the User's Attention Like a Scarce Resource
- **Historical mechanism:** *DeepListener*, Microsoft mixed-initiative research.
- **OpenDive version:** On ambiguous **read-only** queries, return 2 labeled candidate interpretations instead of halting the whole job. On uncertainty about **identity, destination, privacy, or consequential effects**, ask the smallest useful question before acting. **Hard permission gates always win; no confidence score substitutes for consent.**
- **Falsifier:** Compare always-ask vs never-ask vs consequence-aware across 12 paper scenarios; prefer simple deterministic rules before any learned policy.

---

## 4. Remember the Work Without Recording the Person

### J. "Open the Thing I Used, Not the Thing I Searched For" ★
- **Historical mechanism:** Microsoft *Stuff I've Seen (2003)*, MIT *Memoro* — capture **meaning at the moment the user chooses**, not ambient surveillance.
- **OpenDive version:** *"Keep that model card with this project: we ruled it out because the license doesn't fit."* Saves exact quote/selected data, source pointer/version, and user-approved reason in a local editable capsule. Days later: *"Which tab made me rule it out?"* → exact source, quote, and `then-vs-now` label if changed.
- **Hard invariants:** Honest misses on unrecorded events; editable/exportable/deletable; Core Spotlight is app-owned search only (never scraping third-party app histories).
- **Falsifier:** Renamed titles, stale links, ambiguous clips, and an unsaved source vs browser history & bookmarks.

### K. A Work Bookmark, Not a Conversation Summary
- **Historical mechanism:** *Task Gallery*, programming resumption cues, NASA *ASRS* checklist handover, *Chimera*.
- **OpenDive version:** *"Park this research."* Stores a 3-card bookmark: **(1) last verified result, (2) unresolved question, (3) next check**, each tied to one exact source (plus optional 4-panel compared/excluded/chosen/why view). Reconstructs train of thought — does **not** auto-restore tabs or replay effects. Surfaces stale sources & confirms changed decisions on return.
- **Falsifier:** Interrupt identical work midstream; compare transcript vs open tabs vs bookmark on resumption time & omissions.

### L. Carry the Question Between Machines, Not the Session
- **Historical mechanism:** *Pick-and-Drop*, Apple *Handoff*, General Magic *Telescript* (borrowing portable task continuation **without** mobile executable code).
- **OpenDive version:** *"Pass this question to the Mac."* Transfers an explicitly chosen, inspectable **inert data packet**: approved source refs, pending question, last verified result, optional redacted draft.
- **Hard invariants:** Destination asks its own permissions; **never inherits credentials, browser sessions, access tokens, or authority to replay effects.** Relevant to Mac ↔ Win11 (and alongside Junction, without merging projects or building sync now).
- **Falsifier:** Compare task capsule vs emailing a link to yourself across stale files, missing apps, and restricted sources.

### P. A Contradiction Margin, Not Another Memory Feed
- **Historical mechanism:** *Remembrance Agent*, *Margin Notes*.
- **OpenDive version:** On **explicit request** in a selected project note, flag one assumption the project previously tested/rejected, linking current claim and dated decision (distinguishing contradiction from a later superseding result). **Silence beats a weak text match.** Zero ambient indexing or auto-notifications.
- **Falsifier:** 10 seeded notes (paraphrases, stale decisions, true contradictions) vs ordinary semantic search.

---

## 5. Wild / Exploratory Directions (Paper-Test Only)

- **M. Paper into Workflow Without a Screenshot Stream** (*DigitalDesk*, *Dynamicland*, Continuity Camera/Vision): Explicitly share one photo/scan of a synthetic sheet → *"compare columns A and C with this spreadsheet"* with exact source crops & row links for exceptions. Read-only; zero ambient camera or sensitive real records.
- **N. Human-First Handoff Packet** (*Object Lens*): Tightly redacted export packet (`open question`, `approved sources`, `confirmed claims`, `human objections`, `alternative hypothesis`, field-level provenance) so collaborators use their own tools/permissions.
- **O. Continuous Vocal Control** (*Vocal Joystick 2005*): Explicitly armed local hum/sustained vowel to scrub a safe preview slider/waveform with visual feedback, conservative timeout, non-vocal fallback, zero irreversible effects.

---

## 6. Research Review Priority Matrix

| Priority | Candidate | Why It Earns Attention Now | Most Likely Reason to Shelve |
|---|---|---|---|
| **1** | **Voice Fill Handle (A) + Taught Terms (B)** | Repeats work across selected objects despite NL variation; produces exact sourced intermediate evidence without clicking. | Reliable source scope is too narrow, or cell-by-cell verification erases time savings. |
| **2** | **Live Lenses (D) + Small Task-Shaped Tools (F)** | Turns results into live working surfaces; delivers value even with **zero desktop actuation**. | Native filters/Sheets win with less setup, or generated views hide wrong assumptions. |
| **3** | **Project Capsules (J/K) + Contradiction Margin (P)** | Cross-session & provider-independent value with zero ambient surveillance. | User already keeps good notes or retains too little data for recall to pay off. |
| **4** | **Rehearsal Worlds (G) + Whyline Receipts (H)** | Helps decide and diagnose *before* mutating real work, not just aborting bad clicks. | Users rarely need structured alternatives, or output only looks prettier than a diff. |
| **5** | **Live Clippings (E) + Cross-Device Task Objects (L)** | Strong daily habit potential across focus/device switches (Mac ↔ Win11). | Extra permissions, stale states, and sync overhead overwhelm attention savings. |
| **Wild** | **Paper (M), Audio (I/O), Cooperative Packets (N)** | Serves workflows missed by every desktop assistant today. | Narrow need or high overhead ("demo-only" trap). |

### Recommended First Storyboard (No Implementation Yet)
Combine **Taught Terms (B) + Voice Fill Handle (A) + Inline Lens (D)** into one **zero-click** workflow:
> Teach *"mismatch"* → apply it to selected tabs/records → work the exceptions directly in place.

Storyboard 3 alternatives on one frequent real task (software research + one work-document fixture on synthetic records):
1. Assistant reads and replies in chat.
2. Assistant renders a sourced table / anchored lens.
3. Manual workflow.

Walk all three through a **missing field**, a **changed source**, and an **exception**. Measure focus switches, duplicate work, verification time, and errors caught. **Drop anything whose only advantage is "a model made it."**

---

## 7. Explicit Epistemic Guardrails ("What Not to Claim")
- Historical prototypes were not necessarily abandoned, and papers do not prove why any commercial product failed.
- Constrained model outputs or local grounding benchmarks do **not** guarantee factual accuracy or multi-step action reliability (e.g., Apple's Ferret-UI Lite reports markedly different scores on grounding vs longer navigation because the tasks are not directly comparable).
- **Core rule:** Use models to **propose structure**, and use **scoped observations + exact source state** to validate it.
