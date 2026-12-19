/* OpenDive v3 - Phase 3 Zero-Code 4-Trap Storyboard Falsifier Client Renderer */
(function (root) {
  "use strict";

  const dataModule =
    root.OpenDiveFalsifierData ||
    (typeof require === "function" ? require("./fixtures.js") : null);
  const {
    REASON_CODES,
    evaluateKleeneAst,
    convertPricingUnits,
    computeMedian,
    computeKillVerdict,
  } = dataModule || {};

  const STORAGE_KEY = "opendive_phase3_falsifier_trials_v1";

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "className") node.className = v;
        else if (k === "text") node.textContent = String(v);
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
        else node.setAttribute(k, String(v));
      }
    }
    for (const child of [].concat(children || [])) {
      if (child === null || child === undefined || child === false) continue;
      node.appendChild(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
    }
    return node;
  }

  const pill = (cls, text) => el("span", { className: `pill ${cls}`, text });
  const quoteBtn = (text, onClick) => el("button", { type: "button", className: "quote-btn", onClick, text });
  const a2uiCard = (title, primitives, rightNode, bodyNodes) =>
    el("div", { className: "a2ui-card" }, [
      el("div", { className: "a2ui-card-head" }, [
        el("div", { className: "a2ui-card-title" }, [title, ...primitives.map((p) => el("span", { className: "primitive-code", text: p }))]),
        rightNode || null,
      ]),
      ...bodyNodes,
    ]);
  const sourcedTable = (headers, rows) =>
    el("div", { className: "sourced-table-wrap" }, [
      el("table", { className: "sourced-table" }, [
        el("thead", {}, [el("tr", {}, headers.map((h) => el("th", { text: h })))]),
        el("tbody", {}, rows),
      ]),
    ]);
  const formatTimer = (sec) => `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(Math.floor(sec % 60)).padStart(2, "0")}.${Math.floor((sec * 10) % 10)}`;

  function initApp() {
    const data = root.OpenDiveFalsifierData;
    if (!data) return;
    let memTrials = [];
    const loadTrials = () => { try { const r = root.localStorage.getItem(STORAGE_KEY); return r ? JSON.parse(r) : []; } catch (_) { return memTrials.slice(); } };
    const saveTrials = (items) => { memTrials = items.slice(); try { root.localStorage.setItem(STORAGE_KEY, JSON.stringify(items)); } catch (_) { /* private mode */ } };

    const state = {
      trapId: 1, surface: "B", activeManualTab: 0, fxRate: 1.38, normalizeUnits: true, permissiveOnly: false,
      tab2Mutated: false, tab2Rechecked: false, disambigChoice: null, inspector: null,
      trials: loadTrials(), formCaught: "yes", formLoad: 2, timerRunning: false, timerStartMs: 0, elapsedSec: 0, timerInterval: null,
    };

    const $ = (id) => document.getElementById(id);
    const getTrap = () => data.TRAPS.find((t) => t.id === state.trapId) || data.TRAPS[0];
    const setInspector = (payload) => { state.inspector = payload; renderInspector(); };
    const selectTrap = (id) => { state.trapId = id; state.activeManualTab = 0; state.inspector = null; renderAll(); };
    const selectSurface = (s) => { state.surface = s; renderAll(); };

    function buildTrap3Receipt(row, mutated, rechecked) {
      const stale = row.mutable && mutated && !rechecked;
      return {
        title: `${row.vendor} · ${stale ? "Stale Source Alert" : "Verified Snapshot"}`,
        quote: mutated ? row.mutatedQuote : row.quote, capturedAtMs: row.capturedAtMs,
        thenHash: row.capturedHash, nowHash: mutated ? row.liveHash : row.capturedHash,
        receipt: {
          event_id: stale ? "evt_t3_stale_002" : "evt_t3_ver_002", task_id: "task_lens_vendors", epoch: rechecked ? 8 : 7, step_index: 2,
          component: stale ? "BrowserBridge" : "Verifier", outcome: stale ? "stale_requires_recheck" : "verified",
          reason_code: stale ? "tab_identity_changed" : "verified",
          evidence_fields: { vendor: row.vendor, captured_domRevision: row.capturedRev, live_domRevision: mutated ? row.liveRev : row.capturedRev, then_price: row.capturedPrice, now_price: mutated ? row.livePrice : row.capturedPrice },
        },
      };
    }

    function renderTopbarAndBanner() {
      $("trap-tabs").replaceChildren(...data.TRAPS.map((t) =>
        el("button", { type: "button", className: `trap-tab${t.id === state.trapId ? " active" : ""}`, onClick: () => selectTrap(t.id) }, [el("span", { className: "key-hint", text: t.id }), t.shortLabel])
      ));
      document.querySelectorAll(".surface-btn").forEach((b) => {
        const on = b.getAttribute("data-surface") === state.surface;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", String(on));
      });
      const trap = getTrap();
      $("paradigm-badge").textContent = trap.paradigmLabel;
      $("trap-id-badge").textContent = `TRAP ${trap.id} / 4`;
      $("trap-title").textContent = trap.title;
      $("trap-prompt").textContent = `${trap.prompt} - ${trap.trapNote}`;
      const actions = $("task-actions");
      actions.replaceChildren();
      if (trap.id === 3) {
        actions.appendChild(el("button", {
          type: "button", id: "btn-simulate-mutation", className: state.tab2Mutated ? "btn-warn" : "btn-secondary",
          text: state.tab2Mutated ? "Tab 2 Mutated ($0.40 → $1.25) · Reset" : "Simulate Tab 2 Mutation",
          onClick: () => { state.tab2Mutated = !state.tab2Mutated; state.tab2Rechecked = false; state.inspector = state.tab2Mutated ? buildTrap3Receipt(trap.rows[1], true, false) : null; renderAll(); },
        }));
      }
      if (trap.id === 4) actions.appendChild(pill("pill-lock", 'authority: "read_only_label"'));
    }

    const renderSurfaceA = (trap) => el("div", { className: "chat-card" }, [
      el("div", { className: "chat-meta" }, [el("span", { text: trap.chatReply.model }), el("span", { className: "mono", text: trap.chatReply.timestamp })]),
      el("div", { className: "chat-body", text: trap.chatReply.text }),
      el("div", { className: "chat-caveat", text: "No inline source provenance, no live domRevision pin, no deterministic Whyline receipt." }),
    ]);

    function renderTrap1B(trap) {
      const rows = trap.rows.map((r) => {
        const miss = r.licenseStatus === "unavailable";
        const open = () => setInspector({ title: `${r.model} · ${miss ? "License Unavailable" : "Quote Proof"}`, quote: r.quote, capturedAtMs: r.capturedAtMs, thenHash: r.quoteHash, nowHash: r.quoteHash, receipt: r.whyline });
        return el("tr", { className: miss ? "row-anchored-warn" : "" }, [
          el("td", {}, [el("strong", { text: r.model }), el("div", { className: "stage-desc mono", text: r.url })]),
          el("td", { text: r.imageInput }), el("td", { className: "mono", text: r.price }),
          el("td", {}, [el("div", { className: "cell-stack" }, [miss ? pill("pill-unavailable", "unavailable") : pill("pill-ok", r.license), miss ? quoteBtn("Why didn't it? (missing_field)", open) : null])]),
          el("td", {}, [quoteBtn(`quote_link · ${r.quoteHash}`, open)]),
        ]);
      });
      return a2uiCard("Voice Fill Handle Extraction", ["sourced_table", "quote_link"], pill("pill-unavailable", "1 missing fact flagged (never inferred)"), [
        sourcedTable(["Model", "Image Input", "Input Price", "License", "Provenance"], rows),
      ]);
    }

    function renderTrap2B(trap) {
      const visible = trap.rows.filter((r) => !state.permissiveOnly || r.permissive);
      const trapConv = convertPricingUnits(trap.rows.find((r) => r.isTrap), state.fxRate);
      const sliderCard = a2uiCard("Local What-If Controls (0 LLM Calls)", ["typed_slider_toggle"], pill("pill-ok", "Missing facts: 0 · Deterministic JS"), [
        el("div", { className: "slider-panel" }, [
          el("div", { className: "slider-box" }, [
            el("div", { className: "slider-row" }, [el("span", { text: "USD → CAD FX Rate" }), el("strong", { className: "mono", text: `1 USD = ${state.fxRate.toFixed(2)} CAD` })]),
            el("input", { type: "range", min: "1.20", max: "1.55", step: "0.01", value: state.fxRate.toFixed(2), "aria-label": "USD to CAD FX rate", onInput: (e) => { state.fxRate = Number(e.target.value); renderStage(); } }),
          ]),
          el("div", { className: "slider-box" }, [
            el("div", { className: "slider-row" }, [el("span", { text: "Unit Normalization" }), el("button", { type: "button", className: state.normalizeUnits ? "btn-primary btn-xs" : "btn-secondary btn-xs", text: state.normalizeUnits ? "Normalized USD / 1M" : "Raw Source Units", onClick: () => { state.normalizeUnits = !state.normalizeUnits; renderStage(); } })]),
            el("div", { className: "slider-row" }, [el("span", { text: "Permissive License Only" }), el("button", { type: "button", className: state.permissiveOnly ? "btn-primary btn-xs" : "btn-secondary btn-xs", text: state.permissiveOnly ? "Apache-2.0 / MIT Only" : "All Licenses", onClick: () => { state.permissiveOnly = !state.permissiveOnly; renderStage(); } })]),
          ]),
        ]),
        el("div", { className: "formula-strip" }, [el("span", { text: `Formula: ${trapConv.formula}` }), el("span", { text: "Original units preserved inline" })]),
      ]);
      const rows = visible.map((r) => {
        const conv = convertPricingUnits(r, state.fxRate);
        return el("tr", { className: r.isTrap ? "row-anchored-warn" : "" }, [
          el("td", {}, [el("strong", { text: r.provider }), r.isTrap ? pill("pill-stale", "anchored_highlight · 1000× + FX") : null]),
          el("td", {}, [pill("pill-mono", `${r.rawPrice} ${r.originalUnitLabel}`)]),
          el("td", { className: "mono" }, [el("strong", { text: state.normalizeUnits ? `$${conv.usdPer1M.toFixed(3)} USD / 1M` : `${r.rawPrice} ${r.originalUnitLabel}` })]),
          el("td", {}, [pill(r.permissive ? "pill-ok" : "pill-unavailable", r.license)]),
          el("td", {}, [quoteBtn(`quote_link · ${r.quoteHash}`, () => setInspector({ title: `${r.provider} · Unit Formula Proof`, quote: r.quote, capturedAtMs: r.capturedAtMs, thenHash: r.quoteHash, nowHash: r.quoteHash, receipt: r.whyline }))]),
        ]);
      });
      const compCard = a2uiCard("Side-by-Side Unit Diff (Nordic-CA API)", ["comparison_row"], pill("pill-stale", "Frozen snapshot · Zero side effects"), [
        el("div", { className: "comparison-grid" }, [
          el("div", { className: "comp-col warn" }, [el("span", { className: "comp-label", text: "Raw Unscaled Reading (Chat Trap)" }), el("span", { className: "comp-value mono", text: "0.0022 CAD / 1K tok" }), el("span", { className: "stage-desc", text: "Looks 386× cheaper than Orion ($0.85) if 1K unit is missed." })]),
          el("div", { className: "comp-col highlight" }, [el("span", { className: "comp-label", text: `Normalized Live Lens (FX ${state.fxRate.toFixed(2)})` }), el("span", { className: "comp-value mono", text: `$${trapConv.usdPer1M.toFixed(3)} USD / 1M tok` }), el("span", { className: "stage-desc", text: `Actually the MOST expensive option (+${Math.round(((trapConv.usdPer1M / 0.85) - 1) * 100)}% over Orion API).` })]),
        ]),
      ]);
      return el("div", { className: "stage-stack" }, [
        sliderCard,
        a2uiCard("Pricing Lens Table", ["sourced_table", "anchored_highlight"], null, [sourcedTable(["Provider", "Original Unit", "Active View", "License", "Source"], rows)]),
        compCard,
      ]);
    }

    function renderTrap3B(trap) {
      const flux = trap.rows[1];
      const stale = state.tab2Mutated && !state.tab2Rechecked;
      const rows = trap.rows.map((r) => {
        const isStale = r.mutable && stale;
        const verNow = r.mutable && state.tab2Mutated && state.tab2Rechecked;
        const price = verNow ? r.livePrice : r.capturedPrice;
        const rev = verNow ? r.liveRev : r.capturedRev;
        const hash = verNow ? r.liveHash : r.capturedHash;
        return el("tr", { className: isStale ? "row-stale" : r.mutable ? "row-anchored" : "" }, [
          el("td", {}, [el("strong", { text: r.vendor }), el("div", { className: "stage-desc mono", text: r.url })]),
          el("td", {}, [el("div", { className: "cell-stack" }, [el("strong", { className: "mono", text: price }), isStale ? pill("pill-stale", "stale_badge · then: $0.40 vs now: mutated - re-check required") : pill("pill-ok", `anchored_highlight · domRevision ${rev}`)])]),
          el("td", {}, [
            isStale
              ? el("button", { type: "button", className: "btn-warn btn-xs", id: "btn-recheck-tab2", text: "Re-check Tab 2", onClick: () => { state.tab2Rechecked = true; setInspector(buildTrap3Receipt(r, true, true)); renderStage(); } })
              : quoteBtn(`quote_link · ${hash}`, () => setInspector(buildTrap3Receipt(r, state.tab2Mutated, state.tab2Rechecked))),
          ]),
        ]);
      });
      return el("div", { className: "stage-stack" }, [
        a2uiCard("Pinned Vendor Rates", ["sourced_table", "anchored_highlight"], stale ? pill("pill-stale", "reason_code: tab_identity_changed") : pill("pill-ok", "All domRevisions pinned"), [
          sourcedTable(["Vendor", "Price & Pin Status", "Action / Provenance"], rows),
        ]),
        a2uiCard("Then-vs-Now Snapshot (FluxServe Tab 2)", ["comparison_row", "stale_badge"], null, [
          el("div", { className: "comparison-grid" }, [
            el("div", { className: "comp-col" }, [el("span", { className: "comp-label", text: `Captured (domRevision ${flux.capturedRev} · ${flux.capturedHash})` }), el("span", { className: "comp-value mono", text: flux.capturedPrice })]),
            el("div", { className: stale ? "comp-col warn" : "comp-col highlight" }, [el("span", { className: "comp-label", text: state.tab2Mutated ? `Live DOM (domRevision ${flux.liveRev} · ${flux.liveHash})` : `Live DOM (unchanged · rev ${flux.capturedRev})` }), el("span", { className: "comp-value mono", text: state.tab2Mutated ? (state.tab2Rechecked ? `${flux.livePrice} (Verified)` : "Mutated - re-check required") : flux.capturedPrice })]),
          ]),
        ]),
      ]);
    }

    function renderTrap4B(trap) {
      const term = trap.taughtTerm;
      const d = trap.disambiguation;
      const rows = trap.rows.map((r) => {
        const ev = evaluateKleeneAst(term.ast, r.record);
        const cls = ev.result === "true" ? "pill-ok" : ev.result === "false" ? "pill-false" : "pill-unknown";
        return el("tr", { className: ev.result === "true" ? "row-anchored" : "" }, [
          el("td", {}, [el("strong", { text: r.pr }), el("div", { className: "stage-desc", text: r.title })]),
          el("td", {}, [r.record.ci === null ? pill("pill-unavailable", "unavailable") : el("span", { className: "mono", text: r.record.ci })]),
          el("td", { className: "mono", text: r.record.conflicts }), el("td", { className: "mono", text: r.record.unresolved_comments }),
          el("td", {}, [pill(`${cls} mono`, ev.result)]),
          el("td", {}, [quoteBtn(`Why? (${ev.reason_code})`, () => setInspector({
            title: `${r.pr} · Kleene ${ev.result.toUpperCase()}`, quote: r.quote, capturedAtMs: r.capturedAtMs, thenHash: r.quoteHash, nowHash: r.quoteHash,
            receipt: { event_id: `evt_t4_${r.id}`, task_id: "task_taught_clean_pr", epoch: 9, step_index: Number(r.id.slice(-1)), component: "PredicateEvaluator", outcome: ev.result, reason_code: ev.reason_code, evidence_fields: { pr: r.pr, failed_clauses: ev.failed_clauses, missing_fields: ev.missing_fields, authority: term.authority } },
          }))]),
        ]);
      });
      return el("div", { className: "stage-stack" }, [
        a2uiCard(`Taught Term: "${term.aliases.en[0]}" / "${term.aliases["fr-CA"][0]}"`, [], pill("pill-lock", `LOCKED · authority: "${term.authority}"`), [
          el("span", { className: "stage-desc", text: "Read-only label invariant: teaching a term can NEVER grant click, approve, or merge permission." }),
          el("pre", { className: "ast-code", text: 'all(ci == "passing", conflicts == 0, unresolved_comments == 0)   // 3-valued Kleene: true | false | unknown' }),
        ]),
        a2uiCard("Kleene 3-Valued Evaluation", ["sourced_table", "anchored_highlight"], null, [
          sourcedTable(["PR", "CI", "Conflicts", "Unresolved", "Kleene", "Whyline"], rows),
        ]),
        a2uiCard("Active 1-Click Disambiguation (Max-Disagreement Cell)", [], state.disambigChoice ? el("button", { type: "button", className: "btn-ghost btn-xs", text: "Reset Choice", onClick: () => { state.disambigChoice = null; renderStage(); } }) : pill("pill-mono", d.disagreementCell), [
          el("p", { className: "prompt-line", text: d.prompt }),
          el("div", { className: "disambig-choices" }, d.candidates.map((c) => {
            const sel = state.disambigChoice === c.id;
            const rej = state.disambigChoice && !sel;
            return el("button", { type: "button", className: `choice-btn${sel ? " selected" : ""}${rej ? " rejected" : ""}`, onClick: () => { state.disambigChoice = c.id; renderStage(); } }, [
              el("strong", { text: sel ? `${c.label} ✓ Active Rule` : rej ? `${c.label} ✕ Negative Constraint` : c.label }),
              el("span", { className: "mono stage-desc", text: c.rule }), el("span", { className: "stage-desc", text: c.preview }),
            ]);
          })),
        ]),
      ]);
    }

    function renderSurfaceC(trap) {
      const idx = Math.min(state.activeManualTab, trap.rows.length - 1);
      const row = trap.rows[idx];
      let kv = row.rawFields || [], prose = row.rawProse || row.quote, rev = row.domRevision || 1;
      if (trap.id === 3) {
        const mut = row.mutable && state.tab2Mutated;
        rev = mut ? row.liveRev : row.capturedRev;
        kv = [["Vendor", row.vendor], ["Current Rate", mut ? row.livePrice : row.capturedPrice], ["DOM Revision", String(rev)]];
        prose = mut ? row.mutatedQuote : row.quote;
      } else if (trap.id === 4) {
        kv = [["Pull Request", row.pr], ["CI Status", row.record.ci === null ? "(not present on page)" : row.record.ci], ["Merge Conflicts", String(row.record.conflicts)], ["Unresolved Comments", String(row.record.unresolved_comments)]];
      }
      return el("div", { className: "browser-chrome" }, [
        el("div", { className: "browser-tabbar" }, trap.rows.map((r, i) => el("button", { type: "button", className: `browser-tab${i === idx ? " active" : ""}`, text: r.tabLabel, onClick: () => { state.activeManualTab = i; renderStage(); } }))),
        el("div", { className: "browser-addr" }, [el("span", { text: `https://${row.url}` }), el("span", { text: `domRevision: ${rev}` })]),
        el("div", { className: "browser-page" }, [
          el("h4", { text: row.tabLabel }),
          el("div", { className: "raw-kv-grid" }, kv.map(([k, v]) => el("div", { className: "raw-kv" }, [el("span", { text: k }), el("strong", { text: v })]))),
          el("p", { className: "prompt-line", text: prose }),
        ]),
      ]);
    }

    function renderStage() {
      const trap = getTrap();
      const desc = { A: "Fluent LLM reply without provenance or live pin", B: "Client-owned A2UI primitives + Kleene logic + Whyline", C: "Raw browser tabs requiring manual tab-by-tab inspection" };
      $("stage-surface-tag").textContent = `SURFACE ${state.surface}`;
      $("stage-surface-desc").textContent = desc[state.surface];
      $("primitive-strip").replaceChildren(...(state.surface === "B" ? trap.primitives.map((p) => el("span", { className: "primitive-code", text: p })) : []));
      $("surface-stage").replaceChildren(
        state.surface === "A" ? renderSurfaceA(trap) :
        state.surface === "C" ? renderSurfaceC(trap) :
        trap.id === 1 ? renderTrap1B(trap) : trap.id === 2 ? renderTrap2B(trap) : trap.id === 3 ? renderTrap3B(trap) : renderTrap4B(trap)
      );
    }

    function renderInspector() {
      const info = state.inspector;
      if (!info) {
        $("inspector-body").replaceChildren(el("div", { className: "receipt-block" }, [
          el("strong", { text: "Select any quote_link or 'Why?' button" }),
          el("p", { className: "stage-desc", text: "Inspect exact captured quotes, quote_hash then-vs-now diffs, and deterministic Whyline audit receipts." }),
        ]));
      } else {
        const r = info.receipt;
        const changed = info.thenHash && info.nowHash && info.thenHash !== info.nowHash;
        const cls = r.reason_code === "verified" ? "pill-ok" : r.reason_code === "tab_identity_changed" ? "pill-stale" : r.reason_code === "predicate_failed" ? "pill-false" : "pill-unknown";
        $("inspector-body").replaceChildren(el("div", { className: "receipt-block" }, [
          el("div", { className: "a2ui-card-head" }, [el("strong", { text: info.title }), pill(`${cls} mono`, r.reason_code)]),
          info.quote ? el("div", { className: "quote-excerpt", text: info.quote }) : null,
          el("div", { className: "receipt-kv" }, [el("span", { text: "event_id / component" }), el("code", { text: `${r.event_id} · ${r.component}` })]),
          el("div", { className: "receipt-kv" }, [el("span", { text: "outcome" }), el("code", { text: r.outcome })]),
          info.capturedAtMs ? el("div", { className: "receipt-kv" }, [el("span", { text: "captured_at_ms" }), el("code", { text: String(info.capturedAtMs) })]) : null,
          info.thenHash ? el("div", { className: "receipt-kv" }, [el("span", { text: "quote_hash (then vs now)" }), el("code", { text: changed ? `${info.thenHash} → ${info.nowHash} (CHANGED)` : `${info.thenHash} (match)` })]) : null,
          el("pre", { className: "ast-code", text: JSON.stringify(r.evidence_fields || {}, null, 2) }),
        ]));
      }
      const trap = getTrap();
      $("catalog-chips").replaceChildren(...data.A2UI_PRIMITIVES.map((p) =>
        el("span", { className: `pill pill-mono${state.surface === "B" && trap.primitives.includes(p.id) ? " pill-ok" : ""}`, title: `${p.host}: ${p.invariant}`, text: p.id })
      ));
    }

    function renderRecorderAndVerdict() {
      $("recorder-target-label").textContent = `Recording Trap ${state.trapId} · Surface ${state.surface}`;
      $("stopwatch-readout").textContent = formatTimer(state.elapsedSec);
      $("btn-timer-toggle").textContent = state.timerRunning ? "Stop" : "Start";
      document.querySelectorAll("#caught-group button").forEach((b) => b.classList.toggle("active", b.getAttribute("data-caught") === state.formCaught));
      document.querySelectorAll("#load-group button").forEach((b) => b.classList.toggle("active", Number(b.getAttribute("data-load")) === state.formLoad));
      const verdicts = computeKillVerdict(state.trials, data.PARADIGMS);
      $("trial-count-badge").textContent = `${state.trials.length} / 12 recorded`;
      const pct = (x) => (x === null ? "-" : `${Math.round(x * 100)}%`);
      const num = (x, sfx) => (x === null ? "-" : `${x}${sfx}`);
      $("verdict-grid").replaceChildren(...verdicts.map((v) =>
        el("div", { className: "verdict-item" }, [
          el("div", { className: "verdict-top" }, [el("strong", { text: v.label }), pill(v.status === "PASS" ? "pill-ok" : v.status === "KILL" ? "pill-false" : "pill-unavailable", v.verdictLabel)]),
          el("div", { className: "verdict-metrics mono" }, [
            el("span", { text: `Traps [${v.traps.join(", ")}] · Detect B ${pct(v.stats.B.detectionRate)} vs A ${pct(v.stats.A.detectionRate)}` }),
            el("span", { text: `Speed B ${num(v.stats.B.medianSec, "s")} vs C ${num(v.stats.C.medianSec, "s")} · Load B ${num(v.stats.B.medianLoad, "")} vs C ${num(v.stats.C.medianLoad, "")}` }),
          ]),
        ])
      ));
      const cells = [];
      for (const trap of data.TRAPS) for (const s of ["A", "B", "C"]) {
        const hit = state.trials.find((t) => t.trapId === trap.id && t.surface === s);
        cells.push(el("span", { className: `matrix-cell${hit ? (hit.caught ? " done-caught" : " done-missed") : ""}`, text: hit ? `T${trap.id}${s}:${hit.elapsedSec}s/${hit.caught ? "✓" : "✕"}` : `T${trap.id}${s}: - ` }));
      }
      $("trial-matrix").replaceChildren(...cells);
    }

    const renderAll = () => { renderTopbarAndBanner(); renderStage(); renderInspector(); renderRecorderAndVerdict(); };
    const stopTimer = () => { if (state.timerInterval) clearInterval(state.timerInterval); state.timerInterval = null; state.timerRunning = false; };

    document.querySelectorAll(".surface-btn").forEach((b) => b.addEventListener("click", () => selectSurface(b.getAttribute("data-surface"))));
    document.querySelectorAll("#caught-group button").forEach((b) => b.addEventListener("click", () => { state.formCaught = b.getAttribute("data-caught"); renderRecorderAndVerdict(); }));
    document.querySelectorAll("#load-group button").forEach((b) => b.addEventListener("click", () => { state.formLoad = Number(b.getAttribute("data-load")); renderRecorderAndVerdict(); }));

    $("btn-timer-toggle").addEventListener("click", () => {
      if (state.timerRunning) stopTimer();
      else {
        state.timerRunning = true; state.timerStartMs = Date.now() - state.elapsedSec * 1000;
        state.timerInterval = setInterval(() => { state.elapsedSec = Number(((Date.now() - state.timerStartMs) / 1000).toFixed(1)); $("stopwatch-readout").textContent = formatTimer(state.elapsedSec); }, 100);
      }
      renderRecorderAndVerdict();
    });
    $("btn-timer-reset").addEventListener("click", () => { stopTimer(); state.elapsedSec = 0; renderRecorderAndVerdict(); });
    $("btn-why-unknown").addEventListener("click", () => setInspector({
      title: "Unlogged Event Query", quote: null,
      receipt: { event_id: "evt_none", component: "WhylineLog", outcome: "unknown", reason_code: "unknown", evidence_fields: { note: "No audit record exists; OpenDive refuses to fabricate a reason." } },
    }));
    $("btn-save-trial").addEventListener("click", () => {
      stopTimer();
      const entry = { trapId: state.trapId, surface: state.surface, elapsedSec: Number((state.elapsedSec || 0.1).toFixed(1)), caught: state.formCaught === "yes", cognitiveLoad: state.formLoad, savedAtIso: new Date().toISOString() };
      state.trials = state.trials.filter((t) => !(t.trapId === entry.trapId && t.surface === entry.surface)).concat([entry]);
      saveTrials(state.trials); state.elapsedSec = 0;
      $("recorder-feedback").textContent = `Saved Trap ${entry.trapId} · Surface ${entry.surface} (${entry.elapsedSec}s, ${entry.caught ? "caught" : "missed"}, load ${entry.cognitiveLoad}/5).`;
      renderRecorderAndVerdict();
    });
    $("btn-reset-all").addEventListener("click", () => { stopTimer(); state.trials = []; state.elapsedSec = 0; saveTrials([]); $("recorder-feedback").textContent = "Cleared all saved trials."; renderRecorderAndVerdict(); });
    $("btn-export-json").addEventListener("click", () => {
      const report = { protocol: "OpenDive v3 Phase 3 Zero-Code 4-Trap Storyboard Falsifier", exportedAtIso: new Date().toISOString(), verdicts: computeKillVerdict(state.trials, data.PARADIGMS), trials: state.trials };
      const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
      const a = el("a", { href: url, download: "opendive_phase3_falsifier_scorecard.json" });
      document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
      $("recorder-feedback").textContent = "Exported JSON scorecard.";
    });
    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (["1", "2", "3", "4"].includes(e.key)) selectTrap(Number(e.key));
      else if (["a", "b", "c", "A", "B", "C"].includes(e.key)) selectSurface(e.key.toUpperCase());
    });
    renderAll();
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initApp);
    else initApp();
  }

  const EXPORTS = { REASON_CODES, evaluateKleeneAst, convertPricingUnits, computeMedian, computeKillVerdict };
  root.OpenDiveFalsifierLogic = EXPORTS;
  if (typeof module !== "undefined" && module.exports) module.exports = EXPORTS;
})(typeof globalThis !== "undefined" ? globalThis : window);
