// OpenDive Client-Owned 6-Primitive A2UI Surface Card Renderer (HUD Pill).
// Strictly safe DOM construction (createElement + textContent only): zero innerHTML, zero eval.

const A2UI_PRIMITIVE_TYPES = Object.freeze(["sourced_table", "comparison_row", "typed_slider_toggle", "quote_link", "stale_badge", "anchored_highlight"]);

function evaluateSliderFormula(spec, sliderValue, toggleChecked) {
  const op = String(spec?.op || spec?.formula_op || "multiply").toLowerCase();
  const base = Number.isFinite(Number(spec?.base_value)) ? Number(spec.base_value) : 1;
  const val = Number.isFinite(Number(sliderValue)) ? Number(sliderValue) : Number(spec?.value ?? 1);
  const offset = Number.isFinite(Number(spec?.offset)) ? Number(spec.offset) : 0;
  const scale = Number.isFinite(Number(spec?.scale)) ? Number(spec.scale) : 1;
  const checked = Boolean(toggleChecked);
  const toggleFactor = checked && Number.isFinite(Number(spec?.toggle_multiplier)) ? Number(spec.toggle_multiplier) : 1;
  const precision = Number.isInteger(spec?.precision) && spec.precision >= 0 ? Math.min(6, spec.precision) : 2;

  let rawResult = null, autoFormula = "";
  if (op === "divide") {
    rawResult = val !== 0 ? (base / val) * scale * toggleFactor + offset : null;
    autoFormula = `${base} / ${val.toFixed(precision)}${scale !== 1 ? ` × ${scale}` : ""}`;
  } else if (op === "add") {
    rawResult = base + val + offset;
    autoFormula = `${base} + ${val.toFixed(precision)}`;
  } else if (op === "percent") {
    rawResult = base * (1 + val / 100) * toggleFactor + offset;
    autoFormula = `${base} × (1 + ${val.toFixed(precision)}%)`;
  } else if (op === "toggle_only") {
    rawResult = checked ? (spec?.on_value ?? 1) : (spec?.off_value ?? 0);
    autoFormula = checked ? String(spec?.on_label || "Enabled") : String(spec?.off_label || "Disabled");
  } else {
    rawResult = base * val * scale * toggleFactor + offset;
    autoFormula = `${base} × ${val.toFixed(precision)}${scale !== 1 ? ` × ${scale}` : ""}`;
  }
  const unitOut = String(spec?.unit_out || spec?.unit || "");
  const formatted = rawResult === null ? "unavailable" : typeof rawResult === "number" ? `${rawResult.toFixed(precision)}${unitOut ? " " + unitOut : ""}` : String(rawResult);
  return { result: rawResult, formatted, formula: String(spec?.formula_label || autoFormula), checked, value: val };
}

function formatCapturedTime(ms) {
  const num = Number(ms);
  if (!Number.isFinite(num) || num <= 0) return "";
  try {
    const d = new Date(num);
    return `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")}:${String(d.getUTCSeconds()).padStart(2, "0")} UTC`;
  } catch { return ""; }
}

function createSurfaceCardController(stage, onChange = () => {}) {
  const doc = stage?.ownerDocument || globalThis.document;
  const el = (tag, opts = {}, children = []) => {
    const node = doc.createElement(tag);
    if (opts.id) node.id = opts.id;
    if (opts.className) node.className = opts.className;
    if (opts.text !== undefined) node.textContent = String(opts.text);
    if (opts.type && (tag === "button" || tag === "input")) node.type = opts.type;
    if (opts.attrs) {
      for (const [k, v] of Object.entries(opts.attrs)) {
        if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    if (opts.dataset && node.dataset) {
      for (const [k, v] of Object.entries(opts.dataset)) node.dataset[k] = String(v);
    }
    if (opts.onClick) node.addEventListener("click", opts.onClick);
    if (opts.onInput) node.addEventListener("input", opts.onInput);
    if (opts.onChange) node.addEventListener("change", opts.onChange);
    for (const child of children) {
      if (child != null && child !== false) node.appendChild(child);
    }
    return node;
  };

  let cardEl = stage?.querySelector?.("#surface-card") || null;
  let titleEl, subtitleEl, dismissBtn, bodyEl, previewEl;
  if (!cardEl && doc && typeof doc.createElement === "function" && typeof stage?.appendChild === "function") {
    titleEl = el("strong", { id: "surface-title" });
    subtitleEl = el("span", { id: "surface-subtitle", className: "surface-subtitle" });
    dismissBtn = el("button", { id: "btn-surface-dismiss", type: "button", text: "Dismiss" });
    const head = el("header", { className: "hud-row surface-head" }, [titleEl, subtitleEl, dismissBtn]);
    bodyEl = el("div", { id: "surface-body", className: "surface-body", attrs: { tabindex: "0" } });
    previewEl = el("div", { id: "surface-quote-preview", className: "surface-quote-preview" });
    previewEl.hidden = true;
    cardEl = el("section", {
      id: "surface-card",
      className: "hud-sheet",
      attrs: { role: "region", "aria-label": "Live Lens Surface Card", tabindex: "-1" },
    }, [head, bodyEl, previewEl]);
    cardEl.hidden = true;
    stage.appendChild(cardEl);
  } else if (cardEl) {
    titleEl = stage.querySelector("#surface-title");
    subtitleEl = stage.querySelector("#surface-subtitle");
    dismissBtn = stage.querySelector("#btn-surface-dismiss");
    bodyEl = stage.querySelector("#surface-body");
    previewEl = stage.querySelector("#surface-quote-preview");
  }

  let activeCard = null;

  function showQuotePreview(title, quote, meta) {
    if (!previewEl) return;
    const header = el("div", { className: "surface-quote-head" }, [
      el("strong", { text: title || "Source Provenance" }),
      el("button", {
        type: "button",
        className: "surface-quote-close",
        text: "Hide",
        onClick: () => { previewEl.hidden = true; },
      }),
    ]);
    const quoteText = el("p", { className: "surface-quote-text", text: quote || "" });
    const nodes = [header, quoteText];
    if (meta) nodes.push(el("div", { className: "surface-quote-meta", text: meta }));
    previewEl.replaceChildren(...nodes);
    previewEl.hidden = false;
  }

  function renderSourcedTable(prim) {
    const columns = Array.isArray(prim.columns) ? prim.columns : Array.isArray(prim.headers) ? prim.headers : [];
    const rows = Array.isArray(prim.rows) ? prim.rows : [];
    const wrap = el("div", { className: "a2ui-block a2ui-table-wrap", dataset: { primitive: "sourced_table" } });
    if (prim.title) wrap.appendChild(el("div", { className: "a2ui-block-title", text: prim.title }));
    const table = el("table", { className: "a2ui-table" });
    if (columns.length) {
      const tr = el("tr", {}, columns.map((col) => el("th", { text: String(col) })));
      table.appendChild(el("thead", {}, [tr]));
    }
    const tbody = el("tbody");
    for (const row of rows) {
      const cells = Array.isArray(row)
        ? row
        : Array.isArray(row?.cells)
          ? row.cells
          : columns.map((c) => row?.[c]);
      const tr = el("tr");
      for (const cell of cells) {
        const td = el("td");
        if (cell && typeof cell === "object") {
          const isUnavail = String(cell.status || "").toLowerCase() === "unavailable";
          if (isUnavail) {
            td.appendChild(el("span", { className: "a2ui-pill a2ui-pill-unavailable", text: "unavailable" }));
          } else {
            const val = cell.value ?? cell.text ?? "";
            td.appendChild(el("span", { className: "a2ui-cell-val", text: String(val) }));
          }
          if (cell.quote || cell.source_ref) {
            const qLabel = String(cell.quote_label || cell.source_ref || "source");
            td.appendChild(el("button", {
              type: "button",
              className: "a2ui-quote-chip",
              text: qLabel,
              onClick: () => showQuotePreview(cell.source_ref || "Cell Source", cell.quote || qLabel, cell.url || ""),
            }));
          }
        } else {
          td.textContent = cell == null ? "" : String(cell);
        }
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    return wrap;
  }

  function renderComparisonRow(prim) {
    const rawVal = prim.raw ?? prim.before ?? prim.left ?? "";
    const normVal = prim.normalized ?? prim.after ?? prim.right ?? "";
    const row = el("div", { className: "a2ui-block a2ui-compare", dataset: { primitive: "comparison_row" } });
    if (prim.label) row.appendChild(el("span", { className: "a2ui-compare-label", text: prim.label }));
    const cols = el("div", { className: "a2ui-compare-cols" }, [
      el("div", { className: "a2ui-compare-cell" }, [
        el("small", { className: "a2ui-k", text: prim.raw_label || "Raw" }),
        el("code", { className: "a2ui-compare-raw", text: String(rawVal) }),
      ]),
      el("div", { className: "a2ui-compare-cell" }, [
        el("small", { className: "a2ui-k", text: prim.normalized_label || "Normalized" }),
        el("strong", { className: "a2ui-compare-norm", text: String(normVal) }),
      ]),
    ]);
    row.appendChild(cols);
    if (prim.delta || prim.unit) {
      row.appendChild(el("span", {
        className: "a2ui-pill a2ui-pill-neutral",
        text: [prim.delta, prim.unit].filter(Boolean).join(" · "),
      }));
    }
    return row;
  }

  function renderTypedSliderToggle(prim) {
    const hasSlider = prim.min !== undefined || prim.max !== undefined || prim.control === "slider";
    const hasToggle = prim.checked !== undefined || prim.toggle_label !== undefined || prim.control === "toggle";
    let curVal = Number.isFinite(Number(prim.value)) ? Number(prim.value) : Number(prim.min ?? 1);
    let curChecked = Boolean(prim.checked);

    const box = el("div", { className: "a2ui-block a2ui-slider-box", dataset: { primitive: "typed_slider_toggle" } });
    const outputEl = el("strong", { className: "a2ui-slider-output" });
    const formulaEl = el("span", { className: "a2ui-formula" });
    const header = el("div", { className: "a2ui-slider-head" }, [
      el("span", { className: "a2ui-block-title", text: prim.label || "Local What-If" }),
      outputEl,
    ]);
    box.appendChild(header);

    const recompute = () => {
      const calc = evaluateSliderFormula(prim, curVal, curChecked);
      outputEl.textContent = calc.formatted;
      const parts = [`Formula: ${calc.formula}`];
      if (prim.original_unit || prim.unit_in) parts.push(`Units: ${prim.original_unit || prim.unit_in}`);
      if (prim.missing_count !== undefined && prim.missing_count !== null) {
        parts.push(`Missing facts: ${prim.missing_count}`);
      }
      formulaEl.textContent = parts.join(" · ");
    };

    if (hasSlider) {
      const valBadge = el("code", { className: "a2ui-slider-val", text: String(curVal) });
      const range = el("input", {
        type: "range", className: "a2ui-range",
        attrs: { min: prim.min ?? 0, max: prim.max ?? 100, step: prim.step ?? 0.01, value: curVal, "aria-label": prim.label || "What-if parameter" },
        onInput: (ev) => { curVal = Number(ev?.target?.value ?? range.value); valBadge.textContent = String(curVal); recompute(); },
      });
      box.appendChild(el("div", { className: "a2ui-slider-ctrl" }, [range, valBadge]));
    }
    if (hasToggle) {
      const chk = el("input", {
        type: "checkbox", className: "a2ui-checkbox",
        attrs: { "aria-label": prim.toggle_label || prim.label || "Toggle option" },
        onChange: (ev) => { curChecked = Boolean(ev?.target?.checked ?? chk.checked); recompute(); },
      });
      chk.checked = curChecked;
      box.appendChild(el("label", { className: "a2ui-toggle-row" }, [chk, el("span", { text: prim.toggle_label || prim.label || "Enable" })]));
    }
    box.appendChild(formulaEl);
    recompute();
    return box;
  }

  function renderQuoteLink(prim) {
    const hashDrift = Boolean(prim.captured_hash && prim.current_hash && prim.captured_hash !== prim.current_hash);
    const isStale = Boolean(prim.stale) || hashDrift;
    const tsText = formatCapturedTime(prim.captured_at_ms);
    const badgeText = isStale ? "Changed · re-check" : "Verified · then = now";
    const metaParts = [prim.source_ref, tsText, prim.captured_hash ? `#${prim.captured_hash}` : ""].filter(Boolean);
    return el("button", {
      type: "button",
      className: "a2ui-block a2ui-quote-btn",
      dataset: { primitive: "quote_link", stale: isStale ? "true" : "false" },
      onClick: () => showQuotePreview(prim.label || prim.source_ref || "Captured Quote", prim.quote || "", metaParts.join(" · ")),
    }, [
      el("span", { className: "a2ui-quote-body", text: `"${String(prim.quote || prim.label || "")}"` }),
      el("span", { className: "a2ui-quote-foot" }, [
        el("span", { className: "a2ui-quote-ts", text: metaParts.join(" · ") || "Captured snapshot" }),
        el("span", { className: `a2ui-pill ${isStale ? "a2ui-pill-stale" : "a2ui-pill-ok"}`, text: badgeText }),
      ]),
    ]);
  }

  function renderStaleBadge(prim) {
    const label = prim.reason || prim.label || "Source mutated - re-check required";
    const nodes = [el("span", { className: "a2ui-pill a2ui-pill-stale", text: `STALE · ${label}` })];
    if (prim.reason_code) nodes.push(el("code", { className: "a2ui-reason-code", text: String(prim.reason_code) }));
    return el("div", { className: "a2ui-block a2ui-stale-row", dataset: { primitive: "stale_badge" } }, nodes);
  }

  function renderAnchoredHighlightChip(prim) {
    const isStale = Boolean(prim.stale) || String(prim.status || "").toLowerCase() === "stale";
    const rev = prim.dom_revision ?? prim.domRevision;
    const text = [prim.label || prim.target || prim.selector || "Anchored highlight", rev != null ? `rev ${rev}` : ""].filter(Boolean).join(" · ");
    return el("div", { className: "a2ui-block a2ui-chip-row", dataset: { primitive: "anchored_highlight", stale: isStale ? "true" : "false" } }, [
      el("span", { className: `a2ui-pill ${isStale ? "a2ui-pill-stale" : "a2ui-pill-ok"}`, text: isStale ? `STALE · ${text}` : text }),
    ]);
  }

  function renderPrimitive(prim) {
    if (!prim || typeof prim !== "object") return null;
    const kind = String(prim.kind || prim.type || prim.primitive || "").toLowerCase();
    switch (kind) {
      case "sourced_table": return renderSourcedTable(prim);
      case "comparison_row": return renderComparisonRow(prim);
      case "typed_slider_toggle": return renderTypedSliderToggle(prim);
      case "quote_link": return renderQuoteLink(prim);
      case "stale_badge": return renderStaleBadge(prim);
      case "anchored_highlight": return renderAnchoredHighlightChip(prim);
      default: return null;
    }
  }

  function onSurfaceCard(event) {
    if (!event || typeof event !== "object") return;
    activeCard = {
      card_id: String(event.card_id || ""),
      task_id: String(event.task_id || ""),
      epoch: Number(event.epoch ?? 0),
      title: String(event.title || "Surface"),
      subtitle: String(event.subtitle || ""),
      primitives: Array.isArray(event.primitives) ? event.primitives : [],
      dismissible: event.dismissible !== false,
    };
    if (titleEl) titleEl.textContent = activeCard.title;
    if (subtitleEl) {
      subtitleEl.textContent = activeCard.subtitle;
      subtitleEl.hidden = !activeCard.subtitle;
    }
    if (dismissBtn) dismissBtn.hidden = !activeCard.dismissible;
    if (previewEl) previewEl.hidden = true;
    if (bodyEl) {
      const rendered = activeCard.primitives.map(renderPrimitive).filter(Boolean);
      bodyEl.replaceChildren(...rendered);
      bodyEl.scrollTop = 0;
    }
  }

  function dismiss(silent = false) {
    if (!activeCard) return false;
    activeCard = null;
    if (previewEl) previewEl.hidden = true;
    if (!silent) onChange();
    return true;
  }

  function reset() { activeCard = null; if (previewEl) previewEl.hidden = true; if (cardEl) cardEl.hidden = true; }
  function render(hideBecauseOther) { if (cardEl) cardEl.hidden = !activeCard || Boolean(hideBecauseOther); }
  if (dismissBtn) dismissBtn.addEventListener("click", () => dismiss());
  return { onSurfaceCard, dismiss, reset, render, hasCard: () => Boolean(activeCard), getCard: () => activeCard };
}

function suggestErrorFix(msg) {
  const low = String(msg || "").toLowerCase();
  if (low.includes("screen recording") || low.includes("screencapturekit")) return "Open System Settings → Privacy & Security → Screen & System Audio Recording → enable OpenDive, then reopen OpenDive.";
  if (low.includes("accessibility")) return "Open System Settings → Privacy & Security → Accessibility → enable OpenDive, then reopen OpenDive.";
  if (low.includes("microphone") || low.includes("silence")) return "Open System Settings → Privacy & Security → Microphone → enable OpenDive, or test mic in Setup.";
  if (low.includes("planner llm") || low.includes("no provider")) return "Start Ollama (`ollama serve`) for free local AI, or enable a fallback brain in Tray → Setup & Models.";
  if (low.includes("blindfold")) return "Paused automatically on a sensitive app/password field - switch back to a normal window to continue.";
  if (low.includes("didn't catch") || low.includes("empty")) return "Speak a bit louder or hold the hotkey until you finish speaking.";
  return "Check what OpenDive heard above - rephrase or click the pill to type.";
}

const OpenDiveA2uiCards = { A2UI_PRIMITIVE_TYPES, evaluateSliderFormula, createSurfaceCardController, suggestErrorFix };
globalThis.OpenDiveA2uiCards = OpenDiveA2uiCards;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveA2uiCards;
