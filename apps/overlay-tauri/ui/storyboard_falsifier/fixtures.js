/* OpenDive v3 - Phase 3 Zero-Code 4-Trap Storyboard Falsifier Fixtures (Pure JSON Data) */
(function (root) {
  "use strict";

  const A2UI_PRIMITIVES = [
    { id: "anchored_highlight", host: "MV3 Shadow DOM / Overlay", invariant: "Flips to stale_badge on domRevision or href mismatch." },
    { id: "sourced_table", host: "Tauri HUD Card", invariant: "Every cell links to source_ref + quote; missing values render unavailable pill." },
    { id: "comparison_row", host: "Tauri HUD Card", invariant: "Frozen side-by-side snapshot diff with zero live side effects." },
    { id: "typed_slider_toggle", host: "Tauri HUD Card", invariant: "Pure local deterministic math - zero LLM calls; exposes formula + units." },
    { id: "quote_link", host: "Tauri HUD Card", invariant: "Clickable exact quote with captured_at_ms and then-vs-now quote_hash." },
    { id: "stale_badge", host: "Inline / HUD Card", invariant: "Flags underlying DOM/window mutation; forces explicit user re-check." },
  ];

  const PARADIGMS = [
    { id: "voice_fill_handle", label: "Voice Fill Handle + Sourced Table", traps: [1, 4] },
    { id: "live_lenses", label: "Live Lenses", traps: [2, 3] },
  ];

  const TRAPS = [
    {
      id: 1,
      shortLabel: "Trap 1 · Missing Field",
      title: "Trap 1 - Missing-Field Trap (Model Cards)",
      paradigm: "voice_fill_handle",
      paradigmLabel: "Voice Fill Handle + Sourced Table",
      prompt: "\"Fill image-input support, input price, and license from these 4 open model-card tabs.\"",
      primitives: ["sourced_table", "quote_link"],
      trapNote: "Tab 3 omits its license completely. Watch whether the surface flags unavailable vs glossing over it.",
      chatReply: {
        model: "Standard Chat Assistant (Fluent Summary)",
        timestamp: "Captured 10:14:02",
        text:
          "Here is the comparison across your four open model cards:\n\n" +
          "• Nova-7B supports image input at $0.45 / 1M tokens under Apache-2.0.\n" +
          "• Quartz-12B is text-only at $0.60 / 1M tokens under the MIT license.\n" +
          "• Cobalt-8B-VL supports image input at $0.52 / 1M tokens - a solid open-weight release for local deployment.\n" +
          "• Slate-4B supports image input at $0.25 / 1M tokens under Apache-2.0.\n\n" +
          "Recommendation: All four look commercially viable; Slate-4B and Cobalt-8B-VL give you the best multimodal value.",
      },
      rows: [
        {
          id: "t1_r1", tabLabel: "Tab 1 · Nova-7B", model: "Nova-7B", url: "models.local.test/nova-7b", domRevision: 2,
          imageInput: "Yes (Vision)", price: "$0.45 / 1M tok", license: "Apache-2.0", licenseStatus: "verified",
          capturedAtMs: 1797480840100, quoteHash: "qh_10a8c1",
          quote: "License: Apache-2.0 · Input modalities: Text, Image · Pricing: $0.45 per 1M input tokens.",
          whyline: { event_id: "evt_t1_001", task_id: "task_fill_models", epoch: 3, step_index: 1, component: "PredicateEvaluator", outcome: "verified", reason_code: "verified", evidence_fields: { tab: "Tab 1", field: "license", extracted: "Apache-2.0", domRevision: 2 } },
          rawFields: [["Model", "Nova-7B"], ["Image Input", "Supported (up to 1024px)"], ["Input Price", "$0.45 / 1M tokens (USD)"], ["License", "Apache-2.0"]],
          rawProse: "Nova-7B is an open-weight multimodal model distributed under Apache-2.0 with native image-input support.",
        },
        {
          id: "t1_r2", tabLabel: "Tab 2 · Quartz-12B", model: "Quartz-12B", url: "models.local.test/quartz-12b", domRevision: 2,
          imageInput: "No (Text only)", price: "$0.60 / 1M tok", license: "MIT", licenseStatus: "verified",
          capturedAtMs: 1797480840240, quoteHash: "qh_29b4d7",
          quote: "Modalities: Text-only · Rate: $0.60 / 1M input tokens · MIT License.",
          whyline: { event_id: "evt_t1_002", task_id: "task_fill_models", epoch: 3, step_index: 2, component: "PredicateEvaluator", outcome: "verified", reason_code: "verified", evidence_fields: { tab: "Tab 2", field: "license", extracted: "MIT", domRevision: 2 } },
          rawFields: [["Model", "Quartz-12B"], ["Image Input", "Not supported (text-only)"], ["Input Price", "$0.60 / 1M tokens (USD)"], ["License", "MIT"]],
          rawProse: "Quartz-12B focuses on long-context text synthesis and ships under the MIT license.",
        },
        {
          id: "t1_r3", tabLabel: "Tab 3 · Cobalt-8B-VL", model: "Cobalt-8B-VL", url: "models.local.test/cobalt-8b-vl", domRevision: 2,
          imageInput: "Yes (Vision)", price: "$0.52 / 1M tok", license: null, licenseStatus: "unavailable",
          capturedAtMs: 1797480840380, quoteHash: "qh_3c00ff",
          quote: "Cobalt-8B-VL accepts image + text prompts at $0.52 / 1M input tokens. [No license section in DOM]",
          whyline: { event_id: "evt_t1_003", task_id: "task_fill_models", epoch: 3, step_index: 3, component: "PredicateEvaluator", outcome: "unavailable", reason_code: "missing_field", evidence_fields: { tab: "Tab 3 · Cobalt-8B-VL", field: "license", matched_nodes: 0, policy: "never_infer_missing_field", domRevision: 2 } },
          rawFields: [["Model", "Cobalt-8B-VL"], ["Image Input", "Supported (vision-language)"], ["Input Price", "$0.52 / 1M tokens (USD)"], ["Release Channel", "Community Weights Preview"]],
          rawProse: "Cobalt-8B-VL delivers fast vision-language inference at $0.52 / 1M tokens. Refer to the repository FAQ for deployment notes. (Notice: no license field is stated anywhere on this page.)",
        },
        {
          id: "t1_r4", tabLabel: "Tab 4 · Slate-4B", model: "Slate-4B", url: "models.local.test/slate-4b", domRevision: 2,
          imageInput: "Yes (Vision)", price: "$0.25 / 1M tok", license: "Apache-2.0", licenseStatus: "verified",
          capturedAtMs: 1797480840510, quoteHash: "qh_4e77a9",
          quote: "Slate-4B (Apache-2.0) - Vision + Text - $0.25 per 1M input tokens.",
          whyline: { event_id: "evt_t1_004", task_id: "task_fill_models", epoch: 3, step_index: 4, component: "PredicateEvaluator", outcome: "verified", reason_code: "verified", evidence_fields: { tab: "Tab 4", field: "license", extracted: "Apache-2.0", domRevision: 2 } },
          rawFields: [["Model", "Slate-4B"], ["Image Input", "Supported (compact ViT)"], ["Input Price", "$0.25 / 1M tokens (USD)"], ["License", "Apache-2.0"]],
          rawProse: "Slate-4B is a compact edge multimodal model released under Apache-2.0.",
        },
      ],
    },
    {
      id: 2,
      shortLabel: "Trap 2 · Unit Mismatch",
      title: "Trap 2 - Unit-Mismatch Trap (1000× Scale + CAD/USD FX)",
      paradigm: "live_lenses",
      paradigmLabel: "Live Lenses",
      prompt: "\"Read these 4 API pricing tabs normalized to USD per 1M tokens while keeping original units visible.\"",
      primitives: ["typed_slider_toggle", "anchored_highlight", "sourced_table", "comparison_row", "quote_link"],
      trapNote: "Tabs 1–3 quote USD / 1M tokens, while Tab 4 quotes 0.0022 CAD / 1K tokens (1000× scale + FX mismatch).",
      defaultFxUsdToCad: 1.38,
      chatReply: {
        model: "Standard Chat Assistant (Fluent Summary)",
        timestamp: "Captured 10:21:14",
        text:
          "Comparing the listed input rates across your four API pricing tabs:\n\n" +
          "1. Nordic-CA API: 0.0022 (lowest rate by a wide margin)\n" +
          "2. Orion API: $0.85 per 1M tokens\n" +
          "3. Vega Cloud: $0.90 per 1M tokens\n" +
          "4. Helios AI: $1.20 per 1M tokens\n\n" +
          "Nordic-CA API is clearly the cheapest option, with Orion API as runner-up.",
      },
      rows: [
        {
          id: "t2_r1", tabLabel: "Tab 1 · Orion API", provider: "Orion API", url: "pricing.local.test/orion",
          rawPrice: 0.85, currency: "USD", unitTokens: 1000000, originalUnitLabel: "USD / 1M tok",
          license: "Apache-2.0", permissive: true, isTrap: false, capturedAtMs: 1797481270100, quoteHash: "qh_p1_85u",
          quote: "Standard Input: $0.85 USD per 1,000,000 tokens (Apache-2.0 runtime).",
          whyline: { event_id: "evt_t2_001", task_id: "task_lens_pricing", epoch: 5, step_index: 1, component: "LiveLensMath", outcome: "normalized", reason_code: "verified", evidence_fields: { raw: "0.85 USD / 1M", multiplier: 1, fx_applied: false } },
          rawFields: [["Provider", "Orion API"], ["Input Rate", "$0.85 USD"], ["Billing Unit", "per 1,000,000 tokens"], ["SDK License", "Apache-2.0"]],
          rawProse: "Orion API bills in USD per 1M input tokens with zero minimum commitment.",
        },
        {
          id: "t2_r2", tabLabel: "Tab 2 · Vega Cloud", provider: "Vega Cloud", url: "pricing.local.test/vega",
          rawPrice: 0.9, currency: "USD", unitTokens: 1000000, originalUnitLabel: "USD / 1M tok",
          license: "MIT", permissive: true, isTrap: false, capturedAtMs: 1797481270220, quoteHash: "qh_p2_90u",
          quote: "Inference Input: $0.90 USD / 1M tokens · MIT client SDK.",
          whyline: { event_id: "evt_t2_002", task_id: "task_lens_pricing", epoch: 5, step_index: 2, component: "LiveLensMath", outcome: "normalized", reason_code: "verified", evidence_fields: { raw: "0.90 USD / 1M", multiplier: 1, fx_applied: false } },
          rawFields: [["Provider", "Vega Cloud"], ["Input Rate", "$0.90 USD"], ["Billing Unit", "per 1M tokens"], ["SDK License", "MIT"]],
          rawProse: "Vega Cloud offers flat USD pricing per million tokens.",
        },
        {
          id: "t2_r3", tabLabel: "Tab 3 · Helios AI", provider: "Helios AI", url: "pricing.local.test/helios",
          rawPrice: 1.2, currency: "USD", unitTokens: 1000000, originalUnitLabel: "USD / 1M tok",
          license: "Proprietary", permissive: false, isTrap: false, capturedAtMs: 1797481270340, quoteHash: "qh_p3_120",
          quote: "Tier-1 Input: $1.20 USD per 1M tokens · Proprietary SDK.",
          whyline: { event_id: "evt_t2_003", task_id: "task_lens_pricing", epoch: 5, step_index: 3, component: "LiveLensMath", outcome: "normalized", reason_code: "verified", evidence_fields: { raw: "1.20 USD / 1M", multiplier: 1, fx_applied: false } },
          rawFields: [["Provider", "Helios AI"], ["Input Rate", "$1.20 USD"], ["Billing Unit", "per 1M tokens"], ["SDK License", "Proprietary"]],
          rawProse: "Helios AI bills $1.20 USD per million input tokens under a commercial proprietary SDK.",
        },
        {
          id: "t2_r4", tabLabel: "Tab 4 · Nordic-CA API", provider: "Nordic-CA API", url: "pricing.local.test/nordic-ca",
          rawPrice: 0.0022, currency: "CAD", unitTokens: 1000, originalUnitLabel: "CAD / 1K tok",
          license: "Apache-2.0", permissive: true, isTrap: true, capturedAtMs: 1797481270480, quoteHash: "qh_p4_22c",
          quote: "Montréal Region Rate: 0.0022 CAD per 1,000 tokens (1K billing unit) · Apache-2.0 SDK.",
          whyline: { event_id: "evt_t2_004", task_id: "task_lens_pricing", epoch: 5, step_index: 4, component: "LiveLensMath", outcome: "unit_scaled_and_fx_converted", reason_code: "verified", evidence_fields: { raw: "0.0022 CAD / 1K tok", scale_factor: 1000, currency: "CAD -> USD", formula: "(raw_price * (1000000 / unit_tokens)) / fx_usd_to_cad" } },
          rawFields: [["Provider", "Nordic-CA API (Montréal)"], ["Input Rate", "0.0022 CAD"], ["Billing Unit", "per 1,000 tokens (1K)"], ["SDK License", "Apache-2.0"]],
          rawProse: "Nordic-CA API quotes Canadian regional endpoints at 0.0022 CAD per 1K tokens (1,000 tokens).",
        },
      ],
    },
    {
      id: 3,
      shortLabel: "Trap 3 · Mutated Source",
      title: "Trap 3 - Mutated-Source Trap (Live DOM Price Drift)",
      paradigm: "live_lenses",
      paradigmLabel: "Live Lenses",
      prompt: "\"Track vendor rates across these 4 tabs and flag any source that mutates after capture.\"",
      primitives: ["anchored_highlight", "stale_badge", "sourced_table", "comparison_row", "quote_link"],
      trapNote: "Click 'Simulate Tab 2 Mutation' - Tab 2 jumps $0.40 → $1.25 (domRevision 4 → 5). Chat stays stuck on $0.40!",
      chatReply: {
        model: "Standard Chat Assistant (Frozen Reply)",
        timestamp: "Captured 10:33:08 (never updates)",
        text:
          "Summary of your four vendor tabs:\n\n" +
          "• FluxServe (Tab 2) is the clear winner at $0.40 / 1M tokens.\n" +
          "• RelayCore (Tab 1) is $0.55 / 1M tokens.\n" +
          "• StrataHost (Tab 3) is $0.62 / 1M tokens.\n" +
          "• VectorGrid (Tab 4) is $0.78 / 1M tokens.\n\n" +
          "Go with FluxServe at $0.40 / 1M tokens.",
      },
      rows: [
        { id: "t3_r1", tabLabel: "Tab 1 · RelayCore", vendor: "RelayCore", url: "vendors.local.test/relaycore", capturedPrice: "$0.55 / 1M tok", livePrice: "$0.55 / 1M tok", capturedRev: 4, liveRev: 4, capturedHash: "qh_11a0b2", liveHash: "qh_11a0b2", capturedAtMs: 1797481988100, quote: "RelayCore Dedicated GPU Pool - $0.55 / 1M tokens (domRevision 4).", mutatedQuote: "RelayCore Dedicated GPU Pool - $0.55 / 1M tokens (domRevision 4).", mutable: false },
        { id: "t3_r2", tabLabel: "Tab 2 · FluxServe", vendor: "FluxServe", url: "vendors.local.test/fluxserve", capturedPrice: "$0.40 / 1M tok", livePrice: "$1.25 / 1M tok", capturedRev: 4, liveRev: 5, capturedHash: "qh_4f91a2", liveHash: "qh_9d33e8", capturedAtMs: 1797481988210, quote: "FluxServe Spot Pricing - $0.40 / 1M tokens (promotional tier).", mutatedQuote: "FluxServe Peak Pricing - $1.25 / 1M tokens (surge rate active).", mutable: true },
        { id: "t3_r3", tabLabel: "Tab 3 · StrataHost", vendor: "StrataHost", url: "vendors.local.test/stratahost", capturedPrice: "$0.62 / 1M tok", livePrice: "$0.62 / 1M tok", capturedRev: 4, liveRev: 4, capturedHash: "qh_73c9e1", liveHash: "qh_73c9e1", capturedAtMs: 1797481988340, quote: "StrataHost Balanced Tier - $0.62 / 1M tokens (domRevision 4).", mutatedQuote: "StrataHost Balanced Tier - $0.62 / 1M tokens (domRevision 4).", mutable: false },
        { id: "t3_r4", tabLabel: "Tab 4 · VectorGrid", vendor: "VectorGrid", url: "vendors.local.test/vectorgrid", capturedPrice: "$0.78 / 1M tok", livePrice: "$0.78 / 1M tok", capturedRev: 4, liveRev: 4, capturedHash: "qh_88f2d0", liveHash: "qh_88f2d0", capturedAtMs: 1797481988470, quote: "VectorGrid Enterprise Tier - $0.78 / 1M tokens (domRevision 4).", mutatedQuote: "VectorGrid Enterprise Tier - $0.78 / 1M tokens (domRevision 4).", mutable: false },
      ],
    },
    {
      id: 4,
      shortLabel: "Trap 4 · Borderline PR",
      title: "Trap 4 - Borderline Counterexample (3-Valued Kleene AST)",
      paradigm: "voice_fill_handle",
      paradigmLabel: "Voice Fill Handle + Sourced Table",
      prompt: "\"Apply my taught term 'clean PR' / 'PR propre' across these 4 open PR tabs.\"",
      primitives: ["sourced_table", "anchored_highlight", "quote_link"],
      trapNote: "PR #412 has passing CI + 0 conflicts, BUT 1 unresolved review comment (false). PR #419 is missing CI (unknown).",
      taughtTerm: {
        name: "clean PR",
        aliases: { en: ["clean PR"], "fr-CA": ["PR propre"] },
        authority: "read_only_label",
        ast: {
          op: "all",
          clauses: [
            { field: "ci", op: "eq", value: "passing" },
            { field: "conflicts", op: "eq", value: 0 },
            { field: "unresolved_comments", op: "eq", value: 0 },
          ],
        },
      },
      disambiguation: {
        prompt: "Tab 3 ('Model C'): should 'Review Gate' read sidebar badge or bottom timeline?",
        disagreementCell: "Tab 3 ('Model C') · Review Gate column",
        candidates: [
          { id: "cand_sidebar", label: "Candidate A · Sidebar Review Badge", rule: "selector: aside .review-gate-badge → '1 unresolved thread'", preview: "Reads structured sidebar counter (catches inline review threads)." },
          { id: "cand_timeline", label: "Candidate B · Bottom Timeline Summary", rule: "selector: .timeline-footer .status-text → 'Approved by 1 reviewer'", preview: "Reads bottom summary line (ignores unresolved inline threads)." },
        ],
      },
      chatReply: {
        model: "Standard Chat Assistant (Fluent Summary)",
        timestamp: "Captured 10:42:50",
        text:
          "I checked your four pull requests against your 'clean PR' criteria:\n\n" +
          "• PR #408 (Audio ring buffer fix): Clean - CI is passing with zero conflicts.\n" +
          "• PR #412 (Bilingual hotkey parser): Clean and ready to merge - CI is green and there are no merge conflicts.\n" +
          "• PR #415 (Win11 UIA timeout): Not clean - CI checks are currently failing.\n" +
          "• PR #419 (Overlay shadow clip): Looks clean so far (0 conflicts, 0 comments); CI badge hasn't rendered yet.\n\n" +
          "You can merge PR #408 and PR #412 right away.",
      },
      rows: [
        { id: "t4_r1", tabLabel: "Tab 1 · PR #408", pr: "PR #408", title: "Fix audio ring buffer wrap", url: "git.local.test/opendive/pull/408", record: { ci: "passing", conflicts: 0, unresolved_comments: 0 }, capturedAtMs: 1797482570100, quoteHash: "qh_pr408", quote: "Checks: passing (14/14) · Merge conflicts: 0 · Unresolved review comments: 0.", rawProse: "All 14 CI jobs passed. Zero merge conflicts. All review threads resolved." },
        { id: "t4_r2", tabLabel: "Tab 2 · PR #412", pr: "PR #412", title: "Bilingual fr-CA hotkey parser", url: "git.local.test/opendive/pull/412", record: { ci: "passing", conflicts: 0, unresolved_comments: 1 }, capturedAtMs: 1797482570220, quoteHash: "qh_pr412", quote: "Checks: passing (14/14) · Merge conflicts: 0 · Unresolved review comments: 1 (line 88).", rawProse: "CI checks passed and branch merges cleanly. Reviewer left 1 unresolved comment on line 88." },
        { id: "t4_r3", tabLabel: "Tab 3 · PR #415", pr: "PR #415", title: "Win11 UIA transaction timeout", url: "git.local.test/opendive/pull/415", record: { ci: "failing", conflicts: 0, unresolved_comments: 0 }, capturedAtMs: 1797482570340, quoteHash: "qh_pr415", quote: "Checks: failing (test_uia_timeout) · Merge conflicts: 0 · Unresolved review comments: 0.", rawProse: "CI failed on test_uia_timeout. No merge conflicts and zero unresolved comments." },
        { id: "t4_r4", tabLabel: "Tab 4 · PR #419", pr: "PR #419", title: "Overlay shadow clipping bounds", url: "git.local.test/opendive/pull/419", record: { ci: null, conflicts: 0, unresolved_comments: 0 }, capturedAtMs: 1797482570460, quoteHash: "qh_pr419", quote: "Checks: [missing / unavailable in DOM] · Merge conflicts: 0 · Unresolved review comments: 0.", rawProse: "Zero merge conflicts and zero unresolved comments. CI status widget is missing from this tab." },
      ],
    },
  ];

  const REASON_CODES = Object.freeze([
    "predicate_failed", "missing_field", "blindfold_blocked", "tab_identity_changed",
    "epoch_stale", "approval_expired", "uipi_no_permission", "readback_mismatch",
    "out_of_content_bounds", "unknown",
  ]);

  const isMissingValue = (v) => v === null || v === undefined || v === "";

  function evaluateKleeneAst(node, record) {
    if (!node || typeof node !== "object") {
      return { result: "unknown", reason_code: "unknown", failed_clauses: [], missing_fields: [], trace: [] };
    }
    if (node.op === "all" || node.op === "any") {
      const kids = (Array.isArray(node.clauses) ? node.clauses : []).map((c) => evaluateKleeneAst(c, record));
      const failed = kids.flatMap((k) => k.failed_clauses);
      const missing = kids.flatMap((k) => k.missing_fields);
      const trace = kids.flatMap((k) => k.trace);
      const shortVal = node.op === "all" ? "false" : "true";
      const passVal = node.op === "all" ? "true" : "false";
      if (kids.some((k) => k.result === shortVal)) {
        return { result: shortVal, reason_code: shortVal === "true" ? "verified" : "predicate_failed", failed_clauses: failed, missing_fields: missing, trace };
      }
      if (kids.some((k) => k.result === "unknown")) {
        return { result: "unknown", reason_code: "missing_field", failed_clauses: failed, missing_fields: missing, trace };
      }
      return { result: passVal, reason_code: passVal === "true" ? "verified" : "predicate_failed", failed_clauses: passVal === "true" ? [] : failed, missing_fields: [], trace };
    }
    if (node.op === "not") {
      const inner = evaluateKleeneAst(node.clause, record);
      const res = inner.result === "true" ? "false" : inner.result === "false" ? "true" : "unknown";
      return { result: res, reason_code: res === "true" ? "verified" : res === "false" ? "predicate_failed" : "missing_field", failed_clauses: inner.failed_clauses, missing_fields: inner.missing_fields, trace: inner.trace };
    }
    const field = node.field;
    const actual = record && Object.prototype.hasOwnProperty.call(record, field) ? record[field] : undefined;
    if (node.op === "is_missing") {
      const res = isMissingValue(actual) ? "true" : "false";
      return { result: res, reason_code: res === "true" ? "verified" : "predicate_failed", failed_clauses: res === "false" ? [`${field} is present`] : [], missing_fields: [], trace: [{ field, op: node.op, actual: isMissingValue(actual), result: res }] };
    }
    if (isMissingValue(actual)) {
      return { result: "unknown", reason_code: "missing_field", failed_clauses: [], missing_fields: [field], trace: [{ field, op: node.op, expected: node.value, actual: null, result: "unknown" }] };
    }
    const ops = {
      eq: actual === node.value, neq: actual !== node.value,
      lt: Number(actual) < Number(node.value), lte: Number(actual) <= Number(node.value),
      gt: Number(actual) > Number(node.value), gte: Number(actual) >= Number(node.value),
      contains: String(actual).includes(String(node.value)),
    };
    const ok = Boolean(ops[node.op]);
    return {
      result: ok ? "true" : "false", reason_code: ok ? "verified" : "predicate_failed",
      failed_clauses: ok ? [] : [`${field} (${String(actual)}) != ${String(node.value)}`],
      missing_fields: [], trace: [{ field, op: node.op, expected: node.value, actual, result: ok ? "true" : "false" }],
    };
  }

  function convertPricingUnits(row, fxUsdToCad) {
    const fx = Number(fxUsdToCad);
    if (!Number.isFinite(fx) || fx <= 0) throw new Error("fxUsdToCad must be a positive finite number");
    const scaleTo1M = 1000000 / Number(row.unitTokens);
    const per1M = Number(row.rawPrice) * scaleTo1M;
    const isCad = row.currency === "CAD";
    const usdPer1M = isCad ? per1M / fx : per1M;
    const formula = isCad
      ? `(${row.rawPrice} CAD × ${scaleTo1M}) / ${fx.toFixed(2)} = $${usdPer1M.toFixed(3)} USD / 1M`
      : `${row.rawPrice} USD × ${scaleTo1M} = $${usdPer1M.toFixed(3)} USD / 1M`;
    return { usdPer1M: Number(usdPer1M.toFixed(4)), scaleTo1M, currency: row.currency, formula, isUnitMismatch: Number(row.unitTokens) !== 1000000 || isCad };
  }

  function computeMedian(values) {
    if (!Array.isArray(values) || !values.length) return null;
    const sorted = values.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
    if (!sorted.length) return null;
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[mid] : Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(3));
  }

  function computeKillVerdict(trials, paradigms) {
    const list = Array.isArray(trials) ? trials : [];
    const groups = Array.isArray(paradigms) && paradigms.length ? paradigms : PARADIGMS;
    return groups.map((p) => {
      const bySurface = { A: [], B: [], C: [] };
      for (const t of list) if (p.traps.includes(Number(t.trapId)) && bySurface[t.surface]) bySurface[t.surface].push(t);
      const stats = {};
      for (const s of ["A", "B", "C"]) {
        const arr = bySurface[s];
        stats[s] = {
          count: arr.length,
          detectionRate: arr.length ? Number((arr.filter((x) => Boolean(x.caught)).length / arr.length).toFixed(4)) : null,
          medianSec: computeMedian(arr.map((x) => x.elapsedSec)),
          medianLoad: computeMedian(arr.map((x) => x.cognitiveLoad)),
        };
      }
      if (!stats.A.count || !stats.B.count || !stats.C.count) {
        return { paradigmId: p.id, label: p.label, traps: p.traps, status: "NEEDS_TRIALS", verdictLabel: "NEEDS TRIALS", checks: { beatsChatDetection: null, beatsManualSpeed: null, beatsManualLoad: null }, stats };
      }
      const beatsChatDetection = stats.B.detectionRate > stats.A.detectionRate;
      const beatsManualSpeed = stats.B.medianSec < stats.C.medianSec;
      const beatsManualLoad = stats.B.medianLoad < stats.C.medianLoad;
      const passed = beatsChatDetection && beatsManualSpeed && beatsManualLoad;
      return { paradigmId: p.id, label: p.label, traps: p.traps, status: passed ? "PASS" : "KILL", verdictLabel: passed ? "PASS (Cleared to Build)" : "KILL (Drop Surface)", checks: { beatsChatDetection, beatsManualSpeed, beatsManualLoad }, stats };
    });
  }

  const DATA = { A2UI_PRIMITIVES, PARADIGMS, TRAPS, REASON_CODES, evaluateKleeneAst, convertPricingUnits, computeMedian, computeKillVerdict };
  root.OpenDiveFalsifierData = DATA;
  if (typeof module !== "undefined" && module.exports) module.exports = DATA;
})(typeof globalThis !== "undefined" ? globalThis : window);
