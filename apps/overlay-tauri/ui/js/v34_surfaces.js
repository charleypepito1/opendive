// OpenDive v3.4-v3.6 Bone Plate Surfaces Controller.
// Owns #skill-toast, #macro-toast, #hotkey-banner, #undo-pill, and #mem-indicator with strict textContent safety.

const UNDO_PILL_TTL_MS = 2400, SKILL_RECEIPT_TTL_MS = 2000;
const PROVENANCE_LABELS = Object.freeze({
  USER_OVERRIDE: "USER OVERRIDE", SHADOW_VERIFIED: "SHADOW VERIFIED",
  VOICE_REPAIR: "VOICE REPAIR", IDLE_REFLECTOR: "IDLE REFLECTOR",
});
const MEMORY_STATUS_LABELS = Object.freeze({
  ready: ["MEM READY", "ready"],
  paused_game: ["MEM GAME", "paused for gaming"],
  paused_battery: ["MEM BATT", "paused to save battery"],
  blindfold_purged: ["MEM PURGED", "purged by blindfold"],
  disabled: ["MEM OFF", "disabled"],
});

const V34_SURFACES_HTML = `
  <section id="skill-toast" class="hud-sheet" role="status" aria-live="polite" tabindex="-1"
           data-variant="proposal" data-provenance="USER_OVERRIDE" data-pending="false"
           data-error="false" data-can-become-key="false"
           aria-labelledby="skill-toast-eyebrow skill-toast-rule" hidden>
    <div id="skill-toast-plate" class="skill-plate">
      <div id="skill-toast-eyebrow" class="skill-eyebrow">LEARNED SKILL</div>
      <p id="skill-toast-rule" class="skill-rule"><span id="skill-toast-rule-pre"></span><code id="skill-toast-shortcut" class="skill-shortcut" hidden></code><span id="skill-toast-rule-post"></span></p>
    </div>
    <div id="skill-toast-tray" class="skill-tray">
      <span id="skill-toast-provenance" class="skill-provenance">USER OVERRIDE</span>
      <div class="skill-actions">
        <button type="button" id="btn-skill-save">Save</button>
        <button type="button" id="btn-skill-dismiss">Dismiss</button>
      </div>
    </div>
    <div id="skill-toast-receipt" class="skill-receipt" hidden>
      <span id="skill-receipt-text" class="skill-receipt-text"></span>
      <button type="button" id="btn-skill-undo">Undo</button>
    </div>
  </section>
  <section id="macro-toast" class="hud-sheet" role="dialog" tabindex="-1"
           aria-labelledby="macro-toast-title" aria-describedby="macro-toast-trigger" hidden>
    <div class="macro-plate">
      <h2 id="macro-toast-title">Save as instant voice shortcut?</h2>
      <code id="macro-toast-trigger"></code>
    </div>
    <div class="macro-tray">
      <span id="macro-toast-meta" class="mono"></span>
      <div class="macro-actions">
        <button type="button" id="btn-macro-dismiss">Dismiss <kbd>Esc</kbd></button>
        <button type="button" id="btn-macro-save" class="primary">Save <kbd>Yes</kbd></button>
      </div>
    </div>
  </section>
  <section id="hotkey-banner" class="hud-sheet" role="alert" hidden>
    <div class="hotkey-main">
      <span class="hotkey-badge">HOTKEY</span>
      <p id="hotkey-banner-msg"><code id="hotkey-current"></code> is in use by another app</p>
    </div>
    <div class="hotkey-actions">
      <button type="button" id="btn-hotkey-fallback" class="primary">Use <kbd id="hotkey-fallback-key"></kbd></button>
      <button type="button" id="btn-hotkey-setup">Setup</button>
      <button type="button" id="btn-hotkey-dismiss" aria-label="Dismiss">×</button>
    </div>
  </section>
  <div id="undo-pill" class="hud-sheet" role="status" aria-live="polite" hidden>
    <span id="undo-pill-badge" class="undo-badge">UNDONE</span>
    <span id="undo-pill-desc" class="undo-desc"></span>
    <code id="undo-pill-left" class="undo-left"></code>
  </div>`;

function createV34SurfacesController(stage, client, timers = globalThis, onChange = () => {}) {
  const $ = (id) => stage?.querySelector?.("#" + id) || null;
  const setText = (id, v) => { const el = $(id); if (el) el.textContent = String(v); };
  const setHidden = (id, f) => { const el = $(id); if (el) el.hidden = Boolean(f); };
  const setDisabled = (id, f) => { const el = $(id); if (el) el.disabled = Boolean(f); };
  const nowMs = () => (typeof timers?.now === "function" ? timers.now() : Date.now());

  let macro = null, hotkeyConflict = null, undo = null, undoTimer = null, memoryStatus = null;
  let skillProposal = null, skillReceipt = null, skillPending = false, skillError = false;
  let receiptTimer = null, receiptRemainingMs = 0, receiptStartedAt = null, lastBlocked = false;

  function callTauri(cmd, args) {
    const win = globalThis.window;
    const inv = win?.__TAURI__?.core?.invoke ?? win?.__TAURI_INTERNALS__?.invoke;
    if (typeof inv === "function") Promise.resolve(args === undefined ? inv(cmd) : inv(cmd, args)).catch(() => {});
  }
  function clearUndoTimer() {
    if (undoTimer != null && typeof timers?.clearTimeout === "function") timers.clearTimeout(undoTimer);
    undoTimer = null;
  }
  function clearReceiptTimer() {
    if (receiptTimer != null && typeof timers?.clearTimeout === "function") timers.clearTimeout(receiptTimer);
    receiptTimer = null; receiptStartedAt = null;
  }
  function suspendReceiptTimer() {
    if (receiptTimer == null) return;
    const elapsed = receiptStartedAt != null ? Math.max(0, nowMs() - receiptStartedAt) : 0;
    receiptRemainingMs = Math.max(0, receiptRemainingMs - elapsed);
    clearReceiptTimer();
  }
  function resumeReceiptTimer() {
    if (!skillReceipt || receiptTimer != null || typeof timers?.setTimeout !== "function") return;
    receiptStartedAt = nowMs();
    receiptTimer = timers.setTimeout(() => {
      skillReceipt = null; receiptTimer = null; receiptStartedAt = null; receiptRemainingMs = 0; onChange();
    }, Math.max(0, receiptRemainingMs));
  }

  function populateSkillProposalDom(item) {
    const app = item.app_label.trim(), summary = item.summary, shortcut = item.shortcut.trim();
    setText("skill-toast-eyebrow", app ? `LEARNED SKILL \u00b7 ${app.toUpperCase()}` : "LEARNED SKILL");
    const ruleEl = $("skill-toast-rule");
    if (ruleEl) ruleEl.title = shortcut && !summary.includes(shortcut) ? `${summary} ${shortcut}`.trim() : summary;
    if (shortcut) {
      const idx = summary.indexOf(shortcut);
      setText("skill-toast-rule-pre", idx >= 0 ? summary.slice(0, idx) : (summary ? `${summary} ` : ""));
      setText("skill-toast-shortcut", shortcut);
      setText("skill-toast-rule-post", idx >= 0 ? summary.slice(idx + shortcut.length) : "");
      setHidden("skill-toast-shortcut", false);
    } else {
      setText("skill-toast-rule-pre", summary); setText("skill-toast-shortcut", "");
      setText("skill-toast-rule-post", ""); setHidden("skill-toast-shortcut", true);
    }
    setText("skill-toast-provenance", PROVENANCE_LABELS[item.provenance] || "USER OVERRIDE");
  }

  function onSkillProposal(event) {
    if (!event || typeof event !== "object") return;
    const variant = event.variant === "receipt" ? "receipt" : "proposal";
    const prov = PROVENANCE_LABELS[event.provenance] ? String(event.provenance) : "USER_OVERRIDE";
    const rawTtl = Number(event.ttl_ms);
    const ttlMs = Number.isFinite(rawTtl) && rawTtl >= 0 ? rawTtl : SKILL_RECEIPT_TTL_MS;
    const item = {
      skill_id: String(event.skill_id || ""), app_label: String(event.app_label || ""),
      summary: String(event.summary || ""), shortcut: String(event.shortcut || ""),
      provenance: prov, variant, ttl_ms: ttlMs,
    };
    if (variant === "receipt") {
      clearReceiptTimer(); skillReceipt = item; receiptRemainingMs = ttlMs;
      setText("skill-receipt-text", item.summary);
    } else {
      skillProposal = item; skillPending = false; skillError = false;
      populateSkillProposalDom(item);
    }
  }

  function decideSkill(decision) {
    if (lastBlocked) return false;
    if (decision === "undo") {
      if (!skillReceipt || skillPending) return false;
      const sent = client?.sendSkillDecision?.(skillReceipt.skill_id, "undo");
      if (sent === false) { skillError = true; onChange(); return false; }
      clearReceiptTimer(); skillReceipt = null; receiptRemainingMs = 0; onChange();
      return true;
    }
    if (!skillProposal || skillPending) return false;
    const sent = client?.sendSkillDecision?.(skillProposal.skill_id, decision);
    if (sent === false) { skillError = true; skillPending = false; onChange(); return false; }
    skillProposal = null; skillPending = false; skillError = false; onChange();
    return true;
  }

  function dismissSkillReceipt() {
    if (!skillReceipt) return false;
    clearReceiptTimer(); skillReceipt = null; receiptRemainingMs = 0; onChange();
    return true;
  }
  function setSkillPending(flag) { skillPending = Boolean(flag); onChange(); }
  function setSkillError(flag) { skillError = Boolean(flag); if (skillError) skillPending = false; onChange(); }

  function onMacroSuggestion(event) {
    if (!event || typeof event !== "object") return;
    const steps = Math.max(1, Number(event.step_count ?? 1) || 1);
    const estMs = Math.max(0, Number(event.estimated_ms ?? 5) || 5);
    macro = {
      suggestion_id: String(event.suggestion_id || ""), trigger_phrase: String(event.trigger_phrase || ""),
      step_count: steps, app_or_domain: String(event.app_or_domain || ""), estimated_ms: estMs,
    };
    setText("macro-toast-trigger", `\u201c${macro.trigger_phrase}\u201d`);
    setText("macro-toast-meta", `${steps} step${steps === 1 ? "" : "s"} \u00b7 <${estMs} ms`);
  }

  function decideMacro(decision) {
    if (!macro) return false;
    client?.sendMacroDecision?.(macro.suggestion_id, decision);
    macro = null; onChange(); return true;
  }

  function onHotkeyConflict(event) {
    if (!event || typeof event !== "object") return;
    hotkeyConflict = {
      hotkey: String(event.hotkey || "Ctrl+Space"), fallback: String(event.fallback || "Win+Alt+Space"),
      error: String(event.error || ""),
    };
    setText("hotkey-current", hotkeyConflict.hotkey);
    setText("hotkey-fallback-key", hotkeyConflict.fallback);
  }

  function useFallbackHotkey() {
    if (!hotkeyConflict) return false;
    const fb = hotkeyConflict.fallback;
    if (typeof client?.sendHotkeyFallback === "function") client.sendHotkeyFallback(fb);
    else callTauri("open_setup_wizard");
    hotkeyConflict = null; onChange(); return true;
  }

  function openSetupFromBanner() { callTauri("open_setup_wizard"); hotkeyConflict = null; onChange(); return true; }
  function dismissHotkey() { if (!hotkeyConflict) return false; hotkeyConflict = null; onChange(); return true; }

  function onUndoResult(event) {
    if (!event || typeof event !== "object") return;
    clearUndoTimer();
    const ok = event.ok !== false, remaining = Math.max(0, Number(event.remaining ?? 0) || 0);
    undo = { ok, description: String(event.description || (ok ? "Undid last action" : "Nothing to undo")), remaining };
    const pill = $("undo-pill");
    if (pill?.dataset) pill.dataset.ok = String(ok);
    setText("undo-pill-badge", ok ? "UNDONE" : "UNDO");
    setText("undo-pill-desc", undo.description);
    setText("undo-pill-left", `${remaining} left`);
    if (typeof timers?.setTimeout === "function") {
      undoTimer = timers.setTimeout(() => { undo = null; undoTimer = null; onChange(); }, UNDO_PILL_TTL_MS);
    }
  }

  function dismissUndo() { if (!undo) return false; clearUndoTimer(); undo = null; onChange(); return true; }

  function onMemoryStatus(event) {
    if (!event || typeof event !== "object") return false;
    const entry = typeof event.status === "string" && Object.prototype.hasOwnProperty.call(MEMORY_STATUS_LABELS, event.status)
      ? MEMORY_STATUS_LABELS[event.status] : null;
    const el = $("mem-indicator");
    if (!entry) return false;
    const frameCount = Math.max(0, Number(event.frame_count ?? 0) || 0);
    const ramBytes = Math.max(0, Number(event.ram_bytes ?? 0) || 0);
    const reason = String(event.reason || "");
    memoryStatus = { status: String(event.status), frame_count: frameCount, ram_bytes: ramBytes, reason };
    if (!el) return true;
    if (el.dataset) el.dataset.status = memoryStatus.status;
    if (el.textContent !== entry[0]) el.textContent = entry[0];
    el.setAttribute("aria-label", `Visual memory ${entry[1]}`);
    el.setAttribute("aria-description", `${frameCount} frames, ${(ramBytes / 1048576).toFixed(1)} MiB.${reason ? " " + reason : ""}`);
    return true;
  }

  function handleEscape() {
    if (hotkeyConflict) return dismissHotkey();
    if (skillProposal) return decideSkill("dismiss");
    if (macro) return decideMacro("dismiss");
    if (skillReceipt) return dismissSkillReceipt();
    if (undo) return dismissUndo();
    return false;
  }

  function activeLearningSurface(blocked) {
    if (blocked || hotkeyConflict) return "none";
    if (skillProposal) return "proposal";
    if (macro) return "macro";
    if (skillReceipt) return "receipt";
    return "none";
  }

  function render(blockedByPriority = false) {
    const blocked = Boolean(blockedByPriority);
    lastBlocked = blocked;
    const active = activeLearningSurface(blocked), toast = $("skill-toast");
    if (active === "proposal" && skillProposal) {
      suspendReceiptTimer();
      if (toast?.dataset) {
        toast.dataset.variant = "proposal"; toast.dataset.provenance = skillProposal.provenance;
        toast.dataset.pending = String(skillPending); toast.dataset.error = String(skillError);
        toast.dataset.canBecomeKey = "false";
      }
      setHidden("skill-toast", false); setHidden("skill-toast-plate", false);
      setHidden("skill-toast-tray", false); setHidden("skill-toast-receipt", true);
      setDisabled("btn-skill-save", skillPending); setDisabled("btn-skill-dismiss", skillPending);
      setDisabled("btn-skill-undo", true);
    } else if (active === "receipt" && skillReceipt) {
      if (toast?.dataset) {
        toast.dataset.variant = "receipt"; toast.dataset.provenance = skillReceipt.provenance;
        toast.dataset.pending = String(skillPending); toast.dataset.error = "false";
        toast.dataset.canBecomeKey = "false";
      }
      setHidden("skill-toast", false); setHidden("skill-toast-plate", true);
      setHidden("skill-toast-tray", true); setHidden("skill-toast-receipt", false);
      setDisabled("btn-skill-save", true); setDisabled("btn-skill-dismiss", true);
      setDisabled("btn-skill-undo", skillPending);
      resumeReceiptTimer();
    } else {
      suspendReceiptTimer();
      setHidden("skill-toast", true);
      setDisabled("btn-skill-save", true); setDisabled("btn-skill-dismiss", true); setDisabled("btn-skill-undo", true);
    }
    setHidden("macro-toast", active !== "macro");
    setHidden("hotkey-banner", !hotkeyConflict || blocked);
    setHidden("undo-pill", !undo || blocked);
  }

  function preferredHeight(blockedByPriority = false) {
    if (blockedByPriority) return 0;
    let h = hotkeyConflict ? 82 : (skillProposal ? 100 : (macro ? 108 : (skillReceipt ? 40 : 0)));
    if (undo) h += 48;
    return h;
  }

  function reset() {
    clearUndoTimer(); clearReceiptTimer();
    macro = hotkeyConflict = undo = skillProposal = skillReceipt = null;
    skillPending = skillError = false; receiptRemainingMs = 0;
    render(true);
  }

  const bind = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
  bind("btn-skill-save", () => decideSkill("save"));
  bind("btn-skill-dismiss", () => decideSkill("dismiss"));
  bind("btn-skill-undo", () => decideSkill("undo"));
  bind("btn-macro-save", () => decideMacro("save"));
  bind("btn-macro-dismiss", () => decideMacro("dismiss"));
  bind("btn-hotkey-fallback", () => useFallbackHotkey());
  bind("btn-hotkey-setup", () => openSetupFromBanner());
  bind("btn-hotkey-dismiss", () => dismissHotkey());

  return {
    onSkillProposal, decideSkill, dismissSkillReceipt, setSkillPending, setSkillError,
    onMacroSuggestion, decideMacro, onHotkeyConflict, useFallbackHotkey, openSetupFromBanner,
    dismissHotkey, onUndoResult, dismissUndo, onMemoryStatus, handleEscape, render, preferredHeight, reset,
    hasVisible: (blocked = false) => preferredHeight(blocked) > 0,
    getState: () => ({ macro, hotkeyConflict, undo, skillProposal, skillReceipt, skillPending, skillError, receiptRemainingMs, memoryStatus }),
  };
}

const OpenDiveV34Surfaces = {
  UNDO_PILL_TTL_MS, SKILL_RECEIPT_TTL_MS, PROVENANCE_LABELS, MEMORY_STATUS_LABELS, V34_SURFACES_HTML, createV34SurfacesController,
};
globalThis.OpenDiveV34Surfaces = OpenDiveV34Surfaces;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveV34Surfaces;
