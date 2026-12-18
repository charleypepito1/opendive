// OpenDive v3.4 Sprint 3 Bone Plate Surfaces Controller.
// Owns #macro-toast, #hotkey-banner, and #undo-pill with strict textContent safety.

const UNDO_PILL_TTL_MS = 2400;

const V34_SURFACES_HTML = `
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
  const setText = (id, value) => { const el = $(id); if (el) el.textContent = String(value); };
  const setHidden = (id, flag) => { const el = $(id); if (el) el.hidden = Boolean(flag); };

  let macro = null;
  let hotkeyConflict = null;
  let undo = null;
  let undoTimer = null;

  function callTauri(cmd, args) {
    const win = globalThis.window;
    const inv = win?.__TAURI__?.core?.invoke ?? win?.__TAURI_INTERNALS__?.invoke;
    if (typeof inv === "function") Promise.resolve(args === undefined ? inv(cmd) : inv(cmd, args)).catch(() => {});
  }

  function clearUndoTimer() {
    if (undoTimer != null && typeof timers?.clearTimeout === "function") timers.clearTimeout(undoTimer);
    undoTimer = null;
  }

  function onMacroSuggestion(event) {
    if (!event || typeof event !== "object") return;
    const steps = Math.max(1, Number(event.step_count ?? 1) || 1);
    const estMs = Math.max(0, Number(event.estimated_ms ?? 5) || 5);
    macro = {
      suggestion_id: String(event.suggestion_id || ""),
      trigger_phrase: String(event.trigger_phrase || ""),
      step_count: steps,
      app_or_domain: String(event.app_or_domain || ""),
      estimated_ms: estMs,
    };
    setText("macro-toast-trigger", `\u201c${macro.trigger_phrase}\u201d`);
    setText("macro-toast-meta", `${steps} step${steps === 1 ? "" : "s"} \u00b7 <${estMs} ms`);
  }

  function decideMacro(decision) {
    if (!macro) return false;
    const id = macro.suggestion_id;
    client?.sendMacroDecision?.(id, decision);
    macro = null;
    onChange();
    return true;
  }

  function onHotkeyConflict(event) {
    if (!event || typeof event !== "object") return;
    hotkeyConflict = {
      hotkey: String(event.hotkey || "Ctrl+Space"),
      fallback: String(event.fallback || "Win+Alt+Space"),
      error: String(event.error || ""),
    };
    setText("hotkey-current", hotkeyConflict.hotkey);
    setText("hotkey-fallback-key", hotkeyConflict.fallback);
  }

  function useFallbackHotkey() {
    if (!hotkeyConflict) return false;
    const fallback = hotkeyConflict.fallback;
    if (typeof client?.sendHotkeyFallback === "function") client.sendHotkeyFallback(fallback);
    else callTauri("open_setup_wizard");
    hotkeyConflict = null;
    onChange();
    return true;
  }

  function openSetupFromBanner() {
    callTauri("open_setup_wizard");
    hotkeyConflict = null;
    onChange();
    return true;
  }

  function dismissHotkey() {
    if (!hotkeyConflict) return false;
    hotkeyConflict = null;
    onChange();
    return true;
  }

  function onUndoResult(event) {
    if (!event || typeof event !== "object") return;
    clearUndoTimer();
    const ok = event.ok !== false;
    const remaining = Math.max(0, Number(event.remaining ?? 0) || 0);
    undo = {
      ok,
      description: String(event.description || (ok ? "Undid last action" : "Nothing to undo")),
      remaining,
    };
    const pill = $("undo-pill");
    if (pill && pill.dataset) pill.dataset.ok = String(ok);
    setText("undo-pill-badge", ok ? "UNDONE" : "UNDO");
    setText("undo-pill-desc", undo.description);
    setText("undo-pill-left", `${remaining} left`);
    if (typeof timers?.setTimeout === "function") {
      undoTimer = timers.setTimeout(() => {
        undo = null;
        undoTimer = null;
        onChange();
      }, UNDO_PILL_TTL_MS);
    }
  }

  function dismissUndo() {
    if (!undo) return false;
    clearUndoTimer();
    undo = null;
    onChange();
    return true;
  }

  function handleEscape() {
    if (macro) return decideMacro("dismiss");
    if (hotkeyConflict) return dismissHotkey();
    if (undo) return dismissUndo();
    return false;
  }

  function render(blockedByPriority = false) {
    const blocked = Boolean(blockedByPriority);
    setHidden("macro-toast", !macro || blocked);
    setHidden("hotkey-banner", !hotkeyConflict || blocked);
    setHidden("undo-pill", !undo || blocked);
  }

  function preferredHeight(blockedByPriority = false) {
    if (blockedByPriority) return 0;
    let h = 0;
    if (macro) h += 108;
    if (hotkeyConflict) h += 82;
    if (undo) h += 48;
    return h;
  }

  function reset() {
    clearUndoTimer();
    macro = null;
    hotkeyConflict = null;
    undo = null;
    render(true);
  }

  function bindEvents() {
    const btnSave = $("btn-macro-save");
    const btnDismiss = $("btn-macro-dismiss");
    const btnFallback = $("btn-hotkey-fallback");
    const btnSetup = $("btn-hotkey-setup");
    const btnHkDismiss = $("btn-hotkey-dismiss");
    if (btnSave) btnSave.onclick = () => decideMacro("save");
    if (btnDismiss) btnDismiss.onclick = () => decideMacro("dismiss");
    if (btnFallback) btnFallback.onclick = () => useFallbackHotkey();
    if (btnSetup) btnSetup.onclick = () => openSetupFromBanner();
    if (btnHkDismiss) btnHkDismiss.onclick = () => dismissHotkey();
  }

  bindEvents();
  return {
    onMacroSuggestion,
    decideMacro,
    onHotkeyConflict,
    useFallbackHotkey,
    openSetupFromBanner,
    dismissHotkey,
    onUndoResult,
    dismissUndo,
    handleEscape,
    render,
    preferredHeight,
    reset,
    hasVisible: (blocked = false) => preferredHeight(blocked) > 0,
    getState: () => ({ macro, hotkeyConflict, undo }),
  };
}

const OpenDiveV34Surfaces = {
  UNDO_PILL_TTL_MS,
  V34_SURFACES_HTML,
  createV34SurfacesController,
};
globalThis.OpenDiveV34Surfaces = OpenDiveV34Surfaces;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveV34Surfaces;
