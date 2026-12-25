// OpenDive Latched HOLD Banner & OBS/Blender-Style Edit-the-Plan HUD Card.
// Loaded before hud_pill.js in index.html; pure client-owned DOM with zero model-generated HTML.

const PLAN_SLOTS = ["scope", "target", "pending_change"];

const PLAN_AND_HOLD_HTML = `
  <section id="hold-card" class="hud-sheet" role="alertdialog" tabindex="-1" aria-labelledby="hold-badge hold-reason" hidden>
    <header class="hud-row hold-head">
      <strong id="hold-badge">HOLD</strong>
      <code id="hold-steps"></code>
      <code id="hold-epoch"></code>
    </header>
    <div class="hold-body">
      <p id="hold-reason"></p>
      <p id="hold-next-step"></p>
    </div>
    <div class="hud-row hold-actions">
      <button type="button" id="btn-hold-cancel">Cancel</button>
      <button type="button" id="btn-hold-resume">Resume</button>
    </div>
  </section>
  <section id="plan-card" class="hud-sheet" role="dialog" tabindex="-1" aria-labelledby="plan-risk plan-title" aria-describedby="plan-summary" hidden>
    <header class="hud-row plan-head">
      <strong id="plan-risk"></strong>
      <h2 id="plan-title">Approve this action?</h2>
      <time id="plan-expiry"></time>
    </header>
    <div id="plan-preview" class="plan-compact" tabindex="0">
      <div class="plan-field-meta">
        <span id="plan-field-label" class="plan-field-label"></span>
        <span id="plan-scope-chip"></span>
      </div>
      <p id="plan-summary"></p>
    </div>
    <div id="plan-details" class="plan-rows" tabindex="0" hidden>
      <div class="plan-row" data-slot="scope">
        <span class="plan-label">Scope</span>
        <div class="plan-val">
          <span id="plan-scope"></span>
          <div id="plan-edit-scope" class="plan-edit-wrap" hidden>
            <input id="plan-input-scope" class="plan-slot-input" aria-label="Edit Scope" spellcheck="false">
            <button type="button" id="plan-save-scope" class="plan-save-btn">Apply</button>
          </div>
        </div>
      </div>
      <div class="plan-row" data-slot="target">
        <span class="plan-label">Target</span>
        <div class="plan-val">
          <span id="plan-target"></span>
          <div id="plan-edit-target" class="plan-edit-wrap" hidden>
            <input id="plan-input-target" class="plan-slot-input" aria-label="Edit Target" spellcheck="false">
            <button type="button" id="plan-save-target" class="plan-save-btn">Apply</button>
          </div>
        </div>
      </div>
      <div class="plan-row" data-slot="pending_change">
        <span class="plan-label">Change</span>
        <div class="plan-val">
          <span id="plan-pending-change"></span>
          <div id="plan-edit-pending_change" class="plan-edit-wrap" hidden>
            <textarea id="plan-input-pending_change" rows="5" class="plan-slot-input" aria-label="Edit Pending Change" spellcheck="false"></textarea>
            <button type="button" id="plan-save-pending_change" class="plan-save-btn">Apply</button>
          </div>
        </div>
      </div>
      <div class="plan-row" data-slot="verified_evidence">
        <span class="plan-label">Evidence</span>
        <div class="plan-val"><span id="plan-verified-evidence"></span></div>
      </div>
    </div>
    <div class="hud-row plan-actions">
      <button type="button" id="btn-plan-details" aria-controls="plan-details" aria-expanded="false">Edit</button>
      <button type="button" id="btn-plan-cancel">Cancel <kbd>Esc</kbd></button>
      <button type="button" id="btn-plan-approve">Yes, do it</button>
    </div>
  </section>`;

function createPlanAndHoldController(stage, client, timers, onChange, setHudFocus) {
  const $ = (id) => stage.querySelector("#" + id);
  const setText = (id, val) => { const el = $(id); if (el) el.textContent = val; };
  const setHidden = (id, flag) => { const el = $(id); if (el) el.hidden = Boolean(flag); };

  let hold = null;
  let plan = null;
  let expiryTimer = null;
  let detailsOpen = false;
  const dirtySlots = new Set();

  function clearExpiryTimer() {
    if (expiryTimer != null && typeof timers?.clearTimeout === "function") timers.clearTimeout(expiryTimer);
    expiryTimer = null;
  }

  function isPlanExpired() {
    return Boolean(plan && plan.expires_at_ms != null && Date.now() >= Number(plan.expires_at_ms));
  }

  function updateExpiryLabel() {
    clearExpiryTimer();
    const approveBtn = $("btn-plan-approve");
    if (!plan || plan.expires_at_ms == null) {
      setText("plan-expiry", "");
      if (approveBtn) approveBtn.disabled = false;
      return;
    }
    const leftMs = Math.max(0, Number(plan.expires_at_ms) - Date.now());
    if (leftMs <= 0) {
      setText("plan-expiry", "Expired");
      if (approveBtn) approveBtn.disabled = true;
      return;
    }
    if (approveBtn) approveBtn.disabled = false;
    setText("plan-expiry", `${(Math.ceil(leftMs / 100) / 10).toFixed(1)}s`);
    // Display-only countdown: NEVER auto-approves or auto-resumes.
    if (typeof timers?.setTimeout === "function") {
      expiryTimer = timers.setTimeout(updateExpiryLabel, 250);
    }
  }

  function onHoldState(event) {
    if (!event?.held) {
      hold = null;
      return;
    }
    hold = {
      held: true,
      reason: String(event.reason || "Paused by user takeover"),
      task_id: String(event.task_id || ""),
      epoch: Number(event.epoch ?? 0),
      completed_steps: Number(event.completed_steps ?? 0),
      next_step: String(event.next_step || ""),
    };
    const n = hold.completed_steps;
    setText("hold-badge", "HOLD");
    setText("hold-steps", `${n} step${n === 1 ? "" : "s"} done`);
    setText("hold-epoch", `epoch ${hold.epoch}`);
    setText("hold-reason", hold.reason);
    setText("hold-next-step", hold.next_step ? `Next: ${hold.next_step}` : "");
    setHidden("hold-next-step", !hold.next_step);
  }

  function parsePlanDisplay(rawChange, target, scope, risk) {
    const cleaned = String(rawChange || target || "")
      .replace(/^Confirm irreversible action:\s*/i, "")
      .replace(/\s*\(submit=(?:true|false)\)\s*$/i, "")
      .trim();
    const scopeLow = String(scope || "").toLowerCase();
    const isMail = /(mail|gmail|outlook|spark|thunderbird|proton)/i.test(scopeLow);
    const colon = cleaned.match(/^(Send email|Send message|Write email|Delete|Submit|Publish|Complete payment|Approve action)\s*:\s*([\s\S]+)$/i);
    if (colon) {
      const actionTitle = colon[1][0].toUpperCase() + colon[1].slice(1);
      const body = colon[2].trim().replace(/^"(.*)"$/s, "$1");
      const sending = /^(send|write)/i.test(actionTitle);
      return { title: actionTitle, label: sending ? "SENDING" : "TARGET", body, isMessage: sending };
    }
    const legacyType = cleaned.match(/^(?:type\s*(?:&\s*send)?|send)\s+([\s\S]+)$/i);
    if (legacyType) {
      const actionTitle = isMail ? "Send email" : "Send message";
      const body = legacyType[1].trim().replace(/^"(.*)"$/s, "$1");
      return { title: actionTitle, label: "SENDING", body, isMessage: true };
    }
    const fallbackTitle = risk === "red" ? "Approve action" : "Confirm step";
    return { title: fallbackTitle, label: "ACTION", body: cleaned || "Proceed with this action?", isMessage: false };
  }

  function syncPlanSummary() {
    if (!plan) return;
    const parsed = parsePlanDisplay(plan.pending_change, plan.target, plan.scope, plan.risk);
    setText("plan-title", parsed.title);
    setText("plan-field-label", parsed.label);
    setText("plan-summary", parsed.body);
    const preview = $("plan-preview");
    if (preview?.dataset) preview.dataset.kind = parsed.isMessage ? "message" : "action";
    const scope = String(plan.scope || "").trim();
    const showScope = Boolean(scope && scope.toLowerCase() !== "desktop");
    setText("plan-scope-chip", showScope ? `in ${scope}` : "");
    setHidden("plan-scope-chip", !showScope);
  }

  function onPlanCard(event) {
    const sameRevision = Boolean(plan && plan.task_id === event.task_id && plan.epoch === event.epoch && plan.approval_id === event.approval_id);
    if (!sameRevision) {
      dirtySlots.clear();
      detailsOpen = false;
      for (const id of ["plan-preview", "plan-details"]) {
        const body = $(id);
        if (body) body.scrollTop = 0;
      }
    }
    const editable = Array.isArray(event.editable_slots) ? event.editable_slots : ["target", "pending_change"];
    const risk = String(event.risk || "red").toLowerCase();
    plan = {
      task_id: String(event.task_id || ""),
      epoch: Number(event.epoch ?? 0),
      approval_id: String(event.approval_id || ""),
      scope: String(event.scope || ""),
      target: String(event.target || ""),
      pending_change: String(event.pending_change || ""),
      verified_evidence: String(event.verified_evidence || ""),
      risk,
      expires_at_ms: event.expires_at_ms ?? null,
      editable_slots: editable,
    };
    const card = $("plan-card");
    if (card) card.dataset.risk = risk;
    setText("plan-risk", risk.toUpperCase());
    setText("plan-title", risk === "red" ? "Approve this action?" : "Confirm this step?");
    setText("plan-scope", plan.scope);
    setText("plan-target", plan.target);
    setText("plan-pending-change", plan.pending_change);
    setText("plan-verified-evidence", plan.verified_evidence || "None recorded");
    syncPlanSummary();

    for (const slot of PLAN_SLOTS) {
      const canEdit = editable.includes(slot);
      setHidden(`plan-edit-${slot}`, !canEdit);
      const inp = $(`plan-input-${slot}`);
      if (inp && (!sameRevision || !dirtySlots.has(slot))) {
        inp.value = plan[slot] || "";
        delete inp.dataset.dirty;
      }
    }
    updateExpiryLabel();
  }

  function submitRevision(slot) {
    if (!plan || !PLAN_SLOTS.includes(slot)) return false;
    const inp = $(`plan-input-${slot}`);
    if (!inp) return false;
    const val = String(inp.value ?? "").trim();
    if (!val || typeof client.sendRevisePlan !== "function") return false;
    if (client.sendRevisePlan(plan.task_id, plan.epoch, slot, val)) {
      plan[slot] = val;
      dirtySlots.delete(slot);
      inp.value = val;
      delete inp.dataset.dirty;
      setText(slot === "pending_change" ? "plan-pending-change" : `plan-${slot}`, val);
      syncPlanSummary();
      onChange();
      return true;
    }
    return false;
  }

  function decideHold(action) {
    if (!hold || typeof client.sendResumeHold !== "function") return false;
    if (client.sendResumeHold(hold.task_id, hold.epoch, action)) {
      hold = null;
      onChange();
      return true;
    }
    return false;
  }

  function decidePlan(decision) {
    if (!plan || (decision === "approve" && isPlanExpired())) {
      updateExpiryLabel();
      return false;
    }
    setHudFocus(false);
    if (client.sendConfirmDecision?.(plan.approval_id, decision)) {
      clearPlan();
      onChange();
      return true;
    }
    return false;
  }
  const approvePlan = () => decidePlan("approve");
  const cancelPlan = () => decidePlan("cancel");

  function clearHold() { hold = null; }
  function clearPlan() { clearExpiryTimer(); plan = null; detailsOpen = false; dirtySlots.clear(); }
  function reset() { clearHold(); clearPlan(); }

  function render(paused) {
    setHidden("hold-card", !hold || paused);
    setHidden("plan-card", !plan || paused || Boolean(hold));
    setHidden("plan-preview", detailsOpen);
    setHidden("plan-details", !detailsOpen);
    const btnDetails = $("btn-plan-details");
    if (btnDetails) {
      btnDetails.textContent = detailsOpen ? "Back" : plan?.editable_slots.length ? "Edit" : "Details";
      btnDetails.setAttribute("aria-expanded", String(detailsOpen));
    }
  }

  function bindEvents() {
    const btnResume = $("btn-hold-resume");
    const btnHoldCancel = $("btn-hold-cancel");
    const btnApprove = $("btn-plan-approve");
    const btnPlanCancel = $("btn-plan-cancel");
    const btnDetails = $("btn-plan-details");
    if (btnResume) btnResume.onclick = () => decideHold("resume");
    if (btnHoldCancel) btnHoldCancel.onclick = () => decideHold("cancel");
    if (btnApprove) btnApprove.onclick = () => approvePlan();
    if (btnPlanCancel) btnPlanCancel.onclick = () => cancelPlan();
    if (btnDetails) btnDetails.onclick = () => { detailsOpen = !detailsOpen; onChange(); };

    for (const slot of PLAN_SLOTS) {
      const inp = $(`plan-input-${slot}`);
      const saveBtn = $(`plan-save-${slot}`);
      if (saveBtn) saveBtn.onclick = () => submitRevision(slot);
      if (inp) {
        inp.onfocus = () => setHudFocus(true);
        inp.oninput = () => {
          const dirty = inp.value !== plan?.[slot];
          if (dirty) dirtySlots.add(slot);
          else dirtySlots.delete(slot);
          inp.dataset.dirty = String(dirty);
        };
        inp.onkeydown = (ev) => {
          if (ev.key === "Enter" && !ev.isComposing && !(ev.shiftKey && slot === "pending_change")) {
            ev.preventDefault();
            ev.stopPropagation?.();
            submitRevision(slot);
          }
        };
      }
    }
  }

  bindEvents();
  return {
    onHoldState, onPlanCard, submitRevision, decideHold, approvePlan, cancelPlan,
    clearHold, clearPlan, reset, render,
    isHeld: () => Boolean(hold),
    hasPlan: () => Boolean(plan),
    isPlanExpanded: () => detailsOpen,
    getHold: () => hold,
    getPlan: () => plan,
  };
}

const OpenDivePlanCard = { PLAN_SLOTS, PLAN_AND_HOLD_HTML, createPlanAndHoldController };
globalThis.OpenDivePlanCard = OpenDivePlanCard;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDivePlanCard;
