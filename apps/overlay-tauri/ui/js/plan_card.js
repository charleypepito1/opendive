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
  <section id="plan-card" class="hud-sheet" role="dialog" tabindex="-1" aria-labelledby="plan-risk plan-title" hidden>
    <header class="hud-row plan-head">
      <strong id="plan-risk"></strong>
      <h2 id="plan-title">Edit Plan</h2>
      <time id="plan-expiry"></time>
    </header>
    <div class="plan-rows" tabindex="0">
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
        <span class="plan-label">Pending Change</span>
        <div class="plan-val">
          <span id="plan-pending-change"></span>
          <div id="plan-edit-pending_change" class="plan-edit-wrap" hidden>
            <input id="plan-input-pending_change" class="plan-slot-input" aria-label="Edit Pending Change" spellcheck="false">
            <button type="button" id="plan-save-pending_change" class="plan-save-btn">Apply</button>
          </div>
        </div>
      </div>
      <div class="plan-row" data-slot="verified_evidence">
        <span class="plan-label">Verified Evidence</span>
        <div class="plan-val"><span id="plan-verified-evidence"></span></div>
      </div>
    </div>
    <div class="hud-row plan-actions">
      <button type="button" id="btn-plan-cancel">Cancel</button>
      <button type="button" id="btn-plan-approve">Approve</button>
    </div>
  </section>`;

function createPlanAndHoldController(stage, client, timers, onChange) {
  const $ = (id) => stage.querySelector("#" + id);
  const setText = (id, val) => { const el = $(id); if (el) el.textContent = val; };
  const setHidden = (id, flag) => { const el = $(id); if (el) el.hidden = Boolean(flag); };

  let hold = null;
  let plan = null;
  let expiryTimer = null;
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

  function onPlanCard(event) {
    const sameRevision = Boolean(plan && plan.task_id === event.task_id && plan.epoch === event.epoch);
    if (!sameRevision) dirtySlots.clear();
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
    setText("plan-scope", plan.scope);
    setText("plan-target", plan.target);
    setText("plan-pending-change", plan.pending_change);
    setText("plan-verified-evidence", plan.verified_evidence || "None recorded");

    for (const slot of PLAN_SLOTS) {
      const canEdit = editable.includes(slot);
      setHidden(`plan-edit-${slot}`, !canEdit);
      const inp = $(`plan-input-${slot}`);
      if (inp && (!sameRevision || !dirtySlots.has(slot))) {
        inp.value = plan[slot] || "";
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
      setText(slot === "pending_change" ? "plan-pending-change" : `plan-${slot}`, val);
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

  function approvePlan() {
    if (!plan || isPlanExpired()) {
      updateExpiryLabel();
      return false;
    }
    if (typeof client.sendConfirmDecision === "function" && client.sendConfirmDecision(plan.approval_id, "approve")) {
      clearPlan();
      onChange();
      return true;
    }
    return false;
  }

  function cancelPlan() {
    if (!plan) return false;
    if (typeof client.sendConfirmDecision === "function" && client.sendConfirmDecision(plan.approval_id, "cancel")) {
      clearPlan();
      onChange();
      return true;
    }
    return false;
  }

  function clearHold() { hold = null; }
  function clearPlan() { clearExpiryTimer(); plan = null; dirtySlots.clear(); }
  function reset() { clearHold(); clearPlan(); }

  function render(paused) {
    setHidden("hold-card", !hold || paused);
    setHidden("plan-card", !plan || paused || Boolean(hold));
  }

  function bindEvents() {
    const btnResume = $("btn-hold-resume");
    const btnHoldCancel = $("btn-hold-cancel");
    const btnApprove = $("btn-plan-approve");
    const btnPlanCancel = $("btn-plan-cancel");
    if (btnResume) btnResume.onclick = () => decideHold("resume");
    if (btnHoldCancel) btnHoldCancel.onclick = () => decideHold("cancel");
    if (btnApprove) btnApprove.onclick = () => approvePlan();
    if (btnPlanCancel) btnPlanCancel.onclick = () => cancelPlan();

    for (const slot of PLAN_SLOTS) {
      const inp = $(`plan-input-${slot}`);
      const saveBtn = $(`plan-save-${slot}`);
      if (saveBtn) saveBtn.onclick = () => submitRevision(slot);
      if (inp) {
        inp.onfocus = () => {
          const inv = globalThis.window?.__TAURI__?.core?.invoke ?? globalThis.window?.__TAURI_INTERNALS__?.invoke;
          if (typeof inv === "function") Promise.resolve(inv("set_hud_focus", { focused: true })).catch(() => {});
        };
        inp.oninput = () => { dirtySlots.add(slot); };
        inp.onkeydown = (ev) => {
          if (ev.key === "Enter") {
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
    getHold: () => hold,
    getPlan: () => plan,
  };
}

const OpenDivePlanCard = { PLAN_SLOTS, PLAN_AND_HOLD_HTML, createPlanAndHoldController };
globalThis.OpenDivePlanCard = OpenDivePlanCard;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDivePlanCard;
