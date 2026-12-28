// Shared by the Tauri window and the offline player. Only the host owns a socket.
function createHud(stage, client, timers = window) {
  const states = {
    IDLE: "", ARMED: "Listening", ROUTING: "Thinking", EXECUTING: "On it",
    AWAITING_CONFIRM: "Listening - Yes or Cancel", HELD: "On hold", DICTATING: "Dictating",
  };
  const sources = { ax: "Accessibility", dom: "DOM", vision: "Vision", general: "General" };
  const reduced = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : { matches: true };
  const $ = id => stage.querySelector("#" + id);
  const { OpenDivePlanCard: planMod, OpenDiveA2uiCards: a2uiMod, OpenDiveV34Surfaces: v34Mod } = globalThis;
  const ua = typeof navigator === "undefined" ? "" : navigator.platform || navigator.userAgent || "";
  const isMac = /mac/i.test(ua), isWin = /win/i.test(ua);
  const modKey = isMac ? "⌘D" : "Click";
  let globalHotkeyHint = isMac ? "⌥Space" : (isWin ? "Win+Alt+Space" : "Ctrl+Space");
  if (!isMac && stage.dataset) stage.dataset.dock = "bottom";

  // Static markup only. All daemon content is inserted as text.
  stage.innerHTML = `
    <button id="btn-command" aria-label="Type a command" aria-keyshortcuts="Meta+D Control+D"><span><kbd id="hotkey-hint">${globalHotkeyHint}</kbd><kbd>${modKey}</kbd></span></button>
    <div id="hud-pill" class="hud-strip" role="status" hidden>
      <canvas id="companion-orb" aria-hidden="true" hidden></canvas>
      <canvas id="voice-trace" aria-hidden="true"></canvas><canvas id="work-trace" aria-hidden="true"></canvas>
      <div class="hud-copy"><b id="state-label"></b><span id="transcript-text"></span></div>
      <code id="step-count"></code><time id="listen-elapsed" aria-hidden="true" hidden></time>
      <button id="btn-abort" aria-label="Stop" title="Stop"><kbd>Esc×2</kbd></button>
    </div>
    <div id="result" class="hud-strip" role="status" hidden><div id="result-heard" hidden></div><div class="result-top"><b id="result-message"></b><time id="result-meta"></time><button type="button" id="result-close" aria-label="Dismiss" hidden>×</button></div><div id="result-fix" hidden></div></div>
    <div id="context-strip" class="hud-strip" hidden><span id="context-text"></span></div>
    <form id="command-bar" class="hud-sheet" autocomplete="off" hidden>
      <div class="hud-row cmd-main">
        <button type="button" id="btn-mode" title="Click to switch trust mode (Dry-run / Background / Guide)">BG</button>
        <kbd>${modKey}</kbd><input id="command-input" aria-label="Command" placeholder="Type a command or speak" spellcheck="false">
        <button type="submit">Run <kbd>↵</kbd></button>
        <button type="button" id="command-close" aria-label="Close command bar"><kbd>Esc</kbd></button>
      </div>
      <div id="runtime-strip" class="hud-row runtime-strip">
        <button type="button" id="btn-mic-privacy" class="rt-pill" data-active="false" title="Toggle microphone privacy mode">Mic: Trigger</button>
        <button type="button" id="btn-live-mode" class="rt-pill" data-active="false" title="Toggle realtime Gemini Live mode">Live: Off</button>
        <button type="button" id="btn-talkback" class="rt-pill" data-active="false" title="Toggle local Kokoro voice talk-back">Voice: Off</button>
        <span id="mem-indicator" role="status" aria-live="polite" aria-atomic="true" aria-label="Visual memory unavailable" data-status="unknown">MEM -</span>
        <span id="bridge-dot" class="bridge-dot" data-connected="false" title="Chrome Bridge: Offline">Bridge</span>
      </div>
    </form>
    <section id="confirm-card" class="hud-sheet" role="alertdialog" tabindex="-1" aria-labelledby="confirm-risk confirm-title" aria-describedby="confirm-summary confirm-details" hidden>
      <header class="hud-row confirm-head"><strong id="confirm-risk"></strong><h2 id="confirm-title"></h2><time id="countdown-label"></time></header>
      <div class="confirm-copy" tabindex="0"><p id="confirm-summary"></p><pre id="confirm-details"></pre></div>
      <div class="hud-row confirm-actions">
        <button type="button" id="btn-veto">Veto <kbd>Esc</kbd></button>
        <button type="button" id="btn-cancel">Cancel <kbd>Esc</kbd></button>
        <button type="button" id="btn-approve">Yes, do it</button>
      </div>
      <div id="countdown-track"><div id="countdown-fill"></div></div>
    </section>
    <article id="qa-card" class="hud-sheet" hidden>
      <header class="hud-row">
        <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><circle cx="12" cy="12" r="9.5"/><path d="m8 12 2.7 2.7L16 9"/></svg>
        <b id="qa-source"></b><span id="qa-tts">Speaking</span><button id="qa-close">Dismiss <kbd>Esc</kbd></button>
      </header>
      <div class="qa-body" tabindex="0"><p id="qa-query"></p><p id="qa-answer" role="status"></p><div id="qa-citations"></div></div>
    </article>
    <section id="blindfold" class="hud-sheet" role="status" hidden>
      <div class="hud-row"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3"/></svg><b id="blindfold-app"></b></div>
      <p id="blindfold-message"></p>
    </section>${planMod ? planMod.PLAN_AND_HOLD_HTML : ""}${v34Mod ? v34Mod.V34_SURFACES_HTML : ""}`;
  const input = $("command-input"), transcript = $("transcript-text");
  const voice = $("voice-trace"), work = $("work-trace");
  const visual = typeof createHudOrb === "function" ? createHudOrb(stage, timers, reduced) : null;
  let state, pending, step, highlight, resultTimer, countdownTimer, stepTimer, phaseLabel, statusDetail;
  let command, answer, paused, feedback, feedbackError, finished, lastEsc, text, partial;
  let execMode = "background", scopedApp = null, allowDrive = false;
  let rt = { mic_privacy_mode: "mic_only_on_trigger", mic_hardware_open: false, live_mode_enabled: false, talkback_enabled: false, active_brain: "", browser_bridge_connected: false, global_hotkey: "" };
  const modeLabels = { dry_run: "DRY-RUN", background: "BG", drive: "DRIVE", guide: "GUIDE" };
  let focused = document.hasFocus(), lastEscHook = false, clickthroughTimer = null, lastWinW = 0, lastWinH = 0;
  const planCtrl = planMod?.createPlanAndHoldController(stage, client, timers, render, setHudFocus);
  const surfaceCtrl = a2uiMod ? a2uiMod.createSurfaceCardController(stage, () => render()) : null;
  const v34Ctrl = v34Mod ? v34Mod.createV34SurfacesController(stage, client, timers, () => render()) : null;
  const prefs = typeof createHudPrefs === "function" ? createHudPrefs(stage, timers, callTauri) : null;
  async function callTauri(cmd, args) {
    try { return await (window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke)?.(cmd, args); }
    catch { return null; }
  }
  function setHudFocus(value) {
    if (!value) focused = false;
    callTauri("set_hud_focus", { focused: value });
  }
  function syncWindowSize(width, height) {
    if (prefs) ({ width, height } = prefs.size(width, height));
    if (width === lastWinW && height === lastWinH) return;
    lastWinW = width; lastWinH = height;
    callTauri("resize_hud_pill", { width, height });
  }
  let sheet, sheetWidth, resizeFrame;
  function scheduleMeasure() {
    if (!sheet || resizeFrame != null) return;
    resizeFrame = requestAnimationFrame(() => {
      resizeFrame = null;
      if (!sheet || sheet.hidden) return;
      // Measure at the destination width before the old window can squeeze the body.
      stage.style.width = `min(${sheetWidth}px, 620px / var(--hud-scale, 1))`;
      stage.style.maxHeight = "min(428px, 440px / var(--hud-scale, 1))";
      const context = $("context-strip");
      const height = sheet.scrollHeight + 20 + (context.hidden ? 0 : context.offsetHeight + parseFloat(getComputedStyle(context).marginTop));
      stage.style.width = stage.style.maxHeight = "";
      syncWindowSize(sheetWidth, Math.max(148, Math.min(428, height)));
    });
  }
  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(scheduleMeasure);
    stage.querySelectorAll("#context-strip, #plan-card, #confirm-card, #qa-card, .plan-compact > *, .plan-row, .confirm-copy > *, .qa-body > *")
      .forEach(el => observer.observe(el));
  }

  function render() {
    stage.dataset.state = state;
    const hasHold = Boolean(planCtrl?.isHeld()), hasPlan = Boolean(planCtrl?.hasPlan()), hasSurface = Boolean(surfaceCtrl?.hasCard());
    const surfaceBlocked = paused || hasHold || hasPlan || Boolean(pending) || command;
    const busy = state !== "IDLE" && !finished;
    const active = busy && !surfaceBlocked && !hasSurface && !feedback && !answer;
    const v34Blocked = surfaceBlocked || Boolean(answer) || hasSurface || active;
    const v34H = v34Ctrl?.preferredHeight(v34Blocked) || 0;
    const listening = state === "ARMED" || state === "DICTATING";
    const working = state === "ROUTING" || state === "EXECUTING";
    const theme = prefs?.getTheme() || "orb";
    const isIdle = !(busy || surfaceBlocked || hasSurface || answer || feedback || v34H);
    $("btn-command").hidden = !isIdle;
    $("blindfold").hidden = !paused;
    $("confirm-card").hidden = !pending || hasHold || hasPlan;
    $("command-bar").hidden = !command || hasHold || hasPlan;
    $("qa-card").hidden = !answer || command || !!pending || hasHold || hasPlan || hasSurface;
    $("result").hidden = !feedback || paused || !!pending || hasHold || hasPlan || hasSurface || answer || command;
    planCtrl?.render(paused);
    surfaceCtrl?.render(surfaceBlocked); v34Ctrl?.render(v34Blocked);
    const context = pending ? text : "";
    $("context-strip").hidden = !context || hasHold || hasPlan || hasSurface;
    $("context-text").textContent = context;
    $("hud-pill").hidden = !active;
    stage.dataset.activity = listening ? "listen" : working ? "work" : "wait";
    $("state-label").textContent = (working && phaseLabel) || states[state];
    voice.hidden = !listening;
    work.hidden = !working;
    const progress = working && (step || highlight);
    $("step-count").hidden = !progress;
    const total = progress?.total_steps ? "/" + progress.total_steps : "";
    $("step-count").textContent = progress ? `Step ${progress.step_index ?? 1}${total}` : "";
    visual?.update({ active, listening, working, theme, phaseLabel, prefs: rt.overlay_prefs, step: progress });
    $("btn-mode").textContent = (modeLabels[execMode] || "BG") + (scopedApp ? ` · ${scopedApp}` : "");
    stage.dataset.mode = execMode;
    const micBtn = $("btn-mic-privacy"), liveBtn = $("btn-live-mode"), tbBtn = $("btn-talkback"), bridgeDot = $("bridge-dot");
    if (micBtn) { const on = rt.mic_privacy_mode === "standby_gated"; micBtn.textContent = on ? "Mic: Always-On" : "Mic: Trigger"; micBtn.dataset.active = String(on); }
    if (liveBtn) { liveBtn.textContent = rt.live_mode_enabled ? "Live: On" : "Live: Off"; liveBtn.dataset.active = String(Boolean(rt.live_mode_enabled)); }
    if (tbBtn) { tbBtn.textContent = rt.talkback_enabled ? "Voice: On" : "Voice: Off"; tbBtn.dataset.active = String(Boolean(rt.talkback_enabled)); }
    if (bridgeDot) { bridgeDot.dataset.connected = String(Boolean(rt.browser_bridge_connected)); bridgeDot.textContent = rt.browser_bridge_connected ? "Bridge: On" : "Bridge"; bridgeDot.title = rt.browser_bridge_connected ? "Chrome Bridge: Connected" : "Chrome Bridge: Offline"; }
    transcript.classList.toggle("partial", partial && listening);
    const detail = working && (statusDetail || highlight?.label);
    transcript.textContent = detail || text || (listening ? statusDetail : "");
    $("state-label").hidden = Boolean(detail || (listening && transcript.textContent));
    transcript.title = transcript.textContent;
    const streaming = partial && listening;
    transcript.scrollLeft = streaming ? transcript.scrollWidth : 0;
    transcript.classList.toggle("scrolled", streaming && transcript.scrollLeft > 0);
    sheet = !paused && !hasHold && (hasPlan ? $("plan-card") : pending ? $("confirm-card") :
      !$("qa-card").hidden && $("qa-card").dataset.kind === "question" && $("qa-card"));
    sheetWidth = hasPlan ? (planCtrl.isPlanExpanded() ? 480 : 420) : 540;
    const idleDot = theme === "orb" && (prefs?.isDot() || prefs?.isFollow());
    const barW = prefs?.isCompact() ? 360 : listening ? 510 : theme === "orb" ? 384 : 430;
    const barH = theme === "orb" ? (listening ? 126 : 90) : (listening ? 60 : 56);
    if (isIdle) syncWindowSize(idleDot ? 36 : 160, idleDot ? 36 : 32);
    else if (command) syncWindowSize(524, 90);
    else if (sheet && "scrollHeight" in sheet) scheduleMeasure();
    // Hosts without a layout engine use the original plan size hints.
    else if (hasPlan && sheet) syncWindowSize(sheetWidth, planCtrl.isPlanExpanded() ? 316 : 152);
    else if (paused || hasHold || hasSurface || answer) syncWindowSize(540, paused ? 240 : hasHold ? 220 : hasSurface ? 360 : 320);
    else if (active) syncWindowSize(barW, barH);
    else if (v34H || feedbackError) syncWindowSize(540, v34H + (feedback ? feedbackError ? 132 : 52 : 0));
    else syncWindowSize(prefs?.isCompact() ? 360 : 524, 52);
    const needEsc = Boolean((isMac && command) || answer || pending || hasPlan || hasSurface || state === "ARMED" || state === "EXECUTING" || state === "ROUTING");
    if (needEsc !== lastEscHook) { lastEscHook = needEsc; callTauri("set_escape_dismiss", { active: needEsc }); }
    if (state !== "EXECUTING") clearTopClickthrough();
  }

  function clearTopClickthrough() {
    if (clickthroughTimer != null) { timers.clearTimeout(clickthroughTimer); clickthroughTimer = null; }
    callTauri("set_hud_clickthrough", { enabled: false });
  }
  function pulseTopClickthrough(event) {
    if (state !== "EXECUTING" || Number(event?.bounds?.y ?? 9999) >= 220 || !["click", "double_click", "right_click", "direct_hit", "ring", "box", "drag", "type", "focus"].includes(String(event?.style || "").toLowerCase())) return;
    if (clickthroughTimer != null) timers.clearTimeout(clickthroughTimer);
    callTauri("set_hud_focus", { focused: false }); callTauri("set_hud_clickthrough", { enabled: true });
    clickthroughTimer = timers.setTimeout(() => { clickthroughTimer = null; callTauri("set_hud_clickthrough", { enabled: false }); }, 1800);
  }
  function clearConfirm() { timers.clearTimeout(countdownTimer); pending = null; }
  function confirm(event) {
    pending = event;
    const red = event.risk === "red";
    $("confirm-card").dataset.risk = event.risk;
    $("confirm-risk").textContent = event.risk.toUpperCase();
    $("confirm-title").textContent = /^Confirm (red|yellow) action$/i.test(event.title)
      ? (red ? "Approve this action?" : "Running shortly") : event.title;
    $("confirm-summary").textContent = event.summary;
    $("confirm-details").textContent = event.details || "";
    $("confirm-details").hidden = !event.details;
    $("btn-approve").hidden = $("btn-cancel").hidden = !red;
    $("btn-veto").hidden = $("countdown-track").hidden = $("countdown-label").hidden = red;
    stage.querySelector(".confirm-copy").scrollTop = 0;
    if (red) return;
    const duration = event.countdown_ms ?? 2000, end = performance.now() + duration;
    function tick() {
      const left = Math.max(0, end - performance.now());
      $("countdown-label").textContent = "Runs in " + (Math.ceil(left / 100) / 10).toFixed(1) + "s";
      $("countdown-fill").style.transform = `scaleX(${duration ? left / duration : 0})`;
      // The daemon owns execution. Expiry never sends an approval.
      if (left > 0) countdownTimer = timers.setTimeout(tick, reduced.matches ? 100 : 32);
    }
    tick();
  }
  function decide(decision) {
    if (!pending || paused) return;
    setHudFocus(false);
    if (client.sendConfirmDecision(pending.action_id, decision)) { clearConfirm(); render(); }
  }

  function citation(value, index) {
    const row = document.createElement("button");
    row.innerHTML = `<span></span><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" aria-hidden="true"><path d="M5.5 5.5h8v9h-8zM3 11H1.5v-9h8V4"/></svg>`;
    row.firstChild.textContent = String(index + 1).padStart(2, "0");
    const label = document.createTextNode(value); row.insertBefore(label, row.lastChild); row.title = "Copy citation";
    let restore;
    row.onclick = async () => {
      try {
        await navigator.clipboard.writeText(value);
        label.data = "Copied"; clearTimeout(restore); restore = setTimeout(() => { label.data = value; }, 1100);
      } catch {
        const range = document.createRange(); range.selectNodeContents(label);
        const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
      }
    };
    return row;
  }
  function questionOption(value, index) {
    const btn = document.createElement("button"), num = document.createElement("span");
    btn.type = "button"; btn.className = "qa-option-btn";
    num.className = "qa-option-num"; num.textContent = `[${String(index + 1).padStart(2, "0")}]`;
    btn.appendChild(num); btn.appendChild(document.createTextNode(value));
    btn.onclick = () => {
      client.sendTypedCommand(value, "hud_pill");
      clearProgress(); answer = partial = finished = false; phaseLabel = "Thinking"; state = "ROUTING"; text = value;
      render();
    };
    return btn;
  }
  function blindfold(active, app, message) {
    if (active) {
      if (!paused) reset();
      $("blindfold-app").textContent = "Paused for " + (app || "this app");
      $("blindfold-message").textContent = message || "Screen reading and control will resume when you switch apps.";
    }
    paused = active;
  }
  function clearProgress() { step = highlight = null; phaseLabel = statusDetail = ""; timers.clearTimeout(stepTimer); }
  function reset() {
    clearConfirm(); clearProgress(); planCtrl?.reset(); surfaceCtrl?.reset(); v34Ctrl?.reset(); timers.clearTimeout(resultTimer);
    state = "IDLE"; command = answer = feedback = feedbackError = paused = partial = finished = false;
    lastEsc = -Infinity; text = input.value = "";
    render();
  }

  function dispatchEvent(event) {
    if (event.type === "visual_memory_status") { v34Ctrl?.onMemoryStatus?.(event); return; }
    if (paused && !["state_changed", "blindfold_status", "runtime_settings"].includes(event.type)) return;
    switch (event.type) {
      case "blindfold_status": blindfold(event.active, event.app_name, event.message); break;
      case "state_changed": {
        if (event.blindfold_active && !paused) blindfold(true, event.blindfold_reason);
        if (event.blindfold_active === false) paused = false;
        const wasWorking = state === "ROUTING" || state === "EXECUTING";
        state = event.state; finished = false; lastEsc = -Infinity;
        if (state !== "AWAITING_CONFIRM") clearConfirm();
        if (state !== "HELD") planCtrl?.clearHold();
        if (state !== "AWAITING_CONFIRM" && state !== "HELD") planCtrl?.clearPlan();
        if (!wasWorking || (state !== "ROUTING" && state !== "EXECUTING")) clearProgress();
        if (state !== "IDLE") { answer = feedback = false; surfaceCtrl?.dismiss(true); }
        if (state === "ROUTING" || state === "EXECUTING") command = false;
        if (state === "IDLE" || state === "ARMED") {
          partial = false; phaseLabel = "";
          if (state === "IDLE" || event.trigger_source !== "typed") text = "";
        }
        break;
      }
      case "hold_state":
        planCtrl?.onHoldState(event);
        if (event.held) { clearConfirm(); command = answer = feedback = finished = false; state = "HELD"; }
        else if (state === "HELD") state = "IDLE";
        break;
      case "confirm_request":
      case "plan_card": {
        const isPlan = event.type === "plan_card";
        clearConfirm(); command = answer = feedback = false;
        if (isPlan) planCtrl?.onPlanCard(event);
        else confirm(event);
        render();
        if (focused) $(isPlan ? "plan-card" : "confirm-card")?.focus({ preventScroll: true });
        return;
      }
      case "status_update":
        phaseLabel = event.phase ? event.phase[0].toUpperCase() + event.phase.slice(1) : "";
        statusDetail = event.detail || "";
        if (event.step_index) step = event;
        break;
      case "audio_level": visual?.audio(event); return;
      case "transcript_update": text = event.text; partial = !event.is_final; break;
      case "overlay_highlight":
        highlight = event; timers.clearTimeout(stepTimer);
        pulseTopClickthrough(event);
        if (event.ttl_ms !== 0) stepTimer = timers.setTimeout(() => { highlight = null; render(); }, event.ttl_ms ?? 3000);
        break;
      case "overlay_clear":
        if (event.target_id == null || event.target_id === highlight?.target_id) highlight = null;
        clearTopClickthrough();
        break;
      case "qa_answer": {
        const isQuestion = typeof event.query === "string" && event.query.startsWith("Question");
        answer = finished = true;
        $("qa-card").setAttribute("aria-label", event.query);
        $("qa-card").dataset.kind = isQuestion ? "question" : "answer";
        $("qa-card").dataset.brief = String(!isQuestion && event.answer.length <= 16);
        if ($("qa-query")) $("qa-query").textContent = isQuestion ? "" : event.query;
        $("qa-source").textContent = isQuestion ? "QUESTION" : (sources[event.source] || "Answer");
        $("qa-tts").hidden = !event.speaking_tts;
        $("qa-answer").textContent = event.answer;
        if (isQuestion) {
          const hint = document.createElement("div");
          hint.className = "qa-question-hint";
          hint.textContent = `Speak (${globalHotkeyHint}) or click an option · Esc to dismiss`;
          $("qa-citations").replaceChildren(...(event.citations || []).map(questionOption), hint);
        } else {
          $("qa-citations").replaceChildren(...(event.citations || []).map(citation));
        }
        stage.querySelector(".qa-body").scrollTop = 0;
        break;
      }
      case "mode_changed": execMode = event.mode || "background"; scopedApp = event.scoped_app || null; allowDrive = Boolean(event.allow_drive_mode); break;
      case "surface_card": command = feedback = false; surfaceCtrl?.onSurfaceCard(event); break;
      case "runtime_settings":
        rt = { ...rt, ...event }; prefs?.apply(event.overlay_prefs);
        if (rt.global_hotkey) { globalHotkeyHint = rt.global_hotkey; if ($("hotkey-hint")) $("hotkey-hint").textContent = globalHotkeyHint; }
        break;
      case "macro_suggestion": v34Ctrl?.onMacroSuggestion(event); break;
      case "skill_proposal": v34Ctrl?.onSkillProposal(event); break;
      case "undo_result": v34Ctrl?.onUndoResult(event); break; case "hotkey_conflict": v34Ctrl?.onHotkeyConflict(event); break;
      case "mini_app": callTauri("open_mini_app", { appId: event.app_id, title: event.title, html: event.html, width: event.width ?? 380, height: event.height ?? 440 }); return;
      case "tier0_flash":
      case "action_result": {
        if (event.type === "action_result" && event.status === "cancelled" && (state === "ARMED" || state === "ROUTING" || state === "EXECUTING")) return;
        if (pending && event.action_id === pending.action_id) clearConfirm();
        if (planCtrl?.getPlan()?.approval_id === event.action_id) planCtrl.clearPlan();
        if (event.type === "action_result") finished = true;
        command = false; feedback = true;
        const msg = event.action_summary || event.message || event.command || event.status;
        const isErr = event.type === "action_result" && (event.status === "error" || event.status === "rejected");
        feedbackError = isErr; $("result").classList.toggle("result-error", isErr);
        if ($("result-heard")) { $("result-heard").textContent = text ? `Heard: "${text}"` : ""; $("result-heard").hidden = !(isErr && text); }
        $("result-message").textContent = msg;
        const ms = Number(event.latency_ms || 0), dur = ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(1)} ms`;
        const calls = typeof event.model_calls === "number" ? event.model_calls : null;
        $("result-meta").textContent = calls === 0 ? `${dur} · Local` : calls != null ? `${dur} · ${calls} ${calls === 1 ? "call" : "calls"}` : `${ms.toFixed(1)} ms`;
        if ($("result-close")) $("result-close").hidden = !isErr;
        const fixHint = isErr && a2uiMod?.suggestErrorFix ? a2uiMod.suggestErrorFix(msg) : "";
        if ($("result-fix")) { $("result-fix").textContent = fixHint ? `How to fix: ${fixHint}` : ""; $("result-fix").hidden = !fixHint; }
        timers.clearTimeout(resultTimer);
        resultTimer = timers.setTimeout(() => { feedback = feedbackError = false; render(); }, isErr ? 10000 : (event.type === "tier0_flash" ? 2600 : 4500));
        break;
      }
      default: return;
    }
    render();
  }
  if ($("result-close")) $("result-close").onclick = () => { timers.clearTimeout(resultTimer); feedback = feedbackError = false; render(); };
  function setCommand(open, { clear = false } = {}) {
    if (pending || paused || planCtrl?.isHeld() || planCtrl?.hasPlan()) return;
    command = open;
    if (!open && clear) input.value = "";
    callTauri("set_hud_focus", { focused: Boolean(open) });
    render();
    if (open) input.focus();
  }
  function dismiss() {
    const wasQ = answer && $("qa-card").dataset.kind === "question";
    answer = feedback = false;
    if (wasQ && typeof client.sendAbortRequest === "function") client.sendAbortRequest("hotkey");
    render();
  }
  function handleEscape() {
    if (command) { setCommand(false, { clear: true }); if (state === "ARMED") client.sendAbortRequest("hotkey"); }
    else if (planCtrl?.hasPlan()) planCtrl.cancelPlan();
    else if (surfaceCtrl?.hasCard()) surfaceCtrl.dismiss();
    else if (pending) decide(pending.risk === "red" ? "cancel" : "veto");
    else if (answer) dismiss();
    else if ($("hud-pill").hidden && v34Ctrl?.handleEscape()) return;
    else if (state === "ARMED") client.sendAbortRequest("hotkey");
    else if (state !== "IDLE" && !finished) {
      const now = performance.now();
      if (now - lastEsc <= 650) { lastEsc = -Infinity; client.sendAbortRequest("double_esc"); }
      else lastEsc = now;
    }
  }
  function resignKey() { focused = false; lastEsc = -Infinity; if (command && !isMac) setCommand(false); }
  $("btn-command").onclick = () => setCommand(true);
  $("btn-mode").onclick = () => {
    const order = allowDrive ? ["dry_run", "background", "guide", "drive"] : ["dry_run", "background", "guide"];
    if (typeof client.sendSetMode === "function") client.sendSetMode(order[(order.indexOf(execMode) + 1) % order.length], scopedApp);
  };
  if ($("btn-mic-privacy")) $("btn-mic-privacy").onclick = () => { const next = rt.mic_privacy_mode === "standby_gated" ? "mic_only_on_trigger" : "standby_gated"; if (client.sendUpdateRuntimeSettings?.({ mic_privacy_mode: next })) { rt.mic_privacy_mode = next; render(); } };
  if ($("btn-live-mode")) $("btn-live-mode").onclick = () => { const next = !rt.live_mode_enabled; if (client.sendUpdateRuntimeSettings?.({ live_mode_enabled: next })) { rt.live_mode_enabled = next; render(); } };
  if ($("btn-talkback")) $("btn-talkback").onclick = () => { const next = !rt.talkback_enabled; if (client.sendUpdateRuntimeSettings?.({ talkback_enabled: next })) { rt.talkback_enabled = next; render(); } };
  $("command-close").onclick = () => { setCommand(false, { clear: true }); if (state === "ARMED") client.sendAbortRequest("user_click"); };
  $("btn-abort").onclick = () => client.sendAbortRequest("user_click");
  $("btn-approve").onclick = () => decide("approve"); $("btn-veto").onclick = () => decide("veto");
  $("btn-cancel").onclick = () => decide("cancel"); $("qa-close").onclick = dismiss;
  $("command-bar").onsubmit = event => {
    event.preventDefault();
    const value = input.value.trim(); if (!value) return;
    if (client.sendTypedCommand(value, "hud_pill")) {
      clearProgress(); text = value; partial = answer = feedback = finished = false;
      phaseLabel = "Thinking"; state = "ROUTING"; setCommand(false, { clear: true });
    }
    else { setCommand(false); feedback = true; $("result-message").textContent = "Daemon not connected - open Tray → Setup & Doctor"; $("result-meta").textContent = "offline"; render(); timers.clearTimeout(resultTimer); resultTimer = timers.setTimeout(() => { feedback = false; render(); }, 3500); }
  };
  function focus() { focused = true; }
  window.addEventListener("focus", focus); window.addEventListener("blur", resignKey);
  window.addEventListener("keydown", event => {
    if (event.isComposing || event.repeat || event.defaultPrevented) return;
    const d = event.code === "KeyD" || event.key.toLowerCase() === "d";
    if (isMac && d && event.ctrlKey && !event.metaKey && !!event.shiftKey !== !!event.altKey) {
      event.preventDefault();
      if (command) setCommand(false);
      callTauri("trigger_circle_ask");
    } else if ((focused || state === "ARMED") && d && (event.metaKey || event.ctrlKey) && !event.shiftKey && !event.altKey) { event.preventDefault(); setCommand(!command); }
    else if (event.key === "Escape") { event.preventDefault(); handleEscape(); }
  });
  reset();
  if (!isMac) callTauri("show_hud_pill");
  return { client, dispatchEvent, reset, focus, resignKey, setCommand, handleEscape, getState: () => ({
    daemonState: state, activeConfirm: pending, commandOpen: command, isHudFocused: focused,
    executionMode: execMode, scopedApp,
    holdState: planCtrl?.getHold() ?? null, activePlan: planCtrl?.getPlan() ?? null,
    activeSurface: surfaceCtrl?.getCard() ?? null, v34Surfaces: v34Ctrl?.getState() ?? null, runtimeSettings: { ...rt },
  }) };
}
