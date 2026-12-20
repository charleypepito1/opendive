// Shared by the Tauri window and the offline player. Only the host owns a socket.
function createHud(stage, client, timers = window) {
  const states = {
    IDLE: "", ARMED: "Listening", ROUTING: "Routing", EXECUTING: "Working",
    AWAITING_CONFIRM: "Waiting for confirmation", HELD: "On hold", DICTATING: "Dictating",
  };
  const sources = { ax: "Accessibility", dom: "DOM", vision: "Vision", general: "General" };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const $ = id => stage.querySelector("#" + id);
  const { OpenDivePlanCard: planMod, OpenDiveA2uiCards: a2uiMod, OpenDiveV34Surfaces: v34Mod } =
    typeof globalThis !== "undefined" ? globalThis : window;
  const ua = navigator.platform || navigator.userAgent || "", isMac = /mac/i.test(ua), isWin = /win/i.test(ua);
  const modKey = isMac ? "⌘D" : "Click";
  let globalHotkeyHint = isMac ? "⌥Space" : (isWin ? "Win+Alt+Space" : "Ctrl+Space");
  if (!isMac && stage.dataset) stage.dataset.dock = "bottom";

  // Static markup only. All daemon content is inserted as text.
  stage.innerHTML = `
    <button id="btn-command" aria-label="Type a command" aria-keyshortcuts="Meta+D Control+D"><span><kbd id="hotkey-hint">${globalHotkeyHint}</kbd><kbd>${modKey}</kbd></span></button>
    <div id="hud-pill" class="hud-strip" role="status" hidden>
      <canvas id="voice-trace" aria-hidden="true"></canvas><canvas id="work-trace" aria-hidden="true"></canvas>
      <b id="state-label"></b><span id="transcript-text"></span><code id="step-count"></code>
      <button id="btn-abort">Stop <kbd>Esc×2</kbd></button>
    </div>
    <div id="result" class="hud-strip" role="status" hidden><div id="result-heard" hidden></div><div class="result-top"><b id="result-message"></b><time id="result-meta"></time><button type="button" id="result-close" aria-label="Dismiss" hidden>×</button></div><div id="result-fix" hidden></div></div>
    <div id="context-strip" class="hud-strip" hidden><span id="context-text"></span></div>
    <form id="command-bar" class="hud-sheet" autocomplete="off" hidden>
      <div class="hud-row cmd-main">
        <button type="button" id="btn-mode" title="Click to switch trust mode (Dry-run / Background / Guide)">BG</button>
        <kbd>${modKey}</kbd>
        <input id="command-input" aria-label="Command" placeholder="Type a command or speak" spellcheck="false">
        <button type="submit">Run <kbd>↵</kbd></button>
        <button type="button" id="command-close" aria-label="Close command bar"><kbd>Esc</kbd></button>
      </div>
      <div id="runtime-strip" class="hud-row runtime-strip">
        <button type="button" id="btn-mic-privacy" class="rt-pill" data-active="false" title="Toggle microphone privacy mode">Mic: Trigger</button>
        <button type="button" id="btn-live-mode" class="rt-pill" data-active="false" title="Toggle realtime Gemini Live mode">Live: Off</button>
        <span id="mem-indicator" role="status" aria-live="polite" aria-atomic="true" aria-label="Visual memory unavailable" data-status="unknown">MEM -</span>
        <span id="bridge-dot" class="bridge-dot" data-connected="false" title="Chrome Bridge: Offline">Bridge</span>
      </div>
    </form>
    <section id="confirm-card" class="hud-sheet" role="alertdialog" tabindex="-1"
             aria-labelledby="confirm-risk confirm-title" aria-describedby="confirm-summary confirm-details" hidden>
      <div class="confirm-copy" tabindex="0">
        <header class="hud-row">
          <strong id="confirm-risk"></strong><h2 id="confirm-title"></h2>
          <time id="countdown-label"></time>
        </header>
        <p id="confirm-summary"></p>
        <pre id="confirm-details"></pre>
      </div>
      <div class="hud-row confirm-actions">
        <button type="button" id="btn-veto">Veto <kbd>Esc</kbd></button>
        <button type="button" id="btn-cancel">Cancel <kbd>Esc</kbd></button>
        <button type="button" id="btn-approve">Approve</button>
      </div>
      <div id="countdown-track"><div id="countdown-fill"></div></div>
    </section>
    <article id="qa-card" class="hud-sheet" hidden>
      <header class="hud-row"><b id="qa-source"></b><span id="qa-tts">Speaking</span><button id="qa-close">Dismiss <kbd>Esc</kbd></button></header>
      <div class="qa-body" tabindex="0"><p id="qa-answer" role="status"></p><div id="qa-citations"></div></div>
    </article>
    <section id="blindfold" class="hud-sheet" role="status" hidden>
      <div class="hud-row"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3"/></svg><b id="blindfold-app"></b></div>
      <p id="blindfold-message"></p>
    </section>${planMod ? planMod.PLAN_AND_HOLD_HTML : ""}${v34Mod ? v34Mod.V34_SURFACES_HTML : ""}`;

  const input = $("command-input"), transcript = $("transcript-text");
  const voice = $("voice-trace"), work = $("work-trace");
  const levels = new Float32Array(48), target = new Float32Array(48);
  let state, pending, step, resultTimer, countdownTimer, stepTimer, phaseLabel = "";
  let command, answer, paused, feedback, feedbackError, finished, lastEsc, text, partial;
  let execMode = "background", scopedApp = null, allowDrive = false;
  let rt = { mic_privacy_mode: "mic_only_on_trigger", mic_hardware_open: false, live_mode_enabled: false, active_brain: "", browser_bridge_connected: false, global_hotkey: "" };
  const modeLabels = { dry_run: "DRY-RUN", background: "BG", drive: "DRIVE", guide: "GUIDE" };
  let focused = document.hasFocus(), lastEscHook = false, lastHudVis = isMac ? true : null;
  let canvas, frame, lastDraw, lastWinW = 0, lastWinH = 0;
  const planCtrl = planMod ? planMod.createPlanAndHoldController(stage, client, timers, () => render()) : null;
  const surfaceCtrl = a2uiMod ? a2uiMod.createSurfaceCardController(stage, () => render()) : null;
  const v34Ctrl = v34Mod ? v34Mod.createV34SurfacesController(stage, client, timers, () => render()) : null;
  const prefs = typeof createHudPrefs === "function" ? createHudPrefs(stage, timers, callTauri) : null;

  async function callTauri(cmd, args) {
    try { return await (window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke)?.(cmd, args); }
    catch { return null; }
  }
  function syncWindowSize(width, height) {
    if (prefs) ({ width, height } = prefs.size(width, height));
    if (width === lastWinW && height === lastWinH) return;
    lastWinW = width; lastWinH = height;
    callTauri("resize_hud_pill", { width, height });
  }

  function audio(event) {
    const { bands, peak, is_speech } = event;
    for (let i = 0; i < target.length; i++) {
      const pos = i * (bands.length - 1) / (target.length - 1);
      const lo = Math.floor(pos), f = pos - lo;
      const band = bands.length ? bands[lo] * (1 - f) + bands[Math.ceil(pos)] * f : peak;
      target[i] = Math.max(0, Math.min(1, band * .72 + peak * .4)) * (is_speech ? 1 : .28);
    }
    if (reduced.matches && canvas === voice) paint(0);
  }

  function paint(ms) {
    if (!canvas || document.hidden) return;
    if (!reduced.matches) frame = requestAnimationFrame(paint);
    if (ms && ms - lastDraw < 1000 / 60 - 1) return;
    lastDraw = ms;
    const ctx = canvas.getContext("2d");
    const wave = canvas === voice;
    const w = wave ? 48 : 16, h = wave ? 18 : 16;
    const scale = Math.max(2, devicePixelRatio);
    if (canvas.width !== Math.round(w * scale)) { canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale); }
    ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = ctx.strokeStyle = "#e8e6e3";
    const tau = Math.PI * 2, sec = ms / 1000;
    if (wave) {
      for (let i = 0; i < levels.length; i++) {
        const speed = target[i] > levels[i] ? .28 : .13;
        levels[i] += (target[i] - levels[i]) * (reduced.matches ? 1 : speed);
      }
      ctx.beginPath(); ctx.lineWidth = 1;
      for (let x = 0; x <= w; x += .25) {
        const u = x / w, i = u * (levels.length - 1), f = i % 1;
        const level = levels[Math.floor(i)] * (1 - f) + levels[Math.ceil(i)] * f;
        const amp = .15 + level * (6.6 * Math.exp(-(((u - .36) / .135) ** 2))
          + 4.5 * Math.exp(-(((u - .68) / .105) ** 2)));
        ctx.lineTo(x, 9.5 + amp * (Math.sin(8 * tau * u - 4 * sec) + .17 * Math.sin(13 * tau * u + sec)));
      }
      ctx.stroke();
    } else {
      // Fit the study's 21-point figure eight into 16px without clipping its head.
      ctx.translate(8, 8); ctx.scale(16 / 21, 16 / 21);
      for (let i = 0; i <= 110; i++) {
        const u = i / 110, a = tau * (sec / 3 + .12 - .85 * (1 - u)), r = .28 + 1.9 * u ** 1.5;
        ctx.beginPath(); ctx.arc(7.65 * Math.sin(a), 4.15 * Math.sin(2 * a), r, 0, tau); ctx.fill();
      }
    }
  }

  function restart() { cancelAnimationFrame(frame); paint(0); }
  reduced.addEventListener("change", restart);
  document.addEventListener("visibilitychange", restart);

  function render() {
    stage.dataset.state = state;
    const hasHold = Boolean(planCtrl?.isHeld()), hasPlan = Boolean(planCtrl?.hasPlan()), hasSurface = Boolean(surfaceCtrl?.hasCard());
    const surfaceBlocked = paused || hasHold || hasPlan || Boolean(pending) || command, v34Blocked = surfaceBlocked || Boolean(answer) || hasSurface, v34H = v34Ctrl?.preferredHeight(v34Blocked) || 0;
    const busy = state !== "IDLE" && !finished;
    const active = busy && !paused && !pending && !hasHold && !hasPlan && !hasSurface && !feedback && !answer;
    const listening = state === "ARMED" || state === "DICTATING";
    const isIdle = !(busy || paused || pending != null || hasHold || hasPlan || hasSurface || command || answer || feedback || v34H > 0), keepIdleDot = Boolean(prefs?.isDot() || prefs?.isFollow());
    $("btn-command").hidden = (!isMac && !keepIdleDot) || !isIdle;
    $("blindfold").hidden = !paused;
    $("confirm-card").hidden = !pending || hasHold || hasPlan;
    $("command-bar").hidden = !command || hasHold || hasPlan;
    $("qa-card").hidden = !answer || command || !!pending || hasHold || hasPlan || hasSurface;
    $("result").hidden = !feedback || paused || !!pending || hasHold || hasPlan || hasSurface || answer || command;
    planCtrl?.render(paused);
    surfaceCtrl?.render(surfaceBlocked); v34Ctrl?.render(v34Blocked);
    const context = pending ? text : answer && !command ? $("qa-card").getAttribute("aria-label") : "";
    $("context-strip").hidden = !context || hasHold || hasPlan || hasSurface;
    $("context-text").textContent = context;
    $("hud-pill").hidden = !active;
    $("state-label").textContent = phaseLabel || states[state];
    voice.hidden = !listening;
    work.hidden = listening || state === "AWAITING_CONFIRM" || state === "HELD";
    const trace = listening ? voice : work;
    const next = active && !trace.hidden ? trace : null;
    if (next !== canvas) { canvas = next; restart(); }
    const showStep = state === "EXECUTING" && step;
    $("step-count").hidden = !showStep;
    $("step-count").textContent = showStep ? `${step.step_index ?? 1}/${step.total_steps ?? 1}` : "";
    $("btn-mode").textContent = (modeLabels[execMode] || "BG") + (scopedApp ? ` · ${scopedApp}` : "");
    stage.dataset.mode = execMode;
    const micBtn = $("btn-mic-privacy"), liveBtn = $("btn-live-mode"), bridgeDot = $("bridge-dot");
    if (micBtn) { const on = rt.mic_privacy_mode === "standby_gated"; micBtn.textContent = on ? "Mic: Always-On" : "Mic: Trigger"; micBtn.dataset.active = String(on); }
    if (liveBtn) { liveBtn.textContent = rt.live_mode_enabled ? "Live: On" : "Live: Off"; liveBtn.dataset.active = String(Boolean(rt.live_mode_enabled)); }
    if (bridgeDot) { bridgeDot.dataset.connected = String(Boolean(rt.browser_bridge_connected)); bridgeDot.textContent = rt.browser_bridge_connected ? "Bridge: On" : "Bridge"; bridgeDot.title = rt.browser_bridge_connected ? "Chrome Bridge: Connected" : "Chrome Bridge: Offline"; }
    transcript.classList.toggle("partial", partial && listening);
    transcript.textContent = (showStep && step.label) || text || (listening ? "Speak · say 'thank you' or release" : "");
    transcript.title = transcript.textContent;
    transcript.scrollLeft = partial && listening ? transcript.scrollWidth : 0;
    const hasSheet = Boolean(pending || answer || paused || hasHold || hasPlan || hasSurface || v34H > 0 || (feedback && feedbackError));
    const sheetHeight = hasSurface ? 360 : (hasPlan ? 350 : (hasHold ? 220 : (answer ? 320 : (feedback && feedbackError ? 132 : (pending || paused ? 300 : v34H)))));
    const bar = active || command || feedback, idleDot = isIdle && Boolean(prefs?.isDot()), barW = prefs?.isCompact() ? 360 : 524;
    syncWindowSize(hasSheet ? 540 : bar ? barW : (idleDot ? 36 : 160), hasSheet ? sheetHeight : command ? 86 : bar ? 48 : (idleDot ? 36 : 28));
    if (!isMac) { const vis = !isIdle || keepIdleDot; if (vis !== lastHudVis) { lastHudVis = vis; if (!vis) callTauri("hide_hud_pill"); else if (!command) callTauri("show_hud_pill"); } }
    const needEsc = Boolean(answer || pending || hasPlan || hasSurface || command || v34H > 0 || state === "ARMED" || (state !== "IDLE" && !finished));
    if (needEsc !== lastEscHook) { lastEscHook = needEsc; callTauri("set_escape_dismiss", { active: needEsc }); }
  }

  function clearConfirm() { timers.clearTimeout(countdownTimer); pending = null; }
  function confirm(event) {
    clearConfirm();
    pending = event;
    command = answer = feedback = false;
    const red = event.risk === "red";
    $("confirm-card").dataset.risk = event.risk;
    $("confirm-risk").textContent = red ? "Confirm" : "Auto-run";
    // The risk heading already says “Confirm” on red requests.
    $("confirm-title").textContent = red ? event.title.replace(/^Confirm\s+/i, "") : event.title;
    $("confirm-summary").textContent = event.summary;
    $("confirm-details").textContent = event.details || "";
    $("confirm-details").hidden = !event.details;
    $("btn-approve").hidden = $("btn-cancel").hidden = !red;
    $("btn-veto").hidden = $("countdown-track").hidden = $("countdown-label").hidden = red;
    stage.querySelector(".confirm-copy").scrollTop = 0;
    if (red) return;
    const duration = event.countdown_ms ?? 2000;
    const end = performance.now() + duration;
    function tick() {
      const left = Math.max(0, end - performance.now());
      $("countdown-label").textContent = (Math.ceil(left / 100) / 10).toFixed(1) + "s";
      $("countdown-fill").style.transform = `scaleX(${duration ? left / duration : 0})`;
      // The daemon owns execution. Expiry never sends an approval.
      if (left > 0) countdownTimer = timers.setTimeout(tick, reduced.matches ? 100 : 32);
    }
    tick();
  }

  function decide(decision) {
    if (!pending || paused) return;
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
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "qa-option-btn";
    const num = document.createElement("span");
    num.className = "qa-option-num"; num.textContent = `[${String(index + 1).padStart(2, "0")}]`;
    btn.appendChild(num); btn.appendChild(document.createTextNode(value));
    btn.onclick = () => {
      client.sendTypedCommand(value, "hud_pill");
      answer = partial = finished = false; phaseLabel = "Thinking"; state = "ROUTING"; text = value;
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

  function reset() {
    clearConfirm(); planCtrl?.reset(); surfaceCtrl?.reset(); v34Ctrl?.reset(); timers.clearTimeout(stepTimer); timers.clearTimeout(resultTimer);
    state = "IDLE"; step = null; phaseLabel = "";
    command = answer = feedback = feedbackError = paused = partial = finished = false;
    lastEsc = -Infinity; text = input.value = "";
    levels.fill(0); target.fill(0); render();
  }

  function dispatchEvent(event) {
    if (event.type === "visual_memory_status") { v34Ctrl?.onMemoryStatus?.(event); return; }
    if (paused && !["state_changed", "blindfold_status", "runtime_settings"].includes(event.type)) return;
    switch (event.type) {
      case "blindfold_status": blindfold(event.active, event.app_name, event.message); break;
      case "state_changed":
        if (event.blindfold_active && !paused) blindfold(true, event.blindfold_reason);
        if (event.blindfold_active === false) paused = false;
        state = event.state; finished = false; lastEsc = -Infinity;
        if (state !== "AWAITING_CONFIRM") clearConfirm();
        if (state !== "HELD") planCtrl?.clearHold();
        if (state === "EXECUTING") planCtrl?.clearPlan();
        if (state !== "EXECUTING") step = null;
        if (state !== "IDLE") answer = feedback = false;
        if (state === "ROUTING" || state === "EXECUTING") command = false;
        if (state === "IDLE" || state === "ARMED") {
          partial = false; phaseLabel = "";
          if (state === "IDLE" || event.trigger_source !== "typed") text = "";
          target.fill(0); levels.fill(0);
        }
        break;
      case "hold_state":
        planCtrl?.onHoldState(event);
        if (event.held) { clearConfirm(); command = answer = feedback = finished = false; state = "HELD"; }
        else if (state === "HELD") state = "IDLE";
        break;
      case "plan_card":
        clearConfirm(); command = answer = feedback = false;
        planCtrl?.onPlanCard(event);
        render();
        if (focused) $("plan-card")?.focus({ preventScroll: true });
        return;
      case "status_update":
        phaseLabel = event.phase ? event.phase[0].toUpperCase() + event.phase.slice(1) : "";
        if (event.detail) text = event.detail;
        if (event.step_index) step = { step_index: event.step_index, total_steps: event.total_steps || 1, label: event.detail || "" };
        break;
      case "audio_level": audio(event); return;
      case "transcript_update": text = event.text; partial = !event.is_final; break;
      case "overlay_highlight":
        step = event; timers.clearTimeout(stepTimer);
        if (event.ttl_ms !== 0) stepTimer = timers.setTimeout(() => { step = null; render(); }, event.ttl_ms ?? 3000);
        break;
      case "overlay_clear":
        if (event.target_id == null || event.target_id === step?.target_id) step = null;
        break;
      case "confirm_request":
        confirm(event); render();
        if (focused) $("confirm-card").focus({ preventScroll: true });
        return;
      case "qa_answer": {
        const isQuestion = typeof event.query === "string" && event.query.startsWith("Question");
        answer = finished = true;
        $("qa-card").setAttribute("aria-label", event.query);
        $("qa-card").dataset.kind = isQuestion ? "question" : "answer";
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
        $("result-message").textContent = msg; $("result-meta").textContent = event.latency_ms.toFixed(1) + " ms";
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
    else if (v34Ctrl?.handleEscape()) return;
    else if (state === "ARMED") client.sendAbortRequest("hotkey");
    else if (state !== "IDLE" && !finished) {
      const now = performance.now();
      if (now - lastEsc <= 450) { lastEsc = -Infinity; client.sendAbortRequest("double_esc"); }
      else lastEsc = now;
    }
  }
  function resignKey() { focused = false; lastEsc = -Infinity; if (command) setCommand(false); }

  $("btn-command").onclick = () => setCommand(true);
  $("btn-mode").onclick = () => {
    const order = allowDrive ? ["dry_run", "background", "guide", "drive"] : ["dry_run", "background", "guide"];
    if (typeof client.sendSetMode === "function") client.sendSetMode(order[(order.indexOf(execMode) + 1) % order.length], scopedApp);
  };
  if ($("btn-mic-privacy")) $("btn-mic-privacy").onclick = () => {
    const next = rt.mic_privacy_mode === "standby_gated" ? "mic_only_on_trigger" : "standby_gated";
    if (client.sendUpdateRuntimeSettings?.({ mic_privacy_mode: next })) { rt.mic_privacy_mode = next; render(); }
  };
  if ($("btn-live-mode")) $("btn-live-mode").onclick = () => {
    const next = !rt.live_mode_enabled;
    if (client.sendUpdateRuntimeSettings?.({ live_mode_enabled: next })) { rt.live_mode_enabled = next; render(); }
  };
  $("command-close").onclick = () => { setCommand(false, { clear: true }); if (state === "ARMED") client.sendAbortRequest("user_click"); };
  $("btn-abort").onclick = () => client.sendAbortRequest("user_click");
  $("btn-approve").onclick = () => decide("approve"); $("btn-veto").onclick = () => decide("veto");
  $("btn-cancel").onclick = () => decide("cancel"); $("qa-close").onclick = dismiss;
  $("command-bar").onsubmit = event => {
    event.preventDefault();
    const value = input.value.trim(); if (!value) return;
    if (client.sendTypedCommand(value, "hud_pill")) { text = value; partial = false; phaseLabel = "Thinking"; state = "ROUTING"; finished = false; setCommand(false, { clear: true }); }
    else { setCommand(false); feedback = true; $("result-message").textContent = "Daemon not connected - open Tray → Setup & Doctor"; $("result-meta").textContent = "offline"; render(); timers.clearTimeout(resultTimer); resultTimer = timers.setTimeout(() => { feedback = false; render(); }, 3500); }
  };
  function focus() { focused = true; }
  window.addEventListener("focus", focus); window.addEventListener("blur", resignKey);
  window.addEventListener("keydown", event => {
    if (event.isComposing || event.repeat || event.defaultPrevented) return;
    if ((focused || state === "ARMED") && (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "d") { event.preventDefault(); setCommand(!command); }
    else if (event.key === "Escape") { event.preventDefault(); handleEscape(); }
  });

  reset();
  return { client, dispatchEvent, reset, focus, resignKey, setCommand, handleEscape, getState: () => ({
    daemonState: state, activeConfirm: pending, commandOpen: command, isHudFocused: focused,
    executionMode: execMode, scopedApp,
    holdState: planCtrl?.getHold() ?? null, activePlan: planCtrl?.getPlan() ?? null,
    activeSurface: surfaceCtrl?.getCard() ?? null, v34Surfaces: v34Ctrl?.getState() ?? null, runtimeSettings: { ...rt },
  }) };
}
