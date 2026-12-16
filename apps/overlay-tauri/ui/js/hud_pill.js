/**
 * Window 2: hud-pill controller.
 *
 * Frosted glassmorphic HUD driving state glow, 12-band audio waveform,
 * streaming transcript, Tier 0 flash, Cmd/Ctrl+D inline command bar,
 * Yellow countdown veto bar, Red approve/cancel modal, Q&A answer card,
 * sensitive-app blindfold lock, action results, and abort/focus events.
 */

import { OpenDiveWsClient } from "./ws_client.js";

const BAND_COUNT = 12;
const DOUBLE_ESC_WINDOW_MS = 450;

const STATE_LABELS = Object.freeze({
  IDLE: "IDLE",
  ARMED: "ARMED",
  ROUTING: "ROUTING",
  AWAITING_CONFIRM: "CONFIRM",
  EXECUTING: "EXECUTING",
  DICTATING: "DICTATING",
});

const SOURCE_LABELS = Object.freeze({ ax: "AX", dom: "DOM", vision: "Vision", general: "General" });
const ACTIVE_ABORT_STATES = new Set(["ARMED", "ROUTING", "AWAITING_CONFIRM", "EXECUTING", "DICTATING"]);

const $ = (id) => (typeof document !== "undefined" ? document.getElementById(id) : null);
const els = {
  stage: $("hud-stage"),
  stateBadge: $("state-badge"),
  waveform: $("waveform"),
  waveformBars: typeof document !== "undefined" ? Array.from(document.querySelectorAll("#waveform .waveform-bar")) : [],
  transcriptText: $("transcript-text"),
  tier0Badge: $("tier0-badge"),
  tier0Summary: $("tier0-summary"),
  tier0Latency: $("tier0-latency"),
  resultChip: $("result-chip"),
  resultMessage: $("result-message"),
  resultMeta: $("result-meta"),
  btnCommand: $("btn-command"),
  btnAbort: $("btn-abort"),
  commandBar: $("command-bar"),
  commandInput: $("command-input"),
  blindfoldPill: $("blindfold-pill"),
  blindfoldApp: $("blindfold-app"),
  blindfoldMessage: $("blindfold-message"),
  confirmCard: $("confirm-card"),
  confirmRiskTag: $("confirm-risk-tag"),
  confirmTitle: $("confirm-title"),
  confirmSummary: $("confirm-summary"),
  confirmDetails: $("confirm-details"),
  countdownTrack: $("countdown-track"),
  countdownFill: $("countdown-fill"),
  countdownLabel: $("countdown-label"),
  btnVeto: $("btn-veto"),
  btnCancel: $("btn-cancel"),
  btnApprove: $("btn-approve"),
  qaCard: $("qa-card"),
  qaQuery: $("qa-query"),
  qaTts: $("qa-tts"),
  qaSource: $("qa-source"),
  qaClose: $("qa-close"),
  qaAnswer: $("qa-answer"),
  qaCitations: $("qa-citations"),
};

const uiState = {
  daemonState: "IDLE",
  isHudFocused: typeof document !== "undefined" ? document.hasFocus() : false,
  commandOpen: false,
  activeConfirm: null,
  countdownRaf: null,
  tier0Timer: null,
  resultTimer: null,
  lastEscMs: 0,
  targetBands: new Float32Array(BAND_COUNT).fill(0.16),
  currentBands: new Float32Array(BAND_COUNT).fill(0.16),
  isSpeech: false,
  waveformRaf: null,
};

let client = null;

function clamp01(value) {
  return Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
}

function resampleBands(rawBands, peak) {
  const out = new Float32Array(BAND_COUNT);
  if (!Array.isArray(rawBands) || rawBands.length === 0) {
    const level = clamp01(peak);
    for (let i = 0; i < BAND_COUNT; i += 1) {
      const bell = Math.sin(((i + 0.5) / BAND_COUNT) * Math.PI);
      out[i] = Math.max(0.14, level * (0.45 + 0.55 * bell));
    }
    return out;
  }
  for (let i = 0; i < BAND_COUNT; i += 1) {
    const pos = (i / Math.max(1, BAND_COUNT - 1)) * (rawBands.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(rawBands.length - 1, Math.ceil(pos));
    const frac = pos - lo;
    const interp = (Number(rawBands[lo]) || 0) * (1 - frac) + (Number(rawBands[hi]) || 0) * frac;
    out[i] = Math.max(0.14, clamp01(interp * 0.85 + clamp01(peak) * 0.25));
  }
  return out;
}

function startWaveformLoop() {
  if (uiState.waveformRaf !== null) return;
  const tick = (now) => {
    const idleFloor = uiState.daemonState === "IDLE" ? 0.14 : 0.2;
    for (let i = 0; i < BAND_COUNT; i += 1) {
      const breath = uiState.isSpeech ? 0 : Math.sin(now * 0.004 + i * 0.65) * 0.04;
      const target = Math.max(idleFloor + breath, uiState.targetBands[i]);
      const curr = uiState.currentBands[i];
      const next = curr + (target - curr) * (target > curr ? 0.42 : 0.18);
      uiState.currentBands[i] = next;
      const bar = els.waveformBars[i];
      if (bar) bar.style.transform = `scaleY(${next.toFixed(3)})`;
      if (!uiState.isSpeech && uiState.daemonState === "IDLE") {
        uiState.targetBands[i] = Math.max(0.14, uiState.targetBands[i] * 0.92);
      }
    }
    uiState.waveformRaf = window.requestAnimationFrame(tick);
  };
  uiState.waveformRaf = window.requestAnimationFrame(tick);
}

function renderStateChanged(event) {
  const nextState = event.state ?? "IDLE";
  uiState.daemonState = nextState;
  els.stage.dataset.state = nextState;
  els.stateBadge.textContent = STATE_LABELS[nextState] ?? nextState;
  els.btnAbort.hidden = !ACTIVE_ABORT_STATES.has(nextState);

  if (nextState !== "AWAITING_CONFIRM" && uiState.activeConfirm) clearConfirmCard();
  if (nextState === "IDLE") {
    uiState.isSpeech = false;
    els.waveform.classList.remove("is-speech");
    uiState.targetBands.fill(0.14);
  }
  if (event.blindfold_active) {
    renderBlindfoldStatus({
      active: true,
      app_name: els.blindfoldApp.textContent || "Protected App",
      message: event.blindfold_reason || "Screen capture & automation paused",
    });
  } else if (event.blindfold_active === false && !els.blindfoldPill.hidden && !event.blindfold_reason) {
    els.blindfoldPill.hidden = true;
  }
}

function renderAudioLevel(event) {
  uiState.targetBands.set(resampleBands(event.bands, event.peak));
  uiState.isSpeech = Boolean(event.is_speech || (event.vad_prob ?? 0) >= 0.6);
  els.waveform.classList.toggle("is-speech", uiState.isSpeech);
}

function renderTranscriptUpdate(event) {
  const text = typeof event.text === "string" ? event.text.trim() : "";
  els.transcriptText.textContent = text || "Listening...";
  els.transcriptText.classList.toggle("is-partial", !event.is_final);
  els.transcriptText.classList.toggle("is-final", Boolean(event.is_final));
  els.transcriptText.title = `${event.source ?? "voice"} • ${Math.round(event.latency_ms ?? 0)}ms`;
}

function renderTier0Flash(event) {
  if (uiState.tier0Timer !== null) clearTimeout(uiState.tier0Timer);
  els.tier0Badge.dataset.risk = event.risk ?? "green";
  els.tier0Summary.textContent = event.action_summary || event.command || "Tier 0";
  const ms = Number.isFinite(event.latency_ms) ? event.latency_ms.toFixed(1) : "0.0";
  els.tier0Latency.textContent = `${ms}ms`;
  els.tier0Badge.hidden = false;
  uiState.tier0Timer = window.setTimeout(() => {
    els.tier0Badge.hidden = true;
    uiState.tier0Timer = null;
  }, 2600);
}

function renderActionResult(event) {
  if (uiState.resultTimer !== null) clearTimeout(uiState.resultTimer);
  els.resultChip.dataset.status = event.status ?? "ok";
  els.resultMessage.textContent = event.message || event.status || "Done";
  els.resultMeta.textContent = `${event.tier ?? "tier1"} · ${Math.round(Number(event.latency_ms ?? 0))}ms`;
  els.resultChip.hidden = false;
  uiState.resultTimer = window.setTimeout(() => {
    els.resultChip.hidden = true;
    uiState.resultTimer = null;
  }, 3500);
}

function clearConfirmCard() {
  if (uiState.countdownRaf !== null) {
    window.cancelAnimationFrame(uiState.countdownRaf);
    uiState.countdownRaf = null;
  }
  uiState.activeConfirm = null;
  els.confirmCard.hidden = true;
  els.confirmCard.classList.remove("risk-yellow", "risk-red");
  delete els.stage.dataset.confirmRisk;
}

function renderConfirmRequest(event) {
  clearConfirmCard();
  const isRed = event.risk === "red";
  uiState.activeConfirm = event;
  els.stage.dataset.confirmRisk = event.risk;
  els.confirmCard.classList.add(isRed ? "risk-red" : "risk-yellow");
  els.confirmRiskTag.textContent = isRed ? "RED CONFIRM" : "YELLOW VETO";
  els.confirmTitle.textContent = event.title || "Confirm Action";
  els.confirmSummary.textContent = event.summary || "";

  const details = typeof event.details === "string" ? event.details.trim() : "";
  els.confirmDetails.textContent = details;
  els.confirmDetails.hidden = details.length === 0;

  els.btnVeto.hidden = isRed;
  els.btnApprove.hidden = !isRed;
  els.btnCancel.hidden = !isRed;
  els.countdownTrack.hidden = isRed;
  els.countdownLabel.hidden = isRed;
  els.confirmCard.hidden = false;

  if (!isRed) {
    const durationMs = Math.max(100, Number(event.countdown_ms ?? 2000));
    const startedAt = performance.now();
    const step = (now) => {
      if (!uiState.activeConfirm || uiState.activeConfirm.action_id !== event.action_id) return;
      const ratio = Math.max(0, 1 - (now - startedAt) / durationMs);
      els.countdownFill.style.transform = `scaleX(${ratio.toFixed(4)})`;
      els.countdownLabel.textContent = `Auto-run in ${((durationMs * ratio) / 1000).toFixed(1)}s`;
      uiState.countdownRaf = ratio > 0 ? window.requestAnimationFrame(step) : null;
    };
    els.countdownFill.style.transform = "scaleX(1)";
    uiState.countdownRaf = window.requestAnimationFrame(step);
  }
}

function submitConfirmDecision(decision) {
  if (!uiState.activeConfirm) return;
  const actionId = uiState.activeConfirm.action_id;
  clearConfirmCard();
  client?.sendConfirmDecision(actionId, decision);
}

function renderQaAnswer(event) {
  els.qaQuery.textContent = event.query || "Answer";
  els.qaAnswer.textContent = event.answer || "";
  const source = event.source || "general";
  els.qaSource.dataset.source = source;
  els.qaSource.textContent = SOURCE_LABELS[source] ?? source.toUpperCase();
  els.qaTts.hidden = !event.speaking_tts;

  els.qaCitations.replaceChildren();
  const citations = Array.isArray(event.citations) ? event.citations.filter(Boolean) : [];
  for (const cite of citations) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "citation-chip";
    btn.textContent = cite;
    btn.title = `Click to copy: ${cite}`;
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard?.writeText(cite);
        btn.classList.add("is-copied");
        const prev = btn.textContent;
        btn.textContent = "Copied ✓";
        window.setTimeout(() => {
          btn.classList.remove("is-copied");
          btn.textContent = prev;
        }, 1200);
      } catch {
        // Ignore clipboard errors in restricted sandboxes.
      }
    });
    els.qaCitations.appendChild(btn);
  }
  els.qaCitations.hidden = citations.length === 0;
  els.qaCard.hidden = false;
}

function renderBlindfoldStatus(event) {
  if (!event.active) {
    els.blindfoldPill.hidden = true;
    return;
  }
  els.blindfoldApp.textContent = event.app_name || event.matched_rule || "Sensitive App";
  els.blindfoldMessage.textContent =
    event.message || "Sensitive application detected — capture and automation paused.";
  els.blindfoldPill.hidden = false;
}

function setCommandBarOpen(open) {
  uiState.commandOpen = open;
  els.commandBar.hidden = !open;
  if (open) {
    els.commandInput.focus();
    els.commandInput.select();
  } else {
    els.commandInput.value = "";
  }
}

function handleKeyDown(ev) {
  const isCmdOrCtrlD = (ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "d";
  if (isCmdOrCtrlD) {
    if (uiState.isHudFocused || uiState.daemonState === "ARMED") {
      ev.preventDefault();
      setCommandBarOpen(!uiState.commandOpen);
    }
    return;
  }

  if (ev.key === "Escape") {
    if (uiState.commandOpen) {
      ev.preventDefault();
      setCommandBarOpen(false);
      return;
    }
    if (uiState.activeConfirm) {
      ev.preventDefault();
      submitConfirmDecision(uiState.activeConfirm.risk === "red" ? "cancel" : "veto");
      return;
    }
    const now = performance.now();
    if (now - uiState.lastEscMs <= DOUBLE_ESC_WINDOW_MS) {
      uiState.lastEscMs = 0;
      client?.sendAbortRequest("double_esc");
    } else {
      uiState.lastEscMs = now;
    }
    return;
  }

  if (ev.key === "Enter" && !uiState.commandOpen && uiState.isHudFocused && uiState.activeConfirm?.risk === "red") {
    ev.preventDefault();
    submitConfirmDecision("approve");
  }
}

function handleServerEvent(event) {
  switch (event.type) {
    case "state_changed": renderStateChanged(event); break;
    case "audio_level": renderAudioLevel(event); break;
    case "transcript_update": renderTranscriptUpdate(event); break;
    case "tier0_flash": renderTier0Flash(event); break;
    case "confirm_request": renderConfirmRequest(event); break;
    case "qa_answer": renderQaAnswer(event); break;
    case "blindfold_status": renderBlindfoldStatus(event); break;
    case "action_result": renderActionResult(event); break;
    case "overlay_highlight":
    case "overlay_clear":
      break;
    default:
      break;
  }
}

function bindInteractions() {
  els.btnCommand.addEventListener("click", () => setCommandBarOpen(!uiState.commandOpen));
  els.btnAbort.addEventListener("click", () => client?.sendAbortRequest("user_click"));
  els.btnVeto.addEventListener("click", () => submitConfirmDecision("veto"));
  els.btnCancel.addEventListener("click", () => submitConfirmDecision("cancel"));
  els.btnApprove.addEventListener("click", () => submitConfirmDecision("approve"));
  els.qaClose.addEventListener("click", () => { els.qaCard.hidden = true; });

  els.commandBar.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const text = els.commandInput.value.trim();
    if (!text) return;
    client?.sendTypedCommand(text, "hud_pill");
    setCommandBarOpen(false);
  });

  window.addEventListener("keydown", handleKeyDown);
  window.addEventListener("focus", () => { uiState.isHudFocused = true; });
  window.addEventListener("blur", () => { uiState.isHudFocused = false; });
}

function initHudPill() {
  bindInteractions();
  startWaveformLoop();

  client = new OpenDiveWsClient({
    windowRole: "hud-pill",
    trackWindowFocus: true,
    onEvent: (event) => handleServerEvent(event),
    onHudResignKey: () => {
      uiState.isHudFocused = false;
      if (uiState.commandOpen) setCommandBarOpen(false);
    },
  });

  window.__OPENDIVE_HUD__ = { client, dispatchEvent: handleServerEvent, getState: () => ({ ...uiState }) };
  void client.start();
}

if (typeof document !== "undefined") {
  initHudPill();
}
