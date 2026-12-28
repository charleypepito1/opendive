/**
 * OpenDive Loopback WebSocket Client & Tauri v2 Bridge (Protocol v1.0).
 * Strictly conforms to schemas/ws_events.schema.json (WsEnvelope, extra="forbid").
 */

export const PROTOCOL_VERSION = "1.0";

export const SERVER_EVENT_TYPES = Object.freeze([
  "state_changed", "audio_level", "transcript_update", "tier0_flash",
  "overlay_highlight", "overlay_clear", "confirm_request", "qa_answer",
  "blindfold_status", "action_result", "mode_changed", "status_update",
  "hold_state", "plan_card", "surface_card", "runtime_settings",
  "macro_suggestion", "undo_result", "skill_proposal", "visual_memory_status",
  "mini_app",
]);

export const CLIENT_EVENT_TYPES = Object.freeze([
  "typed_command", "confirm_decision", "abort_request", "hud_focus_changed",
  "set_mode", "voice_trigger", "resume_hold", "revise_plan",
  "update_runtime_settings", "macro_decision", "skill_decision",
  "browser_state_trigger", "circle_ask",
]);

const DEFAULT_RECONNECT_BASE_MS = 250;
const DEFAULT_RECONNECT_MAX_MS = 8000;
const WS_CLOSE_UNAUTHORIZED = 4401;

export function buildWsEnvelope(seq, event, timestampMs = Date.now()) {
  return {
    protocol_version: PROTOCOL_VERSION,
    seq,
    timestamp_ms: Math.max(0, Math.trunc(timestampMs)),
    event,
  };
}

export function createTypedCommandEvent(text, source = "hud_pill") {
  return { type: "typed_command", text, source };
}

export function createConfirmDecisionEvent(actionId, decision) {
  return { type: "confirm_decision", action_id: actionId, decision };
}

export function createAbortRequestEvent(reason) {
  return { type: "abort_request", reason };
}

export function createHudFocusChangedEvent(focused) {
  return { type: "hud_focus_changed", focused: Boolean(focused) };
}

export function createSetModeEvent(mode, scopedApp = null) {
  return { type: "set_mode", mode, scoped_app: scopedApp };
}

export function createVoiceTriggerEvent(action) {
  return { type: "voice_trigger", action };
}

/** @param {string} taskId @param {number} epoch @param {"resume" | "cancel"} [action] */
export function createResumeHoldEvent(taskId, epoch, action = "resume") {
  return { type: "resume_hold", task_id: String(taskId), epoch: Math.max(0, Math.trunc(epoch)), action };
}

/** @param {string} taskId @param {number} epoch @param {"scope" | "target" | "pending_change"} slot @param {string} value */
export function createRevisePlanEvent(taskId, epoch, slot, value) {
  return { type: "revise_plan", task_id: String(taskId), epoch: Math.max(0, Math.trunc(epoch)), slot, value: String(value) };
}

/** @param {{ mic_privacy_mode?: "mic_only_on_trigger" | "standby_gated" | null, live_mode_enabled?: boolean | null, talkback_enabled?: boolean | null }} [options] */
export function createUpdateRuntimeSettingsEvent(options = {}) {
  const event = { type: "update_runtime_settings" };
  if (options && options.mic_privacy_mode !== undefined) event.mic_privacy_mode = options.mic_privacy_mode;
  if (options && options.live_mode_enabled !== undefined) event.live_mode_enabled = options.live_mode_enabled;
  if (options && options.talkback_enabled !== undefined) event.talkback_enabled = options.talkback_enabled;
  return event;
}

/** @param {string} suggestionId @param {"save" | "dismiss"} decision */
export function createMacroDecisionEvent(suggestionId, decision) {
  return { type: "macro_decision", suggestion_id: String(suggestionId), decision };
}

/** @param {string} skillId @param {"save" | "dismiss" | "undo"} decision */
export function createSkillDecisionEvent(skillId, decision) {
  return { type: "skill_decision", skill_id: String(skillId), decision };
}

/** @param {{ x: number, y: number, width: number, height: number }} bounds @param {string} [question] */
export function createCircleAskEvent(bounds, question = "What does this do?") {
  return {
    type: "circle_ask",
    bounds: {
      x: Math.round(Number(bounds?.x ?? 0)),
      y: Math.round(Number(bounds?.y ?? 0)),
      width: Math.max(1, Math.round(Number(bounds?.width ?? 24))),
      height: Math.max(1, Math.round(Number(bounds?.height ?? 24))),
    },
    question: String(question || "What does this do?"),
  };
}

/** @param {Record<string, unknown>} [payload] */
export function createBrowserStateTriggerEvent(payload = {}) {
  return {
    type: "browser_state_trigger",
    reason: String(payload.reason ?? "nav_completed"),
    tab_id: Number.isInteger(payload.tab_id) ? payload.tab_id : null,
    etld_plus_1: String(payload.etld_plus_1 ?? ""),
    is_incognito: Boolean(payload.is_incognito),
    active_element_editable: Boolean(payload.active_element_editable),
    has_password_field: Boolean(payload.has_password_field),
    url: String(payload.url ?? ""),
    title: String(payload.title ?? ""),
  };
}

export function formatAuthenticatedWsUrl(info) {
  if (!info || typeof info !== "object") return null;
  const token = typeof info.token === "string" ? info.token.trim() : "";
  let rawUrl =
    typeof info.ws_url === "string" && info.ws_url.trim() ? info.ws_url.trim()
      : typeof info.url === "string" && info.url.trim() ? info.url.trim() : "";
  if (!rawUrl && info.port !== undefined && info.port !== null && String(info.port).trim()) {
    rawUrl = `ws://127.0.0.1:${String(info.port).trim()}/events`;
  }
  if (!rawUrl) return null;
  try {
    const parsed = new URL(rawUrl);
    if (token && !parsed.searchParams.has("token")) parsed.searchParams.set("token", token);
    return parsed.toString();
  } catch {
    if (!token) return rawUrl;
    return `${rawUrl}${rawUrl.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}`;
  }
}

export async function resolveWsHandshake() {
  const tauriInvoke = globalThis.window?.__TAURI__?.core?.invoke ?? globalThis.window?.__TAURI_INTERNALS__?.invoke;
  if (typeof tauriInvoke === "function") {
    try {
      const handshake = await tauriInvoke("get_ws_handshake");
      const wsUrl = formatAuthenticatedWsUrl(handshake);
      if (wsUrl) return { wsUrl, token: handshake?.token ?? "", via: "tauri" };
    } catch { /* Fall through to query parameters. */ }
  }
  const search = globalThis.window?.location?.search ?? "";
  if (search) {
    const params = new URLSearchParams(search);
    const wsUrl = formatAuthenticatedWsUrl({
      ws_url: params.get("ws_url") ?? undefined,
      port: params.get("port") ?? undefined,
      token: params.get("token") ?? undefined,
    });
    if (wsUrl) return { wsUrl, token: params.get("token") ?? "", via: "query" };
  }
  return null;
}

export class OpenDiveWsClient {
  constructor(options = {}) {
    this.windowRole = options.windowRole ?? "hud-pill";
    this.trackWindowFocus = Boolean(options.trackWindowFocus);
    this.onEvent = options.onEvent ?? (() => {});
    this.onStatus = options.onStatus ?? (() => {});
    this.onHudResignKey = options.onHudResignKey ?? (() => {});
    this._ws = null;
    this._seq = 0;
    this._connectGen = 0;
    this._reconnectAttempt = 0;
    this._reconnectTimer = null;
    this._destroyed = false;
    this._unlistenResignKey = null;
    this._boundFocus = () => this.sendHudFocusChanged(true);
    this._boundBlur = () => this.sendHudFocusChanged(false);
  }

  async start() {
    this._setupTauriAndWindowListeners();
    await this._connect();
  }

  reconnectNow() {
    if (this._destroyed) return;
    this._connectGen += 1;
    if (this._reconnectTimer !== null) { clearTimeout(this._reconnectTimer); this._reconnectTimer = null; }
    this._reconnectAttempt = 0;
    if (this._ws) {
      try { this._ws.close(1000, "sidecar_restarted"); } catch { /* ignore */ }
      this._ws = null;
    }
    void this._connect();
  }

  destroy() {
    this._destroyed = true;
    this._connectGen += 1;
    if (this._reconnectTimer !== null) { clearTimeout(this._reconnectTimer); this._reconnectTimer = null; }
    if (typeof this._unlistenResignKey === "function") { this._unlistenResignKey(); this._unlistenResignKey = null; }
    if (this.trackWindowFocus && globalThis.window) {
      globalThis.window.removeEventListener("focus", this._boundFocus);
      globalThis.window.removeEventListener("blur", this._boundBlur);
    }
    if (this._ws) {
      try { this._ws.close(1000, "client_shutdown"); } catch { /* ignore */ }
      this._ws = null;
    }
  }

  sendEvent(event) {
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return false;
    this._seq += 1;
    this._ws.send(JSON.stringify(buildWsEnvelope(this._seq, event)));
    return true;
  }

  sendTypedCommand(text, source = "hud_pill") { return this.sendEvent(createTypedCommandEvent(text, source)); }
  sendConfirmDecision(actionId, decision) { return this.sendEvent(createConfirmDecisionEvent(actionId, decision)); }
  sendAbortRequest(reason) { return this.sendEvent(createAbortRequestEvent(reason)); }
  sendHudFocusChanged(focused) { return this.sendEvent(createHudFocusChangedEvent(focused)); }
  sendSetMode(mode, scopedApp = null) { return this.sendEvent(createSetModeEvent(mode, scopedApp)); }
  sendVoiceTrigger(action) { return this.sendEvent(createVoiceTriggerEvent(action)); }
  sendResumeHold(taskId, epoch, action = "resume") { return this.sendEvent(createResumeHoldEvent(taskId, epoch, action)); }
  sendRevisePlan(taskId, epoch, slot, value) { return this.sendEvent(createRevisePlanEvent(taskId, epoch, slot, value)); }
  sendUpdateRuntimeSettings(options = {}) { return this.sendEvent(createUpdateRuntimeSettingsEvent(options)); }
  sendMacroDecision(suggestionId, decision) { return this.sendEvent(createMacroDecisionEvent(suggestionId, decision)); }
  sendSkillDecision(skillId, decision) { return this.sendEvent(createSkillDecisionEvent(skillId, decision)); }
  sendBrowserStateTrigger(payload = {}) { return this.sendEvent(createBrowserStateTriggerEvent(payload)); }
  sendCircleAsk(bounds, question = "What does this do?") { return this.sendEvent(createCircleAskEvent(bounds, question)); }

  injectEnvelope(envelope) {
    if (!envelope || envelope.protocol_version !== PROTOCOL_VERSION || !envelope.event?.type) return false;
    this.onEvent(envelope.event, envelope);
    return true;
  }

  _setupTauriAndWindowListeners() {
    if (!this.trackWindowFocus || !globalThis.window) return;
    globalThis.window.addEventListener("focus", this._boundFocus);
    globalThis.window.addEventListener("blur", this._boundBlur);
    const tauriListen = globalThis.window.__TAURI__?.event?.listen;
    if (typeof tauriListen === "function") {
      Promise.resolve(tauriListen("hud-resign-key", () => { this.sendHudFocusChanged(false); this.onHudResignKey(); }))
        .then((unlisten) => {
          if (this._destroyed && typeof unlisten === "function") unlisten();
          else if (typeof unlisten === "function") this._unlistenResignKey = unlisten;
        })
        .catch(() => {});
    }
  }

  async _connect() {
    if (this._destroyed) return;
    const gen = ++this._connectGen;
    this.onStatus("connecting");
    const handshake = await resolveWsHandshake();
    if (this._destroyed || gen !== this._connectGen) return;
    if (!handshake) {
      this.onStatus("standalone", "No WS handshake found (provide ?ws_url=&token=)");
      this._scheduleReconnect(2000);
      return;
    }
    let ws;
    try { ws = new WebSocket(handshake.wsUrl); }
    catch { this.onStatus("disconnected", "WebSocket constructor failed"); this._scheduleReconnect(); return; }
    if (this._destroyed || gen !== this._connectGen) {
      try { ws.close(1000, "stale_connect"); } catch { /* ignore */ }
      return;
    }
    if (this._ws && this._ws !== ws) {
      try { this._ws.close(1000, "superseded"); } catch { /* ignore */ }
    }
    this._ws = ws;
    ws.addEventListener("open", () => {
      if (this._destroyed || this._ws !== ws) return;
      this._reconnectAttempt = 0;
      this.onStatus("connected", handshake.via);
    });
    ws.addEventListener("message", (msg) => {
      if (this._destroyed || this._ws !== ws || typeof msg.data !== "string") return;
      try {
        const envelope = JSON.parse(msg.data);
        if (envelope?.protocol_version === PROTOCOL_VERSION && typeof envelope.event?.type === "string") {
          this.onEvent(envelope.event, envelope);
        }
      } catch { /* Ignore malformed non-JSON frames. */ }
    });
    ws.addEventListener("close", (ev) => {
      if (this._destroyed || this._ws !== ws) return;
      this._ws = null;
      if (ev.code === WS_CLOSE_UNAUTHORIZED) {
        this.onStatus("unauthorized", "Bearer token rejected (4401)");
        this._scheduleReconnect(1500);
        return;
      }
      this.onStatus("disconnected", `Closed (${ev.code})`);
      this._scheduleReconnect();
    });
    ws.addEventListener("error", () => {
      if (this._destroyed || this._ws !== ws) return;
      this.onStatus("disconnected", "WebSocket error");
    });
  }

  _scheduleReconnect(explicitDelayMs = null) {
    if (this._destroyed || this._reconnectTimer !== null) return;
    const expDelay = Math.min(DEFAULT_RECONNECT_MAX_MS, DEFAULT_RECONNECT_BASE_MS * 2 ** Math.min(this._reconnectAttempt, 6));
    const delayMs = explicitDelayMs ?? expDelay + Math.round(Math.random() * 120);
    this._reconnectAttempt += 1;
    this._reconnectTimer = setTimeout(() => { this._reconnectTimer = null; void this._connect(); }, delayMs);
  }
}
