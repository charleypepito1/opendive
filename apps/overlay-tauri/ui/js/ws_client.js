/**
 * OpenDive Loopback WebSocket Client & Tauri v2 Bridge (Protocol v1.0).
 *
 * Strictly conforms to schemas/ws_events.schema.json (WsEnvelope, extra="forbid").
 * Automatically resolves credentials from Tauri's `get_ws_handshake` command,
 * falling back to URL query parameters (?ws_url=...&token=...) in browser mode.
 */

export const PROTOCOL_VERSION = "1.0";

export const SERVER_EVENT_TYPES = Object.freeze([
  "state_changed",
  "audio_level",
  "transcript_update",
  "tier0_flash",
  "overlay_highlight",
  "overlay_clear",
  "confirm_request",
  "qa_answer",
  "blindfold_status",
  "action_result",
  "mode_changed",
  "status_update",
]);

export const CLIENT_EVENT_TYPES = Object.freeze([
  "typed_command",
  "confirm_decision",
  "abort_request",
  "hud_focus_changed",
  "set_mode",
  "voice_trigger",
]);

const DEFAULT_RECONNECT_BASE_MS = 250;
const DEFAULT_RECONNECT_MAX_MS = 8000;
const WS_CLOSE_UNAUTHORIZED = 4401;

/**
 * Construct a strict WsEnvelope v1.0 frame.
 * @param {number} seq
 * @param {Record<string, unknown>} event
 * @param {number} [timestampMs]
 */
export function buildWsEnvelope(seq, event, timestampMs = Date.now()) {
  return {
    protocol_version: PROTOCOL_VERSION,
    seq,
    timestamp_ms: Math.max(0, Math.trunc(timestampMs)),
    event,
  };
}

/** @param {string} text @param {"hud_pill" | "cli"} [source] */
export function createTypedCommandEvent(text, source = "hud_pill") {
  return { type: "typed_command", text, source };
}

/** @param {string} actionId @param {"approve" | "veto" | "cancel"} decision */
export function createConfirmDecisionEvent(actionId, decision) {
  return { type: "confirm_decision", action_id: actionId, decision };
}

/** @param {"user_click" | "hotkey" | "double_esc" | "mouse_override" | "double_clap"} reason */
export function createAbortRequestEvent(reason) {
  return { type: "abort_request", reason };
}

/** @param {boolean} focused */
export function createHudFocusChangedEvent(focused) {
  return { type: "hud_focus_changed", focused: Boolean(focused) };
}

/** @param {"dry_run" | "background" | "drive" | "guide"} mode @param {string | null} [scopedApp] */
export function createSetModeEvent(mode, scopedApp = null) {
  return { type: "set_mode", mode, scoped_app: scopedApp };
}

/** @param {"arm" | "ptt_release" | "toggle" | "cancel"} action */
export function createVoiceTriggerEvent(action) {
  return { type: "voice_trigger", action };
}

/**
 * Compose authenticated loopback WS URL from a handshake payload.
 * @param {{ ws_url?: string, url?: string, port?: number | string, token?: string } | null} info
 * @returns {string | null}
 */
export function formatAuthenticatedWsUrl(info) {
  if (!info || typeof info !== "object") return null;
  const token = typeof info.token === "string" ? info.token.trim() : "";
  let rawUrl =
    typeof info.ws_url === "string" && info.ws_url.trim()
      ? info.ws_url.trim()
      : typeof info.url === "string" && info.url.trim()
        ? info.url.trim()
        : "";

  if (!rawUrl && info.port !== undefined && info.port !== null && String(info.port).trim()) {
    rawUrl = `ws://127.0.0.1:${String(info.port).trim()}/events`;
  }
  if (!rawUrl) return null;

  try {
    const parsed = new URL(rawUrl);
    if (token && !parsed.searchParams.has("token")) {
      parsed.searchParams.set("token", token);
    }
    return parsed.toString();
  } catch {
    if (!token) return rawUrl;
    const sep = rawUrl.includes("?") ? "&" : "?";
    return `${rawUrl}${sep}token=${encodeURIComponent(token)}`;
  }
}

/**
 * Resolve WS handshake from Tauri v2 backend or browser URL query parameters.
 * @returns {Promise<{ wsUrl: string, token: string, via: "tauri" | "query" } | null>}
 */
export async function resolveWsHandshake() {
  const tauriInvoke =
    globalThis.window?.__TAURI__?.core?.invoke ??
    globalThis.window?.__TAURI_INTERNALS__?.invoke;

  if (typeof tauriInvoke === "function") {
    try {
      const handshake = await tauriInvoke("get_ws_handshake");
      const wsUrl = formatAuthenticatedWsUrl(handshake);
      if (wsUrl) {
        return { wsUrl, token: handshake?.token ?? "", via: "tauri" };
      }
    } catch {
      // Fall through to query parameters if command unavailable.
    }
  }

  const search = globalThis.window?.location?.search ?? "";
  if (search) {
    const params = new URLSearchParams(search);
    const wsUrl = formatAuthenticatedWsUrl({
      ws_url: params.get("ws_url") ?? undefined,
      port: params.get("port") ?? undefined,
      token: params.get("token") ?? undefined,
    });
    if (wsUrl) {
      return { wsUrl, token: params.get("token") ?? "", via: "query" };
    }
  }

  return null;
}

export class OpenDiveWsClient {
  /**
   * @param {{
   *   windowRole?: "hud-pill" | "overlay-canvas",
   *   trackWindowFocus?: boolean,
   *   onEvent?: (event: Record<string, any>, envelope: Record<string, any>) => void,
   *   onStatus?: (status: "connecting" | "connected" | "disconnected" | "unauthorized" | "standalone", detail?: string) => void,
   *   onHudResignKey?: () => void,
   * }} [options]
   */
  constructor(options = {}) {
    this.windowRole = options.windowRole ?? "hud-pill";
    this.trackWindowFocus = Boolean(options.trackWindowFocus);
    this.onEvent = options.onEvent ?? (() => {});
    this.onStatus = options.onStatus ?? (() => {});
    this.onHudResignKey = options.onHudResignKey ?? (() => {});

    this._ws = null;
    this._seq = 0;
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
    if (this._reconnectTimer !== null) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
    this._reconnectAttempt = 0;
    if (this._ws) {
      try {
        this._ws.close(1000, "sidecar_restarted");
      } catch {
        // Ignore close errors during reconnect.
      }
      this._ws = null;
    }
    void this._connect();
  }

  destroy() {
    this._destroyed = true;
    if (this._reconnectTimer !== null) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
    if (typeof this._unlistenResignKey === "function") {
      this._unlistenResignKey();
      this._unlistenResignKey = null;
    }
    if (this.trackWindowFocus && globalThis.window) {
      globalThis.window.removeEventListener("focus", this._boundFocus);
      globalThis.window.removeEventListener("blur", this._boundBlur);
    }
    if (this._ws) {
      try {
        this._ws.close(1000, "client_shutdown");
      } catch {
        // Ignore close errors during teardown.
      }
      this._ws = null;
    }
  }

  /** @param {Record<string, unknown>} event */
  sendEvent(event) {
    if (!this._ws || this._ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    this._seq += 1;
    const envelope = buildWsEnvelope(this._seq, event);
    this._ws.send(JSON.stringify(envelope));
    return true;
  }

  /** @param {string} text @param {"hud_pill" | "cli"} [source] */
  sendTypedCommand(text, source = "hud_pill") {
    return this.sendEvent(createTypedCommandEvent(text, source));
  }

  /** @param {string} actionId @param {"approve" | "veto" | "cancel"} decision */
  sendConfirmDecision(actionId, decision) {
    return this.sendEvent(createConfirmDecisionEvent(actionId, decision));
  }

  /** @param {"user_click" | "hotkey" | "double_esc" | "mouse_override" | "double_clap"} reason */
  sendAbortRequest(reason) {
    return this.sendEvent(createAbortRequestEvent(reason));
  }

  /** @param {boolean} focused */
  sendHudFocusChanged(focused) {
    return this.sendEvent(createHudFocusChangedEvent(focused));
  }

  /** @param {"dry_run" | "background" | "drive" | "guide"} mode @param {string | null} [scopedApp] */
  sendSetMode(mode, scopedApp = null) {
    return this.sendEvent(createSetModeEvent(mode, scopedApp));
  }

  /** @param {"arm" | "ptt_release" | "toggle" | "cancel"} action */
  sendVoiceTrigger(action) {
    return this.sendEvent(createVoiceTriggerEvent(action));
  }

  /** Allow local preview harnesses or devtools to replay a strict WsEnvelope. */
  injectEnvelope(envelope) {
    if (!envelope || envelope.protocol_version !== PROTOCOL_VERSION || !envelope.event?.type) {
      return false;
    }
    this.onEvent(envelope.event, envelope);
    return true;
  }

  _setupTauriAndWindowListeners() {
    if (!this.trackWindowFocus || !globalThis.window) return;

    globalThis.window.addEventListener("focus", this._boundFocus);
    globalThis.window.addEventListener("blur", this._boundBlur);

    const tauriListen = globalThis.window.__TAURI__?.event?.listen;
    if (typeof tauriListen === "function") {
      Promise.resolve(
        tauriListen("hud-resign-key", () => {
          this.sendHudFocusChanged(false);
          this.onHudResignKey();
        }),
      )
        .then((unlisten) => {
          if (this._destroyed && typeof unlisten === "function") {
            unlisten();
          } else if (typeof unlisten === "function") {
            this._unlistenResignKey = unlisten;
          }
        })
        .catch(() => {
          // Non-fatal outside Tauri event capability.
        });
    }
  }

  async _connect() {
    if (this._destroyed) return;
    this.onStatus("connecting");

    const handshake = await resolveWsHandshake();
    if (this._destroyed) return;
    if (!handshake) {
      this.onStatus("standalone", "No WS handshake found (provide ?ws_url=&token=)");
      this._scheduleReconnect(2000);
      return;
    }

    let ws;
    try {
      ws = new WebSocket(handshake.wsUrl);
    } catch {
      this.onStatus("disconnected", "WebSocket constructor failed");
      this._scheduleReconnect();
      return;
    }

    this._ws = ws;

    ws.addEventListener("open", () => {
      if (this._destroyed || this._ws !== ws) return;
      this._reconnectAttempt = 0;
      this.onStatus("connected", handshake.via);
    });

    ws.addEventListener("message", (msg) => {
      if (this._destroyed || typeof msg.data !== "string") return;
      try {
        const envelope = JSON.parse(msg.data);
        if (
          envelope &&
          envelope.protocol_version === PROTOCOL_VERSION &&
          envelope.event &&
          typeof envelope.event.type === "string"
        ) {
          this.onEvent(envelope.event, envelope);
        }
      } catch {
        // Ignore malformed non-JSON frames.
      }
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
    const expDelay = Math.min(
      DEFAULT_RECONNECT_MAX_MS,
      DEFAULT_RECONNECT_BASE_MS * 2 ** Math.min(this._reconnectAttempt, 6),
    );
    const jitter = Math.round(Math.random() * 120);
    const delayMs = explicitDelayMs ?? expDelay + jitter;
    this._reconnectAttempt += 1;

    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      void this._connect();
    }, delayMs);
  }
}
