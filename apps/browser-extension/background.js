// OpenDive Turbo Browser Bridge (Manifest V3, 127.0.0.1 loopback only, zero telemetry).
// Authenticates via 256-bit pairing token (auth_hello/auth_ack), enforces extension-side
// Blindfold before any DOM read/mutation, and keeps MV3 alive via chrome.alarms + WS pings.

if (typeof importScripts === "function") {
  importScripts("dom_pin.js");
}

const DEFAULT_BRIDGE_PORT = 18766;
const KEEPALIVE_MS = 20_000;
const RECONNECT_MS = 3_000;
const UNAUTHORIZED_BACKOFF_MS = 15_000;
const WS_CLOSE_UNAUTHORIZED = 4401;
const STORAGE_TOKEN_KEY = "opendive_pairing_token";
const STORAGE_PORT_KEY = "opendive_bridge_port";
const SESSION_BLINDFOLD_KEY = "opendive_blindfold_policy";

const domPin = globalThis.OpenDiveDomPin;
let ws = null;
let authenticated = false;
let keepaliveTimer = null;
let reconnectTimer = null;
let activeBlindfoldPolicy = domPin.normalizeBlindfoldPolicy(null);

class BlindfoldBlockedError extends Error {
  constructor(reason, tab) {
    super(reason || "Blocked by extension blindfold");
    this.name = "BlindfoldBlockedError";
    this.code = "blindfold_blocked";
    this.tab = tab || null;
  }
}

function tabMeta(tab) {
  if (!tab) return { url: "", title: "", incognito: false };
  return {
    id: tab.id ?? null,
    url: String(tab.url || ""),
    title: String(tab.title || ""),
    incognito: Boolean(tab.incognito),
  };
}

async function loadPairingConfig() {
  try {
    const stored = await chrome.storage.local.get([STORAGE_TOKEN_KEY, STORAGE_PORT_KEY]);
    const token = typeof stored?.[STORAGE_TOKEN_KEY] === "string" ? stored[STORAGE_TOKEN_KEY].trim() : "";
    const rawPort = Number(stored?.[STORAGE_PORT_KEY]);
    const port = Number.isInteger(rawPort) && rawPort > 0 && rawPort <= 65535 ? rawPort : DEFAULT_BRIDGE_PORT;
    return { token, port };
  } catch {
    return { token: "", port: DEFAULT_BRIDGE_PORT };
  }
}

async function cacheBlindfoldPolicy(policy) {
  activeBlindfoldPolicy = domPin.normalizeBlindfoldPolicy(policy);
  try {
    if (chrome.storage?.session) {
      await chrome.storage.session.set({ [SESSION_BLINDFOLD_KEY]: activeBlindfoldPolicy });
    }
  } catch {
    // In-memory policy remains active even if session storage is unavailable.
  }
}

async function hydrateBlindfoldPolicy() {
  try {
    if (chrome.storage?.session) {
      const stored = await chrome.storage.session.get(SESSION_BLINDFOLD_KEY);
      if (stored?.[SESSION_BLINDFOLD_KEY]) {
        activeBlindfoldPolicy = domPin.normalizeBlindfoldPolicy(stored[SESSION_BLINDFOLD_KEY]);
      }
    }
  } catch {
    // Keep fail-closed default policy.
  }
}

function assertTabAllowed(tab) {
  const verdict = domPin.checkTabBlindfold(tab, activeBlindfoldPolicy);
  if (verdict.blocked) {
    throw new BlindfoldBlockedError(verdict.reason, tabMeta(tab));
  }
}

async function getActiveTab({ allowBlindfolded = false } = {}) {
  const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (!tabs.length || !tabs[0].id) throw new Error("No active browser tab");
  const tab = tabs[0];
  if (!allowBlindfolded) assertTabAllowed(tab);
  return tab;
}

async function runInActiveTab(func, args = []) {
  const tab = await getActiveTab();
  const [res] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func, args });
  return { result: res?.result, documentId: res?.documentId || null, tab: tabMeta(tab) };
}

async function handleRpc(method, params) {
  if (method === "get_active_tab") {
    const tab = await getActiveTab({ allowBlindfolded: true });
    const verdict = domPin.checkTabBlindfold(tab, activeBlindfoldPolicy);
    return {
      ...tabMeta(tab),
      blindfold_blocked: verdict.blocked,
      blindfold_reason: verdict.reason,
    };
  }
  if (method === "list_tabs") {
    const tabs = await chrome.tabs.query({});
    return tabs.map((t) => {
      const verdict = domPin.checkTabBlindfold(t, activeBlindfoldPolicy);
      return {
        id: t.id,
        title: verdict.blocked ? "[redacted]" : t.title || "",
        url: verdict.blocked ? "" : t.url || "",
        active: Boolean(t.active),
        incognito: Boolean(t.incognito),
        blindfold_blocked: verdict.blocked,
      };
    });
  }
  if (method === "focus_tab") {
    const q = String(params.query || "").trim().toLowerCase();
    const tabs = await chrome.tabs.query({});
    const hit = tabs.find(
      (t) => (t.title || "").toLowerCase().includes(q) || (t.url || "").toLowerCase().includes(q),
    );
    if (!hit || !hit.id) return { focused: false, reason: "no_matching_tab" };
    assertTabAllowed(hit);
    await chrome.tabs.update(hit.id, { active: true });
    if (hit.windowId) await chrome.windows.update(hit.windowId, { focused: true });
    return { focused: true, title: hit.title || "", url: hit.url || "", tab: tabMeta(hit) };
  }
  if (method === "open_url") {
    const url = String(params.url || "").trim();
    if (!/^https?:\/\//i.test(url)) throw new Error("Only http/https URLs allowed");
    assertTabAllowed({ url, title: "", incognito: false });
    const tab = await chrome.tabs.create({ url, active: true });
    return { opened: true, id: tab.id, url, tab: tabMeta(tab) };
  }
  if (method === "dom_snapshot") {
    const { result, documentId, tab } = await runInActiveTab(() => {
      const sel = "a, button, input, textarea, select, [contenteditable='true'], [role='button'], [role='link'], ytd-video-renderer a#video-title, ytd-rich-item-renderer a#video-title-link";
      const out = [];
      for (const el of document.querySelectorAll(sel)) {
        if (out.length >= 60) break;
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > window.innerHeight) continue;
        const label = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("placeholder") || "").trim().replace(/\s+/g, " ").slice(0, 120);
        if (!label) continue;
        out.push({ ref: `#${out.length + 1}`, tag: el.tagName.toLowerCase(), text: label, href: el.getAttribute("href") || "", rect: { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) } });
      }
      return out;
    });
    return { url: tab.url, title: tab.title, documentId, tab, elements: result || [] };
  }
  if (method === "click_text") {
    const query = String(params.query || "").trim().toLowerCase();
    const { result, documentId, tab } = await runInActiveTab((q) => {
      const sel = "a, button, [role='button'], [role='link'], ytd-video-renderer a#video-title, ytd-rich-item-renderer a#video-title-link";
      const words = q.split(/\s+/).filter((w) => w.length > 1);
      let best = null, bestScore = 0;
      for (const el of document.querySelectorAll(sel)) {
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > window.innerHeight) continue;
        const txt = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("title") || "").trim().toLowerCase();
        if (!txt) continue;
        const score = txt.includes(q) ? 100 : words.filter((w) => txt.includes(w)).length * 20;
        if (score > bestScore) {
          bestScore = score;
          best = { el, txt: txt.slice(0, 100), rect: { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) } };
        }
      }
      if (!best || bestScore < 20) return { clicked: false, reason: "not_found" };
      best.el.scrollIntoView({ behavior: "instant", block: "center" });
      best.el.click();
      return { clicked: true, label: best.txt, rect: best.rect };
    }, [query]);
    return { ...(result || { clicked: false }), documentId, tab };
  }
  if (method === "type_text" || method === "insert_text") {
    const { result, documentId, tab } = await runInActiveTab(domPin.domTypeTextInPage, [params || {}]);
    if (result?.code === "blindfold_blocked") {
      throw new BlindfoldBlockedError(result.reason || "Password field blocked by blindfold", tab);
    }
    return { ...(result || { ok: false, error: "type_text_failed" }), documentId, tab };
  }
  if (method === "scroll_page") {
    const dir = String(params.direction || "down").toLowerCase();
    const amount = Number(params.amount || 600);
    const { result, documentId, tab } = await runInActiveTab(
      (d, amt) => {
        const dy = d === "up" ? -Math.abs(amt) : Math.abs(amt);
        window.scrollBy({ top: dy, behavior: "smooth" });
        return { scrolled: true, dy };
      },
      [dir, amount],
    );
    return { ...(result || { scrolled: false }), documentId, tab };
  }
  if (method === "youtube_action") {
    const action = String(params.action || "").toLowerCase();
    const { result, documentId, tab } = await runInActiveTab(
      (act) => {
        if (act === "scroll_comments") {
          const c = document.querySelector("ytd-comments#comments, #comments");
          if (c) {
            c.scrollIntoView({ behavior: "smooth", block: "start" });
            return { ok: true, detail: "Scrolled to comments" };
          }
          window.scrollBy({ top: 700, behavior: "smooth" });
          return { ok: true, detail: "Scrolled down toward comments" };
        }
        if (act === "copy_description") {
          const expand = document.querySelector("tp-yt-paper-button#expand, #description-inline-expander #expand");
          if (expand) expand.click();
          const desc = document.querySelector("#description-inline-expander, ytd-text-inline-expander, #description");
          const text = (desc?.innerText || "").trim();
          return { ok: Boolean(text), text: text.slice(0, 4000) };
        }
        return { ok: false, detail: `Unsupported youtube_action: ${act}` };
      },
      [action],
    );
    return { ...(result || { ok: false }), documentId, tab };
  }
  throw new Error(`Unknown RPC method: ${method}`);
}

function startKeepalive() {
  clearInterval(keepaliveTimer);
  keepaliveTimer = setInterval(() => {
    if (ws && ws.readyState === WebSocket.OPEN && authenticated) {
      ws.send(JSON.stringify({ type: "ping", ts: Date.now() }));
    }
  }, KEEPALIVE_MS);
}

function scheduleReconnect(delayMs = RECONNECT_MS) {
  clearTimeout(reconnectTimer);
  reconnectTimer = setTimeout(() => void connectBridge(), delayMs);
}

async function connectBridge() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  await hydrateBlindfoldPolicy();
  const { token, port } = await loadPairingConfig();
  if (!token) {
    scheduleReconnect(UNAUTHORIZED_BACKOFF_MS);
    return;
  }

  authenticated = false;
  try {
    ws = new WebSocket(`ws://127.0.0.1:${port}/browser`);
  } catch {
    scheduleReconnect();
    return;
  }

  ws.onopen = () => {
    ws?.send(JSON.stringify({ type: "auth_hello", token, agent: "opendive-mv3", version: "0.2.0", extension_id: chrome.runtime?.id || "" }));
  };

  ws.onmessage = async (event) => {
    let msg;
    try {
      msg = JSON.parse(String(event.data));
    } catch {
      return;
    }
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "auth_ack") {
      if (msg.ok) {
        authenticated = true;
        if (msg.blindfold) await cacheBlindfoldPolicy(msg.blindfold);
        startKeepalive();
      } else {
        ws?.close(WS_CLOSE_UNAUTHORIZED, "auth_ack_rejected");
      }
      return;
    }
    if (msg.type === "blindfold_policy" && msg.blindfold) {
      await cacheBlindfoldPolicy(msg.blindfold);
      return;
    }
    if (msg.type === "pong") return;
    if (!authenticated || !msg.id || !msg.method) return;

    try {
      const result = await handleRpc(msg.method, msg.params || {});
      ws?.send(JSON.stringify({ id: msg.id, ok: true, result }));
    } catch (err) {
      const isBlindfold = err instanceof BlindfoldBlockedError || err?.code === "blindfold_blocked";
      ws?.send(
        JSON.stringify({
          id: msg.id,
          ok: false,
          error: isBlindfold ? "blindfold_blocked" : String(err?.message || err),
          code: isBlindfold ? "blindfold_blocked" : "rpc_error",
          detail: String(err?.message || err),
          tab: err?.tab || null,
        }),
      );
    }
  };

  ws.onclose = (ev) => {
    clearInterval(keepaliveTimer);
    authenticated = false;
    ws = null;
    scheduleReconnect(ev?.code === WS_CLOSE_UNAUTHORIZED ? UNAUTHORIZED_BACKOFF_MS : RECONNECT_MS);
  };
  ws.onerror = () => {
    try {
      ws?.close();
    } catch {
      // Ignore close error.
    }
  };
}

chrome.storage?.onChanged?.addListener((changes, areaName) => {
  if (areaName === "local" && (changes[STORAGE_TOKEN_KEY] || changes[STORAGE_PORT_KEY])) {
    try {
      ws?.close();
    } catch {
      // Ignore close error.
    }
    void connectBridge();
  }
});

chrome.runtime?.onMessage?.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "set_pairing_token" && typeof msg.token === "string") {
    chrome.storage.local
      .set({ [STORAGE_TOKEN_KEY]: msg.token.trim() })
      .then(() => {
        void connectBridge();
        sendResponse({ ok: true });
      })
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }
  return false;
});

chrome.alarms.create("opendive-keepalive", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(() => void connectBridge());
chrome.runtime.onStartup.addListener(() => void connectBridge());
chrome.runtime.onInstalled.addListener(() => void connectBridge());
void connectBridge();
