// OpenDive Turbo Browser Bridge (Manifest V3, 127.0.0.1 loopback only, zero telemetry).
// Authenticates via 256-bit pairing token, enforces extension-side Blindfold, and pins
// mutating RPCs to Chromium's (windowId, tabId, frameId, documentId, origin, href, domRevision).

if (typeof importScripts === "function") importScripts("dom_pin.js", "dom_map.js", "state_trigger.js");
else if (typeof require === "function") {
  if (!globalThis.OpenDiveDomPin) globalThis.OpenDiveDomPin = require("./dom_pin.js");
  if (!globalThis.OpenDiveDomMap) globalThis.OpenDiveDomMap = require("./dom_map.js");
  if (!globalThis.OpenDiveStateTrigger) globalThis.OpenDiveStateTrigger = require("./state_trigger.js");
}

const DEFAULT_BRIDGE_PORT = 18766;
const KEEPALIVE_MS = 20_000, RECONNECT_MS = 3_000, UNAUTHORIZED_BACKOFF_MS = 15_000, WS_CLOSE_UNAUTHORIZED = 4401;
const STORAGE_TOKEN_KEY = "opendive_pairing_token", STORAGE_PORT_KEY = "opendive_bridge_port", SESSION_BLINDFOLD_KEY = "opendive_blindfold_policy";

const domPin = globalThis.OpenDiveDomPin, domMap = globalThis.OpenDiveDomMap, stateTrigger = globalThis.OpenDiveStateTrigger;
let ws = null, authenticated = false, keepaliveTimer = null, reconnectTimer = null;
let activeBlindfoldPolicy = domPin.normalizeBlindfoldPolicy(null);

class BlindfoldBlockedError extends Error {
  constructor(reason, tab) {
    super(reason || "Blocked by extension blindfold");
    this.name = "BlindfoldBlockedError"; this.code = "blindfold_blocked"; this.tab = tab || null;
  }
}

const safeOrigin = (u) => { try { return new URL(String(u || "")).origin; } catch { return ""; } };
const tabMeta = (tab) => (!tab ? { id: null, windowId: null, url: "", title: "", incognito: false } : {
  id: tab.id ?? null, windowId: tab.windowId ?? null, url: String(tab.url || ""), title: String(tab.title || ""), incognito: Boolean(tab.incognito),
});

function normalizePin(raw) {
  if (!raw || typeof raw !== "object") return null;
  const tabId = raw.tabId ?? raw.tab_id;
  if (!Number.isInteger(tabId)) return null;
  const windowId = raw.windowId ?? raw.window_id, frameId = raw.frameId ?? raw.frame_id, domRevision = raw.domRevision ?? raw.dom_revision;
  const docId = raw.documentId ?? raw.document_id;
  return {
    windowId: Number.isInteger(windowId) ? windowId : null, tabId, frameId: Number.isInteger(frameId) ? frameId : 0,
    documentId: typeof docId === "string" ? docId : "", origin: typeof raw.origin === "string" ? raw.origin : "",
    href: typeof raw.href === "string" ? raw.href : "", domRevision: Number.isInteger(domRevision) ? domRevision : null,
    strictRevision: raw.strictRevision !== false && raw.strict_revision !== false,
    maxRevisionDrift: raw.maxRevisionDrift ?? raw.max_revision_drift ?? 0,
    elementFingerprint: raw.elementFingerprint ?? raw.element_fingerprint ?? null,
    selector: typeof raw.selector === "string" ? raw.selector : "",
  };
}

function buildPin(tab, execRes, pageMeta) {
  const href = String(pageMeta?.href || tab?.url || "");
  return { windowId: tab?.windowId ?? null, tabId: tab?.id ?? null, frameId: Number.isInteger(execRes?.frameId) ? execRes.frameId : 0, documentId: execRes?.documentId || null, origin: String(pageMeta?.origin || safeOrigin(href)), href, domRevision: Number.isInteger(pageMeta?.domRevision) && pageMeta.domRevision >= 1 ? pageMeta.domRevision : 1 };
}

async function loadPairingConfig() {
  try {
    const stored = await chrome.storage.local.get([STORAGE_TOKEN_KEY, STORAGE_PORT_KEY]);
    const token = typeof stored?.[STORAGE_TOKEN_KEY] === "string" ? stored[STORAGE_TOKEN_KEY].trim() : "";
    const rawPort = Number(stored?.[STORAGE_PORT_KEY]);
    return { token, port: Number.isInteger(rawPort) && rawPort > 0 && rawPort <= 65535 ? rawPort : DEFAULT_BRIDGE_PORT };
  } catch { return { token: "", port: DEFAULT_BRIDGE_PORT }; }
}

async function cacheBlindfoldPolicy(policy) {
  activeBlindfoldPolicy = domPin.normalizeBlindfoldPolicy(policy);
  try { if (chrome.storage?.session) await chrome.storage.session.set({ [SESSION_BLINDFOLD_KEY]: activeBlindfoldPolicy }); } catch { /* keep in-memory */ }
}

async function hydrateBlindfoldPolicy() {
  try {
    const stored = chrome.storage?.session ? await chrome.storage.session.get(SESSION_BLINDFOLD_KEY) : null;
    if (stored?.[SESSION_BLINDFOLD_KEY]) activeBlindfoldPolicy = domPin.normalizeBlindfoldPolicy(stored[SESSION_BLINDFOLD_KEY]);
  } catch { /* keep fail-closed default */ }
}

function assertTabAllowed(tab) {
  const verdict = domPin.checkTabBlindfold(tab, activeBlindfoldPolicy);
  if (verdict.blocked) throw new BlindfoldBlockedError(verdict.reason, tabMeta(tab));
}

async function getActiveTab({ allowBlindfolded = false } = {}) {
  const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (!tabs.length || !tabs[0].id) throw new Error("No active browser tab");
  if (!allowBlindfolded) assertTabAllowed(tabs[0]);
  return tabs[0];
}

async function resolvePinnedTab(pin) {
  let tab = null;
  try { tab = await chrome.tabs.get(pin.tabId); }
  catch { return { failure: { ok: false, errorCode: "target_stale", error: "tab_discarded_or_frozen", detail: "Pinned tab no longer exists" } }; }
  if (!tab || !tab.id || tab.discarded || tab.frozen) {
    return { failure: { ok: false, errorCode: "target_stale", error: "tab_discarded_or_frozen", detail: "Pinned tab is discarded, frozen, or closed", tab: tabMeta(tab) } };
  }
  if (pin.windowId != null && tab.windowId != null && tab.windowId !== pin.windowId) {
    return { failure: { ok: false, errorCode: "tab_identity_changed", error: "window_mismatch", detail: "Pinned tab windowId changed", tab: tabMeta(tab) } };
  }
  assertTabAllowed(tab);
  if (pin.origin && tab.url && safeOrigin(tab.url) && safeOrigin(tab.url) !== pin.origin) {
    return { failure: { ok: false, errorCode: "tab_identity_changed", error: "origin_mismatch", detail: "Pinned tab navigated to a different origin", tab: tabMeta(tab) } };
  }
  return { tab };
}

async function runInTab(func, args = [], rawPin = null, explicitTabId = null) {
  if (rawPin != null) {
    const pin = normalizePin(rawPin);
    if (!pin) return { failure: { ok: false, errorCode: "tab_identity_changed", error: "invalid_pin", detail: "Pin requires integer tabId" } };
    const resolved = await resolvePinnedTab(pin);
    if (resolved.failure) return { failure: resolved.failure };
    const tab = resolved.tab;
    const target = pin.documentId ? { tabId: tab.id, documentIds: [pin.documentId] } : { tabId: tab.id };
    let verifyRes;
    try {
      [verifyRes] = await chrome.scripting.executeScript({ target, func: domPin.verifyPinnedDocumentInPage, args: [pin] });
    } catch (err) {
      let fresh = tab;
      try { fresh = (await chrome.tabs.get(pin.tabId)) || tab; } catch { /* gone */ }
      const originChanged = Boolean(pin.origin && fresh?.url && safeOrigin(fresh.url) && safeOrigin(fresh.url) !== pin.origin);
      return { failure: { ok: false, errorCode: originChanged ? "tab_identity_changed" : "target_stale", error: originChanged ? "origin_mismatch" : "document_id_mismatch", detail: String(err?.message || err), tab: tabMeta(fresh) } };
    }
    const check = verifyRes?.result;
    if (!check || check.ok !== true) {
      return { failure: { ok: false, errorCode: check?.errorCode || "target_stale", error: check?.detail || "document_stale", detail: check?.detail || "Pinned document verification failed", current: check?.current || null, tab: tabMeta(tab) } };
    }
    let execRes;
    try { [execRes] = await chrome.scripting.executeScript({ target, func, args }); }
    catch (err) { return { failure: { ok: false, errorCode: "target_stale", error: "document_id_mismatch", detail: String(err?.message || err), tab: tabMeta(tab) } }; }
    const res = execRes?.result;
    if (res && res.ok === false && (res.errorCode === "target_stale" || res.errorCode === "tab_identity_changed")) {
      return { failure: { ...res, tab: tabMeta(tab) } };
    }
    return { result: res, documentId: execRes?.documentId || pin.documentId || null, frameId: execRes?.frameId ?? pin.frameId ?? 0, pin: buildPin(tab, execRes, check.current), tab: tabMeta(tab) };
  }
  const tab = Number.isInteger(explicitTabId) ? await chrome.tabs.get(explicitTabId) : await getActiveTab();
  assertTabAllowed(tab);
  const [res] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func, args });
  return { result: res?.result, documentId: res?.documentId || null, frameId: res?.frameId ?? 0, tab: tabMeta(tab) };
}

async function handleRpc(method, params = {}) {
  if (method === "get_active_tab") {
    const tab = await getActiveTab({ allowBlindfolded: true });
    const verdict = domPin.checkTabBlindfold(tab, activeBlindfoldPolicy);
    return { ...tabMeta(tab), blindfold_blocked: verdict.blocked, blindfold_reason: verdict.reason };
  }
  if (method === "list_tabs") {
    const safeTabs = (await chrome.tabs.query({})).filter((t) => !t.incognito && !domPin.checkTabBlindfold(t, activeBlindfoldPolicy).blocked);
    return { tabs: safeTabs.map((t) => ({ id: t.id, windowId: t.windowId ?? null, active: Boolean(t.active), title: String(t.title || ""), url: String(t.url || "") })) };
  }
  if (method === "close_other_tabs") {
    const q = String(params.keep_query || "").trim().toLowerCase();
    const tabs = await chrome.tabs.query({ currentWindow: true });
    const keptTabs = q ? tabs.filter((t) => (t.title || "").toLowerCase().includes(q) || (t.url || "").toLowerCase().includes(q)) : tabs.filter((t) => t.active);
    if (!keptTabs.length) return { ok: false, closed: 0, error: "no_matching_tab" };
    const keptIds = new Set(keptTabs.map((t) => t.id));
    const idsToClose = tabs.filter((t) => t.id != null && !keptIds.has(t.id)).map((t) => t.id);
    if (idsToClose.length) await chrome.tabs.remove(idsToClose);
    const keep = keptTabs[0];
    if (keep.id != null && chrome.tabs.update) await chrome.tabs.update(keep.id, { active: true });
    if (keep.windowId && chrome.windows?.update) {
      const win = chrome.windows.get ? await chrome.windows.get(keep.windowId).catch(() => null) : null;
      await chrome.windows.update(keep.windowId, win?.state === "minimized" ? { focused: true, state: "normal" } : { focused: true });
    }
    return { ok: true, closed: idsToClose.length, kept: keep.title || "" };
  }
  if (method === "focus_tab") {
    const allTabs = await chrome.tabs.query({});
    let hit = Number.isInteger(params.tabId) ? (allTabs.find((t) => t.id === params.tabId) || null) : null;
    if (!hit && (params.direction === "next" || params.direction === "prev")) {
      const curWinTabs = await chrome.tabs.query({ currentWindow: true });
      const pool = curWinTabs.length >= 2 ? curWinTabs : allTabs;
      if (pool.length >= 2) {
        const curIdx = Math.max(0, pool.findIndex((t) => t.active));
        hit = pool[(curIdx + (params.direction === "prev" ? -1 : 1) + pool.length) % pool.length];
      }
    }
    if (!hit) {
      const q = String(params.query || "").trim().toLowerCase();
      const matches = allTabs.filter((t) => !q || (t.title || "").toLowerCase().includes(q) || (t.url || "").toLowerCase().includes(q));
      const preferOther = Boolean(params.prefer_other) || (matches.length > 1 && matches.some((t) => t.active));
      hit = (preferOther ? matches.find((t) => !t.active) : null) || matches[0] || null;
    }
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
    const wantActive = params.active !== false;
    if (params.new_window && chrome.windows?.create) {
      const winOpts = { url, focused: wantActive };
      if (params.bounds && typeof params.bounds === "object") {
        for (const k of ["left", "top", "width", "height"]) {
          if (Number.isInteger(params.bounds[k])) winOpts[k] = params.bounds[k];
        }
      }
      const win = await chrome.windows.create(winOpts);
      const tab = Array.isArray(win?.tabs) && win.tabs.length ? win.tabs[0] : { id: null, windowId: win?.id ?? null, url, title: "" };
      return { opened: true, id: tab.id, windowId: win?.id ?? tab.windowId ?? null, url, tab: tabMeta(tab) };
    }
    const tab = await chrome.tabs.create({ url, active: wantActive });
    if (wantActive && tab.windowId) {
      const win = await chrome.windows.get(tab.windowId).catch(() => null);
      await chrome.windows.update(tab.windowId, win?.state === "minimized" ? { focused: true, state: "normal" } : { focused: true });
    }
    return { opened: true, id: tab.id, url, tab: tabMeta(tab) };
  }
  if (method === "dom_snapshot") {
    const tab = Number.isInteger(params.tabId) ? await chrome.tabs.get(params.tabId) : await getActiveTab();
    assertTabAllowed(tab);
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: domPin.installDomRevisionObserver });
    const [execRes] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func: domMap.captureDomMapInPage, args: [params || {}] });
    const payload = execRes?.result || { elements: [], compact_map: "", scroll_containers: [], webmcp_tools: [], origin: safeOrigin(tab.url), href: tab.url || "", domRevision: 1 };
    const pin = buildPin(tab, execRes, payload);
    return {
      url: tab.url, title: tab.title, documentId: pin.documentId, frameId: pin.frameId, domRevision: pin.domRevision, pin, tab: tabMeta(tab),
      elements: payload.elements || [], compact_map: payload.compact_map || "", scroll_containers: payload.scroll_containers || [], webmcp_tools: payload.webmcp_tools || [],
    };
  }
  if (method === "click_text") {
    const query = String(params.query || "").trim().toLowerCase();
    const ref = params.ref != null ? String(params.ref).trim() : "";
    const fp = params.pin?.elementFingerprint ?? params.pin?.element_fingerprint ?? null;
    const tid = Number.isInteger(params.tabId) ? params.tabId : (Number.isInteger(params.tab_id) ? params.tab_id : null);
    const clickOpts = { allowDestructive: Boolean(params.allowDestructive ?? params.allow_destructive) };
    const run = await runInTab(domMap.clickInteractiveInPage, [query, fp, ref, clickOpts], params.pin ?? null, tid);
    if (run.failure) return run.failure;
    return { ...(run.result || { clicked: false }), documentId: run.documentId, frameId: run.frameId, pin: run.pin || null, tab: run.tab };
  }
  if (method === "type_text" || method === "insert_text") {
    const tid = Number.isInteger(params.tabId) ? params.tabId : (Number.isInteger(params.tab_id) ? params.tab_id : null);
    const run = await runInTab(domPin.domTypeTextInPage, [params || {}], params.pin ?? null, tid);
    if (run.failure) return run.failure;
    if (run.result?.code === "blindfold_blocked") throw new BlindfoldBlockedError(run.result.reason || "Password field blocked by blindfold", run.tab);
    return { ...(run.result || { ok: false, error: "type_text_failed" }), documentId: run.documentId, frameId: run.frameId, pin: run.pin || null, tab: run.tab };
  }
  if (method === "scroll_page") {
    const dir = String(params.direction || "down").toLowerCase(), amount = Number(params.amount || 600);
    const tid = Number.isInteger(params.tabId) ? params.tabId : (Number.isInteger(params.tab_id) ? params.tab_id : null);
    const run = await runInTab((d, amt) => {
      const dy = d === "up" ? -Math.abs(amt) : Math.abs(amt);
      window.scrollBy({ top: dy, behavior: "smooth" });
      return { scrolled: true, dy };
    }, [dir, amount], params.pin ?? null, tid);
    if (run.failure) return run.failure;
    return { ...(run.result || { scrolled: false }), documentId: run.documentId, frameId: run.frameId, pin: run.pin || null, tab: run.tab };
  }
  if (method === "youtube_action") {
    const action = String(params.action || "").toLowerCase();
    const run = await runInTab((act) => {
      if (act === "scroll_comments") {
        const c = document.querySelector("ytd-comments#comments, #comments");
        if (c) { c.scrollIntoView({ behavior: "smooth", block: "start" }); return { ok: true, detail: "Scrolled to comments" }; }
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
    }, [action], params.pin ?? null);
    if (run.failure) return run.failure;
    return { ...(run.result || { ok: false }), documentId: run.documentId, frameId: run.frameId, pin: run.pin || null, tab: run.tab };
  }
  if (method === "render_lens_highlights") {
    const items = Array.isArray(params.items) ? params.items : [];
    const run = await runInTab(domPin.renderAnchoredHighlightsInPage, [items, params.pin ?? null], params.pin ?? null);
    if (run.failure) return run.failure;
    return { ...(run.result || { ok: false, count: 0 }), documentId: run.documentId, frameId: run.frameId, pin: run.pin || null, tab: run.tab };
  }
  if (method === "clear_lens_highlights") {
    const run = await runInTab(domPin.clearAnchoredHighlightsInPage, [], params.pin ?? null);
    if (run.failure) return run.failure;
    return { ...(run.result || { ok: true, cleared: true }), tab: run.tab };
  }
  throw new Error(`Unknown RPC method: ${method}`);
}

function startKeepalive() {
  clearInterval(keepaliveTimer);
  keepaliveTimer = setInterval(() => { if (ws && ws.readyState === WebSocket.OPEN && authenticated) ws.send(JSON.stringify({ type: "ping", ts: Date.now() })); }, KEEPALIVE_MS);
}
function scheduleReconnect(delayMs = RECONNECT_MS) { clearTimeout(reconnectTimer); reconnectTimer = setTimeout(() => void connectBridge(), delayMs); }

async function connectBridge() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  await hydrateBlindfoldPolicy();
  const { token, port } = await loadPairingConfig();
  if (!token) { scheduleReconnect(UNAUTHORIZED_BACKOFF_MS); return; }
  authenticated = false;
  try { ws = new WebSocket(`ws://127.0.0.1:${port}/browser`); } catch { scheduleReconnect(); return; }
  ws.onopen = () => { ws?.send(JSON.stringify({ type: "auth_hello", token, agent: "opendive-mv3", version: "0.3.0", extension_id: chrome.runtime?.id || "" })); };
  ws.onmessage = async (event) => {
    let msg;
    try { msg = JSON.parse(String(event.data)); } catch { return; }
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "auth_ack") {
      if (msg.ok) { authenticated = true; if (msg.blindfold) await cacheBlindfoldPolicy(msg.blindfold); startKeepalive(); }
      else ws?.close(WS_CLOSE_UNAUTHORIZED, "auth_ack_rejected");
      return;
    }
    if (msg.type === "blindfold_policy" && msg.blindfold) { await cacheBlindfoldPolicy(msg.blindfold); return; }
    if (msg.type === "pong" || !authenticated || !msg.id || !msg.method) return;
    try {
      const result = await handleRpc(msg.method, msg.params || {});
      ws?.send(JSON.stringify({ id: msg.id, ok: true, result }));
    } catch (err) {
      const isBf = err instanceof BlindfoldBlockedError || err?.code === "blindfold_blocked";
      ws?.send(JSON.stringify({ id: msg.id, ok: false, error: isBf ? "blindfold_blocked" : String(err?.message || err), code: isBf ? "blindfold_blocked" : "rpc_error", detail: String(err?.message || err), tab: err?.tab || null }));
    }
  };
  ws.onclose = (ev) => { clearInterval(keepaliveTimer); authenticated = false; ws = null; scheduleReconnect(ev?.code === WS_CLOSE_UNAUTHORIZED ? UNAUTHORIZED_BACKOFF_MS : RECONNECT_MS); };
  ws.onerror = () => { try { ws?.close(); } catch { /* ignore */ } };
}

async function getBridgeStatus() {
  const { token, port } = await loadPairingConfig();
  const connected = Boolean(ws && typeof WebSocket !== "undefined" && ws.readyState === WebSocket.OPEN);
  return { ok: true, connected, authenticated: Boolean(authenticated), hasToken: Boolean(token), extensionId: globalThis.chrome?.runtime?.id || "", port, blindfold: activeBlindfoldPolicy };
}

async function handleRuntimeMessage(msg) {
  if (!msg || typeof msg !== "object") return { ok: false, error: "invalid_message" };
  if (msg.type === "get_status") return await getBridgeStatus();
  if (msg.type === "set_pairing_token" && typeof msg.token === "string") {
    await chrome.storage.local.set({ [STORAGE_TOKEN_KEY]: msg.token.trim() });
    try { ws?.close(); } catch { /* ignore */ }
    ws = null; authenticated = false; void connectBridge();
    return { ok: true };
  }
  if (msg.type === "reconnect") {
    try { ws?.close(); } catch { /* ignore */ }
    ws = null; authenticated = false; void connectBridge();
    return { ok: true };
  }
  return null;
}

function emitBrowserStateTrigger(payload) {
  if (!payload || !ws || typeof WebSocket === "undefined" || ws.readyState !== WebSocket.OPEN || !authenticated) return false;
  try { ws.send(JSON.stringify(payload)); return true; } catch { return false; }
}

if (typeof chrome !== "undefined") {
  stateTrigger?.attachStateTriggerListeners?.(chrome, emitBrowserStateTrigger);
  chrome.storage?.onChanged?.addListener((changes, areaName) => {
    if (areaName === "local" && (changes[STORAGE_TOKEN_KEY] || changes[STORAGE_PORT_KEY])) {
      try { ws?.close(); } catch { /* ignore */ }
      void connectBridge();
    }
  });
  chrome.runtime?.onMessage?.addListener((msg, _sender, sendResponse) => {
    if (!msg || !["get_status", "set_pairing_token", "reconnect"].includes(msg.type)) return false;
    handleRuntimeMessage(msg).then((res) => sendResponse(res)).catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  });
  if (chrome.alarms?.create) chrome.alarms.create("opendive-keepalive", { periodInMinutes: 0.5 });
  chrome.alarms?.onAlarm?.addListener(() => void connectBridge());
  chrome.runtime?.onStartup?.addListener(() => void connectBridge());
  chrome.runtime?.onInstalled?.addListener(() => void connectBridge());
  if (chrome.storage?.local) void connectBridge();
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { handleRpc, normalizePin, resolvePinnedTab, runInTab, buildPin, cacheBlindfoldPolicy, getBridgeStatus, handleRuntimeMessage, emitBrowserStateTrigger, BlindfoldBlockedError };
}
