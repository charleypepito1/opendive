// OpenDive MV3 Browser State Trigger (v3.6 Visual Memory).
// Emits lightweight navigation, fullscreen, and focus-editability booleans over
// the local loopback bridge without waking Chromium's AX tree or reading text values.

const TWO_PART_TLDS = new Set([
  "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.jp", "ne.jp", "or.jp",
  "co.nz", "com.br", "com.mx", "co.in", "co.kr", "com.cn", "com.sg", "com.hk", "co.za", "qc.ca",
]);

function extractEtldPlusOne(urlStr) {
  if (typeof urlStr !== "string" || !urlStr) return "";
  let parsed;
  try { parsed = new URL(urlStr); } catch { return ""; }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return "";
  const host = String(parsed.hostname || "").toLowerCase().replace(/\.$/, "");
  if (!host) return "";
  if (host === "localhost" || /^\d{1,3}(\.\d{1,3}){3}$/.test(host) || host.includes(":")) return host.replace(/^\[|\]$/g, "");
  const parts = host.split(".").filter(Boolean);
  if (parts.length <= 2) return parts.join(".");
  const lastTwo = parts.slice(-2).join(".");
  return TWO_PART_TLDS.has(lastTwo) && parts.length >= 3 ? parts.slice(-3).join(".") : lastTwo;
}

function buildTriggerPayload(reason, tab, pageState) {
  const ps = pageState && typeof pageState === "object" ? pageState : {};
  const t = tab && typeof tab === "object" ? tab : {};
  const isIncognito = Boolean(t.incognito ?? ps.is_incognito ?? false);
  const bf = globalThis.OpenDiveDomPin?.checkTabBlindfold?.(t);
  const redact = isIncognito || Boolean(bf?.blocked);
  const url = redact ? "" : String(t.url || ps.url || "");
  return {
    type: "browser_state_trigger",
    reason: String(reason || "nav"),
    tab_id: Number.isInteger(t.id) ? t.id : (Number.isInteger(ps.tab_id) ? ps.tab_id : null),
    etld_plus_1: redact ? "" : extractEtldPlusOne(url),
    is_incognito: isIncognito,
    active_element_editable: redact ? false : Boolean(ps.active_element_editable),
    has_password_field: redact ? Boolean(bf?.blocked) : Boolean(ps.has_password_field),
    url,
    title: redact ? "" : String(t.title || ps.title || ""),
  };
}

function inspectPageFocusInPage() {
  const win = typeof window !== "undefined" ? window : globalThis;
  const doc = typeof document !== "undefined" ? document : null;
  const NON_TEXT = new Set(["button", "submit", "reset", "checkbox", "radio", "range", "color", "file", "image", "hidden"]);
  const ROLES = new Set(["textbox", "combobox", "searchbox"]);
  const snapshot = () => {
    const el = doc?.activeElement || null;
    const tag = String(el?.tagName || "").toUpperCase();
    const inputType = String(el?.type || el?.getAttribute?.("type") || "").toLowerCase();
    const role = String(el?.getAttribute?.("role") || "").toLowerCase();
    const editable = Boolean(
      el && ((tag === "INPUT" && !NON_TEXT.has(inputType)) || tag === "TEXTAREA" || tag === "SELECT"
        || el.isContentEditable === true || el.getAttribute?.("contenteditable") === "true" || ROLES.has(role))
    );
    return {
      active_element_editable: editable,
      has_password_field: Boolean(doc?.querySelector?.('input[type="password"]')),
      url: String(win.location?.href || ""),
      title: String(doc?.title || ""),
    };
  };
  if (doc && !win.__odStateTriggerInstalled) {
    win.__odStateTriggerInstalled = true;
    let timer = null;
    const post = (reason, immediate = false) => {
      const send = () => {
        timer = null;
        try { globalThis.chrome?.runtime?.sendMessage?.({ type: "page_state_trigger", reason, ...snapshot() }); } catch { /* ignore */ }
      };
      if (timer) clearTimeout(timer);
      if (immediate) send(); else timer = setTimeout(send, 40);
    };
    doc.addEventListener?.("focusin", () => post("focus_change"), true);
    doc.addEventListener?.("focusout", () => post("focus_change"), true);
    doc.addEventListener?.("fullscreenchange", () => post("fullscreen_change", true), true);
  }
  return snapshot();
}

function attachStateTriggerListeners(chromeApi, emitFn) {
  if (!chromeApi || typeof emitFn !== "function") return { attached: false };
  const probeAndEmit = (reason, tab) => {
    if (!tab || typeof tab !== "object") return;
    const bf = globalThis.OpenDiveDomPin?.checkTabBlindfold?.(tab);
    if (tab.incognito || bf?.blocked) { emitFn(buildTriggerPayload(reason, tab, { active_element_editable: false, has_password_field: Boolean(bf?.blocked) })); return; }
    if (chromeApi.scripting?.executeScript && Number.isInteger(tab.id) && /^https?:\/\//i.test(String(tab.url || ""))) {
      Promise.resolve(chromeApi.scripting.executeScript({ target: { tabId: tab.id }, func: inspectPageFocusInPage }))
        .then((rows) => emitFn(buildTriggerPayload(reason, tab, rows?.[0]?.result || null)))
        .catch(() => emitFn(buildTriggerPayload(reason, tab, null)));
      return;
    }
    emitFn(buildTriggerPayload(reason, tab, null));
  };
  const fetchAndEmit = (tabId, reason) => {
    if (!Number.isInteger(tabId) || !chromeApi.tabs?.get) return;
    Promise.resolve(chromeApi.tabs.get(tabId)).then((tab) => probeAndEmit(reason, tab)).catch(() => {});
  };
  chromeApi.tabs?.onActivated?.addListener((info) => fetchAndEmit(info?.tabId, "tab_activated"));
  if (chromeApi.webNavigation?.onCompleted) chromeApi.webNavigation.onCompleted.addListener((d) => { if (d?.frameId === 0) fetchAndEmit(d.tabId, "nav_completed"); });
  if (chromeApi.webNavigation?.onHistoryStateUpdated) chromeApi.webNavigation.onHistoryStateUpdated.addListener((d) => { if (d?.frameId === 0) fetchAndEmit(d.tabId, "spa_nav"); });
  if (!chromeApi.webNavigation?.onCompleted && chromeApi.tabs?.onUpdated) {
    chromeApi.tabs.onUpdated.addListener((_id, info, tab) => {
      if (info?.url) probeAndEmit("spa_nav", tab);
      else if (info?.status === "complete") probeAndEmit("nav_completed", tab);
    });
  }
  chromeApi.runtime?.onMessage?.addListener((msg, sender) => {
    if (msg?.type === "page_state_trigger") emitFn(buildTriggerPayload(msg.reason || "focus_change", sender?.tab || null, msg));
    return false;
  });
  return { attached: true };
}

const OpenDiveStateTrigger = { extractEtldPlusOne, buildTriggerPayload, inspectPageFocusInPage, attachStateTriggerListeners };
globalThis.OpenDiveStateTrigger = OpenDiveStateTrigger;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveStateTrigger;
