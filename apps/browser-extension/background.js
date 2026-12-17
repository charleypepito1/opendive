// OpenDive Turbo Browser Bridge (Manifest V3, 127.0.0.1 loopback only, zero telemetry).
// Maintains a persistent WebSocket to the local OpenDive daemon with 20s keepalive pings.

const BRIDGE_URL = "ws://127.0.0.1:18766/browser";
const KEEPALIVE_MS = 20_000;

let ws = null;
let keepaliveTimer = null;
let reconnectTimer = null;

function connectBridge() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  try {
    ws = new WebSocket(BRIDGE_URL);
  } catch {
    scheduleReconnect();
    return;
  }

  ws.onopen = () => {
    clearInterval(keepaliveTimer);
    keepaliveTimer = setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "ping", ts: Date.now() }));
      }
    }, KEEPALIVE_MS);
    ws.send(JSON.stringify({ type: "hello", agent: "opendive-mv3", version: "0.1.0" }));
  };

  ws.onmessage = async (event) => {
    let msg;
    try {
      msg = JSON.parse(String(event.data));
    } catch {
      return;
    }
    if (!msg || !msg.id || !msg.method) return;
    try {
      const result = await handleRpc(msg.method, msg.params || {});
      ws?.send(JSON.stringify({ id: msg.id, ok: true, result }));
    } catch (err) {
      ws?.send(JSON.stringify({ id: msg.id, ok: false, error: String(err?.message || err) }));
    }
  };

  ws.onclose = () => {
    clearInterval(keepaliveTimer);
    ws = null;
    scheduleReconnect();
  };
  ws.onerror = () => {
    try { ws?.close(); } catch {}
  };
}

function scheduleReconnect() {
  clearTimeout(reconnectTimer);
  reconnectTimer = setTimeout(connectBridge, 3000);
}

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (!tabs.length || !tabs[0].id) throw new Error("No active browser tab");
  return tabs[0];
}

async function runInActiveTab(func, args = []) {
  const tab = await getActiveTab();
  const [res] = await chrome.scripting.executeScript({ target: { tabId: tab.id }, func, args });
  return res?.result;
}

async function handleRpc(method, params) {
  if (method === "list_tabs") {
    const tabs = await chrome.tabs.query({});
    return tabs.map((t) => ({ id: t.id, title: t.title || "", url: t.url || "", active: Boolean(t.active) }));
  }
  if (method === "focus_tab") {
    const q = String(params.query || "").trim().toLowerCase();
    const tabs = await chrome.tabs.query({});
    const hit = tabs.find((t) => (t.title || "").toLowerCase().includes(q) || (t.url || "").toLowerCase().includes(q));
    if (!hit || !hit.id) return { focused: false, reason: "no_matching_tab" };
    await chrome.tabs.update(hit.id, { active: true });
    if (hit.windowId) await chrome.windows.update(hit.windowId, { focused: true });
    return { focused: true, title: hit.title || "", url: hit.url || "" };
  }
  if (method === "open_url") {
    const url = String(params.url || "").trim();
    if (!/^https?:\/\//i.test(url)) throw new Error("Only http/https URLs allowed");
    const tab = await chrome.tabs.create({ url, active: true });
    return { opened: true, id: tab.id, url };
  }
  if (method === "dom_snapshot") {
    const tab = await getActiveTab();
    const elements = await runInActiveTab(() => {
      const sel = "a, button, input, textarea, [role='button'], [role='link'], ytd-video-renderer a#video-title, ytd-rich-item-renderer a#video-title-link";
      const nodes = Array.from(document.querySelectorAll(sel));
      const out = [];
      for (const el of nodes) {
        if (out.length >= 60) break;
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > window.innerHeight) continue;
        const label = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("placeholder") || "").trim().replace(/\s+/g, " ").slice(0, 120);
        if (!label) continue;
        out.push({
          ref: `#${out.length + 1}`,
          tag: el.tagName.toLowerCase(),
          text: label,
          href: el.getAttribute("href") || "",
          rect: { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) },
        });
      }
      return out;
    });
    return { url: tab.url || "", title: tab.title || "", elements: elements || [] };
  }
  if (method === "click_text") {
    const query = String(params.query || "").trim().toLowerCase();
    return await runInActiveTab((q) => {
      const sel = "a, button, [role='button'], [role='link'], ytd-video-renderer a#video-title, ytd-rich-item-renderer a#video-title-link";
      const words = q.split(/\s+/).filter((w) => w.length > 1);
      let best = null, bestScore = 0;
      for (const el of document.querySelectorAll(sel)) {
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > window.innerHeight) continue;
        const txt = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("title") || "").trim().toLowerCase();
        if (!txt) continue;
        let score = txt.includes(q) ? 100 : words.filter((w) => txt.includes(w)).length * 20;
        if (score > bestScore) { bestScore = score; best = { el, txt: txt.slice(0, 100), rect: { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) } }; }
      }
      if (!best || bestScore < 20) return { clicked: false, reason: "not_found" };
      best.el.scrollIntoView({ behavior: "instant", block: "center" });
      best.el.click();
      return { clicked: true, label: best.txt, rect: best.rect };
    }, [query]);
  }
  if (method === "scroll_page") {
    const dir = String(params.direction || "down").toLowerCase();
    const amount = Number(params.amount || 600);
    return await runInActiveTab((d, amt) => {
      const dy = d === "up" ? -Math.abs(amt) : Math.abs(amt);
      window.scrollBy({ top: dy, behavior: "smooth" });
      return { scrolled: true, dy };
    }, [dir, amount]);
  }
  if (method === "youtube_action") {
    const action = String(params.action || "").toLowerCase();
    return await runInActiveTab((act) => {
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
    }, [action]);
  }
  throw new Error(`Unknown RPC method: ${method}`);
}

chrome.alarms.create("opendive-keepalive", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(() => connectBridge());
chrome.runtime.onStartup.addListener(() => connectBridge());
chrome.runtime.onInstalled.addListener(() => connectBridge());
connectBridge();
