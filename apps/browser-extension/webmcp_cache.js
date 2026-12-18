// OpenDive v3.5 WebMCP Lifecycle Hardening, Schema Cache & Declarative DOM Macro Runner.
// Pure isolated-world JS; strictly declarative primitives only (no dynamic code execution).

const ALLOWED_MACRO_PRIMITIVES = Object.freeze(["click_role_name", "focus_selector", "fill_input", "scroll_container", "press_key"]);
const ALLOWED_PRIMITIVE_SET = new Set(ALLOWED_MACRO_PRIMITIVES);
const MULTI_TLDS = new Set(["co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.jp", "ne.jp", "or.jp", "co.nz", "com.br", "com.mx", "co.kr", "com.cn", "co.in", "gc.ca", "qc.ca"]);
const IMPLICIT_ROLES = { button: "button", a: "link", textarea: "textbox", select: "combobox", summary: "button", dialog: "dialog", option: "option", nav: "navigation" };
const DYNAMIC_SEG_RE = /^(?:\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{16,}|(?=.*\d)[A-Za-z0-9_-]{20,})$/i;
const normText = (v, m = 120) => String(v ?? "").trim().replace(/\s+/g, " ").slice(0, m);
const getAttr = (el, k) => (typeof el?.getAttribute === "function" ? el.getAttribute(k) : null);

function extractEtldPlus1(urlOrHost) {
  const raw = String(urlOrHost || "").trim();
  if (!raw) return "";
  let host = "";
  try { host = new URL(raw.includes("://") ? raw : `https://${raw}`).hostname; } catch { host = raw.split("/")[0].split(":")[0]; }
  host = host.toLowerCase().replace(/\.+$/, "");
  if (!host || host === "localhost" || /^[\d.]+$/.test(host) || host.includes(":")) return host;
  const parts = host.split(".").filter(Boolean);
  if (parts.length <= 2) return parts.join(".");
  return MULTI_TLDS.has(parts.slice(-2).join(".")) ? parts.slice(-3).join(".") : parts.slice(-2).join(".");
}
function normalizePathnamePattern(urlOrPath) {
  const raw = String(urlOrPath || "").trim();
  let path = "/";
  if (raw) { try { path = raw.includes("://") ? new URL(raw).pathname : raw.split(/[?#]/)[0]; } catch { path = raw.split(/[?#]/)[0]; } }
  const segs = (path || "/").replace(/\/{2,}/g, "/").split("/").filter(Boolean).map((s) => (DYNAMIC_SEG_RE.test(s) ? ":id" : s.toLowerCase()));
  return segs.length ? `/${segs.join("/")}` : "/";
}
function normalizeWebMcpTool(raw, defaultSource = "document.modelContext") {
  if (!raw || typeof raw !== "object") return null;
  const name = normText(raw.name, 64);
  if (!name) return null;
  const ann = raw.annotations && typeof raw.annotations === "object" ? raw.annotations : {};
  const consequentialHint = Boolean(ann.consequentialHint ?? raw.consequentialHint ?? raw.consequential_hint);
  const untrustedContentHint = Boolean(ann.untrustedContentHint ?? raw.untrustedContentHint ?? raw.untrusted_content_hint);
  return {
    name, description: normText(raw.description || "", 160), source: normText(raw.source || defaultSource, 48) || defaultSource,
    inputSchema: raw.inputSchema || raw.parameters || null, annotations: { ...ann, consequentialHint, untrustedContentHint },
    consequential_hint: consequentialHint, untrusted_content_hint: untrustedContentHint, requires_confirmation: Boolean(consequentialHint || untrustedContentHint),
  };
}
function getModelContext(doc) {
  const d = doc || (typeof document !== "undefined" ? document : null);
  if (d?.modelContext) return { mc: d.modelContext, source: "document.modelContext" };
  const nav = d?.defaultView?.navigator || (typeof navigator !== "undefined" ? navigator : null);
  return nav?.modelContext ? { mc: nav.modelContext, source: "navigator.modelContext" } : { mc: null, source: "" };
}
function readSyncTools(mc, source) {
  if (!mc) return [];
  let raw = null;
  try { raw = typeof mc.getTools === "function" ? mc.getTools() : typeof mc.listTools === "function" ? mc.listTools() : mc.tools; } catch { return []; }
  const list = Array.isArray(raw) ? raw : (raw && typeof raw[Symbol.iterator] === "function" && typeof raw.then !== "function") ? Array.from(raw) : [];
  const seen = new Set(), out = [];
  for (const item of list) { const t = normalizeWebMcpTool(item, source); if (t && !seen.has(t.name.toLowerCase())) { seen.add(t.name.toLowerCase()); out.push(t); } }
  return out;
}

async function waitForWebMcpTools(doc, timeoutMs = 600) {
  const d = doc || (typeof document !== "undefined" ? document : null);
  const budget = Math.max(0, Number.isFinite(Number(timeoutMs)) ? Number(timeoutMs) : 600);
  const { mc, source } = getModelContext(d);
  if (!mc) return [];
  const startedAt = Date.now();
  if (typeof mc.waitForToolsUntil === "function") {
    let tid = null;
    try { await Promise.race([Promise.resolve().then(() => mc.waitForToolsUntil()), new Promise((r) => { tid = setTimeout(r, budget); })]); }
    catch { /* ignore */ } finally { if (tid != null) clearTimeout(tid); }
  }
  let tools = readSyncTools(mc, source);
  const remaining = Math.max(0, budget - (Date.now() - startedAt));
  const target = typeof mc.addEventListener === "function" ? mc : (typeof d?.addEventListener === "function" ? d : null);
  if (!tools.length && remaining > 0 && target) {
    await new Promise((resolve) => {
      let done = false, tid = null;
      const onChange = () => finish();
      const finish = () => { if (done) return; done = true; clearTimeout(tid); try { target.removeEventListener?.("toolchange", onChange); } catch {} resolve(); };
      tid = setTimeout(finish, remaining);
      try { target.addEventListener("toolchange", onChange, { once: true }); } catch { finish(); }
    });
    tools = readSyncTools(mc, source);
  }
  return tools;
}

class WebMcpSchemaCache {
  constructor(options = {}) {
    this._maxEntries = Math.max(8, Number(options.maxEntries) || 128);
    this._ttlMs = Math.max(1000, Number(options.ttlMs) || 15 * 60 * 1000);
    this._now = typeof options.now === "function" ? options.now : () => Date.now();
    this._store = new Map();
  }
  keyFor(urlOrHost, pathname = "") {
    const etld_plus_1 = extractEtldPlus1(urlOrHost), pathname_pattern = normalizePathnamePattern(pathname || urlOrHost);
    return { etld_plus_1, pathname_pattern, key: `${etld_plus_1}|${pathname_pattern}` };
  }
  set(urlOrHost, tools, pathname = "") {
    const { etld_plus_1, pathname_pattern, key } = this.keyFor(urlOrHost, pathname);
    if (!etld_plus_1) return [];
    const seen = new Set(), normalized = [];
    for (const raw of Array.isArray(tools) ? tools : []) {
      const t = normalizeWebMcpTool(raw);
      if (t && !seen.has(t.name.toLowerCase())) { seen.add(t.name.toLowerCase()); normalized.push(t); }
    }
    this._store.delete(key);
    this._store.set(key, { etld_plus_1, pathname_pattern, tools: normalized, updatedAt: this._now() });
    while (this._store.size > this._maxEntries) this._store.delete(this._store.keys().next().value);
    return normalized;
  }
  get(urlOrHost, pathname = "") {
    const { key } = this.keyFor(urlOrHost, pathname), entry = this._store.get(key);
    if (!entry) return null;
    if (this._now() - entry.updatedAt > this._ttlMs) { this._store.delete(key); return null; }
    return entry.tools.map((t) => ({ ...t, annotations: { ...t.annotations } }));
  }
  subscribe(doc, urlOrHost, pathname = "") {
    const { mc, source } = getModelContext(doc);
    const target = typeof mc?.addEventListener === "function" ? mc : (typeof doc?.addEventListener === "function" ? doc : null);
    if (!target || !mc) return () => {};
    const refresh = () => this.set(doc?.location?.href || urlOrHost, readSyncTools(mc, source), pathname || "");
    target.addEventListener("toolchange", refresh);
    return () => { try { target.removeEventListener?.("toolchange", refresh); } catch {} };
  }
  invalidate(urlOrHost, pathname = "") { return this._store.delete(this.keyFor(urlOrHost, pathname).key); }
  clear() { this._store.clear(); }
  get size() { return this._store.size; }
}

function getElementRole(el) {
  const explicit = getAttr(el, "role");
  if (explicit) return normText(explicit, 40).toLowerCase();
  const tag = String(el?.tagName || "").toLowerCase();
  if (tag !== "input") return IMPLICIT_ROLES[tag] || tag;
  const typ = String(getAttr(el, "type") || el?.type || "text").toLowerCase();
  return typ === "checkbox" ? "checkbox" : typ === "radio" ? "radio" : ["button", "submit", "reset"].includes(typ) ? "button" : "textbox";
}
const getElementName = (el) => normText(getAttr(el, "aria-label") || el?.innerText || el?.textContent || getAttr(el, "title") || getAttr(el, "placeholder") || getAttr(el, "alt") || getAttr(el, "name") || "", 120);
function findByRoleAndName(doc, role, name, exact = false) {
  const wantRole = normText(role, 40).toLowerCase(), wantName = normText(name, 120).toLowerCase();
  let best = null, walked = 0;
  const check = (el) => {
    if (!el || (wantRole && getElementRole(el) !== wantRole)) return;
    const label = getElementName(el), lower = label.toLowerCase();
    if (!wantName || lower === wantName) { best = { el, label, exact: true }; return; }
    if (!exact && !best && lower.includes(wantName)) best = { el, label, exact: false };
  };
  const walk = (node, depth) => {
    if (!node || depth > 24 || best?.exact) return;
    walked += 1; check(node);
    if (node.shadowRoot) for (const sc of node.shadowRoot.children || node.shadowRoot.childNodes || []) walk(sc, depth + 1);
    for (const ch of node.children || node.childNodes || []) if (ch && (ch.nodeType === 1 || ch.tagName)) walk(ch, depth + 1);
  };
  walk(doc?.body || doc?.documentElement, 0);
  if (!best && walked <= 1 && typeof doc?.querySelectorAll === "function") for (const el of doc.querySelectorAll("*") || []) { check(el); if (best?.exact) break; }
  return best;
}
const makeEvent = (kind, detail) => {
  try {
    if (kind === "key") return typeof KeyboardEvent === "function" ? new KeyboardEvent(detail.type, { ...detail, bubbles: true }) : { ...detail, bubbles: true };
    if (typeof Event === "function") return new Event(detail.type, { bubbles: true });
  } catch {}
  return { ...detail, bubbles: true };
};

function executeDeclarativeDomMacro(steps, doc) {
  const d = doc || (typeof document !== "undefined" ? document : null);
  if (!d) return { ok: false, error: "no_document", results: [] };
  if (!Array.isArray(steps) || steps.length > 25) return { ok: false, error: "invalid_steps", results: [] };
  const results = [];
  for (let i = 0; i < steps.length; i += 1) {
    const step = steps[i], op = String(step?.op || step?.action || step?.type || "").trim();
    if (!ALLOWED_PRIMITIVE_SET.has(op)) return { ok: false, failed_step: i, error: "disallowed_primitive", op, results };
    if (op === "click_role_name") {
      const hit = findByRoleAndName(d, step.role || "", step.name || "", Boolean(step.exact));
      if (!hit) return { ok: false, failed_step: i, error: "target_not_found", op, results };
      hit.el.scrollIntoView?.({ behavior: "instant", block: "center" }); hit.el.click?.();
      results.push({ ok: true, op, role: step.role || "", name: hit.label });
    } else if (op === "focus_selector") {
      const sel = typeof step.selector === "string" ? step.selector.trim() : "";
      const el = sel && sel.length <= 200 && !/javascript:/i.test(sel) ? d.querySelector?.(sel) : null;
      if (!el) return { ok: false, failed_step: i, error: "target_not_found", op, results };
      el.scrollIntoView?.({ behavior: "instant", block: "center" }); el.focus?.();
      results.push({ ok: true, op, selector: sel });
    } else if (op === "fill_input") {
      const el = step.selector ? d.querySelector?.(String(step.selector)) : d.activeElement;
      if (!el) return { ok: false, failed_step: i, error: "target_not_found", op, results };
      if (String(getAttr(el, "type") || el.type || "").toLowerCase() === "password") return { ok: false, failed_step: i, error: "password_field_blocked", op, results };
      const val = String(step.value ?? step.text ?? "");
      el.focus?.(); if (el.isContentEditable) el.textContent = val; else el.value = val;
      el.dispatchEvent?.(makeEvent("event", { type: "input" })); el.dispatchEvent?.(makeEvent("event", { type: "change" }));
      results.push({ ok: true, op, length: val.length });
    } else if (op === "scroll_container") {
      const el = step.selector ? d.querySelector?.(String(step.selector)) : (d.scrollingElement || d.documentElement || d.body);
      if (!el) return { ok: false, failed_step: i, error: "target_not_found", op, results };
      const dy = Number(step.delta_y ?? step.deltaY ?? 0), dx = Number(step.delta_x ?? step.deltaX ?? 0);
      if (Number.isFinite(step.top)) el.scrollTop = Number(step.top);
      else if (typeof el.scrollBy === "function") el.scrollBy({ top: dy, left: dx, behavior: "instant" });
      else el.scrollTop = Number(el.scrollTop || 0) + dy;
      results.push({ ok: true, op, scrollTop: Number(el.scrollTop || 0) });
    } else if (op === "press_key") {
      const key = String(step.key || "").trim(), el = step.selector ? d.querySelector?.(String(step.selector)) : (d.activeElement || d.body || d.documentElement);
      if (!key || !el) return { ok: false, failed_step: i, error: "target_not_found", op, results };
      const init = { key, ctrlKey: Boolean(step.ctrlKey), metaKey: Boolean(step.metaKey), altKey: Boolean(step.altKey), shiftKey: Boolean(step.shiftKey) };
      el.dispatchEvent?.(makeEvent("key", { type: "keydown", ...init })); el.dispatchEvent?.(makeEvent("key", { type: "keyup", ...init }));
      results.push({ ok: true, op, key });
    }
  }
  return { ok: true, executed: results.length, results };
}

const OpenDiveWebMcpCache = {
  ALLOWED_MACRO_PRIMITIVES, extractEtldPlus1, normalizePathnamePattern, normalizeWebMcpTool,
  waitForWebMcpTools, WebMcpSchemaCache, executeDeclarativeDomMacro,
};
globalThis.OpenDiveWebMcpCache = OpenDiveWebMcpCache;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveWebMcpCache;
