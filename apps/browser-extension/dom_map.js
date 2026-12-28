// OpenDive v3.4 Browser Map: Shadow-DOM + Same-Origin Iframe Traversal, Occlusion Filtering,
// ARIA States, Scroll Containers, *NEW* Delta Tracking & Tier-0 WebMCP Discovery.
// Pure isolated-world JS; loaded by background.js via importScripts() and testable in Node.

function captureDomMapInPage(options = {}) {
  const opts = options && typeof options === "object" ? options : {};
  const maxElements = Math.max(10, Math.min(80, Number(opts.maxElements) || 60));
  const maxCompactChars = Math.max(400, Number(opts.maxCompactChars) || 2600);
  const vpMargin = Number.isFinite(Number(opts.viewportMargin)) ? Number(opts.viewportMargin) : 150;
  const win = typeof window !== "undefined" ? window : globalThis;
  const doc = typeof document !== "undefined" ? document : null;
  if (!doc) return { elements: [], compact_map: "", scroll_containers: [], webmcp_tools: [], origin: "", href: "", domRevision: 1 };

  const vw = Number(win.innerWidth) || 1280, vh = Number(win.innerHeight) || 900;
  const norm = (v, m = 80) => String(v ?? "").trim().replace(/\s+/g, " ").slice(0, m);
  const tagOf = (el) => String(el?.tagName || "").toLowerCase();
  const attr = (el, k) => (typeof el?.getAttribute === "function" ? el.getAttribute(k) : null);
  const SKIP_TAGS = new Set(["script", "style", "noscript", "template", "meta", "link", "head"]);
  const INTERACTIVE_TAGS = new Set(["a", "button", "input", "textarea", "select", "summary"]);
  const INTERACTIVE_ROLES = new Set(["button", "link", "textbox", "searchbox", "combobox", "listbox", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "tab", "switch", "checkbox", "radio", "slider", "spinbutton", "treeitem"]);
  const SHORT_CODE = { button: "btn", a: "lnk", link: "lnk", input: "inp", textarea: "inp", textbox: "inp", searchbox: "inp", select: "sel", combobox: "sel", checkbox: "chk", radio: "rad", tab: "tab", switch: "sw", menuitem: "item", summary: "btn" };
  const FALLBACK_SEL = "a, button, input, textarea, select, [contenteditable='true'], [role='button'], [role='link'], ytd-video-renderer a#video-title, ytd-rich-item-renderer a#video-title-link";

  const isOwn = (el) => Boolean(el && (el.id === "__opendive_lens_host" || attr(el, "data-opendive-highlight") != null || el.hasAttribute?.("data-opendive-highlight")));
  const getStyle = (el, view) => { try { return typeof view?.getComputedStyle === "function" ? view.getComputedStyle(el) : null; } catch { return null; } };
  const isDialogEl = (el) => {
    const t = tagOf(el), r = norm(attr(el, "role"), 30).toLowerCase();
    return (t === "dialog" && (el.open !== false || attr(el, "open") != null)) || r === "dialog" || r === "alertdialog" || attr(el, "aria-modal") === "true";
  };
  const isCE = (el) => Boolean(el?.isContentEditable || attr(el, "contenteditable") === "true" || attr(el, "contenteditable") === "");
  const isInteractive = (el) => {
    const t = tagOf(el);
    if (!t || SKIP_TAGS.has(t) || (t === "input" && String(attr(el, "type") || el.type || "").toLowerCase() === "hidden")) return false;
    if (INTERACTIVE_TAGS.has(t) || INTERACTIVE_ROLES.has(norm(attr(el, "role"), 30).toLowerCase()) || isCE(el)) return true;
    const ti = attr(el, "tabindex");
    return (ti != null && ti !== "" && Number(ti) >= 0) || attr(el, "onclick") != null;
  };
  const getLabel = (el) => {
    const t = tagOf(el), typ = String(attr(el, "type") || el.type || "").toLowerCase();
    const valTxt = (t === "input" && ["button", "submit", "reset"].includes(typ)) ? el.value : "";
    return norm(attr(el, "aria-label") || el.innerText || el.textContent || attr(el, "title") || attr(el, "placeholder") || attr(el, "alt") || valTxt || attr(el, "name") || "", 120);
  };
  const isOccluded = (el, localDoc, cx, cy, shadowHosts) => {
    if (!localDoc || typeof localDoc.elementsFromPoint !== "function" || cx < 0 || cy < 0 || cx >= vw || cy >= vh) return false;
    let hits; try { hits = localDoc.elementsFromPoint(cx, cy); } catch { return false; }
    if (!Array.isArray(hits) || !hits.length) return false;
    const topHit = hits.find((h) => h && !isOwn(h));
    if (!topHit || topHit === el || (typeof el.contains === "function" && el.contains(topHit)) || shadowHosts.includes(topHit)) return false;
    let cur = el;
    for (let d = 0; d < 8 && cur; d += 1) {
      const host = typeof cur.getRootNode === "function" ? cur.getRootNode()?.host : null;
      if (!host) break;
      if (host === topHit || (typeof host.contains === "function" && host.contains(topHit))) return false;
      cur = host;
    }
    return true;
  };
  const extractStates = (el) => {
    const s = {}, t = tagOf(el), typ = String(attr(el, "type") || el.type || "").toLowerCase();
    const ac = attr(el, "aria-checked"), asel = attr(el, "aria-selected"), aexp = attr(el, "aria-expanded");
    if (ac === "true" || ac === "false" || ac === "mixed") s.checked = ac === "mixed" ? "mixed" : ac === "true";
    else if (t === "input" && (typ === "checkbox" || typ === "radio") && typeof el.checked === "boolean") s.checked = el.checked;
    if (asel === "true" || asel === "false") s.selected = asel === "true";
    else if (t === "option" && typeof el.selected === "boolean") s.selected = el.selected;
    if (aexp === "true" || aexp === "false") s.expanded = aexp === "true";
    const acAttr = String(attr(el, "autocomplete") || "").toLowerCase();
    if (typ !== "password" && acAttr !== "current-password" && acAttr !== "new-password") {
      if (t === "select") {
        const opt = el.selectedOptions?.[0] || (Array.isArray(el.options) ? el.options.find((o) => o?.selected) : null);
        const sval = norm(opt?.textContent || opt?.label || el.value, 24);
        if (sval) { s.value = sval; if (s.selected === undefined) s.selected = true; }
      } else if ((t === "input" || t === "textarea") && !["button", "submit", "reset", "checkbox", "radio"].includes(typ)) {
        const v = norm(el.value, 24);
        if (v) s.value = v;
      }
    }
    return s;
  };

  const candidates = [], scrollContainers = [], scrollSeen = new Set(), webmcpTools = [], webmcpSeen = new Set(), curSigs = new Set();
  const prevSigs = !opts.resetDelta && win.__odLastDomSigs instanceof Set ? win.__odLastDomSigs : null;
  let visited = 0;

  const addTool = (name, desc, source, schema, ann) => {
    const clean = norm(name, 64);
    if (!clean || webmcpSeen.has(clean.toLowerCase())) return;
    webmcpSeen.add(clean.toLowerCase());
    const cHint = Boolean(ann?.consequentialHint ?? ann?.consequential_hint), uHint = Boolean(ann?.untrustedContentHint ?? ann?.untrusted_content_hint);
    webmcpTools.push({ name: clean, description: norm(desc, 160), source, inputSchema: schema || null, consequential_hint: cHint, untrusted_content_hint: uHint, requires_confirmation: cHint || uHint });
  };
  const formSchema = (el) => {
    const properties = {}, required = [];
    for (const f of (typeof el.querySelectorAll === "function" ? el.querySelectorAll("input, textarea, select") : []) || []) {
      const fn = norm(attr(f, "name") || f.id, 48);
      if (!fn) continue;
      const ft = String(attr(f, "type") || f.type || "string").toLowerCase();
      properties[fn] = { type: ft === "number" ? "number" : ft === "checkbox" ? "boolean" : "string" };
      if (f.required || attr(f, "required") != null) required.push(fn);
    }
    return { type: "object", properties, ...(required.length ? { required } : {}) };
  };
  const inspectTools = (el) => {
    const t = tagOf(el), tn = t === "form" ? attr(el, "toolname") : null, dt = attr(el, "data-webmcp-tool");
    if (tn) addTool(tn, attr(el, "tooldescription") || attr(el, "aria-label") || "", "declarative_form", formSchema(el));
    if (dt) {
      let schema = null;
      const raw = attr(el, "data-webmcp-schema");
      if (raw) { try { schema = JSON.parse(raw); } catch { schema = null; } }
      addTool(dt, attr(el, "data-webmcp-description") || attr(el, "aria-label") || "", "data_attribute", schema || (t === "form" ? formSchema(el) : null));
    }
  };
  const maybeScroll = (el, view) => {
    if (scrollContainers.length >= 6) return;
    const sh = Number(el.scrollHeight || 0), ch = Number(el.clientHeight || 0);
    if (!(sh > ch + 24 && ch >= 60)) return;
    const st = getStyle(el, view), t = tagOf(el);
    if (st?.overflowY && !["auto", "scroll", "overlay"].includes(String(st.overflowY).toLowerCase()) && t !== "body" && t !== "html" && el !== doc.scrollingElement) return;
    const pct = Math.max(0, Math.min(100, Math.round((Number(el.scrollTop || 0) / Math.max(1, sh - ch)) * 100)));
    const rawName = attr(el, "data-scroll-name") || attr(el, "aria-label") || el.id || String(el.className || "").split(/\s+/)[0] || t || "page";
    const name = norm(rawName, 24).toLowerCase().replace(/[^a-z0-9_-]+/g, "-") || "page";
    if (scrollSeen.has(`${name}:${pct}`)) return;
    scrollSeen.add(`${name}:${pct}`);
    scrollContainers.push({ name, pct, tag: t });
  };
  const recordEl = (el, localDoc, offX, offY, shadowHosts, branchPath, inDialog) => {
    const r = typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect() : null;
    if (!r) return false;
    const w = Number(r.width ?? 0), h = Number(r.height ?? 0), rx = Number(r.left ?? r.x ?? 0), ry = Number(r.top ?? r.y ?? 0);
    const x = rx + offX, y = ry + offY, right = r.right != null ? Number(r.right) + offX : x + w, bottom = r.bottom != null ? Number(r.bottom) + offY : y + h;
    if (w < 4 || h < 4 || bottom < -vpMargin || y > vh + vpMargin || right < -vpMargin || x > vw + vpMargin) return false;
    const tag = tagOf(el), label = getLabel(el);
    if (!label && !isCE(el) && !["input", "textarea", "select"].includes(tag)) return false;
    if (isOccluded(el, localDoc, rx + w / 2, ry + h / 2, shadowHosts)) return false;

    const role = norm(attr(el, "role"), 40).toLowerCase(), href = attr(el, "href") || "";
    const text = label || norm(attr(el, "placeholder") || attr(el, "name") || tag, 80);
    const keyAttrs = [norm(el.id, 32), norm(attr(el, "name"), 32), norm(href, 48), norm(attr(el, "aria-label") || text, 40)].filter(Boolean).join(",");
    const sig = `${branchPath}|${keyAttrs}|${tag}:${role}`;
    curSigs.add(sig);
    const isNew = prevSigs ? !prevSigs.has(sig) : false;
    const cx = Math.round(x + w / 2), cy = Math.round(y + h / 2);
    const score = (isNew ? 500 : 0) + (inDialog ? 300 : 0) + (cx >= 0 && cx <= vw && cy >= 0 && cy <= vh ? 100 : 0) + (INTERACTIVE_TAGS.has(tag) ? 20 : 0);
    candidates.push({
      el, idx: candidates.length, score, inDialog, isNew, cx, cy,
      item: {
        ref: "", tag, role, text, href,
        rect: { x: Math.round(x), y: Math.round(y), width: Math.round(w), height: Math.round(h) },
        states: extractStates(el), isNew,
        fingerprint: { tag, role, id: norm(el.id, 80), name: norm(attr(el, "name"), 80), text: norm(text, 80), ariaLabel: norm(attr(el, "aria-label"), 80) },
      },
    });
    return true;
  };
  const kids = (n) => Array.from(n?.children || n?.childNodes || []).filter((c) => c && (c.nodeType === 1 || c.tagName));
  const walk = (node, localDoc, localView, offX, offY, shadowHosts, pathSegs, parentHi, inDialog, depth) => {
    if (!node || depth > 28 || isOwn(node)) return;
    visited += 1;
    const tag = tagOf(node);
    if (SKIP_TAGS.has(tag)) return;
    const st = getStyle(node, localView);
    if (node.hidden || attr(node, "aria-hidden") === "true" || st?.display === "none") return;
    const visHidden = st?.visibility === "hidden" || st?.opacity === "0";
    inspectTools(node);
    if (!visHidden) maybeScroll(node, localView);
    const seg = node.id ? `${tag}#${norm(node.id, 20)}` : tag;
    const nextPath = (pathSegs.length >= 4 ? pathSegs.slice(-3) : pathSegs).concat(seg);
    const nextDialog = inDialog || isDialogEl(node);
    let hi = parentHi;
    if (!parentHi && !visHidden && isInteractive(node) && recordEl(node, localDoc, offX, offY, shadowHosts, nextPath.join(">"), nextDialog)) hi = true;
    if (node.shadowRoot) {
      const nextHosts = shadowHosts.concat(node);
      for (const sc of kids(node.shadowRoot)) walk(sc, localDoc, localView, offX, offY, nextHosts, nextPath, hi, nextDialog, depth + 1);
    }
    if (tag === "iframe") {
      try {
        const idoc = node.contentDocument, iroot = idoc?.body || idoc?.documentElement;
        if (iroot) {
          const ir = typeof node.getBoundingClientRect === "function" ? node.getBoundingClientRect() : { x: 0, y: 0 };
          walk(iroot, idoc, node.contentWindow || localView, offX + Number(ir.left ?? ir.x ?? 0), offY + Number(ir.top ?? ir.y ?? 0), [], nextPath, false, nextDialog, depth + 1);
        }
      } catch { /* cross-origin */ }
      return;
    }
    for (const ch of kids(node)) walk(ch, localDoc, localView, offX, offY, shadowHosts, nextPath, hi, nextDialog, depth + 1);
  };

  const nav = win.navigator || (typeof navigator !== "undefined" ? navigator : null);
  for (const [mc, src] of [[doc.modelContext, "document.modelContext"], [nav?.modelContext, "navigator.modelContext"]]) {
    if (!mc) continue;
    try {
      const raw = typeof mc.getTools === "function" ? mc.getTools() : typeof mc.listTools === "function" ? mc.listTools() : mc.tools;
      const list = Array.isArray(raw) ? raw : (raw && typeof raw[Symbol.iterator] === "function" && typeof raw.then !== "function") ? Array.from(raw) : [];
      for (const t of list) if (t && typeof t === "object" && t.name) addTool(t.name, t.description || "", src, t.inputSchema || t.parameters || null, t.annotations || t);
    } catch { /* ignore modelContext errors */ }
  }

  const root = doc.body || doc.documentElement;
  if (root) walk(root, doc, win, 0, 0, [], [], false, false, 0);
  if (visited <= 1 && typeof doc.querySelectorAll === "function") {
    for (const el of doc.querySelectorAll(FALLBACK_SEL) || []) if (!isOwn(el)) recordEl(el, doc, 0, 0, [], tagOf(el), isDialogEl(el));
  }
  const wmCache = opts.webmcpCache || win.__odWebMcpCache || (globalThis.OpenDiveWebMcpCache ? (win.__odWebMcpCache = new globalThis.OpenDiveWebMcpCache.WebMcpSchemaCache()) : null);
  const pageHref = String((win.location || globalThis.location || {}).href || "");
  if (wmCache && pageHref) {
    if (webmcpTools.length) wmCache.set(pageHref, webmcpTools);
    else for (const ct of wmCache.get(pageHref) || []) addTool(ct.name, ct.description, ct.source, ct.inputSchema, ct.annotations || ct);
  }
  win.__odLastDomSigs = curSigs;

  candidates.sort((a, b) => (b.score - a.score) || (a.idx - b.idx));
  const selected = candidates.slice(0, maxElements);
  selected.sort((a, b) => ((b.isNew || b.inDialog ? 1 : 0) - (a.isNew || a.inDialog ? 1 : 0)) || (a.idx - b.idx));

  const refMap = Object.create(null), elements = [], elLines = [];
  const metaLines = [...scrollContainers.map((s) => `[@scroll:${s.name} ${s.pct}%]`), ...webmcpTools.map((w) => `[webmcp:${w.name}]`)];
  const metaBlock = metaLines.join("\n");
  let budget = maxCompactChars - (metaBlock ? metaBlock.length + 1 : 0);

  for (let i = 0; i < selected.length; i += 1) {
    const c = selected[i], ref = `#${i + 1}`;
    c.item.ref = ref; refMap[ref] = c.el; elements.push(c.item);
    const kind = SHORT_CODE[c.item.role] || SHORT_CODE[c.item.tag] || c.item.tag;
    const st = [];
    if (c.item.states.checked !== undefined) st.push(`chk=${c.item.states.checked === true ? 1 : c.item.states.checked === false ? 0 : c.item.states.checked}`);
    if (c.item.states.selected !== undefined) st.push(`sel=${c.item.states.selected ? 1 : 0}`);
    if (c.item.states.expanded !== undefined) st.push(`exp=${c.item.states.expanded ? 1 : 0}`);
    if (c.item.states.value) st.push(`val="${c.item.states.value.replace(/"/g, "'")}"`);
    const line = `${ref} ${kind} "${c.item.text.slice(0, 48).replace(/"/g, "'")}"${st.length ? ` [${st.join(" ")}]` : ""} (${c.cx},${c.cy})${c.item.isNew ? " *NEW*" : ""}`;
    if (line.length + 1 <= budget) { elLines.push(line); budget -= (line.length + 1); }
  }
  win.__odRefMap = refMap;
  const loc = win.location || globalThis.location || {};
  return {
    elements, compact_map: [elLines.join("\n"), metaBlock].filter(Boolean).join("\n").slice(0, maxCompactChars),
    scroll_containers: scrollContainers, webmcp_tools: webmcpTools,
    origin: String(loc.origin || ""), href: String(loc.href || ""),
    domRevision: Number.isInteger(win.__odDomRev) && win.__odDomRev >= 1 ? win.__odDomRev : 1,
  };
}

function clickInteractiveInPage(query, expectedFp, ref, opts = {}) {
  const win = typeof window !== "undefined" ? window : globalThis, doc = typeof document !== "undefined" ? document : null;
  if (!doc) return { clicked: false, reason: "no_document" };
  const vw = Number(win.innerWidth) || 1280, vh = Number(win.innerHeight) || 900;
  const norm = (v, m = 80) => String(v ?? "").trim().replace(/\s+/g, " ").slice(0, m);
  const tagOf = (el) => String(el?.tagName || "").toLowerCase();
  const attr = (el, k) => (typeof el?.getAttribute === "function" ? el.getAttribute(k) : null);
  const isOwn = (el) => Boolean(el && (el.id === "__opendive_lens_host" || attr(el, "data-opendive-highlight") != null));
  const ITAGS = new Set(["a", "button", "input", "textarea", "select", "summary"]);
  const IROLES = new Set(["button", "link", "menuitem", "tab", "switch", "checkbox", "radio", "option", "textbox", "searchbox", "combobox"]);
  const FALLBACK_SEL = "a, button, [role='button'], [role='link'], ytd-video-renderer a#video-title, ytd-rich-item-renderer a#video-title-link";

  const checkFp = (el) => {
    if (!expectedFp || typeof expectedFp !== "object") return null;
    const tag = tagOf(el), ariaLabel = norm(attr(el, "aria-label"), 80), text = norm(el.innerText ?? el.textContent, 80) || ariaLabel || norm(attr(el, "title") || attr(el, "placeholder") || attr(el, "name") || tag, 80);
    const actual = { tag, role: norm(attr(el, "role"), 40).toLowerCase(), id: norm(el.id, 80), name: norm(attr(el, "name"), 80), text, ariaLabel };
    for (const k of ["tag", "role", "id", "name", "text", "ariaLabel"]) {
      if (expectedFp[k] && actual[k] !== String(expectedFp[k])) return { ok: false, clicked: false, errorCode: "target_stale", error: "element_fingerprint_mismatch", detail: `element_fingerprint_mismatch:${k}` };
    }
    return null;
  };
  const isOccluded = (el, localDoc, cx, cy, hosts) => {
    if (!localDoc || typeof localDoc.elementsFromPoint !== "function" || cx < 0 || cy < 0 || cx >= vw || cy >= vh) return false;
    let hits; try { hits = localDoc.elementsFromPoint(cx, cy); } catch { return false; }
    if (!Array.isArray(hits) || !hits.length) return false;
    const topHit = hits.find((h) => h && !isOwn(h));
    if (!topHit || topHit === el || (typeof el.contains === "function" && el.contains(topHit)) || hosts.includes(topHit)) return false;
    let cur = el;
    for (let d = 0; d < 8 && cur; d += 1) {
      const host = typeof cur.getRootNode === "function" ? cur.getRootNode()?.host : null;
      if (!host) break;
      if (host === topHit || (typeof host.contains === "function" && host.contains(topHit))) return false;
      cur = host;
    }
    return true;
  };

  const RED_RE = /\b(?:delete|remove|erase|send|submit|pay|purchase|buy|confirm\s+payment|checkout|transfer|publish|unsubscribe|wipe|reset|destroy|format|uninstall|terminate|revoke)\b/i;
  const normRef = ref ? (String(ref).startsWith("#") ? String(ref) : `#${ref}`) : "";
  if (normRef && win.__odRefMap?.[normRef] && win.__odRefMap[normRef].isConnected !== false) {
    const target = win.__odRefMap[normRef], fpErr = checkFp(target);
    if (fpErr) return fpErr;
    const label = norm(target.innerText || attr(target, "aria-label") || attr(target, "title") || target.textContent, 100);
    const r = typeof target.getBoundingClientRect === "function" ? target.getBoundingClientRect() : { x: 0, y: 0, width: 0, height: 0 };
    const rect = { x: Math.round(r.left ?? r.x ?? 0), y: Math.round(r.top ?? r.y ?? 0), width: Math.round(r.width ?? 0), height: Math.round(r.height ?? 0) };
    if (!opts?.allowDestructive && RED_RE.test(label)) return { clicked: false, blocked_red: true, reason: "red_destructive_ui", ref: normRef, label, rect };
    target.scrollIntoView?.({ behavior: "instant", block: "center" }); target.click?.();
    return { clicked: true, ref: normRef, label, rect };
  }

  const q = String(query || "").trim().toLowerCase(), words = q.split(/\s+/).filter((w) => w.length > 1);
  let best = null, bestScore = 0, visited = 0;
  const evalEl = (el, localDoc, offX, offY, hosts) => {
    const r = typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect() : null;
    if (!r) return;
    const w = Number(r.width ?? 0), h = Number(r.height ?? 0), rx = Number(r.left ?? r.x ?? 0), ry = Number(r.top ?? r.y ?? 0);
    const x = rx + offX, y = ry + offY, bottom = r.bottom != null ? Number(r.bottom) + offY : y + h;
    if (w < 4 || h < 4 || bottom < -150 || y > vh + 150 || isOccluded(el, localDoc, rx + w / 2, ry + h / 2, hosts)) return;
    const txt = norm(el.innerText || attr(el, "aria-label") || attr(el, "title") || el.textContent, 120).toLowerCase();
    if (!txt || !q) return;
    const score = txt === q ? 120 : txt.includes(q) ? 100 : words.filter((wd) => txt.includes(wd)).length * 20;
    if (score > bestScore) { bestScore = score; best = { el, txt: txt.slice(0, 100), rect: { x: Math.round(x), y: Math.round(y), width: Math.round(w), height: Math.round(h) } }; }
  };
  const walk = (node, localDoc, offX, offY, hosts, depth) => {
    if (!node || depth > 28 || isOwn(node)) return;
    visited += 1;
    const t = tagOf(node), role = norm(attr(node, "role"), 30).toLowerCase();
    if (ITAGS.has(t) || IROLES.has(role) || node.isContentEditable) evalEl(node, localDoc, offX, offY, hosts);
    if (node.shadowRoot) {
      for (const sc of node.shadowRoot.children || node.shadowRoot.childNodes || []) if (sc && (sc.nodeType === 1 || sc.tagName)) walk(sc, localDoc, offX, offY, hosts.concat(node), depth + 1);
    }
    if (t === "iframe") {
      try {
        const idoc = node.contentDocument, iroot = idoc?.body || idoc?.documentElement;
        if (iroot) {
          const ir = typeof node.getBoundingClientRect === "function" ? node.getBoundingClientRect() : { x: 0, y: 0 };
          walk(iroot, idoc, offX + Number(ir.left ?? ir.x ?? 0), offY + Number(ir.top ?? ir.y ?? 0), [], depth + 1);
        }
      } catch { /* cross-origin */ }
      return;
    }
    for (const ch of node.children || node.childNodes || []) if (ch && (ch.nodeType === 1 || ch.tagName)) walk(ch, localDoc, offX, offY, hosts, depth + 1);
  };
  const root = doc.body || doc.documentElement;
  if (root) walk(root, doc, 0, 0, [], 0);
  if (visited <= 1 && typeof doc.querySelectorAll === "function") {
    for (const el of doc.querySelectorAll(FALLBACK_SEL) || []) if (!isOwn(el)) evalEl(el, doc, 0, 0, []);
  }
  if (!best || bestScore < 20) return { clicked: false, reason: "not_found" };
  if (!opts?.allowDestructive && RED_RE.test(best.txt)) return { clicked: false, blocked_red: true, reason: "red_destructive_ui", label: best.txt, rect: best.rect };
  const fpErr = checkFp(best.el);
  if (fpErr) return fpErr;
  best.el.scrollIntoView?.({ behavior: "instant", block: "center" });
  best.el.click?.();
  return { clicked: true, label: best.txt, rect: best.rect };
}

const OpenDiveDomMap = { captureDomMapInPage, clickInteractiveInPage };
globalThis.OpenDiveDomMap = OpenDiveDomMap;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveDomMap;
