// OpenDive MV3 Extension Helpers: Blindfold, Pinned Document Identity, domRevision & DOM Text Injection.
// Pure isolated-world JS; loaded by background.js via importScripts() and testable in Node.

const DEFAULT_BLINDFOLD_POLICY = Object.freeze({
  enabled: true,
  block_incognito: true,
  app_patterns: ["(?i)\\b1password\\b", "(?i)\\bbitwarden\\b", "(?i)\\bkeepass(xc)?\\b", "(?i)\\bkeychain access\\b", "(?i)\\bpinentry\\b"],
  window_title_patterns: ["(?i)\\bprivate browsing\\b", "(?i)\\bincognito\\b", "(?i)\\binprivate\\b", "(?i)\\b(ssh|gpg)\\s+(passphrase|pinentry)\\b"],
  url_patterns: ["(?i)\\b(chase|wellsfargo|bankofamerica|citibank|schwab|fidelity|vanguard)\\.com\\b", "(?i)\\b(banking|brokerage|vault|signin|oauth)\\b"],
  custom_patterns: [],
});

function compileRegexPattern(raw) {
  if (typeof raw !== "string" || !raw) return null;
  let source = raw, flags = "";
  if (/^\(\?i\)/.test(source)) { source = source.slice(4); flags += "i"; }
  try { return new RegExp(source, flags); }
  catch { return new RegExp(source.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "i"); }
}

function normalizeBlindfoldPolicy(policy) {
  const src = policy && typeof policy === "object" ? policy : DEFAULT_BLINDFOLD_POLICY;
  const arr = (v, fb) => (Array.isArray(v) ? v.filter((s) => typeof s === "string" && s) : fb);
  return {
    enabled: src.enabled !== false,
    block_incognito: src.block_incognito !== false,
    app_patterns: arr(src.app_patterns, DEFAULT_BLINDFOLD_POLICY.app_patterns),
    window_title_patterns: arr(src.window_title_patterns, DEFAULT_BLINDFOLD_POLICY.window_title_patterns),
    url_patterns: arr(src.url_patterns, DEFAULT_BLINDFOLD_POLICY.url_patterns),
    custom_patterns: arr(src.custom_patterns, []),
  };
}

function matchesAnyPattern(patterns, value) {
  if (!value) return null;
  for (const raw of patterns) {
    const rx = compileRegexPattern(raw);
    if (rx && rx.test(value)) return raw;
  }
  return null;
}

function checkTabBlindfold(tab, policy) {
  const cfg = normalizeBlindfoldPolicy(policy);
  if (!cfg.enabled || !tab || typeof tab !== "object") return { blocked: false, code: null, reason: "" };
  if (cfg.block_incognito && Boolean(tab.incognito)) {
    return { blocked: true, code: "blindfold_blocked", matched_field: "incognito", matched_pattern: "block_incognito", reason: "Incognito/InPrivate tab blocked by extension blindfold" };
  }
  const url = String(tab.url || ""), title = String(tab.title || "");
  const checks = [["active_url", url, cfg.url_patterns], ["active_window_title", title, cfg.window_title_patterns], ["active_url", url, cfg.custom_patterns], ["active_window_title", title, cfg.custom_patterns]];
  for (const [field, value, patterns] of checks) {
    const matched = matchesAnyPattern(patterns, value);
    if (matched) return { blocked: true, code: "blindfold_blocked", matched_field: field, matched_pattern: matched, reason: `Sensitive ${field} blocked by extension blindfold` };
  }
  return { blocked: false, code: null, reason: "" };
}

/**
 * Self-contained idempotent structural MutationObserver installer (window.__odDomRev >= 1).
 * Increments on structural childList and interactive attribute mutations while filtering
 * high-frequency media/progress/animation chatter.
 */
function installDomRevisionObserver() {
  const win = typeof window !== "undefined" ? window : globalThis;
  if (!Number.isInteger(win.__odDomRev) || win.__odDomRev < 1) win.__odDomRev = 1;
  if (win.__odDomRevObserverInstalled) return win.__odDomRev;

  const NOISE_TAGS = new Set(["video", "audio", "source", "track", "progress", "canvas", "svg", "path", "style", "script"]);
  const STRUCTURAL_ATTRS = new Set(["href", "disabled", "aria-expanded", "aria-checked", "hidden"]);
  const INTERACTIVE_TAGS = new Set(["a", "button", "input", "textarea", "select", "option", "form", "dialog", "details", "summary"]);
  const isMediaNoise = (node) => {
    if (!node || !node.tagName) return false;
    if (NOISE_TAGS.has(String(node.tagName).toLowerCase())) return true;
    const role = String(node.getAttribute?.("role") || "").toLowerCase();
    return role === "progressbar" || role === "slider";
  };
  const isInteractiveNode = (node) => {
    if (!node || !node.tagName || isMediaNoise(node)) return false;
    if (INTERACTIVE_TAGS.has(String(node.tagName).toLowerCase())) return true;
    return Boolean(node.isContentEditable || node.getAttribute?.("role") || node.getAttribute?.("tabindex") != null || node.getAttribute?.("contenteditable") === "true");
  };
  const hasElementNodes = (list) => {
    if (!list || !list.length) return false;
    for (const n of list) { if (n && n.nodeType === 1 && !isMediaNoise(n)) return true; }
    return false;
  };

  if (typeof MutationObserver === "function" && typeof document !== "undefined") {
    const root = document.documentElement || document.body || document;
    if (root) {
      const obs = new MutationObserver((records) => {
        let structural = false;
        for (const rec of records) {
          if (!rec || isMediaNoise(rec.target)) continue;
          if (rec.type === "childList") {
            if (hasElementNodes(rec.addedNodes) || hasElementNodes(rec.removedNodes)) { structural = true; break; }
          } else if (rec.type === "attributes") {
            const attr = String(rec.attributeName || "").toLowerCase();
            if (attr === "aria-valuenow" || attr === "aria-valuetext" || attr === "style") continue;
            if (STRUCTURAL_ATTRS.has(attr) || (attr === "class" && isInteractiveNode(rec.target))) { structural = true; break; }
          }
        }
        if (structural) win.__odDomRev = (Number.isInteger(win.__odDomRev) ? win.__odDomRev : 1) + 1;
      });
      obs.observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ["href", "disabled", "aria-expanded", "aria-checked", "hidden", "class"] });
      win.__odDomRevObserver = obs;
      win.__odDomRevObserverInstalled = true;
    }
  }
  return win.__odDomRev;
}

/** Compute a lightweight deterministic fingerprint for an interactive DOM element. */
function computeElementFingerprint(el) {
  if (!el || !el.tagName) return null;
  const norm = (v, maxLen = 80) => String(v ?? "").trim().replace(/\s+/g, " ").slice(0, maxLen);
  return {
    tag: String(el.tagName).toLowerCase(),
    role: norm(el.getAttribute?.("role"), 40).toLowerCase(),
    id: norm(el.id, 80),
    name: norm(el.getAttribute?.("name"), 80),
    text: norm(el.innerText ?? el.textContent, 80),
    ariaLabel: norm(el.getAttribute?.("aria-label"), 80),
  };
}

/**
 * Self-contained page-context document identity & freshness check.
 * Detects cross-origin change (`tab_identity_changed`), SPA pushState href drift,
 * domRevision staleness, and optional elementFingerprint mismatch (`target_stale`).
 */
function verifyPinnedDocumentInPage(pin) {
  const win = typeof window !== "undefined" ? window : globalThis;
  const loc = win.location || globalThis.location || {};
  const curOrigin = String(loc.origin || ""), curHref = String(loc.href || "");
  const curRev = Number.isInteger(win.__odDomRev) && win.__odDomRev >= 1 ? win.__odDomRev : 1;
  const current = { origin: curOrigin, href: curHref, domRevision: curRev };
  if (!pin || typeof pin !== "object") return { ok: true, current };

  const expectedOrigin = pin.origin ? String(pin.origin) : "";
  if (expectedOrigin && curOrigin !== expectedOrigin) {
    return { ok: false, errorCode: "tab_identity_changed", detail: "origin_mismatch", current };
  }
  const expectedHref = pin.href ? String(pin.href) : "";
  if (expectedHref && curHref !== expectedHref) {
    return { ok: false, errorCode: "target_stale", detail: "href_drift", current };
  }
  const rawRev = pin.domRevision ?? pin.dom_revision;
  if (rawRev != null) {
    const expectedRev = Number(rawRev);
    const strict = pin.strictRevision !== false && pin.strict_revision !== false;
    const maxDrift = strict ? 0 : Math.max(0, Number(pin.maxRevisionDrift ?? pin.max_revision_drift ?? 0));
    if (Number.isFinite(expectedRev) && Math.abs(curRev - expectedRev) > maxDrift) {
      return { ok: false, errorCode: "target_stale", detail: "dom_revision_mismatch", current };
    }
  }
  const fp = pin.elementFingerprint ?? pin.element_fingerprint;
  if (fp && typeof fp === "object" && pin.selector && typeof document !== "undefined") {
    let el = null;
    try { el = document.querySelector(String(pin.selector)); } catch { el = null; }
    if (!el) return { ok: false, errorCode: "target_stale", detail: "element_missing", current };
    const norm = (v, m = 80) => String(v ?? "").trim().replace(/\s+/g, " ").slice(0, m);
    const actual = {
      tag: String(el.tagName || "").toLowerCase(), role: norm(el.getAttribute?.("role"), 40).toLowerCase(),
      id: norm(el.id, 80), name: norm(el.getAttribute?.("name"), 80),
      text: norm(el.innerText ?? el.textContent, 80), ariaLabel: norm(el.getAttribute?.("aria-label"), 80),
    };
    for (const k of ["tag", "role", "id", "name", "text", "ariaLabel"]) {
      if (fp[k] && actual[k] !== String(fp[k])) {
        return { ok: false, errorCode: "target_stale", detail: `element_fingerprint_mismatch:${k}`, current };
      }
    }
  }
  return { ok: true, current };
}

/**
 * Self-contained page-context function for chrome.scripting.executeScript().
 * Verifies optional pin, enforces password Blindfold, and runs Track-1 Tier 1A/1B with rAF readback.
 */
function domTypeTextInPage(params) {
  const win = typeof window !== "undefined" ? window : globalThis;
  const pin = params?.pin;
  if (pin && typeof pin === "object") {
    const loc = win.location || globalThis.location || {};
    const curRev = Number.isInteger(win.__odDomRev) && win.__odDomRev >= 1 ? win.__odDomRev : 1;
    const current = { origin: String(loc.origin || ""), href: String(loc.href || ""), domRevision: curRev };
    if (pin.origin && current.origin !== String(pin.origin)) {
      return Promise.resolve({ ok: false, errorCode: "tab_identity_changed", error: "origin_mismatch", detail: "origin_mismatch", current });
    }
    if (pin.href && current.href !== String(pin.href)) {
      return Promise.resolve({ ok: false, errorCode: "target_stale", error: "href_drift", detail: "href_drift", current });
    }
    const rawRev = pin.domRevision ?? pin.dom_revision;
    if (rawRev != null) {
      const strict = pin.strictRevision !== false && pin.strict_revision !== false;
      const maxDrift = strict ? 0 : Math.max(0, Number(pin.maxRevisionDrift ?? pin.max_revision_drift ?? 0));
      if (Math.abs(curRev - Number(rawRev)) > maxDrift) {
        return Promise.resolve({ ok: false, errorCode: "target_stale", error: "dom_revision_mismatch", detail: "dom_revision_mismatch", current });
      }
    }
  }

  const text = String(params?.text ?? "");
  const selector = params?.selector ? String(params.selector) : "";
  const query = params?.query ? String(params.query).trim().toLowerCase() : "";
  const replace = Boolean(params?.replace), submit = Boolean(params?.submit);
  const allowPassword = Boolean(params?.allow_password_field);

  const isPasswordEl = (node) => {
    if (!node || !node.tagName) return false;
    const t = String(node.getAttribute?.("type") || node.type || "").toLowerCase();
    const ac = String(node.getAttribute?.("autocomplete") || "").toLowerCase();
    return (node.tagName.toLowerCase() === "input" && t === "password") || ac === "current-password" || ac === "new-password";
  };
  const isEditable = (node) => {
    if (!node || !node.tagName) return false;
    const t = node.tagName.toLowerCase();
    if (t === "input" || t === "textarea" || t === "select") return !node.disabled && !node.readOnly;
    return Boolean(node.isContentEditable || node.getAttribute?.("contenteditable") === "true");
  };
  const findTarget = () => {
    if (selector) { try { const direct = document.querySelector(selector); if (direct) return direct; } catch { return null; } }
    if (query) {
      for (const el of document.querySelectorAll("input, textarea, select, [contenteditable='true'], [contenteditable=''], [role='textbox']")) {
        const lbl = [el.getAttribute?.("aria-label"), el.getAttribute?.("placeholder"), el.getAttribute?.("name"), el.getAttribute?.("title"), el.id].filter(Boolean).join(" ").toLowerCase();
        if (lbl.includes(query) && isEditable(el)) return el;
      }
    }
    return isEditable(document.activeElement) ? document.activeElement : null;
  };
  const waitNextFrame = () => new Promise((r) => (typeof requestAnimationFrame === "function" ? requestAnimationFrame(() => r()) : setTimeout(r, 16)));

  const el = findTarget();
  if (!el) return Promise.resolve({ ok: false, error: "target_not_found", reason: "No editable target element found" });
  const fp = pin?.elementFingerprint ?? pin?.element_fingerprint;
  if (fp && typeof fp === "object") {
    const norm = (v, m = 80) => String(v ?? "").trim().replace(/\s+/g, " ").slice(0, m);
    const actual = {
      tag: String(el.tagName || "").toLowerCase(), role: norm(el.getAttribute?.("role"), 40).toLowerCase(),
      id: norm(el.id, 80), name: norm(el.getAttribute?.("name"), 80),
      text: norm(el.innerText ?? el.textContent, 80), ariaLabel: norm(el.getAttribute?.("aria-label"), 80),
    };
    for (const k of ["tag", "role", "id", "name", "text", "ariaLabel"]) {
      if (fp[k] && actual[k] !== String(fp[k])) {
        return Promise.resolve({ ok: false, errorCode: "target_stale", error: "element_fingerprint_mismatch", detail: `element_fingerprint_mismatch:${k}` });
      }
    }
  }

  const redacted = isPasswordEl(el);
  if (redacted && !allowPassword) {
    return Promise.resolve({ ok: false, error: "blindfold_blocked", code: "blindfold_blocked", reason: "Password field blocked by blindfold", value_redacted: true });
  }
  const tag = el.tagName.toLowerCase();

  if (tag === "input" || tag === "textarea" || tag === "select") {
    const proto = tag === "input" ? globalThis.HTMLInputElement?.prototype : tag === "textarea" ? globalThis.HTMLTextAreaElement?.prototype : globalThis.HTMLSelectElement?.prototype;
    const desc = proto ? Object.getOwnPropertyDescriptor(proto, "value") : null;
    if (!desc || typeof desc.set !== "function") return Promise.resolve({ ok: false, tier: "1A", error: "native_setter_unavailable", value_redacted: redacted });
    el.focus?.();
    const prevValue = String(el.value ?? "");
    let nextValue = text;
    if (!replace && tag !== "select") {
      const start = typeof el.selectionStart === "number" ? el.selectionStart : prevValue.length;
      const end = typeof el.selectionEnd === "number" ? el.selectionEnd : prevValue.length;
      nextValue = prevValue.slice(0, start) + text + prevValue.slice(end);
    }
    desc.set.call(el, nextValue);
    let inputEvt;
    try { inputEvt = new InputEvent("input", { bubbles: true, cancelable: false, inputType: "insertText", data: text }); }
    catch { inputEvt = new Event("input", { bubbles: true }); }
    el.dispatchEvent(inputEvt);
    el.dispatchEvent(new Event("change", { bubbles: true }));
    if (submit) { el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true })); el.form?.requestSubmit?.(); }
    return waitNextFrame().then(() => {
      const readback = String(el.value ?? ""), verified = readback === nextValue;
      const out = { ok: verified, tier: "1A", tag, readback_verified: verified, value_redacted: redacted, length: readback.length, length_delta: readback.length - prevValue.length };
      if (!redacted) out.value_preview = readback.slice(0, 120);
      if (!verified) out.reason = "readback_mismatch";
      return out;
    });
  }

  if (el.isContentEditable || el.getAttribute?.("contenteditable") === "true" || el.getAttribute?.("contenteditable") === "") {
    el.focus?.();
    const active = document.activeElement;
    if (active !== el && !el.contains?.(active)) return Promise.resolve({ ok: false, tier: "1B", error: "focus_failed", escalate: "1C", value_redacted: redacted });
    const beforeText = String(el.textContent ?? "");
    if (replace) { try { document.execCommand("selectAll", false, null); document.execCommand("delete", false, null); } catch { /* rely on readback */ } }
    const lines = text.split("\n");
    let allExecOk = true;
    for (let i = 0; i < lines.length; i += 1) {
      if (i > 0 && !(typeof document.execCommand === "function" && document.execCommand("insertLineBreak", false, null))) {
        el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
      }
      if (!(typeof document.execCommand === "function" && document.execCommand("insertText", false, lines[i]))) allExecOk = false;
    }
    if (submit) el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
    return waitNextFrame().then(() => {
      const afterText = String(el.textContent ?? "");
      const expected = replace ? afterText.includes(text.replace(/\n/g, "")) || afterText === text : afterText !== beforeText && afterText.includes(lines[0]);
      const verified = text.length === 0 ? true : expected;
      const out = { ok: verified, tier: "1B", tag, exec_command_ok: allExecOk, readback_verified: verified, value_redacted: redacted, length: afterText.length, length_delta: afterText.length - beforeText.length };
      if (!redacted) out.value_preview = afterText.slice(0, 120);
      if (!verified) { out.escalate = "1C"; out.reason = "readback_mismatch"; }
      return out;
    });
  }
  return Promise.resolve({ ok: false, error: "unsupported_target", escalate: "1C", tag });
}

const OpenDiveDomPin = {
  DEFAULT_BLINDFOLD_POLICY, compileRegexPattern, normalizeBlindfoldPolicy, checkTabBlindfold,
  installDomRevisionObserver, computeElementFingerprint, verifyPinnedDocumentInPage, domTypeTextInPage,
};
globalThis.OpenDiveDomPin = OpenDiveDomPin;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDiveDomPin;
