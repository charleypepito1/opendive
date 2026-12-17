// OpenDive MV3 Extension Helpers: Extension-Side Blindfold & Track-1 Tier 1A/1B DOM Text Injection.
// Pure isolated-world JS; loaded by background.js via importScripts() and testable in Node.

const DEFAULT_BLINDFOLD_POLICY = Object.freeze({
  enabled: true,
  block_incognito: true,
  app_patterns: [
    "(?i)\\b1password\\b",
    "(?i)\\bbitwarden\\b",
    "(?i)\\bkeepass(xc)?\\b",
    "(?i)\\bkeychain access\\b",
    "(?i)\\bpinentry\\b",
  ],
  window_title_patterns: [
    "(?i)\\bprivate browsing\\b",
    "(?i)\\bincognito\\b",
    "(?i)\\binprivate\\b",
    "(?i)\\b(ssh|gpg)\\s+(passphrase|pinentry)\\b",
  ],
  url_patterns: [
    "(?i)\\b(chase|wellsfargo|bankofamerica|citibank|schwab|fidelity|vanguard)\\.com\\b",
    "(?i)\\b(banking|brokerage|vault|signin|oauth)\\b",
  ],
  custom_patterns: [],
});

function compileRegexPattern(raw) {
  if (typeof raw !== "string" || !raw) return null;
  let source = raw;
  let flags = "";
  const inlineIgnoreCase = /^\(\?i\)/.test(source);
  if (inlineIgnoreCase) {
    source = source.slice(4);
    flags += "i";
  }
  try {
    return new RegExp(source, flags);
  } catch {
    const escaped = source.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return new RegExp(escaped, "i");
  }
}

function normalizeBlindfoldPolicy(policy) {
  const src = policy && typeof policy === "object" ? policy : DEFAULT_BLINDFOLD_POLICY;
  const arr = (v, fallback) => (Array.isArray(v) ? v.filter((s) => typeof s === "string" && s) : fallback);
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

/**
 * Evaluate extension-side Blindfold on a tab descriptor BEFORE any DOM inspection or mutation.
 * @param {{ url?: string, title?: string, incognito?: boolean } | null} tab
 * @param {Record<string, any> | null} [policy]
 */
function checkTabBlindfold(tab, policy) {
  const cfg = normalizeBlindfoldPolicy(policy);
  if (!cfg.enabled) return { blocked: false, code: null, reason: "" };
  if (!tab || typeof tab !== "object") return { blocked: false, code: null, reason: "" };

  if (cfg.block_incognito && Boolean(tab.incognito)) {
    return {
      blocked: true,
      code: "blindfold_blocked",
      matched_field: "incognito",
      matched_pattern: "block_incognito",
      reason: "Incognito/InPrivate tab blocked by extension blindfold",
    };
  }

  const url = String(tab.url || "");
  const title = String(tab.title || "");
  const checks = [
    ["active_url", url, cfg.url_patterns],
    ["active_window_title", title, cfg.window_title_patterns],
    ["active_url", url, cfg.custom_patterns],
    ["active_window_title", title, cfg.custom_patterns],
  ];
  for (const [field, value, patterns] of checks) {
    const matched = matchesAnyPattern(patterns, value);
    if (matched) {
      return {
        blocked: true,
        code: "blindfold_blocked",
        matched_field: field,
        matched_pattern: matched,
        reason: `Sensitive ${field} blocked by extension blindfold`,
      };
    }
  }
  return { blocked: false, code: null, reason: "" };
}

/**
 * Self-contained page-context function for chrome.scripting.executeScript().
 * Implements Track 1 Tier 1A (native prototype value setter + InputEvent/Event)
 * and Tier 1B (contenteditable execCommand('insertText')) with rAF readback
 * and strict password-field Blindfold redaction.
 */
function domTypeTextInPage(params) {
  const text = String(params?.text ?? "");
  const selector = params?.selector ? String(params.selector) : "";
  const query = params?.query ? String(params.query).trim().toLowerCase() : "";
  const replace = Boolean(params?.replace);
  const submit = Boolean(params?.submit);
  const allowPassword = Boolean(params?.allow_password_field);

  const isPasswordEl = (node) => {
    if (!node || !node.tagName) return false;
    const tag = node.tagName.toLowerCase();
    const type = String(node.getAttribute?.("type") || node.type || "").toLowerCase();
    const ac = String(node.getAttribute?.("autocomplete") || "").toLowerCase();
    return (tag === "input" && type === "password") || ac === "current-password" || ac === "new-password";
  };

  const isEditable = (node) => {
    if (!node || !node.tagName) return false;
    const tag = node.tagName.toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return !node.disabled && !node.readOnly;
    return Boolean(node.isContentEditable || node.getAttribute?.("contenteditable") === "true");
  };

  const findTarget = () => {
    if (selector) {
      try {
        const direct = document.querySelector(selector);
        if (direct) return direct;
      } catch {
        return null;
      }
    }
    if (query) {
      const candidates = document.querySelectorAll(
        "input, textarea, select, [contenteditable='true'], [contenteditable=''], [role='textbox']",
      );
      for (const el of candidates) {
        const label = [
          el.getAttribute?.("aria-label"),
          el.getAttribute?.("placeholder"),
          el.getAttribute?.("name"),
          el.getAttribute?.("title"),
          el.id,
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        if (label.includes(query) && isEditable(el)) return el;
      }
    }
    if (isEditable(document.activeElement)) return document.activeElement;
    return null;
  };

  const waitNextFrame = () =>
    new Promise((resolve) => {
      if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(() => resolve());
      } else {
        setTimeout(resolve, 16);
      }
    });

  const el = findTarget();
  if (!el) {
    return Promise.resolve({ ok: false, error: "target_not_found", reason: "No editable target element found" });
  }

  const redacted = isPasswordEl(el);
  if (redacted && !allowPassword) {
    return Promise.resolve({
      ok: false,
      error: "blindfold_blocked",
      code: "blindfold_blocked",
      reason: "Password field blocked by blindfold",
      value_redacted: true,
    });
  }

  const tag = el.tagName.toLowerCase();

  // Track 1 Tier 1A: <input>, <textarea>, <select> via native prototype value setter.
  if (tag === "input" || tag === "textarea" || tag === "select") {
    const proto =
      tag === "input"
        ? globalThis.HTMLInputElement?.prototype
        : tag === "textarea"
          ? globalThis.HTMLTextAreaElement?.prototype
          : globalThis.HTMLSelectElement?.prototype;
    const desc = proto ? Object.getOwnPropertyDescriptor(proto, "value") : null;
    if (!desc || typeof desc.set !== "function") {
      return Promise.resolve({ ok: false, tier: "1A", error: "native_setter_unavailable", value_redacted: redacted });
    }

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
    try {
      inputEvt = new InputEvent("input", { bubbles: true, cancelable: false, inputType: "insertText", data: text });
    } catch {
      inputEvt = new Event("input", { bubbles: true });
    }
    el.dispatchEvent(inputEvt);
    el.dispatchEvent(new Event("change", { bubbles: true }));

    if (submit) {
      el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
      el.form?.requestSubmit?.();
    }

    return waitNextFrame().then(() => {
      const readback = String(el.value ?? "");
      const verified = readback === nextValue;
      const out = {
        ok: verified,
        tier: "1A",
        tag,
        readback_verified: verified,
        value_redacted: redacted,
        length: readback.length,
        length_delta: readback.length - prevValue.length,
      };
      if (!redacted) out.value_preview = readback.slice(0, 120);
      if (!verified) out.reason = "readback_mismatch";
      return out;
    });
  }

  // Track 1 Tier 1B: contenteditable via document.execCommand('insertText') per line + rAF readback.
  if (el.isContentEditable || el.getAttribute?.("contenteditable") === "true" || el.getAttribute?.("contenteditable") === "") {
    el.focus?.();
    const active = document.activeElement;
    if (active !== el && !el.contains?.(active)) {
      return Promise.resolve({ ok: false, tier: "1B", error: "focus_failed", escalate: "1C", value_redacted: redacted });
    }
    const beforeText = String(el.textContent ?? "");
    if (replace) {
      try {
        document.execCommand("selectAll", false, null);
        document.execCommand("delete", false, null);
      } catch {
        // Continue to insertText and rely on rAF readback.
      }
    }
    const lines = text.split("\n");
    let allExecOk = true;
    for (let i = 0; i < lines.length; i += 1) {
      if (i > 0) {
        const enterOk = typeof document.execCommand === "function" && document.execCommand("insertLineBreak", false, null);
        if (!enterOk) {
          el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
        }
      }
      const inserted = typeof document.execCommand === "function" && document.execCommand("insertText", false, lines[i]);
      if (!inserted) allExecOk = false;
    }

    if (submit) {
      el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
    }

    return waitNextFrame().then(() => {
      const afterText = String(el.textContent ?? "");
      const expectedPresent = replace ? afterText.includes(text.replace(/\n/g, "")) || afterText === text : afterText !== beforeText && afterText.includes(lines[0]);
      const verified = text.length === 0 ? true : expectedPresent;
      const out = {
        ok: verified,
        tier: "1B",
        tag,
        exec_command_ok: allExecOk,
        readback_verified: verified,
        value_redacted: redacted,
        length: afterText.length,
        length_delta: afterText.length - beforeText.length,
      };
      if (!redacted) out.value_preview = afterText.slice(0, 120);
      if (!verified) {
        out.escalate = "1C";
        out.reason = "readback_mismatch";
      }
      return out;
    });
  }

  return Promise.resolve({ ok: false, error: "unsupported_target", escalate: "1C", tag });
}

const OpenDiveDomPin = {
  DEFAULT_BLINDFOLD_POLICY,
  compileRegexPattern,
  normalizeBlindfoldPolicy,
  checkTabBlindfold,
  domTypeTextInPage,
};

globalThis.OpenDiveDomPin = OpenDiveDomPin;
if (typeof module !== "undefined" && module.exports) {
  module.exports = OpenDiveDomPin;
}
