// OpenDive Turbo Browser Bridge — 1-Click Pairing Popup Controller.
// Pure DOM textContent updates; zero eval, zero innerHTML, loopback 127.0.0.1 only.

const FALLBACK_EXTENSION_ID = "ceokckepdjjfebjegdeeiiellnejnnid";

function formatConnectionState(status) {
  if (!status || typeof status !== "object") {
    return { state: "offline", label: "Daemon Offline" };
  }
  if (status.connected && status.authenticated) {
    return { state: "connected", label: "Connected · Authenticated" };
  }
  if (!status.hasToken) {
    return { state: "needs_token", label: "Pairing Token Needed" };
  }
  return { state: "offline", label: "Daemon Offline" };
}

function formatBlindfoldLabel(blindfold) {
  if (!blindfold || typeof blindfold !== "object") return "Active · Incognito Blocked";
  if (blindfold.enabled === false) return "Disabled";
  return blindfold.block_incognito === false ? "Active" : "Active · Incognito Blocked";
}

function sendRuntimeMessage(msg) {
  return new Promise((resolve) => {
    const rt = globalThis.chrome?.runtime;
    if (!rt || typeof rt.sendMessage !== "function") {
      resolve({ ok: false, error: "Chrome runtime unavailable" });
      return;
    }
    try {
      const maybePromise = rt.sendMessage(msg, (resp) => {
        const lastErr = rt.lastError;
        if (lastErr) resolve({ ok: false, error: lastErr.message || String(lastErr) });
        else resolve(resp || { ok: false, error: "No response from background worker" });
      });
      if (maybePromise && typeof maybePromise.then === "function") {
        maybePromise.then((r) => resolve(r || { ok: false })).catch((err) => resolve({ ok: false, error: String(err) }));
      }
    } catch (err) {
      resolve({ ok: false, error: String(err?.message || err) });
    }
  });
}

function initPopup(doc = globalThis.document, timers = globalThis) {
  if (!doc || typeof doc.getElementById !== "function") return null;
  const $ = (id) => doc.getElementById(id);
  const statusPill = $("status-pill");
  const extIdEl = $("ext-id");
  const blindfoldEl = $("blindfold-status");
  const endpointEl = $("ws-endpoint");
  const tokenInput = $("token-input");
  const form = $("pair-form");
  const btnSave = $("btn-save-pair");
  const btnReconnect = $("btn-reconnect");
  const feedbackEl = $("popup-feedback");

  const setFeedback = (text, tone = "") => {
    if (!feedbackEl) return;
    feedbackEl.textContent = text || "";
    if (tone) feedbackEl.dataset.tone = tone;
    else delete feedbackEl.dataset.tone;
  };

  function applyStatus(status) {
    const conn = formatConnectionState(status);
    if (statusPill) {
      statusPill.textContent = conn.label;
      statusPill.dataset.state = conn.state;
    }
    if (extIdEl) {
      const id = status?.extensionId || globalThis.chrome?.runtime?.id || FALLBACK_EXTENSION_ID;
      extIdEl.textContent = id;
    }
    if (blindfoldEl) {
      blindfoldEl.textContent = formatBlindfoldLabel(status?.blindfold);
    }
    if (endpointEl) {
      const port = Number.isInteger(status?.port) && status.port > 0 ? status.port : 18766;
      endpointEl.textContent = `ws://127.0.0.1:${port}/browser`;
    }
    return conn;
  }

  async function refreshStatus() {
    const resp = await sendRuntimeMessage({ type: "get_status" });
    if (resp && resp.ok !== false) {
      return applyStatus(resp);
    }
    applyStatus(null);
    return { state: "offline", label: "Daemon Offline" };
  }

  async function saveAndPair(ev) {
    if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
    const token = String(tokenInput?.value || "").trim();
    if (!token) {
      setFeedback("Paste your pairing token from OpenDive Setup.", "warn");
      return { ok: false, error: "empty_token" };
    }
    if (btnSave) btnSave.disabled = true;
    setFeedback("Saving token and pairing…");
    try {
      const resp = await sendRuntimeMessage({ type: "set_pairing_token", token });
      if (!resp || resp.ok === false) {
        setFeedback(resp?.error || "Failed to save pairing token.", "warn");
        return { ok: false, error: resp?.error || "save_failed" };
      }
      if (tokenInput) tokenInput.value = "";
      setFeedback("Token saved — connecting to daemon…", "ok");
      await refreshStatus();
      if (typeof timers.setTimeout === "function") {
        timers.setTimeout(() => void refreshStatus(), 400);
      }
      return { ok: true };
    } finally {
      if (btnSave) btnSave.disabled = false;
    }
  }

  async function triggerReconnect() {
    if (btnReconnect) btnReconnect.disabled = true;
    setFeedback("Reconnecting to 127.0.0.1…");
    try {
      const resp = await sendRuntimeMessage({ type: "reconnect" });
      if (!resp || resp.ok === false) {
        setFeedback(resp?.error || "Reconnect failed.", "warn");
        return { ok: false };
      }
      await refreshStatus();
      if (typeof timers.setTimeout === "function") {
        timers.setTimeout(() => void refreshStatus(), 350);
      }
      setFeedback("Reconnect triggered.", "ok");
      return { ok: true };
    } finally {
      if (btnReconnect) btnReconnect.disabled = false;
    }
  }

  if (form) form.addEventListener("submit", (ev) => { void saveAndPair(ev); });
  if (btnReconnect) btnReconnect.addEventListener("click", () => { void triggerReconnect(); });

  void refreshStatus();
  return { refreshStatus, saveAndPair, triggerReconnect, applyStatus };
}

if (typeof document !== "undefined" && typeof module === "undefined") {
  initPopup(document, window);
}

const OpenDivePopup = { formatConnectionState, formatBlindfoldLabel, sendRuntimeMessage, initPopup };
globalThis.OpenDivePopup = OpenDivePopup;
if (typeof module !== "undefined" && module.exports) module.exports = OpenDivePopup;
