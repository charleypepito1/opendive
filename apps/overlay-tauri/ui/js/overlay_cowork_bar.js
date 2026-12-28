// Click-through top-center Co-Work status pill driven strictly by live daemon events.
(function attachCoWorkBar(global) {
  const VERIFIED_TTL_MS = 2600;
  const MAX_DETAIL_CHARS = 58;

  function trimText(raw) {
    const clean = String(raw || "").replace(/\s+/g, " ").trim();
    if (!clean) return "";
    return clean.length > MAX_DETAIL_CHARS ? `${clean.slice(0, MAX_DETAIL_CHARS - 3).trimEnd()}...` : clean;
  }

  function createCoWorkBar(root, timers, onStateChange) {
    const t = timers ?? global;
    const notify = () => { if (typeof onStateChange === "function") onStateChange(active); };
    let active = false;
    let blindfold = false;
    let barEl = null;
    let textEl = null;
    let hideTimer = null;

    function clearTimer() {
      if (hideTimer != null) {
        t.clearTimeout?.(hideTimer);
        hideTimer = null;
      }
    }

    function ensureElement() {
      if (barEl) return barEl;
      const doc = global.document;
      barEl = doc.createElement("div");
      barEl.className = "od-cowork-pill";
      barEl.setAttribute("role", "status");
      barEl.setAttribute("aria-live", "polite");

      const iconWrap = doc.createElement("span");
      iconWrap.className = "od-cowork-icon";
      const img = doc.createElement("img");
      img.setAttribute("src", "./icons/opendive-icon.svg");
      img.setAttribute("width", "18");
      img.setAttribute("height", "18");
      img.setAttribute("alt", "");
      iconWrap.appendChild(img);

      const brand = doc.createElement("span");
      brand.className = "od-cowork-brand";
      brand.textContent = "Co-Work";

      const sep = doc.createElement("span");
      sep.className = "od-cowork-sep";
      sep.setAttribute("aria-hidden", "true");

      textEl = doc.createElement("span");
      textEl.className = "od-cowork-text";

      barEl.appendChild(iconWrap);
      barEl.appendChild(brand);
      barEl.appendChild(sep);
      barEl.appendChild(textEl);
      root.appendChild(barEl);
      return barEl;
    }

    function show(detail, verified = false) {
      if (blindfold) return;
      clearTimer();
      active = true;
      const el = ensureElement();
      el.classList.toggle("is-verified", Boolean(verified));
      if (textEl) textEl.textContent = trimText(detail) || "Active";
      if (verified && typeof t.setTimeout === "function") {
        hideTimer = t.setTimeout(() => hide(), VERIFIED_TTL_MS);
      }
      notify();
    }

    function hide() {
      clearTimer();
      const wasActive = active;
      active = false;
      if (barEl) {
        barEl.remove();
        barEl = null;
        textEl = null;
      }
      if (wasActive) notify();
    }

    function dispatchEvent(event) {
      if (!event || typeof event !== "object") return;
      if (event.type === "blindfold_status") {
        blindfold = Boolean(event.active);
        if (blindfold) hide();
        return;
      }
      if (event.type === "state_changed") {
        if (event.blindfold_active) {
          blindfold = true;
          hide();
          return;
        }
        blindfold = false;
        if (active && event.state === "HELD") show("Paused - move mouse or resume");
        return;
      }
      if (event.type === "status_update") {
        const phase = String(event.phase || "");
        if (phase === "cowork_active") {
          show(event.detail || "Active", false);
        } else if (phase === "cowork_verified" && active) {
          show(event.detail || "Done", true);
        } else if (phase === "cowork_end") {
          hide();
        } else if (active && !blindfold && event.detail && (phase === "acting" || phase === "thinking" || phase === "seeing")) {
          show(event.detail, false);
        }
        return;
      }
      if (event.type === "confirm_request" && active) {
        show(event.title ? `Approval needed: ${event.title}` : "Waiting for approval", false);
        return;
      }
      if (event.type === "action_result" && active) {
        if (event.status === "ok") {
          if (hideTimer == null) show(event.message || "Done", true);
        } else {
          hide();
        }
      }
    }

    return { dispatchEvent, hide, isActive: () => active };
  }

  global.OpenDiveCoWorkBar = { create: createCoWorkBar };
})(typeof window !== "undefined" ? window : globalThis);
