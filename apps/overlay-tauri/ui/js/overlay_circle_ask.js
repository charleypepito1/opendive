// Circle-to-Ask interactive lasso overlay (Option+D on macOS, Alt+D on Windows/Linux).
(function attachCircleAsk(global) {
  function setOverlayClickthrough(ignore) {
    const inv = global.__TAURI__?.core?.invoke ?? global.__TAURI_INTERNALS__?.invoke;
    if (typeof inv === "function") void inv("set_overlay_clickthrough", { ignore: Boolean(ignore) });
  }

  const DEFAULT_QUESTION = "What does this do?";

  function createCircleAsk(root, sendEvent) {
    const svg = root.querySelector("svg");
    let active = false;
    let dragging = false;
    let points = [];
    let pathEl = null;
    let barEl = null;
    let inputEl = null;
    let badgeEl = null;

    function cancel() {
      const wasActive = active;
      active = false;
      dragging = false;
      points = [];
      if (pathEl) { pathEl.remove(); pathEl = null; }
      if (barEl) { barEl.remove(); barEl = null; }
      inputEl = null;
      badgeEl = null;
      root.classList.remove("circle-ask-active");
      global.document?.documentElement?.classList?.remove("circle-ask-active");
      global.document?.documentElement?.style?.removeProperty("pointer-events");
      root.style.removeProperty("pointer-events");
      if (wasActive) setOverlayClickthrough(true);
    }

    function setQuestion(q) {
      const clean = typeof q === "string" ? q.trim() : "";
      root.dataset.circleQuestion = clean || DEFAULT_QUESTION;
      if (inputEl) inputEl.value = clean && clean !== DEFAULT_QUESTION ? clean : "";
    }

    function start(question = "") {
      cancel();
      active = true;
      global.document?.documentElement?.classList?.add("circle-ask-active");
      global.document?.documentElement?.style?.setProperty("pointer-events", "auto", "important");
      root.classList.add("circle-ask-active");
      root.style.setProperty("pointer-events", "auto", "important");
      const explicitQ = typeof question === "string" ? question.trim() : "";
      root.dataset.circleQuestion = explicitQ || DEFAULT_QUESTION;

      barEl = document.createElement("div");
      barEl.className = "od-circle-bar od-circle-hint";
      barEl.style.setProperty("pointer-events", "auto", "important");

      badgeEl = document.createElement("span");
      badgeEl.className = "od-circle-badge";
      badgeEl.textContent = "CIRCLE TO ASK";

      inputEl = document.createElement("input");
      inputEl.type = "text";
      inputEl.className = "od-circle-input";
      inputEl.placeholder = "Optional: type a question, then circle · or just circle to explain";
      inputEl.setAttribute("aria-label", "Optional question for circled region");
      inputEl.setAttribute("autocomplete", "off");
      inputEl.setAttribute("spellcheck", "false");
      if (explicitQ && explicitQ !== DEFAULT_QUESTION) inputEl.value = explicitQ;
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          cancel();
        } else if (e.key === "Enter") {
          e.preventDefault();
          if (badgeEl) badgeEl.textContent = "NOW CIRCLE";
          inputEl?.blur?.();
        }
      });

      const escBtn = document.createElement("button");
      escBtn.type = "button";
      escBtn.className = "od-circle-esc";
      escBtn.textContent = "ESC";
      escBtn.title = "Cancel Circle-to-Ask";
      escBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); cancel(); });

      barEl.appendChild(badgeEl);
      barEl.appendChild(inputEl);
      barEl.appendChild(escBtn);
      root.appendChild(barEl);

      setOverlayClickthrough(false);
      inputEl.focus?.();
      if (typeof global.setTimeout === "function") global.setTimeout(() => { if (active) inputEl?.focus?.(); }, 25);
    }

    root.addEventListener("pointerdown", (e) => {
      if (!active) return;
      if (e.target && typeof e.target.closest === "function" && e.target.closest(".od-circle-bar")) return;
      if (e.button === 2) { e.preventDefault(); cancel(); return; }
      e.preventDefault();
      inputEl?.blur?.();
      try { root.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
      dragging = true;
      points = [[e.clientX, e.clientY]];
      pathEl = document.createElementNS("http://www.w3.org/2000/svg", "path");
      pathEl.setAttribute("fill", "rgba(224, 163, 59, 0.14)");
      pathEl.setAttribute("stroke", "#e0a33b");
      pathEl.setAttribute("stroke-width", "2.5");
      pathEl.setAttribute("stroke-linecap", "round");
      pathEl.setAttribute("stroke-linejoin", "round");
      pathEl.style.fill = "rgba(224, 163, 59, 0.14)";
      pathEl.style.stroke = "#e0a33b";
      svg?.appendChild(pathEl);
    });

    root.addEventListener("contextmenu", (e) => {
      if (!active) return;
      if (e.target && typeof e.target.closest === "function" && e.target.closest(".od-circle-bar")) return;
      e.preventDefault();
      cancel();
    });

    root.addEventListener("pointermove", (e) => {
      if (!active || !dragging || !pathEl) return;
      points.push([e.clientX, e.clientY]);
      const d = points.map((p, i) => `${i === 0 ? "M" : "L"}${p[0]} ${p[1]}`).join(" ");
      pathEl.setAttribute("d", d);
    });

    function finishDrag(e) {
      if (!active || !dragging) return;
      if (e?.pointerId != null) { try { root.releasePointerCapture?.(e.pointerId); } catch { /* ignore */ } }
      const xs = points.map((p) => p[0]);
      const ys = points.map((p) => p[1]);
      const rawMinX = Math.min(...xs);
      const rawMinY = Math.min(...ys);
      const rawW = Math.max(...xs) - rawMinX;
      const rawH = Math.max(...ys) - rawMinY;
      const minX = rawW < 12 ? Math.max(0, rawMinX - 24) : rawMinX;
      const minY = rawH < 12 ? Math.max(0, rawMinY - 24) : rawMinY;
      const width = rawW < 12 ? 48 : Math.max(28, rawW);
      const height = rawH < 12 ? 48 : Math.max(28, rawH);
      const typed = (inputEl?.value || "").trim();
      const question = typed || root.dataset.circleQuestion || DEFAULT_QUESTION;
      cancel();
      if (typeof sendEvent === "function") {
        sendEvent({
          type: "circle_ask",
          bounds: { x: Math.round(minX), y: Math.round(minY), width: Math.round(width), height: Math.round(height) },
          question,
        });
      }
    }

    root.addEventListener("pointerup", finishDrag);
    global.addEventListener("pointerup", finishDrag);

    global.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && active) cancel();
      if (e.altKey && (e.code === "KeyD" || e.key === "d" || e.key === "D" || e.key === "\u2202") && !active) {
        e.preventDefault();
        start();
      }
    });

    return { start, cancel, setQuestion, isActive: () => active };
  }

  global.OpenDiveCircleAsk = { create: createCircleAsk };
})(typeof window !== "undefined" ? window : globalThis);
