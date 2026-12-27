// Circle-to-Ask interactive lasso overlay (Ctrl+Shift+D primary across macOS/Windows/Linux).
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
    let explicitQuestion = "";
    let points = [];
    let pendingBounds = null;
    let pathEl = null;
    let boxEl = null;
    let hintEl = null;
    let promptEl = null;
    let inputEl = null;

    function clearSelectionGraphics() {
      if (pathEl) { pathEl.remove(); pathEl = null; }
      if (boxEl) { boxEl.remove(); boxEl = null; }
      if (promptEl) { promptEl.remove(); promptEl = null; }
      inputEl = null;
      pendingBounds = null;
    }

    function cancel() {
      const wasActive = active;
      active = false;
      dragging = false;
      explicitQuestion = "";
      points = [];
      clearSelectionGraphics();
      if (hintEl) { hintEl.remove(); hintEl = null; }
      root.classList.remove("circle-ask-active");
      global.document?.documentElement?.classList?.remove("circle-ask-active");
      global.document?.documentElement?.style?.removeProperty("pointer-events");
      root.style.removeProperty("pointer-events");
      if (wasActive) setOverlayClickthrough(true);
    }

    function setQuestion(q) {
      const clean = typeof q === "string" ? q.trim() : "";
      explicitQuestion = clean;
      root.dataset.circleQuestion = clean || DEFAULT_QUESTION;
      if (inputEl) inputEl.value = clean && clean !== DEFAULT_QUESTION ? clean : "";
    }

    function submitSelection(bounds, customQuestion = "") {
      const typed = (customQuestion || inputEl?.value || "").trim();
      const question = typed || explicitQuestion || root.dataset.circleQuestion || DEFAULT_QUESTION;
      cancel();
      if (typeof sendEvent === "function") {
        sendEvent({ type: "circle_ask", bounds, question });
      }
    }

    function showSelectionPrompt(bounds) {
      pendingBounds = bounds;
      if (hintEl) { hintEl.remove(); hintEl = null; }
      if (promptEl) { promptEl.remove(); promptEl = null; }

      const vw = Number(global.innerWidth || 1280);
      const vh = Number(global.innerHeight || 800);
      const barW = Math.min(440, Math.max(280, vw - 32));
      const left = Math.round(Math.min(Math.max(16, bounds.x + bounds.width / 2 - barW / 2), Math.max(16, vw - barW - 16)));
      const belowTop = bounds.y + bounds.height + 12;
      const top = Math.round(belowTop + 52 <= vh ? belowTop : Math.max(16, bounds.y - 54));

      promptEl = document.createElement("div");
      promptEl.className = "od-circle-bar od-circle-prompt";
      promptEl.style.setProperty("pointer-events", "auto", "important");
      promptEl.style.setProperty("left", `${left}px`);
      promptEl.style.setProperty("top", `${top}px`);
      promptEl.style.setProperty("width", `${barW}px`);

      inputEl = document.createElement("input");
      inputEl.type = "text";
      inputEl.className = "od-circle-input";
      inputEl.placeholder = "Ask anything, or press Enter to explain...";
      inputEl.setAttribute("aria-label", "Question for circled region");
      inputEl.setAttribute("autocomplete", "off");
      inputEl.setAttribute("spellcheck", "false");
      if (explicitQuestion && explicitQuestion !== DEFAULT_QUESTION) inputEl.value = explicitQuestion;
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          cancel();
        } else if (e.key === "Enter") {
          e.preventDefault();
          e.stopPropagation();
          if (pendingBounds) submitSelection(pendingBounds, inputEl?.value || "");
        }
      });

      const askBtn = document.createElement("button");
      askBtn.type = "button";
      askBtn.className = "od-circle-ask-btn";
      askBtn.textContent = "Ask";
      askBtn.title = "Ask about circled region (Enter)";
      askBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (pendingBounds) submitSelection(pendingBounds, inputEl?.value || "");
      });

      const escBtn = document.createElement("button");
      escBtn.type = "button";
      escBtn.className = "od-circle-esc";
      escBtn.textContent = "ESC";
      escBtn.title = "Cancel Circle-to-Ask";
      escBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); cancel(); });

      promptEl.appendChild(inputEl);
      promptEl.appendChild(askBtn);
      promptEl.appendChild(escBtn);
      root.appendChild(promptEl);

      inputEl.focus?.();
      if (typeof global.setTimeout === "function") global.setTimeout(() => { if (active && inputEl) inputEl.focus?.(); }, 20);
    }

    function start(question = "") {
      cancel();
      active = true;
      global.document?.documentElement?.classList?.add("circle-ask-active");
      global.document?.documentElement?.style?.setProperty("pointer-events", "auto", "important");
      root.classList.add("circle-ask-active");
      root.style.setProperty("pointer-events", "auto", "important");
      explicitQuestion = typeof question === "string" ? question.trim() : "";
      root.dataset.circleQuestion = explicitQuestion || DEFAULT_QUESTION;

      hintEl = document.createElement("div");
      hintEl.className = "od-circle-pill";
      hintEl.style.setProperty("pointer-events", "auto", "important");

      const badge = document.createElement("span");
      badge.className = "od-circle-badge";
      badge.textContent = "CIRCLE TO ASK";
      const label = document.createElement("span");
      label.className = "od-circle-pill-text";
      label.textContent = "Drag around anything on screen · Esc to cancel";
      const escBtn = document.createElement("button");
      escBtn.type = "button";
      escBtn.className = "od-circle-esc";
      escBtn.textContent = "ESC";
      escBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); cancel(); });

      hintEl.appendChild(badge);
      hintEl.appendChild(label);
      hintEl.appendChild(escBtn);
      root.appendChild(hintEl);

      setOverlayClickthrough(false);
    }

    function updateBoxPreview(xs, ys) {
      const minX = Math.min(...xs);
      const minY = Math.min(...ys);
      const w = Math.max(4, Math.max(...xs) - minX);
      const h = Math.max(4, Math.max(...ys) - minY);
      if (!boxEl && svg) {
        boxEl = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        boxEl.setAttribute("rx", "10");
        boxEl.setAttribute("ry", "10");
        boxEl.setAttribute("fill", "rgba(224, 163, 59, 0.10)");
        boxEl.setAttribute("stroke", "#e0a33b");
        boxEl.setAttribute("stroke-width", "2");
        boxEl.setAttribute("stroke-dasharray", "6 4");
        svg.appendChild(boxEl);
      }
      if (boxEl) {
        boxEl.setAttribute("x", String(Math.round(minX)));
        boxEl.setAttribute("y", String(Math.round(minY)));
        boxEl.setAttribute("width", String(Math.round(w)));
        boxEl.setAttribute("height", String(Math.round(h)));
      }
    }

    root.addEventListener("pointerdown", (e) => {
      if (!active) return;
      if (e.target && typeof e.target.closest === "function" && (e.target.closest(".od-circle-bar") || e.target.closest(".od-circle-pill"))) return;
      if (e.button === 2) { e.preventDefault(); cancel(); return; }
      e.preventDefault();
      clearSelectionGraphics();
      try { root.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
      dragging = true;
      points = [[e.clientX, e.clientY]];
      pathEl = document.createElementNS("http://www.w3.org/2000/svg", "path");
      pathEl.setAttribute("fill", "rgba(224, 163, 59, 0.08)");
      pathEl.setAttribute("stroke", "#e0a33b");
      pathEl.setAttribute("stroke-width", "2.25");
      pathEl.setAttribute("stroke-linecap", "round");
      pathEl.setAttribute("stroke-linejoin", "round");
      pathEl.style.fill = "rgba(224, 163, 59, 0.08)";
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
      updateBoxPreview(points.map((p) => p[0]), points.map((p) => p[1]));
    });

    function finishDrag(e) {
      if (!active || !dragging) return;
      dragging = false;
      if (e?.pointerId != null) { try { root.releasePointerCapture?.(e.pointerId); } catch { /* ignore */ } }
      const xs = points.map((p) => p[0]);
      const ys = points.map((p) => p[1]);
      const rawMinX = Math.min(...xs);
      const rawMinY = Math.min(...ys);
      const rawW = Math.max(...xs) - rawMinX;
      const rawH = Math.max(...ys) - rawMinY;
      const bounds = {
        x: Math.round(rawW < 12 ? Math.max(0, rawMinX - 24) : rawMinX),
        y: Math.round(rawH < 12 ? Math.max(0, rawMinY - 24) : rawMinY),
        width: Math.round(rawW < 12 ? 48 : Math.max(28, rawW)),
        height: Math.round(rawH < 12 ? 48 : Math.max(28, rawH)),
      };
      if (pathEl) { pathEl.remove(); pathEl = null; }
      if (explicitQuestion) {
        submitSelection(bounds, explicitQuestion);
        return;
      }
      updateBoxPreview([bounds.x, bounds.x + bounds.width], [bounds.y, bounds.y + bounds.height]);
      if (boxEl) {
        boxEl.removeAttribute("stroke-dasharray");
        boxEl.setAttribute("stroke-width", "2.5");
        boxEl.setAttribute("fill", "rgba(224, 163, 59, 0.12)");
      }
      showSelectionPrompt(bounds);
    }

    root.addEventListener("pointerup", finishDrag);
    global.addEventListener("pointerup", finishDrag);

    global.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && active) cancel();
      if (e.ctrlKey && e.shiftKey && (e.code === "KeyD" || e.key === "d" || e.key === "D") && !active) {
        e.preventDefault();
        start();
      }
    });

    return { start, cancel, setQuestion, isActive: () => active };
  }

  global.OpenDiveCircleAsk = { create: createCircleAsk };
})(typeof window !== "undefined" ? window : globalThis);
