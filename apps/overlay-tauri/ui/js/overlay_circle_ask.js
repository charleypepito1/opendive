// Circle-to-Ask: spotlight selection (circle, drag, click, resize) + instant auto-listen voice.
(function attachCircleAsk(global) {
  function setOverlayClickthrough(ignore) {
    const inv = global.__TAURI__?.core?.invoke ?? global.__TAURI_INTERNALS__?.invoke;
    if (typeof inv === "function") void inv("set_overlay_clickthrough", { ignore: Boolean(ignore) });
  }

  const DEFAULT_QUESTION = "What does this do?";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const HANDLES = [["nw", "nwse-resize"], ["ne", "nesw-resize"], ["sw", "nesw-resize"], ["se", "nwse-resize"]];

  function createCircleAsk(root, sendEvent) {
    const svg = root.querySelector("svg");
    let active = false, interaction = null, explicitQuestion = "", points = [], pendingBounds = null, dragOrigin = null;
    let listening = false, userTyped = false;
    let backdropEl = null, pathEl = null, boxEl = null, handleEls = [], hintEl = null, promptEl = null, inputEl = null;
    let micBtn = null, micDot = null, micLabel = null;

    const vw = () => Number(global.innerWidth || 1280);
    const vh = () => Number(global.innerHeight || 800);
    const emit = (payload) => { if (typeof sendEvent === "function") sendEvent(payload); };
    const svgEl = (tag, attrs = {}) => {
      const el = document.createElementNS(SVG_NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
      return el;
    };

    function updateMicUi(level = 0) {
      if (!micBtn) return;
      micBtn.classList.toggle("is-listening", listening);
      if (micLabel) micLabel.textContent = listening ? "LISTENING" : "SPEAK";
      if (micDot) micDot.style.setProperty("transform", `scale(${listening ? (1 + Math.min(0.65, Number(level || 0) * 1.1)).toFixed(2) : "1"})`);
      if (inputEl && !userTyped) {
        inputEl.placeholder = listening ? "Listening... speak your question, type, or Enter" : "Ask anything, click Speak, or press Enter...";
      }
    }

    function stopListening(notifyDaemon = true) {
      const was = listening;
      listening = false;
      updateMicUi();
      if (was && notifyDaemon) emit({ type: "circle_ask", mode: "cancel", bounds: pendingBounds || { x: 0, y: 0, width: 1, height: 1 }, question: DEFAULT_QUESTION });
    }

    function startListening(bounds) {
      if (!active || !bounds || userTyped) return;
      listening = true;
      updateMicUi();
      emit({ type: "circle_ask", mode: "listen", bounds, question: DEFAULT_QUESTION });
    }

    function renderBackdrop(bounds) {
      if (!svg) return;
      if (!backdropEl) {
        backdropEl = svgEl("path", { class: "od-circle-backdrop", fill: "rgba(12, 12, 12, 0.24)", "fill-rule": "evenodd" });
        svg.appendChild(backdropEl);
      }
      let d = `M0 0 H${vw()} V${vh()} H0 Z`;
      if (bounds && bounds.width > 0 && bounds.height > 0) {
        const x = Math.round(bounds.x), y = Math.round(bounds.y), rw = Math.round(bounds.width), rh = Math.round(bounds.height);
        d += ` M${x} ${y} H${x + rw} V${y + rh} H${x} Z`;
      }
      backdropEl.setAttribute("d", d);
    }

    function clearHandles() { for (const el of handleEls) el.remove(); handleEls = []; }

    function clearSelectionGraphics() {
      if (pathEl) { pathEl.remove(); pathEl = null; }
      if (boxEl) { boxEl.remove(); boxEl = null; }
      clearHandles();
      if (promptEl) { promptEl.remove(); promptEl = null; }
      inputEl = micBtn = micDot = micLabel = pendingBounds = null;
      userTyped = false;
      if (active) renderBackdrop(null);
    }

    function cancel(notifyDaemon = true) {
      const wasActive = active;
      stopListening(notifyDaemon);
      active = false;
      interaction = null;
      explicitQuestion = "";
      points = [];
      clearSelectionGraphics();
      if (backdropEl) { backdropEl.remove(); backdropEl = null; }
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
      const typed = (customQuestion || (userTyped ? inputEl?.value : "") || inputEl?.value || "").trim();
      const question = typed || explicitQuestion || root.dataset.circleQuestion || DEFAULT_QUESTION;
      // Daemon atomically cancels any active circle-listen mic when handling submit.
      cancel(false);
      emit({ type: "circle_ask", bounds, question });
    }

    function smoothPath(pts) {
      if (pts.length < 2) return "";
      let d = `M${pts[0][0]} ${pts[0][1]}`;
      for (let i = 1; i < pts.length - 1; i++) {
        d += ` Q${pts[i][0]} ${pts[i][1]} ${(pts[i][0] + pts[i + 1][0]) / 2} ${(pts[i][1] + pts[i + 1][1]) / 2}`;
      }
      const last = pts[pts.length - 1];
      return `${d} L${last[0]} ${last[1]}`;
    }

    function isFreehandLasso(pts) {
      if (pts.length < 6) return false;
      const chord = Math.hypot(pts[pts.length - 1][0] - pts[0][0], pts[pts.length - 1][1] - pts[0][1]);
      let len = 0;
      for (let i = 1; i < pts.length; i++) len += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
      return len > 80 && (chord < 32 || len > chord * 1.42);
    }

    function renderBox(bounds, locked) {
      renderBackdrop(bounds);
      if (!boxEl && svg) {
        boxEl = svgEl("rect", { rx: 6, ry: 6, fill: "transparent", stroke: "#e0a33b" });
        svg.appendChild(boxEl);
      }
      if (boxEl) {
        boxEl.setAttribute("x", String(Math.round(bounds.x)));
        boxEl.setAttribute("y", String(Math.round(bounds.y)));
        boxEl.setAttribute("width", String(Math.round(bounds.width)));
        boxEl.setAttribute("height", String(Math.round(bounds.height)));
        boxEl.setAttribute("stroke-width", locked ? "2" : "1.75");
        if (locked) boxEl.removeAttribute("stroke-dasharray");
        else boxEl.setAttribute("stroke-dasharray", "6 4");
      }
      clearHandles();
      if (locked && svg) {
        const pos = { nw: [bounds.x, bounds.y], ne: [bounds.x + bounds.width, bounds.y], sw: [bounds.x, bounds.y + bounds.height], se: [bounds.x + bounds.width, bounds.y + bounds.height] };
        for (const [key, cursor] of HANDLES) {
          const [cx, cy] = pos[key];
          const dot = svgEl("rect", { x: Math.round(cx - 5), y: Math.round(cy - 5), width: 10, height: 10, rx: 2, fill: "#e0a33b", stroke: "#0c0c0c", "stroke-width": 1.5, "data-handle": key });
          dot.style.setProperty("cursor", cursor);
          dot.style.setProperty("pointer-events", "auto", "important");
          svg.appendChild(dot);
          handleEls.push(dot);
        }
      }
    }

    function positionPrompt(bounds) {
      if (!promptEl) return;
      const W = vw(), H = vh(), barW = Math.min(470, Math.max(300, W - 32));
      const left = Math.round(Math.min(Math.max(16, bounds.x + bounds.width / 2 - barW / 2), Math.max(16, W - barW - 16)));
      const below = bounds.y + bounds.height + 12;
      promptEl.style.setProperty("left", `${left}px`);
      promptEl.style.setProperty("top", `${Math.round(below + 54 <= H ? below : Math.max(16, bounds.y - 56))}px`);
      promptEl.style.setProperty("width", `${barW}px`);
    }

    function showSelectionPrompt(bounds) {
      pendingBounds = bounds;
      if (hintEl) { hintEl.remove(); hintEl = null; }
      if (promptEl) { positionPrompt(bounds); startListening(bounds); return; }

      promptEl = document.createElement("div");
      promptEl.className = "od-circle-bar od-circle-prompt";
      promptEl.style.setProperty("pointer-events", "auto", "important");
      positionPrompt(bounds);

      micBtn = document.createElement("button");
      micBtn.type = "button";
      micBtn.className = "od-circle-mic";
      micBtn.title = "Auto-listening (click to submit speech or re-arm)";
      micDot = document.createElement("span");
      micDot.className = "od-circle-mic-dot";
      micLabel = document.createElement("span");
      micLabel.textContent = "LISTENING";
      micBtn.appendChild(micDot);
      micBtn.appendChild(micLabel);
      micBtn.addEventListener("click", (e) => {
        e.preventDefault(); e.stopPropagation();
        if (listening) emit({ type: "voice_trigger", action: "ptt_release" });
        else if (pendingBounds) { userTyped = false; if (inputEl) inputEl.value = ""; startListening(pendingBounds); }
      });

      inputEl = document.createElement("input");
      inputEl.type = "text";
      inputEl.className = "od-circle-input";
      inputEl.placeholder = "Listening... speak your question, type, or Enter";
      inputEl.setAttribute("aria-label", "Question for circled region");
      inputEl.setAttribute("autocomplete", "off");
      inputEl.setAttribute("spellcheck", "false");
      if (explicitQuestion && explicitQuestion !== DEFAULT_QUESTION) { inputEl.value = explicitQuestion; userTyped = true; }
      inputEl.addEventListener("input", () => { userTyped = true; if (listening) stopListening(true); });
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(true); }
        else if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); if (pendingBounds) submitSelection(pendingBounds, inputEl?.value || ""); }
      });

      const askBtn = document.createElement("button");
      askBtn.type = "button";
      askBtn.className = "od-circle-ask-btn";
      askBtn.textContent = "Ask";
      askBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); if (pendingBounds) submitSelection(pendingBounds, inputEl?.value || ""); });

      const escBtn = document.createElement("button");
      escBtn.type = "button";
      escBtn.className = "od-circle-esc";
      escBtn.textContent = "ESC";
      escBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); cancel(true); });

      promptEl.appendChild(micBtn);
      promptEl.appendChild(inputEl);
      promptEl.appendChild(askBtn);
      promptEl.appendChild(escBtn);
      root.appendChild(promptEl);

      inputEl.focus?.();
      if (typeof global.setTimeout === "function") global.setTimeout(() => { if (active && inputEl) inputEl.focus?.(); }, 20);
      startListening(bounds);
    }

    function start(question = "") {
      cancel(true);
      active = true;
      global.document?.documentElement?.classList?.add("circle-ask-active");
      global.document?.documentElement?.style?.setProperty("pointer-events", "auto", "important");
      root.classList.add("circle-ask-active");
      root.style.setProperty("pointer-events", "auto", "important");
      explicitQuestion = typeof question === "string" ? question.trim() : "";
      root.dataset.circleQuestion = explicitQuestion || DEFAULT_QUESTION;
      renderBackdrop(null);

      hintEl = document.createElement("div");
      hintEl.className = "od-circle-pill";
      hintEl.style.setProperty("pointer-events", "auto", "important");
      const badge = document.createElement("span");
      badge.className = "od-circle-badge";
      badge.textContent = "CIRCLE TO ASK";
      const label = document.createElement("span");
      label.className = "od-circle-pill-text";
      label.textContent = "Drag, circle, or click anything (tap or hold keys) · Esc";
      const escBtn = document.createElement("button");
      escBtn.type = "button";
      escBtn.className = "od-circle-esc";
      escBtn.textContent = "ESC";
      escBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); cancel(true); });
      hintEl.appendChild(badge);
      hintEl.appendChild(label);
      hintEl.appendChild(escBtn);
      root.appendChild(hintEl);
      setOverlayClickthrough(false);
    }

    function hitHandle(x, y) {
      if (!pendingBounds) return null;
      const b = pendingBounds;
      for (const [k, hx, hy] of [["nw", b.x, b.y], ["ne", b.x + b.width, b.y], ["sw", b.x, b.y + b.height], ["se", b.x + b.width, b.y + b.height]]) {
        if (Math.hypot(x - hx, y - hy) <= 12) return k;
      }
      return (x >= b.x && x <= b.x + b.width && y >= b.y && y <= b.y + b.height) ? "move" : null;
    }

    function applyResizeOrMove(mode, cx, cy) {
      if (!dragOrigin) return null;
      const o = dragOrigin.bounds, dx = cx - dragOrigin.x, dy = cy - dragOrigin.y;
      if (mode === "move") {
        return { x: Math.round(Math.max(0, Math.min(vw() - o.width, o.x + dx))), y: Math.round(Math.max(0, Math.min(vh() - o.height, o.y + dy))), width: o.width, height: o.height };
      }
      let x1 = o.x, y1 = o.y, x2 = o.x + o.width, y2 = o.y + o.height;
      if (mode.includes("w")) x1 += dx;
      if (mode.includes("e")) x2 += dx;
      if (mode.includes("n")) y1 += dy;
      if (mode.includes("s")) y2 += dy;
      return { x: Math.round(Math.min(x1, x2)), y: Math.round(Math.min(y1, y2)), width: Math.round(Math.max(24, Math.abs(x2 - x1))), height: Math.round(Math.max(24, Math.abs(y2 - y1))) };
    }

    root.addEventListener("pointerdown", (e) => {
      if (!active) return;
      if (e.target && typeof e.target.closest === "function" && (e.target.closest(".od-circle-bar") || e.target.closest(".od-circle-pill"))) return;
      // On macOS, Ctrl+LeftClick (while holding Ctrl+Shift+D) synthesizes button=2/contextmenu; allow dragging while Ctrl is held.
      if (e.button === 2 && !e.ctrlKey) { e.preventDefault(); cancel(true); return; }
      e.preventDefault();
      try { root.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
      const hit = hitHandle(e.clientX, e.clientY);
      if (hit && pendingBounds) { interaction = hit; dragOrigin = { x: e.clientX, y: e.clientY, bounds: { ...pendingBounds } }; return; }
      stopListening(true);
      clearSelectionGraphics();
      interaction = "draw";
      points = [[e.clientX, e.clientY]];
      pathEl = svgEl("path", { fill: "none", stroke: "#e0a33b", "stroke-width": 2.5, "stroke-linecap": "round", "stroke-linejoin": "round" });
      pathEl.style.fill = "none";
      pathEl.style.stroke = "#e0a33b";
      svg?.appendChild(pathEl);
    });

    root.addEventListener("contextmenu", (e) => {
      if (!active) return;
      if (e.target && typeof e.target.closest === "function" && e.target.closest(".od-circle-bar")) return;
      e.preventDefault();
      if (!e.ctrlKey && !interaction) cancel(true);
    });

    root.addEventListener("pointermove", (e) => {
      if (!active || !interaction) return;
      if (interaction !== "draw") {
        const next = applyResizeOrMove(interaction, e.clientX, e.clientY);
        if (next) { pendingBounds = next; renderBox(next, true); positionPrompt(next); }
        return;
      }
      points.push([e.clientX, e.clientY]);
      const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
      const minX = Math.min(...xs), minY = Math.min(...ys);
      renderBox({ x: minX, y: minY, width: Math.max(4, Math.max(...xs) - minX), height: Math.max(4, Math.max(...ys) - minY) }, false);
      if (pathEl) pathEl.setAttribute("d", isFreehandLasso(points) ? smoothPath(points) : "");
    });

    function finishDrag(e) {
      if (!active || !interaction) return;
      const mode = interaction;
      interaction = dragOrigin = null;
      if (e?.pointerId != null) { try { root.releasePointerCapture?.(e.pointerId); } catch { /* ignore */ } }
      if (mode !== "draw") {
        if (pendingBounds) { renderBox(pendingBounds, true); positionPrompt(pendingBounds); startListening(pendingBounds); }
        return;
      }
      const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
      const rawMinX = Math.min(...xs), rawMinY = Math.min(...ys), rawW = Math.max(...xs) - rawMinX, rawH = Math.max(...ys) - rawMinY;
      const isClick = rawW < 14 && rawH < 14;
      const bounds = {
        x: Math.round(isClick ? Math.max(0, rawMinX - 40) : rawMinX),
        y: Math.round(isClick ? Math.max(0, rawMinY - 40) : rawMinY),
        width: Math.round(isClick ? 80 : Math.max(28, rawW)),
        height: Math.round(isClick ? 80 : Math.max(28, rawH)),
      };
      if (pathEl) { pathEl.remove(); pathEl = null; }
      if (explicitQuestion) { submitSelection(bounds, explicitQuestion); return; }
      renderBox(bounds, true);
      showSelectionPrompt(bounds);
    }

    function handleServerEvent(event) {
      if (!active || !event || typeof event !== "object") return;
      if (event.type === "overlay_clear" && (event.target_id === "circle-ask-selection" || event.target_id == null)) { cancel(false); return; }
      if (event.type === "audio_level" && listening) { updateMicUi(event.peak ?? 0); return; }
      if (event.type === "transcript_update" && listening) {
        const text = String(event.text || "").trim();
        if (text && inputEl && !userTyped) inputEl.value = text;
        if (event.is_final) cancel(false);
        return;
      }
      if (event.type === "state_changed" && listening && event.state === "IDLE") { listening = false; updateMicUi(0); }
    }

    root.addEventListener("pointerup", finishDrag);
    global.addEventListener("pointerup", finishDrag);
    global.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && active) cancel(true);
      // In Tauri, Ctrl+Shift+D arrives via native `circle-ask-trigger`; only use DOM fallback outside Tauri.
      if (!global.__TAURI__?.event && e.ctrlKey && e.shiftKey && (e.code === "KeyD" || e.key === "d" || e.key === "D") && !active) { e.preventDefault(); start(); }
    });

    return { start, cancel, setQuestion, handleServerEvent, isActive: () => active, isListening: () => listening };
  }

  global.OpenDiveCircleAsk = { create: createCircleAsk };
})(typeof window !== "undefined" ? window : globalThis);
