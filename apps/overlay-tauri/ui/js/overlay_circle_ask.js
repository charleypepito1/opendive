// Circle-to-Ask interactive lasso overlay (Option+D on macOS, Alt+D on Windows/Linux).
(function attachCircleAsk(global) {
  function setOverlayClickthrough(ignore) {
    const inv = global.__TAURI__?.core?.invoke ?? global.__TAURI_INTERNALS__?.invoke;
    if (typeof inv === "function") void inv("set_overlay_clickthrough", { ignore: Boolean(ignore) });
  }

  function createCircleAsk(root, sendEvent) {
    const svg = root.querySelector("svg");
    let active = false;
    let dragging = false;
    let points = [];
    let pathEl = null;
    let hintEl = null;

    function cancel() {
      const wasActive = active;
      active = false;
      dragging = false;
      points = [];
      if (pathEl) { pathEl.remove(); pathEl = null; }
      if (hintEl) { hintEl.remove(); hintEl = null; }
      root.classList.remove("circle-ask-active");
      global.document?.documentElement?.classList?.remove("circle-ask-active");
      global.document?.documentElement?.style?.removeProperty("pointer-events");
      root.style.removeProperty("pointer-events");
      if (wasActive) setOverlayClickthrough(true);
    }

    function start(question = "What does this do?") {
      cancel();
      active = true;
      global.document?.documentElement?.classList?.add("circle-ask-active");
      global.document?.documentElement?.style?.setProperty("pointer-events", "auto", "important");
      root.classList.add("circle-ask-active");
      root.style.setProperty("pointer-events", "auto", "important");
      root.dataset.circleQuestion = question;
      hintEl = document.createElement("div");
      hintEl.className = "od-circle-hint";
      hintEl.textContent = "Circle any button or icon to ask what it does · Esc to cancel";
      root.appendChild(hintEl);
      setOverlayClickthrough(false);
    }

    root.addEventListener("pointerdown", (e) => {
      if (!active) return;
      if (e.button === 2) { e.preventDefault(); cancel(); return; }
      e.preventDefault();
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
      const question = root.dataset.circleQuestion || "What does this do?";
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

    return { start, cancel, isActive: () => active };
  }

  global.OpenDiveCircleAsk = { create: createCircleAsk };
})(typeof window !== "undefined" ? window : globalThis);
