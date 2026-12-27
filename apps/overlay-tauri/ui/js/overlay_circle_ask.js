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

    function cancel() {
      const wasActive = active;
      active = false;
      dragging = false;
      points = [];
      if (pathEl) {
        pathEl.remove();
        pathEl = null;
      }
      root.style.pointerEvents = "";
      root.style.cursor = "";
      if (wasActive) setOverlayClickthrough(true);
    }

    function start(question = "What does this do?") {
      cancel();
      active = true;
      root.style.pointerEvents = "auto";
      root.style.cursor = "crosshair";
      root.dataset.circleQuestion = question;
      setOverlayClickthrough(false);
    }

    root.addEventListener("pointerdown", (e) => {
      if (!active) return;
      dragging = true;
      points = [[e.clientX, e.clientY]];
      pathEl = document.createElementNS("http://www.w3.org/2000/svg", "path");
      pathEl.setAttribute("fill", "rgba(255, 177, 52, 0.12)");
      pathEl.setAttribute("stroke", "#ffb134");
      pathEl.setAttribute("stroke-width", "2.5");
      pathEl.setAttribute("stroke-linecap", "round");
      pathEl.setAttribute("stroke-linejoin", "round");
      svg?.appendChild(pathEl);
    });

    root.addEventListener("pointermove", (e) => {
      if (!active || !dragging || !pathEl) return;
      points.push([e.clientX, e.clientY]);
      const d = points.map((p, i) => `${i === 0 ? "M" : "L"}${p[0]} ${p[1]}`).join(" ");
      pathEl.setAttribute("d", d);
    });

    root.addEventListener("pointerup", () => {
      if (!active || !dragging) return;
      const xs = points.map((p) => p[0]);
      const ys = points.map((p) => p[1]);
      const minX = Math.min(...xs);
      const minY = Math.min(...ys);
      const width = Math.max(24, Math.max(...xs) - minX);
      const height = Math.max(24, Math.max(...ys) - minY);
      const question = root.dataset.circleQuestion || "What does this do?";
      cancel();
      if (typeof sendEvent === "function") {
        sendEvent({
          type: "circle_ask",
          bounds: { x: Math.round(minX), y: Math.round(minY), width: Math.round(width), height: Math.round(height) },
          question,
        });
      }
    });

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
