// The tip lives in logical screen coordinates. No native pointer or input events are involved.
(() => {
  "use strict";
  const host = typeof window !== "undefined" ? window : null;
  const TAU = Math.PI * 2, GLIDE = 220, FADE = 180, PREVIEW = 900;
  const presses = new Set(["click", "double_click", "right_click", "direct_hit"]);

  function create(root, element, timers, onHidden) {
    const request = typeof requestAnimationFrame === "function"
      ? requestAnimationFrame : host?.requestAnimationFrame?.bind(host);
    const cancel = typeof cancelAnimationFrame === "function"
      ? cancelAnimationFrame : host?.cancelAnimationFrame?.bind(host);
    const query = "(prefers-reduced-motion: reduce)";
    const media = typeof matchMedia === "function" ? matchMedia(query) : host?.matchMedia?.(query);
    const still = () => !request || media?.matches;
    const clock = () => typeof performance !== "undefined" ? performance.now() : host?.performance?.now() ?? null;
    const layer = document.createElement("div"), tip = document.createElement("div");
    layer.className = "od-cursor-layer";
    tip.className = "od-agent-cursor";
    const glyph = element("svg", { viewBox: "-13 -13 36 38", "aria-hidden": "true" });
    const cross = "M-6 0H6M0 -6V6", aim = "M-10 0H-4M4 0H10M0 -10V-4M0 4V10";
    glyph.append(
      element("circle", { class: "od-halo-edge", r: 10 }),
      element("circle", { class: "od-halo", r: 10 }),
      element("path", { class: "od-pointer", d: "M0 0L18 11L10.5 12.5L6 20Z" }),
      element("path", { class: "od-pointer-inlay", d: "M4 5L12 10L8 10.8Z" }),
      element("circle", { class: "od-shape-dot od-shape-dot-edge", r: 7 }),
      element("circle", { class: "od-shape-dot od-shape-dot-body", r: 5.2 }),
      element("circle", { class: "od-shape-dot od-shape-dot-core", r: 2.5 }),
      element("circle", { class: "od-shape-ring od-halo-edge", r: 5.5 }),
      element("circle", { class: "od-shape-ring od-halo", r: 5.5 }),
      element("circle", { class: "od-shape-ring od-shape-dot-core", r: 2 }),
      element("path", { class: "od-shape-cross od-casing", d: aim, "stroke-width": 3.5 }),
      element("path", { class: "od-shape-cross od-ink", d: aim, "stroke-width": 1.5 }),
      element("circle", { class: "od-shape-cross od-shape-dot-core", r: 2 }),
      element("path", { class: "od-still-cross od-casing", d: cross, "stroke-width": 4 }),
      element("path", { class: "od-still-cross od-ink", d: cross, "stroke-width": 2 }),
    );
    tip.append(glyph);
    const trail = Array.from({ length: 10 }, (_, i) => {
      const line = document.createElement("div");
      line.className = "od-cursor-trail";
      line.style.opacity = String(.74 * (1 - i / 10));
      return line;
    });
    layer.append(...trail, tip);

    let active = false, waiting = false, frame = null, fade = null;
    let motion = null, x = 0, y = 0;
    let enabled = true, showTrail = true, speed = 1, previewTimer = null;
    const history = [];
    const translate = (x, y) => `translate3d(${x}px, ${y}px, 0)`;

    // Stretch ten tapered segments between samples so fast arcs never break into isolated dots.
    function paint(px, py, angle = 0, scale = 1) {
      x = px;
      y = py;
      tip.style.transform = `${translate(x, y)} rotate(${angle}deg) scale(${scale})`;
      if (!showTrail) return;
      history.unshift({ x, y });
      if (history.length > trail.length + 1) history.pop();
      for (let i = 0; i < trail.length; i++) {
        const a = history[i], b = history[i + 1];
        if (!b || (a.x === b.x && a.y === b.y)) {
          trail[i].style.transform = "scale(0)";
          continue;
        }
        const dx = b.x - a.x, dy = b.y - a.y;
        trail[i].style.transform = `${translate(a.x, a.y)} rotate(${Math.atan2(dy, dx)}rad) `
          + `scale(${Math.hypot(dx, dy) + .5}, ${1 - i / 11})`;
      }
    }

    function tick(time) {
      frame = null;
      if (!motion) return;
      const { tx, ty, startX, startY, duration, orbit, press, flow, slow } = motion;
      if (still()) {
        history.length = 0;
        paint(tx, ty);
        return;
      }
      motion.start ??= time;
      const elapsed = Math.max(0, time - motion.start), since = (elapsed - duration) * speed;
      if (motion.preview) {
        const u = Math.min(1, elapsed / (PREVIEW - FADE));
        const radius = 16 * Math.sin(Math.PI * u) ** 2;
        const theta = TAU * u * speed;
        const spring = 1 - .22 * Math.exp(-10 * u) * Math.cos(5 * Math.PI * u);
        paint(tx + radius * Math.cos(theta), ty + radius * Math.sin(theta), 0, spring);
      } else if (since < 0) {
        // Quadratic Bezier with a normal offset at the chord midpoint and cubic ease-out.
        const u = 1 - (1 - elapsed / duration) ** 3;
        const dx = tx - startX, dy = ty - startY;
        const bend = 2 * (1 - u) * u * motion.bend;
        paint(startX + dx * u - dy * bend, startY + dy * u + dx * bend);
      } else if (orbit) {
        const theta = TAU * since / 1600;
        paint(tx + 26 * Math.sin(theta), ty + 13 * Math.sin(2 * theta));
      } else {
        const pulse = Math.sin(TAU * since / (slow ? 1320 : 460));
        const scale = press ? 1 - .12 * Math.max(0, 1 - since / 120) ** 2 : 1;
        paint(tx, ty, flow * (12 + 6 * pulse), scale + Math.abs(flow) * .045 * pulse);
        // Park on a stationary target once the tail and press have settled.
        if (since >= 120 && !flow && history.every(p => p.x === tx && p.y === ty)) return;
      }
      frame = request(tick);
    }

    function cancelFrame() {
      if (frame != null) cancel?.(frame);
      frame = null;
    }

    function cancelPreview() {
      if (previewTimer != null) timers.clearTimeout(previewTimer);
      previewTimer = null;
    }

    function move(tx, ty, { id, orbit, press, flow, slow, from, preview } = {}) {
      cancelFrame();
      cancelPreview();
      if (fade != null) timers.clearTimeout(fade);
      fade = null;
      layer.style.opacity = "1";
      if (!active) {
        root.append(layer);
        active = true;
        x = from?.x ?? (orbit ? tx : root.clientWidth / 2);
        y = from?.y ?? (orbit ? ty : root.clientHeight / 2);
      }
      const distance = Math.hypot(tx - x, ty - y);
      const duration = distance > .5 && !still() && !preview ? GLIDE / speed : 0;
      const bend = (tx < x ? 1 : -1) * Math.min(.22, 84 / Math.max(distance, 1));
      motion = { id, orbit, press, flow, slow, preview, tx, ty, startX: x, startY: y, duration, bend, start: clock() };
      if (motion.start != null || still()) tick(motion.start);
      else {
        paint(x, y);
        frame = request(tick);
      }
      return duration;
    }

    function wait(rect) {
      if (!enabled || motion?.preview) return;
      waiting = true;
      if (motion?.orbit) return;
      const tx = rect ? (rect.l + rect.r) / 2 : root.clientWidth / 2;
      const ty = rect ? (rect.t + rect.b) / 2 : root.clientHeight / 2;
      move(motion?.tx ?? tx, motion?.ty ?? ty, { orbit: true });
    }

    function highlight(event, cue, ttl) {
      if (!enabled) return;
      const { style, bounds, target_id: id } = event;
      const orbit = style === "seeing", press = presses.has(style), slow = style === "slow_scroll";
      const rail = slow || style === "scroll_down" || style === "scroll_up";
      if (!orbit && !press && !rail && style !== "type" && style !== "focus") {
        stop();
        return;
      }
      if (!orbit) waiting = false;
      // Use the rendered rail, including its edge clamps and full-viewport offset.
      const rect = rail && cue?.rect;
      const tx = rect ? (rect.l + rect.r) / 2 : bounds.x + bounds.width / 2;
      const ty = rect ? (rect.t + rect.b) / 2 : bounds.y + bounds.height / 2;
      if (orbit && motion?.orbit && tx === motion.tx && ty === motion.ty) {
        motion.id = id;
        return;
      }
      const up = style === "scroll_up" || (slow && cue?.tag.textContent.endsWith("↑"));
      const flow = rail ? (up ? -1 : 1) : 0;
      if (slow && motion?.slow && motion.id === id && motion.flow === flow && motion.tx === tx && motion.ty === ty) return;
      const duration = move(tx, ty, { id, orbit, press, slow, flow, from: event.arrow_from });
      if (press && duration && cue && ttl > duration * speed) {
        cue.group.style.setProperty?.("--od-landing", duration + "ms");
        cue.group.style.setProperty?.("--od-ttl", (ttl - GLIDE) + "ms");
      }
    }

    function detach() {
      fade = null;
      active = false;
      layer.remove();
      history.length = 0;
    }

    function stop(id, instant = false) {
      if (!active || (id != null && id !== motion?.id)) return;
      cancelPreview();
      waiting = false;
      motion = null;
      cancelFrame();
      if (instant || still()) {
        if (fade != null) timers.clearTimeout(fade);
        detach();
      } else if (fade == null) {
        layer.style.opacity = "0";
        fade = timers.setTimeout(() => {
          detach();
          onHidden();
        }, FADE);
      }
    }

    function setPrefs(prefs) {
      enabled = prefs.cursor_enabled !== false;
      const nextSpeed = prefs.animation_speed ?? 1;
      if (motion && !motion.preview && nextSpeed !== speed) {
        // Preserve the current glide fraction or orbit phase across live tempo changes.
        const now = clock();
        if (now != null && motion.start != null) motion.start = now - (now - motion.start) * speed / nextSpeed;
        motion.duration *= speed / nextSpeed;
      }
      speed = nextSpeed;
      if (layer.dataset) layer.dataset.shape = prefs.cursor_shape || "arrow";
      layer.style.setProperty?.("--od-cursor-scale", String(prefs.cursor_scale ?? 1));
      showTrail = prefs.cursor_trail !== false;
      if (!showTrail) {
        history.length = 0;
        for (const line of trail) line.style.transform = "scale(0)";
      }
      if (!enabled) stop(null, true);
    }

    function previewScale(prefs) {
      setPrefs(prefs);
      if (!enabled) return;
      waiting = false;
      const tx = active ? x : root.clientWidth / 2, ty = active ? y : root.clientHeight / 2;
      move(tx, ty, { preview: true, from: { x: tx, y: ty } });
      previewTimer = timers.setTimeout(() => {
        stop();
        if (!active) onHidden();
      }, still() ? PREVIEW : PREVIEW - FADE);
    }

    media?.addEventListener?.("change", () => {
      if (!motion) return;
      cancelFrame();
      motion.start = clock();
      motion.duration = 0;
      tick(motion.start);
    });
    return {
      wait, highlight, stop, setPrefs, previewScale, get active() { return active; },
      finish() { if (!motion?.preview) stop(); },
      endWait() { if (motion?.orbit) stop(); },
      expire(id) { if (!waiting) stop(id); },
    };
  }

  const api = Object.freeze({ create });
  if (host) host.OpenDiveAgentCursor = api;
  if (typeof globalThis !== "undefined") globalThis.OpenDiveAgentCursor = api;
})();
