// One SVG group and one fixed-size tag per cue. The canvas owns every timer and visibility change.
(() => {
  "use strict";

  const clamp = (n, lo, hi) => Math.max(lo, Math.min(Math.round(n), hi));
  const box = (cx, cy, dx, dy) => ({ l: cx - dx, t: cy - dy, r: cx + dx, b: cy + dy });

  function render(event, element, viewportW, viewportH, ttl) {
    const { target_id: id, style, bounds: { x, y, width, height } } = event;
    const label = (event.label || "").toUpperCase().replace(/[_-]+/g, " ");
    const group = element("g", { class: "style-" + style, "data-target-id": id, "aria-hidden": "true" });
    group.style.setProperty?.("--od-ttl", ttl + "ms");
    const cx = Math.round(x + width / 2), cy = Math.round(y + height / 2);
    const vw = viewportW || Math.max(x + width, cx + 48);
    const vh = viewportH || Math.max(y + height, cy + 48);
    let rect, text, anchorX, anchorY;

    function layer(parent, name, attrs = {}) {
      const g = element("g", { class: name, ...attrs });
      parent.append(g);
      return g;
    }

    // Draw casing and ink in the same animated layer to keep both edges registered.
    function line(parent, d, ink = "od-amber", weight = 1.5, attrs = {}) {
      parent.append(
        element("path", { d, class: "od-casing", "stroke-width": weight + 2, ...attrs }),
        element("path", { d, class: ink, "stroke-width": weight, ...attrs }),
      );
    }

    function corners(parent, { l, t, r, b }, size, ink) {
      const n = Math.min(size, (r - l) / 3, (b - t) / 3);
      line(parent, [
        `M${l} ${t + n}v-${n}h${n}`, `M${r - n} ${t}h${n}v${n}`,
        `M${r} ${b - n}v${n}h-${n}`, `M${l + n} ${b}h-${n}v-${n}`,
      ].join(" "), ink);
    }

    function rail() {
      const slow = style === "slow_scroll";
      const up = style === "scroll_up" || (slow && /\bUP\b|↑/.test(label));
      const sign = up ? -1 : 1;
      const full = width >= vw - 2 && height >= vh - 2;
      const rx = full ? vw - 46 : clamp(cx, 18, vw - 18);
      const ry = clamp(cy, up ? 66 : 42, vh - (up ? 42 : 66));
      const track = layer(group, "od-rail", { transform: `translate(${rx} ${ry})` });
      line(layer(track, "od-guide"), "M.5 -36V-26M.5 26V36M-3 -36.5H4M-3 36.5H4", "od-ink", 1);
      const stack = slow ? layer(track, "od-slow-breathe") : track;
      if (slow) stack.style.setProperty?.("--od-drift", sign * 5 + "px");
      for (let i = 0; i < 3; i++) {
        const dy = (i - 1) * 13 * sign;
        const arrow = layer(stack, up ? "od-chevron-up" : "od-chevron-down");
        arrow.style.setProperty?.("--od-step", i);
        line(arrow, `M-9 ${dy - 3 * sign}l9 ${6 * sign} 9 ${-6 * sign}`);
      }
      rect = box(rx, ry, 12, 38);
      anchorX = rx;
      anchorY = up ? rect.t - 24 : rect.b + 6;
      text = (slow ? "SLOW " : "SCROLL ") + (up ? "↑" : "↓");
    }

    function clicks() {
      const lock = layer(group, "od-reticle", { transform: `translate(${cx} ${cy})` });
      const circle = r => `M0 -${r}a${r} ${r} 0 1 1 0 ${2 * r}a${r} ${r} 0 1 1 0 -${2 * r}Z`;
      if (style === "right_click") {
        const rim = layer(lock, "od-context-ring");
        line(rim, "M22 9A24 24 0 1 1 22 -9", "od-amber", 2, { "stroke-dasharray": "3 3", pathLength: 84 });
        line(lock, "M20 -5H32M20 0H32M20 5H29");
        text = "RIGHT CLICK";
      } else {
        line(layer(lock, "od-ripple"), circle(24));
        const twice = style === "double_click";
        if (twice) line(layer(lock, "od-ripple od-echo"), circle(18));
        text = twice ? "2× CLICK" : "CLICK";
      }
      corners(layer(lock, "od-bracket-snap"), box(0, 0, 15, 15), 6, "od-ink");
      line(lock, "M-8 0H-4M4 0H8M0 -8V-4M0 4V8", "od-ink", 1.5);
      lock.append(element("rect", { class: "od-center-mark", x: -2, y: -2, width: 4, height: 4 }));
      rect = box(cx, cy, 26, 26);
    }

    function anchorLock() {
      const lock = layer(group, "od-anchor", { transform: `translate(${cx} ${cy})` });
      corners(layer(lock, "od-anchor-snap"), box(0, 0, 17, 17), 7, "od-amber");
      line(lock, "M-10 0H-5M5 0H10M0 -10V-5M0 5V10", "od-ink", 1);
      lock.append(element("rect", { class: "od-center-mark", x: -2, y: -2, width: 4, height: 4 }));
      rect = box(cx, cy, 17, 17);
      anchorY = cy < vh / 2 ? cy + 32 : cy - 50;
      text = "ANCHOR";
    }

    function frame(pad) {
      const l = clamp(x - pad, 2, vw - 10), t = clamp(y - pad, 2, vh - 10);
      return { l, t, r: clamp(x + width + pad, l + 8, vw - 2), b: clamp(y + height + pad, t + 8, vh - 2) };
    }

    function directHit() {
      rect = frame(2);
      const { l, t, r, b } = rect;
      corners(layer(group, "od-direct-lock"), rect, 9);
      const beam = layer(group, "od-scan-beam");
      beam.style.setProperty?.("--od-travel", b - t - 2 + "px");
      line(beam, `M${l + 2} ${t + 1}H${r - 2}`, "od-amber", 1);
      text = "DIRECT";
    }

    function typing() {
      rect = frame(0);
      const { l, t, r, b } = rect;
      const baseline = `M${l} ${b}H${r}`;
      line(layer(group, "od-guide"), baseline, "od-ink", 1);
      line(layer(group, "od-caret-sweep"), baseline, "od-amber", 2);
      const cursor = layer(group, "od-cursor");
      cursor.style.setProperty?.("--od-travel", r - l - 3 + "px");
      line(cursor, `M${l + 2} ${Math.max(t, b - 15)}V${b - 3}`, "od-amber", 2);
      text = "TYPE";
    }

    function windowFrame() {
      rect = frame(0);
      const { l, t, r, b } = rect;
      const focus = style === "focus";
      text = focus ? "FOCUS" : label.match(/\b(?:TILE (?:LEFT|RIGHT)|MINIMIZE|MAXIMIZE|RESTORE|CLOSE)\b/)?.[0] || "WINDOW";
      const left = text === "TILE LEFT";
      const path = left ? `M${r} ${t}H${l}V${b}H${r}Z` : `M${l} ${t}H${r}V${b}H${l}Z`;
      line(layer(group, "od-guide"), path, "od-ink", 1);
      corners(group, rect, focus ? 12 : 7, focus ? "od-ink" : "od-amber");
      const sweep = layer(group, "od-window-sweep");
      line(sweep, path, "od-amber", 1.5, { pathLength: 100, "stroke-dasharray": focus ? "14 36" : "30 70" });
      if (!focus) {
        const side = left ? l : text === "TILE RIGHT" ? r : (l + r) / 2;
        const edge = text === "MINIMIZE" ? b : t;
        const tick = side === l || side === r
          ? `M${side} ${(t + b) / 2 - 7}v14` : `M${side - 7} ${edge}h14`;
        line(group, tick, "od-amber", 3);
      }
      anchorX = l + 54;
      anchorY = t >= 28 ? t - 24 : t + 6;
    }

    function seeing() {
      rect = frame(0);
      const { l, t, r } = rect;
      const beam = layer(group, "od-seeing");
      const span = Math.min(180, (r - l) / 4);
      beam.style.setProperty?.("--od-travel", r - l - span + "px");
      line(beam, `M${l} ${t + .5}h${span}`, "od-amber", 1);
      text = "SEEING";
      anchorX = r - 42;
      anchorY = t + 5;
    }

    switch (style) {
      case "anchor": anchorLock(); break;
      case "scroll_down": case "scroll_up": case "slow_scroll": rail(); break;
      case "click": case "double_click": case "right_click": clicks(); break;
      case "direct_hit": directHit(); break;
      case "type": typing(); break;
      case "focus": case "window_manage": windowFrame(); break;
      case "seeing": seeing(); break;
    }

    // Fixed mono metrics avoid a synchronous DOM measurement for every burst.
    const tag = document.createElement("div");
    tag.className = style === "anchor" ? "od-anchor-tag" : "od-action-tag";
    tag.dataset.targetId = id;
    tag.dataset.action = style;
    tag.textContent = text;
    const tagWidth = text.length * 7 + 20;
    tag.style.width = tagWidth + "px";
    function place(w, h) {
      const above = rect.t - 24, below = rect.b + 6;
      const bottom = style === "type" && below + 22 <= h;
      const top = anchorY ?? (above < 4 || bottom ? below : above);
      tag.style.left = clamp((anchorX ?? cx) - tagWidth / 2, 4, w - tagWidth - 4) + "px";
      tag.style.top = clamp(top, 4, h - 22) + "px";
    }
    place(vw, vh);
    return { group, rect, tag, place };
  }

  const api = Object.freeze({ render });
  if (typeof window !== "undefined") window.OpenDiveOverlayAnims = api;
  if (typeof globalThis !== "undefined") globalThis.OpenDiveOverlayAnims = api;
})();
