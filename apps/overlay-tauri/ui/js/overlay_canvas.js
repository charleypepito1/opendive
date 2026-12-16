/**
 * Window 1: overlay-canvas controller.
 *
 * Always transparent and click-through (pointer-events: none).
 * Renders Retina/HiDPI logical-point SVG highlights (ring, box, pulse),
 * curved directional Bezier callout arrows, step progress pills, and TTL fade-out.
 */

import { OpenDiveWsClient } from "./ws_client.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const EXIT_ANIMATION_MS = 230;
const PADDING_PX = 6;

const svgRoot = typeof document !== "undefined" ? document.getElementById("overlay-svg") : null;
const svgLayer = typeof document !== "undefined" ? document.getElementById("overlay-layer") : null;
const labelsLayer = typeof document !== "undefined" ? document.getElementById("overlay-labels") : null;

/** @type {Map<string, { group: SVGGElement, callout: HTMLDivElement | null, ttlTimer: number | null }>} */
const activeHighlights = new Map();

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function syncViewport() {
  if (!svgRoot) return;
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  svgRoot.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svgRoot.setAttribute("width", String(w));
  svgRoot.setAttribute("height", String(h));
}

/**
 * Normalize logical OS point bounds safely.
 * Note: In Retina/HiDPI WebViews, CSS logical pixels already map 1:1 to OS points
 * (display_scale is carried for coordinate provenance and minimum crisp stroke sizing).
 */
function normalizeBounds(bounds) {
  const x = Number.isFinite(bounds?.x) ? bounds.x : 0;
  const y = Number.isFinite(bounds?.y) ? bounds.y : 0;
  const width = Math.max(16, Number.isFinite(bounds?.width) ? bounds.width : 0);
  const height = Math.max(16, Number.isFinite(bounds?.height) ? bounds.height : 0);
  const displayScale = Number.isFinite(bounds?.display_scale) && bounds.display_scale > 0
    ? bounds.display_scale
    : 1.0;
  return { x, y, width, height, displayScale };
}

function appendRingShape(group, rect) {
  const x = rect.x - PADDING_PX;
  const y = rect.y - PADDING_PX;
  const w = rect.width + PADDING_PX * 2;
  const h = rect.height + PADDING_PX * 2;
  const rx = Math.min(20, Math.max(10, Math.min(w, h) * 0.38));

  group.appendChild(
    createSvgEl("rect", { class: "od-shape-ring-glow", x, y, width: w, height: h, rx, ry: rx }),
  );
  group.appendChild(
    createSvgEl("rect", { class: "od-shape-ring-main", x, y, width: w, height: h, rx, ry: rx }),
  );
}

function appendBoxShape(group, rect) {
  const x = rect.x - 4;
  const y = rect.y - 4;
  const w = rect.width + 8;
  const h = rect.height + 8;
  const arm = Math.min(18, Math.max(8, Math.min(w, h) * 0.28));

  group.appendChild(
    createSvgEl("rect", { class: "od-shape-box-fill", x, y, width: w, height: h, rx: 6, ry: 6 }),
  );

  const corners = [
    `M ${x} ${y + arm} L ${x} ${y} L ${x + arm} ${y}`,
    `M ${x + w - arm} ${y} L ${x + w} ${y} L ${x + w} ${y + arm}`,
    `M ${x + w} ${y + h - arm} L ${x + w} ${y + h} L ${x + w - arm} ${y + h}`,
    `M ${x + arm} ${y + h} L ${x} ${y + h} L ${x} ${y + h - arm}`,
  ].join(" ");

  group.appendChild(createSvgEl("path", { class: "od-shape-box-brackets", d: corners }));
}

function appendPulseShape(group, rect) {
  const cx = rect.x + rect.width / 2;
  const cy = rect.y + rect.height / 2;
  const rx = Math.max(18, rect.width / 2 + PADDING_PX);
  const ry = Math.max(18, rect.height / 2 + PADDING_PX);

  group.appendChild(createSvgEl("ellipse", { class: "od-shape-pulse-wave", cx, cy, rx, ry }));
  group.appendChild(
    createSvgEl("ellipse", { class: "od-shape-pulse-wave wave-2", cx, cy, rx, ry }),
  );
  group.appendChild(
    createSvgEl("rect", {
      class: "od-shape-pulse-core",
      x: rect.x - 4,
      y: rect.y - 4,
      width: rect.width + 8,
      height: rect.height + 8,
      rx: Math.min(16, Math.min(rect.width, rect.height) * 0.4),
    }),
  );
}

/**
 * Compute optimal anchor point on the padded target rect facing `arrowFrom`
 * and draw a smooth curved quadratic Bezier callout arrow.
 */
function appendCalloutArrow(group, arrowFrom, rect) {
  const sx = Number(arrowFrom.x);
  const sy = Number(arrowFrom.y);
  if (!Number.isFinite(sx) || !Number.isFinite(sy)) return;

  const pad = PADDING_PX + 5;
  const cx = rect.x + rect.width / 2;
  const cy = rect.y + rect.height / 2;
  const dx = cx - sx;
  const dy = cy - sy;
  const dist = Math.hypot(dx, dy);
  if (dist < 6) return;

  const halfW = rect.width / 2 + pad;
  const halfH = rect.height / 2 + pad;
  const scale = Math.min(
    Math.abs(dx) > 0.001 ? halfW / Math.abs(dx) : Infinity,
    Math.abs(dy) > 0.001 ? halfH / Math.abs(dy) : Infinity,
  );
  const tx = Number.isFinite(scale) ? cx - dx * scale : cx;
  const ty = Number.isFinite(scale) ? cy - dy * scale : cy;

  const mx = (sx + tx) / 2;
  const my = (sy + ty) / 2;
  const curveOffset = Math.min(64, Math.max(18, dist * 0.2));
  const nx = -dy / dist;
  const ny = dx / dist;
  const cpx = mx + nx * curveOffset;
  const cpy = my + ny * curveOffset;

  const d = `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${cpx.toFixed(1)} ${cpy.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}`;
  group.appendChild(createSvgEl("path", { class: "od-arrow-glow", d }));
  group.appendChild(
    createSvgEl("path", { class: "od-arrow-path", d, "marker-end": "url(#od-arrowhead)" }),
  );
  group.appendChild(createSvgEl("circle", { class: "od-arrow-origin", cx: sx, cy: sy, r: 4 }));
}

function createCalloutPill(event, rect) {
  if (!labelsLayer) return null;
  const stepIndex = Math.max(1, Number(event.step_index ?? 1));
  const totalSteps = Math.max(stepIndex, Number(event.total_steps ?? 1));
  const labelText = typeof event.label === "string" ? event.label.trim() : "";
  if (!labelText && totalSteps <= 1) return null;

  const callout = document.createElement("div");
  callout.className = "od-callout";
  callout.dataset.targetId = event.target_id;

  const stepPill = document.createElement("span");
  stepPill.className = "od-step-pill";
  stepPill.textContent = `${stepIndex} / ${totalSteps}`;
  callout.appendChild(stepPill);

  if (labelText) {
    const labelEl = document.createElement("span");
    labelEl.className = "od-callout-label";
    labelEl.textContent = labelText;
    callout.appendChild(labelEl);
  }

  const placeAbove = rect.y >= 50;
  const top = placeAbove ? Math.max(10, rect.y - 40) : Math.min(window.innerHeight - 40, rect.y + rect.height + 14);
  const left = Math.min(Math.max(12, rect.x), Math.max(12, window.innerWidth - 280));
  callout.style.left = `${Math.round(left)}px`;
  callout.style.top = `${Math.round(top)}px`;

  labelsLayer.appendChild(callout);
  return callout;
}

function removeHighlightImmediately(targetId) {
  const entry = activeHighlights.get(targetId);
  if (!entry) return;
  if (entry.ttlTimer !== null) clearTimeout(entry.ttlTimer);
  entry.group.remove();
  entry.callout?.remove();
  activeHighlights.delete(targetId);
}

function fadeOutHighlight(targetId) {
  const entry = activeHighlights.get(targetId);
  if (!entry) return;
  if (entry.ttlTimer !== null) {
    clearTimeout(entry.ttlTimer);
    entry.ttlTimer = null;
  }
  entry.group.classList.add("is-exiting");
  entry.callout?.classList.add("is-exiting");
  activeHighlights.delete(targetId);

  window.setTimeout(() => {
    entry.group.remove();
    entry.callout?.remove();
  }, EXIT_ANIMATION_MS);
}

export function renderOverlayHighlight(event) {
  if (!svgLayer || !event?.target_id || !event?.bounds) return;

  removeHighlightImmediately(event.target_id);
  const rect = normalizeBounds(event.bounds);
  const style = event.style ?? "ring";

  const group = createSvgEl("g", {
    class: `od-target-group style-${style}`,
    "data-target-id": event.target_id,
    "data-display-scale": rect.displayScale,
  });

  if (style === "box") {
    appendBoxShape(group, rect);
  } else if (style === "pulse") {
    appendPulseShape(group, rect);
  } else {
    appendRingShape(group, rect);
  }

  if (event.arrow_from) {
    appendCalloutArrow(group, event.arrow_from, rect);
  }

  svgLayer.appendChild(group);
  const callout = createCalloutPill(event, rect);

  const ttlMs = typeof event.ttl_ms === "number" ? event.ttl_ms : 3000;
  let ttlTimer = null;
  if (ttlMs > 0) {
    ttlTimer = window.setTimeout(() => fadeOutHighlight(event.target_id), ttlMs);
  }

  activeHighlights.set(event.target_id, { group, callout, ttlTimer });
}

export function handleOverlayClear(event) {
  const targetId = event?.target_id ?? null;
  if (targetId === null || targetId === "") {
    for (const id of Array.from(activeHighlights.keys())) {
      fadeOutHighlight(id);
    }
    return;
  }
  fadeOutHighlight(targetId);
}

function handleServerEvent(event) {
  switch (event.type) {
    case "overlay_highlight":
      renderOverlayHighlight(event);
      break;
    case "overlay_clear":
      handleOverlayClear(event);
      break;
    case "blindfold_status":
      if (event.active) {
        handleOverlayClear({ target_id: null });
      }
      break;
    default:
      break;
  }
}

function initOverlayCanvas() {
  document.documentElement.style.pointerEvents = "none";
  document.body.style.pointerEvents = "none";
  syncViewport();
  window.addEventListener("resize", syncViewport);

  const client = new OpenDiveWsClient({
    windowRole: "overlay-canvas",
    trackWindowFocus: false,
    onEvent: (event) => handleServerEvent(event),
  });

  window.__OPENDIVE_OVERLAY__ = {
    client,
    dispatchEvent: handleServerEvent,
    getActiveCount: () => activeHighlights.size,
  };

  void client.start();
}

if (typeof document !== "undefined") {
  initOverlayCanvas();
}
