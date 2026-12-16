// Logical screen points already map to CSS pixels, including on HiDPI displays.
function createOverlay(root, timers = window) {
  const svg = root.querySelector("svg");
  const targets = new Map();
  const clamp = (x, min, max) => Math.max(min, Math.min(x, max));
  let blindfold = false;

  function element(name, attrs = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  }

  function stroke(group, d, width = 1) {
    group.append(
      element("path", { d, class: "od-casing", "stroke-width": width + 2 }),
      element("path", { d, class: "od-ink", "stroke-width": width }),
    );
  }

  function drawFrame(group, { l, t, r, b }, style) {
    const frame = `M${l} ${t}H${r}V${b}H${l}Z`;
    if (style === "ring") {
      stroke(group, frame);
      return;
    }
    if (style === "pulse") {
      const pulse = element("g", { class: "od-pulse" });
      pulse.style.setProperty("--sx", 1 + 16 / (r - l));
      pulse.style.setProperty("--sy", 1 + 16 / (b - t));
      stroke(pulse, frame);
      group.append(pulse);
    }
    const a = Math.min(7, (r - l) / 2, (b - t) / 2);
    stroke(group, [
      `M${l} ${t + a}V${t}h${a}`, `M${r - a} ${t}H${r}v${a}`,
      `M${r} ${b - a}V${b}h-${a}`, `M${l + a} ${b}H${l}v-${a}`,
    ].join(" "), 1.5);
  }

  function connect(group, { x, y }, { l, t, r, b }) {
    // Stop at the first intersection with the padded frame.
    const cx = (l + r) / 2, cy = (t + b) / 2;
    const dx = x - cx, dy = y - cy;
    const scale = Math.max(Math.abs(dx) * 2 / (r - l), Math.abs(dy) * 2 / (b - t));
    if (scale > 1) stroke(group, `M${x} ${y}L${cx + dx / scale} ${cy + dy / scale}`);
  }

  function makeTag(event) {
    const tag = document.createElement("div");
    tag.className = "od-callout";
    tag.dataset.targetId = event.target_id;
    const count = document.createElement("code");
    count.textContent = `${event.step_index ?? 1}/${event.total_steps ?? 1}`;
    tag.append(count);
    if (event.label) {
      const label = document.createElement("span");
      label.textContent = event.label;
      tag.append(label);
    }
    root.append(tag);
    return tag;
  }

  function placeTag({ tag, tick, rect }, width, height, occupied) {
    const { l, t, r, b } = rect;
    const w = tag.offsetWidth, h = tag.offsetHeight;
    const gap = 9;
    const fitX = x => clamp(Math.round(x), 4, width - w - 4);
    const fitY = y => clamp(Math.round(y), 4, height - h - 4);
    const choices = [];
    for (const x of [r, l]) {
      if (x < 4 || x > width - 4) continue;
      const left = fitX(x === r ? x - w + 9 : x - 9);
      choices.push(
        { left, top: b + gap, d: `M${x} ${b}v${gap}` },
        { left, top: t - gap - h, d: `M${x} ${t}v-${gap}` },
      );
    }
    for (const y of [b, t]) {
      if (y < 4 || y > height - 4) continue;
      const top = fitY(y - h / 2);
      choices.push(
        { left: r + gap, top, d: `M${r} ${y}h${gap}` },
        { left: l - gap - w, top, d: `M${l} ${y}h-${gap}` },
      );
    }

    const fits = choices.filter(({ left, top }) =>
      left >= 3 && top >= 3 && left + w <= width - 3 && top + h <= height - 3);
    const free = fits.find(({ left, top }) => occupied.every(other =>
      left + w < other.l || left > other.r || top + h < other.t || top > other.b));
    // A target can itself fill the viewport. Keep the tag inside in that case.
    const choice = free ?? fits[0] ?? choices[0] ?? { left: l + gap, top: t + gap };
    const left = fitX(choice.left), top = fitY(choice.top);
    tag.style.left = left + "px";
    tag.style.top = top + "px";
    tick.replaceChildren();
    if (fits.length) stroke(tick, choice.d);
    occupied.push({ l: left, t: top, r: left + w, b: top + h });
  }

  function layout() {
    const w = root.clientWidth, h = root.clientHeight;
    const occupied = Array.from(targets.values(), target => target.rect);
    for (const target of targets.values()) placeTag(target, w, h, occupied);
  }

  const observer = new ResizeObserver(layout);
  observer.observe(root);

  function clear(id) {
    if (id == null) {
      for (const key of targets.keys()) clear(key);
      return;
    }
    const target = targets.get(id);
    if (!target) return;
    timers.clearTimeout(target.timer);
    observer.unobserve(target.tag);
    target.tag.remove();
    target.group.remove();
    targets.delete(id);
  }

  function highlight(event) {
    const { target_id: id, bounds, style = "box", ttl_ms = 3000 } = event;
    if (blindfold || !id || !bounds) return;
    clear(id);
    const { x, y, width, height } = bounds;
    const rect = {
      l: Math.round(x) - 3.5, t: Math.round(y) - 3.5,
      r: Math.round(x + width) + 3.5, b: Math.round(y + height) + 3.5,
    };
    const group = element("g", { "data-target-id": id, class: "style-" + style });
    const tick = element("g");
    if (event.arrow_from) connect(group, event.arrow_from, rect);
    group.append(tick);
    drawFrame(group, rect, style);
    svg.append(group);
    const tag = makeTag(event);
    const timer = ttl_ms > 0 ? timers.setTimeout(() => clear(id), ttl_ms) : null;
    targets.set(id, { group, tag, tick, rect, timer });
    observer.observe(tag);
    layout();
  }

  function dispatchEvent(event) {
    switch (event.type) {
      case "overlay_highlight": highlight(event); break;
      case "overlay_clear": clear(event.target_id); break;
      case "state_changed":
      case "blindfold_status":
        blindfold = event.blindfold_active ?? event.active ?? blindfold;
        if (blindfold) clear();
        break;
    }
  }

  return { dispatchEvent, clear, getActiveCount: () => targets.size };
}
