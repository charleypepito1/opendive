// Logical screen points already map to CSS pixels, including on HiDPI displays.
function createOverlay(root, timers) {
  const svg = root.querySelector("svg");
  const targets = new Map();
  const host = typeof window !== "undefined" ? window : null;
  const globals = typeof globalThis !== "undefined" ? globalThis : null;
  timers ??= host ?? globals;
  const anims = host?.OpenDiveOverlayAnims ?? globals?.OpenDiveOverlayAnims;
  const cursorApi = host?.OpenDiveAgentCursor ?? globals?.OpenDiveAgentCursor;
  const cursor = cursorApi?.create(root, element, timers, () => void syncOverlayVisible());
  let externalActiveFn = null;
  const getActiveCount = () => targets.size + (cursor?.active ? 1 : 0) + (externalActiveFn?.() ? 1 : 0);
  const perceptionId = Symbol("status-seeing");
  const anchorId = Symbol("hud-anchor");
  let prefs = null;
  let viewportW = root.clientWidth, viewportH = root.clientHeight;
  const actions = new Set([
    "click", "double_click", "right_click", "direct_hit", "scroll_down", "scroll_up",
    "slow_scroll", "type", "focus", "window_manage", "seeing",
  ]);
  const clamp = (x, min, max) => Math.max(min, Math.min(x, max));
  const isMac = /mac/i.test(typeof navigator !== "undefined" ? (navigator.platform || navigator.userAgent || "") : "");
  let blindfold = false, lastOverlayVis = false, hideTimer = null, visibilityRequest = 0;

  async function syncOverlayVisible(debounce = false, retry = true) {
    if (isMac) return;
    if (hideTimer != null) timers.clearTimeout(hideTimer);
    hideTimer = null;
    const vis = getActiveCount() > 0;
    if (vis === lastOverlayVis) return;
    // Only expiry gets a grace period. A fading cursor already counts as visible.
    if (!vis && debounce) {
      hideTimer = timers.setTimeout(() => syncOverlayVisible(), 60);
      return;
    }
    const inv = host?.__TAURI__?.core?.invoke ?? host?.__TAURI_INTERNALS__?.invoke;
    if (typeof inv !== "function") return;
    const request = ++visibilityRequest;
    lastOverlayVis = vis;
    try {
      await inv("set_overlay_visible", { visible: vis });
    } catch {
      if (request !== visibilityRequest) return;
      lastOverlayVis = !vis;
      if (retry) void syncOverlayVisible(false, false);
    }
  }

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

  const PREVIEW_LOCK_D = "M-16 -9 V-16 H-9 M9 -16 H16 V-9 M16 9 V16 H9 M-9 16 H-16 V9";
  const PREVIEW_CROSS_D = "M-7 0 H-3 M3 0 H7 M0 -7 V-3 M0 3 V7";

  function makePreviewTag(event, id, isDryRun) {
    const tag = document.createElement("div");
    tag.className = "od-preview-tag";
    tag.dataset.targetId = id;
    tag.dataset.mode = isDryRun ? "dry-run" : "click";
    tag.textContent = isDryRun ? "DRY RUN" : "CLICK";
    root.append(tag);
    return tag;
  }

  function placePreviewTag(target, width, height) {
    const { tag, cx, cy, tagW } = target;
    const tagH = 16;
    const gap = 6;
    const rawLeft = cx + 16 - tagW;
    const left = width > 0 ? clamp(Math.round(rawLeft), 4, Math.max(4, width - tagW - 4)) : Math.round(rawLeft);
    const aboveTop = cy - 16 - gap - tagH;
    const flipped = aboveTop < 4;
    const rawTop = flipped ? cy + 16 + gap : aboveTop;
    const top = height > 0 ? clamp(Math.round(rawTop), 4, Math.max(4, height - tagH - 4)) : Math.round(rawTop);
    tag.style.left = left + "px";
    tag.style.top = top + "px";
    tag.dataset.placement = flipped ? "below" : "above";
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
    viewportW = w;
    viewportH = h;
    const occupied = Array.from(targets.values(), target => target.rect);
    for (const target of targets.values()) {
      if (target.place) target.place(w, h);
      else if (target.isPreview) placePreviewTag(target, w, h);
      else placeTag(target, w, h, occupied);
    }
  }

  const observer = new ResizeObserver(layout);
  observer.observe(root);

  function remove(id) {
    const target = targets.get(id);
    if (!target) return;
    timers.clearTimeout(target.timer);
    if (!target.place) observer.unobserve(target.tag);
    target.tag.remove();
    target.group.remove();
    targets.delete(id);
  }

  function clear(id, instant = true) {
    if (id == null) {
      for (const key of targets.keys()) remove(key);
    } else remove(id);
    cursor?.stop(id, instant);
    void syncOverlayVisible();
  }

  function finishActions() {
    for (const [id, target] of targets) {
      if (actions.has(target.style)) remove(id);
    }
    // Preference previews outlive the voice command's IDLE and action_result events.
    cursor?.finish();
    void syncOverlayVisible();
  }

  function arm(id, target, ttl) {
    if (target.timer != null) timers.clearTimeout(target.timer);
    target.timer = ttl > 0 ? timers.setTimeout(() => {
      if (targets.get(id) !== target) return;
      remove(id);
      cursor?.expire(id);
      void syncOverlayVisible(true);
    }, ttl) : null;
  }

  function register(id, target, ttl) {
    targets.set(id, target);
    arm(id, target, ttl);
    if (!target.place) {
      observer.observe(target.tag);
      layout();
    }
    void syncOverlayVisible();
  }

  function actionTtl(style, ms) {
    // Continuous cues renew on repeated events. A lost clear must never pin the WebView.
    const slow = style === "slow_scroll", scroll = style === "scroll_down" || style === "scroll_up";
    // Normal slow scrolling takes 12–14 beats of 450 ms, up to 40 with a longer explicit TTL.
    const fallback = slow ? 7000 : scroll ? 460 : 420;
    const limit = slow ? 20000 : style === "seeing" ? 5000 : 1000;
    return Number.isFinite(ms) && ms > 0 ? Math.min(ms, limit) : fallback;
  }

  function highlightPreview(event, id, bounds, ttl_ms) {
    const cx = Math.round(Number.isFinite(event.x) ? event.x : bounds.x + bounds.width / 2);
    const cy = Math.round(Number.isFinite(event.y) ? event.y : bounds.y + bounds.height / 2);
    const isDryRun = ttl_ms === 0 || (typeof event.label === "string" && event.label.startsWith("[dry-run]"));
    const group = element("g", {
      "data-target-id": id,
      class: "style-preview",
      transform: `translate(${cx} ${cy})`,
      "aria-hidden": "true",
    });
    const lock = element("g", { class: "od-lock" });
    lock.append(
      element("path", { d: PREVIEW_LOCK_D, class: "od-casing", "stroke-width": 3.5 }),
      element("path", { d: PREVIEW_LOCK_D, class: "od-ink", "stroke-width": 1.5 }),
    );
    const cross = element("g", { class: "od-crosshair" });
    cross.append(
      element("path", { d: PREVIEW_CROSS_D, class: "od-casing", "stroke-width": 3 }),
      element("path", { d: PREVIEW_CROSS_D, class: "od-amber", "stroke-width": 1 }),
    );
    const centerMark = element("rect", { x: -1.5, y: -1.5, width: 3, height: 3, class: "od-center-mark" });
    group.append(lock, cross, centerMark);
    svg.append(group);
    const tag = makePreviewTag(event, id, isDryRun);
    const rect = { l: cx - 16, t: cy - 16, r: cx + 16, b: cy + 16 };
    register(id, { group, tag, rect, isPreview: true, cx, cy, tagW: isDryRun ? 60 : 46 }, ttl_ms);
  }

  function toCssBounds(b) {
    if (isMac || !b || b._css) return b;
    const rawScale = Number(b.display_scale || 0);
    const dpr = rawScale > 1.01 ? rawScale : Number(host?.devicePixelRatio || 1);
    const sx = Number(host?.screenX || 0), sy = Number(host?.screenY || 0);
    if (dpr <= 1.01 && sx === 0 && sy === 0) return b;
    const div = dpr > 1.01 ? dpr : 1;
    return { ...b, x: (b.x / div) - sx, y: (b.y / div) - sy, width: b.width / div, height: b.height / div, display_scale: 1 };
  }
  function toCssPoint(pt, b) {
    if (isMac || !pt) return pt;
    const rawScale = Number(b?.display_scale || 0);
    const dpr = rawScale > 1.01 ? rawScale : Number(host?.devicePixelRatio || 1);
    const sx = Number(host?.screenX || 0), sy = Number(host?.screenY || 0);
    if (dpr <= 1.01 && sx === 0 && sy === 0) return pt;
    const div = dpr > 1.01 ? dpr : 1;
    return { ...pt, x: (pt.x / div) - sx, y: (pt.y / div) - sy };
  }

  function highlight(event, id = event.target_id) {
    const rawBounds = event.bounds, style = event.style ?? "box";
    if (blindfold || !id || !rawBounds) return;
    const bounds = toCssBounds(rawBounds);
    const cssEvent = bounds === rawBounds && !event.arrow_from ? event : { ...event, bounds, arrow_from: toCssPoint(event.arrow_from, rawBounds) };
    const action = actions.has(style);
    const ttl = action ? actionTtl(style, cssEvent.ttl_ms) : (cssEvent.ttl_ms ?? 3000);
    const continuous = style === "slow_scroll" || style === "seeing";
    const lifetime = action && !continuous ? ttl / (prefs?.animation_speed ?? 1) : ttl;
    const { x, y, width, height } = bounds;
    const current = targets.get(id);
    const renewal = continuous
      ? JSON.stringify([style, x, y, width, height, cssEvent.label]) : null;
    if (renewal && current?.renewal === renewal) {
      if (id !== perceptionId) cursor?.highlight(cssEvent, current, ttl);
      arm(id, current, ttl);
      void syncOverlayVisible();
      return;
    }
    // Replace in one visibility transaction, even when this is the last live target.
    if (id !== perceptionId) remove(perceptionId);
    if (style === "seeing") {
      for (const [existingId, existing] of Array.from(targets.entries())) {
        if (existingId !== id && existing.style === "seeing") remove(existingId);
      }
    }
    remove(id);
    const cue = action && anims?.render(cssEvent, element, viewportW, viewportH, ttl);
    if (id !== perceptionId) cursor?.highlight(cssEvent, cue, ttl);
    if (cue) {
      svg.append(cue.group);
      root.append(cue.tag);
      register(id, { ...cue, style, renewal }, lifetime);
      return;
    }
    if (style === "preview") {
      highlightPreview(cssEvent, id, bounds, ttl);
      return;
    }
    const rect = {
      l: Math.round(x) - 3.5, t: Math.round(y) - 3.5,
      r: Math.round(x + width) + 3.5, b: Math.round(y + height) + 3.5,
    };
    const group = element("g", { "data-target-id": id, class: "style-" + style });
    const tick = element("g");
    if (cssEvent.arrow_from) connect(group, cssEvent.arrow_from, rect);
    group.append(tick);
    drawFrame(group, rect, action ? "box" : style);
    svg.append(group);
    const tag = makeTag(cssEvent);
    register(id, { group, tag, tick, rect, style, renewal }, ttl);
  }

  function flashAnchor({ hud_anchor: anchor, hud_x, hud_y }) {
    if (!anims) return;
    // The daemon already supplies logical desktop points, even on scaled Windows displays.
    let x = viewportW / 2, y = isMac ? 32 : viewportH - 72;
    if (anchor === "custom" && Number.isFinite(hud_x) && Number.isFinite(hud_y)) {
      x = hud_x - (host?.screenX ?? 0);
      y = hud_y - (host?.screenY ?? 0);
    } else if (anchor && anchor !== "auto") {
      if (anchor.endsWith("_left")) x = 36;
      if (anchor.endsWith("_right")) x = viewportW - 36;
      y = anchor.startsWith("top_") ? 32 : viewportH - (isMac ? 40 : 72);
    }
    const bounds = { x: clamp(x, 0, viewportW), y: clamp(y, 0, viewportH), width: 0, height: 0 };
    const event = { style: "anchor", target_id: "hud-anchor", bounds };
    const cue = anims.render(event, element, viewportW, viewportH, 650);
    remove(anchorId);
    svg.append(cue.group);
    root.append(cue.tag);
    register(anchorId, cue, 650);
  }

  function applyPrefs(next) {
    if (!next) return;
    const previous = prefs;
    prefs = { ...next };
    if (root.dataset) root.dataset.labels = prefs.show_action_labels === false ? "off" : "on";
    root.style?.setProperty?.("--od-anim-speed", String(prefs.animation_speed ?? 1));
    const changed = key => previous && previous[key] !== prefs[key];
    if (!blindfold && prefs.cursor_enabled !== false &&
        (changed("cursor_scale") || changed("cursor_shape") || changed("cursor_enabled") || changed("cursor_trail"))) {
      cursor?.previewScale(prefs);
    } else cursor?.setPrefs(prefs);
    if (!blindfold && prefs.hud_anchor !== "follow_cursor" && (changed("hud_anchor") || changed("hud_x") || changed("hud_y"))) flashAnchor(prefs);
    void syncOverlayVisible();
  }

  function dispatchEvent(event) {
    switch (event.type) {
      case "runtime_settings": applyPrefs(event.overlay_prefs); break;
      case "overlay_highlight": highlight(event); break;
      case "overlay_clear": clear(event.target_id, false); break;
      case "status_update":
        if (blindfold) break;
        if (event.phase === "seeing" || event.phase === "thinking") {
          cursor?.wait(Array.from(targets.values()).at(-1)?.rect);
          void syncOverlayVisible();
        } else if (cursor?.active) {
          cursor.endWait();
          void syncOverlayVisible();
        }
        if (event.phase === "seeing" && anims) {
          // A bounds-aware highlight takes precedence over the daemon's general status.
          for (const [id, target] of targets) {
            if (id !== perceptionId && target.style === "seeing") return;
          }
          highlight({
            target_id: "od-status-seeing", style: "seeing", label: "",
            bounds: { x: 0, y: 0, width: viewportW, height: viewportH, _css: true },
          }, perceptionId);
        } else if (targets.has(perceptionId)) {
          remove(perceptionId);
          void syncOverlayVisible(true);
        }
        break;
      case "action_result":
      case "qa_answer":
      case "confirm_request":
        finishActions();
        break;
      case "hold_state":
        if (event.held) finishActions();
        break;
      case "state_changed":
      case "blindfold_status":
        blindfold = event.blindfold_active ?? event.active ?? blindfold;
        if (blindfold) clear();
        else if (event.state === "IDLE" || event.state === "HELD" || event.state === "AWAITING_CONFIRM" || event.state === "ARMED") finishActions();
        break;
    }
  }

  function setExternalActiveCheck(fn) { externalActiveFn = typeof fn === "function" ? fn : null; }
  return { dispatchEvent, clear, getActiveCount, setExternalActiveCheck, syncVisibility: () => void syncOverlayVisible(false) };
}
