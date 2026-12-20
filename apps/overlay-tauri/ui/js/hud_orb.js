// One animation clock for the visible HUD. Elapsed time always uses real seconds.
function createHudOrb(stage, timers, reduced = { matches: true }) {
  const find = id => stage.querySelector("#" + id);
  const orb = find("companion-orb"), wave = find("voice-trace"), work = find("work-trace");
  const elapsed = find("listen-elapsed");
  const tau = 2 * Math.PI, interval = 1000 / 60;
  const now = () => timers?.now?.() ?? (typeof performance !== "undefined" ? performance.now() : Date.now());
  const doc = stage.ownerDocument || (typeof document !== "undefined" ? document : null);
  const style = typeof getComputedStyle === "function" ? getComputedStyle(stage) : null;
  const color = (name, fallback) => style?.getPropertyValue?.("--" + name)?.trim() || fallback;
  const ember = color("orb-ember", "#f19e37"), light = color("orb-light", "#ffd58a"), sun = color("orb-sun", "#ffb646");
  const fire = color("orb-fire", "rgba(248,138,48,.5)"), pearl = color("orb-pearl", "#fffada"), solar = color("orb-solar", "#ef7f18");
  const umber = color("orb-umber", "#372a20"), coal = color("orb-coal", "#7f310b");
  const ink = color("rail-ink", "#0c0c0c"), signal = color("rail-signal", "#b76a0a");
  const levels = new Float32Array(79), targets = new Float32Array(79);
  let mode = "", rail = false, speed = 1, scale = 1, phase = "";
  let frame, tick, started = null, lastDraw, nextDraw, lastAudio, motion = 0, energy = 0, target = 0;

  // Older hosts and standalone DOM tests may supply only part of the canvas API.
  function context(canvas) {
    let ctx;
    try { ctx = canvas?.getContext?.("2d"); } catch { return null; }
    const methods = ["setTransform", "clearRect", "beginPath", "moveTo", "lineTo", "stroke",
      "arc", "fill", "fillRect", "createRadialGradient", "drawImage", "translate", "rotate", "scale"];
    return ctx && methods.every(key => typeof ctx[key] === "function") ? ctx : null;
  }
  const globe = context(orb), bars = context(wave), spinner = context(work);

  function prepare(ctx, canvas, w, h) {
    const pixel = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const density = Math.min(4, Math.max(2, pixel * scale));
    const width = Math.round(w * density), height = Math.round(h * density);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(width / w, 0, 0, height / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.globalAlpha = 1;
  }

  function circle(ctx, x, y, radius, paint) {
    ctx.fillStyle = paint;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, tau);
    ctx.fill();
  }

  function glow(ctx, x, y, radius, stops) {
    const paint = ctx.createRadialGradient(x, y, 0, x, y, radius);
    if (!paint?.addColorStop) return;
    for (const [offset, tone] of stops) paint.addColorStop(offset, tone);
    circle(ctx, x, y, radius, paint);
  }

  // Calm liquid-amber orb: smooth spherical shading, gentle drifting specular pockets,
  // and subtle voice-reactive breathing (no chaotic outer wire loops or blinding flare).
  function companion(t) {
    if (!globe) return;
    prepare(globe, orb, 68, 68);
    globe.translate(34, 34);
    const live = !reduced.matches;
    const breath = live ? .95 + .03 * Math.sin(2.4 * t) + .09 * energy : 1;
    globe.scale(breath, breath);
    // Soft warm ambient halo
    globe.globalAlpha = .34 + .24 * energy;
    glow(globe, 0, 0, 32, [[0, ember], [.58, fire], [1, "transparent"]]);
    globe.globalAlpha = 1;
    // Deep, rich spherical amber-to-umber body
    glow(globe, -2, -2, 20, [[0, sun], [.36, ember], [.76, coal], [1, umber]]);

    // Clip drifting liquid light gently inside the sphere so edges stay razor clean.
    globe.save?.();
    globe.beginPath();
    globe.arc(0, 0, 19.6, 0, tau);
    globe.clip?.();
    globe.globalCompositeOperation = "lighter";
    const ox = live ? Math.cos(t * 1.45) * 6.5 : -4;
    const oy = live ? Math.sin(t * 1.15) * 5.8 : -4;
    globe.globalAlpha = .42 + .28 * energy;
    glow(globe, ox, oy, 15 + 3 * energy, [[0, pearl], [.32, light], [.72, solar], [1, "transparent"]]);
    globe.globalAlpha = .28 + .2 * energy;
    glow(globe, -ox * .9, -oy * .85, 14 + 2.5 * energy, [[0, sun], [.55, ember], [1, "transparent"]]);
    globe.restore?.();

    // Subtle crisp glass rim
    globe.globalCompositeOperation = "source-over";
    globe.globalAlpha = .38 + .26 * energy;
    globe.strokeStyle = light;
    globe.lineWidth = 1;
    globe.beginPath();
    globe.arc(0, 0, 19.4, 0, tau);
    globe.stroke();
  }

  function audio({ bands = [], peak = 0, is_speech }) {
    if (started === null) return;
    lastAudio = now();
    const gain = is_speech ? 1 : .22;
    target = 0;
    for (let i = 0; i < targets.length; i++) {
      const pos = i / (targets.length - 1) * (bands.length - 1);
      const lo = Math.floor(pos), f = pos - lo;
      const band = bands.length ? bands[lo] * (1 - f) + bands[Math.ceil(pos)] * f : peak;
      // Normal speech is well below full scale. Keep quiet consonants legible.
      const value = Math.sqrt(Math.min(1, Math.max(0, band * 2.4 + peak * 1.2))) * gain;
      targets[i] = value;
      target = Math.max(target, value);
    }
  }

  function listening(ms, t) {
    if (ms - lastAudio > 200) { targets.fill(0); target = 0; }
    const smooth = (a, b) => reduced.matches ? b : a + (b - a) * (b > a ? .36 : .14);
    energy = smooth(energy, target);
    if (!rail) companion(t);
    if (!bars) return;
    const w = rail ? 78 : 168, h = rail ? 24 : 22, count = rail ? 20 : 42;
    prepare(bars, wave, w, h);
    bars.lineCap = "round";
    bars.lineWidth = rail ? 2 : 1.6;
    for (let i = 0; i < count; i++) {
      const x = i / (count - 1), index = Math.round(x * (levels.length - 1));
      const volume = levels[index] = smooth(levels[index], targets[index]);
      const signalShape = Math.abs(.68 * Math.sin(x * 16 + t * 2.1) + .32 * Math.sin(x * 36 - t * 3.4));
      const envelope = Math.sin(Math.PI * x) ** .55;
      const amp = .6 + (h / 2 - 2.0) * volume * envelope * (.22 + .78 * signalShape);
      const px = rail ? 1 + i * 4 : 2 + i * 4;
      bars.globalAlpha = rail ? 1 : .24 + .52 * envelope;
      bars.strokeStyle = rail ? (i === 7 || i === 8 ? signal : ink) : (i % 6 ? ember : light);
      bars.beginPath();
      bars.moveTo(px, h / 2 - amp);
      bars.lineTo(px, h / 2 + amp);
      bars.stroke();
    }
  }

  function working(t) {
    if (!spinner) return;
    const size = rail ? 16 : 32;
    prepare(spinner, work, size, size);
    spinner.translate(size / 2, size / 2);
    const turns = t / 2.2;
    if (rail) {
      spinner.rotate(Math.floor(turns * 24) * tau / 12);
      spinner.fillStyle = ink;
      for (let i = 0; i < 12; i++) {
        spinner.globalAlpha = (i + 1) / 12;
        spinner.fillRect(-.72, -7.5, 1.44, 4);
        spinner.rotate(tau / 12);
      }
      return;
    }
    // Crisp hairline orbital track + smooth sweeping amber arc around a calm breathing ember orb.
    const r = 12.5;
    spinner.lineCap = "round";
    spinner.lineWidth = 1.35;
    spinner.strokeStyle = light;
    spinner.globalAlpha = .14;
    spinner.beginPath();
    spinner.arc(0, 0, r, 0, tau);
    spinner.stroke();

    const angle = turns * tau;
    spinner.lineWidth = 1.6;
    spinner.strokeStyle = ember;
    spinner.globalAlpha = .92;
    spinner.beginPath();
    spinner.arc(0, 0, r, angle, angle + 1.45);
    spinner.stroke();

    // Cohesive mini amber orb core (same liquid shading as listening orb, calm slow pulse)
    const core = 6.2 + .45 * Math.sin(t * 2.8);
    spinner.globalAlpha = .42;
    glow(spinner, 0, 0, 10.5, [[0, ember], [1, "transparent"]]);
    spinner.globalAlpha = 1;
    glow(spinner, -1.2, -1.2, core, [[0, pearl], [.35, light], [.72, ember], [1, coal]]);
  }

  function draw(ms) {
    if (mode === "listen") {
      const tenths = Math.max(0, Math.floor((ms - started) / 100));
      const pad = n => String(n).padStart(2, "0");
      const time = pad(Math.floor(tenths / 600)) + ":" + pad(Math.floor(tenths / 10) % 60) + "." + tenths % 10;
      if (elapsed && elapsed.textContent !== time) elapsed.textContent = time;
      listening(ms, reduced.matches ? 0 : motion);
    } else if (mode === "work") working(reduced.matches ? 0 : motion);
  }

  function animate() {
    if (!mode || doc?.hidden) return;
    const ms = now();
    if (reduced.matches || ms >= nextDraw - .8) {
      const rate = mode !== "work" ? 1 : phase === "Seeing" ? 1.35 : phase === "Acting" ? 1.85 : 1;
      motion += Math.min(ms - lastDraw, 100) * speed * rate / 1000;
      lastDraw = ms;
      nextDraw = ms - nextDraw > interval ? ms + interval : nextDraw + interval;
      draw(ms);
    }
    if (reduced.matches) {
      if (mode === "listen") tick = timers?.setTimeout?.(animate, 100);
    } else if (typeof requestAnimationFrame === "function") frame = requestAnimationFrame(animate);
  }

  function restart() {
    if (frame != null && typeof cancelAnimationFrame === "function") cancelAnimationFrame(frame);
    if (tick != null) timers?.clearTimeout?.(tick);
    frame = tick = null;
    if (!mode || doc?.hidden) return;
    nextDraw = lastDraw = now();
    animate();
  }

  function update({ active, listening, working, theme, phaseLabel, prefs, step }) {
    const next = !active ? "" : listening ? "listen" : working ? "work" : "";
    if (listening && started === null) started = now();
    if (!listening && started !== null) {
      started = null;
      levels.fill(0); targets.fill(0); target = energy = 0;
    }
    if (orb) orb.hidden = next !== "listen" || theme !== "orb";
    if (elapsed) elapsed.hidden = next !== "listen";
    const progress = step?.total_steps ? Math.min(1, (step.step_index ?? 1) / step.total_steps) : 0;
    stage.style?.setProperty?.("--hud-progress", String(progress));
    const changed = mode !== next || rail !== (theme === "rail") || scale !== (prefs?.hud_scale ?? 1);
    mode = next;
    rail = theme === "rail";
    speed = prefs?.animation_speed ?? 1;
    scale = prefs?.hud_scale ?? 1;
    phase = phaseLabel;
    if (changed) restart();
  }

  reduced.addEventListener?.("change", restart);
  doc?.addEventListener?.("visibilitychange", restart);
  return { update, audio };
}
