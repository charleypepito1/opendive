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
  let filaments;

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

  // Cache silky spherical filament rings and micro-sparks once (zero path churn per frame).
  function weave() {
    const layer = doc?.createElement?.("canvas"), ctx = context(layer);
    if (!ctx) return null;
    layer.width = layer.height = 300;
    ctx.setTransform(3, 0, 0, 3, 150, 150);
    ctx.globalCompositeOperation = "lighter";
    let seed = 87433;
    const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
    ctx.globalAlpha = .14;
    for (let j = 0; j < 72; j++) {
      const p = j / 72 * tau;
      ctx.beginPath();
      for (let i = 0; i <= 180; i++) {
        const a = i / 180 * tau;
        const drift = .52 * Math.sin(2 * a + p) + .26 * Math.cos(3 * a - p);
        const r = 27.5 * Math.cos(drift * .65) + 2.2 * Math.sin(a * 2 - p);
        ctx.lineTo(r * Math.cos(a), r * Math.sin(a));
      }
      ctx.strokeStyle = j % 5 ? ember : light;
      ctx.lineWidth = .32 + random() * .38;
      ctx.stroke();
    }
    for (let i = 0; i < 900; i++) {
      const a = random() * tau, r = 29 * (1 - (random() - .08) ** 3);
      ctx.globalAlpha = random() * .78;
      circle(ctx, r * Math.sin(a), r * Math.cos(a), .14 + random() * .42, light);
    }
    return layer;
  }

  function companion(t) {
    if (!globe) return;
    if (filaments === undefined) filaments = weave();
    prepare(globe, orb, 100, 100);
    globe.translate(50, 50);
    const live = !reduced.matches;
    const pulse = live ? .94 + .035 * Math.sin(3.1 * t) + .14 * energy : 1;
    globe.scale(pulse, pulse);
    globe.globalAlpha = .72 + .28 * energy;
    glow(globe, 0, 0, 46, [[0, sun], [.52, ember], [.7, fire], [1, "transparent"]]);
    globe.globalAlpha = 1;
    glow(globe, 0, 0, 31, [[0, umber], [.56, coal], [.84, solar], [1, sun]]);

    // Drifting warm internal plasma pockets that brighten with voice energy.
    globe.globalCompositeOperation = "lighter";
    const ox = live ? Math.cos(t * 1.9) * 8.5 : -4, oy = live ? Math.sin(t * 1.5) * 7.5 : -4;
    globe.globalAlpha = .58 + .35 * energy;
    glow(globe, ox, oy, 22 + 5 * energy, [[0, pearl], [.38, light], [.75, solar], [1, "transparent"]]);
    globe.globalAlpha = .42 + .3 * energy;
    glow(globe, -ox * .85, -oy * .9, 20 + 4 * energy, [[0, sun], [.55, ember], [1, "transparent"]]);

    // Counter-rotating cached filament layers create fluid 3D swirling shimmer.
    if (filaments) {
      const w1 = live ? .08 * Math.sin(t * 2.4) : 0, w2 = live ? .07 * Math.cos(t * 1.8) : 0;
      globe.save?.();
      globe.rotate(live ? t * .95 : 0);
      globe.scale(1 + w1, 1 - w1);
      globe.globalAlpha = .62 + .22 * energy;
      globe.drawImage(filaments, -50, -50, 100, 100);
      globe.restore?.();

      globe.save?.();
      globe.rotate(live ? -t * .72 + 1.1 : 1.1);
      globe.scale(1 - w2, 1 + w2);
      globe.globalAlpha = .48 + .25 * energy;
      globe.drawImage(filaments, -50, -50, 100, 100);
      globe.restore?.();
    }

    // Three live voice-reactive golden aurora ribbons flowing around the limb.
    for (let k = 0; k < 3; k++) {
      const dir = k % 2 ? -1 : 1, band = levels[k * 24 + 10] || 0;
      const baseR = 23.5 + k * 2.4 + energy * 2.2;
      globe.beginPath();
      for (let i = 0; i <= 48; i++) {
        const a = i / 48 * tau;
        const ripple = live
          ? (1.6 + 3.6 * energy + 2.4 * band) * Math.sin(3 * a + dir * t * (2.6 + k * .7) + k * 2.1)
            + (1.1 + 1.8 * energy) * Math.cos(2 * a - dir * t * 1.9 + k)
          : 0;
        const r = baseR + ripple;
        const px = r * Math.cos(a), py = r * Math.sin(a);
        if (i === 0) globe.moveTo(px, py); else globe.lineTo(px, py);
      }
      globe.strokeStyle = k === 0 ? pearl : k === 1 ? light : ember;
      globe.lineWidth = k === 0 ? 1.15 : 1.45;
      globe.globalAlpha = (.32 + .46 * energy) * (1 - k * .18);
      globe.stroke();
    }
    globe.globalCompositeOperation = "source-over";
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
    const w = rail ? 78 : 237, h = rail ? 24 : 34, count = rail ? 20 : 79;
    prepare(bars, wave, w, h);
    bars.lineCap = "round";
    bars.lineWidth = rail ? 2 : 1.75;
    for (let i = 0; i < count; i++) {
      const x = i / (count - 1), index = Math.round(x * (levels.length - 1));
      const volume = levels[index] = smooth(levels[index], targets[index]);
      const signalShape = Math.abs(.68 * Math.sin(x*22 + t*2.2) + .32 * Math.sin(x*53 - t*3.9));
      const envelope = Math.sin(Math.PI * x) ** .45;
      const amp = .55 + (h/2 - 1.7) * volume * envelope * (.18 + .82 * signalShape);
      const px = rail ? 1 + i*4 : 1.5 + i*3;
      bars.globalAlpha = rail ? 1 : .33 + .66 * envelope;
      bars.strokeStyle = rail ? (i === 7 || i === 8 ? signal : ink) : (i % 6 ? ember : light);
      bars.beginPath();
      bars.moveTo(px, h/2 - amp);
      bars.lineTo(px, h/2 + amp);
      bars.stroke();
    }
  }

  function working(t) {
    if (!spinner) return;
    const size = rail ? 16 : 44;
    prepare(spinner, work, size, size);
    spinner.translate(size/2, size/2);
    const turns = t / 3;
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
    spinner.rotate(turns * tau + Math.PI);
    spinner.lineWidth = 1.55;
    spinner.strokeStyle = ember;
    for (let i = 0; i < 48; i++) {
      const start = (i - 48) * .09;
      spinner.globalAlpha = ((i + 1) / 48) ** 1.6;
      spinner.beginPath();
      spinner.arc(0, 0, 15.5, start, start + .113);
      spinner.stroke();
    }
    glow(spinner, 15.5, 0, 6, [[0, sun], [1, "transparent"]]);
    circle(spinner, 15.5, 0, 2.5, light);
    glow(spinner, 0, 0, 14, [[0, ember], [1, "transparent"]]);
    glow(spinner, 0, 0, 5 + .55 * Math.sin(t*3), [[0, pearl], [.55, sun], [1, solar]]);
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
