// One animation clock for the visible HUD. Elapsed time always uses real seconds.
function createHudOrb(stage, timers, reduced = { matches: true }) {
  const find = id => stage.querySelector("#" + id);
  const orb = find("companion-orb"), wave = find("voice-trace"), work = find("work-trace");
  const elapsed = find("listen-elapsed");
  const tau = 2 * Math.PI, interval = 1000 / 60, N = 384;
  const now = () => timers?.now?.() ?? (typeof performance !== "undefined" ? performance.now() : Date.now());
  const doc = stage.ownerDocument || (typeof document !== "undefined" ? document : null);
  const style = typeof getComputedStyle === "function" ? getComputedStyle(stage) : null;
  const color = (name, fallback) => style?.getPropertyValue?.("--" + name)?.trim() || fallback;
  const ember = color("orb-ember", "#f19e37"), light = color("orb-light", "#ffd58a"), sun = color("orb-sun", "#ffb646");
  const coal = color("orb-coal", "#7f310b"), umber = color("orb-umber", "#372a20");
  const ink = color("rail-ink", "#0c0c0c"), signal = color("rail-signal", "#b76a0a");
  const levels = new Float32Array(79), targets = new Float32Array(79);
  const clamp = x => (x < 0 ? 0 : x > 1 ? 1 : x);
  const sq = x => x * x;
  let mode = "", rail = false, speed = 1, scale = 1, phase = "";
  let frame, tick, started = null, lastDraw, nextDraw, lastAudio, motion = 0, energy = 0, target = 0;

  // Older hosts and standalone DOM tests may supply only part of the canvas API.
  function context(canvas) {
    let ctx;
    try { ctx = canvas?.getContext?.("2d"); } catch { return null; }
    const methods = ["setTransform", "clearRect", "beginPath", "moveTo", "lineTo", "stroke",
      "arc", "fill", "fillRect", "createRadialGradient", "translate", "rotate", "scale"];
    return ctx && methods.every(key => typeof ctx[key] === "function") ? ctx : null;
  }
  const globe = context(orb), bars = context(wave), spinner = context(work);

  function prepare(ctx, canvas, w, h) {
    const pixel = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    const density = Math.min(3, Math.max(2, pixel * scale));
    const width = Math.round(w * density), height = Math.round(h * density);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ctx.setTransform(width / w, 0, 0, height / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.globalAlpha = 1;
    return { width, height, density };
  }

  function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (Math.imul(1664525, s) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  // Fallback Canvas-2D star silhouette for minimal headless DOM test stubs lacking ImageData.
  function drawStarFallback(ctx, size, angle, energyVal) {
    ctx.save?.();
    ctx.translate(size / 2, size / 2);
    const r = size * 0.34;
    const g = ctx.createRadialGradient(0, 0, r * 0.1, 0, 0, r * 1.35);
    if (g?.addColorStop) {
      g.addColorStop(0, light);
      g.addColorStop(0.65, sun);
      g.addColorStop(1, "transparent");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.35, 0, tau);
      ctx.fill();
    }
    ctx.rotate(angle);
    ctx.beginPath();
    for (let i = 0; i < 60; i++) {
      const q = (i / 60) * tau;
      const rad = r * (0.64 + 0.14 * Math.cos(5 * q) + 0.03 * energyVal);
      const px = Math.cos(q) * rad, py = Math.sin(q) * rad;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath?.();
    ctx.fillStyle = coal;
    ctx.fill();
    ctx.strokeStyle = light;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore?.();
  }

  // Exact pixel-shaded Floating Star-Blob renderer (glowing sun-gold orb + rounded 5-petal
  // dark-ember star with mineral grain and drifting interior golden stardust).
  function createStarShader(seed, starCount) {
    let cache = null;
    const face = new Float32Array(N);
    const rng = makeRng(seed);
    const stars = Array.from({ length: starCount }, (_, i) => [
      tau * rng(), 0.13 + 0.81 * Math.sqrt(rng()), 0.22 + 0.48 * rng(),
      tau * rng(), 1 + (i % 3), 0.30 + 1.25 * rng(),
    ]);

    function buildCache(ctx, w, h, cssSize) {
      const n = w * h;
      const image = ctx.createImageData(w, h);
      const data = image.data;
      const scaleNorm = 92.0 / cssSize; // Map logical pixels into Astra's 92-unit reference space.
      const dpi = w / cssSize;
      const X = new Float32Array(n), Y = new Float32Array(n), R = new Float32Array(n);
      const phi = new Int32Array(n), aura = new Float32Array(n);
      const grain = new Float32Array(n), silk = new Float32Array(n);
      const gRng = makeRng(seed + 17);
      for (let i = 0; i < n; i++) {
        const lx = ((i % w) + 0.5 - w / 2) / dpi;
        const ly = (Math.floor(i / w) + 0.5 - h / 2) / dpi;
        const x = X[i] = lx * scaleNorm;
        const y = Y[i] = ly * scaleNorm;
        const r = R[i] = Math.hypot(x, y);
        phi[i] = Math.round(((Math.atan2(y, x) / tau) + 1) * N) % N;
        const d = Math.max(0, r - 28.4);
        aura[i] = (0.65 * Math.exp(-d * 0.31) + 0.35 * Math.exp(-d * 0.10)) * clamp((45 - r) * 0.082);
        grain[i] = gRng() + gRng() - 1;
        const f = Math.sin(x * 0.76 + 1.8 * Math.cos(y * 0.48)) + Math.cos(y * 1.22 + 1.6 * Math.sin(x * 0.85));
        silk[i] = f * 0.33 + 0.22 * Math.cos(2.6 * x + 1.47 * y + 2 * f) + 0.15 * Math.sin(4 * y - 1.25 * x + f);
      }
      return { w, h, n, image, data, X, Y, R, phi, aura, grain, silk, dpi, scaleNorm };
    }

    function render(ctx, canvas, cssSize, { angle, dx, dy, breath, heat, rad, a, v, morphScale }) {
      const pixel = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
      const density = Math.min(2, Math.max(1.5, pixel * Math.min(1.25, scale)));
      const w = Math.max(32, Math.round(cssSize * density));
      const h = w;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if (typeof ctx.createImageData !== "function" || typeof ctx.putImageData !== "function") {
        ctx.setTransform(w / cssSize, 0, 0, h / cssSize, 0, 0);
        ctx.clearRect(0, 0, cssSize, cssSize);
        drawStarFallback(ctx, cssSize, angle, v);
        return;
      }
      if (!cache || cache.w !== w || cache.h !== h) {
        cache = buildCache(ctx, w, h, cssSize);
      }
      const { n, image, data, Y, R, phi, aura, grain, silk, dpi, scaleNorm } = cache;
      const flow = Math.cos(2 * a), flicker = Math.sin(3 * a);
      for (let j = 0; j < N; j++) {
        const q = (j * tau) / N, b = q - angle;
        let shape = 18.83 + 4.02 * Math.cos(5 * b) + 0.21 * Math.cos(10 * b) + 0.39 * Math.sin(3 * b + 0.5) + 0.22 * Math.sin(7 * b + 1);
        shape += morphScale * (
          0.86 * Math.sin(3 * b + 2 * a) + 0.54 * Math.sin(2 * b - 3 * a + 0.8)
          + (0.26 + 0.68 * v) * Math.cos(5 * b + a) + 0.31 * Math.sin(7 * b - 2 * a)
        );
        face[j] = shape * breath + dx * Math.cos(q) + dy * Math.sin(q);
      }
      for (let i = 0; i < n; i++) {
        const r = R[i], j = i * 4, edge = rad - r;
        if (edge < -0.58) {
          data[j] = 255;
          data[j + 1] = 122 + heat * 21;
          data[j + 2] = 28;
          data[j + 3] = aura[i] * (132 + 69 * heat);
          continue;
        }
        const noise = grain[i], f = silk[i];
        const texture = f + 0.24 * noise + 0.22 * flow * f + 0.13 * flicker * noise;
        const d = r - face[phi[i]] + 0.29 * texture + 0.1 * noise;
        const core = clamp(1 + d * 0.23), gold = clamp(0.53 + d * 0.98), lobe = r / 23;
        const mottle = (10 * texture + 10 * noise) * (0.23 + lobe);
        const lightVal = clamp(
          0.27 + heat * 0.15 + 0.88 / (1 + 0.24 * sq(edge)) + 0.90 / (1 + 0.20 * sq(d - 1.19))
          + 0.29 * texture + 0.085 * noise - 0.12 * (Y[i] / 28)
        );
        const red = 64 + 74 * lobe * lobe + 58 * core * core + mottle;
        const green = 34 + 18 * lobe + 38 * core * core + 0.58 * mottle;
        const warm = 21 - 15 * lobe + 6 * core + 0.25 * mottle;
        const fill = clamp(0.5 + edge * 0.9);
        data[j] = red + (255 - red) * gold;
        data[j + 1] = green + (152 + 103 * lightVal - green) * gold - (1 - fill) * (133 - heat * 21);
        data[j + 2] = warm + (31 + 111 * lightVal * lightVal + 12 * noise - warm) * gold - (1 - fill) * 106;
        data[j + 3] = 255 * fill + (1 - fill) * aura[i] * (132 + 69 * heat);
      }
      // Interior golden stardust flecks drifting gently with the star's rotation.
      const invScale = dpi / scaleNorm;
      for (let s = 0; s < stars.length; s++) {
        const [u, rr, sz, p, k, lum] = stars[s];
        const q = u + 0.06 * Math.sin(k * a + p) + (angle + 1.79);
        const idx = ((Math.round((q / tau) * N) % N) + N) % N;
        const dist = (rr + 0.024 * Math.cos(a * k + p)) * face[idx];
        const px = w / 2 + dist * Math.cos(q) * invScale - 0.5;
        const py = h / 2 + dist * Math.sin(q) * invScale - 0.5;
        const radPx = Math.max(0.55, sz * invScale), invR2 = 1 / (radPx * radPx), lim = 2.1 * radPx;
        const bri = lum * (0.61 + 0.36 * Math.cos(k * a + p) + 0.21 * v);
        const y0 = Math.max(0, Math.ceil(py - lim)), y1 = Math.min(h - 1, Math.floor(py + lim));
        const x0 = Math.max(0, Math.ceil(px - lim)), x1 = Math.min(w - 1, Math.floor(px + lim));
        for (let pyi = y0; pyi <= y1; pyi++) {
          for (let pxi = x0; pxi <= x1; pxi++) {
            const d2 = (sq(pxi - px) + sq(pyi - py)) * invR2;
            const off = (pyi * w + pxi) * 4;
            if (d2 > 4.6 || data[off + 3] < 230) continue;
            const b = bri * (1 / (1 + d2 * 2.8) - 0.07);
            if (b <= 0) continue;
            data[off] = Math.min(255, data[off] + b * 255);
            data[off + 1] = Math.min(255, data[off + 1] + b * 184);
            data[off + 2] = Math.min(255, data[off + 2] + b * 93);
          }
        }
      }
      ctx.putImageData(image, 0, 0);
    }

    return { render };
  }

  const listenStar = createStarShader(419, 96);
  const workStar = createStarShader(523, 56);

  // Locked-in Option 02: Floating Star-Blob (cozy organic float + voice-reactive golden halo).
  function companion(t) {
    if (!globe) return;
    const live = !reduced.matches;
    const a = live ? (t * tau) / 6.0 : 0;
    const v = live ? energy : 0.25;
    listenStar.render(globe, orb, 56, {
      angle: -1.79 + (live ? 0.075 * Math.sin(2 * a + 0.55) : 0),
      dx: live ? 1.08 * Math.sin(a + 0.1) : 0,
      dy: live ? -1.65 * Math.sin(2 * a + 0.38) : 0,
      breath: live ? 1 + 0.02 * Math.sin(3 * a) + 0.03 * v : 1,
      heat: 0.56 * v + (live ? 0.22 * (1 + Math.sin(3 * a)) : 0.2),
      rad: 28.5 + 0.43 * v,
      a,
      v,
      morphScale: live ? 1.0 : 0.0,
    });
  }

  function audio({ bands = [], peak = 0, is_speech }) {
    if (started === null) return;
    lastAudio = now();
    const gain = is_speech ? 1 : 0.22;
    target = 0;
    for (let i = 0; i < targets.length; i++) {
      const pos = (i / (targets.length - 1)) * (bands.length - 1);
      const lo = Math.floor(pos), f = pos - lo;
      const band = bands.length ? bands[lo] * (1 - f) + bands[Math.ceil(pos)] * f : peak;
      const value = Math.sqrt(Math.min(1, Math.max(0, band * 2.4 + peak * 1.2))) * gain;
      targets[i] = value;
      target = Math.max(target, value);
    }
  }

  function listening(ms, t) {
    if (ms - lastAudio > 200) { targets.fill(0); target = 0; }
    const smooth = (a, b) => (reduced.matches ? b : a + (b - a) * (b > a ? 0.36 : 0.14));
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
      const signalShape = Math.abs(0.68 * Math.sin(x * 16 + t * 2.1) + 0.32 * Math.sin(x * 36 - t * 3.4));
      const envelope = Math.sin(Math.PI * x) ** 0.55;
      const amp = 0.6 + (h / 2 - 2.0) * volume * envelope * (0.22 + 0.78 * signalShape);
      const px = rail ? 1 + i * 4 : 2 + i * 4;
      bars.globalAlpha = rail ? 1 : 0.24 + 0.52 * envelope;
      bars.strokeStyle = rail ? (i === 7 || i === 8 ? signal : ink) : (i % 6 ? ember : light);
      bars.beginPath();
      bars.moveTo(px, h / 2 - amp);
      bars.lineTo(px, h / 2 + amp);
      bars.stroke();
    }
  }

  // Working state: Precision Rail keeps its crisp 12-tick ink dial; Ambient Companion Orb uses
  // the Mini Floating Star with alive variable-tempo spin (fast -> slow -> fast bursts!).
  function working(t) {
    if (!spinner) return;
    if (rail) {
      prepare(spinner, work, 16, 16);
      spinner.translate(8, 8);
      const turns = t / 2.2;
      spinner.rotate((Math.floor(turns * 24) * tau) / 12);
      spinner.fillStyle = ink;
      for (let i = 0; i < 12; i++) {
        spinner.globalAlpha = (i + 1) / 12;
        spinner.fillRect(-0.72, -7.5, 1.44, 4);
        spinner.rotate(tau / 12);
      }
      return;
    }
    const live = !reduced.matches;
    const u = live ? 2.45 * t : 0;
    // Always-forward variable-tempo spin: surges smoothly from 0.49 rad/s glide up to 4.41 rad/s burst.
    const spinAngle = -1.79 + (live ? u + 0.80 * Math.sin(u) : 0);
    const surge = live ? 0.5 + 0.5 * Math.cos(u) : 0.35;
    const a = live ? (t * tau) / 4.2 : 0;
    workStar.render(spinner, work, 36, {
      angle: spinAngle,
      dx: live ? 0.55 * Math.sin(a * 1.1) : 0,
      dy: live ? -0.65 * Math.cos(a * 1.4) : 0,
      breath: live ? 1 + 0.045 * surge : 1,
      heat: 0.32 + 0.48 * surge,
      rad: 28.4 + 0.45 * surge,
      a,
      v: 0.25 + 0.55 * surge,
      morphScale: live ? 0.55 : 0.0,
    });
  }

  function draw(ms) {
    if (mode === "listen") {
      const tenths = Math.max(0, Math.floor((ms - started) / 100));
      const pad = n => String(n).padStart(2, "0");
      const time = pad(Math.floor(tenths / 600)) + ":" + pad(Math.floor(tenths / 10) % 60) + "." + (tenths % 10);
      if (elapsed && elapsed.textContent !== time) elapsed.textContent = time;
      listening(ms, reduced.matches ? 0 : motion);
    } else if (mode === "work") {
      working(reduced.matches ? 0 : motion);
    }
  }

  function animate() {
    if (!mode || doc?.hidden) return;
    const ms = now();
    if (reduced.matches || ms >= nextDraw - 0.8) {
      const rate = mode !== "work" ? 1 : phase === "Seeing" ? 1.25 : phase === "Acting" ? 1.55 : 1;
      motion += (Math.min(ms - lastDraw, 100) * speed * rate) / 1000;
      lastDraw = ms;
      nextDraw = ms - nextDraw > interval ? ms + interval : nextDraw + interval;
      draw(ms);
    }
    if (reduced.matches) {
      if (mode === "listen") tick = timers?.setTimeout?.(animate, 100);
    } else if (typeof requestAnimationFrame === "function") {
      frame = requestAnimationFrame(animate);
    }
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
