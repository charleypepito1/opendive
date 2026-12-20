// Native geometry is in logical pixels. CSS zoom keeps card layout and hit areas in sync.
function createHudPrefs(stage, timers, invoke) {
  let scale = 1, previous = null, position = null, flashTimer = null;
  const scaled = (value, min, max) => Math.max(min, Math.min(max, Math.round(value * scale)));

  async function setAnchor(request) {
    position = request;
    const result = await invoke("set_hud_anchor", request);
    if (position !== request) return;
    if (result?.dock === "top" || result?.dock === "bottom") stage.dataset.dock = result.dock;
    else position = null; // Retry on the next settings sync if the bridge was unavailable.
  }

  function apply(prefs) {
    if (!prefs) return;
    const { hud_anchor: anchor = "auto", hud_x: x = null, hud_y: y = null } = prefs;
    if (position?.anchor !== anchor || position.x !== x || position.y !== y) {
      void setAnchor({ anchor, x, y });
    }
    scale = prefs.hud_scale ?? 1;
    stage.style?.setProperty?.("--hud-scale", String(scale));
    stage.style?.setProperty?.("--od-anim-speed", String(prefs.animation_speed ?? 1));
    if (previous && Object.keys(prefs).some(key => prefs[key] !== previous[key])) {
      timers.clearTimeout(flashTimer);
      stage.dataset.prefFlash = "1";
      flashTimer = timers.setTimeout(() => { delete stage.dataset.prefFlash; }, 550);
    }
    previous = { ...prefs };
  }

  function size(width, height) {
    return { width: scaled(width, 140, 620), height: scaled(height, 24, 420) };
  }

  return { apply, size };
}
