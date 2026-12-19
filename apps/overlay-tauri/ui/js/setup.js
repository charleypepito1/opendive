// OpenDive Friendly PC Scanner, Whisper Voice Setup & 1-Click Installer UI.
(function initSetupWizard() {
  const $ = (id) => document.getElementById(id);
  const invoke = window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke;
  const listen = window.__TAURI__?.event?.listen;

  const ROUTER_OPTIONS = [
    { id: "local_ai", title: "Local AI First (Ollama / llama-server)", badge: "100% Free · Zero Quota", cls: "ok", desc: "Runs AI reasoning on your PC via Ollama, LM Studio, or llama-server — zero cloud bills and zero quota limits.", left: "Recommended · 100% Local", right: "Zero Quota" },
    { id: "tier0_only", title: "Local Shortcuts Only (No Cloud Brain)", badge: "100% Free · Zero Quota", cls: "ok", desc: "Instant local commands (open apps, scroll, switch tabs, volume, macros) and Whisper voice with zero keys or cloud calls.", left: "Zero keys · Zero cloud", right: "Instant Start" },
    { id: "codex", title: "ChatGPT Subscription (via Codex CLI)", badge: "Paid ChatGPT Quota (5-hr limit)", cls: "warn", desc: "Optional fallback using your Codex CLI login. Counts against your paid ChatGPT Plus/Pro 5-hour usage window — heavy screen tasks can burn quota quickly. Best used as a fallback after local commands.", left: "Optional cloud fallback", right: "Uses paid ChatGPT subscription quota" },
    { id: "byom_api", title: "Gemini / Claude / OpenAI / OpenRouter", badge: "Pay-as-you-go API Key", cls: "", desc: "Optional cloud fallback using your own API key (Gemini, Claude, OpenAI, or OpenRouter) for fast complex visual screen tasks.", left: "Optional cloud fallback", right: "Pay-as-you-go" },
    { id: "cloudflare", title: "Cloudflare Workers AI", badge: "Free Cloud Tier", cls: "ok", desc: "Optional fast cloud routing on Cloudflare Workers AI's free tier (10k requests/day with a free Cloudflare account key).", left: "Optional cloud fallback", right: "Free Cloud Tier" },
  ];
  const BYOM_LABELS = { gemini: "Gemini API Key (GEMINI_API_KEY)", anthropic: "Anthropic API Key (ANTHROPIC_API_KEY)", openai: "OpenAI API Key (OPENAI_API_KEY)", openrouter: "OpenRouter API Key (OPENROUTER_API_KEY)" };
  const BYOM_ENV_KEYS = { gemini: "GEMINI_API_KEY", anthropic: "ANTHROPIC_API_KEY", openai: "OPENAI_API_KEY", openrouter: "OPENROUTER_API_KEY" };

  let scan = null, selectedProfile = "free_hybrid", selectedVoiceEngine = "whisper_server";
  let selectedMoonshine = "small", includeMoonshine = false, selectedRouter = "local_ai";
  let selectedByomProvider = "gemini", customCacheDir = "", installing = false;

  const showError = (msg) => { $("error-message").textContent = msg; $("error-panel").hidden = false; };
  const clearError = () => { $("error-panel").hidden = true; $("error-message").textContent = ""; };
  const mk = (tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const formatMb = (b) => b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(2)} GiB` : b >= 1024 ** 2 ? `${(b / 1024 ** 2).toFixed(1)} MiB` : `${(b / 1024).toFixed(0)} KiB`;
  const selectedMicObj = () => (scan?.microphones || []).find((m) => m.name === $("mic-select").value) || null;
  const updateMicWarning = () => { const mic = selectedMicObj(); $("bt-note").hidden = !(mic && mic.is_bluetooth_hfp); };

  function updateRouterUi() {
    if ($("secrets-cloudflare")) $("secrets-cloudflare").hidden = selectedRouter !== "cloudflare";
    if ($("secrets-openrouter")) $("secrets-openrouter").hidden = true;
    if ($("secrets-byom")) $("secrets-byom").hidden = selectedRouter !== "byom_api";
    if ($("byom-provider")) $("byom-provider").value = selectedByomProvider;
    if ($("byom-key-label")) $("byom-key-label").textContent = BYOM_LABELS[selectedByomProvider] || "API Key";
    if ($("gemini-credits-note")) $("gemini-credits-note").hidden = selectedByomProvider !== "gemini";
    document.querySelectorAll(".router-card").forEach((el) => el.classList.toggle("selected", el.dataset.router === selectedRouter));
  }
  function updateFrontierUi() {
    const cap = Number($("frontier-cap").value || 0), on = cap > 0;
    $("frontier-key-wrap").hidden = !on;
    $("groq-box").hidden = !on;
    $("frontier-badge").textContent = on ? `Capped at $${cap}/mo` : "Off ($0)";
    $("frontier-badge").className = "badge " + (on ? "ok" : "");
  }

  function updateVoiceUi() {
    const badge = $("voice-status-badge"), text = $("voice-status-text"), optRow = $("moonshine-opt-row");
    const v = scan?.voice || null;
    if (selectedVoiceEngine === "moonshine") {
      if (badge) { badge.textContent = "English Only"; badge.className = "badge"; }
      if (text) text.textContent = "Lighter ~142 MB English-only download (lower accuracy than Whisper large-v3-turbo).";
      if (optRow) optRow.hidden = true;
      return;
    }
    if (optRow) optRow.hidden = false;
    if (v?.ready) {
      if (badge) { badge.textContent = "Already Installed"; badge.className = "badge ok"; }
      if (text) text.textContent = v.status_text || "Already installed — zero download";
    } else if (v?.binary_found) {
      if (badge) { badge.textContent = `${v.download_mb || 574} MB Model`; badge.className = "badge"; }
      if (text) text.textContent = v.status_text || "Found whisper-server on your PC — just downloads the 574 MB model";
    } else {
      if (badge) { badge.textContent = "1-Click Download"; badge.className = "badge"; }
      if (text) text.textContent = v?.status_text || "1-click download (~610 MB) for bilingual EN/FR accuracy";
    }
  }

  function renderBestForPc(data) {
    const best = data.best_for_pc, banner = $("rec-banner");
    if (!banner) return;
    if ($("best-headline")) $("best-headline").textContent = best?.headline || "Best setup for your PC";
    if ($("rec-rationale")) $("rec-rationale").textContent = best?.rationale || data.recommendation?.rationale || "";
    const readyWrap = $("already-ready-wrap"), readyList = $("already-ready-badges");
    if (readyWrap && readyList) {
      readyList.replaceChildren();
      const items = best?.already_ready || [];
      for (const item of items) readyList.appendChild(mk("span", "badge ok", item));
      readyWrap.hidden = items.length === 0;
    }
    const actionWrap = $("needs-action-wrap"), actionText = $("needs-action-text");
    if (actionWrap && actionText) {
      const actions = best?.needs_action || [];
      actionText.textContent = actions.length ? `1 click away: ${actions.join(" · ")}` : "Everything is already installed on your PC!";
      actionWrap.hidden = false;
    }
    banner.hidden = false;
  }

  function updateFooterButton() {
    if (!scan || installing) return;
    const p = scan.profiles.find((item) => item.id === selectedProfile);
    if (!p) return;
    const btn = $("btn-install");
    btn.disabled = false;
    btn.hidden = false;
    const dest = customCacheDir || scan.host.models_dir, v = scan.voice || {};
    const whisperMb = selectedVoiceEngine === "moonshine" ? 0 : Number(v.download_mb || 0);
    const wantsMoonshine = includeMoonshine || selectedVoiceEngine === "moonshine";
    if (Boolean(p.models_ready) && whisperMb === 0 && !wantsMoonshine) {
      btn.textContent = "All Ready — Launch OpenDive";
      $("footer-summary").textContent = `All models ready (${p.id} + Whisper) in ${dest} — zero download`;
      return;
    }
    btn.textContent = "Download Missing Models & Launch OpenDive";
    const parts = [
      whisperMb > 0 ? `Whisper ${whisperMb} MB` : null,
      p.missing_bytes > 0 ? `Core ${p.missing_human}` : null,
      wantsMoonshine ? "Moonshine captions" : null,
    ].filter(Boolean);
    $("footer-summary").textContent = `1-click download (${parts.join(" + ") || p.missing_human}) → ${dest}`;
  }

  function renderRouterCards() {
    const grid = $("router-grid");
    grid.replaceChildren();
    for (const opt of ROUTER_OPTIONS) {
      const card = mk("button", "router-card" + (opt.id === selectedRouter ? " selected" : ""));
      card.type = "button";
      card.dataset.router = opt.id;
      const top = mk("div", "profile-top");
      top.append(mk("span", "profile-title", opt.title), mk("span", "badge " + opt.cls, opt.badge));
      const meta = mk("div", "profile-meta");
      meta.append(mk("span", "", opt.left), mk("span", "", opt.right));
      card.append(top, mk("p", "muted", opt.desc), meta);
      card.onclick = () => { if (!installing) { selectedRouter = opt.id; updateRouterUi(); } };
      grid.appendChild(card);
    }
    updateRouterUi();
  }

  function renderProfiles() {
    const grid = $("profile-grid");
    grid.replaceChildren();
    if (!scan) return;
    for (const p of scan.profiles) {
      const card = mk("button", "profile-card" + (p.id === selectedProfile ? " selected" : ""));
      card.type = "button";
      const top = mk("div", "profile-top");
      top.appendChild(mk("span", "profile-title", p.title));
      if (p.recommended || p.models_ready) {
        top.appendChild(mk("span", "badge " + (p.recommended ? "ok" : ""), p.recommended ? "Recommended" : "Installed"));
      }
      const meta = mk("div", "profile-meta");
      meta.append(mk("span", "", p.models_ready ? `Core cached (${p.total_human})` : `Core download ${p.missing_human}`), mk("span", "", p.cost));
      card.append(top, mk("p", "muted", p.tagline), meta);
      card.onclick = () => {
        if (installing) return;
        selectedProfile = p.id;
        if (p.id === "local_8gb" || p.id === "local_16gb") { selectedRouter = "local_ai"; updateRouterUi(); }
        else if (p.id === "paid_hybrid") { selectedRouter = "byom_api"; updateRouterUi(); }
        renderProfiles();
        updateFooterButton();
      };
      grid.appendChild(card);
    }
  }

  function renderDrives() {
    const chips = $("drive-chips");
    chips.replaceChildren();
    const cur = (customCacheDir || scan.host.cache_root || "").toLowerCase();
    for (const d of scan.drives || []) {
      const btn = mk("button", "drive-chip" + (cur.startsWith(d.mount.toLowerCase()) || cur === d.suggested_path.toLowerCase() ? " active" : ""), `${d.label} (${d.free_gb} GB free)`);
      btn.type = "button";
      btn.onclick = () => { if (!installing) { customCacheDir = d.suggested_path; $("cache-dir-input").value = d.suggested_path; void runScan(d.suggested_path); } };
      chips.appendChild(btn);
    }
    $("cache-dir-input").value = customCacheDir || scan.host.cache_root || scan.host.models_dir;
  }

  function renderMicrophones() {
    const sel = $("mic-select");
    sel.replaceChildren();
    const autoOpt = mk("option", "", scan.recommended_mic ? `Auto (${scan.recommended_mic})` : "System Default Microphone");
    autoOpt.value = "";
    sel.appendChild(autoOpt);
    for (const mic of scan.microphones || []) {
      const tag = mic.is_bluetooth_hfp ? " (Bluetooth - call-quality mode)" : mic.is_recommended ? " (Recommended)" : "";
      const opt = mk("option", "", `${mic.name}${tag}`);
      opt.value = mic.name;
      sel.appendChild(opt);
    }
    if (scan.host.configured_mic) sel.value = scan.host.configured_mic;
    else if (scan.recommended_mic) sel.value = scan.recommended_mic;
    updateMicWarning();
  }

  function renderScan(data) {
    scan = data;
    const h = data.host, b = data.backends || {};
    $("hw-os").textContent = h.os_label;
    $("hw-cpu").textContent = `${h.cpu_cores} logical cores`;
    $("hw-ram").textContent = `${h.ram_total_gb} GB RAM`;
    $("hw-ram-avail").textContent = `${h.ram_available_gb} GB available`;
    $("hw-gpu").textContent = h.gpu?.name || "CPU";
    $("hw-vram").textContent = h.gpu?.vram_gb ? `${h.gpu.vram_gb} GB VRAM` : "CPU ONNX execution";
    $("hw-disk").textContent = `${h.disk_free_gb} GB free`;
    $("hw-cache").textContent = data.audio_models_ready ? "Voice & audio models ready here" : "1-click download ready";
    $("scan-status").textContent = data.needs_setup ? "1 Click Away" : "All Ready";
    $("scan-status").className = "badge " + (data.needs_setup ? "warn" : "ok");
    $("subtitle").textContent = data.needs_setup ? "Local-first Whisper voice + zero-quota commands ready for your PC." : "Your PC is all set. Update drive, mic, or models anytime.";

    renderBestForPc(data);

    selectedProfile = h.config_exists ? h.configured_profile : data.recommendation.profile;
    selectedMoonshine = data.recommendation.moonshine || "small";
    const cfgStt = h.configured_stt_engine || "";
    selectedVoiceEngine = ["whisper_server", "whisper_cpp", "moonshine"].includes(cfgStt) ? cfgStt : (data.voice?.recommended_engine || "whisper_server");
    includeMoonshine = cfgStt === "hybrid";
    if ($("voice-engine-select")) $("voice-engine-select").value = selectedVoiceEngine;
    if ($("chk-moonshine")) $("chk-moonshine").checked = includeMoonshine;

    const hasLocalRuntime = Boolean(b.ollama_running || b.lm_studio_running || b.local_llama_running || b.ollama_installed || b.local_llama_bin);
    if (b.gemini_configured) selectedByomProvider = "gemini";
    else if (b.anthropic_configured) selectedByomProvider = "anthropic";
    else if (b.openai_configured) selectedByomProvider = "openai";
    else if (b.openrouter_configured) selectedByomProvider = "openrouter";

    if (hasLocalRuntime || selectedProfile.startsWith("local_")) selectedRouter = "local_ai";
    else if (b.gemini_configured || b.anthropic_configured || b.openai_configured || b.openrouter_configured) selectedRouter = "byom_api";
    else if (b.cloudflare_configured) selectedRouter = "cloudflare";
    else selectedRouter = "tier0_only";

    const rr = data.router_readiness;
    if (rr && $("router-status-badge")) {
      const localUp = Boolean(b.ollama_running || b.lm_studio_running || b.local_llama_running);
      const ok = localUp || Boolean(rr.ready);
      $("router-status-badge").textContent = localUp ? "Local AI Ready" : ok ? "Ready" : "Local Commands Ready";
      $("router-status-badge").className = "badge " + (ok ? "ok" : "");
      $("router-readiness-title").textContent = rr.title + ": ";
      $("router-readiness-detail").textContent = [rr.detail, rr.action_hint].filter(Boolean).join(" ");
      $("router-readiness-banner").className = "note-banner " + (ok ? "" : "warn");
      $("router-readiness-banner").hidden = false;
    }

    const cap = Number(h.configured_frontier_cap_usd || 0);
    $("frontier-cap").value = [0, 2, 5, 10].includes(cap) ? String(cap) : "0";
    updateFrontierUi();

    const ocuChk = $("chk-ocu"), ocuBadge = $("ocu-badge");
    if (b.ocu_installed) { ocuChk.checked = false; ocuChk.disabled = true; ocuBadge.textContent = "Installed"; ocuBadge.className = "badge ok"; }
    else if (b.npm_available) { ocuChk.disabled = false; ocuBadge.textContent = "Optional"; ocuBadge.className = "badge"; }
    else { ocuChk.checked = false; ocuChk.disabled = true; ocuBadge.textContent = "Needs Node/npm"; ocuBadge.className = "badge"; }
    const vr = data.visual_redactor || {};
    if ($("chk-redactor")) {
      $("chk-redactor").checked = Boolean(vr.enabled);
      if ($("chk-relax-blindfold")) $("chk-relax-blindfold").checked = Boolean(vr.relax_blindfold);
      if ($("redactor-dir-input") && vr.model_dir) $("redactor-dir-input").value = vr.model_dir;
      syncRedactorUi(Boolean(vr.ready));
    }

    updateVoiceUi();
    renderProfiles();
    renderDrives();
    renderMicrophones();
    renderRouterCards();
    updateFooterButton();
  }

  async function runScan(overrideDir = null) {
    clearError();
    $("btn-rescan").disabled = true;
    $("btn-install").disabled = true;
    $("scan-status").textContent = "Scanning…";
    try {
      if (typeof invoke !== "function") throw new Error("Tauri IPC unavailable (open inside the OpenDive desktop app).");
      renderScan(await invoke("scan_pc_setup", { cacheDir: overrideDir !== null ? overrideDir : customCacheDir || null }));
    } catch (err) {
      showError(String(err));
      $("scan-status").textContent = "Scan Failed";
      $("scan-status").className = "badge warn";
    } finally {
      $("btn-rescan").disabled = false;
    }
  }

  async function testMic() {
    clearError();
    const btn = $("btn-test-mic");
    btn.disabled = true;
    $("mic-test-box").hidden = false;
    $("mic-test-status").textContent = "Recording 3 seconds — speak normally or clap twice…";
    $("mic-test-db").textContent = "";
    $("mic-test-verdict").textContent = "Right after recording, OpenDive will play your clip back so you can hear yourself.";
    $("mic-meter-fill").style.width = "15%";
    $("mic-meter-fill").className = "meter-fill";
    try {
      const res = await invoke("test_microphone", { inputDevice: $("mic-select").value || null });
      if (!res?.ok) {
        $("mic-test-status").textContent = "Microphone test failed";
        $("mic-test-verdict").textContent = res?.error || "Could not open microphone.";
        $("mic-meter-fill").style.width = "100%";
        $("mic-meter-fill").className = "meter-fill bad";
      } else {
        $("mic-test-status").textContent = `Tested: ${res.device}`;
        $("mic-test-db").textContent = `Peak ${res.peak_db} dB · RMS ${res.rms_db} dB`;
        $("mic-test-verdict").textContent = res.verdict;
        $("mic-meter-fill").style.width = `${Math.max(4, res.level_pct)}%`;
        $("mic-meter-fill").className = "meter-fill " + (res.quality === "good" ? "good" : res.quality === "silent" ? "bad" : "warn");
      }
    } catch (err) {
      showError(String(err));
    } finally {
      btn.disabled = false;
    }
  }

  function handleSetupEvent(evt) {
    if (!evt || typeof evt !== "object") return;
    if (evt.type === "stage") {
      $("progress-panel").hidden = false;
      $("progress-title").textContent = evt.message || "Working…";
    } else if (evt.type === "progress") {
      $("progress-panel").hidden = false;
      const pct = evt.overall_total > 0 ? Math.min(100, Math.round((evt.overall_done / evt.overall_total) * 100)) : 0;
      $("progress-pct").textContent = `${pct}%`;
      $("progress-fill").style.width = `${pct}%`;
      $("progress-detail").textContent = `[${evt.index}/${evt.total}] ${evt.relpath} · ${evt.status} (${formatMb(evt.overall_done)} / ${formatMb(evt.overall_total)})`;
    } else if (evt.type === "done") {
      installing = false;
      $("progress-pct").textContent = "100%"; $("progress-fill").style.width = "100%";
      $("progress-title").textContent = "Setup Complete";
      $("progress-detail").textContent = `Saved ${evt.config_path} · Models verified in ${evt.models_dir}`;
      $("btn-install").hidden = true; $("btn-launch").hidden = false; $("btn-launch").disabled = false; $("btn-rescan").disabled = false;
      $("footer-summary").textContent = "All models ready. Click Start OpenDive to launch.";
    } else if (evt.type === "error") {
      installing = false; $("btn-install").disabled = false; $("btn-rescan").disabled = false;
      showError(evt.message || "Installation failed.");
    }
  }

  async function startInstall() {
    clearError();
    installing = true;
    $("btn-install").disabled = true;
    $("btn-rescan").disabled = true;
    $("btn-launch").hidden = true;
    $("progress-panel").hidden = false;
    $("progress-pct").textContent = "0%";
    $("progress-fill").style.width = "0%";
    $("progress-title").textContent = "Starting installation…";
    $("progress-detail").textContent = "Checking existing Whisper & model cache…";

    const secrets = {};
    const addSecret = (id, key) => { const v = ($(id)?.value || "").trim(); if (v) secrets[key] = v; };
    addSecret("cf-account", "CLOUDFLARE_ACCOUNT_ID");
    addSecret("cf-token", "CLOUDFLARE_API_TOKEN");
    const byomKey = ($("byom-key")?.value || "").trim();
    if (byomKey && selectedRouter === "byom_api" && BYOM_ENV_KEYS[selectedByomProvider]) {
      secrets[BYOM_ENV_KEYS[selectedByomProvider]] = byomKey;
    }
    const frKey = ($("frontier-key")?.value || "").trim();
    if (frKey) secrets[frKey.startsWith("sk-or-") ? "OPENROUTER_API_KEY" : "GEMINI_PAID_API_KEY"] = frKey;
    addSecret("groq-key", "GROQ_API_KEY");

    const b = scan?.backends || {};
    const resolvedProvider = selectedRouter === "local_ai"
      ? (b.ollama_running ? "ollama" : b.lm_studio_running ? "lm_studio" : "local_llama")
      : (selectedRouter === "byom_api" ? selectedByomProvider : selectedRouter === "codex" ? "tier0_only" : selectedRouter);

    const micObj = selectedMicObj();
    try {
      await invoke("start_setup_install", {
        request: {
          profile: selectedProfile,
          moonshine: selectedMoonshine,
          voice_engine: selectedVoiceEngine,
          include_moonshine: selectedVoiceEngine === "moonshine" ? true : includeMoonshine,
          input_device: $("mic-select").value || null,
          allow_bluetooth_hfp: Boolean(micObj && micObj.is_bluetooth_hfp),
          provider_mode: resolvedProvider,
          frontier_cap_usd: Number($("frontier-cap").value || 0),
          cache_dir: $("cache-dir-input").value.trim() || customCacheDir || null,
          install_ocu: Boolean($("chk-ocu").checked),
          visual_redactor_enabled: Boolean($("chk-redactor")?.checked),
          relax_blindfold: Boolean($("chk-redactor")?.checked && $("chk-relax-blindfold")?.checked),
          visual_redactor_dir: ($("redactor-dir-input")?.value || "").trim() || null,
          secrets,
        },
      });
    } catch (err) {
      installing = false;
      $("btn-install").disabled = false;
      $("btn-rescan").disabled = false;
      showError(String(err));
    }
  }

  async function launchOpenDive() {
    clearError();
    $("btn-launch").disabled = true;
    $("btn-launch").textContent = "Starting OpenDive…";
    try {
      await invoke("finish_setup_and_launch");
    } catch (err) {
      $("btn-launch").disabled = false;
      $("btn-launch").textContent = "Retry Launch";
      $("scan-status").textContent = "Launch Failed";
      $("scan-status").className = "badge warn";
      $("footer-summary").textContent = "Daemon failed to start — review the error above and retry.";
      showError(String(err));
    }
  }

  async function copyBridgeToken() {
    const btn = $("btn-copy-bridge-token"), status = $("bridge-token-status"), badge = $("bridge-pair-badge");
    if (!btn) return;
    btn.disabled = true;
    try {
      if (typeof invoke !== "function") throw new Error("Open Setup inside the OpenDive desktop app to read the pairing token.");
      const res = await invoke("get_browser_pairing_token");
      const token = (typeof res === "string" ? res : res?.token || "").trim();
      if (!token) throw new Error("Pairing token not created yet — start OpenDive once, then click Copy Pairing Token.");
      if (navigator?.clipboard?.writeText) await navigator.clipboard.writeText(token);
      btn.textContent = "Copied!";
      if (badge) { badge.textContent = "Token Copied"; badge.className = "badge ok"; }
      if (status) status.textContent = "Copied! Click the Chrome extension icon → Save & Pair.";
      setTimeout(() => { btn.textContent = "Copy Pairing Token"; }, 1800);
    } catch (err) {
      if (badge) { badge.textContent = "Not Ready"; badge.className = "badge warn"; }
      if (status) status.textContent = err?.message ? String(err.message) : "Start OpenDive once to generate your pairing token, then retry.";
    } finally {
      btn.disabled = false;
    }
  }

  function syncRedactorUi(ready = Boolean(scan?.visual_redactor?.ready)) {
    const on = Boolean($("chk-redactor")?.checked), opts = $("redactor-options"), badge = $("redactor-badge");
    if (opts) opts.hidden = !on;
    if (badge) { badge.textContent = !on ? "Off" : (ready ? "Weights Ready" : "Drop Weights"); badge.className = "badge " + (!on ? "" : (ready ? "ok" : "warn")); }
  }
  $("chk-redactor")?.addEventListener("change", () => syncRedactorUi());
  $("voice-engine-select")?.addEventListener("change", () => { if (!installing) { selectedVoiceEngine = $("voice-engine-select").value; updateVoiceUi(); updateFooterButton(); } });
  $("chk-moonshine")?.addEventListener("change", () => { if (!installing) { includeMoonshine = Boolean($("chk-moonshine").checked); updateVoiceUi(); updateFooterButton(); } });
  $("byom-provider")?.addEventListener("change", () => { if (!installing) { selectedByomProvider = $("byom-provider").value; updateRouterUi(); } });
  $("mic-select").addEventListener("change", updateMicWarning);
  $("frontier-cap").addEventListener("change", updateFrontierUi);
  $("btn-apply-dir").addEventListener("click", () => { const v = $("cache-dir-input").value.trim(); if (v) { customCacheDir = v; void runScan(v); } });
  $("btn-test-mic").addEventListener("click", () => void testMic());
  $("btn-rescan").addEventListener("click", () => void runScan());
  $("btn-install").addEventListener("click", () => void startInstall());
  $("btn-launch").addEventListener("click", () => void launchOpenDive());
  $("btn-copy-bridge-token")?.addEventListener("click", () => void copyBridgeToken());
  if (typeof listen === "function") listen("setup-event", ({ payload }) => handleSetupEvent(payload));
  void runScan();
})();
