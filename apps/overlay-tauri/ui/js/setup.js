// OpenDive Setup & Doctor UI - A + C Combo (Recommendation Sheet + Workbench).
(function initSetupWizard() {
  const $ = (id) => document.getElementById(id);
  const invoke = window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke;
  const listen = window.__TAURI__?.event?.listen;

  const ROUTER_OPTIONS = [
    { id: "local_ai", title: "Local AI First (Ollama / llama-server)", badge: "100% Free · Zero Quota", cls: "ok", desc: "Runs AI reasoning on your PC via Ollama, LM Studio, or llama-server - zero cloud bills and zero quota limits.", left: "Recommended · 100% Local", right: "Zero Quota" },
    { id: "tier0_only", title: "Local Shortcuts Only (No Cloud Brain)", badge: "100% Free · Zero Quota", cls: "ok", desc: "Instant local commands (open apps, scroll, switch tabs, volume, macros) and Whisper voice with zero keys or cloud calls.", left: "Zero keys · Zero cloud", right: "Instant Start" },
    { id: "codex", title: "ChatGPT Subscription (via Codex CLI)", badge: "Paid ChatGPT Quota (5-hr limit)", cls: "warn", desc: "Optional fallback using your Codex CLI login. Counts against your paid ChatGPT Plus/Pro 5-hour usage window - heavy screen tasks can burn quota quickly. Best used as a fallback after local commands.", left: "Optional cloud fallback", right: "Uses paid ChatGPT subscription quota" },
    { id: "byom_api", title: "Gemini / Claude / OpenAI / OpenRouter", badge: "Pay-as-you-go API Key", cls: "", desc: "Optional cloud fallback using your own API key (Gemini, Claude, OpenAI, or OpenRouter) for fast complex visual screen tasks.", left: "Optional cloud fallback", right: "Pay-as-you-go" },
    { id: "cloudflare", title: "Cloudflare Workers AI", badge: "Free Cloud Tier", cls: "ok", desc: "Optional fast cloud routing on Cloudflare Workers AI's free tier (10k requests/day with a free Cloudflare account key).", left: "Optional cloud fallback", right: "Free Cloud Tier" },
  ];
  const VISION_OPTIONS = [
    { id: "gemini:gemini-helium", label: "Gemini Helium", badge: "Recommended · Best Value", cls: "ok", desc: "Fastest (~1 s) & cheapest. Simple clicks stay 100% local ($0); complex screens use your Google AI Pro/Ultra monthly credits." },
    { id: "claude:sonnet", label: "Claude Sonnet (Claude Plan)", badge: "Claude Sub · Everyday", cls: "ok", desc: "Uses your existing Claude Pro/Max plan via Claude Code CLI. Pair with Claude Opus as Deep Thinker below." },
    { id: "codex:gpt-6.3-astra", label: "Codex · GPT-6.3 Astra", badge: "ChatGPT Sub · Top Accuracy", cls: "ok", desc: "Uses your ChatGPT Plus/Pro 5-hr quota via Codex CLI or ChatGPT Desktop (no separate API bill)." },
    { id: "openrouter:google/gemini-2.5-flash", label: "OpenRouter / Cloud API", badge: "Multi-Provider Key", cls: "", desc: "Use OpenRouter, Anthropic, OpenAI, Groq, or DeepSeek with any model ID below." },
    { id: "", label: "Local Vision First (Auto)", badge: "16 GB+ RAM Only", cls: "warn", desc: "Only good on 16 GB+ RAM / 8 GB+ VRAM GPUs. Too slow on 8 GB Macs or 6 GB GPUs - pick Gemini Helium instead." },
  ];
  const BYOM_LABELS = { gemini: "Gemini API Key (GEMINI_API_KEY)", openrouter: "OpenRouter API Key (OPENROUTER_API_KEY)", anthropic: "Anthropic API Key (ANTHROPIC_API_KEY)", openai: "OpenAI API Key (OPENAI_API_KEY)", groq: "Groq API Key (GROQ_API_KEY)", deepseek: "DeepSeek API Key (DEEPSEEK_API_KEY)" };
  const BYOM_ENV_KEYS = { gemini: "GEMINI_API_KEY", openrouter: "OPENROUTER_API_KEY", anthropic: "ANTHROPIC_API_KEY", openai: "OPENAI_API_KEY", groq: "GROQ_API_KEY", deepseek: "DEEPSEEK_API_KEY" };
  const WB_TABS = ["overview", "voice", "brain", "writing", "browser", "doctor", "storage"];

  let scan = null, selectedProfile = "free_hybrid", selectedVoiceEngine = "whisper_server";
  let selectedMoonshine = "small", includeMoonshine = false, selectedRouter = "local_ai";
  let selectedByomProvider = "gemini", selectedVisionModel = "", customCacheDir = "", installing = false;
  let activeMode = "summary", activeTab = "overview", userPinnedMode = false;

  const mk = (tag, cls, text) => { const el = document.createElement(tag); if (cls) el.className = cls; if (text !== undefined) el.textContent = text; return el; };
  const txt = (id, v) => { if ($(id)) $(id).textContent = v; };
  const hide = (id, v) => { if ($(id)) $(id).hidden = v; };
  const cls = (id, v) => { if ($(id)) $(id).className = v; };
  const on = (id, ev, fn) => $(id)?.addEventListener(ev, fn);
  const showError = (msg) => { txt("error-message", msg); hide("error-panel", false); };
  const clearError = () => { hide("error-panel", true); txt("error-message", ""); };
  const formatMb = (b) => b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(2)} GiB` : b >= 1024 ** 2 ? `${(b / 1024 ** 2).toFixed(1)} MiB` : `${(b / 1024).toFixed(0)} KiB`;
  const selectedMicObj = () => (scan?.microphones || []).find((m) => m.name === $("mic-select").value) || null;
  const updateMicWarning = () => { const mic = selectedMicObj(); hide("bt-note", !(mic && mic.is_bluetooth_hfp)); };
  const visionLabel = () => VISION_OPTIONS.find((o) => o.id === selectedVisionModel)?.label || selectedVisionModel || "Auto / Local First";

  function setTab(tab) {
    const mapped = tab === "advanced" ? "storage" : tab;
    activeTab = WB_TABS.includes(mapped) ? mapped : "overview";
    for (const t of WB_TABS) hide(`tab-${t}`, t !== activeTab);
    document.querySelectorAll(".wb-nav").forEach((el) => el.classList.toggle("active", el.dataset?.tab === activeTab));
  }
  function setMode(mode, tab = null) {
    activeMode = mode === "workbench" ? "workbench" : "summary";
    hide("view-summary", activeMode !== "summary"); hide("view-workbench", activeMode !== "workbench");
    txt("mode-tag", activeMode === "workbench" ? "SETTINGS & DOCTOR" : "SETUP");
    txt("btn-mode-toggle", activeMode === "workbench" ? "Summary" : "Workbench");
    if (tab) setTab(tab);
  }

  function syncSummaryReceipt() {
    const v = scan?.voice || {};
    const vTitle = selectedVoiceEngine === "moonshine" ? "Moonshine (English-only)"
      : selectedVoiceEngine === "whisper_cpp" ? "Whisper large-v3-turbo CLI" : "Whisper large-v3-turbo (EN/FR)";
    const vSub = v.ready ? "Ready · 0 MB download" : v.download_mb ? `${v.download_mb} MB download` : "Ready to configure";
    txt("rec-voice-val", vTitle); txt("rec-voice-sub", vSub); txt("ov-voice", `${vTitle} · ${v.ready ? "Ready" : "1-click"}`);
    const routerObj = ROUTER_OPTIONS.find((r) => r.id === selectedRouter);
    const brainVal = selectedVisionModel ? visionLabel() : (routerObj?.title || "Local AI First");
    txt("rec-brain-val", brainVal);
    txt("rec-brain-sub", selectedVisionModel === "gemini:gemini-helium" ? "Uses Google AI Pro $10/mo API credits" : "Everyday commands stay 100% local");
    txt("ov-brain", visionLabel());
    const micName = $("mic-select")?.value || scan?.recommended_mic || "System Default Microphone";
    txt("rec-mic-val", micName); txt("ov-mic", micName);
    const drivePath = customCacheDir || scan?.host?.cache_root || scan?.host?.models_dir || "~/.cache/opendive";
    const freeGb = scan?.host?.disk_free_gb !== undefined ? `${scan.host.disk_free_gb} GB free` : "";
    txt("rec-drive-val", drivePath); txt("rec-drive-sub", freeGb);
    txt("ov-drive", freeGb ? `${drivePath} (${freeGb})` : drivePath); txt("storage-free-badge", freeGb || "-");
  }

  function updateRouterUi() {
    hide("secrets-cloudflare", selectedRouter !== "cloudflare");
    hide("secrets-byom", selectedRouter !== "byom_api" && selectedVisionModel !== "gemini:gemini-helium");
    if ($("byom-provider")) $("byom-provider").value = selectedByomProvider;
    txt("byom-key-label", BYOM_LABELS[selectedByomProvider] || "API Key");
    if ($("gemini-credits-note")) $("gemini-credits-note").hidden = selectedByomProvider !== "gemini";
    document.querySelectorAll(".router-card").forEach((el) => el.classList.toggle("selected", el.dataset.router === selectedRouter));
    syncSummaryReceipt();
  }

  function renderVisionCards() {
    const grid = $("vision-grid"); if (!grid) return;
    const ramGb = Number(scan?.host?.ram_total_gb || 0), vramGb = Number(scan?.host?.gpu?.vram_gb || 0), localWeak = ramGb > 0 && ramGb < 12 && vramGb < 8;
    grid.replaceChildren(...VISION_OPTIONS.map((opt) => {
      const card = mk("button", "vision-card" + (opt.id === selectedVisionModel ? " selected" : "") + (opt.id === "" && localWeak ? " is-discouraged" : "")), top = mk("div", "profile-top");
      card.type = "button"; card.dataset.vision = opt.id;
      top.append(mk("span", "profile-title", opt.label), mk("span", "badge " + opt.cls, opt.id === "" && localWeak ? `Too slow on ${ramGb} GB RAM` : opt.badge));
      card.append(top, mk("p", "muted", opt.desc));
      card.onclick = () => {
        if (installing) return;
        selectedVisionModel = opt.id;
        if (opt.id === "gemini:gemini-helium") { selectedByomProvider = "gemini"; selectedRouter = "byom_api"; } else if (opt.id.startsWith("openrouter:")) { selectedByomProvider = "openrouter"; selectedRouter = "byom_api"; } else if (opt.id.startsWith("codex:") || opt.id.startsWith("claude:")) selectedRouter = "codex";
        updateRouterUi(); renderVisionCards(); syncSummaryReceipt();
      };
      return card;
    }));
    txt("vision-choice-badge", visionLabel());
  }
  function updateFrontierUi() {
    const cap = Number($("frontier-cap").value || 0), onCap = cap > 0;
    hide("frontier-key-wrap", !onCap); hide("groq-box", !onCap);
    txt("frontier-badge", onCap ? `Capped at $${cap}/mo` : "Off ($0)"); cls("frontier-badge", "badge " + (onCap ? "ok" : ""));
  }
  function updateVoiceUi() {
    const v = scan?.voice || null;
    if (selectedVoiceEngine === "moonshine") {
      txt("voice-status-badge", "English Only"); cls("voice-status-badge", "badge");
      txt("voice-status-text", "Lighter ~142 MB English-only download (lower accuracy than Whisper large-v3-turbo).");
      hide("moonshine-opt-row", true); syncSummaryReceipt(); return;
    }
    hide("moonshine-opt-row", false);
    const badgeTxt = v?.ready ? "Already Installed" : v?.binary_found ? `${v.download_mb || 574} MB Model` : "1-Click Download";
    const statusTxt = v?.ready ? (v.status_text || "Already installed - zero download") : v?.binary_found ? (v.status_text || "Found whisper-server on your PC - just downloads the 574 MB model") : (v?.status_text || "1-click download (~610 MB) for bilingual EN/FR accuracy");
    txt("voice-status-badge", badgeTxt); cls("voice-status-badge", "badge" + (v?.ready ? " ok" : "")); txt("voice-status-text", statusTxt);
    syncSummaryReceipt();
  }

  function renderBestForPc(data) {
    const best = data.best_for_pc;
    if (!$("rec-banner")) return;
    txt("best-headline", best?.headline || "Best setup for your PC");
    const rationale = best?.rationale || data.recommendation?.rationale || "";
    txt("rec-rationale", rationale); txt("ov-rationale", rationale);
    const readyList = $("already-ready-badges");
    if (readyList) {
      readyList.replaceChildren();
      const items = best?.already_ready || [];
      for (const item of items) readyList.appendChild(mk("span", "badge ok", item));
      hide("already-ready-wrap", items.length === 0);
    }
    const actions = best?.needs_action || [];
    txt("needs-action-text", actions.length ? `1 click away: ${actions.join(" · ")}` : "Everything is already installed on your PC!");
    hide("needs-action-wrap", false); hide("rec-banner", false);
  }

  const fmtCheck = (name) => String(name || "Check").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).replace(/\bStt\b/g, "STT").replace(/\bApi\b/g, "API").replace(/\bMcp\b/g, "MCP").replace(/\bVad\b/g, "VAD");

  function renderDoctor(checks) {
    const list = Array.isArray(checks) ? checks : [];
    const issues = list.filter((c) => c && c.status !== "ok" && c.status !== "skip");
    const verified = list.filter((c) => c && (c.status === "ok" || c.status === "skip"));
    const failCount = issues.filter((c) => c.status === "fail").length;
    for (const [id, base] of [["doctor-pill-count", "pill-count mono"], ["rail-doctor-count", "rail-count mono"]]) {
      if (!$(id)) continue;
      hide(id, issues.length === 0); txt(id, String(issues.length)); cls(id, base + (failCount ? " bad" : ""));
    }
    txt("doctor-eyebrow", issues.length ? `${issues.length} ${issues.length === 1 ? "ITEM NEEDS" : "ITEMS NEED"} ATTENTION` : "ALL CHECKS VERIFIED");
    cls("doctor-eyebrow", "rec-tag " + (failCount ? "status-bad" : issues.length ? "status-warn" : "status-ok"));
    if ($("doctor-issues")) {
      $("doctor-issues").replaceChildren(...issues.map((c) => {
        const card = mk("div", "doc-issue" + (c.status === "fail" ? " fail" : "")), left = mk("div", "");
        left.append(mk("strong", "", fmtCheck(c.name)), mk("p", "", c.summary || ""));
        if (c.remediation) left.append(mk("span", "doc-fix", `Fix: ${c.remediation}`));
        card.append(left);
        const tab = /mic|audio|whisper|voice/i.test(c.name || "") ? "voice" : /model|disk|storage/i.test(c.name || "") ? "storage" : /brain|vision|router|api|key/i.test(c.name || "") ? "brain" : null;
        if (tab) { const btn = mk("button", "btn-secondary", "Fix"); btn.type = "button"; btn.onclick = () => { userPinnedMode = true; setMode("workbench", tab); }; card.append(btn); }
        return card;
      }));
    }
    if ($("doctor-verified")) {
      $("doctor-verified").replaceChildren(...verified.map((c) => {
        const row = mk("div", "c-item"), left = mk("div", "");
        left.append(mk("span", "", fmtCheck(c.name))); if (c.summary) left.append(mk("span", "c-item-sub", c.summary));
        row.append(left, mk("span", "mono status-ok", c.status === "skip" ? "SKIP" : "VERIFIED"));
        return row;
      }));
    }
  }

  function updateFooterButton() {
    if (!scan || installing) return;
    const p = scan.profiles.find((item) => item.id === selectedProfile);
    if (!p) return;
    const btn = $("btn-install"); btn.disabled = false; btn.removeAttribute?.("disabled"); btn.hidden = false;
    const dest = customCacheDir || scan.host.models_dir, v = scan.voice || {};
    const whisperMb = selectedVoiceEngine === "moonshine" ? 0 : Number(v.download_mb || 0);
    const wantsMoonshine = includeMoonshine || selectedVoiceEngine === "moonshine";
    if (Boolean(p.models_ready) && whisperMb === 0 && !wantsMoonshine) {
      btn.textContent = "All Ready - Launch OpenDive";
      txt("footer-summary", `All models ready (${p.id} + Whisper) in ${dest} - zero download`);
      return;
    }
    btn.textContent = "Download Missing Models & Launch OpenDive";
    const parts = [whisperMb > 0 ? `Whisper ${whisperMb} MB` : null, p.missing_bytes > 0 ? `Core ${p.missing_human}` : null, wantsMoonshine ? "Moonshine captions" : null].filter(Boolean);
    txt("footer-summary", `1-click download (${parts.join(" + ") || p.missing_human}) → ${dest}`);
  }

  function renderRouterCards() {
    const grid = $("router-grid"); grid.replaceChildren();
    for (const opt of ROUTER_OPTIONS) {
      const card = mk("button", "router-card" + (opt.id === selectedRouter ? " selected" : ""));
      card.type = "button"; card.dataset.router = opt.id;
      const top = mk("div", "profile-top"), meta = mk("div", "profile-meta");
      top.append(mk("span", "profile-title", opt.title), mk("span", "badge " + opt.cls, opt.badge));
      meta.append(mk("span", "", opt.left), mk("span", "", opt.right));
      card.append(top, mk("p", "muted", opt.desc), meta);
      card.onclick = () => { if (!installing) { selectedRouter = opt.id; updateRouterUi(); } };
      grid.appendChild(card);
    }
    updateRouterUi();
  }

  function renderProfiles() {
    const grid = $("profile-grid"); grid.replaceChildren();
    if (!scan) return;
    for (const p of scan.profiles) {
      const card = mk("button", "profile-card" + (p.id === selectedProfile ? " selected" : ""));
      card.type = "button";
      const top = mk("div", "profile-top"), meta = mk("div", "profile-meta");
      top.appendChild(mk("span", "profile-title", p.title));
      if (p.recommended) top.appendChild(mk("span", "badge ok", "Recommended"));
      if (p.models_ready) top.appendChild(mk("span", "badge ok is-installed", "Installed ✓"));
      meta.append(mk("span", "", p.models_ready ? `Core cached (${p.total_human})` : `Core download ${p.missing_human}`), mk("span", "", p.cost));
      card.append(top, mk("p", "muted", p.tagline), meta);
      card.onclick = () => {
        if (installing) return;
        selectedProfile = p.id;
        if (p.id === "local_8gb" || p.id === "local_16gb") { selectedRouter = "local_ai"; selectedVisionModel = ""; updateRouterUi(); renderVisionCards(); }
        else if (p.id === "paid_hybrid") { selectedRouter = "byom_api"; updateRouterUi(); }
        renderProfiles(); updateFooterButton();
      };
      grid.appendChild(card);
    }
  }

  function renderDrives() {
    const chips = $("drive-chips"); chips.replaceChildren();
    const cur = (customCacheDir || scan.host.cache_root || "").toLowerCase();
    for (const d of scan.drives || []) {
      const btn = mk("button", "drive-chip" + (cur.startsWith(d.mount.toLowerCase()) || cur === d.suggested_path.toLowerCase() ? " active" : ""), `${d.label} (${d.free_gb} GB free)`);
      btn.type = "button"; btn.onclick = () => { if (!installing) { customCacheDir = d.suggested_path; $("cache-dir-input").value = d.suggested_path; void runScan(d.suggested_path); } };
      chips.appendChild(btn);
    }
    $("cache-dir-input").value = customCacheDir || scan.host.cache_root || scan.host.models_dir;
  }

  function renderMicrophones() {
    const sel = $("mic-select"); sel.replaceChildren();
    const autoOpt = mk("option", "", scan.recommended_mic ? `Auto (${scan.recommended_mic})` : "System Default Microphone");
    autoOpt.value = ""; sel.appendChild(autoOpt);
    for (const mic of scan.microphones || []) {
      const tag = mic.is_bluetooth_hfp ? " (Bluetooth - call-quality mode)" : mic.is_recommended ? " (Recommended)" : "";
      const opt = mk("option", "", `${mic.name}${tag}`); opt.value = mic.name; sel.appendChild(opt);
    }
    sel.value = scan.host.configured_mic || scan.recommended_mic || ""; updateMicWarning();
  }

  function renderScan(data) {
    scan = data;
    const h = data.host, b = data.backends || {};
    txt("hw-os", h.os_label); txt("hw-cpu", `${h.cpu_cores} logical cores`);
    txt("hw-ram", `${h.ram_total_gb} GB RAM`); txt("hw-ram-avail", `${h.ram_available_gb} GB available`);
    txt("hw-gpu", h.gpu?.name || "CPU"); txt("hw-vram", h.gpu?.vram_gb ? `${h.gpu.vram_gb} GB VRAM` : "CPU ONNX execution");
    txt("hw-disk", `${h.disk_free_gb} GB free`); txt("hw-cache", data.audio_models_ready ? "Voice & audio models ready here" : "1-click download ready");
    txt("scan-status", data.needs_setup ? "1 Click Away" : "All Ready"); cls("scan-status", "badge " + (data.needs_setup ? "warn" : "ok"));
    txt("subtitle", data.needs_setup ? "Local-first Whisper voice + zero-quota commands ready for your PC." : "Your PC is all set. Tune voice, AI brain, storage, or run Doctor anytime.");

    renderBestForPc(data); renderDoctor(data.doctor_checks);
    selectedProfile = h.config_exists ? h.configured_profile : data.recommendation.profile;
    selectedMoonshine = data.recommendation.moonshine || "small";
    const cfgStt = h.configured_stt_engine || "";
    selectedVoiceEngine = ["whisper_server", "whisper_cpp", "moonshine"].includes(cfgStt) ? cfgStt : (data.voice?.recommended_engine || "whisper_server");
    includeMoonshine = cfgStt === "hybrid";
    if ($("voice-engine-select")) $("voice-engine-select").value = selectedVoiceEngine;
    if ($("chk-moonshine")) $("chk-moonshine").checked = includeMoonshine;

    const cfgVis = String(h.configured_vision_model || "").trim();
    selectedVisionModel = VISION_OPTIONS.some((o) => o.id === cfgVis) ? cfgVis
      : cfgVis === "gemini-helium" ? "gemini:gemini-helium"
      : cfgVis === "gpt-6.3-astra" ? "codex:gpt-6.3-astra"
      : cfgVis === "gpt-6.1-terra" ? "codex:gpt-6.1-terra"
      : (!cfgVis && Number(h.ram_total_gb || 0) < 12 && Number(h.gpu?.vram_gb || 0) < 8) ? "gemini:gemini-helium" : "";

    const hasLocal = Boolean(b.ollama_running || b.lm_studio_running || b.local_llama_running || b.ollama_installed || b.local_llama_bin);
    if (selectedVisionModel === "gemini:gemini-helium" || b.gemini_configured) selectedByomProvider = "gemini";
    else if (b.anthropic_configured) selectedByomProvider = "anthropic";
    else if (b.openai_configured) selectedByomProvider = "openai";
    else if (b.openrouter_configured) selectedByomProvider = "openrouter";
    selectedRouter = (hasLocal || selectedProfile.startsWith("local_")) ? "local_ai"
      : (b.gemini_configured || b.anthropic_configured || b.openai_configured || b.openrouter_configured) ? "byom_api"
      : b.cloudflare_configured ? "cloudflare" : "tier0_only";

    const rr = data.router_readiness;
    if (rr && $("router-status-badge")) {
      const localUp = Boolean(b.ollama_running || b.lm_studio_running || b.local_llama_running), ok = localUp || Boolean(rr.ready);
      txt("router-status-badge", localUp ? "Local AI Ready" : ok ? "Ready" : "Local Commands Ready");
      cls("router-status-badge", "badge " + (ok ? "ok" : ""));
      txt("router-readiness-title", rr.title + ": "); txt("router-readiness-detail", [rr.detail, rr.action_hint].filter(Boolean).join(" "));
      cls("router-readiness-banner", "note-banner " + (ok ? "" : "warn")); hide("router-readiness-banner", false);
    }

    const cap = Number(h.configured_frontier_cap_usd || 0);
    $("frontier-cap").value = [0, 2, 5, 10].includes(cap) ? String(cap) : "0";
    updateFrontierUi();
    const ocuChk = $("chk-ocu");
    if (h.browser_extension_dir) txt("bridge-ext-path", h.browser_extension_dir);
    if (b.ocu_installed) { ocuChk.checked = true; ocuChk.disabled = true; cls("ocu-row", "check-row is-done"); txt("ocu-badge", "Installed ✓"); cls("ocu-badge", "badge ok is-installed"); }
    else if (b.npm_available) { ocuChk.disabled = false; cls("ocu-row", "check-row"); txt("ocu-badge", "Optional"); cls("ocu-badge", "badge"); }
    else { ocuChk.checked = false; ocuChk.disabled = true; cls("ocu-row", "check-row"); txt("ocu-badge", "Needs Node/npm"); cls("ocu-badge", "badge"); }
    const vr = data.visual_redactor || {};
    if ($("chk-redactor")) {
      $("chk-redactor").checked = Boolean(vr.enabled);
      if ($("chk-relax-blindfold")) $("chk-relax-blindfold").checked = Boolean(vr.relax_blindfold);
      if ($("redactor-dir-input") && vr.model_dir) $("redactor-dir-input").value = vr.model_dir;
      syncRedactorUi(Boolean(vr.ready));
    }
    updateVoiceUi(); renderVisionCards(); renderProfiles(); renderDrives(); renderMicrophones(); renderRouterCards(); updateFooterButton(); window.__OPENDIVE_SETUP_POLISH__?.sync?.();
    window.__OPENDIVE_SETUP_PRESETS__?.sync?.(data, (p) => {
      if (installing) return;
      if (p.profile) selectedProfile = p.profile;
      if (p.byomProvider) selectedByomProvider = p.byomProvider;
      if (p.router) selectedRouter = p.router;
      if ("visionModel" in p) selectedVisionModel = p.visionModel;
      updateRouterUi(); renderVisionCards(); renderProfiles(); updateFooterButton();
      if (p.openBrain) { userPinnedMode = true; setMode("workbench", "brain"); }
    }, () => installing);
    if (!userPinnedMode) setMode(data.needs_setup ? "summary" : "workbench", "overview");
  }

  async function runScan(overrideDir = null) {
    clearError(); $("btn-rescan").disabled = true; $("btn-install").disabled = true; txt("scan-status", "Scanning…");
    try {
      if (typeof invoke !== "function") throw new Error("Tauri IPC unavailable (open inside the OpenDive desktop app).");
      renderScan(await invoke("scan_pc_setup", { cacheDir: overrideDir !== null ? overrideDir : customCacheDir || null }));
    } catch (err) { showError(String(err)); txt("scan-status", "Scan Failed"); cls("scan-status", "badge warn"); }
    finally { $("btn-rescan").disabled = false; }
  }

  async function testMic() {
    clearError(); const btn = $("btn-test-mic"); btn.disabled = true; hide("mic-test-box", false);
    txt("mic-test-status", "Recording 3 seconds - speak normally or clap twice…"); txt("mic-test-db", "");
    txt("mic-test-verdict", "Right after recording, OpenDive will play your clip back so you can hear yourself.");
    $("mic-meter-fill").style.width = "15%"; cls("mic-meter-fill", "meter-fill");
    try {
      const res = await invoke("test_microphone", { inputDevice: $("mic-select").value || null });
      if (!res?.ok) {
        txt("mic-test-status", "Microphone test failed"); txt("mic-test-verdict", res?.error || "Could not open microphone.");
        $("mic-meter-fill").style.width = "100%"; cls("mic-meter-fill", "meter-fill bad");
      } else {
        txt("mic-test-status", `Tested: ${res.device}`); txt("mic-test-db", `Peak ${res.peak_db} dB · RMS ${res.rms_db} dB`);
        txt("mic-test-verdict", res.verdict); txt("rec-mic-sub", `Verified · Peak ${res.peak_db} dB`);
        $("mic-meter-fill").style.width = `${Math.max(4, res.level_pct)}%`;
        cls("mic-meter-fill", "meter-fill " + (res.quality === "good" ? "good" : res.quality === "silent" ? "bad" : "warn"));
      }
    } catch (err) { showError(String(err)); } finally { btn.disabled = false; }
  }

  function handleSetupEvent(evt) {
    if (!evt || typeof evt !== "object") return;
    if (evt.type === "stage") { hide("progress-panel", false); txt("progress-title", evt.message || "Working…"); }
    else if (evt.type === "progress") {
      hide("progress-panel", false);
      const pct = evt.overall_total > 0 ? Math.min(100, Math.round((evt.overall_done / evt.overall_total) * 100)) : 0;
      txt("progress-pct", `${pct}%`); $("progress-fill").style.width = `${pct}%`;
      txt("progress-detail", `[${evt.index}/${evt.total}] ${evt.relpath} · ${evt.status} (${formatMb(evt.overall_done)} / ${formatMb(evt.overall_total)})`);
    } else if (evt.type === "done") {
      installing = false; txt("progress-pct", "100%"); $("progress-fill").style.width = "100%";
      txt("progress-title", "Setup Complete"); txt("progress-detail", `Saved ${evt.config_path} · Models verified in ${evt.models_dir}`);
      hide("btn-install", true); hide("btn-launch", false); $("btn-launch").disabled = false; $("btn-rescan").disabled = false;
      txt("footer-summary", "All models ready. Click Start OpenDive to launch.");
    } else if (evt.type === "error") {
      installing = false; $("btn-install").disabled = false; $("btn-rescan").disabled = false; showError(evt.message || "Installation failed.");
    }
  }

  async function startInstall() {
    clearError(); installing = true;
    $("btn-install").disabled = true; $("btn-rescan").disabled = true; hide("btn-launch", true);
    hide("progress-panel", false); txt("progress-pct", "0%"); $("progress-fill").style.width = "0%";
    txt("progress-title", "Starting installation…"); txt("progress-detail", "Checking existing Whisper & model cache…");
    const secrets = {}, addSecret = (id, k) => { const v = ($(id)?.value || "").trim(); if (v) secrets[k] = v; };
    addSecret("cf-account", "CLOUDFLARE_ACCOUNT_ID"); addSecret("cf-token", "CLOUDFLARE_API_TOKEN"); addSecret("groq-key", "GROQ_API_KEY");
    const byomKey = ($("byom-key")?.value || "").trim(), frKey = ($("frontier-key")?.value || "").trim();
    if (byomKey && BYOM_ENV_KEYS[selectedByomProvider]) { secrets[BYOM_ENV_KEYS[selectedByomProvider]] = byomKey; if (selectedByomProvider === "gemini" && !frKey) secrets.GEMINI_PAID_API_KEY = byomKey; }
    if (frKey) { secrets[frKey.startsWith("sk-or-") ? "OPENROUTER_API_KEY" : "GEMINI_PAID_API_KEY"] = frKey; if (!frKey.startsWith("sk-or-") && !byomKey) secrets.GEMINI_API_KEY = frKey; }
    if (selectedVisionModel) secrets.OPENDIVE_VISION_MODEL = selectedVisionModel;
    Object.assign(secrets, window.__OPENDIVE_SETUP_PRESETS__?.collectSecrets?.(selectedByomProvider, selectedRouter) || {});

    const b = scan?.backends || {}, micObj = selectedMicObj();
    const resolvedProvider = selectedRouter === "local_ai"
      ? (b.ollama_running ? "ollama" : b.lm_studio_running ? "lm_studio" : "local_llama")
      : (selectedRouter === "byom_api" ? selectedByomProvider : selectedRouter === "codex" ? "tier0_only" : selectedRouter);
    try {
      await invoke("start_setup_install", {
        request: {
          profile: selectedProfile, moonshine: selectedMoonshine, voice_engine: selectedVoiceEngine,
          include_moonshine: selectedVoiceEngine === "moonshine" ? true : includeMoonshine,
          input_device: $("mic-select").value || null, allow_bluetooth_hfp: Boolean(micObj && micObj.is_bluetooth_hfp),
          provider_mode: resolvedProvider, frontier_cap_usd: Number($("frontier-cap").value || 0),
          cache_dir: $("cache-dir-input").value.trim() || customCacheDir || null, install_ocu: Boolean($("chk-ocu").checked && !$("chk-ocu").disabled),
          visual_redactor_enabled: Boolean($("chk-redactor")?.checked),
          relax_blindfold: Boolean($("chk-redactor")?.checked && $("chk-relax-blindfold")?.checked),
          visual_redactor_dir: ($("redactor-dir-input")?.value || "").trim() || null, secrets,
        },
      });
    } catch (err) { installing = false; $("btn-install").disabled = false; $("btn-rescan").disabled = false; showError(String(err)); }
  }

  async function launchOpenDive() {
    clearError(); $("btn-launch").disabled = true; txt("btn-launch", "Starting OpenDive…");
    try { await invoke("finish_setup_and_launch"); } catch (err) {
      $("btn-launch").disabled = false; txt("btn-launch", "Retry Launch");
      txt("scan-status", "Launch Failed"); cls("scan-status", "badge warn");
      txt("footer-summary", "Daemon failed to start - review the error above and retry."); showError(String(err));
    }
  }

  async function copyBridgeToken() {
    const btn = $("btn-copy-bridge-token"); if (!btn) return;
    btn.disabled = true;
    try {
      if (typeof invoke !== "function") throw new Error("Open Setup inside the OpenDive desktop app to read the pairing token.");
      const res = await invoke("get_browser_pairing_token"), token = (typeof res === "string" ? res : res?.token || "").trim();
      if (!token) throw new Error("Pairing token not created yet - start OpenDive once, then click Copy Pairing Token.");
      if (navigator?.clipboard?.writeText) await navigator.clipboard.writeText(token);
      btn.textContent = "Copied!"; txt("bridge-pair-badge", "Token Copied"); cls("bridge-pair-badge", "badge ok");
      txt("bridge-token-status", "Copied! Click the Chrome extension icon → Save & Pair.");
      setTimeout(() => { btn.textContent = "Copy Pairing Token"; }, 1800);
    } catch (err) {
      txt("bridge-pair-badge", "Not Ready"); cls("bridge-pair-badge", "badge warn");
      txt("bridge-token-status", err?.message ? String(err.message) : "Start OpenDive once to generate your pairing token, then retry.");
    } finally { btn.disabled = false; }
  }

  function syncRedactorUi(ready = Boolean(scan?.visual_redactor?.ready)) {
    const onRed = Boolean($("chk-redactor")?.checked); hide("redactor-options", !onRed);
    txt("redactor-badge", !onRed ? "Off" : (ready ? "Weights Ready" : "Drop Weights")); cls("redactor-badge", "badge " + (!onRed ? "" : (ready ? "ok" : "warn")));
  }
  on("btn-why-toggle", "click", () => { const b = $("why-hardware-box"); if (b) { b.hidden = !b.hidden; txt("btn-why-toggle", b.hidden ? "Why this setup? +" : "Why this setup? −"); } });
  on("btn-mode-toggle", "click", () => { userPinnedMode = true; setMode(activeMode === "workbench" ? "summary" : "workbench"); });
  on("btn-back-summary", "click", () => { userPinnedMode = true; setMode("summary"); }); on("btn-open-doctor", "click", () => { userPinnedMode = true; setMode("workbench", "doctor"); });
  on("btn-doctor-recheck", "click", () => void runScan()); on("btn-quick-mic", "click", () => { userPinnedMode = true; setMode("workbench", "voice"); void testMic(); });
  document.querySelectorAll("[data-open-tab]").forEach((el) => el.addEventListener("click", () => { userPinnedMode = true; setMode("workbench", el.dataset.openTab); }));
  document.querySelectorAll(".wb-nav").forEach((el) => el.addEventListener("click", () => setTab(el.dataset.tab)));
  on("chk-redactor", "change", () => syncRedactorUi()); on("mic-select", "change", () => { updateMicWarning(); syncSummaryReceipt(); }); on("frontier-cap", "change", updateFrontierUi);
  on("voice-engine-select", "change", () => { if (!installing) { selectedVoiceEngine = $("voice-engine-select").value; updateVoiceUi(); updateFooterButton(); } });
  on("chk-moonshine", "change", () => { if (!installing) { includeMoonshine = Boolean($("chk-moonshine").checked); updateVoiceUi(); updateFooterButton(); } });
  on("byom-provider", "change", () => { if (!installing) { selectedByomProvider = $("byom-provider").value; updateRouterUi(); } });
  on("btn-apply-dir", "click", () => { const v = $("cache-dir-input").value.trim(); if (v) { customCacheDir = v; void runScan(v); } });
  on("btn-test-mic", "click", () => void testMic()); on("btn-rescan", "click", () => void runScan()); on("btn-install", "click", () => void startInstall()); on("btn-launch", "click", () => void launchOpenDive()); on("btn-copy-bridge-token", "click", () => void copyBridgeToken());
  const openLink = (target) => { if (typeof invoke === "function") void invoke("open_setup_link", { target }); };
  on("btn-open-gemini-credits", "click", () => openLink("gemini_credits")); on("btn-open-gemini-apikey", "click", () => openLink("gemini_apikey")); on("btn-open-ext-folder", "click", () => openLink("browser_extension_folder"));
  on("btn-copy-ext-path", "click", () => { const p = ($("bridge-ext-path")?.textContent || "").trim(); if (p && navigator?.clipboard?.writeText) void navigator.clipboard.writeText(p).then(() => { txt("btn-copy-ext-path", "Copied!"); setTimeout(() => txt("btn-copy-ext-path", "Copy Folder Path"), 1600); }); });
  if (typeof listen === "function") listen("setup-event", ({ payload }) => handleSetupEvent(payload));
  void runScan();
})();
