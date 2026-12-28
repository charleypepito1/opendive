// OpenDive 1-Click 3-Role Stack Presets, OpenRouter/Multi-Provider Picker & Live Preflight Checks.
(function initSetupPresets() {
  const $ = (id) => document.getElementById(id);
  const mk = (tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    return el;
  };

  const PROVIDER_MODELS = {
    gemini: [
      ["gemini-helium", "Gemini Helium (Fastest · Recommended)"],
      ["gemini-2.5-flash", "Gemini 2.5 Flash (Balanced)"],
      ["gemini-2.5-pro", "Gemini 2.5 Pro (Complex Reasoning)"],
    ],
    openrouter: [
      ["deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash · Fireworks Zero-Retention (Fastest)"],
      ["anthropic/claude-haiku-4.5", "Claude Haiku 4.5 via OpenRouter (Ultra-Fast)"],
      ["google/gemini-2.5-flash", "Gemini 2.5 Flash via OpenRouter"],
      ["anthropic/claude-sonnet-4.6", "Claude Sonnet 4.6 via OpenRouter"],
      ["anthropic/claude-opus-4.6", "Claude Opus 4.6 via OpenRouter"],
      ["openai/gpt-5.4", "GPT-5.4 via OpenRouter"],
      ["deepseek/deepseek-chat-v3", "DeepSeek V3 via OpenRouter"],
    ],
    anthropic: [
      ["claude-sonnet-4-6", "Claude Sonnet 4.6 (Everyday Brain)"],
      ["claude-opus-4-6", "Claude Opus 4.6 (Deep Thinker)"],
      ["claude-haiku-4-5", "Claude Haiku 4.5 (Fastest)"],
    ],
    openai: [
      ["gpt-6.1-terra", "GPT-6.1 Terra (Fast Visual)"],
      ["gpt-6.3-astra", "GPT-6.3 Astra (Deep Reasoning)"],
      ["gpt-4.1-mini", "GPT-4.1 Mini (Budget)"],
    ],
    groq: [
      ["meta-llama/llama-4-scout-17b-16e-instruct", "Llama 4 Scout Vision (Fastest)"],
      ["llama-3.3-70b-versatile", "Llama 3.3 70B Versatile"],
    ],
    deepseek: [
      ["deepseek-chat", "DeepSeek V3 Chat (Ultra-Low Cost)"],
      ["deepseek-reasoner", "DeepSeek R1 Reasoner"],
    ],
  };

  const PROVIDER_ENV_KEYS = {
    gemini: "GEMINI_API_KEY",
    openrouter: "OPENROUTER_API_KEY",
    anthropic: "ANTHROPIC_API_KEY",
    openai: "OPENAI_API_KEY",
    groq: "GROQ_API_KEY",
    deepseek: "DEEPSEEK_API_KEY",
  };

  let activePreset = "fastest_value";
  let lastScan = null;
  let applyBridge = null;

  function populateProviderModels(provider, configuredModel = "") {
    const sel = $("byom-model-select");
    const custom = $("byom-model-custom");
    if (!sel) return;
    const list = PROVIDER_MODELS[provider] || PROVIDER_MODELS.openrouter;
    sel.replaceChildren();
    for (const [val, label] of list) {
      const opt = mk("option", "", label);
      opt.value = val;
      sel.appendChild(opt);
    }
    const customOpt = mk("option", "", "Custom model ID...");
    customOpt.value = "__custom__";
    sel.appendChild(customOpt);

    const clean = String(configuredModel || "").trim();
    const bare = clean.includes(":") ? clean.split(":").slice(1).join(":") : clean;
    if (bare && list.some(([v]) => v === bare)) {
      sel.value = bare;
      if (custom) custom.hidden = true;
    } else if (bare && clean.startsWith(`${provider}:`)) {
      sel.value = "__custom__";
      if (custom) {
        custom.hidden = false;
        custom.value = bare;
      }
    } else {
      sel.value = list[0][0];
      if (custom) custom.hidden = true;
    }
  }

  function resolvedByomModel(provider) {
    const sel = $("byom-model-select");
    const custom = $("byom-model-custom");
    if (!sel) return "";
    if (sel.value === "__custom__") return (custom?.value || "").trim();
    return (sel.value || "").trim();
  }

  function detectActivePreset(scan) {
    const vis = String(scan?.host?.configured_vision_model || "").toLowerCase();
    const b = scan?.backends || {};
    if (vis.startsWith("claude:") || vis.startsWith("codex:") || vis.startsWith("chatgpt:")) return "subscriptions";
    if (vis.startsWith("openrouter:") || vis.startsWith("anthropic:") || vis.startsWith("openai:") || vis.startsWith("groq:") || vis.startsWith("deepseek:")) return "byo_api";
    if (!vis && (b.ollama_running || b.lm_studio_running || b.local_llama_running) && Number(scan?.host?.ram_total_gb || 0) >= 12) return "local_offline";
    if (!vis && (b.claude_logged_in || b.codex_logged_in) && !b.gemini_configured) return "subscriptions";
    return "fastest_value";
  }

  function renderStackPresets(scan) {
    const grid = $("stack-preset-grid");
    if (!grid) return;
    const b = scan?.backends || {};
    const ramGb = Number(scan?.host?.ram_total_gb || 0);
    const localWeak = ramGb > 0 && ramGb < 12 && Number(scan?.host?.gpu?.vram_gb || 0) < 8;
    const subChips = [
      b.claude_logged_in ? "Claude Ready" : (b.claude_installed ? "Claude CLI" : null),
      b.codex_logged_in ? "ChatGPT Ready" : (b.codex_installed || b.chatgpt_desktop_found ? "ChatGPT Found" : null),
    ].filter(Boolean);

    const presets = [
      {
        id: "fastest_value",
        title: "Fastest Value",
        badge: b.gemini_configured ? "Ready" : "Recommended",
        badgeCls: "ok",
        roles: "Voice: Local · Everyday: Gemini Helium · Thinker: Gemini",
        desc: "Fastest (~1-2s) screen actions. Simple clicks stay local; complex screens use Google AI Pro credits or Gemini API.",
      },
      {
        id: "subscriptions",
        title: "Existing AI Subscriptions",
        badge: subChips.length ? subChips.join(" · ") : "Claude + ChatGPT",
        badgeCls: (b.claude_logged_in || b.codex_logged_in) ? "ok" : "",
        roles: "Voice: Local · Everyday: Claude Sonnet · Thinker: Opus / Astra",
        desc: "Run on your existing Claude Pro/Max (Claude Code) and/or ChatGPT Plus/Pro (Codex / ChatGPT Desktop) plans.",
      },
      {
        id: "byo_api",
        title: "OpenRouter Zero-Retention Fast Lane",
        badge: (b.openrouter_configured || b.anthropic_configured || b.openai_configured || b.groq_configured || b.deepseek_configured) ? "Key Ready" : "ZDR · Fireworks",
        badgeCls: (b.openrouter_configured || b.anthropic_configured || b.openai_configured) ? "ok" : "",
        roles: "Voice: Local · Everyday & Thinker: DeepSeek V4.1 Flash / Haiku / Any OpenRouter Model",
        desc: "Zero-retention OpenRouter routing (Fireworks US fast lane, data_collection: deny) or any direct API key.",
      },
      {
        id: "local_offline",
        title: "100% Local Offline",
        badge: localWeak ? `Slow on ${ramGb} GB RAM` : "Zero Cloud",
        badgeCls: localWeak ? "warn" : "ok",
        roles: "Voice: Local · Everyday & Thinker: Ollama / LM Studio / llama-server",
        desc: "Zero cloud calls and zero API bills. Best on 16 GB+ RAM or 8 GB+ VRAM GPUs.",
      },
    ];

    grid.replaceChildren(...presets.map((p) => {
      const card = mk("button", "preset-card" + (p.id === activePreset ? " selected" : ""));
      card.type = "button";
      card.dataset.preset = p.id;
      const top = mk("div", "profile-top");
      top.append(mk("span", "profile-title", p.title), mk("span", "badge " + p.badgeCls, p.badge));
      card.append(top, mk("span", "preset-roles mono", p.roles), mk("p", "muted", p.desc));
      card.onclick = () => {
        if (isInstallingFn?.()) return;
        activePreset = p.id;
        applyPresetSelection(p.id, scan);
        renderStackPresets(scan);
      };
      return card;
    }));
  }

  function applyPresetSelection(presetId, scan) {
    const b = scan?.backends || {};
    const thinkerSel = $("thinker-model-select");
    if (presetId === "fastest_value") {
      if (thinkerSel) thinkerSel.value = "gemini:gemini-helium";
      applyBridge?.({ router: "byom_api", byomProvider: "gemini", visionModel: "gemini:gemini-helium", openBrain: false });
      populateProviderModels("gemini", "gemini-helium");
    } else if (presetId === "subscriptions") {
      const useClaude = Boolean(b.claude_logged_in || b.claude_installed || !b.codex_installed);
      const vis = useClaude ? "claude:sonnet" : "codex:gpt-6.3-astra";
      const thinker = useClaude ? "claude:opus" : "codex:gpt-6.3-astra";
      if (thinkerSel) thinkerSel.value = thinker;
      applyBridge?.({ router: "codex", visionModel: vis, openBrain: !(b.claude_logged_in || b.codex_logged_in) });
    } else if (presetId === "byo_api") {
      const prov = b.openrouter_configured ? "openrouter" : b.anthropic_configured ? "anthropic" : b.openai_configured ? "openai" : b.groq_configured ? "groq" : b.deepseek_configured ? "deepseek" : "openrouter";
      const model = (PROVIDER_MODELS[prov] || PROVIDER_MODELS.openrouter)[0][0];
      if (thinkerSel) thinkerSel.value = "";
      populateProviderModels(prov, model);
      applyBridge?.({ router: "byom_api", byomProvider: prov, visionModel: `${prov}:${model}`, openBrain: true });
    } else if (presetId === "local_offline") {
      if (thinkerSel) thinkerSel.value = "";
      applyBridge?.({ router: "local_ai", visionModel: "", profile: Number(scan?.host?.ram_total_gb || 0) >= 16 ? "local_16gb" : "local_8gb", openBrain: false });
    }
    syncThinkerReceipt();
  }

  function syncThinkerReceipt() {
    const sel = $("thinker-model-select");
    const rec = $("rec-thinker-val");
    if (!rec) return;
    if (sel && sel.value) {
      const opt = sel.options?.[sel.selectedIndex];
      rec.textContent = opt ? opt.textContent : sel.value;
    } else {
      rec.textContent = "Auto (matches Everyday Brain)";
    }
  }

  function renderPreflightStrip(scan) {
    const strip = $("preflight-strip");
    if (!strip) return;
    const checks = Array.isArray(scan?.doctor_checks) ? scan.doctor_checks : [];
    const pick = (name, label) => {
      const hit = checks.find((c) => c && c.name === name);
      if (!hit || hit.status === "skip") return null;
      return { label, ok: hit.status === "ok", summary: hit.summary || "" };
    };
    const items = [
      pick("audio_input", "Mic"),
      pick("macos_accessibility", "Accessibility"),
      pick("macos_screen_recording", "Screen Recording"),
      pick("ai_accounts", "AI Auth"),
    ].filter(Boolean);
    strip.hidden = items.length === 0;
    strip.replaceChildren(...items.map((it) => {
      const pill = mk("span", "badge " + (it.ok ? "ok" : "warn"), `${it.label}: ${it.ok ? "OK" : "Needs Setup"}`);
      pill.title = it.summary;
      return pill;
    }));
  }

  let isInstallingFn = () => false;

  function sync(scan, bridge, isInstalling) {
    lastScan = scan;
    if (bridge) applyBridge = bridge;
    if (typeof isInstalling === "function") isInstallingFn = isInstalling;
    activePreset = detectActivePreset(scan);
    const thinkerSel = $("thinker-model-select");
    const cfgThinker = String(scan?.host?.configured_thinker_model || "").trim();
    if (thinkerSel && cfgThinker && Array.from(thinkerSel.options || []).some((o) => o.value === cfgThinker)) {
      thinkerSel.value = cfgThinker;
    }
    const prov = $("byom-provider")?.value || "gemini";
    populateProviderModels(prov, scan?.host?.configured_byom_model || scan?.host?.configured_vision_model || "");
    renderStackPresets(scan);
    renderPreflightStrip(scan);
    syncThinkerReceipt();
  }

  function collectSecrets(selectedByomProvider, selectedRouter = "byom_api") {
    const out = {};
    const thinker = ($("thinker-model-select")?.value || "").trim();
    if (thinker) out.OPENDIVE_THINKER_MODEL = thinker;
    if (selectedRouter !== "local_ai" && selectedRouter !== "tier0_only") {
      const byomModel = resolvedByomModel(selectedByomProvider);
      if (byomModel) out.OPENDIVE_BYOM_MODEL = byomModel;
    }
    const keyVal = ($("byom-key")?.value || "").trim();
    const envKey = PROVIDER_ENV_KEYS[selectedByomProvider];
    if (keyVal && envKey) out[envKey] = keyVal;
    return out;
  }

  $("byom-provider")?.addEventListener("change", () => {
    if (isInstallingFn?.()) return;
    const prov = $("byom-provider").value;
    populateProviderModels(prov);
    const m = resolvedByomModel(prov);
    if (m) applyBridge?.({ visionModel: `${prov}:${m}` });
  });
  $("byom-model-select")?.addEventListener("change", () => {
    if (isInstallingFn?.()) return;
    const custom = $("byom-model-custom");
    const isCustom = $("byom-model-select").value === "__custom__";
    if (custom) custom.hidden = !isCustom;
    const prov = $("byom-provider")?.value || "openrouter";
    const m = resolvedByomModel(prov);
    if (m) applyBridge?.({ visionModel: `${prov}:${m}` });
  });
  $("byom-model-custom")?.addEventListener("input", () => {
    if (isInstallingFn?.()) return;
    const prov = $("byom-provider")?.value || "openrouter";
    const m = resolvedByomModel(prov);
    if (m) applyBridge?.({ visionModel: `${prov}:${m}` });
  });
  $("thinker-model-select")?.addEventListener("change", syncThinkerReceipt);
  $("btn-reopen-guided")?.addEventListener("click", () => $("btn-back-summary")?.click());

  window.__OPENDIVE_SETUP_PRESETS__ = { sync, collectSecrets, resolvedByomModel };
})();
