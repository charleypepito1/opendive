// OpenDive Guided PC Scanner & Model Installer UI.
(function initSetupWizard() {
  const $ = (id) => document.getElementById(id);
  const invoke =
    window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke;
  const listen = window.__TAURI__?.event?.listen;

  let scan = null;
  let selectedProfile = "free_hybrid";
  let selectedMoonshine = "small";
  let installing = false;

  function showError(msg) {
    $("error-message").textContent = msg;
    $("error-panel").hidden = false;
  }

  function clearError() {
    $("error-panel").hidden = true;
    $("error-message").textContent = "";
  }

  function formatMb(bytes) {
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
    if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
    return `${(bytes / 1024).toFixed(0)} KiB`;
  }

  function updateProviderFields() {
    const mode = $("provider-select").value;
    $("secrets-cloudflare").hidden = mode !== "cloudflare";
    $("secrets-openrouter").hidden = mode !== "openrouter";
  }

  function updateFooterButton() {
    if (!scan || installing) return;
    const p = scan.profiles.find((item) => item.id === selectedProfile);
    if (!p) return;
    const btn = $("btn-install");
    btn.disabled = false;
    btn.hidden = false;
    if (p.models_ready) {
      btn.textContent = "Save Config & Start OpenDive";
      $("footer-summary").textContent = `${p.id} · All ${p.total_count} model files already cached`;
    } else {
      btn.textContent = `Install ${p.recommended ? "Recommended" : p.id} (${p.missing_human})`;
      $("footer-summary").textContent = `Download ${p.missing_human} verified models → ${scan.host.models_dir}`;
    }
  }

  function renderProfiles() {
    const grid = $("profile-grid");
    grid.replaceChildren();
    if (!scan) return;

    for (const p of scan.profiles) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "profile-card" + (p.id === selectedProfile ? " selected" : "");
      card.dataset.profile = p.id;

      const top = document.createElement("div");
      top.className = "profile-top";
      const title = document.createElement("span");
      title.className = "profile-title";
      title.textContent = p.title;
      top.appendChild(title);

      if (p.recommended) {
        const badge = document.createElement("span");
        badge.className = "badge ok";
        badge.textContent = "Recommended";
        top.appendChild(badge);
      } else if (p.models_ready) {
        const badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = "Installed";
        top.appendChild(badge);
      }

      const tag = document.createElement("p");
      tag.className = "muted";
      tag.textContent = p.tagline;

      const meta = document.createElement("div");
      meta.className = "profile-meta";
      const left = document.createElement("span");
      left.textContent = p.models_ready ? `Cached (${p.total_human})` : `Download ${p.missing_human}`;
      const right = document.createElement("span");
      right.textContent = p.cost;
      meta.append(left, right);

      card.append(top, tag, meta);
      card.onclick = () => {
        if (installing) return;
        selectedProfile = p.id;
        if (p.id === "local_8gb" || p.id === "local_16gb") {
          $("provider-select").value = "local_llama";
          updateProviderFields();
        }
        renderProfiles();
        updateFooterButton();
      };
      grid.appendChild(card);
    }
  }

  function renderMicrophones() {
    const sel = $("mic-select");
    sel.replaceChildren();
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = scan.recommended_mic
      ? `Auto (${scan.recommended_mic})`
      : "Auto-select best non-Bluetooth microphone";
    sel.appendChild(autoOpt);

    for (const mic of scan.microphones || []) {
      const opt = document.createElement("option");
      opt.value = mic.name;
      const suffix = mic.is_bluetooth_hfp
        ? " [Bluetooth HFP — not recommended]"
        : mic.is_recommended
          ? " [Recommended]"
          : "";
      opt.textContent = `${mic.name}${suffix}`;
      sel.appendChild(opt);
    }
    if (scan.host.configured_mic) {
      sel.value = scan.host.configured_mic;
    } else if (scan.recommended_mic) {
      sel.value = scan.recommended_mic;
    }
  }

  function renderScan(data) {
    scan = data;
    const h = data.host;
    $("hw-os").textContent = h.os_label;
    $("hw-cpu").textContent = `${h.cpu_cores} logical cores`;
    $("hw-ram").textContent = `${h.ram_total_gb} GB RAM`;
    $("hw-ram-avail").textContent = `${h.ram_available_gb} GB available`;
    $("hw-gpu").textContent = h.gpu?.name || "CPU";
    $("hw-vram").textContent = h.gpu?.vram_gb ? `${h.gpu.vram_gb} GB VRAM` : "CPU ONNX execution";
    $("hw-disk").textContent = `${h.disk_free_gb} GB free`;
    $("hw-cache").textContent = data.audio_models_ready ? "Audio models cached" : "Models not downloaded yet";

    $("scan-status").textContent = data.needs_setup ? "Setup Needed" : "Ready";
    $("scan-status").className = "badge " + (data.needs_setup ? "warn" : "ok");
    $("subtitle").textContent = data.needs_setup
      ? "One-click install tailored to your PC build."
      : "Your PC is configured. Update models or settings anytime.";

    $("rec-rationale").textContent = data.recommendation.rationale;
    $("rec-banner").hidden = false;

    selectedProfile = data.host.config_exists
      ? data.host.configured_profile
      : data.recommendation.profile;
    selectedMoonshine = data.recommendation.moonshine || "small";
    document.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.moonshine === selectedMoonshine);
    });

    if (data.backends.cloudflare_configured) {
      $("provider-select").value = "cloudflare";
    } else if (data.backends.openrouter_configured) {
      $("provider-select").value = "openrouter";
    } else if (data.backends.local_llama_running || selectedProfile.startsWith("local_")) {
      $("provider-select").value = "local_llama";
    } else {
      $("provider-select").value = "tier0_only";
    }
    updateProviderFields();

    const ocuChk = $("chk-ocu");
    const ocuBadge = $("ocu-badge");
    if (data.backends.ocu_installed) {
      ocuChk.checked = false;
      ocuChk.disabled = true;
      ocuBadge.textContent = "Installed";
      ocuBadge.className = "badge ok";
    } else if (data.backends.npm_available) {
      ocuChk.disabled = false;
      ocuBadge.textContent = "Optional";
      ocuBadge.className = "badge";
    } else {
      ocuChk.checked = false;
      ocuChk.disabled = true;
      ocuBadge.textContent = "Needs Node/npm";
      ocuBadge.className = "badge";
    }

    renderProfiles();
    renderMicrophones();
    updateFooterButton();
  }

  async function runScan() {
    clearError();
    $("btn-rescan").disabled = true;
    $("btn-install").disabled = true;
    $("scan-status").textContent = "Scanning…";
    try {
      if (typeof invoke !== "function") {
        throw new Error("Tauri IPC unavailable (open this page inside the OpenDive desktop app).");
      }
      const data = await invoke("scan_pc_setup");
      renderScan(data);
    } catch (err) {
      showError(String(err));
      $("scan-status").textContent = "Scan Failed";
      $("scan-status").className = "badge warn";
    } finally {
      $("btn-rescan").disabled = false;
    }
  }

  function handleSetupEvent(evt) {
    if (!evt || typeof evt !== "object") return;
    if (evt.type === "stage") {
      $("progress-panel").hidden = false;
      $("progress-title").textContent = evt.message || "Working…";
      return;
    }
    if (evt.type === "progress") {
      $("progress-panel").hidden = false;
      const pct = evt.overall_total > 0 ? Math.min(100, Math.round((evt.overall_done / evt.overall_total) * 100)) : 0;
      $("progress-pct").textContent = `${pct}%`;
      $("progress-fill").style.width = `${pct}%`;
      $("progress-detail").textContent =
        `[${evt.index}/${evt.total}] ${evt.relpath} · ${evt.status} (${formatMb(evt.overall_done)} / ${formatMb(evt.overall_total)})`;
      return;
    }
    if (evt.type === "done") {
      installing = false;
      $("progress-pct").textContent = "100%";
      $("progress-fill").style.width = "100%";
      $("progress-title").textContent = "Setup Complete";
      $("progress-detail").textContent = `Saved ${evt.config_path} · Models verified in ${evt.models_dir}`;
      $("btn-install").hidden = true;
      $("btn-launch").hidden = false;
      $("btn-launch").disabled = false;
      $("btn-rescan").disabled = false;
      $("footer-summary").textContent = "All models SHA-256 verified. Ready to launch OpenDive.";
      return;
    }
    if (evt.type === "error") {
      installing = false;
      $("btn-install").disabled = false;
      $("btn-rescan").disabled = false;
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
    $("progress-detail").textContent = "Verifying cache and starting downloads…";

    const secrets = {};
    const cfAcc = $("cf-account").value.trim();
    const cfTok = $("cf-token").value.trim();
    const orKey = $("or-key").value.trim();
    if (cfAcc) secrets.CLOUDFLARE_ACCOUNT_ID = cfAcc;
    if (cfTok) secrets.CLOUDFLARE_API_TOKEN = cfTok;
    if (orKey) secrets.OPENROUTER_API_KEY = orKey;

    try {
      await invoke("start_setup_install", {
        request: {
          profile: selectedProfile,
          moonshine: selectedMoonshine,
          input_device: $("mic-select").value || null,
          provider_mode: $("provider-select").value || null,
          install_ocu: Boolean($("chk-ocu").checked),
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
    $("btn-launch").disabled = true;
    $("btn-launch").textContent = "Starting OpenDive…";
    try {
      await invoke("finish_setup_and_launch");
    } catch (err) {
      $("btn-launch").disabled = false;
      $("btn-launch").textContent = "Start OpenDive";
      showError(String(err));
    }
  }

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (installing) return;
      selectedMoonshine = btn.dataset.moonshine;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  $("provider-select").addEventListener("change", updateProviderFields);
  $("btn-rescan").addEventListener("click", runScan);
  $("btn-install").addEventListener("click", startInstall);
  $("btn-launch").addEventListener("click", launchOpenDive);

  if (typeof listen === "function") {
    listen("setup-event", ({ payload }) => handleSetupEvent(payload));
  }

  void runScan();
})();
