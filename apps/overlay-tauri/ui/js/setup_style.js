// OpenDive Setup: Per-User 15-Message Writing Voice Trainer (100% local, never hardcoded).
(function initSetupWritingVoice() {
  const $ = (id) => document.getElementById(id);
  const invoke = window.__TAURI__?.core?.invoke ?? window.__TAURI_INTERNALS__?.invoke;
  const input = $("style-samples-input");
  const countBadge = $("style-count-badge");
  const statusBadge = $("style-status-badge");
  const banner = $("style-result-banner");
  const bannerTitle = $("style-result-title");
  const bannerDetail = $("style-result-detail");
  const btnTrain = $("btn-style-train");
  const btnReset = $("btn-style-reset");
  if (!input || !btnTrain) return;

  function countPasted() {
    const raw = String(input.value || "").replace(/\r\n?/g, "\n").trim();
    if (!raw) return 0;
    const blocks = raw.split(/\n\s*\n+/).map((s) => s.trim()).filter(Boolean);
    const items = blocks.length >= 2 ? blocks : raw.split("\n").map((s) => s.trim()).filter(Boolean);
    return Math.min(15, items.length);
  }

  function updateCounter() {
    if (countBadge) countBadge.textContent = `${countPasted()} / 15 pasted`;
  }

  function applyStyleSnapshot(data) {
    if (!data || typeof data !== "object") return;
    const exCount = Number(data.examples_count || 0);
    const noSlop = data.no_ai_slop !== undefined ? Boolean(data.no_ai_slop) : true;
    const noDash = data.no_em_dashes !== undefined ? Boolean(data.no_em_dashes) : true;
    if ($("chk-style-noslop")) $("chk-style-noslop").checked = noSlop;
    if ($("chk-style-nodash")) $("chk-style-nodash").checked = noDash;
    if ($("style-signoff-input") && data.sign_off_email !== undefined) $("style-signoff-input").value = String(data.sign_off_email || "");
    if (statusBadge) {
      statusBadge.textContent = exCount > 0 ? `Trained (${exCount} samples)` : (noSlop ? "Anti-Slop On" : (noDash ? "No Dashes" : "Custom"));
      statusBadge.className = "badge ok";
    }
    if ($("rec-style-val")) {
      $("rec-style-val").textContent = exCount > 0 ? `Trained on ${exCount} of your messages` : "Anti-slop · No em-dashes";
    }
    if ($("rec-style-sub")) {
      $("rec-style-sub").textContent = exCount > 0
        ? String(data.voice_summary || data.chat_style || "Matched to your real messages")
        : "Paste up to 15 of your recent messages so replies sound like you";
    }
  }

  async function loadStyle() {
    if (typeof invoke !== "function") return;
    try { applyStyleSnapshot(await invoke("get_writing_style")); } catch { /* offline preview */ }
  }

  async function submitStyle(reset) {
    if (typeof invoke !== "function") return;
    btnTrain.disabled = true;
    if (btnReset) btnReset.disabled = true;
    try {
      const payload = reset ? { reset: true } : {
        messages_text: String(input.value || ""),
        channel: String($("style-channel-select")?.value || "auto"),
        no_ai_slop: Boolean($("chk-style-noslop")?.checked ?? true),
        no_em_dashes: Boolean($("chk-style-nodash")?.checked ?? true),
        sign_off_email: String($("style-signoff-input")?.value || ""),
        replace_examples: countPasted() >= 3,
      };
      const res = await invoke("train_writing_style", { payload });
      applyStyleSnapshot(res);
      if (reset) { input.value = ""; updateCounter(); }
      if (banner && bannerTitle && bannerDetail) {
        banner.hidden = false;
        banner.className = "note-banner mt-8";
        bannerTitle.textContent = reset ? "Reset to defaults." : (res.trained_count > 0 ? `Voice saved from ${res.trained_count} messages:` : "Style rules saved:");
        bannerDetail.textContent = reset ? "Neutral anti-slop rules active for the next user." : String(res.voice_summary || res.chat_style || "");
      }
    } catch (err) {
      if (banner && bannerTitle && bannerDetail) {
        banner.hidden = false;
        banner.className = "note-banner warn mt-8";
        bannerTitle.textContent = "Could not save style:";
        bannerDetail.textContent = String(err?.message || err || "Unknown error");
      }
    } finally {
      btnTrain.disabled = false;
      if (btnReset) btnReset.disabled = false;
    }
  }

  input.addEventListener("input", updateCounter);
  btnTrain.addEventListener("click", () => void submitStyle(false));
  btnReset?.addEventListener("click", () => void submitStyle(true));
  updateCounter();
  void loadStyle();
})();
