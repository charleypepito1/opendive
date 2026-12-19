// OpenDive Setup & Doctor v3.8 UI Polish Companion (Zero-Blue Bone Plate).
(function initSetupPolish() {
  const $ = (id) => document.getElementById(id);

  function syncInstalledStates() {
    const ocuRow = $("ocu-row");
    const ocuChk = $("chk-ocu");
    const ocuBadge = $("ocu-badge");
    const ocuInstalled = Boolean(
      (ocuRow && ocuRow.className && ocuRow.className.includes("is-done")) ||
      (ocuChk && ocuChk.checked && ocuChk.disabled)
    );
    if (ocuRow) {
      if (ocuInstalled) {
        ocuRow.dataset.installed = "true";
        ocuRow.setAttribute?.("aria-disabled", "true");
        ocuRow.title = "Already installed on your PC - no action needed";
        if (!String(ocuRow.className || "").includes("is-done")) {
          ocuRow.className = "check-row is-done";
        }
      } else {
        delete ocuRow.dataset.installed;
        ocuRow.removeAttribute?.("aria-disabled");
        ocuRow.title = "";
      }
    }
    if (ocuBadge && ocuInstalled) {
      ocuBadge.textContent = "Installed ✓";
      ocuBadge.className = "badge ok is-installed";
    }

    const installBtn = $("btn-install");
    if (installBtn) {
      const ready = String(installBtn.textContent || "").startsWith("All Ready");
      if (ready) installBtn.dataset.ready = "true";
      else delete installBtn.dataset.ready;
    }

    const profileGrid = $("profile-grid");
    if (profileGrid && typeof profileGrid.querySelectorAll === "function") {
      profileGrid.querySelectorAll(".profile-card").forEach((card) => {
        const hasInstalled = Boolean(card.querySelector?.(".badge.is-installed"));
        if (hasInstalled) {
          card.dataset.installed = "true";
          card.title = "Core models already cached on your PC";
        } else {
          delete card.dataset.installed;
        }
      });
    }
  }

  function markGuideStep(stepNum) {
    const container = $("browser-install-steps");
    if (!container || typeof container.querySelector !== "function") return;
    const step = container.querySelector(`[data-guide-step="${stepNum}"]`);
    if (step) step.dataset.stepDone = "true";
  }

  function wireBrowserGuideFeedback() {
    $("btn-open-ext-folder")?.addEventListener("click", () => {
      markGuideStep(1);
      markGuideStep(2);
    });
    $("btn-copy-ext-path")?.addEventListener("click", () => {
      markGuideStep(1);
      markGuideStep(2);
    });
    $("btn-copy-bridge-token")?.addEventListener("click", () => {
      markGuideStep(3);
    });
  }

  function wireWorkbenchKeyboardNav() {
    const rail = typeof document.querySelector === "function" ? document.querySelector(".wb-rail") : null;
    if (!rail || typeof rail.addEventListener !== "function") return;
    rail.addEventListener("keydown", (evt) => {
      if (evt.key !== "ArrowDown" && evt.key !== "ArrowUp") return;
      const navs = Array.from(rail.querySelectorAll(".wb-nav"));
      const idx = navs.indexOf(document.activeElement);
      if (idx < 0 || navs.length === 0) return;
      evt.preventDefault();
      const next = (idx + (evt.key === "ArrowDown" ? 1 : -1) + navs.length) % navs.length;
      navs[next].focus();
    });
  }

  function observeStateUpdates() {
    if (typeof MutationObserver !== "function") return;
    const obs = new MutationObserver(() => syncInstalledStates());
    for (const id of ["ocu-row", "btn-install"]) {
      const el = $(id);
      if (el) obs.observe(el, { attributes: true, childList: true, characterData: true, subtree: true });
    }
  }

  window.__OPENDIVE_SETUP_POLISH__ = { sync: syncInstalledStates, markGuideStep };
  wireBrowserGuideFeedback();
  wireWorkbenchKeyboardNav();
  observeStateUpdates();
  syncInstalledStates();
})();
