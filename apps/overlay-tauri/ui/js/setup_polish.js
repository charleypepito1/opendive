// OpenDive Setup & Doctor v3.8 UI Polish Companion (Zero-Blue Bone Plate).
(function initSetupPolish() {
  const $ = (id) => document.getElementById(id);
  let observer = null;
  let syncing = false;

  function setIfDiff(el, prop, value) {
    if (el && el[prop] !== value) el[prop] = value;
  }

  function attachObserver() {
    if (!observer) return;
    for (const id of ["ocu-row", "btn-install"]) {
      const el = $(id);
      if (el) observer.observe(el, { attributes: true, childList: true, characterData: true, subtree: true });
    }
  }

  function syncInstalledStates() {
    if (syncing) return;
    syncing = true;
    observer?.disconnect();
    try {
      const ocuRow = $("ocu-row");
      const ocuChk = $("chk-ocu");
      const ocuBadge = $("ocu-badge");
      const ocuInstalled = Boolean(
        (ocuRow && ocuRow.className && ocuRow.className.includes("is-done")) ||
        (ocuChk && ocuChk.checked && ocuChk.disabled)
      );
      if (ocuRow) {
        if (ocuInstalled) {
          if (ocuRow.dataset.installed !== "true") ocuRow.dataset.installed = "true";
          if (ocuRow.getAttribute?.("aria-disabled") !== "true") ocuRow.setAttribute?.("aria-disabled", "true");
          setIfDiff(ocuRow, "title", "Already installed on your PC - no action needed");
          if (!String(ocuRow.className || "").includes("is-done")) ocuRow.className = "check-row is-done";
        } else {
          if ("installed" in ocuRow.dataset) delete ocuRow.dataset.installed;
          if (ocuRow.getAttribute?.("aria-disabled") != null) ocuRow.removeAttribute?.("aria-disabled");
          setIfDiff(ocuRow, "title", "");
        }
      }
      if (ocuBadge && ocuInstalled) {
        setIfDiff(ocuBadge, "textContent", "Installed ✓");
        setIfDiff(ocuBadge, "className", "badge ok is-installed");
      }

      const installBtn = $("btn-install");
      if (installBtn) {
        const ready = String(installBtn.textContent || "").startsWith("All Ready");
        if (ready) {
          if (installBtn.dataset.ready !== "true") installBtn.dataset.ready = "true";
        } else if ("ready" in installBtn.dataset) {
          delete installBtn.dataset.ready;
        }
      }

      const profileGrid = $("profile-grid");
      if (profileGrid && typeof profileGrid.querySelectorAll === "function") {
        profileGrid.querySelectorAll(".profile-card").forEach((card) => {
          const hasInstalled = Boolean(card.querySelector?.(".badge.is-installed"));
          if (hasInstalled) {
            if (card.dataset.installed !== "true") card.dataset.installed = "true";
            setIfDiff(card, "title", "Core models already cached on your PC");
          } else if ("installed" in card.dataset) {
            delete card.dataset.installed;
          }
        });
      }
    } finally {
      attachObserver();
      syncing = false;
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
    observer = new MutationObserver(() => syncInstalledStates());
    attachObserver();
  }

  function wireZeroKeyDemo() {
    const btn = $("btn-try-demo");
    const panel = $("demo-panel");
    const stepText = $("demo-step-text");
    if (!btn || !panel || !stepText) return;
    const steps = [
      "1/4 · Listening locally: \"Open Discord and tell Alex I am free at 3\" (no cloud audio)",
      "2/4 · Tier-0 & AX inspect: focused Discord and read Alex's latest message locally",
      "3/4 · Writing Voice: drafted reply matching your local tone (0 AI slop, 0 em-dashes)",
      "4/4 · RED Approval Gate: paused on Precision Rail card for your review (Edit / Approve / 2x Esc). Nothing was sent."
    ];
    let timer = null;
    function runDemo() {
      if (timer) clearInterval(timer);
      panel.hidden = false;
      let idx = 0;
      stepText.textContent = steps[0];
      timer = setInterval(() => {
        idx += 1;
        if (idx >= steps.length) {
          clearInterval(timer);
          timer = null;
          return;
        }
        stepText.textContent = steps[idx];
      }, 1500);
    }
    btn.addEventListener("click", runDemo);
    $("btn-demo-replay")?.addEventListener("click", runDemo);
    $("btn-demo-close")?.addEventListener("click", () => {
      if (timer) clearInterval(timer);
      timer = null;
      panel.hidden = true;
    });
  }

  window.__OPENDIVE_SETUP_POLISH__ = { sync: syncInstalledStates, markGuideStep };
  wireBrowserGuideFeedback();
  wireWorkbenchKeyboardNav();
  wireZeroKeyDemo();
  observeStateUpdates();
  syncInstalledStates();
})();
