# Changelog

All notable changes to OpenDive are documented in this file.

## [1.0.0-rc.1] - 2026-12-25

First public release candidate of OpenDive.

### Highlights
- **Direct OS & Browser First Architecture:** Native macOS AX / Windows UIA / Linux AT-SPI2 adapters, authenticated loopback OpenDive Turbo Chrome MV3 Browser Bridge (`apps/browser-extension` v0.3.0), `< 5 ms` offline Tier-0/1.5 app & macro fast-path, and on-demand RAM-only vision grounding with a light/dark-invariant local icon cache.
- **Tiny Local Router + Training Kit:** Optional permissive Apache-2.0 local GGUF router runtime (`opendive-qwen3-0.6b`, `Ministral-3-3B`, `Kev-4B`) with pre-grammar confidence gating and a reproducible Colab fine-tuning kit under `training/`.
- **NOCA-Style Multi-Step Execution:** Planner + Executor + Verifier loop with carried-over work budgets across RED approvals, loop/stall detection, safe read-only CLI inspection, and post-approval automatic target-app refocus on macOS, Windows, and Linux.
- **Companion Orb & Precision Rail UI:** Two-window Tauri v2 shell (`tauri-nspanel` v2.1 on macOS) with Bone Plate obsidian/amber theme, Floating Star-Blob listening HUD, crisp Precision Rail RED permission cards with inline editing, and Setup & Doctor workbench.
- **Per-User Writing Voice & Anti-Slop Engine:** Paste up to 15 of your own recent messages or emails in Setup to learn your personal tone, length, capitalization, and language mix locally (`~/.config/opendive/writing_style.toml`, `0600`), paired with built-in anti-slop and em-dash guardrails.
- **Security & Hygiene Hardening:**
  - Deterministic RED approvals across voice, tiny router, MCP, and browser extension `ref` actions.
  - Sensitive-App Blindfold + Incognito metadata scrubbing inside the MV3 browser extension.
  - Hardened `safe_cli` argument filtering, SHA-256 verification on Whisper model downloads, `0600` atomic config/secret writes, and `1,600+` passing Python & Rust unit tests.
