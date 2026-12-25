# Contributing to OpenDive

Thanks for contributing to OpenDive! All contributions are licensed under the [Apache-2.0 License](LICENSE).

## Local Development Setup

```bash
git clone https://github.com/charleypepito1/opendive.git ~/opendive
cd ~/opendive
uv sync
```

### Verification Gates (Run Before Opening a PR)

Every pull request must pass the full Python and Rust gates cleanly:

```bash
# Single Python + schema + ratchet gate (ruff, pyright, pytest, check_sizes, check_licenses, schema sync)
make check

# Rust / Tauri overlay unit tests
cd apps/overlay-tauri/src-tauri && cargo test --lib
```

If you modify WebSocket protocol contracts under `packages/shared_protocol/`, regenerate the JSON Schema in the same commit:

```bash
make schema
```

## Non-Negotiable Engineering Invariants

Please review [AGENTS.md](AGENTS.md) before changing core subsystems. The mechanical gates enforce:

1. **Permissive Licenses Only:** Apache-2.0, MIT, and BSD dependencies and weights only (`scripts/check_licenses.py`). Never introduce GPL, AGPL, LGPL, CPML, CC-BY-NC dependencies, `torch`, `transformers`, `scipy`, or `kokoro-onnx`.
2. **Modularity:** Keep every source file `<= 450` lines target (hard fail `> 700` lines via `scripts/check_sizes.py`).
3. **Code > Model Safety:** Never weaken RED confirmation checks, Sensitive-App Blindfold, `<untrusted_ui_state>` escaping, `browser_run_code_unsafe` denial, or `127.0.0.1` bearer-token auth.
4. **Isolated Tests:** Unit tests must never touch the real `HOME` directory, real user configs, real network/model caches, or fixed ports (use temp dirs and `port=0`).
5. **Zero Secrets or Personal Data:** Never commit API keys, personal paths, personal chat logs, or raw audio/screen recordings.

## Pull Request Workflow

1. Fork or branch from `main` using a descriptive branch name (e.g. `fix/windows-refocus-guard`).
2. Add or update unit tests covering your fix or feature.
3. Run `make check` and `cargo test --lib` locally and verify zero regressions.
4. Fill out the PR template clearly, including how you verified your change.
