# OpenDive Review Contract

## What counts as failure
- **Size or license regression:** Source file >450 lines (hard fail >700 via `scripts/check_sizes.py`), or adding `torch`, `transformers`, `scipy`, `kokoro-onnx`, AGPL, CPML, or CC-BY-NC deps/weights (`scripts/check_licenses.py`).
- **Audio / RSS / schema drift:** Breaking the Stage-1 pre-fork AEC3/HPF split, ORT single-thread no-arena settings, `<=750 MiB` RSS budget, or hand-editing `schemas/ws_events.schema.json` instead of running `make schema`.
- **Safety / OS regression:** Gating on raw `confidence` instead of `top1_prob` + `margin`, bypassing `risk_level` or Blindfold, enabling `browser_run_code_unsafe`, or leaking child processes past stdin-EOF.
- **Privacy / test isolation breach:** Committing keys, personal paths, or recordings, or writing tests that touch real `HOME`, real user configs, or fixed ports.
- **Stale prose or narration comments:** Leaving `.md` docs/comments contradicted by the diff, or adding comments that narrate *what* code does instead of non-obvious *why*.

## Review rules
1. Cite `file:line` evidence for every behavioral claim; verify directly in source, not prose.
2. Check sibling platforms (`macos.py`, `windows.py`, `linux.py`) and tiers for pattern-wide defects together.
3. Skip lockfiles, generated schemas, and checks already covered by `make check`.
4. Cap pure style or naming nits at 5; prioritize correctness, safety, latency, and regressions.
