## Summary

- What changed and why?

## Verification

- [ ] `make check` passes locally (`ruff`, `pyright`, `pytest`, `check_sizes`, `check_licenses`, schema sync)
- [ ] `cd apps/overlay-tauri/src-tauri && cargo test --lib` passes locally (if Rust/UI touched)
- [ ] New or updated unit tests cover the change
- [ ] No new `> 450` line files, no non-permissive licenses, and no secrets or personal paths

## Notes for Reviewers

- Any platform-specific behavior (macOS / Windows / Linux) or screenshots if UI changed.
