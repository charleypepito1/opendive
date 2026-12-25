# Area Context: `apps/`

## Owns
- `apps/overlay-tauri/` - two-window `tauri-nspanel` v2.1 HUD shell (`overlay-canvas` + `hud-pill`), Rust platform glue (macOS + Windows), and `ui/mock_player.html`.

## Critical Invariants
- Keep Rust + JS source files modular (`<=450` lines target; `scripts/check_sizes.py` enforces hard cap).
- Preserve single-instance tray behavior on Windows (`teardown_tray()` + mutex) and keep both Orb and Precision Rail themes intact unless explicitly requested to change a theme.
- Never hardcode personal paths, live keys, or fixed ports in frontend or Rust config.

## Fast Verification
```bash
cargo test --manifest-path apps/overlay-tauri/src-tauri/Cargo.toml
uv run python scripts/check_sizes.py
```
