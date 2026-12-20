# Area Context: `tests/`

## Owns
- Isolated Python unit tests, fixtures, and evaluation harness covering protocol, OS adapters, audio engine, router/safety, MCP agents, and daemon lifecycle.

## Critical Invariants
- **Strict isolation:** Tests must never touch real `HOME`, real user configs (`~/.config/opendive`), live recordings, or fixed ports — isolate `HOME` / `OPENDIVE_CACHE_DIR` with temp dirs and bind ephemeral `port=0`.
- **No silent fallbacks:** Exercise failure paths (red confirmation, blindfold, 401/403, stdin-EOF orphan cleanup) and assert exact errors.

## Fast Verification
```bash
make test
# Single targeted test file:
uv run pytest tests/<file>.py
```
