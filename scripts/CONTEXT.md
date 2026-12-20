# Area Context: `scripts/`

## Owns
- SHA256-pinned `download_models.py`, mechanical ratchets (`check_sizes.py`, `check_licenses.py`), `macos_self_sign.sh`, and Windows launch/rebuild scripts (`launch_opendive.ps1`).

## Critical Invariants
- Keep ratchets deterministic and fail-closed: `check_sizes.py` enforces file-size caps and `check_licenses.py` blocks non-permissive deps (`torch`, `transformers`, `scipy`, `kokoro-onnx`, AGPL/CPML/CC-BY-NC).
- Pin every downloaded model artifact by SHA256; never add unverified remote downloads or plaintext secrets.
- Cross-platform scripts must not assume macOS-only tools inside Windows `.ps1` helpers.

## Fast Verification
```bash
make ratchets
uv run ruff check scripts
```
