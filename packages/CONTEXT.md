# Area Context: `packages/`

## Owns
- Python 3.12+ workspace packages: `shared_protocol/` (Pydantic v2 contracts), `os_adapters/` (`macos.py`, `windows.py`, `linux.py`, `app_index.py`), `audio_engine/`, `router_safety/`, `mcp_agents/`, and `daemon/`.

## Critical Invariants
- **Strict deps & sizes:** `<=450` lines target (`>700` hard fail); zero `torch`, `transformers`, `scipy`, `kokoro-onnx`, or non-permissive licenses.
- **Audio & ORT:** Preserve Stage-1 pre-fork `pywebrtc_audio` AEC3/HPF split (NS+AGC2 in Branch B only) and ORT `intra_op_num_threads=1, inter_op_num_threads=1, enable_cpu_mem_arena=False`.
- **Safety & lifecycle:** Gate System-1 on `top1_prob` + `margin`, evaluate `risk_level` independently of `other_or_unclear`, enforce Blindfold, and spawn subprocesses with `start_new_session=True` + `os.killpg` on stdin-EOF.
- **Schema sync:** Never hand-edit `schemas/ws_events.schema.json`; regenerate via `make schema` after changing `shared_protocol/`.

## Fast Verification
```bash
make lint && make typecheck && make ratchets
uv run pytest tests/<matching_test>.py
```
