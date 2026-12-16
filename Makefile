.PHONY: sync schema check lint typecheck test ratchets clean

UV := uv

sync:
	$(UV) sync

schema:
	$(UV) run python -m opendive_protocol.export_schema --output schemas/ws_events.schema.json

lint:
	$(UV) run ruff check packages scripts tests

typecheck:
	$(UV) run pyright

test:
	$(UV) run pytest

ratchets:
	$(UV) run python scripts/check_sizes.py
	$(UV) run python scripts/check_licenses.py
	$(UV) run python -m opendive_protocol.export_schema --check schemas/ws_events.schema.json

check: lint typecheck test ratchets

clean:
	rm -rf .pytest_cache .ruff_cache
