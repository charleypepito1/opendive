"""Deterministic JSON Schema exporter and drift checker for WsEnvelope v1.0.

Usage:
    python -m opendive_protocol.export_schema --output schemas/ws_events.schema.json
    python -m opendive_protocol.export_schema --check schemas/ws_events.schema.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any

from opendive_protocol.events import WsEnvelope

SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID = "https://opendive.dev/schemas/ws_events.v1.schema.json"
SCHEMA_TITLE = "OpenDive WebSocket Event Envelope v1.0"


def generate_ws_schema() -> dict[str, Any]:
    """Generate the canonical JSON Schema dictionary for `WsEnvelope`."""
    schema = WsEnvelope.model_json_schema()
    schema["$schema"] = SCHEMA_DRAFT
    schema["$id"] = SCHEMA_ID
    schema["title"] = SCHEMA_TITLE

    # Ensure wire-level discriminators and protocol_version are required in JSON Schema
    # (matching Pydantic discriminated-union validation even when Python fields carry defaults).
    root_required = list(schema.get("required", []))
    if "protocol_version" not in root_required:
        root_required.insert(0, "protocol_version")
    schema["required"] = root_required

    defs = schema.get("$defs", {})
    event_mapping = schema.get("properties", {}).get("event", {}).get("discriminator", {}).get("mapping", {})
    for ref in event_mapping.values():
        def_name = ref.rsplit("/", 1)[-1]
        event_def = defs.get(def_name)
        if isinstance(event_def, dict):
            req = list(event_def.get("required", []))
            if "type" not in req:
                req.insert(0, "type")
            event_def["required"] = req

    return schema


def render_ws_schema_json() -> str:
    """Serialize `WsEnvelope` JSON Schema deterministically with sorted keys."""
    return json.dumps(generate_ws_schema(), indent=2, sort_keys=True) + "\n"


def _write_schema(path: Path) -> int:
    rendered = render_ws_schema_json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
    print(f"export_schema: wrote {path} ({len(rendered)} bytes)")
    return 0


def _check_schema(path: Path) -> int:
    expected = render_ws_schema_json()
    if not path.exists():
        print(
            f"export_schema: FAIL — {path} does not exist. Run `make schema` to generate it.",
            file=sys.stderr,
        )
        return 1

    actual = path.read_text(encoding="utf-8")
    if actual == expected:
        print(f"export_schema: OK ({path} matches WsEnvelope v1.0)")
        return 0

    diff = list(
        difflib.unified_diff(
            actual.splitlines(keepends=True),
            expected.splitlines(keepends=True),
            fromfile=str(path),
            tofile="generated(WsEnvelope)",
            n=2,
        )
    )
    preview = "".join(diff[:40])
    print(
        f"export_schema: FAIL — {path} is out of sync with opendive_protocol.events.\n"
        f"Run `make schema` to regenerate.\n{preview}",
        file=sys.stderr,
    )
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m opendive_protocol.export_schema",
        description="Export or verify the OpenDive WebSocket v1.0 JSON Schema.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--output",
        type=Path,
        help="Write deterministic sorted JSON Schema to this path.",
    )
    group.add_argument(
        "--check",
        type=Path,
        help="Exit 0 iff this path matches the generated JSON Schema exactly.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output is not None:
        return _write_schema(args.output)
    return _check_schema(args.check)


if __name__ == "__main__":
    raise SystemExit(main())
