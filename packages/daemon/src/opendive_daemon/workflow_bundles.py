"""Exportable, shareable Zero-Token Workflow Bundles (``opendive workflows`` CLI).

Allows users to export learned zero-token deterministic workflows into clean, secret-scrubbed
portable JSON bundles and import shared bundles for Day-1 0-token execution without needing
a cloud discovery run first. Every imported step is strictly re-validated by ``CompiledWorkflow``
(CaMeL anti-poisoning, BLOCKED_CHORDS, DENY_TEXT, and non-destructive RED rejection).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from opendive_daemon.workflow_compiler import CompiledStep, CompiledWorkflow, WorkflowStore
from opendive_router.structured_router import scrub_secrets

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HOME_PATH_RE = re.compile(r"(?:/Users/[^/\s]+|/home/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+)")


def _sanitize_portable_text(text: str) -> str:
    """Scrub secrets, emails, and personal OS home paths before exporting a shared bundle."""
    cleaned = scrub_secrets(text or "")
    cleaned = _EMAIL_RE.sub("<email>", cleaned)
    return _HOME_PATH_RE.sub("~", cleaned)


def _sanitize_workflow_for_export(wf: CompiledWorkflow) -> CompiledWorkflow:
    clean_steps = tuple(
        CompiledStep(
            action=st.action,
            target=_sanitize_portable_text(st.target),
            value=_sanitize_portable_text(st.value),
            submit=st.submit,
            rel_x=st.rel_x,
            rel_y=st.rel_y,
            wait_ms=st.wait_ms,
        )
        for st in wf.steps
    )
    return CompiledWorkflow(
        workflow_id=wf.workflow_id,
        template=_sanitize_portable_text(wf.template),
        param_name=wf.param_name,
        app_scope=_sanitize_portable_text(wf.app_scope),
        etld_scope=_sanitize_portable_text(wf.etld_scope),
        steps=clean_steps,
        verified_runs=1,
        replay_hits=0,
        consecutive_failures=0,
    )


class WorkflowBundle(BaseModel):
    """Portable, shareable zero-token OpenDive workflow bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_version: Literal["1.0"] = "1.0"
    name: str = Field(default="opendive-zero-token-bundle", min_length=1, max_length=120)
    description: str = Field(default="Shareable zero-token OpenDive desktop workflows.", max_length=400)
    zero_token: Literal[True] = True
    workflows: tuple[CompiledWorkflow, ...] = Field(default=(), max_length=128)


def export_workflow_bundle(
    store: WorkflowStore,
    out_path: Path,
    *,
    workflow_ids: set[str] | None = None,
    name: str = "opendive-zero-token-bundle",
    description: str = "Shareable zero-token OpenDive desktop workflows.",
) -> WorkflowBundle:
    """Export active compiled workflows from ``store`` into a secret-scrubbed JSON bundle."""
    items = [
        _sanitize_workflow_for_export(wf)
        for wf in store.list_workflows()
        if workflow_ids is None or wf.workflow_id in workflow_ids
    ]
    bundle = WorkflowBundle(
        name=_sanitize_portable_text(name),
        description=_sanitize_portable_text(description),
        workflows=tuple(items),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(bundle.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return bundle


def import_workflow_bundle(store: WorkflowStore, bundle_path: Path) -> list[CompiledWorkflow]:
    """Strictly validate and import every workflow from a JSON bundle into ``store``."""
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle = WorkflowBundle.model_validate(raw)
    imported: list[CompiledWorkflow] = []
    for wf in bundle.workflows:
        clean = CompiledWorkflow(
            workflow_id=wf.workflow_id,
            template=wf.template,
            param_name=wf.param_name,
            app_scope=wf.app_scope,
            etld_scope=wf.etld_scope,
            steps=wf.steps,
            verified_runs=max(1, wf.verified_runs),
            replay_hits=0,
            consecutive_failures=0,
        )
        store.save_workflow(clean)
        imported.append(clean)
    return imported


def register_workflows_subparser(subparsers: Any) -> None:
    """Register ``opendive workflows`` subcommands on the root CLI parser."""
    wf_p = subparsers.add_parser(
        "workflows",
        help="List, export, import, or remove zero-token compiled desktop workflow bundles.",
    )
    wf_p.add_argument("--store", type=Path, default=None, help="Override compiled workflows JSON path.")
    wf_sub = wf_p.add_subparsers(dest="wf_cmd", required=True)

    list_p = wf_sub.add_parser("list", help="List compiled zero-token workflows.")
    list_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    exp_p = wf_sub.add_parser("export", help="Export compiled workflows to a shareable JSON bundle.")
    exp_p.add_argument("output", type=Path, help="Output bundle path (e.g. my-flows.opendive.json).")
    exp_p.add_argument("--name", default="opendive-zero-token-bundle", help="Bundle display name.")
    exp_p.add_argument("--description", default="Shareable zero-token OpenDive desktop workflows.", help="Bundle description.")
    exp_p.add_argument("--id", action="append", dest="workflow_ids", default=None, help="Specific workflow_id(s) to export.")

    imp_p = wf_sub.add_parser("import", help="Validate and import a shared zero-token workflow bundle.")
    imp_p.add_argument("bundle", type=Path, help="Path to .opendive.json bundle file.")

    rm_p = wf_sub.add_parser("remove", help="Delete one compiled workflow by workflow_id.")
    rm_p.add_argument("workflow_id", help="Workflow ID to remove (e.g. cwf_...).")


def run_workflows_cli(args: argparse.Namespace) -> int:
    """Execute ``opendive workflows`` CLI subcommands."""
    store = WorkflowStore(path=args.store)
    if args.wf_cmd == "list":
        items = store.list_workflows()
        if getattr(args, "as_json", False):
            print(json.dumps([w.model_dump(mode="json") for w in items], indent=2))
        elif not items:
            print("No compiled zero-token workflows yet. Run a multi-step task once or import a bundle.")
        else:
            for wf in items:
                print(f"{wf.workflow_id}  ({len(wf.steps)} steps, {wf.replay_hits} zero-token replays)  {wf.template}")
        return 0

    if args.wf_cmd == "export":
        ids = set(args.workflow_ids) if args.workflow_ids else None
        bundle = export_workflow_bundle(
            store, args.output, workflow_ids=ids, name=args.name, description=args.description,
        )
        print(f"Exported {len(bundle.workflows)} zero-token workflow(s) to {args.output}")
        return 0

    if args.wf_cmd == "import":
        try:
            imported = import_workflow_bundle(store, args.bundle)
        except Exception as exc:
            print(f"Bundle import rejected: {exc}")
            return 1
        print(f"Imported {len(imported)} zero-token workflow(s) from {args.bundle}")
        return 0

    if args.wf_cmd == "remove":
        removed = store.delete_workflow(args.workflow_id)
        print(f"Removed {args.workflow_id}" if removed else f"Workflow not found: {args.workflow_id}")
        return 0 if removed else 1

    return 1


__all__ = [
    "WorkflowBundle",
    "export_workflow_bundle",
    "import_workflow_bundle",
    "register_workflows_subparser",
    "run_workflows_cli",
]
