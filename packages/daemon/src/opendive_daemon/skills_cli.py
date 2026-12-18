"""CLI handlers for `opendive skills list | inspect | rollback | freeze | reset`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from opendive_daemon.executor import EXIT_ERROR, EXIT_OK
from opendive_daemon.shadow_replay import FREEZE_MARKER_NAME, rollback_skill_revision
from opendive_router.bandit_router import ExperienceStore
from opendive_router.skill_schema import load_app_skill_toml


def default_skills_dir() -> Path:
    return Path.home() / ".config" / "opendive" / "skills"


def _add_common_subflags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--skills-dir", type=Path, default=argparse.SUPPRESS, help="Override skills directory.")
    p.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit JSON output.")


def register_skills_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register `opendive skills ...` onto the root CLI subparsers."""
    skills_p = subparsers.add_parser("skills", help="Inspect, freeze, roll back, or reset learned v3.5 skills.")
    skills_p.add_argument("--skills-dir", type=Path, default=None, help="Override skills directory.")
    skills_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    sub = skills_p.add_subparsers(dest="skills_cmd", required=True)

    _add_common_subflags(sub.add_parser("list", help="List learned skills and health metrics."))
    insp_p = sub.add_parser("inspect", help="Inspect a skill's metrics, TOML rule, and revisions.")
    insp_p.add_argument("skill_id", help="Skill ID (e.g. sk_discord_navigate_target_ctrl_k).")
    _add_common_subflags(insp_p)

    rb_p = sub.add_parser("rollback", help="Roll back the latest or specified skill revision.")
    rb_p.add_argument("rev", nargs="?", default=None, help="Numeric revision ID or skill_id.")
    rb_p.add_argument("--last", action="store_true", help="Roll back the most recent revision.")
    _add_common_subflags(rb_p)

    frz_p = sub.add_parser("freeze", help="Pause (or resume with --unfreeze) background skill promotions.")
    frz_p.add_argument("--unfreeze", action="store_true", help="Remove freeze lock and resume promotions.")
    _add_common_subflags(frz_p)

    _add_common_subflags(sub.add_parser("reset", help="Clear all learned skills, TOML files, and bandit/replay state."))


def _find_toml_rule(skills_dir: Path, skill_id: str) -> dict[str, Any] | None:
    apps_dir = skills_dir / "apps"
    if not apps_dir.exists():
        return None
    for path in sorted(apps_dir.glob("*.toml")):
        try:
            sf = load_app_skill_toml(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for rule in sf.rules:
            if rule.skill_id == skill_id:
                return {"toml_path": str(path), **rule.model_dump()}
    return None


def _emit(payload: dict[str, Any], text: str, *, as_json: bool) -> None:
    print(json.dumps(payload, indent=2) if as_json else text)


def run_skills_cli(args: argparse.Namespace) -> int:
    """Execute a parsed `opendive skills <cmd>` subcommand."""
    skills_dir = Path(args.skills_dir) if getattr(args, "skills_dir", None) is not None else default_skills_dir()
    as_json, cmd = bool(getattr(args, "as_json", False)), str(getattr(args, "skills_cmd", ""))
    db_path, freeze_path = skills_dir / "experience.sqlite3", skills_dir / FREEZE_MARKER_NAME

    if cmd == "freeze":
        skills_dir.mkdir(parents=True, exist_ok=True)
        if bool(getattr(args, "unfreeze", False)):
            freeze_path.unlink(missing_ok=True)
            _emit({"frozen": False, "skills_dir": str(skills_dir)}, "Skills learning UNFROZEN.", as_json=as_json)
        else:
            freeze_path.write_text(json.dumps({"frozen": True, "frozen_at": int(time.time())}) + "\n", encoding="utf-8")
            _emit({"frozen": True, "skills_dir": str(skills_dir)}, "Skills learning FROZEN.", as_json=as_json)
        return EXIT_OK

    if cmd == "reset":
        removed = 0
        if (apps_dir := skills_dir / "apps").exists():
            for path in apps_dir.glob("*.toml"):
                path.unlink(missing_ok=True)
                removed += 1
        for extra in (skills_dir / "aliases.toml", freeze_path):
            if extra.exists():
                extra.unlink(missing_ok=True)
                removed += 1
        with ExperienceStore(db_path) as store:
            for table in ("skill_metrics", "skill_revisions", "bandit_arms", "shadow_episodes"):
                store._conn.execute(f"DELETE FROM {table}")
            store._conn.commit()
        _emit({"reset": True, "removed_files": removed, "skills_dir": str(skills_dir)}, f"Reset skills store ({removed} file(s) removed).", as_json=as_json)
        return EXIT_OK

    with ExperienceStore(db_path) as store:
        conn = store._conn
        if cmd == "list":
            rows = conn.execute(
                "SELECT skill_id, app_id, etld_plus_1, intent_verb, status, source_provenance, "
                "helped_total, hurt_total, token_cost FROM skill_metrics ORDER BY last_used_at DESC, skill_id ASC"
            ).fetchall()
            skills, frozen = [dict(r) for r in rows], freeze_path.exists()
            lines = [f"Skills ({len(skills)}) [frozen={frozen}]:"] + [
                f"  {s['skill_id']} [{s['status']}] app={s['app_id']} etld={s['etld_plus_1'] or '-'} verb={s['intent_verb']}"
                for s in skills
            ]
            _emit({"frozen": frozen, "count": len(skills), "skills": skills}, "\n".join(lines), as_json=as_json)
            return EXIT_OK

        if cmd == "inspect":
            sid = str(args.skill_id)
            if (row := conn.execute("SELECT * FROM skill_metrics WHERE skill_id=?", (sid,)).fetchone()) is None:
                print(f"Skill not found: {sid}", file=sys.stderr)
                return EXIT_ERROR
            revs = [
                dict(r) for r in conn.execute(
                    "SELECT revision_id, toml_path, sha256_after, reason, created_at FROM skill_revisions WHERE skill_id=? ORDER BY revision_id DESC",
                    (sid,),
                ).fetchall()
            ]
            _emit(
                {"metrics": dict(row), "rule": _find_toml_rule(skills_dir, sid), "revisions": revs},
                f"Skill {sid} [{row['status']}] app={row['app_id']} verb={row['intent_verb']} revisions={len(revs)}",
                as_json=as_json,
            )
            return EXIT_OK

        if cmd == "rollback":
            use_last, raw_rev = bool(getattr(args, "last", False)), getattr(args, "rev", None)
            if use_last == (raw_rev is not None):
                print("Specify either --last or a revision/skill ID.", file=sys.stderr)
                return EXIT_ERROR
            rev_id = int(raw_rev) if (raw_rev is not None and str(raw_rev).isdigit()) else None
            sid_arg = None if (use_last or rev_id is not None) else str(raw_rev)
            try:
                res = rollback_skill_revision(store, skills_dir, skill_id=sid_arg, revision_id=rev_id)
            except (KeyError, ValueError, OSError) as exc:
                print(f"Rollback failed: {exc}", file=sys.stderr)
                return EXIT_ERROR
            payload = {
                "revision_id": res.revision_id, "skill_id": res.skill_id, "toml_path": str(res.toml_path),
                "restored_sha256": res.restored_sha256, "file_removed": res.file_removed, "status": res.status.value,
            }
            _emit(payload, f"Rolled back revision {res.revision_id} ({res.skill_id})", as_json=as_json)
            return EXIT_OK

    return EXIT_ERROR


__all__ = ["default_skills_dir", "register_skills_subparser", "run_skills_cli"]
