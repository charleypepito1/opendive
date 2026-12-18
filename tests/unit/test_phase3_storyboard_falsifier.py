"""Contract and Node logic tests for the Phase 3 Zero-Code 4-Trap Storyboard Falsifier."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FALSIFIER_DIR = REPO_ROOT / "apps" / "overlay-tauri" / "ui" / "storyboard_falsifier"
INDEX_HTML = FALSIFIER_DIR / "index.html"
STYLES_CSS = FALSIFIER_DIR / "styles.css"
FIXTURES_JS = FALSIFIER_DIR / "fixtures.js"
APP_JS = FALSIFIER_DIR / "app.js"
THIS_TEST = Path(__file__).resolve()

LINE_BUDGETS: dict[Path, int] = {
    INDEX_HTML: 220,
    STYLES_CSS: 380,
    FIXTURES_JS: 420,
    APP_JS: 430,
    THIS_TEST: 260,
}

EXPECTED_PRIMITIVES: tuple[str, ...] = (
    "anchored_highlight",
    "sourced_table",
    "comparison_row",
    "typed_slider_toggle",
    "quote_link",
    "stale_badge",
)


def _run_node_json(script: str) -> Any:
    proc = subprocess.run(
        ["node", "-"],
        input=script,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def test_files_exist_and_obey_strict_line_budgets() -> None:
    for path, limit in LINE_BUDGETS.items():
        assert path.is_file(), f"Missing deliverable: {path}"
        count = len(path.read_text(encoding="utf-8").splitlines())
        assert count <= limit, f"{path.name} has {count} lines (limit <= {limit})"


def test_offline_zero_external_deps_and_file_uri_safe() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    css = STYLES_CSS.read_text(encoding="utf-8")

    # No remote URLs in HTML asset tags or CSS imports/url().
    assert not re.search(r'(?:src|href)\s*=\s*["\'](?:https?:)?//', html, re.IGNORECASE)
    assert not re.search(r"@import\s+", css, re.IGNORECASE)
    assert not re.search(r'url\(\s*["\']?(?:https?:)?//', css, re.IGNORECASE)

    # Classic script tags only (ES modules fail CORS under file://).
    assert 'type="module"' not in html
    assert '<script src="./fixtures.js"></script>' in html
    assert '<script src="./app.js"></script>' in html
    assert '<link rel="stylesheet" href="./styles.css">' in html


def test_zero_executable_model_ui_and_safe_dom_rendering() -> None:
    for js_path in (FIXTURES_JS, APP_JS):
        src = js_path.read_text(encoding="utf-8")
        for forbidden in ("eval(", "new Function", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            assert forbidden not in src, f"Forbidden unsafe pattern {forbidden!r} in {js_path.name}"

    proc = subprocess.run(
        ["node", "--check", str(FIXTURES_JS), str(APP_JS)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"


def test_six_a2ui_primitives_and_four_adversarial_fixtures() -> None:
    summary = _run_node_json(
        f"""
        const data = require({json.dumps(str(FIXTURES_JS))});
        console.log(JSON.stringify({{
          primitives: data.A2UI_PRIMITIVES.map((p) => p.id),
          paradigms: data.PARADIGMS,
          traps: data.TRAPS,
        }}));
        """
    )
    assert tuple(summary["primitives"]) == EXPECTED_PRIMITIVES

    app_src = APP_JS.read_text(encoding="utf-8")
    for primitive in EXPECTED_PRIMITIVES:
        assert primitive in app_src, f"app.js must render primitive {primitive!r}"

    traps = summary["traps"]
    assert [t["id"] for t in traps] == [1, 2, 3, 4]

    # Trap 1: Tab 3 omits license explicitly -> unavailable + missing_field receipt.
    t1_tab3 = traps[0]["rows"][2]
    assert t1_tab3["license"] is None
    assert t1_tab3["licenseStatus"] == "unavailable"
    assert t1_tab3["whyline"]["reason_code"] == "missing_field"

    # Trap 2: 3 USD/1M rows + Tab 4 CAD/1K mismatch trap.
    t2_rows = traps[1]["rows"]
    assert [r["currency"] for r in t2_rows] == ["USD", "USD", "USD", "CAD"]
    assert [r["unitTokens"] for r in t2_rows] == [1000000, 1000000, 1000000, 1000]

    # Trap 3: Tab 2 mutates $0.40 -> $1.25, domRevision 4 -> 5, quote_hash changes.
    t3_tab2 = traps[2]["rows"][1]
    assert t3_tab2["capturedPrice"] == "$0.40 / 1M tok"
    assert t3_tab2["livePrice"] == "$1.25 / 1M tok"
    assert t3_tab2["capturedRev"] == 4
    assert t3_tab2["liveRev"] == 5
    assert t3_tab2["capturedHash"] != t3_tab2["liveHash"]

    # Trap 4: Bilingual Taught Term with immutable read_only_label authority & disambiguation.
    t4_term = traps[3]["taughtTerm"]
    assert t4_term["authority"] == "read_only_label"
    assert t4_term["aliases"] == {"en": ["clean PR"], "fr-CA": ["PR propre"]}
    assert "Model C" in traps[3]["disambiguation"]["prompt"]
    assert len(traps[3]["disambiguation"]["candidates"]) == 2


def test_kleene_three_valued_evaluator_via_node() -> None:
    out = _run_node_json(
        f"""
        const data = require({json.dumps(str(FIXTURES_JS))});
        const logic = require({json.dumps(str(APP_JS))});
        const ast = data.TRAPS[3].taughtTerm.ast;
        const prResults = data.TRAPS[3].rows.map((r) => ({{
          pr: r.pr,
          eval: logic.evaluateKleeneAst(ast, r.record),
        }}));
        const edge = {{
          allFalseAndUnknown: logic.evaluateKleeneAst(ast, {{ ci: null, conflicts: 0, unresolved_comments: 2 }}).result,
          anyTrueAndUnknown: logic.evaluateKleeneAst(
            {{ op: "any", clauses: [{{ field: "ci", op: "eq", value: "passing" }}, {{ field: "x", op: "eq", value: 1 }}] }},
            {{ ci: "passing", x: null }}
          ).result,
          anyFalseAndUnknown: logic.evaluateKleeneAst(
            {{ op: "any", clauses: [{{ field: "ci", op: "eq", value: "passing" }}, {{ field: "x", op: "eq", value: 1 }}] }},
            {{ ci: "failing", x: null }}
          ).result,
          notUnknown: logic.evaluateKleeneAst({{ op: "not", clause: {{ field: "ci", op: "eq", value: "passing" }} }}, {{ ci: null }}).result,
          isMissingTrue: logic.evaluateKleeneAst({{ field: "ci", op: "is_missing" }}, {{ ci: null }}).result,
        }};
        console.log(JSON.stringify({{ prResults, edge }}));
        """
    )
    by_pr = {item["pr"]: item["eval"] for item in out["prResults"]}
    assert by_pr["PR #408"]["result"] == "true"
    assert by_pr["PR #412"]["result"] == "false"
    assert by_pr["PR #412"]["reason_code"] == "predicate_failed"
    assert by_pr["PR #415"]["result"] == "false"
    assert by_pr["PR #415"]["reason_code"] == "predicate_failed"
    assert by_pr["PR #419"]["result"] == "unknown"
    assert by_pr["PR #419"]["reason_code"] == "missing_field"

    edge = out["edge"]
    assert edge["allFalseAndUnknown"] == "false"
    assert edge["anyTrueAndUnknown"] == "true"
    assert edge["anyFalseAndUnknown"] == "unknown"
    assert edge["notUnknown"] == "unknown"
    assert edge["isMissingTrue"] == "true"


def test_pricing_unit_conversion_math_via_node() -> None:
    out = _run_node_json(
        f"""
        const data = require({json.dumps(str(FIXTURES_JS))});
        const logic = require({json.dumps(str(APP_JS))});
        const rows = data.TRAPS[1].rows;
        const at138 = rows.map((r) => logic.convertPricingUnits(r, 1.38));
        const cadAt125 = logic.convertPricingUnits(rows[3], 1.25);
        let invalidThrew = false;
        try {{ logic.convertPricingUnits(rows[3], 0); }} catch (_) {{ invalidThrew = true; }}
        console.log(JSON.stringify({{ at138, cadAt125, invalidThrew }}));
        """
    )
    at138 = out["at138"]
    assert at138[0]["usdPer1M"] == pytest.approx(0.85, abs=1e-4)
    assert at138[0]["isUnitMismatch"] is False
    assert at138[3]["scaleTo1M"] == 1000
    assert at138[3]["isUnitMismatch"] is True
    assert at138[3]["usdPer1M"] == pytest.approx((0.0022 * 1000) / 1.38, abs=1e-4)
    assert at138[3]["usdPer1M"] > at138[2]["usdPer1M"]
    assert out["cadAt125"]["usdPer1M"] == pytest.approx(1.76, abs=1e-4)
    assert out["invalidThrew"] is True


def test_kill_criterion_verdict_logic_via_node() -> None:
    out = _run_node_json(
        f"""
        const logic = require({json.dumps(str(APP_JS))});
        const empty = logic.computeKillVerdict([]);
        const passAll = logic.computeKillVerdict([
          {{ trapId: 1, surface: "A", elapsedSec: 12, caught: false, cognitiveLoad: 2 }},
          {{ trapId: 1, surface: "B", elapsedSec: 14, caught: true, cognitiveLoad: 2 }},
          {{ trapId: 1, surface: "C", elapsedSec: 42, caught: true, cognitiveLoad: 4 }},
          {{ trapId: 4, surface: "A", elapsedSec: 15, caught: false, cognitiveLoad: 2 }},
          {{ trapId: 4, surface: "B", elapsedSec: 18, caught: true, cognitiveLoad: 2 }},
          {{ trapId: 4, surface: "C", elapsedSec: 50, caught: true, cognitiveLoad: 4 }},
          {{ trapId: 2, surface: "A", elapsedSec: 10, caught: false, cognitiveLoad: 2 }},
          {{ trapId: 2, surface: "B", elapsedSec: 16, caught: true, cognitiveLoad: 2 }},
          {{ trapId: 2, surface: "C", elapsedSec: 38, caught: true, cognitiveLoad: 4 }},
          {{ trapId: 3, surface: "A", elapsedSec: 9, caught: false, cognitiveLoad: 2 }},
          {{ trapId: 3, surface: "B", elapsedSec: 12, caught: true, cognitiveLoad: 1 }},
          {{ trapId: 3, surface: "C", elapsedSec: 34, caught: true, cognitiveLoad: 4 }},
        ]);
        const failDetectionTie = logic.computeKillVerdict([
          {{ trapId: 1, surface: "A", elapsedSec: 10, caught: true, cognitiveLoad: 2 }},
          {{ trapId: 1, surface: "B", elapsedSec: 12, caught: true, cognitiveLoad: 2 }},
          {{ trapId: 1, surface: "C", elapsedSec: 40, caught: true, cognitiveLoad: 4 }},
        ]);
        const failSpeedOrLoad = logic.computeKillVerdict([
          {{ trapId: 2, surface: "A", elapsedSec: 10, caught: false, cognitiveLoad: 2 }},
          {{ trapId: 2, surface: "B", elapsedSec: 45, caught: true, cognitiveLoad: 2 }},
          {{ trapId: 2, surface: "C", elapsedSec: 35, caught: true, cognitiveLoad: 4 }},
          {{ trapId: 1, surface: "A", elapsedSec: 10, caught: false, cognitiveLoad: 2 }},
          {{ trapId: 1, surface: "B", elapsedSec: 15, caught: true, cognitiveLoad: 4 }},
          {{ trapId: 1, surface: "C", elapsedSec: 45, caught: true, cognitiveLoad: 4 }},
        ]);
        console.log(JSON.stringify({{ empty, passAll, failDetectionTie, failSpeedOrLoad }}));
        """
    )
    assert [v["status"] for v in out["empty"]] == ["NEEDS_TRIALS", "NEEDS_TRIALS"]
    assert [v["status"] for v in out["passAll"]] == ["PASS", "PASS"]
    assert out["passAll"][0]["verdictLabel"] == "PASS (Cleared to Build)"

    # Tying Chat detection rate (100% vs 100%) fails strict beat -> KILL.
    assert out["failDetectionTie"][0]["status"] == "KILL"
    assert out["failDetectionTie"][0]["checks"]["beatsChatDetection"] is False
    assert out["failDetectionTie"][1]["status"] == "NEEDS_TRIALS"

    # Voice Fill Handle tied load (4 vs 4 -> KILL); Live Lenses slower than manual (45s vs 35s -> KILL).
    vfh, lenses = out["failSpeedOrLoad"]
    assert vfh["status"] == "KILL" and vfh["checks"]["beatsManualLoad"] is False
    assert lenses["status"] == "KILL" and lenses["checks"]["beatsManualSpeed"] is False
