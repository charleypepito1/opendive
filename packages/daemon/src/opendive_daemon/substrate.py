"""Track 7 Shared Substrate: Sourced Records, Kleene Taught Terms, 6-Primitive A2UI, Inert Capsules & Whyline."""

from __future__ import annotations

import hashlib
import json
import operator
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from opendive_daemon.verification import sanitize_evidence_fields
from opendive_protocol.events import QaAnswerEvent, SurfaceCardEvent

KleeneValue = Literal["true", "false", "unknown"]
CellStatus = Literal["verified", "unavailable", "stale"]
PredicateOp = Literal["eq", "neq", "lt", "lte", "gt", "gte", "contains", "is_missing"]
NodeOp = Literal["all", "any", "not"]

_CMP_OPS: dict[str, Callable[[Any, Any], bool]] = {"lt": operator.lt, "lte": operator.le, "gt": operator.gt, "gte": operator.ge}
_HTML_OR_XSS_RE = re.compile(r"(?:<\s*/?\s*[a-zA-Z][a-zA-Z0-9-]*\b|javascript\s*:|vbscript\s*:|data\s*:\s*text/html|\bon[a-z]+\s*=)", re.I)
_CAPSULE_EXEC_RE = re.compile(r"(?:<\s*/?\s*script\b|javascript\s*:|\beval\s*\(|\bexec\s*\(|\bFunction\s*\(|__import__\s*\(|os\.system\s*\(|subprocess\.|\bon[a-z]+\s*=)", re.I)
_CAPSULE_SECRET_RE = re.compile(r"(?:\bAuthorization\s*:|\bBearer\s+[A-Za-z0-9._-]{8,}|\bSet-Cookie\s*:|\bCookie\s*:|\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{16,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}))", re.I)
_CAPSULE_FORBIDDEN_KEYS: frozenset[str] = frozenset({
    "actions", "steps", "cookie", "cookies", "token", "tokens", "access_token", "refresh_token",
    "session_token", "authorization", "headers", "api_key", "secret", "password", "passwd", "script", "code", "executable", "replay",
})
_WHYLINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^why\s+(?:didn'?t|did\s+not)\s+(?:it|that|you)\b"),
    re.compile(r"^why\s+did\s+(?:it|that|you)\s+(?:stop|fail|abort|pause|hold|block|refuse)\b"),
    re.compile(r"^pourquoi\s+(?:ca|cela|il|tu)\s+(?:n'?a|a|as|s'?est|est)?\s*(?:pas\s+)?(?:marche|arrete|clique|bloque|echoue)\b"),
    re.compile(r"^pourquoi\s+t'?as\s+(?:arrete|pas\b)"),
    re.compile(r"^pourquoi\s+ca\s+(?:marche|fonctionne)\s+pas\b"),
)


class StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

def compute_quote_hash(quote: str) -> str:
    return hashlib.sha256(quote.strip().encode("utf-8")).hexdigest()[:16]

def _scan_tree(value: Any, *, check_str: Callable[[str, str], None], forbidden_keys: frozenset[str] = frozenset(), path: str = "root") -> None:
    if isinstance(value, str):
        check_str(value, path)
    elif isinstance(value, Mapping):
        for k, v in value.items():
            ks = str(k)
            if forbidden_keys and ks.strip().lower() in forbidden_keys:
                raise ValueError(f"Rejected forbidden field {k!r} at {path}")
            check_str(ks, f"{path}.<key>")
            _scan_tree(v, check_str=check_str, forbidden_keys=forbidden_keys, path=f"{path}.{ks}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _scan_tree(item, check_str=check_str, forbidden_keys=forbidden_keys, path=f"{path}[{i}]")

def _check_xss_str(text: str, path: str) -> None:
    if _HTML_OR_XSS_RE.search(text):
        raise ValueError(f"Rejected unsafe HTML/script content at {path}")

def _check_capsule_str(text: str, path: str) -> None:
    if _CAPSULE_EXEC_RE.search(text):
        raise ValueError(f"Capsule rejected: executable code detected at {path}")
    if _CAPSULE_SECRET_RE.search(text):
        raise ValueError(f"Capsule rejected: credential/cookie/token detected at {path}")


class SourceRef(StrictFrozenModel):
    tab_id: str
    document_id: str
    origin: str
    href: str
    quote: str
    quote_hash: str
    captured_at_ms: int = Field(ge=0)

class SourcedCell(StrictFrozenModel):
    field: str
    value: Any = None
    status: CellStatus = "verified"
    source_ref: SourceRef | None = None
    original_unit: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _enforce_explicit_unavailable(self) -> SourcedCell:
        is_blank = self.value is None or (isinstance(self.value, str) and not self.value.strip())
        if is_blank and self.status != "unavailable":
            raise ValueError(f"SourcedCell '{self.field}' with missing/blank value must have status='unavailable'")
        if self.status == "unavailable" and not is_blank:
            raise ValueError(f"SourcedCell '{self.field}' with status='unavailable' must not carry a guessed value")
        return self

class SourcedRecord(StrictFrozenModel):
    record_id: str
    title: str
    cells: list[SourcedCell] = Field(default_factory=list)

    def cell_map(self) -> dict[str, SourcedCell]:
        return {cell.field: cell for cell in self.cells}

    def verified_fields(self) -> dict[str, Any]:
        return {c.field: c.value for c in self.cells if c.status == "verified" and c.value is not None}


class PredicateAtom(StrictFrozenModel):
    field: str
    op: PredicateOp
    value: Any = None

class PredicateNode(StrictFrozenModel):
    op: NodeOp
    children: list[PredicateAtom | PredicateNode]

    @model_validator(mode="after")
    def _validate_arity(self) -> PredicateNode:
        if self.op == "not" and len(self.children) != 1:
            raise ValueError("'not' PredicateNode requires exactly 1 child")
        return self

PredicateNode.model_rebuild()

def _lookup_field(fields: Mapping[str, Any] | SourcedRecord, name: str) -> tuple[bool, Any]:
    raw: Any = fields.cell_map().get(name) if isinstance(fields, SourcedRecord) else fields.get(name)
    if isinstance(raw, SourcedCell):
        return (True, raw.value) if (raw.status == "verified" and raw.value is not None) else (False, None)
    if (isinstance(fields, Mapping) and name not in fields) or raw is None or (isinstance(raw, str) and not raw.strip()):
        return (False, None)
    return (True, raw)

def _eval_atom(atom: PredicateAtom, fields: Mapping[str, Any] | SourcedRecord) -> KleeneValue:
    present, val = _lookup_field(fields, atom.field)
    if atom.op == "is_missing":
        return "true" if ((not present) == (True if atom.value is None else bool(atom.value))) else "false"
    if not present:
        return "unknown"
    target = atom.value
    if atom.op in ("eq", "neq"):
        return "true" if ((val == target) if atom.op == "eq" else (val != target)) else "false"
    if atom.op == "contains":
        if isinstance(val, str) and isinstance(target, str):
            return "true" if target.lower() in val.lower() else "false"
        return ("true" if target in val else "false") if isinstance(val, (list, tuple, set, frozenset)) else "unknown"
    cmp_fn = _CMP_OPS.get(atom.op)
    if cmp_fn is None or isinstance(val, bool) or isinstance(target, bool):
        return "unknown"
    try:
        return "true" if cmp_fn(val, target) else "false"
    except TypeError:
        return "unknown"

def evaluate_kleene(node: PredicateAtom | PredicateNode, fields: Mapping[str, Any] | SourcedRecord) -> KleeneValue:
    if isinstance(node, PredicateAtom):
        return _eval_atom(node, fields)
    if node.op == "not":
        child = evaluate_kleene(node.children[0], fields)
        return "unknown" if child == "unknown" else ("false" if child == "true" else "true")
    vals = [evaluate_kleene(ch, fields) for ch in node.children]
    if node.op == "all":
        return "false" if "false" in vals else ("unknown" if "unknown" in vals else "true")
    return "true" if "true" in vals else ("unknown" if "unknown" in vals else "false")


class TaughtTerm(StrictFrozenModel):
    """User-approved multilingual label AST strictly locked to ``authority='read_only_label'``."""

    term_id: str
    aliases: dict[str, list[str]] = Field(default_factory=dict)
    ast: PredicateAtom | PredicateNode
    authority: Literal["read_only_label"] = "read_only_label"
    positive_examples: list[dict[str, Any]] = Field(default_factory=list)
    negative_counterexamples: list[dict[str, Any]] = Field(default_factory=list)

    def evaluate(self, fields: Mapping[str, Any] | SourcedRecord) -> KleeneValue:
        return evaluate_kleene(self.ast, fields)

class DisambiguationResult(StrictFrozenModel):
    row_index: int | None
    field: str | None = None
    candidate_outputs: dict[str, Any] = Field(default_factory=dict)
    distinct_answers: list[Any] = Field(default_factory=list)
    disagreement_score: int = 0
    remaining_candidates: list[str] = Field(default_factory=list)
    eliminated_candidates: list[str] = Field(default_factory=list)

CandidateSpec = TaughtTerm | PredicateAtom | PredicateNode | Callable[[Mapping[str, Any] | SourcedRecord], Any]

def _extract_fields(node: PredicateAtom | PredicateNode) -> set[str]:
    return {node.field} if isinstance(node, PredicateAtom) else set().union(*(_extract_fields(c) for c in node.children))

def _eval_candidate(cand: CandidateSpec, row: Mapping[str, Any] | SourcedRecord) -> Any:
    if isinstance(cand, TaughtTerm):
        return cand.evaluate(row)
    return evaluate_kleene(cand, row) if isinstance(cand, (PredicateAtom, PredicateNode)) else cand(row)

def _best_disagreement_row(
    items: list[tuple[str, CandidateSpec]], rows: Sequence[Mapping[str, Any] | SourcedRecord]
) -> tuple[int | None, int, dict[str, Any], str | None]:
    best_idx, best_score, best_outputs = None, 0, {}
    for idx, row in enumerate(rows):
        outputs = {cid: _eval_candidate(spec, row) for cid, spec in items}
        vals = list(outputs.values())
        score = sum(1 for a in range(len(vals)) for b in range(a + 1, len(vals)) if vals[a] != vals[b])
        if score > best_score:
            best_idx, best_score, best_outputs = idx, score, outputs
    focus_field: str | None = None
    if best_idx is not None:
        fsets = [_extract_fields(s.ast if isinstance(s, TaughtTerm) else s) for _, s in items if isinstance(s, (TaughtTerm, PredicateAtom, PredicateNode))]
        if fsets:
            union_f = sorted(set().union(*fsets))
            diff = [f for f in union_f if any(f not in fs for fs in fsets)]
            focus_field = diff[0] if diff else union_f[0]
    return (best_idx, best_score, best_outputs, focus_field)

def disambiguate_candidates(
    candidates: Mapping[str, CandidateSpec] | Sequence[CandidateSpec],
    rows: Sequence[Mapping[str, Any] | SourcedRecord],
    *, selected_answer: Any = None, selected_row_index: int | None = None,
) -> DisambiguationResult:
    """Locate the single row/cell with maximum disagreement and eliminate inconsistent rules on user choice."""
    items = (
        [(str(k), v) for k, v in candidates.items()]
        if isinstance(candidates, Mapping)
        else [(c.term_id if isinstance(c, TaughtTerm) else f"cand_{i}", c) for i, c in enumerate(candidates)]
    )
    if not items or not rows:
        return DisambiguationResult(row_index=None, remaining_candidates=[cid for cid, _ in items])
    best_idx, best_score, best_outputs, focus_field = _best_disagreement_row(items, rows)
    active, eliminated = list(items), []
    if selected_answer is not None:
        probe_idx = best_idx if selected_row_index is None else selected_row_index
        if probe_idx is None or not (0 <= probe_idx < len(rows)):
            raise ValueError(f"Invalid selected_row_index: {probe_idx!r}")
        probe_row = rows[probe_idx]
        active = [(cid, spec) for cid, spec in items if _eval_candidate(spec, probe_row) == selected_answer]
        eliminated = [cid for cid, spec in items if _eval_candidate(spec, probe_row) != selected_answer]
        best_idx, best_score, best_outputs, focus_field = _best_disagreement_row(active, rows)
    return DisambiguationResult(
        row_index=best_idx, field=focus_field, candidate_outputs=best_outputs,
        distinct_answers=list(dict.fromkeys(best_outputs.values())), disagreement_score=best_score,
        remaining_candidates=[cid for cid, _ in active], eliminated_candidates=eliminated,
    )


class AnchoredHighlightPrimitive(StrictFrozenModel):
    kind: Literal["anchored_highlight"] = "anchored_highlight"
    target_id: str
    label: str
    status: Literal["fresh", "stale"] = "fresh"
    bounds: dict[str, float] | None = None
    source_ref: SourceRef | None = None

class SourcedTablePrimitive(StrictFrozenModel):
    kind: Literal["sourced_table"] = "sourced_table"
    columns: list[str]
    rows: list[SourcedRecord | dict[str, Any]] = Field(default_factory=list)

class ComparisonRowPrimitive(StrictFrozenModel):
    kind: Literal["comparison_row"] = "comparison_row"
    label: str
    before: Any = None
    after: Any = None
    delta: str = ""
    unit: str = ""
    source_ref: SourceRef | None = None

class TypedSliderTogglePrimitive(StrictFrozenModel):
    kind: Literal["typed_slider_toggle"] = "typed_slider_toggle"
    control_id: str
    label: str
    control_type: Literal["slider", "toggle"] = "slider"
    value: float | bool
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    unit: str = ""
    formula: str = ""
    missing_count: int = Field(default=0, ge=0)

class QuoteLinkPrimitive(StrictFrozenModel):
    kind: Literal["quote_link"] = "quote_link"
    quote: str
    source_ref: SourceRef | None = None
    href: str = ""
    captured_at_ms: int = Field(default=0, ge=0)
    quote_hash: str = ""
    stale: bool = False

class StaleBadgePrimitive(StrictFrozenModel):
    kind: Literal["stale_badge"] = "stale_badge"
    reason: str
    stale_since_ms: int = Field(default=0, ge=0)
    recheck_required: bool = True

A2UiPrimitive = Annotated[
    AnchoredHighlightPrimitive | SourcedTablePrimitive | ComparisonRowPrimitive
    | TypedSliderTogglePrimitive | QuoteLinkPrimitive | StaleBadgePrimitive,
    Field(discriminator="kind"),
]

class _PrimitiveWrapper(StrictFrozenModel):
    item: A2UiPrimitive

def validate_a2ui_primitives(primitives: Sequence[A2UiPrimitive | Mapping[str, Any]]) -> list[A2UiPrimitive]:
    """Validate ONLY the 6 allowed client-owned A2UI primitives and reject HTML/script payloads."""
    out: list[A2UiPrimitive] = []
    for idx, raw in enumerate(primitives):
        try:
            wrapped = _PrimitiveWrapper.model_validate({"item": raw})
        except ValidationError as exc:
            raise ValueError(f"Invalid A2UI primitive at index {idx}: {exc}") from exc
        _scan_tree(wrapped.item.model_dump(mode="json"), check_str=_check_xss_str, path=f"primitives[{idx}]")
        out.append(wrapped.item)
    return out

def build_surface_card_event(
    *, card_id: str, title: str, primitives: Sequence[A2UiPrimitive | Mapping[str, Any]],
    task_id: str = "", epoch: int = 0, subtitle: str = "", dismissible: bool = True,
) -> SurfaceCardEvent:
    _check_xss_str(title, "title")
    _check_xss_str(subtitle, "subtitle")
    clean = validate_a2ui_primitives(primitives)
    return SurfaceCardEvent(card_id=card_id, task_id=task_id, epoch=max(0, int(epoch)), title=title, subtitle=subtitle, primitives=[i.model_dump(mode="json") for i in clean], dismissible=dismissible)

class RuledOutEvidence(StrictFrozenModel):
    quote: str
    source_ref: SourceRef | None = None
    reason: str
    saved_at_ms: int = Field(ge=0)

class ProjectCapsule(StrictFrozenModel):
    capsule_id: str
    saved_at_ms: int = Field(ge=0)
    last_verified_result: str
    unresolved_question: str
    next_check: str
    ruled_out_evidence: list[RuledOutEvidence] = Field(default_factory=list)
    redacted_draft: str | None = None

    @model_validator(mode="after")
    def _enforce_inert_security(self) -> ProjectCapsule:
        _scan_tree(self.model_dump(mode="json"), check_str=_check_capsule_str, forbidden_keys=_CAPSULE_FORBIDDEN_KEYS, path="capsule")
        return self

def export_capsule_json(capsule: ProjectCapsule) -> str:
    payload = capsule.model_dump(mode="json")
    _scan_tree(payload, check_str=_check_capsule_str, forbidden_keys=_CAPSULE_FORBIDDEN_KEYS, path="capsule")
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)

def export_capsule_markdown(capsule: ProjectCapsule) -> str:
    _scan_tree(capsule.model_dump(mode="json"), check_str=_check_capsule_str, forbidden_keys=_CAPSULE_FORBIDDEN_KEYS, path="capsule")
    lines = [
        f"# Project Capsule: {capsule.capsule_id}", f"- **Saved At (ms):** {capsule.saved_at_ms}",
        f"- **Last Verified Result:** {capsule.last_verified_result}",
        f"- **Unresolved Question:** {capsule.unresolved_question}", f"- **Next Check:** {capsule.next_check}",
    ]
    if capsule.ruled_out_evidence:
        lines.append("\n## Ruled-Out Evidence")
        lines.extend(f'- "{ev.quote}" - {ev.reason}{f" ({ev.source_ref.href})" if ev.source_ref else ""} [saved_at_ms={ev.saved_at_ms}]' for ev in capsule.ruled_out_evidence)
    if capsule.redacted_draft is not None:
        lines.append(f"\n## Redacted Draft\n{capsule.redacted_draft}")
    return "\n".join(lines) + "\n"

def import_capsule_json(raw_json: str | bytes) -> ProjectCapsule:
    """Strictly parse and validate an inert ``ProjectCapsule``, rejecting secrets, code, or actions."""
    try:
        parsed = json.loads(raw_json.decode("utf-8") if isinstance(raw_json, (bytes, bytearray)) else raw_json)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid capsule JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Capsule JSON root must be an object")
    _scan_tree(parsed, check_str=_check_capsule_str, forbidden_keys=_CAPSULE_FORBIDDEN_KEYS, path="capsule")
    try:
        return ProjectCapsule.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Invalid ProjectCapsule schema: {exc}") from exc

def is_whyline_query(text: str) -> bool:
    """Return True for deterministic EN / ``fr-CA`` 'why didn't it?' diagnostic queries."""
    ascii_l = "".join(ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"\s+", " ", ascii_l.replace("\u2019", "'").replace("\u2018", "'").strip().lower()).rstrip("?.! ")
    return any(pat.search(cleaned) for pat in _WHYLINE_PATTERNS)

def _safe_card_text(text: str) -> str:
    return _HTML_OR_XSS_RE.sub("[filtered]", text.replace("<", "(").replace(">", ")"))

def build_whyline_response(
    *, query: str, task_id: str, epoch: int, component: str, reason_code: str,
    evidence_fields: Mapping[str, Any] | None, found: bool,
) -> tuple[QaAnswerEvent, SurfaceCardEvent, str]:
    """Build deterministic ``QaAnswerEvent`` + 6-primitive ``SurfaceCardEvent`` from a logged receipt."""
    clean_ev = sanitize_evidence_fields(evidence_fields)
    if not found or not reason_code or reason_code == "unknown":
        answer, citations = "unknown (no logged failure receipt found)", ["whyline:unknown"]
        rows: list[SourcedRecord | dict[str, Any]] = [{"field": "reason_code", "value": None, "status": "unavailable", "note": "no logged failure receipt found"}]
    else:
        ev_parts = [f"{k}={v}" for k, v in clean_ev.items()]
        answer = f"{reason_code} ({component})" + (f" - {', '.join(ev_parts)}" if ev_parts else "")
        citations = [f"{component}:{reason_code}"]
        rows = [
            {"field": "reason_code", "value": _safe_card_text(reason_code), "status": "verified"},
            {"field": "component", "value": _safe_card_text(component), "status": "verified"},
            *({"field": _safe_card_text(k), "value": _safe_card_text(str(v)), "status": "verified"} for k, v in clean_ev.items()),
        ]
    qa_evt = QaAnswerEvent(query=query, answer=answer, source="general", speaking_tts=False, citations=citations)
    card_evt = build_surface_card_event(
        card_id=f"whyline-{task_id or 'none'}-{max(0, epoch)}", task_id=task_id, epoch=max(0, epoch),
        title="Whyline Receipt", subtitle=_safe_card_text(query[:120]),
        primitives=[SourcedTablePrimitive(columns=["field", "value", "status"], rows=rows)],
    )
    return (qa_evt, card_evt, answer)


__all__ = [
    "A2UiPrimitive", "AnchoredHighlightPrimitive", "CellStatus", "ComparisonRowPrimitive",
    "DisambiguationResult", "KleeneValue", "NodeOp", "PredicateAtom", "PredicateNode",
    "PredicateOp", "ProjectCapsule", "QuoteLinkPrimitive", "RuledOutEvidence", "SourceRef",
    "SourcedCell", "SourcedRecord", "SourcedTablePrimitive", "StaleBadgePrimitive",
    "StrictFrozenModel", "TaughtTerm", "TypedSliderTogglePrimitive", "build_surface_card_event",
    "build_whyline_response", "compute_quote_hash", "disambiguate_candidates", "evaluate_kleene",
    "export_capsule_json", "export_capsule_markdown", "import_capsule_json", "is_whyline_query",
    "validate_a2ui_primitives",
]
