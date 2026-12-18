"""Verification Engine: closed OutcomeCode/WhylineReasonCode ledgers, WhylineLog & ROI ChangeGate."""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image

from opendive_mcp.vision_helpers import (
    DEFAULT_DIFF_THRESHOLD,
    DEFAULT_HEARTBEAT_S,
    DEFAULT_ROI_CHANGED_FRACTION,
    DEFAULT_ROI_MAD_THRESHOLD,
    DEFAULT_ROI_MAX_DELTA,
    DEFAULT_ROI_MIN_PIXELS,
    DEFAULT_ROI_PIXEL_DELTA,
    DEFAULT_ROI_SIZE,
    THUMBNAIL_SIZE,
    ChangeGate,
    ChangeGateDecision,
    RoiDiffMetrics,
    compute_roi_diff,
)
from opendive_protocol.events import ScreenRect
from opendive_router.structured_router import scrub_secrets

_FORBIDDEN_EVIDENCE_KEYS: frozenset[str] = frozenset({
    "text", "raw_text", "utterance", "password", "passwd", "token", "secret",
    "api_key", "authorization", "cookie", "cookies", "clipboard", "screenshot",
    "image_bytes", "png_bytes", "audio", "prompt", "payload",
})
_BAD_KEY_SUBSTRINGS: tuple[str, ...] = ("secret", "token", "password", "cookie", "auth", "raw_text")
_INLINE_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{16,}|Bearer\s+[A-Za-z0-9._-]{8,})")
_MAX_EVIDENCE_STR_LEN = 160
_MAX_EVIDENCE_FIELDS = 24


class OutcomeCode(StrEnum):
    """Closed correctness taxonomy kept strictly separate from latency telemetry."""

    ALREADY_TRUE = "already_true"
    TOOL_ERROR = "tool_error"
    VERIFIED_TRANSITION = "verified_transition"
    VERIFIED_WEBMCP_RETURN = "verified_webmcp_return"
    READBACK_MISSING = "readback_missing"
    TARGET_STALE = "target_stale"
    NO_PERMISSION = "no_permission"
    UNKNOWN = "unknown"


class WhylineReasonCode(StrEnum):
    """Closed deterministic reason codes emitted by gates, bridges, and verifiers."""

    PREDICATE_FAILED = "predicate_failed"
    MISSING_FIELD = "missing_field"
    BLINDFOLD_BLOCKED = "blindfold_blocked"
    TAB_IDENTITY_CHANGED = "tab_identity_changed"
    EPOCH_STALE = "epoch_stale"
    APPROVAL_EXPIRED = "approval_expired"
    UIPI_NO_PERMISSION = "uipi_no_permission"
    READBACK_MISMATCH = "readback_mismatch"
    OUT_OF_CONTENT_BOUNDS = "out_of_content_bounds"
    HELD_BY_USER = "held_by_user"
    MAX_STEPS_EXHAUSTED = "max_steps_exhausted"
    UNKNOWN = "unknown"


def _sanitize_evidence_value(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raw = ", ".join(str(v) for v in value[:6]) if isinstance(value, (tuple, list)) else str(value)
    return _INLINE_SECRET_RE.sub("[REDACTED]", scrub_secrets(raw))[:_MAX_EVIDENCE_STR_LEN]


def sanitize_evidence_fields(fields: Mapping[str, Any] | None) -> dict[str, str | int | float | bool | None]:
    """Strip sensitive/raw-payload keys and scrub strings before storing a Whyline receipt."""
    if not fields:
        return {}
    clean: dict[str, str | int | float | bool | None] = {}
    for idx, (raw_key, raw_val) in enumerate(fields.items()):
        if idx >= _MAX_EVIDENCE_FIELDS:
            break
        key = str(raw_key).strip()[:64]
        key_l = key.lower()
        if not key or key_l in _FORBIDDEN_EVIDENCE_KEYS or any(b in key_l for b in _BAD_KEY_SUBSTRINGS):
            continue
        clean[key] = _sanitize_evidence_value(raw_val)
    return clean


@dataclass(frozen=True, slots=True)
class WhylineReceipt:
    """Narrow structured audit event answering 'why didn't it?' without guessing."""

    event_id: str
    task_id: str
    epoch: int
    step_index: int
    component: str
    outcome: OutcomeCode
    reason_code: WhylineReasonCode
    evidence_fields: dict[str, str | int | float | bool | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id, "task_id": self.task_id, "epoch": self.epoch,
            "step_index": self.step_index, "component": self.component,
            "outcome": self.outcome.value, "reason_code": self.reason_code.value,
            "evidence_fields": dict(self.evidence_fields),
        }


class WhylineLog:
    """Deterministic append-only receipt log queried directly for 'why didn't it?' answers."""

    def __init__(self, *, max_entries: int = 2000) -> None:
        self._entries: deque[WhylineReceipt] = deque(maxlen=max(1, int(max_entries)))

    def record(
        self, *, task_id: str, epoch: int = 0, step_index: int = 0, component: str,
        outcome: OutcomeCode | str, reason_code: WhylineReasonCode | str,
        evidence_fields: Mapping[str, Any] | None = None, event_id: str | None = None,
    ) -> WhylineReceipt:
        receipt = WhylineReceipt(
            event_id=event_id or f"wl-{uuid4().hex[:12]}", task_id=str(task_id),
            epoch=int(epoch), step_index=int(step_index), component=str(component),
            outcome=OutcomeCode(outcome), reason_code=WhylineReasonCode(reason_code),
            evidence_fields=sanitize_evidence_fields(evidence_fields),
        )
        self._entries.append(receipt)
        return receipt

    def receipts_for(
        self, task_id: str, *, step_index: int | None = None, component: str | None = None
    ) -> tuple[WhylineReceipt, ...]:
        return tuple(
            r for r in self._entries
            if r.task_id == task_id
            and (step_index is None or r.step_index == step_index)
            and (component is None or r.component == component)
        )

    def query_why_not(
        self, task_id: str, *, step_index: int | None = None, component: str | None = None
    ) -> WhylineReceipt:
        """Query ONLY logged receipts; return explicit ``reason_code='unknown'`` if absent."""
        matches = self.receipts_for(task_id, step_index=step_index, component=component)
        if not matches:
            return WhylineReceipt(
                event_id="wl-none", task_id=task_id, epoch=0,
                step_index=0 if step_index is None else int(step_index),
                component=component or "whyline", outcome=OutcomeCode.UNKNOWN,
                reason_code=WhylineReasonCode.UNKNOWN, evidence_fields={"matched_receipts": 0},
            )
        for receipt in reversed(matches):
            if receipt.outcome not in {
                OutcomeCode.VERIFIED_TRANSITION,
                OutcomeCode.VERIFIED_WEBMCP_RETURN,
                OutcomeCode.ALREADY_TRUE,
            }:
                return receipt
        return matches[-1]

    def all_receipts(self) -> tuple[WhylineReceipt, ...]:
        return tuple(self._entries)

    def clear(self) -> None:
        self._entries.clear()


@dataclass(frozen=True, slots=True)
class OutcomeEntry:
    """Single recorded correctness outcome for ledger accounting."""

    outcome: OutcomeCode
    task_id: str
    epoch: int
    step_index: int
    component: str
    detail: str
    timestamp_ms: int


class OutcomeLedger:
    """Tracks correctness outcomes separately by ``OutcomeCode`` (never conflated with latency)."""

    def __init__(self, *, max_records: int = 2000) -> None:
        self._counts: dict[OutcomeCode, int] = {code: 0 for code in OutcomeCode}
        self._records: deque[OutcomeEntry] = deque(maxlen=max(1, int(max_records)))

    def record(
        self, outcome: OutcomeCode | str, *, task_id: str = "", epoch: int = 0,
        step_index: int = 0, component: str = "", detail: str = "",
    ) -> OutcomeEntry:
        code = OutcomeCode(outcome)
        entry = OutcomeEntry(
            outcome=code, task_id=str(task_id), epoch=int(epoch), step_index=int(step_index),
            component=str(component), detail=scrub_secrets(detail)[:_MAX_EVIDENCE_STR_LEN],
            timestamp_ms=int(time.time() * 1000),
        )
        self._counts[code] += 1
        self._records.append(entry)
        return entry

    def count(self, outcome: OutcomeCode | str) -> int:
        return self._counts[OutcomeCode(outcome)]

    def counts(self) -> dict[OutcomeCode, int]:
        return dict(self._counts)

    def records(self, outcome: OutcomeCode | str | None = None) -> tuple[OutcomeEntry, ...]:
        if outcome is None:
            return tuple(self._records)
        code = OutcomeCode(outcome)
        return tuple(e for e in self._records if e.outcome == code)

    def total(self) -> int:
        return sum(self._counts.values())

    def summary(self) -> dict[str, Any]:
        total = self.total()
        verified = (
            self._counts[OutcomeCode.VERIFIED_TRANSITION]
            + self._counts[OutcomeCode.VERIFIED_WEBMCP_RETURN]
            + self._counts[OutcomeCode.ALREADY_TRUE]
        )
        return {
            "counts": {code.value: self._counts[code] for code in OutcomeCode},
            "total": total,
            "verified_rate": round(verified / total, 4) if total > 0 else 0.0,
        }

    def reset(self) -> None:
        for code in OutcomeCode:
            self._counts[code] = 0
        self._records.clear()


@dataclass(frozen=True, slots=True)
class VisualVerificationResult:
    """Post-action visual diff outcome combining global MAD and native-resolution ROI check."""

    outcome: OutcomeCode
    changed: bool
    reason: str
    global_mad: float
    roi_mad: float | None = None
    roi_max_delta: float | None = None
    roi_changed_fraction: float | None = None
    roi_changed_pixels: int = 0
    focus_xy: tuple[float, float] | None = None


def verify_visual_transition(
    before_img: Image.Image, after_img: Image.Image, *,
    focus_xy: tuple[float, float] | None = None, roi_size: int = DEFAULT_ROI_SIZE,
    window_bounds: ScreenRect | None = None, global_mad_threshold: float = DEFAULT_DIFF_THRESHOLD,
    roi_mad_threshold: float = DEFAULT_ROI_MAD_THRESHOLD, roi_pixel_delta: float = DEFAULT_ROI_PIXEL_DELTA,
    roi_max_delta: float = DEFAULT_ROI_MAX_DELTA, roi_min_pixels: int = DEFAULT_ROI_MIN_PIXELS,
    roi_changed_fraction: float = DEFAULT_ROI_CHANGED_FRACTION,
) -> VisualVerificationResult:
    """Verify whether ``after_img`` reflects a real UI transition globally or inside the focus ROI."""
    before_l, after_l = before_img.convert("L"), after_img.convert("L")
    b_thumb = np.asarray(before_l.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    a_thumb = np.asarray(after_l.resize(THUMBNAIL_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)
    global_mad = round(float(np.mean(np.abs(a_thumb - b_thumb))), 3)
    global_changed, size_changed = global_mad > global_mad_threshold, before_l.size != after_l.size
    roi: RoiDiffMetrics | None = None
    if focus_xy is not None:
        roi = compute_roi_diff(
            np.asarray(before_l, dtype=np.uint8), np.asarray(after_l, dtype=np.uint8), focus_xy,
            roi_size=roi_size, window_bounds=window_bounds, mad_threshold=roi_mad_threshold,
            pixel_delta_threshold=roi_pixel_delta, max_delta_threshold=roi_max_delta,
            min_changed_pixels=roi_min_pixels, changed_fraction_threshold=roi_changed_fraction,
        )
    roi_changed = bool(roi is not None and roi.changed)
    changed = global_changed or roi_changed or size_changed
    reason = (
        "frame_size_changed" if size_changed
        else "global_and_roi_change" if (global_changed and roi_changed)
        else "global_change" if global_changed
        else "roi_change" if roi_changed
        else "no_visual_change"
    )
    return VisualVerificationResult(
        outcome=OutcomeCode.VERIFIED_TRANSITION if changed else OutcomeCode.READBACK_MISSING,
        changed=changed, reason=reason, global_mad=global_mad,
        roi_mad=roi.roi_mad if roi is not None else None,
        roi_max_delta=roi.roi_max_delta if roi is not None else None,
        roi_changed_fraction=roi.changed_fraction if roi is not None else None,
        roi_changed_pixels=roi.changed_pixels if roi is not None else 0,
        focus_xy=focus_xy,
    )


class RoiChangeGate:
    """Stateful + pairwise visual transition gate backed by global MAD and native-res ROI diff."""

    def __init__(
        self, *, diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
        heartbeat_s: float = DEFAULT_HEARTBEAT_S, roi_size: int = DEFAULT_ROI_SIZE,
    ) -> None:
        self.roi_size = max(1, int(roi_size))
        self._gate = ChangeGate(diff_threshold=diff_threshold, heartbeat_s=heartbeat_s)

    def reset(self) -> None:
        self._gate.reset()

    def check(
        self, img: Image.Image, *, now_s: float | None = None, focus_xy: tuple[float, float] | None = None,
        roi_size: int | None = None, window_bounds: ScreenRect | None = None,
    ) -> ChangeGateDecision:
        return self._gate.check(
            img, now_s=now_s, focus_xy=focus_xy,
            roi_size=self.roi_size if roi_size is None else roi_size, window_bounds=window_bounds,
        )

    def verify_transition(
        self, before_img: Image.Image, after_img: Image.Image, *,
        focus_xy: tuple[float, float] | None = None, roi_size: int | None = None,
        window_bounds: ScreenRect | None = None,
    ) -> VisualVerificationResult:
        return verify_visual_transition(
            before_img, after_img, focus_xy=focus_xy,
            roi_size=self.roi_size if roi_size is None else roi_size,
            window_bounds=window_bounds, global_mad_threshold=self._gate.diff_threshold,
        )


@dataclass(frozen=True, slots=True)
class WebMcpVerificationResult:
    """Verification outcome for headless WebMCP executeTool() returns (zero pixel diff ok)."""

    outcome: OutcomeCode
    verified: bool
    requires_confirmation: bool
    reason: str
    roi_mad: float = 0.0
    untrusted_content_hint: bool = False
    evidence_fields: dict[str, str | int | float | bool | None] = field(default_factory=dict)


def verify_webmcp_result(
    result_payload: Any,
    *,
    consequential_hint: bool = False,
    untrusted_content_hint: bool = False,
    roi_mad: float = 0.0,
) -> WebMcpVerificationResult:
    """Verify a headless WebMCP tool return without requiring visible pixel change (`roi_mad == 0`).

    Preserves ``requires_confirmation=True`` whenever ``consequential_hint`` or
    ``untrusted_content_hint`` is declared (either as an argument or on payload annotations).
    """
    payload_consequential = False
    payload_untrusted = False
    if isinstance(result_payload, Mapping):
        ann = result_payload.get("annotations")
        ann_map = ann if isinstance(ann, Mapping) else {}
        payload_consequential = bool(
            ann_map.get("consequentialHint")
            or result_payload.get("consequentialHint")
            or result_payload.get("consequential_hint")
        )
        payload_untrusted = bool(
            ann_map.get("untrustedContentHint")
            or result_payload.get("untrustedContentHint")
            or result_payload.get("untrusted_content_hint")
        )
    eff_consequential = bool(consequential_hint or payload_consequential)
    eff_untrusted = bool(untrusted_content_hint or payload_untrusted)
    requires_confirmation = eff_consequential or eff_untrusted

    outcome = OutcomeCode.VERIFIED_WEBMCP_RETURN
    verified = True
    reason = "verified_webmcp_return"
    if result_payload is None:
        outcome, verified, reason = OutcomeCode.READBACK_MISSING, False, "empty_webmcp_payload"
    elif isinstance(result_payload, bool):
        if not result_payload:
            outcome, verified, reason = OutcomeCode.TOOL_ERROR, False, "webmcp_tool_returned_false"
    elif isinstance(result_payload, Mapping):
        if result_payload.get("ok") is False or result_payload.get("isError") is True or result_payload.get("error"):
            outcome, verified, reason = OutcomeCode.TOOL_ERROR, False, "webmcp_tool_error"
        elif not result_payload:
            outcome, verified, reason = OutcomeCode.READBACK_MISSING, False, "empty_webmcp_payload"
    elif isinstance(result_payload, str):
        if not result_payload.strip():
            outcome, verified, reason = OutcomeCode.READBACK_MISSING, False, "empty_webmcp_payload"
    elif isinstance(result_payload, (list, tuple)) and not result_payload:
        outcome, verified, reason = OutcomeCode.READBACK_MISSING, False, "empty_webmcp_payload"

    raw_evidence: dict[str, Any] = {
        "roi_mad": float(roi_mad),
        "consequential_hint": eff_consequential,
        "untrusted_content_hint": eff_untrusted,
        "requires_confirmation": requires_confirmation,
    }
    if isinstance(result_payload, Mapping):
        for k, v in result_payload.items():
            if isinstance(v, (bool, int, float, str)):
                raw_evidence[f"wm_{k}"] = v
    return WebMcpVerificationResult(
        outcome=outcome,
        verified=verified,
        requires_confirmation=requires_confirmation,
        reason=reason,
        roi_mad=float(roi_mad),
        untrusted_content_hint=eff_untrusted,
        evidence_fields=sanitize_evidence_fields(raw_evidence),
    )


__all__ = [
    "OutcomeCode", "OutcomeEntry", "OutcomeLedger", "RoiChangeGate",
    "VisualVerificationResult", "WebMcpVerificationResult", "WhylineLog",
    "WhylineReasonCode", "WhylineReceipt", "sanitize_evidence_fields",
    "verify_visual_transition", "verify_webmcp_result",
]
