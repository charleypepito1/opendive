"""Strict JSON parser for multimodal ``VisualPlanStep`` planner responses."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from opendive_mcp import fast_vision as _fv
from opendive_mcp.fast_vision import SomMarker
from opendive_router.structured_router import scrub_secrets

_WHOLE_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate planner field")
    return obj


def _reject_json_constant(_: str) -> None:
    raise ValueError("Non-finite planner number")


def _normalize_step_payload(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize nullable optional defaults and integral float amounts before strict validation."""
    out = dict(item)
    if "label" in out and out["label"] is None:
        out["label"] = ""
    if "reasoning" in out and out["reasoning"] is None:
        out["reasoning"] = ""
    if "options" in out and out["options"] is None:
        out["options"] = []
    if "submit" in out and out["submit"] is None:
        out["submit"] = False
    if "is_destructive_ui" in out and out["is_destructive_ui"] is None:
        out["is_destructive_ui"] = False
    if "repeat_target" in out and out["repeat_target"] is None:
        out["repeat_target"] = False
    if "memo" in out and out["memo"] is None:
        out["memo"] = ""
    if "state_summary" in out and out["state_summary"] is None:
        out["state_summary"] = ""
    if "next_obs" in out and out["next_obs"] is None:
        out["next_obs"] = "auto"
    if "plan" in out:
        if out["plan"] is None:
            out["plan"] = []
        elif isinstance(out["plan"], list):
            out["plan"] = [str(s).strip() for s in out["plan"] if s is not None and str(s).strip()]
    amt = out.get("amount")
    if isinstance(amt, float) and not isinstance(amt, bool) and amt.is_integer():
        out["amount"] = int(amt)
    pstep = out.get("plan_step")
    if isinstance(pstep, float) and not isinstance(pstep, bool) and pstep.is_integer():
        out["plan_step"] = int(pstep)
    return out


def parse_visual_steps_json[StepT](
    raw: str,
    *,
    step_model: type[StepT],
    som_markers: Mapping[int, SomMarker] | None = None,
) -> tuple[StepT, ...]:
    """Validate an entire planner JSON response before releasing actions to the executor."""
    stripped = raw.strip()
    if (fence := _WHOLE_CODE_FENCE_RE.match(stripped)) is not None:
        stripped = fence.group(1).strip()
    try:
        data = json.loads(
            stripped,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
        items = data if isinstance(data, list) else [data]
        if not 1 <= len(items) <= 4 or not all(isinstance(item, dict) for item in items):
            raise ValueError("Expected one to four action objects")
        return tuple(
            step_model.model_validate(  # type: ignore[attr-defined]
                _normalize_step_payload(_fv.coerce_som_visual_step(item, som_markers)),
                strict=True,
            )
            for item in items
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid vision planner JSON at offset {exc.pos}: {scrub_secrets(exc.msg)}") from None
    except (TypeError, ValueError, OverflowError, RecursionError):
        # Validation and marker errors can echo raw inputs, including unconfigured secrets.
        raise ValueError("Invalid vision planner response. Expected one to four valid actions.") from None


__all__ = ["parse_visual_steps_json"]
