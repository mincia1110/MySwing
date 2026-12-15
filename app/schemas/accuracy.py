"""Public accuracy report contract; research bundles never cross this boundary."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

EventName = Literal[
    "body_motion_onset", "foot_motion_onset", "foot_plant_candidate",
    "hand_motion_onset", "peak_hand_speed", "bat_speed_peak", "motion_end",
    "contact", "backswing_end", "contact_boundary",
]
EVENT_NAMES = {
    "body_motion_onset", "foot_motion_onset", "foot_plant_candidate",
    "hand_motion_onset", "peak_hand_speed", "bat_speed_peak", "motion_end",
    "contact", "backswing_end", "contact_boundary",
}
ErrorCode = Literal[
    "analysis_unavailable", "invalid_analysis_input", "invalid_analysis_output",
    "temporal_model_unavailable", "temporal_inference_unavailable",
    "single_swing_scope_unconfirmed", "complete_swing_scope_unconfirmed", "insufficient_evidence",
    "direct_contact_evidence_unavailable",
]
ERROR_CODES = {
    "analysis_unavailable", "invalid_analysis_input", "invalid_analysis_output",
    "temporal_model_unavailable", "temporal_inference_unavailable",
    "single_swing_scope_unconfirmed", "complete_swing_scope_unconfirmed", "insufficient_evidence",
    "direct_contact_evidence_unavailable",
}
ScopeStatus = Literal[
    "isolated_single_candidate", "isolated_window_unconfirmed",
    "full_clip_single_candidate", "full_clip_declared_single_swing", "full_clip_unconfirmed",
]
SCOPE_STATUSES = {
    "isolated_single_candidate", "isolated_window_unconfirmed",
    "full_clip_single_candidate", "full_clip_declared_single_swing", "full_clip_unconfirmed",
}


class PublicAccuracyModel(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class AccuracySupportResponse(PublicAccuracyModel):
    source_frame_start: int = Field(ge=0)
    source_frame_end: int = Field(ge=0)
    kind: Literal["evidence_window_not_statistical_ci", "model_mass_not_calibrated_ci"]


class AccuracyEventResponse(PublicAccuracyModel):
    status: Literal["estimated", "unavailable"]
    source_frame: int | None = Field(default=None, ge=0)
    timestamp_seconds: FiniteFloat | None = Field(default=None, ge=0)
    timestamp_verified: bool = False
    temporal_support: AccuracySupportResponse | None = None
    score: FiniteFloat | None = Field(default=None, ge=0, le=1)
    score_kind: Literal["uncalibrated_evidence", "uncalibrated_model_score"]
    reason_code: ErrorCode | None = None


class AccuracyScopeResponse(PublicAccuracyModel):
    status: ScopeStatus
    analysis_frame_start: int | None = Field(default=None, ge=0)
    analysis_frame_end: int | None = Field(default=None, ge=0)
    source_frame_start: int | None = Field(default=None, ge=0)
    source_frame_end: int | None = Field(default=None, ge=0)
    candidate_count: int | None = Field(default=None, ge=0)
    isolation_applied: bool = False
    learned_eligible: bool = False
    reason_code: ErrorCode | None = None


class AccuracyModelIdentityResponse(PublicAccuracyModel):
    model_version: Literal["myswing.temporal_phase.v1"] | None = None
    feature_version: Literal["body_relative_context.v3"] | None = None
    decoder_version: Literal["ordered_coarse_phase.v2_gap_aware_support"] | None = None
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class LearnedAccuracyResponse(PublicAccuracyModel):
    status: Literal["completed", "unavailable"]
    events: dict[EventName, AccuracyEventResponse] = Field(default_factory=dict)
    model: AccuracyModelIdentityResponse | None = None
    reason_code: ErrorCode | None = None


class AccuracyAnalysisResponse(PublicAccuracyModel):
    schema_version: Literal["myswing.accuracy.public.v1"] = "myswing.accuracy.public.v1"
    status: Literal["completed", "unavailable"]
    mode: Literal["shadow"] = "shadow"
    frame_unit: Literal["source_frame_zero_based"] = "source_frame_zero_based"
    timestamp_unit: Literal["verified_capture_seconds_only"] = "verified_capture_seconds_only"
    engine_version: Literal["0.1.0"] | None = None
    events: dict[EventName, AccuracyEventResponse] = Field(default_factory=dict)
    analysis_scope: AccuracyScopeResponse | None = None
    learned_phase_analysis: LearnedAccuracyResponse | None = None
    reason_code: ErrorCode | None = None


def _index(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _finite(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _reason(value: Any, default: ErrorCode) -> ErrorCode:
    return value if isinstance(value, str) and value in ERROR_CODES else default


def _events(value: Any, *, learned: bool = False) -> dict:
    result = {}
    if not isinstance(value, dict):
        return result
    for name, event in value.items():
        if name not in EVENT_NAMES or not isinstance(event, dict):
            continue
        if learned != (name in {"backswing_end", "contact_boundary"}):
            continue
        source = _index(event.get("source_frame"))
        estimated = event.get("status") == "estimated" and source is not None
        # This engine has no direct contact detector. Never upgrade a legacy or
        # malformed persisted payload into a physical contact assertion.
        if name == "contact":
            estimated = False
        row = {
            "status": "estimated" if estimated else "unavailable",
            "source_frame": source if estimated else None,
            "score_kind": "uncalibrated_model_score" if learned else "uncalibrated_evidence",
            "timestamp_verified": False,
        }
        if estimated:
            score = _finite(event.get("score"))
            if score is not None and 0 <= score <= 1:
                row["score"] = score
            timestamp = _finite(event.get("timestamp_seconds"))
            if event.get("timestamp_verified") is True and timestamp is not None and timestamp >= 0:
                row.update(timestamp_seconds=timestamp, timestamp_verified=True)
            support = event.get("temporal_support")
            if isinstance(support, dict):
                lo, hi = (
                    _index(support.get(key))
                    for key in ("source_frame_start", "source_frame_end")
                )
                if lo is not None and hi is not None and lo <= source <= hi:
                    row["temporal_support"] = {
                        "source_frame_start": lo, "source_frame_end": hi,
                        "kind": (
                            "model_mass_not_calibrated_ci"
                            if learned else "evidence_window_not_statistical_ci"
                        ),
                    }
        else:
            row["reason_code"] = (
                "direct_contact_evidence_unavailable"
                if name == "contact" else "insufficient_evidence"
            )
        result[name] = row
    return result


def _scope_matches_isolated_window(
    scope: Mapping[str, Any] | None, swing_window: Mapping[str, Any]
) -> bool:
    if not isinstance(scope, Mapping) or scope.get("isolation_applied") is not True:
        return False
    start, end = (_index(swing_window.get(key)) for key in ("start_frame", "end_frame"))
    return (
        start is not None and end is not None and start <= end
        and _index(scope.get("analysis_frame_start")) == start
        and _index(scope.get("analysis_frame_end")) == end
    )


def _window_has_multiple_candidates(window: Mapping[str, Any] | None) -> bool:
    if not isinstance(window, Mapping):
        return False
    count = window.get("candidate_count")
    candidates = window.get("candidates")
    return (
        window.get("multiple_swing_detected") is True
        or (isinstance(count, (int, float)) and count > 1)
        or (isinstance(candidates, (list, tuple)) and len(candidates) > 1)
    )


def _legacy_window_confirms_single_swing(
    window: Mapping[str, Any] | None, *, report: Mapping[str, Any] | None = None
) -> bool:
    """Recover positive candidate evidence from reports predating analysis_scope.

    Missing multiplicity flags are not evidence of a single swing. The legacy
    selector's window is expressed in analysis frames and is not a source-frame
    map or the extent of the full clip, so it must not supply public frame bounds.
    """
    if not isinstance(window, Mapping):
        return False
    if (
        window.get("isolation_applied") is not False
        or window.get("multiple_swing_detected") is not False
        or _index(window.get("candidate_count")) != 1
    ):
        return False
    candidates = window.get("candidates")
    if not isinstance(candidates, (list, tuple)) or len(candidates) != 1:
        return False
    candidate = candidates[0]
    if not isinstance(candidate, Mapping):
        return False
    start, end, anchor = (
        _index(window.get(key))
        for key in ("start_frame", "end_frame", "selected_impact_frame")
    )
    first, last, peak = (
        _index(candidate.get(key))
        for key in ("start_frame", "end_frame", "peak_frame")
    )
    if any(value is None for value in (start, end, anchor, first, last, peak)):
        return False
    if report is not None and "timeline" in report:
        timeline = report["timeline"]
        frames = timeline.get("source_frame_indices") if isinstance(timeline, dict) else None
        if (
            not isinstance(frames, (list, tuple))
            or end >= len(frames)
            or any(_index(frame) is None for frame in frames)
        ):
            return False
    return start <= first <= peak <= last <= end and first <= anchor <= last


def public_accuracy_analysis(
    value: Any, *, swing_window: Mapping[str, Any] | None = None
) -> dict | None:
    """Allowlist new and already-persisted reports without leaking arbitrary strings.

    Research provenance, raw/derived arrays, source paths, free-form reasons and
    external model metadata are deliberately not fields of the public contract.
    Calling this again on an already projected report preserves its meaning.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        return AccuracyAnalysisResponse(
            status="unavailable", reason_code="invalid_analysis_output"
        ).model_dump(mode="json", exclude_none=True)
    completed = value.get("status") == "completed"
    output: dict[str, Any] = {
        "status": "completed" if completed else "unavailable",
        "events": _events(value.get("events")) if completed else {},
    }
    if not completed:
        output["reason_code"] = _reason(value.get("reason_code"), "analysis_unavailable")
    engine = value.get("engine")
    version = engine.get("version") if isinstance(engine, dict) else value.get("engine_version")
    if version == "0.1.0":
        output["engine_version"] = version
    window_isolated = (
        isinstance(swing_window, Mapping) and swing_window.get("isolation_applied") is True
    )
    scope = value.get("analysis_scope")
    withheld_scope = None
    if (
        isinstance(scope, dict)
        and isinstance(scope.get("status"), str)
        and scope["status"] in SCOPE_STATUSES
    ):
        isolation_applied = scope.get("isolation_applied") is True
        selected = {
            key: _index(scope.get(key)) for key in (
                "analysis_frame_start", "analysis_frame_end", "source_frame_start",
                "source_frame_end", "candidate_count",
            )
        }
        count = selected["candidate_count"]
        count_is_consistent = (
            scope.get("candidate_count") is None
            or count == 1
            or (count == 0 and scope["status"] == "full_clip_declared_single_swing")
        )
        learned_eligible = (
            scope.get("learned_eligible") is True
            and scope.get("isolation_applied") is False
            and scope["status"] in {"full_clip_single_candidate", "full_clip_declared_single_swing"}
            and count_is_consistent
            and not _window_has_multiple_candidates(swing_window)
        )
        selected.update(
            status=scope["status"], isolation_applied=isolation_applied,
            learned_eligible=learned_eligible,
        )
        if not selected["learned_eligible"]:
            selected["reason_code"] = (
                "complete_swing_scope_unconfirmed" if selected["isolation_applied"]
                else "single_swing_scope_unconfirmed"
            )
        output["analysis_scope"] = selected
    elif scope is None and _legacy_window_confirms_single_swing(swing_window, report=value):
        # Carry the recovered assurance into the public DTO so serialization and
        # a second projection without the legacy window preserve its meaning.
        # The legacy window's analysis bounds cannot identify source coordinates.
        output["analysis_scope"] = {
            "status": "full_clip_single_candidate",
            "candidate_count": 1,
            "isolation_applied": False,
            "learned_eligible": True,
        }
    elif scope is not None or (
        "timeline" in value and _legacy_window_confirms_single_swing(swing_window)
    ):
        # A malformed scope or rejected timeline must survive DTO serialization,
        # which drops the timeline and would otherwise permit legacy recovery.
        withheld_scope = {
            "status": "isolated_window_unconfirmed" if window_isolated else "full_clip_unconfirmed",
            "isolation_applied": window_isolated,
            "learned_eligible": False,
            "reason_code": (
                "complete_swing_scope_unconfirmed" if window_isolated
                else "single_swing_scope_unconfirmed"
            ),
        }
        output["analysis_scope"] = withheld_scope
    if completed and window_isolated and not _scope_matches_isolated_window(
        output.get("analysis_scope"), swing_window
    ):
        return AccuracyAnalysisResponse.model_validate({
            "status": "unavailable",
            "reason_code": "single_swing_scope_unconfirmed",
            "analysis_scope": withheld_scope,
        }).model_dump(mode="json", exclude_none=True)
    learned = value.get("learned_phase_analysis")
    if isinstance(learned, dict):
        projected_scope = output.get("analysis_scope")
        scope_blocks_learned = (
            not completed
            or window_isolated
            or (
                isinstance(projected_scope, dict)
                and (
                    projected_scope["isolation_applied"]
                    or not projected_scope["learned_eligible"]
                )
            )
            or projected_scope is None
        )
        learned_completed = learned.get("status") == "completed" and not scope_blocks_learned
        selected = {
            "status": "completed" if learned_completed else "unavailable",
            "events": _events(learned.get("events"), learned=True) if learned_completed else {},
        }
        if selected["status"] != "completed":
            selected["events"] = {}
            default_reason: ErrorCode = (
                "complete_swing_scope_unconfirmed"
                if (
                    window_isolated
                    or (
                        isinstance(projected_scope, dict)
                        and projected_scope["isolation_applied"]
                    )
                )
                else (
                    "single_swing_scope_unconfirmed"
                    if scope_blocks_learned and learned.get("status") == "completed"
                    else "temporal_inference_unavailable"
                )
            )
            selected["reason_code"] = (
                default_reason
                if scope_blocks_learned and learned.get("status") == "completed"
                else _reason(learned.get("reason_code"), default_reason)
            )
        metadata = learned.get("model_metadata", learned.get("model", {}))
        identity = {}
        if isinstance(metadata, dict):
            for key, supported in (
                ("model_version", "myswing.temporal_phase.v1"),
                ("feature_version", "body_relative_context.v3"),
                ("decoder_version", "ordered_coarse_phase.v2_gap_aware_support"),
            ):
                if metadata.get(key) == supported:
                    identity[key] = supported
            digest = learned.get("model_sha256", metadata.get("sha256"))
            if isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
                identity["sha256"] = digest
        if identity:
            selected["model"] = identity
        output["learned_phase_analysis"] = selected
    return AccuracyAnalysisResponse.model_validate(output).model_dump(
        mode="json", exclude_none=True
    )
