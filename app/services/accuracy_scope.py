"""Keep experimental evidence on the same selected swing as the legacy report.

Window bounds use original analysis-frame numbers. The full video timeline is
never shortened or renumbered. Candidate metadata is evidence of scope, not
ground truth about the number of physical swings or contact events.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from app.services.analysis_timeline import timeline_from_preprocessing


@dataclass(frozen=True)
class AccuracyScope:
    pose_result: dict[str, Any]
    bat_result: dict[str, Any]
    metadata: dict[str, Any]
    learned_eligible: bool
    learned_reason: str | None


def _integer(value: Any) -> bool:
    return type(value) is int


def _candidate_assurance(
    window: Mapping[str, Any] | None,
    bounds: tuple[int, int] | None,
    frame_count: int,
) -> tuple[bool, int | None, bool]:
    """Return coherent single-candidate support, count, and explicit multiplicity."""
    if window is None:
        return False, None, False
    count = window.get("candidate_count")
    count = count if _integer(count) and count > 0 else None
    multiple = window.get("multiple_swing_detected")
    candidates = window.get("candidates")
    explicit_multiple = (
        multiple is True
        or (count is not None and count > 1)
        or (isinstance(candidates, (list, tuple)) and len(candidates) > 1)
    )
    if type(multiple) is not bool or count is None or multiple != (count > 1):
        return False, count, explicit_multiple
    if not isinstance(candidates, (list, tuple)) or len(candidates) != count:
        return False, count, explicit_multiple
    intervals = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            return False, count, explicit_multiple
        start, end, peak = (
            candidate.get(key) for key in ("start_frame", "end_frame", "peak_frame")
        )
        if not all(_integer(value) for value in (start, end, peak)):
            return False, count, explicit_multiple
        if not 0 <= start <= peak <= end < frame_count:
            return False, count, explicit_multiple
        intervals.append((start, end, peak))
    intervals.sort()
    if any(second[0] <= first[1] for first, second in zip(intervals, intervals[1:])):
        return False, count, explicit_multiple
    anchor = window.get("selected_impact_frame")
    if not _integer(anchor):
        return False, count, explicit_multiple
    if bounds is None:
        supported = count == 1 and intervals[0][0] <= anchor <= intervals[0][1]
        return supported, count, explicit_multiple
    start, end = bounds
    intersecting = [
        candidate for candidate in intervals if candidate[0] <= end and candidate[1] >= start
    ]
    if len(intersecting) != 1:
        return False, count, explicit_multiple
    first, last, _ = intersecting[0]
    return start <= first <= anchor <= last <= end, count, explicit_multiple


def _scoped_pose_rows(rows: list[dict], start: int, end: int) -> tuple[list[dict], int]:
    retained = {}
    for row in rows:
        index = row.get("frame_index")
        if not _integer(index):
            raise ValueError("Pose scope requires integer analysis-frame indices")
        if start <= index <= end:
            if index in retained:
                raise ValueError("Pose scope requires unique analysis-frame indices")
            retained[index] = row
    placeholders = 0
    output = []
    for index in range(start, end + 1):
        if index in retained:
            output.append(retained[index])
        else:
            # A decoded frame exists, but no body observation does. Keeping its
            # clock position permits bat-only evidence without inventing a pose.
            output.append(
                {
                    "frame_index": index,
                    "keypoints": [],
                    "person_id": 0,
                    "is_primary_batter": False,
                    "overall_confidence": 0.0,
                    "is_low_confidence": True,
                }
            )
            placeholders += 1
    return output, placeholders


def scope_accuracy_inputs(
    pose_result: Mapping[str, Any],
    bat_result: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    *,
    swing_window: Mapping[str, Any] | None = None,
    single_swing_confirmed: bool = False,
) -> AccuracyScope:
    """Return independent copies scoped to the already selected analysis window.

    A caller can explicitly declare a curated single-swing input. This is never
    inferred from filenames, phase labels, or successful load/stride detection.
    A declaration cannot override known multiple candidates left unisolated.
    It also cannot establish that a legacy-isolated subwindow retains all three
    learned annotation phases; learned decoding always abstains on these crops.
    Malformed claimed isolation fails closed instead of restoring the full clip.
    """
    if type(single_swing_confirmed) is not bool:
        raise ValueError("single_swing_confirmed must be a boolean")
    if swing_window is not None and not isinstance(swing_window, Mapping):
        raise ValueError("Swing window must be a mapping or None")
    timeline = timeline_from_preprocessing(dict(preprocessing))
    frame_count = len(timeline.source_frame_indices)
    isolated = False
    bounds = None
    if swing_window is not None:
        isolation = swing_window.get("isolation_applied", False)
        if type(isolation) is not bool:
            raise ValueError("Swing isolation flag must be a boolean")
        isolated = isolation
        if isolated:
            start, end = (swing_window.get(key) for key in ("start_frame", "end_frame"))
            if not all(_integer(value) for value in (start, end)):
                raise ValueError("Isolated swing bounds must be integer analysis-frame indices")
            if not 0 <= start <= end < frame_count:
                raise ValueError("Isolated swing window is outside the video timeline")
            bounds = (start, end)

    scoped_pose = deepcopy(dict(pose_result))
    scoped_bat = deepcopy(dict(bat_result))
    placeholder_count = 0
    primary_key = "raw_pose_sequence" if "raw_pose_sequence" in scoped_pose else "pose_sequence"
    pose_bounds = bounds
    if pose_bounds is None and frame_count and not scoped_pose.get(primary_key):
        pose_bounds = (0, frame_count - 1)
    if pose_bounds is not None:
        start, end = pose_bounds
        for key in {primary_key, "pose_sequence"}:
            if key in scoped_pose or key == primary_key:
                rows, placeholders = _scoped_pose_rows(scoped_pose.get(key, []), start, end)
                scoped_pose[key] = rows
                if key == primary_key:
                    placeholder_count = placeholders
    if bounds is not None:
        start, end = bounds
        detections = scoped_bat.get("bat_trajectory", {}).get("detections", [])
        retained = []
        for detection in detections:
            index = detection.get("frame_index")
            if not _integer(index):
                raise ValueError("Bat scope requires integer analysis-frame indices")
            if start <= index <= end:
                retained.append(detection)
        # Full-clip speed/failure arrays must not masquerade as scoped evidence.
        # The accuracy engine derives its own motion from the retained detections.
        scoped_bat["bat_trajectory"] = {"detections": retained}

    supported, candidate_count, explicit_multiple = _candidate_assurance(
        swing_window, bounds, frame_count
    )
    if supported:
        status = "isolated_single_candidate" if isolated else "full_clip_single_candidate"
        reason = "selected_candidate_isolated" if isolated else "one_substantial_candidate"
    elif single_swing_confirmed and frame_count and not explicit_multiple:
        status = "isolated_window_unconfirmed" if isolated else "full_clip_declared_single_swing"
        reason = (
            "selected_window_single_swing_unconfirmed"
            if isolated
            else "caller_declared_single_swing"
        )
        supported = not isolated
    else:
        status = "isolated_window_unconfirmed" if isolated else "full_clip_unconfirmed"
        reason = (
            "selected_window_single_swing_unconfirmed"
            if isolated
            else "single_swing_scope_unconfirmed"
        )
    if isolated:
        # The legacy selector isolates a motion burst plus heuristic context.
        # One candidate does not establish a complete preparation/swing/finish
        # sequence. The learned decoder forces all three phases, so it must not
        # localize boundaries on such a crop even if the full clip was declared
        # to contain one complete swing. Independent evidence keeps its window.
        supported = False
        reason = "selected_window_complete_swing_unconfirmed"
    if not frame_count:
        supported = False
        reason = "empty_video_timeline"
    displayed_bounds = (
        bounds if bounds is not None else ((0, frame_count - 1) if frame_count else None)
    )
    metadata = {
        "schema_version": 1,
        "status": status,
        "analysis_frame_start": displayed_bounds[0] if displayed_bounds else None,
        "analysis_frame_end": displayed_bounds[1] if displayed_bounds else None,
        "source_frame_start": timeline.source_frame(displayed_bounds[0])
        if displayed_bounds
        else None,
        "source_frame_end": timeline.source_frame(displayed_bounds[1])
        if displayed_bounds
        else None,
        "candidate_count": candidate_count,
        "isolation_applied": isolated,
        "learned_eligible": supported,
        "reason": reason,
        "empty_pose_frame_placeholders": placeholder_count,
    }
    return AccuracyScope(
        scoped_pose, scoped_bat, metadata, supported, None if supported else reason
    )
