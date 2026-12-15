"""Shared pose and timeline contract for accuracy training and inference.

Raw observations are canonical whenever they exist. A service payload can also
carry a different tracked pose_sequence; that field must not silently become a
training input. An optional pose_sequence_kind='raw' explicitly asserts that the
alias equals raw_pose_sequence. Oracle studies require a separate explicit mode
and never produce a production-compatible input.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from app.services.analysis_timeline import AnalysisTimeline, timeline_from_preprocessing

PREDICTED_POSE = "predicted_pose"
ORACLE_POSE = "ground_truth_pose_oracle"
SOURCE_NAME_RESTORATION = "swap_bilateral_names_after_pixel_mirroring"


@dataclass(frozen=True)
class ValidatedAccuracyInput:
    """Canonical input without reindexing sparse or isolated swing samples.

    production_eligible means raw predicted-feature compatibility only. It does
    not establish model accuracy or approval to enable an experimental engine.
    Missing original_frame_count remains unknown; it is never inferred from the
    last observed pose. The full video timeline is retained in every case.
    """

    pose_sequence: list[Mapping[str, Any]]
    timeline: AnalysisTimeline
    source_frame_indices: tuple[int, ...]
    preprocessing: dict[str, Any]
    input_kind: str
    original_frame_count: int | None
    production_eligible: bool
    pose_label_transform: str


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _sequence(value: Any, name: str) -> Sequence:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence")
    return value


def _original_count(*values: Any) -> int | None:
    counts = [value for value in values if value is not None]
    for count in counts:
        _integer(count, "Original frame counts", minimum=1)
    if len(set(counts)) > 1:
        raise ValueError("Cached original frame counts disagree")
    return counts[0] if counts else None


def _validate_preprocessing(preprocessing: Mapping[str, Any]) -> AnalysisTimeline:
    """Reject type coercion that could change frame/geometry provenance."""
    if not isinstance(preprocessing, Mapping):
        raise ValueError("Accuracy preprocessing must be a mapping")
    _integer(preprocessing.get("frame_count"), "Analysis frame count")
    for name in ("video_width", "video_height"):
        _integer(preprocessing.get(name), name, minimum=1)
    for name in ("original_video_width", "original_video_height"):
        if name in preprocessing:
            _integer(preprocessing[name], name, minimum=1)
    if type(preprocessing.get("flip_horizontal", False)) is not bool:
        raise ValueError("Mirror history must use a boolean flip_horizontal/mirrored flag")
    if preprocessing.get("original_frame_count") is not None:
        _integer(preprocessing["original_frame_count"], "Original frame count", minimum=1)
    source_ids = preprocessing.get("source_frame_indices")
    if source_ids is not None:
        for source in _sequence(source_ids, "Source-frame mapping"):
            _integer(source, "Source frame ID")
    crop = preprocessing.get("normalization_crop_box")
    if crop is not None:
        crop = _sequence(crop, "Crop box")
        if len(crop) != 4:
            raise ValueError("Crop box must contain x, y, width, height")
        for index, value in enumerate(crop):
            _integer(value, "Crop coordinate", minimum=0 if index < 2 else 1)
    fps = preprocessing.get("verified_capture_fps")
    if fps is not None and (
        isinstance(fps, bool) or not isinstance(fps, Real) or not math.isfinite(fps) or fps <= 0
    ):
        raise ValueError("Verified capture FPS must be a positive finite number")
    pts = preprocessing.get("presentation_timestamps_seconds")
    if pts is not None:
        for timestamp in _sequence(pts, "Presentation timestamps"):
            if isinstance(timestamp, bool) or not isinstance(timestamp, Real):
                raise ValueError("Presentation timestamps must be numeric")
    return timeline_from_preprocessing(dict(preprocessing))


def _select_poses(
    payload: Mapping[str, Any], *, feature_source: str, allow_legacy_tracked: bool
) -> tuple[list[Mapping[str, Any]], str]:
    if feature_source not in {PREDICTED_POSE, ORACLE_POSE}:
        raise ValueError("Feature source must be predicted_pose or ground_truth_pose_oracle")
    if payload.get("feature_source", feature_source) != feature_source:
        raise ValueError("Declared pose feature source disagrees with the requested input mode")
    alias_kind = payload.get("pose_sequence_kind")
    if alias_kind not in {None, "raw", "legacy_tracked", ORACLE_POSE}:
        raise ValueError("Unknown pose_sequence_kind")
    if (alias_kind == ORACLE_POSE) != (feature_source == ORACLE_POSE) and alias_kind is not None:
        raise ValueError("pose_sequence_kind contradicts the declared feature source")
    if feature_source == ORACLE_POSE:
        selected = payload.get("pose_sequence")
        input_kind = ORACLE_POSE
    elif "raw_pose_sequence" in payload:
        selected = payload["raw_pose_sequence"]
        input_kind = "raw"
        if alias_kind == "raw" and payload.get("pose_sequence") != selected:
            raise ValueError("Explicit raw pose_sequence alias differs from raw_pose_sequence")
    elif allow_legacy_tracked:
        if alias_kind == "raw":
            raise ValueError("A raw alias declaration requires raw_pose_sequence")
        selected = payload.get("pose_sequence", [])
        input_kind = "legacy_tracked"
    else:
        raise ValueError(
            "Predicted temporal input requires raw_pose_sequence; tracked poses differ"
        )
    poses = list(_sequence(selected, "Selected pose sequence"))
    return poses, input_kind


def _finish(
    payload: Mapping[str, Any],
    preprocessing: dict[str, Any],
    *,
    feature_source: str,
    allow_legacy_tracked: bool,
) -> ValidatedAccuracyInput:
    timeline = _validate_preprocessing(preprocessing)
    poses, input_kind = _select_poses(
        payload, feature_source=feature_source, allow_legacy_tracked=allow_legacy_tracked
    )
    for name, expected in (
        ("video_width", timeline.analysis_width),
        ("video_height", timeline.analysis_height),
    ):
        if name in payload and _integer(payload[name], name, minimum=1) != expected:
            raise ValueError("Pose canvas dimensions disagree with the cache timeline")
    previous = -1
    has_observations = False
    mapped_sources = []
    for row in poses:
        if not isinstance(row, Mapping):
            raise ValueError("Pose rows must be mappings")
        frame = _integer(row.get("frame_index"), "Pose frame_index")
        if frame <= previous:
            raise ValueError("Pose frame_index values must be strictly increasing")
        previous = frame
        mapped_sources.append(timeline.source_frame(frame))
        names = set()
        for point in _sequence(row.get("keypoints", []), "Pose keypoints"):
            if not isinstance(point, Mapping):
                raise ValueError("Pose keypoints must be mappings")
            name = point.get("name")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("Keypoint names must be nonempty and unique within a frame")
            names.add(name)
            for field in ("x", "y", "confidence"):
                value = point.get(field)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, Real)
                    or not math.isfinite(value)
                ):
                    raise ValueError(f"Keypoint {field} must be finite numeric data")
            if not 0 <= point["confidence"] <= 1:
                raise ValueError("Keypoint confidence must be in [0, 1]")
            if type(point.get("is_interpolated", False)) is not bool:
                raise ValueError("Keypoint is_interpolated must be a boolean")
            has_observations = True
    if "source_frame_indices" in payload:
        declared = _sequence(payload["source_frame_indices"], "Per-pose source-frame mapping")
        for source in declared:
            _integer(source, "Per-pose source frame ID")
        if list(declared) != mapped_sources:
            raise ValueError("Cached pose source frames disagree with the video timeline")
    label_transform = payload.get("pose_label_transform", "none")
    if label_transform not in {"none", SOURCE_NAME_RESTORATION}:
        raise ValueError("Unknown pose anatomical-name restoration provenance")
    if timeline.mirrored and has_observations and label_transform != SOURCE_NAME_RESTORATION:
        raise ValueError(
            "Mirrored poses lack source-side label provenance; "
            "source anatomical-name restoration provenance is required"
        )
    if not timeline.mirrored and label_transform != "none":
        raise ValueError("Pose label restoration contradicts unmirrored video history")
    return ValidatedAccuracyInput(
        pose_sequence=poses,
        timeline=timeline,
        source_frame_indices=tuple(mapped_sources),
        preprocessing=preprocessing,
        input_kind=input_kind,
        original_frame_count=preprocessing.get("original_frame_count"),
        production_eligible=feature_source == PREDICTED_POSE and input_kind == "raw",
        pose_label_transform=label_transform,
    )


def validate_cached_accuracy_input(
    clip: Mapping[str, Any],
    *,
    feature_source: str = PREDICTED_POSE,
    expected_original_frame_count: int | None = None,
    allow_legacy_tracked: bool = False,
) -> ValidatedAccuracyInput:
    """Validate a cache before either training or service inference.

    Training supplies the manifest frame count. Legacy deterministic callers may
    leave an unknown original length unspecified, but any supplied declaration
    must agree and must bound the entire timeline, including unobserved frames.
    """
    if not isinstance(clip, Mapping) or not isinstance(clip.get("timeline"), Mapping):
        raise ValueError("Pose cache requires an explicit original-frame/coordinate timeline")
    timeline = clip["timeline"]
    if "source_frame_indices" not in timeline:
        raise ValueError("Cached timeline requires an explicit source-frame mapping")
    source_ids = _sequence(timeline["source_frame_indices"], "Timeline source-frame mapping")
    preprocessing = {
        "video_width": timeline.get("analysis_width"),
        "video_height": timeline.get("analysis_height"),
        "original_video_width": timeline.get("source_width"),
        "original_video_height": timeline.get("source_height"),
        "frame_count": len(source_ids),
        "source_frame_indices": list(source_ids),
        "normalization_crop_box": timeline.get("crop_box"),
        "flip_horizontal": timeline.get("mirrored", False),
        "presentation_timestamps_seconds": timeline.get("presentation_timestamps_seconds"),
        "verified_capture_fps": timeline.get("verified_capture_fps"),
    }
    legacy = clip.get("legacy_prediction") or {}
    if not isinstance(legacy, Mapping):
        raise ValueError("legacy_prediction must be a mapping when present")
    original_count = _original_count(
        clip.get("original_frame_count"),
        timeline.get("original_frame_count"),
        legacy.get("decoded_frames"),
        expected_original_frame_count,
    )
    if original_count is not None:
        preprocessing["original_frame_count"] = original_count
    validated = _finish(
        clip,
        preprocessing,
        feature_source=feature_source,
        allow_legacy_tracked=allow_legacy_tracked,
    )
    if "analysis_to_source_matrix" in timeline:
        matrix = np.asarray(timeline["analysis_to_source_matrix"], dtype=float)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or not np.allclose(
                matrix, validated.timeline.analysis_to_source_matrix, rtol=1e-9, atol=1e-6
            )
        ):
            raise ValueError("Cached transform disagrees with declared source geometry")
    if (
        "verified_capture_fps" in clip
        and clip["verified_capture_fps"] != validated.timeline.verified_capture_fps
    ):
        raise ValueError("Cached capture FPS declarations disagree")
    return validated


def validate_service_accuracy_input(
    pose_result: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    *,
    allow_legacy_tracked: bool = True,
) -> ValidatedAccuracyInput:
    """Validate live predicted poses; no service entry point accepts an oracle.

    A different tracked pose_sequence may coexist with canonical raw poses.
    Without raw poses, deterministic analysis can use explicitly ineligible
    legacy input. Temporal inference must require production_eligible=True.
    """
    if not isinstance(pose_result, Mapping) or not isinstance(preprocessing, Mapping):
        raise ValueError("Accuracy service input must contain mappings")
    canonical = dict(preprocessing)
    original_count = _original_count(
        preprocessing.get("original_frame_count"), pose_result.get("original_frame_count")
    )
    if original_count is not None:
        canonical["original_frame_count"] = original_count
    elif canonical.get("original_frame_count") is None:
        canonical.pop("original_frame_count", None)
    return _finish(
        pose_result,
        canonical,
        feature_source=PREDICTED_POSE,
        allow_legacy_tracked=allow_legacy_tracked,
    )
