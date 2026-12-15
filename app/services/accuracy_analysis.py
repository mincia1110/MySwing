"""Optional evidence analysis shared by offline tools and the service shadow path."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from celery.exceptions import SoftTimeLimitExceeded

from app.models.bat import BatDetectionResult, BatTrajectory
from app.models.pose import Keypoint, PoseResult
from app.schemas.accuracy import public_accuracy_analysis
from app.services.accuracy_input import (
    validate_cached_accuracy_input,
    validate_service_accuracy_input,
)
from app.services.accuracy_scope import scope_accuracy_inputs

logger = logging.getLogger(__name__)


def deserialize_poses(data: list[dict]) -> list[PoseResult]:
    return [
        PoseResult(
            frame_index=row["frame_index"],
            keypoints=[
                Keypoint(
                    x=kp["x"],
                    y=kp["y"],
                    z=kp.get("z", 0.0),
                    confidence=kp["confidence"],
                    name=kp["name"],
                    is_interpolated=kp.get("is_interpolated", False),
                )
                for kp in row.get("keypoints", [])
            ],
            person_id=row.get("person_id", 0),
            is_primary_batter=row.get("is_primary_batter", True),
            overall_confidence=row.get("overall_confidence", 0.0),
            is_low_confidence=row.get("is_low_confidence", False),
        )
        for row in data
    ]


def deserialize_bat(data: dict) -> BatTrajectory:
    return BatTrajectory(
        detections=[
            BatDetectionResult(
                frame_index=row["frame_index"],
                detected=row["detected"],
                position=tuple(row["position"]),
                orientation_angle=row["orientation_angle"],
                length_pixels=row["length_pixels"],
                confidence=row["confidence"],
                is_predicted=row["is_predicted"],
                coordinate_space=row.get("coordinate_space", "pixel"),
                bat_head_position=tuple(row["bat_head_position"])
                if row.get("bat_head_position")
                else None,
            )
            for row in data.get("detections", [])
        ]
    )


def run_accuracy_analysis(
    pose_result: dict[str, Any],
    bat_result: dict[str, Any],
    preprocessing: dict[str, Any],
    *,
    batting_direction: str = "right",
    temporal_model_path: str | None = None,
    swing_window: dict | None = None,
    single_swing_confirmed: bool = False,
    public_output: bool = True,
) -> dict[str, Any]:
    """Analyze independent evidence; experimental failures are explicit data.

    This function never edits legacy phases or promotes a learned annotation
    boundary into confirmed bat/ball contact. Public service output is an
    allowlist; offline callers explicitly opt into detailed research evidence.
    Worker cancellation/time limits always propagate to task failure handling.
    """
    error_code = "invalid_analysis_input"
    try:
        from app.pipeline.accuracy import analyze_sequence

        validated = validate_service_accuracy_input(pose_result, preprocessing)
        timeline = validated.timeline
        scope = scope_accuracy_inputs(
            pose_result, bat_result, validated.preprocessing,
            swing_window=swing_window, single_swing_confirmed=single_swing_confirmed,
        )
        scoped_pose, scoped_bat = scope.pose_result, scope.bat_result
        raw = scoped_pose.get("raw_pose_sequence", scoped_pose.get("pose_sequence", []))
        poses = deserialize_poses(raw)
        has_pose_observations = any(pose.keypoints for pose in poses)
        source_frames = [timeline.source_frame(p.frame_index) for p in poses]
        timestamps = (
            [timeline.capture_seconds(p.frame_index) for p in poses]
            if timeline.verified_capture_fps is not None
            else None
        )
        error_code = "analysis_unavailable"
        result = analyze_sequence(
            poses,
            video_width=timeline.analysis_width,
            video_height=timeline.analysis_height,
            source_frame_indices=source_frames,
            timestamps=timestamps,
            batting_direction=batting_direction,
            bat_trajectory=deserialize_bat(scoped_bat.get("bat_trajectory", {})),
        )
        result.update(
            status="completed",
            mode="shadow",
            timeline=timeline.to_dict(),
            pose_input_kind=validated.input_kind,
            pose_label_transform=validated.pose_label_transform,
            analysis_scope=scope.metadata,
        )
        result["diagnostics"].update(
            pose_observations_status="available" if has_pose_observations else "unavailable",
            pose_observations_reason=None if has_pose_observations else "no_pose_observations",
            empty_pose_frame_placeholders=scope.metadata["empty_pose_frame_placeholders"],
        )
        if temporal_model_path and not scope.learned_eligible:
            result["learned_phase_analysis"] = {
                "status": "unavailable",
                "reason_code": (
                    "complete_swing_scope_unconfirmed" if scope.metadata["isolation_applied"]
                    else "single_swing_scope_unconfirmed"
                ),
                "reason": scope.learned_reason,
            }
        elif temporal_model_path:
            temporal_error_code = "temporal_model_unavailable"
            try:
                from app.pipeline.accuracy.learned import TemporalPhaseModel

                if "raw_pose_sequence" not in pose_result:
                    raise ValueError(
                        "Temporal inference requires raw poses matching its training input"
                    )
                model = TemporalPhaseModel.load(temporal_model_path)
                provenance = model.metadata.get("provenance", {})
                if provenance.get("feature_source") != "predicted_pose":
                    raise ValueError("Service inference requires a predicted-pose trained model")
                temporal_error_code = "temporal_inference_unavailable"
                learned = model.predict_pose_sequence(
                    poses,
                    video_width=timeline.analysis_width,
                    video_height=timeline.analysis_height,
                    source_frame_indices=source_frames,
                    timestamps=timestamps,
                    timestamps_verified=timeline.verified_capture_fps is not None,
                )
                learned["model_sha256"] = hashlib.sha256(
                    Path(temporal_model_path).read_bytes()
                ).hexdigest()
                learned["status"] = "completed"
                # Validate while this optional stage is still isolated from the
                # legacy result's JSONB transaction, including nested metadata.
                json.dumps(learned, allow_nan=False)
                result["learned_phase_analysis"] = learned
            except SoftTimeLimitExceeded:
                raise
            except Exception as exc:
                logger.warning("Optional temporal inference unavailable", exc_info=True)
                result["learned_phase_analysis"] = {
                    "status": "unavailable", "reason_code": temporal_error_code,
                }
                if not public_output:
                    result["learned_phase_analysis"]["reason"] = str(exc)
        error_code = "invalid_analysis_output"
        json.dumps(result, allow_nan=False)
        return public_accuracy_analysis(result) if public_output else result
    except SoftTimeLimitExceeded:
        raise
    except Exception as exc:
        logger.exception("Experimental evidence analysis unavailable")
        failure = {
            "schema_version": 1,
            "status": "unavailable",
            "mode": "shadow",
            "events": {},
            "reason_code": error_code,
        }
        if not public_output:
            failure["reason"] = str(exc)
        return public_accuracy_analysis(failure) if public_output else failure


def analyze_cached_clip(
    clip: dict, *, temporal_model_path: str | None = None,
    single_swing_confirmed: bool = False,
    expected_original_frame_count: int | None = None,
) -> dict:
    """Validate cached provenance, then use the service feature/inference path.

    Invalid cache geometry raises before inference. A supplied transform must
    agree with the declared crop/resize/mirror geometry: the debug renderer uses
    that stored transform, while inference reconstructs it from the declaration.
    """
    validated = validate_cached_accuracy_input(
        clip,
        expected_original_frame_count=expected_original_frame_count,
        allow_legacy_tracked=True,
    )
    pose_input = (
        {"raw_pose_sequence": validated.pose_sequence}
        if validated.input_kind == "raw"
        else {"pose_sequence": validated.pose_sequence}
    )
    pose_input["pose_label_transform"] = validated.pose_label_transform
    result = run_accuracy_analysis(
        pose_input,
        clip.get("bat_result", {}),
        validated.preprocessing,
        batting_direction=clip.get("batting_direction") or "right",
        temporal_model_path=temporal_model_path,
        swing_window=(clip.get("legacy_phases") or {}).get("swing_window"),
        single_swing_confirmed=single_swing_confirmed,
        public_output=False,
    )
    result["handedness_provenance"] = {
        "known": clip.get("batting_direction") in {"left", "right"},
        "value": clip.get("batting_direction"),
        "fallback": "right convention; lead-foot anatomical identity not established",
    }
    return result
