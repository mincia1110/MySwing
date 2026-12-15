"""Optional evidence analysis shared by offline tools and the service shadow path."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.models.bat import BatDetectionResult, BatTrajectory
from app.models.pose import Keypoint, PoseResult
from app.services.analysis_timeline import timeline_from_preprocessing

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
) -> dict[str, Any]:
    """Analyze independent evidence; experimental failures are explicit data.

    This function never edits legacy phases or promotes a learned annotation
    boundary into confirmed bat/ball contact. It accepts raw observations first.
    """
    try:
        from app.pipeline.accuracy import analyze_sequence

        timeline = timeline_from_preprocessing(preprocessing)
        raw = pose_result.get("raw_pose_sequence", pose_result.get("pose_sequence", []))
        poses = deserialize_poses(raw)
        has_pose_observations = any(pose.keypoints for pose in poses)
        if (
            timeline.mirrored
            and has_pose_observations
            and pose_result.get("pose_label_transform")
            != "swap_bilateral_names_after_pixel_mirroring"
        ):
            raise ValueError(
                "Mirrored pose cache lacks source-side label provenance; re-extract video"
            )
        empty_frame_count = 0
        if not poses:
            # Empty observations preserve the video clock without inventing
            # landmarks. Observed bat evidence can still use this frame map.
            poses = [
                PoseResult(i, [], 0, False, 0.0, True)
                for i in range(len(timeline.source_frame_indices))
            ]
            empty_frame_count = len(poses)
        source_frames = [timeline.source_frame(p.frame_index) for p in poses]
        timestamps = (
            [timeline.capture_seconds(p.frame_index) for p in poses]
            if timeline.verified_capture_fps is not None
            else None
        )
        result = analyze_sequence(
            poses,
            video_width=timeline.analysis_width,
            video_height=timeline.analysis_height,
            source_frame_indices=source_frames,
            timestamps=timestamps,
            batting_direction=batting_direction,
            bat_trajectory=deserialize_bat(bat_result.get("bat_trajectory", {})),
        )
        result.update(
            status="completed",
            mode="shadow",
            timeline=timeline.to_dict(),
            pose_input_kind="raw" if "raw_pose_sequence" in pose_result else "legacy_tracked",
            pose_label_transform=pose_result.get("pose_label_transform", "none"),
        )
        result["diagnostics"].update(
            pose_observations_status="available" if has_pose_observations else "unavailable",
            pose_observations_reason=None if has_pose_observations else "no_pose_observations",
            empty_pose_frame_placeholders=empty_frame_count,
        )
        if temporal_model_path:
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
                result["learned_phase_analysis"] = learned
            except Exception as exc:
                logger.warning("Optional temporal inference unavailable: %s", exc)
                result["learned_phase_analysis"] = {"status": "unavailable", "reason": str(exc)}
        return result
    except Exception as exc:
        logger.exception("Experimental evidence analysis unavailable")
        return {
            "schema_version": 1,
            "status": "unavailable",
            "mode": "shadow",
            "events": {},
            "reason": str(exc),
        }


def analyze_cached_clip(clip: dict, *, temporal_model_path: str | None = None) -> dict:
    """Validate cached provenance, then use the service feature/inference path.

    Invalid cache geometry raises before inference. A supplied transform must
    agree with the declared crop/resize/mirror geometry: the debug renderer uses
    that stored transform, while inference reconstructs it from the declaration.
    """
    timeline = clip["timeline"]
    preprocessing = {
        "video_width": timeline["analysis_width"],
        "video_height": timeline["analysis_height"],
        "original_video_width": timeline["source_width"],
        "original_video_height": timeline["source_height"],
        "frame_count": len(timeline["source_frame_indices"]),
        "source_frame_indices": timeline["source_frame_indices"],
        "normalization_crop_box": timeline.get("crop_box"),
        "flip_horizontal": timeline.get("mirrored", False),
        "presentation_timestamps_seconds": timeline.get("presentation_timestamps_seconds"),
        "verified_capture_fps": timeline.get("verified_capture_fps"),
    }
    original_counts = [
        count
        for count in (
            clip.get("original_frame_count"),
            timeline.get("original_frame_count"),
            (clip.get("legacy_prediction") or {}).get("decoded_frames"),
        )
        if count is not None
    ]
    if any(type(count) is not int or count <= 0 for count in original_counts):
        raise ValueError("Cached original frame counts must be positive integers")
    if len(set(original_counts)) > 1:
        raise ValueError("Cached original frame counts disagree")
    if original_counts:
        preprocessing["original_frame_count"] = original_counts[0]
    canonical_timeline = timeline_from_preprocessing(preprocessing)
    if "analysis_to_source_matrix" in timeline:
        stored_matrix = np.asarray(timeline["analysis_to_source_matrix"], dtype=float)
        if (
            stored_matrix.shape != (3, 3)
            or not np.isfinite(stored_matrix).all()
            or not np.allclose(
                stored_matrix,
                canonical_timeline.analysis_to_source_matrix,
                rtol=1e-9,
                atol=1e-6,
            )
        ):
            raise ValueError("Cached transform disagrees with declared source geometry")
    pose_input = (
        {"raw_pose_sequence": clip["raw_pose_sequence"]}
        if "raw_pose_sequence" in clip
        else {"pose_sequence": clip.get("pose_sequence", [])}
    )
    pose_input["pose_label_transform"] = clip.get("pose_label_transform", "none")
    if "source_frame_indices" in clip:
        sequence = pose_input.get("raw_pose_sequence", pose_input.get("pose_sequence", []))
        mapped_sources = [canonical_timeline.source_frame(row["frame_index"]) for row in sequence]
        if list(clip["source_frame_indices"]) != mapped_sources:
            raise ValueError("Cached pose source frames disagree with the video timeline")
    result = run_accuracy_analysis(
        pose_input,
        clip.get("bat_result", {}),
        preprocessing,
        batting_direction=clip.get("batting_direction") or "right",
        temporal_model_path=temporal_model_path,
    )
    result["handedness_provenance"] = {
        "known": clip.get("batting_direction") in {"left", "right"},
        "value": clip.get("batting_direction"),
        "fallback": "right convention; lead-foot anatomical identity not established",
    }
    return result
