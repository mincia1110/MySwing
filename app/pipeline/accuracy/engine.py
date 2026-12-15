"""Experimental independent-event engine for one complete offline swing clip.

All event detectors inspect the full clip.  There is no required Load -> Stride
-> Rotation state chain.  The minimum-cost motion decoder in ``signals`` uses
future and past samples and retains every candidate interval.  Selection never
turns a body-motion proxy into observed ball contact or physical ground contact.

This engine intentionally remains opt-in until matched, independent real-video
evaluation supports promotion.  Its scores are *uncalibrated evidence scores*.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

import numpy as np

from app.models.bat import BatTrajectory
from app.models.pose import PoseResult
from app.pipeline.accuracy.config import AccuracyConfig
from app.pipeline.accuracy.refinement import RefinedSequence, refine_pose_sequence
from app.pipeline.accuracy.signals import (
    MotionSignal,
    build_motion_signal,
    masked_derivative,
    pose_motion_signals,
)

SCHEMA_VERSION = "myswing.accuracy.v1"
ENGINE_VERSION = "0.1.0"


def _json_array(array: np.ndarray) -> list:
    if np.issubdtype(array.dtype, np.floating):
        result = array.astype(object)
        result[~np.isfinite(array)] = None
        return result.tolist()
    return array.tolist()


def _unavailable(
    reason: str, *, evidence: Sequence[str] = (), semantic: str = "motion_proxy"
) -> dict:
    return {
        "status": "unavailable",
        "frame_index": None,
        "source_frame": None,
        "sample_index": None,
        "timestamp_seconds": None,
        "timestamp_verified": False,
        "temporal_support": None,
        "score": None,
        "score_kind": "uncalibrated_evidence_score",
        "semantic": semantic,
        "evidence": list(evidence),
        "reason": reason,
    }


def _event(
    sequence: RefinedSequence,
    sample: int,
    *,
    support: tuple[int, int],
    score: float,
    evidence: Sequence[str],
    reason: str,
    semantic: str,
) -> dict:
    first, last = support
    first = max(0, min(first, len(sequence.source_frames) - 1))
    last = max(first, min(last, len(sequence.source_frames) - 1))
    # Event decisions use centred three-sample speed filtering.  Include its
    # neighbouring observations rather than presenting an artificially narrow
    # local evidence window; never extend it across a source discontinuity.
    if first > 0 and sequence.continuous[first]:
        first -= 1
    if last + 1 < len(sequence.source_frames) and sequence.continuous[last + 1]:
        last += 1
    return {
        "status": "estimated",
        "frame_index": int(sequence.analysis_frames[sample]),
        "source_frame": int(sequence.source_frames[sample]),
        "sample_index": int(sample),
        "timestamp_seconds": None
        if sequence.timestamps is None
        else float(sequence.timestamps[sample]),
        "timestamp_verified": sequence.timestamps is not None,
        "temporal_support": {
            "source_frame_start": int(sequence.source_frames[first]),
            "source_frame_end": int(sequence.source_frames[last]),
            "kind": "evidence_window_not_statistical_ci",
            "decoder_context": "full_continuous_run_local_support_shown",
        },
        "score": float(np.clip(score, 0, 1)),
        "score_kind": "uncalibrated_evidence_score",
        "semantic": semantic,
        "evidence": list(evidence),
        "reason": reason,
    }


def _interval_public(interval: dict, sequence: RefinedSequence, *, kind: str) -> dict:
    start, end = interval["start_sample"], interval["end_sample"]
    return {
        **interval,
        "kind": kind,
        "source_frame_start": int(sequence.source_frames[max(0, start - 1)]),
        "source_frame_end": int(sequence.source_frames[end]),
        "timestamp_start_seconds": None
        if sequence.timestamps is None
        else float(sequence.timestamps[max(0, start - 1)]),
        "timestamp_end_seconds": None
        if sequence.timestamps is None
        else float(sequence.timestamps[end]),
    }


def _ranked(signal: MotionSignal) -> list[dict]:
    return sorted(signal.intervals, key=lambda item: (-item["ranking_score"], item["start_sample"]))


def _event_quality(signal: MotionSignal, interval: dict) -> float:
    start, end = interval["start_sample"], interval["end_sample"]
    peak = float(np.max(signal.speed_smoothed[start : end + 1]))
    contrast = peak / (peak + float(signal.threshold or 1))
    return contrast * interval["mean_keypoint_confidence"]


def _stable_after(
    signal: MotionSignal, interval: dict, sequence: RefinedSequence, config: AccuracyConfig
) -> tuple[int, int] | None:
    start = interval["end_sample"] + 1
    end = start + config.min_stable_samples - 1
    if end >= len(sequence.source_frames) or signal.threshold is None:
        return None
    if not sequence.continuous[start : end + 1].all():
        return None
    speeds = signal.speed_smoothed[start : end + 1]
    if not np.isfinite(speeds).all() or np.any(speeds > signal.threshold):
        return None
    return start, end


def _peak(signal: MotionSignal, interval: dict) -> tuple[int, tuple[int, int]]:
    start, end = interval["start_sample"], interval["end_sample"]
    peak = start + int(np.argmax(signal.speed_smoothed[start : end + 1]))
    maximum = signal.speed_smoothed[peak]
    left, right = peak, peak
    while left > start and signal.speed_smoothed[left - 1] >= 0.9 * maximum:
        left -= 1
    while right < end and signal.speed_smoothed[right + 1] >= 0.9 * maximum:
        right += 1
    # The estimate is a velocity over two frames; include that temporal support.
    return peak, (max(0, left - 1), right)


def _signal_curve(signal: MotionSignal, *, unit: str | None = None, scale: float = 1.0) -> dict:
    return {
        "values": _json_array(signal.speed * scale),
        "smoothed_values": _json_array(signal.speed_smoothed * scale),
        "acceleration": _json_array(signal.acceleration * scale),
        "unit": unit or signal.unit,
        "acceleration_unit": (unit or signal.unit)
        + ("_per_second" if "second" in (unit or signal.unit) else "_per_source_frame"),
        "activity_score": _json_array(signal.activity_score),
        "score_kind": "uncalibrated_activity_score",
        "threshold": None if signal.threshold is None else signal.threshold * scale,
        "valid_mask": np.isfinite(signal.speed).tolist(),
        "motion_mask": signal.motion_mask.tolist(),
    }


def _empty_reason(signal: MotionSignal, sequence: RefinedSequence, label: str) -> str:
    if sequence.scale_pixels is None:
        return "projected_body_reference_unavailable"
    if not signal.valid.any():
        return f"usable_{label}_observations_unavailable"
    if np.isfinite(signal.speed).sum() < 3:
        return f"insufficient_continuous_{label}_observations"
    return f"no_resolved_{label}_motion_burst_absence_not_established"


def _bat_motion(
    sequence: RefinedSequence,
    trajectory: BatTrajectory | None,
    width: int,
    height: int,
    config: AccuracyConfig,
) -> tuple[MotionSignal, dict, float]:
    n = len(sequence.source_frames)
    heads = np.full((n, 2), np.nan)
    predicted_heads = np.full((n, 2), np.nan)
    observed = np.zeros(n, dtype=bool)
    predicted = np.zeros(n, dtype=bool)
    confidence = np.zeros(n)
    by_analysis_frame = {int(frame): i for i, frame in enumerate(sequence.analysis_frames)}
    unsupported_space = 0
    outside_map = 0
    if trajectory is not None:
        for detection in sorted(
            trajectory.detections, key=lambda item: (item.frame_index, item.confidence)
        ):
            i = by_analysis_frame.get(detection.frame_index)
            if i is None:
                outside_map += 1
                continue
            if not detection.detected or detection.bat_head_position is None:
                continue
            position = np.asarray(detection.bat_head_position, dtype=float)
            if position.shape != (2,) or not np.isfinite(position).all():
                continue
            if detection.coordinate_space == "normalized":
                position = position * np.array([width, height])
            elif detection.coordinate_space != "pixel":
                unsupported_space += 1
                continue
            if detection.is_predicted:
                predicted_heads[i] = position
                predicted[i] = True
            elif (
                math.isfinite(detection.confidence)
                and config.min_keypoint_confidence <= detection.confidence <= 1
            ):
                heads[i] = position
                confidence[i] = detection.confidence
                observed[i] = True
    # Image motion can be measured without any body landmarks.  The diagonal is
    # only an image-relative noise reference; output remains pixels/time unit.
    image_reference = math.hypot(width, height)
    bat_config = replace(config, motion_noise_floor_scale=0.001, min_motion_samples=3)
    motion = build_motion_signal(
        heads / image_reference,
        observed,
        confidence,
        observed.astype(np.int64),
        sequence,
        bat_config,
        min_travel=0.01,
    )
    metadata = {
        "coordinate_space": "pixel",
        "head_xy": _json_array(heads),
        "observed_mask": observed.tolist(),
        "confidence": confidence.tolist(),
        "predicted_head_xy": _json_array(predicted_heads),
        "predicted_mask": predicted.tolist(),
        "provenance": "image_observed_nonpredicted_heads",
        "provenance_limit": "detector_observation_flag_does_not_certify_bat_localization_accuracy",
        "detections_outside_pose_frame_map": outside_map,
        "unsupported_coordinate_space_count": unsupported_space,
        "predictions_excluded_from_event_evidence": True,
    }
    return motion, metadata, image_reference


def _joint_curves(sequence: RefinedSequence) -> tuple[dict, dict]:
    n, k, _ = sequence.refined_xy.shape
    velocity = np.full((n, k, 2), np.nan)
    acceleration = np.full((n, k, 2), np.nan)
    for j in range(k):
        velocity[:, j] = masked_derivative(
            sequence.refined_xy[:, j],
            sequence.usable_mask[:, j],
            sequence.time_values,
            sequence.continuous,
        )
        valid_velocity = np.isfinite(velocity[:, j]).all(axis=1)
        acceleration[:, j] = masked_derivative(
            velocity[:, j], valid_velocity, sequence.time_values, sequence.continuous
        )
    time_unit = "second" if sequence.timestamps is not None else "source_frame"
    speed = {
        "values": _json_array(np.linalg.norm(velocity, axis=2)),
        "vectors_xy": _json_array(velocity),
        "names": list(sequence.names),
        "unit": f"pixels_per_{time_unit}",
        "camera_motion_compensated": False,
    }
    accel = {
        "values": _json_array(np.linalg.norm(acceleration, axis=2)),
        "vectors_xy": _json_array(acceleration),
        "names": list(sequence.names),
        "unit": f"pixels_per_{time_unit}_squared",
        "camera_motion_compensated": False,
    }
    return speed, accel


def analyze_sequence(
    pose_sequence: Sequence[PoseResult],
    *,
    video_width: int,
    video_height: int,
    source_frame_indices: Sequence[int] | None = None,
    timestamps: Sequence[float] | None = None,
    batting_direction: str = "right",
    bat_trajectory: BatTrajectory | None = None,
    config: AccuracyConfig | None = None,
) -> dict:
    """Analyze complete source-aligned pose tracks and optional observed bat heads.

    ``frame_index`` in each result is the input PoseResult's analysis index;
    ``source_frame`` is the original video index; ``sample_index`` indexes arrays.
    No FPS is inferred.  Only pass timestamps when capture time is verified.
    Anatomy follows keypoint names: mirroring x alone must not silently swap
    anatomical names or change batting direction.  If a transform relabels both
    sides, its caller must transform batting direction consistently as well.
    """
    if batting_direction not in {"right", "left"}:
        raise ValueError("batting_direction must be 'right' or 'left'")
    cfg = config or AccuracyConfig()
    sequence = refine_pose_sequence(
        pose_sequence,
        video_width=video_width,
        video_height=video_height,
        source_frame_indices=source_frame_indices,
        timestamps=timestamps,
        config=cfg,
    )
    signals = pose_motion_signals(sequence, batting_direction, cfg)
    hand, foot, body = signals["hand"], signals["foot"], signals["body"]
    events = {
        "body_motion_onset": _unavailable(_empty_reason(body, sequence, "body")),
        "foot_motion_onset": _unavailable(_empty_reason(foot, sequence, "foot")),
        "foot_plant_candidate": _unavailable(
            _empty_reason(foot, sequence, "foot"), semantic="ankle_settle_proxy_not_ground_contact"
        ),
        "hand_motion_onset": _unavailable(_empty_reason(hand, sequence, "hand")),
        "peak_hand_speed": _unavailable(
            _empty_reason(hand, sequence, "hand"), semantic="projected_hand_speed_peak_not_contact"
        ),
        "bat_speed_peak": _unavailable(
            "no_sustained_image_observed_bat_head_motion",
            semantic="image_bat_head_speed_peak_not_contact",
        ),
        "motion_end": _unavailable(_empty_reason(hand, sequence, "hand")),
        "contact": _unavailable(
            "ball_bat_contact_not_directly_observed_by_this_engine",
            evidence=["hand_and_bat_speed_peaks_do_not_identify_physical_contact"],
            semantic="physical_ball_bat_contact",
        ),
    }
    hand_ranked = _ranked(hand)
    hand_peak: int | None = None
    if hand_ranked:
        interval = hand_ranked[0]
        start = interval["start_sample"]
        hand_peak, support = _peak(hand, interval)
        quality = _event_quality(hand, interval)
        evidence = [
            "wrist_motion_relative_to_bilateral_shoulder_hip_centre",
            "observed_keypoints_only",
            "full_clip_minimum_cost_motion_segmentation",
        ]
        events["hand_motion_onset"] = _event(
            sequence,
            start,
            support=(max(0, start - 1), min(hand_peak, start + 1)),
            score=quality,
            evidence=evidence,
            reason="onset_of_selected_relative_hand_motion_burst_forward_swing_semantics_unverified",
            semantic="main_hand_motion_onset_proxy",
        )
        events["peak_hand_speed"] = _event(
            sequence,
            hand_peak,
            support=support,
            score=quality,
            evidence=evidence,
            reason="maximum_smoothed_projected_hand_speed_in_strongest_integrated_motion_burst",
            semantic="projected_hand_speed_peak_not_contact",
        )
        stable = _stable_after(hand, interval, sequence, cfg)
        if stable is not None:
            events["motion_end"] = _event(
                sequence,
                stable[0],
                support=(interval["end_sample"], stable[1]),
                score=quality,
                evidence=evidence + ["subsequent_continuous_low_relative_hand_speed"],
                reason="relative_hand_motion_settled_after_selected_burst",
                semantic="hand_motion_settle_proxy",
            )
        else:
            events["motion_end"] = _unavailable(
                "selected_hand_burst_has_no_continuously_observed_stable_suffix"
            )
    body_ranked = _ranked(body)
    if body_ranked:
        interval = body_ranked[0]
        start = interval["start_sample"]
        events["body_motion_onset"] = _event(
            sequence,
            start,
            support=(max(0, start - 1), min(interval["end_sample"], start + 1)),
            score=_event_quality(body, interval),
            evidence=["bilateral_shoulders_relative_to_hip_centre", "independent_full_clip_search"],
            reason="onset_of_strongest_body_configuration_motion_burst_load_semantics_unverified",
            semantic="body_configuration_motion_onset_proxy",
        )

    foot_candidates: list[dict] = []
    foot_ranked = _ranked(foot)
    lead_name = "left_ankle" if batting_direction == "right" else "right_ankle"
    foot_evidence = [
        f"{lead_name}_relative_to_other_ankle",
        "lateral_or_vertical_travel_allowed",
        "not_conditioned_on_load_or_hand_detection",
        "no_interpolated_or_ambiguous_ankle_evidence",
    ]
    selectable_foot: list[tuple[float, dict, dict]] = []
    for interval in foot_ranked:
        stable = _stable_after(foot, interval, sequence, cfg)
        if stable is None:
            continue
        candidate = _event(
            sequence,
            stable[0],
            support=(interval["end_sample"], stable[1]),
            score=_event_quality(foot, interval),
            evidence=foot_evidence
            + ["preceding_resolved_ankle_separation_motion", "subsequent_sustained_2d_stability"],
            reason="ankle_separation_settled_after_motion_ground_contact_not_observed",
            semantic="ankle_settle_proxy_not_ground_contact",
        )
        distance = (
            0.0
            if hand_peak is None
            else abs(stable[0] - hand_peak) / max(1, len(sequence.source_frames))
        )
        rank = interval["ranking_score"] / (1 + distance)
        # Soft global context ranks independent candidates.  No prerequisite or
        # hard ordering can suppress a foot event before a missing/late load.
        selectable_foot.append((rank, interval, candidate))
    selectable_foot.sort(key=lambda item: (-item[0], item[1]["start_sample"]))
    foot_candidates = [candidate for _, _, candidate in selectable_foot]
    selected_foot = (
        selectable_foot[0][1] if selectable_foot else (foot_ranked[0] if foot_ranked else None)
    )
    if selected_foot is not None:
        start = selected_foot["start_sample"]
        events["foot_motion_onset"] = _event(
            sequence,
            start,
            support=(max(0, start - 1), min(selected_foot["end_sample"], start + 1)),
            score=_event_quality(foot, selected_foot),
            evidence=foot_evidence,
            reason="independently_detected_2d_ankle_separation_motion",
            semantic="relative_foot_motion_onset_proxy",
        )
        if foot_candidates:
            events["foot_plant_candidate"] = foot_candidates[0]
        else:
            events["foot_plant_candidate"] = _unavailable(
                "foot_motion_has_no_continuously_observed_stable_suffix_ground_contact_unknown",
                evidence=foot_evidence,
                semantic="ankle_settle_proxy_not_ground_contact",
            )

    bat_signal, bat_metadata, bat_reference = _bat_motion(
        sequence, bat_trajectory, video_width, video_height, cfg
    )
    bat_ranked = _ranked(bat_signal)
    if bat_ranked:
        interval = bat_ranked[0]
        sample, support = _peak(bat_signal, interval)
        events["bat_speed_peak"] = _event(
            sequence,
            sample,
            support=support,
            score=_event_quality(bat_signal, interval),
            evidence=[
                "image_observed_nonpredicted_bat_heads",
                "continuous_source_frame_support",
                "pixel_displacement_without_physical_scale_assumptions",
            ],
            reason="maximum_projected_observed_bat_head_speed_not_ball_contact",
            semantic="image_bat_head_speed_peak_not_contact",
        )
    joint_speed, joint_acceleration = _joint_curves(sequence)
    time_unit = "second" if sequence.timestamps is not None else "source_frame"
    intervals = []
    candidates = {"foot_plant_candidate": foot_candidates}
    for name, signal in signals.items():
        public = [
            _interval_public(interval, sequence, kind=f"{name}_motion")
            for interval in signal.intervals
        ]
        candidates[f"{name}_motion_intervals"] = public
        intervals.extend(public)
    intervals.sort(key=lambda interval: (interval["start_sample"], interval["kind"]))
    return {
        "schema_version": SCHEMA_VERSION,
        "engine": {
            "name": "independent_offline_evidence",
            "version": ENGINE_VERSION,
            "release_state": "experimental_shadow",
            "config_version": cfg.version,
            "config_sha256": cfg.fingerprint,
            "config": cfg.as_dict(),
        },
        "frame_map": {
            "analysis_frames": sequence.analysis_frames.tolist(),
            "source_frames": sequence.source_frames.tolist(),
            "timestamps_seconds": None
            if sequence.timestamps is None
            else sequence.timestamps.tolist(),
            "time_unit": time_unit,
            "timestamps_contract": "caller_verified_capture_times_only_no_playback_fps_inference",
        },
        "coordinates": {
            "input": "normalized_image_xy",
            "debug_output": "pixel_xy",
            "video_width": video_width,
            "video_height": video_height,
            "anatomical_labels_follow_input": True,
            "batting_direction": batting_direction,
            "projected_reference_pixels": sequence.scale_pixels,
            "projected_reference_source": sequence.scale_source,
        },
        "events": events,
        "intervals": intervals,
        "candidates": candidates,
        "curves": {
            "hand_speed": _signal_curve(hand),
            "foot_speed": _signal_curve(foot),
            "body_speed": _signal_curve(body),
            "bat_speed": _signal_curve(
                bat_signal, unit=f"pixels_per_{time_unit}", scale=bat_reference
            ),
            "joint_speed": joint_speed,
            "joint_acceleration": joint_acceleration,
        },
        "pose": {
            "names": list(sequence.names),
            "coordinate_space": "pixel",
            "raw_xy": _json_array(sequence.raw_xy),
            "refined_xy": _json_array(sequence.refined_xy),
            "raw_confidence": sequence.raw_confidence.tolist(),
            "confidence": sequence.confidence.tolist(),
            "observed_mask": sequence.observed_mask.tolist(),
            "usable_mask": sequence.usable_mask.tolist(),
            "input_interpolated_mask": sequence.input_interpolated_mask.tolist(),
            "interpolated_mask": sequence.interpolated_mask.tolist(),
            "identity_corrected_mask": sequence.identity_corrected_mask.tolist(),
            "identity_ambiguous_mask": sequence.identity_ambiguous_mask.tolist(),
        },
        "bat": bat_metadata,
        "diagnostics": {
            **sequence.diagnostics,
            "hand_motion_burst_count": len(hand.intervals),
            "multiple_hand_motion_bursts": len(hand.intervals) > 1,
            "foot_motion_burst_count": len(foot.intervals),
            "events_are_independently_detected": True,
            "missing_event_is_not_evidence_of_absence": True,
        },
        "observability": {
            "event_scores": "uncalibrated_ranking_evidence_not_probabilities_or_accuracy",
            "temporal_support": "observed_evidence_window_not_statistical_confidence_interval",
            "pose": "model_localizations_in_image_plane_not_verified_anatomical_truth",
            "foot_plant_candidate": (
                "ankle_separation_settle_proxy_cannot_establish_foot_ground_contact"
            ),
            "hand_speed": "projected_torso_relative_motion_not_physical_bat_speed_or_contact",
            "bat_speed": "projected_image_endpoint_motion_no_mps_or_mph_without_calibration",
            "body_motion": "projected_configuration_change_not_weight_transfer_or_3d_rotation",
            "contact": "unavailable_without_direct_contact_evidence",
            "remaining_camera_effects": (
                "translation_suppressed_in_relative_pose_signals_"
                "zoom_perspective_and_rotation_remain"
            ),
        },
    }
