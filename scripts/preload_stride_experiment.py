"""Compare pose-only stride windows and their detected foot-plant frames.

Call compare(poses, fps, batting_direction) with one swing's normalized
PoseResult sequence. The baseline uses the existing classifier with an empty
bat trajectory and its default coordinate scale. Both arms use the existing
weight-transfer foot-plant detector.

The candidate keeps any baseline stride as-is. If the baseline has no
stride and there is a load supported by consecutive observations, it looks
for the closest qualifying ankle lift strictly before load. The search is
bounded on each side of load by 200 ms and 12 frames. The ankle must be
directly observed from the lift through load and landing confirmation, with
the landing at or after load. The experimental window is for the foot-plant
detector and does not change phase boundaries.

Windows are inclusive [start, end] lists in original frame coordinates.
Unavailable windows and undetected frames are represented by None (JSON null).
"""

import math
from collections.abc import Sequence
from dataclasses import replace

from app.models.bat import BatTrajectory
from app.models.enums import SwingPhase
from app.models.pose import Keypoint, PoseResult
from app.pipeline.swing_classifier import KEYPOINT_CONFIDENCE_THRESHOLD, SwingPhaseClassifier
from app.pipeline.swing_evaluator import WeightTransferAnalyzer

MAX_LOOKBACK_SECONDS = 0.2
MAX_LOOKBACK_FRAMES = 12


def _is_observed(keypoint: Keypoint) -> bool:
    return (
        not keypoint.is_interpolated
        and math.isfinite(keypoint.confidence)
        and keypoint.confidence >= KEYPOINT_CONFIDENCE_THRESHOLD
    )


def _has_observed_load(
    classifier: SwingPhaseClassifier, by_frame: dict[int, PoseResult], load: int
) -> bool:
    previous, current = by_frame.get(load - 1), by_frame.get(load)
    if previous is None or current is None or previous.person_id != current.person_id:
        return False

    # Recheck the classifier's load cue without gap-spanning or reconstructed points.
    pair = [
        replace(
            pose,
            keypoints=[kp for kp in pose.keypoints if _is_observed(kp) and math.isfinite(kp.x)],
        )
        for pose in (previous, current)
    ]
    return (
        classifier._find_stance_to_load(
            pair,
            classifier._compute_hip_backward_signal(pair),
            classifier._compute_hand_backward_signal(pair),
        )
        == load
    )


def _preload_window(
    by_frame: dict[int, PoseResult],
    load: int,
    horizon: int,
    ankle_name: str,
    lift_threshold: float,
) -> tuple[int, int] | None:
    """Find a lift in the continuous observed ankle run that contains load."""
    person_id = by_frame[load].person_id
    ankle_y: dict[int, float] = {}
    for frame in range(load - horizon, load + horizon + 1):
        pose = by_frame.get(frame)
        if pose is None or pose.person_id != person_id:
            continue
        for kp in pose.keypoints:
            if kp.name == ankle_name and _is_observed(kp) and math.isfinite(kp.y):
                ankle_y[frame] = kp.y
                break

    if load not in ankle_y:
        return None

    start = end = load
    while start - 1 in ankle_y:
        start -= 1
    while end + 1 in ankle_y:
        end += 1

    for frame in range(load - 1, start, -1):
        if ankle_y[frame - 1] - ankle_y[frame] > lift_threshold:
            return frame, end
    return None


def compare(
    poses: Sequence[PoseResult], fps: float, batting_direction: str
) -> dict[str, list[int] | int | None]:
    """Return baseline and experimental windows and detections as a JSON-ready dict."""
    comparison: dict[str, list[int] | int | None] = {
        "baseline_window": None,
        "candidate_window": None,
        "baseline_frame": None,
        "candidate_frame": None,
    }
    if not poses or not math.isfinite(fps) or fps <= 0:
        return comparison

    ordered = sorted(poses, key=lambda pose: pose.frame_index)
    classifier = SwingPhaseClassifier(batting_direction=batting_direction.lower())
    phases = classifier.classify_phases(ordered, BatTrajectory(), fps)
    detector = WeightTransferAnalyzer()
    ankle_name = detector._front_ankle_name(batting_direction)

    baseline_window = phases.phases.get(SwingPhase.STRIDE)
    if baseline_window is not None:
        baseline_frame = detector._detect_foot_plant(ordered, baseline_window, ankle_name)
        return {
            "baseline_window": list(baseline_window),
            "candidate_window": list(baseline_window),
            "baseline_frame": baseline_frame,
            "candidate_frame": baseline_frame,
        }

    load = next(
        (
            boundary.frame_index
            for boundary in phases.transitions
            if boundary.from_phase == SwingPhase.STANCE and boundary.to_phase == SwingPhase.LOAD
        ),
        None,
    )
    by_frame = {pose.frame_index: pose for pose in ordered}
    if (
        load is None
        or len(by_frame) != len(ordered)
        or not _has_observed_load(classifier, by_frame, load)
    ):
        return comparison

    horizon = min(MAX_LOOKBACK_FRAMES, int(fps * MAX_LOOKBACK_SECONDS))
    window = _preload_window(by_frame, load, horizon, ankle_name, classifier.ankle_lift_threshold)
    if window is not None:
        frame = detector._detect_foot_plant(ordered, window, ankle_name)
        if frame is not None and frame >= load:
            comparison["candidate_window"] = list(window)
            comparison["candidate_frame"] = frame
    return comparison
