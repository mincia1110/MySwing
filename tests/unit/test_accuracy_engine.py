"""Behavioral contracts for the opt-in independent-event evidence engine.

Synthetic kinematics test invariances and structural failure modes.  Passing
these tests is not evidence of real-video event localization accuracy.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from app.models.bat import BatDetectionResult, BatTrajectory
from app.models.pose import Keypoint, PoseResult
from app.pipeline.accuracy import AccuracyConfig, analyze_sequence, refine_pose_sequence


def _pose(
    frame: int, *, hand: float = 0.32, foot: float = 0.38, shoulder_shift: float = 0.0
) -> PoseResult:
    coordinates = {
        "left_shoulder": (0.42 + shoulder_shift, 0.30),
        "right_shoulder": (0.58 + shoulder_shift, 0.30),
        "left_hip": (0.43, 0.55),
        "right_hip": (0.57, 0.55),
        "left_knee": (0.40, 0.72),
        "right_knee": (0.60, 0.72),
        "left_ankle": (foot, 0.90),
        "right_ankle": (0.64, 0.90),
        "left_wrist": (hand, 0.40),
        "right_wrist": (hand + 0.02, 0.40),
    }
    return PoseResult(
        frame,
        [Keypoint(x, y, 0.0, 0.9, name) for name, (x, y) in coordinates.items()],
        0,
        True,
        0.9,
        False,
    )


def _swing(*, step: bool = True, body: bool = False) -> list[PoseResult]:
    hand = 0.32
    poses = []
    increments = [0.003, 0.008, 0.015, 0.025, 0.040, 0.045, 0.035, 0.025, 0.010, 0.005]
    for frame in range(60):
        if 28 <= frame <= 37:
            hand += increments[frame - 28]
        foot = 0.38 + (0.06 * min(1.0, max(0.0, (frame - 7) / 8)) if step else 0.0)
        shoulder_shift = 0.04 * min(1.0, max(0.0, (frame - 20) / 9)) if body else 0.0
        poses.append(_pose(frame, hand=hand, foot=foot, shoulder_shift=shoulder_shift))
    return poses


def _analyze(poses: list[PoseResult], **kwargs) -> dict:
    return analyze_sequence(poses, video_width=1280, video_height=720, **kwargs)


def _without(poses: list[PoseResult], names: set[str]) -> list[PoseResult]:
    return [
        replace(pose, keypoints=[kp for kp in pose.keypoints if kp.name not in names])
        for pose in poses
    ]


def _swap_ankles(pose: PoseResult) -> PoseResult:
    values = {kp.name: kp for kp in pose.keypoints}
    return replace(
        pose,
        keypoints=[
            replace(values["right_ankle"], name="left_ankle")
            if kp.name == "left_ankle"
            else replace(values["left_ankle"], name="right_ankle")
            if kp.name == "right_ankle"
            else kp
            for kp in pose.keypoints
        ],
    )


def test_lateral_low_stride_is_independent_of_load_and_later_hand_motion() -> None:
    result = _analyze(_swing())
    events = result["events"]
    # The lead ankle never rises.  A prerequisite load/lift transition would
    # miss this movement; the independent whole-clip detector resolves it.
    assert events["body_motion_onset"]["status"] == "unavailable"
    assert events["foot_motion_onset"]["source_frame"] == 8
    assert events["foot_plant_candidate"]["source_frame"] == 16
    assert (
        events["foot_plant_candidate"]["source_frame"]
        < events["hand_motion_onset"]["source_frame"]
    )
    assert events["foot_plant_candidate"]["semantic"] == "ankle_settle_proxy_not_ground_contact"
    assert result["diagnostics"]["events_are_independently_detected"] is True


def test_no_step_does_not_suppress_hand_motion_or_claim_event_absence() -> None:
    result = _analyze(_swing(step=False))
    assert result["events"]["foot_plant_candidate"]["status"] == "unavailable"
    assert "absence_not_established" in result["events"]["foot_plant_candidate"]["reason"]
    assert 31 <= result["events"]["peak_hand_speed"]["source_frame"] <= 34
    assert result["events"]["motion_end"]["status"] == "estimated"
    assert result["events"]["contact"]["status"] == "unavailable"


def test_missing_wrists_do_not_suppress_foot_events() -> None:
    result = _analyze(_without(_swing(), {"left_wrist", "right_wrist"}))
    assert result["events"]["peak_hand_speed"]["status"] == "unavailable"
    assert result["events"]["foot_plant_candidate"]["source_frame"] == 16


def test_missing_ankles_do_not_suppress_body_and_hand_events() -> None:
    result = _analyze(_without(_swing(body=True), {"left_ankle", "right_ankle"}))
    assert result["events"]["foot_plant_candidate"]["status"] == "unavailable"
    assert result["events"]["peak_hand_speed"]["status"] == "estimated"
    assert result["events"]["body_motion_onset"]["status"] == "estimated"


def test_entirely_static_sequence_has_no_events_and_is_strict_json() -> None:
    result = _analyze([_pose(i) for i in range(40)])
    assert all(event["status"] == "unavailable" for event in result["events"].values())
    assert result["intervals"] == []
    json.dumps(result, allow_nan=False)


def test_empty_sequence_and_missing_keypoints_are_explicitly_unavailable() -> None:
    for poses in ([], [replace(_pose(i), keypoints=[]) for i in range(20)]):
        result = _analyze(poses)
        assert all(event["status"] == "unavailable" for event in result["events"].values())
        assert result["coordinates"]["projected_reference_pixels"] is None
        json.dumps(result, allow_nan=False)


def test_frame_gap_at_settle_does_not_become_interpolation_or_foot_plant() -> None:
    poses = [pose for pose in _swing() if not 15 <= pose.frame_index <= 22]
    result = _analyze(poses)
    assert result["events"]["foot_motion_onset"]["status"] == "estimated"
    assert result["events"]["foot_plant_candidate"]["status"] == "unavailable"
    assert "stable_suffix" in result["events"]["foot_plant_candidate"]["reason"]
    assert result["events"]["peak_hand_speed"]["status"] == "estimated"
    assert result["diagnostics"]["discontinuity_source_frames"] == [23]
    index = result["frame_map"]["source_frames"].index(23)
    assert result["curves"]["foot_speed"]["values"][index] is None


def test_short_missing_joint_is_display_interpolation_not_evidence() -> None:
    poses = _swing()
    poses[16] = _without([poses[16]], {"left_ankle"})[0]
    result = _analyze(poses)
    ankle = result["pose"]["names"].index("left_ankle")
    assert result["pose"]["raw_xy"][16][ankle] == [None, None]
    assert result["pose"]["refined_xy"][16][ankle][0] is not None
    assert result["pose"]["interpolated_mask"][16][ankle] is True
    assert result["pose"]["usable_mask"][16][ankle] is False
    assert result["curves"]["foot_speed"]["values"][16] is None
    assert result["curves"]["foot_speed"]["values"][17] is None
    assert result["events"]["foot_plant_candidate"]["status"] == "unavailable"


def test_high_confidence_interpolated_ankles_are_still_excluded() -> None:
    poses = [
        replace(
            pose,
            keypoints=[
                replace(kp, is_interpolated=True, confidence=0.99)
                if kp.name.endswith("ankle")
                else kp
                for kp in pose.keypoints
            ],
        )
        for pose in _swing()
    ]
    result = _analyze(poses)
    assert result["events"]["foot_plant_candidate"]["status"] == "unavailable"
    assert result["events"]["peak_hand_speed"]["status"] == "estimated"


def test_clear_transient_and_persistent_swaps_recover_continuity_without_inventing_step() -> None:
    frames = {20, 21, 22, 28, 30}
    poses = [_swap_ankles(_pose(i)) if i in frames else _pose(i) for i in range(40)]
    original = deepcopy(poses)
    result = _analyze(poses)
    left = result["pose"]["names"].index("left_ankle")
    assert result["diagnostics"]["corrected_ankle_samples"] == len(frames)
    assert result["diagnostics"]["ambiguous_ankle_samples"] == 0
    assert result["pose"]["raw_xy"][20][left] != result["pose"]["refined_xy"][20][left]
    assert result["pose"]["identity_corrected_mask"][20][left] is True
    assert all(
        speed is None or abs(speed) < 1e-12 for speed in result["curves"]["foot_speed"]["values"]
    )
    assert result["events"]["foot_motion_onset"]["status"] == "unavailable"
    assert poses == original


def test_swap_after_continuous_run_remains_corrected_to_the_end() -> None:
    poses = [_swap_ankles(_pose(i)) if i >= 20 else _pose(i) for i in range(40)]
    result = _analyze(poses)
    assert result["diagnostics"]["corrected_ankle_samples"] == 20
    assert result["events"]["foot_motion_onset"]["status"] == "unavailable"


def test_missing_limb_chain_support_masks_possible_swap_without_claiming_correction() -> None:
    poses = [_swap_ankles(_pose(i)) if i in {20, 21, 22} else _pose(i) for i in range(40)]
    poses = _without(poses, {"left_knee", "right_knee"})
    result = _analyze(poses)
    assert result["diagnostics"]["corrected_ankle_samples"] == 0
    assert result["diagnostics"]["ambiguous_ankle_samples"] > 0
    assert result["events"]["foot_motion_onset"]["status"] == "unavailable"


def test_gradual_actual_leg_crossing_is_not_forced_into_swap_correction() -> None:
    poses = []
    for frame in range(40):
        proportion = min(1.0, max(0.0, (frame - 7) / 24))
        left_x = 0.38 + 0.26 * proportion
        right_x = 0.64 - 0.26 * proportion
        pose = _pose(frame, foot=left_x)
        pose = replace(
            pose,
            keypoints=[
                replace(kp, x=right_x)
                if kp.name == "right_ankle"
                else replace(kp, x=left_x + 0.02)
                if kp.name == "left_knee"
                else replace(kp, x=right_x - 0.02)
                if kp.name == "right_knee"
                else kp
                for kp in pose.keypoints
            ],
        )
        poses.append(pose)
    result = _analyze(poses)
    assert result["diagnostics"]["corrected_ankle_samples"] == 0
    assert result["diagnostics"]["ambiguous_ankle_samples"] > 0


def test_mirror_invariance_with_retained_or_consistently_relabelled_anatomy() -> None:
    poses = _swing(body=True)
    mirrored = [
        replace(pose, keypoints=[replace(kp, x=1 - kp.x) for kp in pose.keypoints])
        for pose in poses
    ]
    relabelled = [
        replace(
            pose,
            keypoints=[
                replace(
                    kp,
                    name=(
                        "right_" + kp.name[5:]
                        if kp.name.startswith("left_")
                        else "left_" + kp.name[6:]
                        if kp.name.startswith("right_")
                        else kp.name
                    ),
                )
                for kp in pose.keypoints
            ],
        )
        for pose in mirrored
    ]
    original = _analyze(poses)
    for other in (_analyze(mirrored), _analyze(relabelled, batting_direction="left")):
        for name, event in original["events"].items():
            assert other["events"][name]["source_frame"] == event["source_frame"]
            assert other["events"][name]["status"] == event["status"]
        for name in ("hand_speed", "foot_speed", "body_speed"):
            np.testing.assert_allclose(
                np.array(original["curves"][name]["values"], float),
                np.array(other["curves"][name]["values"], float),
                equal_nan=True,
                atol=1e-12,
            )


def test_uniform_resolution_change_preserves_body_relative_event_timing() -> None:
    poses = _swing(body=True)
    original = _analyze(poses)
    smaller = analyze_sequence(poses, video_width=640, video_height=360)
    assert {name: event["source_frame"] for name, event in original["events"].items()} == {
        name: event["source_frame"] for name, event in smaller["events"].items()
    }
    np.testing.assert_allclose(
        np.array(original["curves"]["hand_speed"]["values"], float),
        np.array(smaller["curves"]["hand_speed"]["values"], float),
        equal_nan=True,
    )


def test_camera_translation_does_not_create_relative_body_hand_or_foot_motion() -> None:
    poses = []
    for frame in range(40):
        shift = 0.15 * min(1.0, max(0.0, (frame - 10) / 10))
        poses.append(
            replace(
                _pose(frame),
                keypoints=[
                    replace(kp, x=kp.x + shift, y=kp.y - shift / 3) for kp in _pose(frame).keypoints
                ],
            )
        )
    result = _analyze(poses)
    assert all(event["status"] == "unavailable" for event in result["events"].values())


def test_confidence_changes_do_not_shift_stationary_joint_centres() -> None:
    poses = []
    for frame in range(40):
        pose = _pose(frame)
        poses.append(
            replace(
                pose,
                keypoints=[
                    replace(kp, confidence=0.51 + 0.48 * ((frame % 7) / 6))
                    if kp.name.startswith("left_")
                    else kp
                    for kp in pose.keypoints
                ],
            )
        )
    result = _analyze(poses)
    assert all(event["status"] == "unavailable" for event in result["events"].values())


def test_noncontiguous_but_regular_source_map_keeps_source_indices_and_rate_units() -> None:
    poses = _swing()
    sources = [100 + 3 * pose.frame_index for pose in poses]
    original = _analyze(poses)
    mapped = _analyze(poses, source_frame_indices=sources)
    event = mapped["events"]["peak_hand_speed"]
    assert event["source_frame"] == 100 + 3 * event["frame_index"]
    assert event["sample_index"] == event["frame_index"]
    assert event["timestamp_seconds"] is None
    assert mapped["frame_map"]["time_unit"] == "source_frame"
    assert mapped["diagnostics"]["discontinuity_source_frames"] == []
    np.testing.assert_allclose(
        np.array(original["curves"]["hand_speed"]["values"], float) / 3,
        np.array(mapped["curves"]["hand_speed"]["values"], float),
        equal_nan=True,
    )


def test_verified_capture_timestamps_change_derivative_units_not_event_frame() -> None:
    poses = _swing()
    seconds = [2.0 + pose.frame_index / 120 for pose in poses]
    frame_result = _analyze(poses)
    timed = _analyze(poses, timestamps=seconds)
    event = timed["events"]["peak_hand_speed"]
    assert event["source_frame"] == frame_result["events"]["peak_hand_speed"]["source_frame"]
    assert event["timestamp_seconds"] == seconds[event["sample_index"]]
    assert event["timestamp_verified"] is True
    assert frame_result["events"]["peak_hand_speed"]["timestamp_verified"] is False
    assert timed["curves"]["hand_speed"]["unit"] == "projected_body_lengths_per_second"
    np.testing.assert_allclose(
        np.array(frame_result["curves"]["hand_speed"]["values"], float) * 120,
        np.array(timed["curves"]["hand_speed"]["values"], float),
        equal_nan=True,
        rtol=1e-10,
    )


@pytest.mark.parametrize("mapping", [[0, 1], list(range(59)) + [58], list(range(59)) + [59.0]])
def test_ambiguous_source_maps_are_rejected(mapping) -> None:
    with pytest.raises(ValueError, match="source_frame_indices"):
        _analyze(_swing(), source_frame_indices=mapping)


def test_out_of_order_analysis_frames_are_not_silently_reindexed() -> None:
    poses = _swing()
    poses[20], poses[21] = poses[21], poses[20]
    with pytest.raises(ValueError, match="pose frame_index"):
        _analyze(poses)


def test_person_identity_change_breaks_motion_support() -> None:
    poses = _swing()
    poses[16:] = [replace(pose, person_id=1) for pose in poses[16:]]
    result = _analyze(poses)
    assert result["diagnostics"]["discontinuity_source_frames"] == [16]
    assert result["events"]["foot_plant_candidate"]["status"] == "unavailable"
    assert result["events"]["peak_hand_speed"]["status"] == "estimated"


def _bat_trajectory(*, predicted: bool, space: str = "pixel") -> BatTrajectory:
    x = 250.0
    detections = []
    for frame in range(60):
        if 28 <= frame <= 37:
            x += [4, 8, 15, 25, 40, 45, 35, 25, 10, 5][frame - 28]
        point = (x, 320.0)
        if space == "normalized":
            point = (point[0] / 1280, point[1] / 720)
        detections.append(
            BatDetectionResult(frame, True, point, 45, 100, 0.9, predicted, space, point)
        )
    return BatTrajectory(detections=detections)


def test_wrist_predicted_bat_cannot_support_observed_bat_speed_or_contact() -> None:
    result = _analyze(_swing(), bat_trajectory=_bat_trajectory(predicted=True))
    assert result["events"]["bat_speed_peak"]["status"] == "unavailable"
    assert not any(result["bat"]["observed_mask"])
    assert all(result["bat"]["predicted_mask"])
    assert result["events"]["peak_hand_speed"]["status"] == "estimated"
    assert result["events"]["contact"]["status"] == "unavailable"


def test_image_observed_bat_motion_is_independent_of_pose_success() -> None:
    poses = [replace(_pose(i), keypoints=[]) for i in range(60)]
    result = _analyze(poses, bat_trajectory=_bat_trajectory(predicted=False))
    event = result["events"]["bat_speed_peak"]
    assert event["status"] == "estimated"
    assert 31 <= event["source_frame"] <= 34
    assert result["curves"]["bat_speed"]["unit"] == "pixels_per_source_frame"
    assert result["events"]["contact"]["status"] == "unavailable"


def test_bat_coordinate_space_is_explicit_and_normalized_equivalent() -> None:
    pixels = _analyze(_swing(), bat_trajectory=_bat_trajectory(predicted=False))
    normalized = _analyze(
        _swing(), bat_trajectory=_bat_trajectory(predicted=False, space="normalized")
    )
    assert (
        pixels["events"]["bat_speed_peak"]["source_frame"]
        == normalized["events"]["bat_speed_peak"]["source_frame"]
    )
    np.testing.assert_allclose(
        np.array(pixels["curves"]["bat_speed"]["values"], float),
        np.array(normalized["curves"]["bat_speed"]["values"], float),
        equal_nan=True,
    )
    invalid = _analyze(_swing(), bat_trajectory=_bat_trajectory(predicted=False, space="unknown"))
    assert invalid["events"]["bat_speed_peak"]["status"] == "unavailable"
    assert invalid["bat"]["unsupported_coordinate_space_count"] == 60


def test_output_determinism_input_immutability_and_versioned_config() -> None:
    poses = _swing()
    original = deepcopy(poses)
    first, second = _analyze(poses), _analyze(poses)
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        second, sort_keys=True, allow_nan=False
    )
    assert poses == original
    assert first["schema_version"] == "myswing.accuracy.v1"
    assert len(first["engine"]["config_sha256"]) == 64
    config = AccuracyConfig()
    with pytest.raises(FrozenInstanceError):
        config.version = "changed"
    refined = refine_pose_sequence(poses, video_width=1280, video_height=720)
    with pytest.raises(ValueError):
        refined.refined_xy[0, 0, 0] = 1.0
