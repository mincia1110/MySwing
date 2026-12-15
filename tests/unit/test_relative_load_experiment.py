import json
from dataclasses import replace

import pytest

from app.models.pose import Keypoint, PoseResult
from scripts.relative_load_experiment import compare

WIDTH, HEIGHT = 1600, 900


def make_poses(wrist_xs, *, batting_direction="right", include_hip=False):
    front, rear = ("right", "left") if batting_direction == "left" else ("left", "right")
    poses = []
    for i in range(12):
        wrist_x = wrist_xs[min(i, len(wrist_xs) - 1)]
        positions = {
            f"{front}_ankle": 0.7,
            f"{rear}_ankle": 0.3,
            "left_shoulder": 0.55,
            "right_shoulder": 0.45,
            f"{rear}_wrist": wrist_x,
        }
        if include_hip:
            positions[f"{rear}_hip"] = 0.4
        poses.append(
            PoseResult(
                frame_index=40 + i,
                keypoints=[
                    Keypoint(x=x, y=0.5, z=0.0, confidence=0.9, name=name)
                    for name, x in positions.items()
                ],
                person_id=7,
                is_primary_batter=True,
                overall_confidence=0.9,
                is_low_confidence=False,
            )
        )
    return poses


def keypoint(poses, index, name):
    return next(kp for kp in poses[index].keypoints if kp.name == name)


def mirror(poses):
    return [
        replace(pose, keypoints=[replace(kp, x=1 - kp.x) for kp in pose.keypoints])
        for pose in poses
    ]


@pytest.mark.parametrize("batting_direction", ["right", "left"])
def test_relative_wrist_uses_mean_and_reports_first_interval_even_after_mirror(batting_direction):
    # At 16:9 only the second displacement clears the single-frame threshold.
    poses = make_poses([0.6, 0.596, 0.586], batting_direction=batting_direction)
    expected = {"baseline_frame": 42, "candidate_frame": 41}

    result = compare(poses[::-1], batting_direction, WIDTH, HEIGHT)
    assert json.loads(json.dumps(result)) == expected
    assert compare(mirror(poses), batting_direction, WIDTH, HEIGHT) == expected


def test_actual_video_aspect_ratio_controls_wrist_threshold():
    poses = make_poses([0.6, 0.593, 0.586])

    assert compare(poses, "right", WIDTH, HEIGHT) == {"baseline_frame": 41, "candidate_frame": 41}
    assert compare(poses, "right", HEIGHT, WIDTH) == {
        "baseline_frame": None,
        "candidate_frame": None,
    }


@pytest.mark.parametrize(
    ("wrist_xs", "baseline"),
    [
        ([0.6, 0.63, 0.66], 41),
        ([0.6, 0.57, 0.6], 41),
        ([0.6, 0.57, 0.57], 41),
        ([0.6, 0.591, 0.590], 41),
    ],
    ids=["forward", "reversal", "single-interval", "mean-under-threshold"],
)
def test_wrist_abstains_without_two_rearward_intervals_over_threshold(wrist_xs, baseline):
    assert compare(make_poses(wrist_xs), "right", WIDTH, HEIGHT) == {
        "baseline_frame": baseline,
        "candidate_frame": None,
    }


@pytest.mark.parametrize("include_hip", [False, True], ids=["wrist-only", "with-unchanged-hip-cue"])
def test_whole_body_translation_cancels_wrist_cue(include_hip):
    poses = make_poses([0.6], include_hip=include_hip)
    for i, pose in enumerate(poses):
        shift = min(i, 2) * 0.03
        for kp in pose.keypoints:
            kp.x -= shift

    assert compare(poses, "right", WIDTH, HEIGHT) == {
        "baseline_frame": 41,
        "candidate_frame": 41 if include_hip else None,
    }


def test_hip_cue_is_unchanged_without_wrist_stance_evidence():
    poses = make_poses([0.6], include_hip=True)
    for i, pose in enumerate(poses):
        pose.keypoints = [kp for kp in pose.keypoints if kp.name == "right_hip"]
        if i >= 4:
            pose.keypoints[0].x += 0.03

    assert compare(poses, "right", WIDTH, HEIGHT) == {"baseline_frame": 44, "candidate_frame": 44}


def test_classifier_keeps_the_earliest_qualifying_hip_or_wrist_cue():
    poses = make_poses([0.6, 0.59, 0.58, 0.58, 0.565, 0.55], include_hip=True)
    for i in range(3, len(poses)):
        keypoint(poses, i, "right_hip").x -= 0.03

    assert compare(poses, "right", WIDTH, HEIGHT)["candidate_frame"] == 41
    keypoint(poses, 1, "right_wrist").is_interpolated = True
    assert compare(poses, "right", WIDTH, HEIGHT)["candidate_frame"] == 43


@pytest.mark.parametrize(
    ("name", "attribute", "value"),
    [
        ("right_wrist", "is_interpolated", True),
        ("right_wrist", "confidence", 0.2),
        ("left_shoulder", "is_interpolated", True),
        ("right_shoulder", "x", float("nan")),
        ("left_ankle", "is_interpolated", True),
        ("right_ankle", "confidence", float("inf")),
    ],
)
def test_candidate_uses_only_reliable_direct_landmark_observations(name, attribute, value):
    poses = make_poses([0.6, 0.57, 0.54])
    setattr(keypoint(poses, 1, name), attribute, value)

    assert compare(poses, "right", WIDTH, HEIGHT)["candidate_frame"] is None


@pytest.mark.parametrize("change", ["missing-frame", "person-switch", "duplicate-frame"])
def test_candidate_does_not_span_frame_or_identity_discontinuities(change):
    poses = make_poses([0.6, 0.57, 0.54])
    if change == "missing-frame":
        del poses[1]
    elif change == "person-switch":
        poses[1].person_id = 8
    else:
        poses.insert(1, replace(poses[1], person_id=8))

    assert compare(poses, "right", WIDTH, HEIGHT)["candidate_frame"] is None


@pytest.mark.parametrize(
    ("front_ankle", "frames"),
    [(0.3, range(3)), (0.3005, range(3)), (0.2, [1]), (0.72, [1])],
    ids=["overlap", "nearly-overlapped", "direction-flip", "changing-width"],
)
def test_candidate_requires_stable_ankle_separation(front_ankle, frames):
    poses = make_poses([0.6, 0.57, 0.54])
    for index in frames:
        keypoint(poses, index, "left_ankle").x = front_ankle

    assert compare(poses, "right", WIDTH, HEIGHT)["candidate_frame"] is None


def test_short_sequence_preserves_existing_classifier_minimum():
    assert compare(make_poses([0.6, 0.57, 0.54])[:3], "right", WIDTH, HEIGHT) == {
        "baseline_frame": None,
        "candidate_frame": None,
    }


@pytest.mark.parametrize(
    ("width", "height"), [(0, 900), (1600, -1), (float("inf"), 900), (True, 2)]
)
def test_requires_real_positive_finite_video_dimensions(width, height):
    with pytest.raises(ValueError, match="positive finite number"):
        compare(make_poses([0.6, 0.57, 0.54]), "right", width, height)
