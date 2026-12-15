import json

import pytest

from app.models.pose import Keypoint, PoseResult
from scripts.load_ablation import evaluate
from scripts.relative_load_experiment import compare

WIDTH, HEIGHT = 1600, 900
ARMS = tuple(f"{index:03b}" for index in range(8))


def make_poses(
    wrist_positions, *, hip_start=None, shoulders=True, ankles=True, batting_direction="right"
):
    front, rear = ("right", "left") if batting_direction == "left" else ("left", "right")
    poses = []
    for i in range(12):
        wrist = wrist_positions[min(i, len(wrist_positions) - 1)]
        positions = {f"{rear}_wrist": wrist}
        if shoulders:
            positions.update(left_shoulder=0.55, right_shoulder=0.45)
        if ankles:
            positions.update({f"{front}_ankle": 0.7, f"{rear}_ankle": 0.3})
        if hip_start is not None:
            positions[f"{rear}_hip"] = 0.43 if i >= hip_start else 0.4
        poses.append(
            PoseResult(
                frame_index=90 + i,
                keypoints=[
                    Keypoint(x=x, y=0.5, z=0, confidence=0.9, name=name)
                    for name, x in positions.items()
                ],
                person_id=2,
                is_primary_batter=True,
                overall_confidence=0.9,
                is_low_confidence=False,
            )
        )
    return poses


def keypoint(pose, name):
    return next(kp for kp in pose.keypoints if kp.name == name)


@pytest.mark.parametrize(
    ("wrist_positions", "detected"),
    [
        ([0.6, 0.57, 0.54], ARMS),
        ([0.6, 0.63, 0.66], ("000", "001", "100", "101")),
        ([0.6, 0.57, 0.57], ("000", "010", "100", "110")),
        ([0.6, 0.57, 0.60], ("000", "010", "100", "110")),
    ],
    ids=["rearward", "forward", "single-interval", "reversal"],
)
def test_all_eight_arm_combinations(wrist_positions, detected):
    result = evaluate(make_poses(wrist_positions), "right", WIDTH, HEIGHT)

    assert tuple(result) == ARMS
    assert json.loads(json.dumps(result)) == {
        arm: {
            "frame": 91 if arm in detected else None,
            "source": "wrist" if arm in detected else None,
            "wrist_frame": 91 if arm in detected else None,
        }
        for arm in ARMS
    }


@pytest.mark.parametrize(
    ("shoulders", "ankles", "expected"),
    [
        (False, False, {"000", "001"}),
        (False, True, {"000", "001", "010", "011"}),
        (True, False, {"000", "001", "100", "101"}),
    ],
)
def test_each_wrist_arm_requires_only_its_own_landmarks(shoulders, ankles, expected):
    poses = make_poses([0.6, 0.57, 0.54], shoulders=shoulders, ankles=ankles)

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert {arm for arm, detection in result.items() if detection["wrist_frame"] == 91} == expected


def test_persistence_uses_mean_magnitude_at_first_interval():
    poses = make_poses([0.6, 0.596, 0.586], shoulders=False, ankles=False)

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert result["000"]["wrist_frame"] == 92
    assert result["001"]["wrist_frame"] == 91
    assert evaluate(poses, "right", HEIGHT, WIDTH)["001"]["wrist_frame"] is None


@pytest.mark.parametrize("ankle_change", ["missing", "interpolated", "unstable", "overlap"])
def test_direction_arms_require_observed_stable_separation(ankle_change):
    poses = make_poses([0.6, 0.57, 0.54])
    if ankle_change == "missing":
        poses[1].keypoints.remove(keypoint(poses[1], "left_ankle"))
    elif ankle_change == "interpolated":
        keypoint(poses[1], "left_ankle").is_interpolated = True
    elif ankle_change == "unstable":
        keypoint(poses[1], "left_ankle").x = 0.75
    else:
        keypoint(poses[1], "left_ankle").x = 0.3

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert {arm for arm, row in result.items() if row["wrist_frame"] is None} == {
        "010",
        "011",
        "110",
        "111",
    }


def test_persistence_extends_ankle_visibility_requirement_to_the_third_frame():
    poses = make_poses([0.6, 0.57, 0.54])
    poses[2].keypoints.remove(keypoint(poses[2], "left_ankle"))

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert result["010"]["wrist_frame"] == result["110"]["wrist_frame"] == 91
    assert result["011"]["wrist_frame"] is None
    assert result["111"]["wrist_frame"] is None
    assert result["001"]["wrist_frame"] == result["101"]["wrist_frame"] == 91


@pytest.mark.parametrize("change", ["gap", "identity", "interpolation"])
def test_legacy_wrist_eligibility_is_preserved(change):
    poses = make_poses([0.6, 0.57, 0.54])
    if change == "gap":
        del poses[1]
    elif change == "identity":
        poses[1].person_id = 3
    else:
        keypoint(poses[1], "right_wrist").is_interpolated = True

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert result["000"]["wrist_frame"] == (92 if change == "gap" else 91)
    assert all(result[arm]["wrist_frame"] is None for arm in ARMS[1:])


@pytest.mark.parametrize(
    ("hip_start", "source", "expected_frame"),
    [(1, "hip", 91), (2, "both", 92), (3, "wrist", 92)],
)
def test_earliest_cue_and_wrist_frame_reported_independently(hip_start, source, expected_frame):
    poses = make_poses([0.6, 0.6, 0.57, 0.54], hip_start=hip_start)

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert all(
        row == {"frame": expected_frame, "source": source, "wrist_frame": 92}
        for row in result.values()
    )


def test_torso_removes_whole_body_translation_without_affecting_hip():
    poses = make_poses([0.6], hip_start=4)
    for i, pose in enumerate(poses):
        for landmark in pose.keypoints:
            if landmark.name != "right_hip":
                landmark.x -= min(i, 2) * 0.03

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    assert all(
        result[arm] == {"frame": 91, "source": "wrist", "wrist_frame": 91} for arm in ARMS[:4]
    )
    assert all(
        result[arm] == {"frame": 94, "source": "hip", "wrist_frame": None} for arm in ARMS[4:]
    )


@pytest.mark.parametrize("batting_direction", ["left", "right"])
def test_anchor_parity_with_previous_experiment_and_mirroring(batting_direction):
    poses = make_poses([0.6, 0.596, 0.586], batting_direction=batting_direction)
    dimensions = WIDTH, HEIGHT
    original = evaluate(poses, batting_direction, *dimensions)

    for pose in poses:
        for landmark in pose.keypoints:
            landmark.x = 1 - landmark.x
    mirrored = evaluate(poses[::-1], batting_direction, *dimensions)
    reference = compare(poses, batting_direction, *dimensions)

    assert mirrored == original
    assert mirrored["000"]["frame"] == reference["baseline_frame"] == 92
    assert mirrored["111"]["frame"] == reference["candidate_frame"] == 91


def test_short_inputs_preserve_prior_classifier_minimum():
    poses = make_poses([0.6, 0.57, 0.54], hip_start=1)[:3]

    result = evaluate(poses, "right", WIDTH, HEIGHT)

    unavailable = {"frame": None, "source": None, "wrist_frame": None}
    assert all(row == unavailable for row in result.values())


@pytest.mark.parametrize(("width", "height"), [(True, 900), (0, 900), (1600, float("nan"))])
def test_rejects_invalid_video_dimensions(width, height):
    with pytest.raises(ValueError, match="positive finite number"):
        evaluate([], "right", width, height)
