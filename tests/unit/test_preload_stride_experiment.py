import json

import pytest

from app.models.bat import BatTrajectory
from app.models.enums import SwingPhase
from app.models.pose import Keypoint, PoseResult
from app.pipeline.swing_classifier import SwingPhaseClassifier
from app.pipeline.swing_evaluator import WeightTransferAnalyzer
from scripts.preload_stride_experiment import compare

FIRST_FRAME = 100


def make_poses(
    ankle_changes, *, batting_direction="right", load_at=7, interpolated_load=False, count=32
):
    front_ankle = "left_ankle" if batting_direction == "right" else "right_ankle"
    power_wrist = "right_wrist" if batting_direction == "right" else "left_wrist"
    ankle_y = 0.9
    poses = []
    for i in range(count):
        ankle_y = ankle_changes.get(i, ankle_y)
        loaded = load_at is not None and i >= load_at
        poses.append(
            PoseResult(
                frame_index=FIRST_FRAME + i,
                keypoints=[
                    Keypoint(0.3, ankle_y, 0, 0.9, front_ankle),
                    Keypoint(
                        0.6 if loaded else 0.5,
                        0.5,
                        0,
                        0.9,
                        power_wrist,
                        is_interpolated=interpolated_load and i == load_at,
                    ),
                ],
                person_id=1,
                is_primary_batter=True,
                overall_confidence=0.9,
                is_low_confidence=False,
            )
        )
    return poses


@pytest.mark.parametrize("batting_direction", ["right", "left"])
def test_preload_candidate_uses_original_frames_and_existing_detector(batting_direction):
    poses = make_poses({4: 0.8, 9: 0.9}, batting_direction=batting_direction)

    result = compare(poses[::-1], fps=30, batting_direction=batting_direction)

    assert json.loads(json.dumps(result)) == {
        "baseline_window": None,
        "candidate_window": [104, 113],
        "baseline_frame": None,
        "candidate_frame": 109,
    }
    detector = WeightTransferAnalyzer()
    ankle_name = detector._front_ankle_name(batting_direction)
    assert (
        detector._detect_foot_plant(poses, tuple(result["candidate_window"]), ankle_name)
        == result["candidate_frame"]
    )


@pytest.mark.parametrize(
    ("load_at", "interpolated_load"),
    [(7, False), (None, False), (7, True)],
    ids=["observed-load", "no-load", "interpolated-load"],
)
@pytest.mark.parametrize("plant_expected", [True, False], ids=["plant", "no-plant"])
def test_existing_stride_always_copied_with_its_plant_result(
    load_at, interpolated_load, plant_expected
):
    if load_at is None:
        changes = {9: 0.8}
        if plant_expected:
            changes[11] = 0.9
    else:
        # An available pre-load lift must not override a post-load stride.
        changes = {4: 0.8, 8: 0.9, 11: 0.78}
        if plant_expected:
            changes[13] = 0.9
    poses = make_poses(changes, load_at=load_at, interpolated_load=interpolated_load)
    phases = SwingPhaseClassifier().classify_phases(poses, BatTrajectory(), 30)
    baseline_window = phases.phases[SwingPhase.STRIDE]
    assert (SwingPhase.LOAD in phases.phases) == (load_at is not None)

    result = compare(poses, fps=30, batting_direction="right")

    assert result["baseline_window"] == result["candidate_window"] == list(baseline_window)
    expected_plant = (111 if load_at is None else 113) if plant_expected else None
    assert result["baseline_frame"] == result["candidate_frame"] == expected_plant


@pytest.mark.parametrize(
    ("changes", "load_at", "fps"),
    [
        ({4: 0.8, 9: 0.9}, 11, 30),
        ({4: 0.8, 19: 0.9}, 17, 120),
        ({4: 0.8, 12: 0.9}, 7, 30),
        ({3: 0.8, 4: 0.9}, 7, 30),
        ({4: 0.8}, 7, 30),
        ({4: 0.89, 9: 0.9}, 7, 30),
    ],
    ids=[
        "lookback-time",
        "lookback-frame-cap",
        "late-confirmation",
        "plant-before-load",
        "lift-only",
        "weak-lift",
    ],
)
def test_candidate_abstains_without_bounded_ordered_ankle_evidence(changes, load_at, fps):
    result = compare(make_poses(changes, load_at=load_at), fps, "right")

    assert result == dict.fromkeys(
        ("baseline_window", "candidate_window", "baseline_frame", "candidate_frame")
    )


@pytest.mark.parametrize(
    "interruption",
    ["missing-frame", "missing-ankle", "weak-ankle", "interpolated", "identity"],
)
def test_candidate_requires_consecutive_observed_ankle_evidence(interruption):
    poses = make_poses({4: 0.8, 9: 0.9})
    if interruption == "missing-frame":
        del poses[5]
    elif interruption == "missing-ankle":
        del poses[5].keypoints[0]
    elif interruption == "weak-ankle":
        poses[5].keypoints[0].confidence = 0.3
    elif interruption == "interpolated":
        poses[5].keypoints[0].is_interpolated = True
    else:
        poses[5].person_id = 2

    result = compare(poses, fps=30, batting_direction="right")

    assert result["candidate_window"] is None
    assert result["candidate_frame"] is None


@pytest.mark.parametrize("missing_load_frame", [False, True], ids=["interpolated", "gap"])
def test_fallback_requires_observed_load(missing_load_frame):
    poses = make_poses({4: 0.8, 9: 0.9}, interpolated_load=not missing_load_frame)
    if missing_load_frame:
        del poses[6]
    phases = SwingPhaseClassifier().classify_phases(poses, BatTrajectory(), 30)
    assert SwingPhase.LOAD in phases.phases
    assert SwingPhase.STRIDE not in phases.phases

    result = compare(poses, fps=30, batting_direction="right")

    assert result["candidate_window"] is None
    assert result["candidate_frame"] is None


@pytest.mark.parametrize("fps", [0, float("nan"), float("inf")])
def test_unusable_fps_returns_unavailable_comparison(fps):
    result = compare(make_poses({4: 0.8, 9: 0.9}), fps, "right")

    assert all(value is None for value in result.values())
