"""Mirror diagnostic geometry/denominators without running or faking a model."""

import argparse
from dataclasses import replace

import pytest

from app.models.pose import Keypoint, PoseResult
from scripts.diagnose_pixel_mirror import (
    BODY_JOINT_NAMES,
    compare_mirror_predictions,
    opposite_name,
    parse_sample,
)


def _pair():
    width, height = 100, 80
    points = [
        Keypoint(0.2 if name.startswith("left_") else 0.7, 0.1 + i * 0.06, 0, 0.9, name)
        for i, name in enumerate(BODY_JOINT_NAMES)
    ]
    original = PoseResult(0, points, 0, True, 0.9, False)
    # Exact pixel reflection with names exchanged, as the image experiment
    # compares. This construction tests the comparison helper, not RTMPose.
    reflected = replace(
        original,
        keypoints=[
            replace(point, x=(width - 1 - point.x * width) / width, name=opposite_name(point.name))
            for point in points
        ],
    )
    return original, reflected, width, height


def test_pixel_centre_reflection_and_name_hypotheses_have_correct_geometry():
    original, mirrored, width, height = _pair()
    result = compare_mirror_predictions(original, mirrored, width=width, height=height)
    assert result["swapped_names_all_finite"]["joint_count"] == 12
    assert result["swapped_names_all_finite"]["rms_euclidean_joint_distance_px"] == pytest.approx(0)
    assert result["same_names_all_finite"]["rms_euclidean_joint_distance_px"] > 49
    assert result["missing_common_joint_names"] == []


def test_both_hypotheses_use_same_confidence_intersection_and_keep_missing_counts():
    original, mirrored, width, height = _pair()
    mirrored = replace(
        mirrored,
        keypoints=[
            replace(point, confidence=0.2) if point.name == "left_wrist" else point
            for point in mirrored.keypoints
            if point.name != "right_ankle"
        ],
    )
    result = compare_mirror_predictions(original, mirrored, width=width, height=height)
    assert result["same_names_all_finite"]["joint_count"] == 10
    assert result["swapped_names_all_finite"]["joint_count"] == 10
    assert result["same_names_common_confidence_at_least_0_5"]["joint_count"] == 8
    assert result["swapped_names_common_confidence_at_least_0_5"]["joint_count"] == 8
    assert set(result["missing_common_joint_names"]) == {"left_ankle", "right_ankle"}
    assert set(result["confidence_excluded_common_joint_names"]) == {"left_wrist", "right_wrist"}


def test_absent_predictions_do_not_get_a_zero_error_score():
    original, mirrored, width, height = _pair()
    result = compare_mirror_predictions(
        original, replace(mirrored, keypoints=[]), width=width, height=height
    )
    assert result["swapped_names_all_finite"]["joint_count"] == 0
    assert result["swapped_names_all_finite"]["rms_euclidean_joint_distance_px"] is None
    assert len(result["missing_common_joint_names"]) == 12


def test_sample_parser_keeps_zero_based_source_frame_and_rejects_paths():
    assert parse_sample("0170:27") == ("0170", 27)
    assert parse_sample("0168:0") == ("0168", 0)
    for value in ("0170:-1", "../0170:2", "170:0", "0170:1.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_sample(value)
