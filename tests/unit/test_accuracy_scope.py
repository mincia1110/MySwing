"""Selected-swing scope must survive raw evidence, empty frames, and mirroring."""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest

from app.core.config import settings
from app.models.bat import BatDetectionResult, BatTrajectory
from app.models.pose import Keypoint, PoseResult
from app.pipeline.accuracy import analyze_sequence
from app.services.accuracy_analysis import (
    deserialize_bat,
    deserialize_poses,
    run_accuracy_analysis,
)
from app.services.accuracy_scope import scope_accuracy_inputs
from app.tasks.pipeline import _run_swing_classification, _serialize_dataclass, analyze_swing_task


def _two_swings():
    hand = 0.32
    poses, bats = [], []
    increments = [0.004, 0.008, 0.014, 0.025, 0.038, 0.050, 0.042, 0.028, 0.014, 0.006]
    for frame in range(130):
        if 40 <= frame < 50:
            hand += increments[frame - 40]
        elif 95 <= frame < 105:
            hand += 1.4 * increments[frame - 95]
        points = {
            "left_shoulder": (0.42, 0.30),
            "right_shoulder": (0.58, 0.30),
            "left_hip": (0.43, 0.55),
            "right_hip": (0.57, 0.55),
            "left_wrist": (hand, 0.40),
            "right_wrist": (hand + 0.02, 0.40),
            "left_knee": (0.40, 0.72),
            "right_knee": (0.60, 0.72),
            "left_ankle": (0.38, 0.90),
            "right_ankle": (0.64, 0.90),
        }
        poses.append(
            PoseResult(
                frame,
                [Keypoint(x, y, 0.0, 0.9, name) for name, (x, y) in points.items()],
                0,
                True,
                0.9,
                False,
            )
        )
        point = (1000 * hand, 320.0)
        bats.append(BatDetectionResult(frame, True, point, 45, 100, 0.9, False, "pixel", point))
    serialized = _serialize_dataclass(poses)
    pose = {"raw_pose_sequence": serialized, "pose_sequence": deepcopy(serialized)}
    bat = {"bat_trajectory": _serialize_dataclass(BatTrajectory(detections=bats))}
    preprocessing = {
        "frame_count": len(poses),
        "original_frame_count": 620,
        "source_frame_indices": [100 + 4 * frame for frame in range(len(poses))],
        "video_width": 1280,
        "video_height": 720,
        "verified_capture_fps": 240,
        "fps": 30.0,
        "frames_dir": None,
    }
    phases = _run_swing_classification(
        "scope-fixture", pose, bat, 30.0, video_width=1280, video_height=720
    )
    assert phases["swing_window"]["isolation_applied"] is True
    return pose, bat, preprocessing, phases


def _analyze(pose, bat, preprocessing):
    poses = deserialize_poses(pose.get("raw_pose_sequence", pose.get("pose_sequence", [])))
    sources = [preprocessing["source_frame_indices"][row.frame_index] for row in poses]
    return analyze_sequence(
        poses,
        video_width=1280,
        video_height=720,
        source_frame_indices=sources,
        timestamps=[value / 240 for value in sources],
        bat_trajectory=deserialize_bat(bat["bat_trajectory"]),
    )


def test_two_swings_share_legacy_selected_window_without_renumbering():
    pose, bat, preprocessing, phases = _two_swings()
    before = deepcopy((pose, bat, preprocessing, phases))
    full = _analyze(pose, bat, preprocessing)
    assert full["events"]["peak_hand_speed"]["frame_index"] >= 95
    assert full["events"]["bat_speed_peak"]["frame_index"] >= 95

    window = phases["swing_window"]
    scope = scope_accuracy_inputs(pose, bat, preprocessing, swing_window=window)
    scoped = _analyze(scope.pose_result, scope.bat_result, preprocessing)
    start, end = window["start_frame"], window["end_frame"]
    assert 0 < start < end < 95
    assert scoped["frame_map"]["analysis_frames"] == list(range(start, end + 1))
    assert (
        scoped["frame_map"]["source_frames"]
        == preprocessing["source_frame_indices"][start : end + 1]
    )
    for key in ("peak_hand_speed", "bat_speed_peak"):
        event = scoped["events"][key]
        assert event["status"] == "estimated"
        assert 40 <= event["frame_index"] <= 50
        assert event["source_frame"] == 100 + 4 * event["frame_index"]
        assert event["timestamp_seconds"] == pytest.approx(event["source_frame"] / 240)
    assert scope.learned_eligible is False
    assert scope.learned_reason == "selected_window_complete_swing_unconfirmed"
    assert scope.metadata["status"] == "isolated_single_candidate"
    assert scope.metadata["source_frame_start"] == 100 + 4 * start
    assert scope.metadata["source_frame_end"] == 100 + 4 * end
    assert set(scope.bat_result["bat_trajectory"]) == {"detections"}
    assert (pose, bat, preprocessing, phases) == before


def test_service_keeps_selected_evidence_but_does_not_decode_a_partial_swing_window():
    pose, bat, preprocessing, phases = _two_swings()
    with patch("app.pipeline.accuracy.learned.TemporalPhaseModel.load") as load:
        result = run_accuracy_analysis(
            pose,
            bat,
            preprocessing,
            swing_window=phases["swing_window"],
            temporal_model_path="unneeded-model.npz",
            public_output=False,
        )
    assert result["status"] == "completed"
    load.assert_not_called()
    assert result["learned_phase_analysis"]["status"] == "unavailable"
    assert (
        result["learned_phase_analysis"]["reason"] == "selected_window_complete_swing_unconfirmed"
    )
    expected = list(
        range(phases["swing_window"]["start_frame"], phases["swing_window"]["end_frame"] + 1)
    )
    assert result["frame_map"]["analysis_frames"] == expected
    assert result["frame_map"]["source_frames"] == [100 + 4 * frame for frame in expected]
    assert result["frame_map"]["timestamps_seconds"] == [
        (100 + 4 * frame) / 240 for frame in expected
    ]
    assert result["events"]["peak_hand_speed"]["frame_index"] < 95


@pytest.mark.parametrize("whole_clip_confirmed", [False, True])
def test_coherent_motion_fragment_is_not_a_complete_three_phase_swing(whole_clip_confirmed):
    pose, bat, preprocessing, phases = _two_swings()
    candidate = phases["swing_window"]["candidates"][0]
    fragment = {
        "start_frame": candidate["start_frame"],
        "end_frame": candidate["end_frame"],
        "selected_impact_frame": candidate["peak_frame"],
        "candidate_count": 1,
        "multiple_swing_detected": False,
        "isolation_applied": True,
        "candidates": [candidate],
    }
    # A coherent activity fragment has no evidence that preparation and finish
    # survive the crop. Declaring the original clip complete does not fix that.
    scope = scope_accuracy_inputs(
        pose,
        bat,
        preprocessing,
        swing_window=fragment,
        single_swing_confirmed=whole_clip_confirmed,
    )
    assert scope.metadata["status"] == "isolated_single_candidate"
    assert scope.learned_eligible is False
    assert scope.learned_reason == "selected_window_complete_swing_unconfirmed"
    with patch("app.pipeline.accuracy.learned.TemporalPhaseModel.load") as load:
        result = run_accuracy_analysis(
            pose,
            bat,
            preprocessing,
            swing_window=fragment,
            single_swing_confirmed=whole_clip_confirmed,
            temporal_model_path="unneeded-model.npz",
            public_output=False,
        )
    load.assert_not_called()
    assert result["status"] == "completed"
    assert result["learned_phase_analysis"]["status"] == "unavailable"
    assert result["frame_map"]["analysis_frames"][0] == fragment["start_frame"]
    assert result["frame_map"]["analysis_frames"][-1] == fragment["end_frame"]


def test_service_abstains_before_loading_learned_model_when_scope_is_unknown():
    pose, bat, preprocessing, _ = _two_swings()
    with patch("app.pipeline.accuracy.learned.TemporalPhaseModel.load") as load:
        result = run_accuracy_analysis(
            pose, bat, preprocessing, temporal_model_path="unneeded-model.npz", public_output=False
        )
    load.assert_not_called()
    assert result["status"] == "completed"
    assert result["analysis_scope"]["status"] == "full_clip_unconfirmed"
    assert result["learned_phase_analysis"]["status"] == "unavailable"
    assert result["learned_phase_analysis"]["reason_code"] == "single_swing_scope_unconfirmed"


def test_service_invalid_isolation_returns_empty_events_instead_of_full_clip_prediction():
    pose, bat, preprocessing, phases = _two_swings()
    invalid = {**phases["swing_window"], "end_frame": 130}
    result = run_accuracy_analysis(pose, bat, preprocessing, swing_window=invalid)
    assert result["status"] == "unavailable"
    assert result["events"] == {}
    assert result["reason_code"] == "invalid_analysis_input"


def test_empty_selected_pose_window_keeps_only_selected_clock_and_bat_evidence():
    pose, bat, preprocessing, phases = _two_swings()
    window = phases["swing_window"]
    start, end = window["start_frame"], window["end_frame"]
    pose["raw_pose_sequence"] = [
        row for row in pose["raw_pose_sequence"] if row["frame_index"] > end
    ]
    pose["pose_sequence"] = []
    scope = scope_accuracy_inputs(pose, bat, preprocessing, swing_window=window)
    raw = scope.pose_result["raw_pose_sequence"]
    assert [row["frame_index"] for row in raw] == list(range(start, end + 1))
    assert all(not row["keypoints"] for row in raw)
    assert scope.metadata["empty_pose_frame_placeholders"] == end - start + 1
    result = _analyze(scope.pose_result, scope.bat_result, preprocessing)
    assert result["events"]["peak_hand_speed"]["status"] == "unavailable"
    assert 40 <= result["events"]["bat_speed_peak"]["frame_index"] <= 50
    assert all(start <= frame <= end for frame in result["frame_map"]["analysis_frames"])


def test_missing_selected_frames_are_empty_observations_not_interpolated_poses():
    pose, bat, preprocessing, phases = _two_swings()
    pose["raw_pose_sequence"] = [
        row for row in pose["raw_pose_sequence"] if row["frame_index"] != 45
    ]
    scope = scope_accuracy_inputs(pose, bat, preprocessing, swing_window=phases["swing_window"])
    missing = next(
        row for row in scope.pose_result["raw_pose_sequence"] if row["frame_index"] == 45
    )
    assert missing["keypoints"] == []
    assert missing["is_low_confidence"] is True
    assert scope.metadata["empty_pose_frame_placeholders"] == 1


@pytest.mark.parametrize("pose_key", ["pose_sequence", "raw_pose_sequence"])
def test_empty_full_clip_keeps_bat_clock_without_inventing_raw_input_kind(pose_key):
    _, bat, preprocessing, _ = _two_swings()
    scope = scope_accuracy_inputs({pose_key: []}, bat, preprocessing)
    assert set(scope.pose_result) == {pose_key}
    assert scope.metadata["status"] == "full_clip_unconfirmed"
    assert scope.metadata["empty_pose_frame_placeholders"] == 130
    assert scope.learned_eligible is False
    result = _analyze(scope.pose_result, scope.bat_result, preprocessing)
    assert result["frame_map"]["analysis_frames"] == list(range(130))
    assert result["events"]["peak_hand_speed"]["status"] == "unavailable"
    assert result["events"]["bat_speed_peak"]["status"] == "estimated"


def test_unknown_scope_requires_explicit_single_swing_declaration_for_learned_head():
    pose, bat, preprocessing, _ = _two_swings()
    unknown = scope_accuracy_inputs(pose, bat, preprocessing)
    assert unknown.metadata["status"] == "full_clip_unconfirmed"
    assert unknown.learned_eligible is False
    assert unknown.learned_reason == "single_swing_scope_unconfirmed"
    assert len(unknown.pose_result["raw_pose_sequence"]) == 130
    declared = scope_accuracy_inputs(pose, bat, preprocessing, single_swing_confirmed=True)
    assert declared.learned_eligible is True
    assert declared.metadata["status"] == "full_clip_declared_single_swing"
    assert declared.metadata["reason"] == "caller_declared_single_swing"


def test_one_candidate_support_does_not_depend_on_successful_legacy_phases():
    pose, bat, preprocessing, phases = _two_swings()
    window = deepcopy(phases["swing_window"])
    window.update(candidate_count=1, multiple_swing_detected=False, isolation_applied=False)
    window["candidates"] = window["candidates"][:1]
    failed_phases = {"status": "partial_failure", "phases": {}, "swing_window": window}
    scope = scope_accuracy_inputs(
        pose, bat, preprocessing, swing_window=failed_phases["swing_window"]
    )
    assert scope.learned_eligible is True
    assert scope.metadata["status"] == "full_clip_single_candidate"
    assert scope.learned_reason is None


def test_multiple_unisolated_candidates_cannot_be_overridden_by_declaration():
    pose, bat, preprocessing, phases = _two_swings()
    window = {**phases["swing_window"], "isolation_applied": False}
    scope = scope_accuracy_inputs(
        pose, bat, preprocessing, swing_window=window, single_swing_confirmed=True
    )
    assert scope.learned_eligible is False
    assert scope.metadata["status"] == "full_clip_unconfirmed"


def test_multiple_candidate_entries_without_count_flags_still_block_declaration():
    pose, bat, preprocessing, phases = _two_swings()
    window = {
        "isolation_applied": False,
        "candidates": [
            {"start_frame": 0, "end_frame": 1, "peak_frame": 0},
            {"start_frame": 4, "end_frame": 5, "peak_frame": 4},
        ],
    }
    scope = scope_accuracy_inputs(
        pose, bat, preprocessing, swing_window=window, single_swing_confirmed=True
    )
    assert scope.learned_eligible is False
    assert scope.metadata["status"] == "full_clip_unconfirmed"


def test_selected_window_with_ambiguous_candidate_support_abstains_without_expanding():
    pose, bat, preprocessing, phases = _two_swings()
    window = deepcopy(phases["swing_window"])
    window["candidates"] = []
    scope = scope_accuracy_inputs(pose, bat, preprocessing, swing_window=window)
    assert scope.learned_eligible is False
    assert scope.metadata["status"] == "isolated_window_unconfirmed"
    assert scope.pose_result["raw_pose_sequence"][-1]["frame_index"] == window["end_frame"]


@pytest.mark.parametrize("start,end", [(-1, 20), (15, 130), (30, 20), (True, 20), (1.5, 20)])
def test_invalid_isolation_bounds_never_fall_back_to_full_clip(start, end):
    pose, bat, preprocessing, phases = _two_swings()
    window = {**phases["swing_window"], "start_frame": start, "end_frame": end}
    with pytest.raises(ValueError, match="Isolated swing"):
        scope_accuracy_inputs(pose, bat, preprocessing, swing_window=window)


@pytest.mark.parametrize("backend", ["mediapipe", "rtmpose"])
def test_left_hand_pipeline_forwards_scope_without_relabeling_backend_output(monkeypatch, backend):
    pose, bat, preprocessing, phases = _two_swings()
    pose.update(
        pose_backend=backend, pose_label_transform="swap_bilateral_names_after_pixel_mirroring"
    )
    preprocessing["flip_horizontal"] = True
    monkeypatch.setattr(settings, "accuracy_engine_mode", "shadow")
    monkeypatch.setattr(settings, "accuracy_temporal_model_path", None)
    profile = {"batting_direction": "left"}
    with (
        patch(
            "app.tasks.pipeline._get_analysis_data",
            return_value={
                "video_file_key": "videos/fixture.mp4",
                "user_profile": profile,
            },
        ),
        patch("app.tasks.pipeline._update_analysis_status"),
        patch("app.tasks.pipeline._run_preprocessing", return_value=preprocessing) as preprocess,
        patch("app.tasks.pipeline._run_pose_estimation", return_value=pose),
        patch("app.tasks.pipeline._run_wrist_bat_estimation", return_value=bat) as wrist,
        patch("app.tasks.pipeline._run_pose_constrained_bat_tracking", return_value=bat),
        patch("app.tasks.pipeline._run_swing_classification", return_value=phases),
        patch(
            "app.services.accuracy_analysis.run_accuracy_analysis",
            return_value={
                "status": "completed",
                "events": {},
            },
        ) as shadow,
        patch("app.tasks.pipeline._run_biomechanics_analysis", return_value={}),
        patch(
            "app.tasks.pipeline._run_swing_evaluation",
            return_value={
                "evaluations": {},
                "improvements": {},
                "drill_recommendations": {},
            },
        ),
        patch("app.tasks.pipeline._run_report_generation", return_value={}),
        patch("app.tasks.pipeline._save_analysis_result"),
    ):
        result = analyze_swing_task.apply(args=["scope-fixture"]).get()
    assert result["status"] == "completed"
    assert preprocess.call_args.kwargs["flip_horizontal"] is True
    assert wrist.call_args.kwargs["dominant_hand"] == "left"
    assert shadow.call_args.kwargs["batting_direction"] == "left"
    assert shadow.call_args.kwargs["swing_window"] == phases["swing_window"]
    assert shadow.call_args.args[0]["pose_backend"] == backend
    scope = scope_accuracy_inputs(*shadow.call_args.args, swing_window=phases["swing_window"])
    first = scope.pose_result["raw_pose_sequence"][0]
    original = pose["raw_pose_sequence"][first["frame_index"]]
    assert first["keypoints"] == original["keypoints"]
    assert scope.pose_result["pose_label_transform"] == pose["pose_label_transform"]
