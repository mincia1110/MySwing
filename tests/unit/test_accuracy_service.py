import json

from app.services.accuracy_analysis import run_accuracy_analysis


def preprocessing():
    return {
        "video_width": 100,
        "video_height": 100,
        "frame_count": 3,
        "source_frame_indices": [0, 4, 8],
        "original_frame_count": 9,
    }


def test_shadow_rejects_missing_frame_provenance_without_mutating_legacy_inputs():
    pose = {"pose_sequence": []}
    bat = {"bat_trajectory": {"detections": []}}
    before = json.dumps([pose, bat])
    broken = preprocessing()
    del broken["source_frame_indices"]
    result = run_accuracy_analysis(pose, bat, broken, public_output=False)
    assert result["status"] == "unavailable"
    assert "source-frame mapping" in result["reason"]
    assert json.dumps([pose, bat]) == before


def test_shadow_preserves_source_mapping_and_does_not_promote_playback_fps():
    poses = [{"frame_index": i, "keypoints": []} for i in range(3)]
    pre = {**preprocessing(), "fps": 30, "original_fps": 120}
    result = run_accuracy_analysis({"raw_pose_sequence": poses}, {}, pre, public_output=False)
    assert result["status"] == "completed"
    assert result["pose_input_kind"] == "raw"
    assert result["timeline"]["source_frame_indices"] == (0, 4, 8)
    assert result["timeline"]["physical_time_known"] is False
    assert result["events"]["contact"]["status"] == "unavailable"
    assert all(event["timestamp_seconds"] is None for event in result["events"].values())
    json.dumps(result, allow_nan=False)


def test_missing_optional_model_retains_independent_evidence():
    result = run_accuracy_analysis(
        {"raw_pose_sequence": []},
        {},
        preprocessing(),
        temporal_model_path="/does-not-exist/temporal.npz",
        single_swing_confirmed=True,
        public_output=False,
    )
    assert result["status"] == "completed"
    assert result["events"]["contact"]["status"] == "unavailable"
    assert result["learned_phase_analysis"]["status"] == "unavailable"


def test_fresh_empty_mirrored_pose_reports_missing_observations_and_keeps_bat():
    detections = []
    x = 250.0
    for frame in range(60):
        if 28 <= frame <= 37:
            x += [4, 8, 15, 25, 40, 45, 35, 25, 10, 5][frame - 28]
        detections.append({
            "frame_index": frame, "detected": True, "position": [x, 320.0],
            "orientation_angle": 45, "length_pixels": 100, "confidence": 0.9,
            "is_predicted": False, "coordinate_space": "pixel",
            "bat_head_position": [x, 320.0],
        })
    result = run_accuracy_analysis(
        {"pose_sequence": [], "status": "partial_failure", "error": "No body pose detected"},
        {"bat_trajectory": {"detections": detections}},
        {
            "frame_count": 60, "original_frame_count": 60,
            "source_frame_indices": list(range(60)), "flip_horizontal": True,
            "video_width": 1280, "video_height": 720,
        },
        batting_direction="left",
        public_output=False,
    )
    assert result["status"] == "completed"
    assert result["diagnostics"]["pose_observations_status"] == "unavailable"
    assert result["diagnostics"]["pose_observations_reason"] == "no_pose_observations"
    assert result["diagnostics"]["empty_pose_frame_placeholders"] == 60
    assert result["frame_map"]["source_frames"] == list(range(60))
    assert result["events"]["peak_hand_speed"]["status"] == "unavailable"
    assert result["events"]["bat_speed_peak"]["status"] == "estimated"
    assert 31 <= result["events"]["bat_speed_peak"]["source_frame"] <= 34
    assert result["events"]["contact"]["status"] == "unavailable"


def test_nonempty_mirrored_pose_still_requires_name_restoration_provenance():
    result = run_accuracy_analysis(
        {"raw_pose_sequence": [{
            "frame_index": 0,
            "keypoints": [{"name": "left_wrist", "x": 0.2, "y": 0.4, "confidence": 0.9}],
        }]},
        {},
        {**preprocessing(), "flip_horizontal": True},
        public_output=False,
    )
    assert result["status"] == "unavailable"
    assert "source-side label provenance" in result["reason"]
