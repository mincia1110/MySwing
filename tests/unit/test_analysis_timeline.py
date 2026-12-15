import numpy as np
import pytest

from app.services.analysis_timeline import AnalysisTimeline, timeline_from_preprocessing


def test_crop_resize_mirror_round_trip_and_pixel_centers():
    timeline = AnalysisTimeline((0, 4, 8, 11), 1920, 1080, 320, 240, (100, 80, 640, 480), True)
    matrix = timeline.analysis_to_source_matrix
    assert np.allclose(matrix @ [0, 0, 1], [738.5, 80.5, 1])
    point = np.array([0.24, 0.82, 1.0])
    assert np.allclose(np.linalg.inv(matrix) @ (matrix @ point), point)
    assert timeline.source_frame(3) == 11  # not round(3 * original_fps / target_fps)
    assert timeline.capture_seconds(3) is None


def test_playback_timestamps_do_not_grant_physical_time():
    timeline = AnalysisTimeline(
        (0, 1, 2), 100, 100, 100, 100, presentation_timestamps_seconds=(0.0, 0.04, 0.12)
    )
    assert not timeline.to_dict()["physical_time_known"]
    assert timeline.capture_seconds(2) is None
    verified = AnalysisTimeline((0, 4, 8), 100, 100, 100, 100, verified_capture_fps=240)
    assert verified.capture_seconds(2) == pytest.approx(8 / 240)


@pytest.mark.parametrize("ids", [(0, 0), (2, 1), (-1, 2), (0, 1.5)])
def test_invalid_source_indices_are_rejected(ids):
    with pytest.raises(ValueError):
        AnalysisTimeline(ids, 10, 10, 10, 10)


def test_downsampled_sequence_cannot_invent_a_timeline():
    with pytest.raises(ValueError, match="source-frame mapping"):
        timeline_from_preprocessing(
            {"frame_count": 5, "original_frame_count": 20, "video_width": 100, "video_height": 100}
        )


def test_pixel_mirror_joint_label_transform_is_lossless_and_not_a_coordinate_flip():
    from app.models.pose import Keypoint, PoseResult
    from app.services.analysis_timeline import restore_source_joint_names

    raw = [
        PoseResult(
            3,
            [
                Keypoint(0.2, 0.4, 0, 0.9, "left_ankle", True),
                Keypoint(0.8, 0.5, 0, 0.8, "right_ankle"),
                Keypoint(0.5, 0.1, 0, 0.7, "nose"),
            ],
            2,
            True,
            0.8,
            False,
        )
    ]
    restored = restore_source_joint_names(raw)
    assert [kp.name for kp in restored[0].keypoints] == ["right_ankle", "left_ankle", "nose"]
    assert restored[0].keypoints[0].x == 0.2
    assert restored[0].keypoints[0].is_interpolated is True
    assert raw[0].keypoints[0].name == "left_ankle"
    assert restore_source_joint_names(restored) == raw
