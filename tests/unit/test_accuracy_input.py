"""Shared raw-input provenance checks, independent of model fitting."""

from copy import deepcopy

import pytest

from app.services.accuracy_input import (
    ORACLE_POSE,
    SOURCE_NAME_RESTORATION,
    validate_cached_accuracy_input,
    validate_service_accuracy_input,
)
from app.services.analysis_timeline import AnalysisTimeline


def cache_input():
    timeline = AnalysisTimeline(
        (0, 4, 8, 12, 16, 20),
        source_width=200,
        source_height=100,
        analysis_width=100,
        analysis_height=50,
        crop_box=(50, 20, 100, 60),
    )
    raw = [
        {
            "frame_index": frame,
            "keypoints": [
                {"name": "left_wrist", "x": 0.2 + frame / 20, "y": 0.4, "confidence": 0.9}
            ],
        }
        for frame in (1, 3, 5)
    ]
    tracked = deepcopy(raw)
    tracked[0]["keypoints"][0]["x"] += 0.1
    return {
        "timeline": timeline.to_dict(),
        "video_width": 100,
        "video_height": 50,
        "original_frame_count": 21,
        "source_frame_indices": [4, 12, 20],
        "raw_pose_sequence": raw,
        "pose_sequence": tracked,
    }


def service_preprocessing(clip):
    timeline = clip["timeline"]
    return {
        "video_width": timeline["analysis_width"],
        "video_height": timeline["analysis_height"],
        "original_video_width": timeline["source_width"],
        "original_video_height": timeline["source_height"],
        "frame_count": len(timeline["source_frame_indices"]),
        "source_frame_indices": timeline["source_frame_indices"],
        "normalization_crop_box": timeline["crop_box"],
        "flip_horizontal": timeline["mirrored"],
        "original_frame_count": clip.get("original_frame_count"),
    }


@pytest.fixture(params=["cache", "service"])
def validate(request):
    def call(clip, **kwargs):
        if request.param == "cache":
            return validate_cached_accuracy_input(clip, **kwargs)
        return validate_service_accuracy_input(clip, service_preprocessing(clip), **kwargs)

    return call


def test_raw_selection_and_sparse_subset_keep_full_video_clock(validate):
    clip = cache_input()
    before = deepcopy(clip)
    validated = validate(clip)
    assert validated.pose_sequence == clip["raw_pose_sequence"]
    assert validated.pose_sequence != clip["pose_sequence"]
    assert [p["frame_index"] for p in validated.pose_sequence] == [1, 3, 5]
    assert validated.source_frame_indices == (4, 12, 20)
    assert validated.timeline.source_frame_indices == (0, 4, 8, 12, 16, 20)
    assert validated.preprocessing["frame_count"] == 6
    assert validated.original_frame_count == 21
    assert validated.input_kind == "raw"
    assert validated.production_eligible is True
    assert clip == before


@pytest.mark.parametrize("name", ["video_width", "video_height"])
def test_canvas_mismatch_rejected_by_both_entry_points(validate, name):
    clip = cache_input()
    clip[name] += 1
    with pytest.raises(ValueError, match="canvas dimensions disagree"):
        validate(clip)


@pytest.mark.parametrize("bad_map", [[4, 12], [4, 12, 19], [4, 12, True], None])
def test_pose_map_mismatch_cannot_select_different_training_frames(validate, bad_map):
    clip = cache_input()
    clip["source_frame_indices"] = bad_map
    with pytest.raises(ValueError):
        validate(clip)


@pytest.mark.parametrize("bad_frame", [True, 1.0, -1, 1, 6])
def test_raw_pose_frame_indices_are_typed_ordered_and_in_timeline(validate, bad_frame):
    clip = cache_input()
    clip["raw_pose_sequence"][1]["frame_index"] = bad_frame
    with pytest.raises(ValueError):
        validate(clip)


def test_whole_timeline_bounds_checked_even_outside_observed_pose_subset(validate):
    clip = cache_input()
    clip["raw_pose_sequence"] = clip["raw_pose_sequence"][:1]
    clip["source_frame_indices"] = [4]
    clip["timeline"]["source_frame_indices"] = [0, 4, 8, 12, 16, 21]
    with pytest.raises(ValueError, match="beyond the original video"):
        validate(clip)


def test_explicit_raw_alias_is_an_assertion_not_a_second_feature_input(validate):
    clip = cache_input()
    clip["pose_sequence_kind"] = "raw"
    with pytest.raises(ValueError, match="Explicit raw.*differs"):
        validate(clip)
    clip["pose_sequence"] = deepcopy(clip["raw_pose_sequence"])
    assert validate(clip).input_kind == "raw"


@pytest.mark.parametrize("flag", ["false", 0, None])
def test_mirror_history_is_not_coerced_with_bool(validate, flag):
    clip = cache_input()
    clip["timeline"]["mirrored"] = flag
    with pytest.raises(ValueError, match="boolean"):
        validate(clip)


def test_observed_mirror_requires_matching_name_history(validate):
    clip = cache_input()
    clip["timeline"]["mirrored"] = True
    clip["timeline"].pop("analysis_to_source_matrix")
    with pytest.raises(ValueError, match="restoration provenance"):
        validate(clip)
    clip["pose_label_transform"] = SOURCE_NAME_RESTORATION
    assert validate(clip).timeline.mirrored
    clip["timeline"]["mirrored"] = False
    with pytest.raises(ValueError, match="contradicts unmirrored"):
        validate(clip)


def test_empty_mirrored_input_keeps_video_clock_without_invented_name_history(validate):
    clip = cache_input()
    clip["raw_pose_sequence"] = []
    clip["source_frame_indices"] = []
    clip["timeline"]["mirrored"] = True
    clip["timeline"].pop("analysis_to_source_matrix")
    validated = validate(clip)
    assert validated.pose_sequence == []
    assert validated.source_frame_indices == ()
    assert len(validated.timeline.source_frame_indices) == 6


def test_legacy_fallback_is_never_eligible_for_temporal_input():
    clip = cache_input()
    del clip["raw_pose_sequence"]
    with pytest.raises(ValueError, match="requires raw_pose_sequence"):
        validate_cached_accuracy_input(clip)
    for validated in (
        validate_cached_accuracy_input(clip, allow_legacy_tracked=True),
        validate_service_accuracy_input(clip, service_preprocessing(clip)),
    ):
        assert validated.input_kind == "legacy_tracked"
        assert validated.production_eligible is False


def test_oracle_requires_explicit_study_mode_and_is_rejected_by_service():
    clip = cache_input()
    clip.pop("raw_pose_sequence")
    clip["feature_source"] = ORACLE_POSE
    clip["pose_sequence_kind"] = ORACLE_POSE
    validated = validate_cached_accuracy_input(clip, feature_source=ORACLE_POSE)
    assert validated.input_kind == ORACLE_POSE
    assert validated.production_eligible is False
    for call in (
        lambda: validate_cached_accuracy_input(clip),
        lambda: validate_service_accuracy_input(clip, service_preprocessing(clip)),
    ):
        with pytest.raises(ValueError, match="feature source"):
            call()


def test_original_count_declarations_and_manifest_must_agree():
    clip = cache_input()
    clip["legacy_prediction"] = {"decoded_frames": 22}
    with pytest.raises(ValueError, match="original frame counts disagree"):
        validate_cached_accuracy_input(clip)
    clip.pop("legacy_prediction")
    with pytest.raises(ValueError, match="original frame counts disagree"):
        validate_cached_accuracy_input(clip, expected_original_frame_count=22)
    with pytest.raises(ValueError, match="original frame counts disagree"):
        validate_service_accuracy_input(
            clip, {**service_preprocessing(clip), "original_frame_count": 22}
        )
    clip["original_frame_count"] = 21.0
    with pytest.raises(ValueError, match="integer"):
        validate_cached_accuracy_input(clip)


def test_unknown_original_length_is_not_inferred_from_sparse_observations():
    clip = cache_input()
    clip.pop("original_frame_count")
    assert validate_cached_accuracy_input(clip).original_frame_count is None
    assert validate_service_accuracy_input(
        clip, service_preprocessing(clip)
    ).original_frame_count is None


def test_cached_transform_and_capture_time_must_match_geometry_and_clock():
    clip = cache_input()
    clip["timeline"]["analysis_to_source_matrix"][0][2] += 1
    with pytest.raises(ValueError, match="transform disagrees"):
        validate_cached_accuracy_input(clip)
    clip = cache_input()
    clip["verified_capture_fps"] = 30
    with pytest.raises(ValueError, match="capture FPS declarations disagree"):
        validate_cached_accuracy_input(clip)


def test_malformed_raw_pose_is_not_replaced_with_available_tracked_pose(validate):
    clip = cache_input()
    clip["raw_pose_sequence"] = None
    with pytest.raises(ValueError, match="Selected pose sequence"):
        validate(clip)
