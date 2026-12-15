"""Regression contracts for a real small temporal learner, not accuracy claims."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from app.pipeline.accuracy.learned import (
    JOINT_FEATURE_COUNT,
    JOINT_FEATURE_NAMES,
    JOINT_NAMES,
    FeatureConfig,
    TemporalPhaseModel,
    TrainingConfig,
    decode_ordered_phases,
    pose_features,
    validate_manifest_splits,
)
from app.services.analysis_timeline import AnalysisTimeline
from scripts.train_swing_temporal import (
    frame_ratio_baseline,
    load_pose_cache,
    prepare_features,
    run_training,
)


def synthetic_pose(*, mirror=False, translation=0.0, missing=(), all_missing=False):
    """Three deliberately simple visual postures; used only for code contracts."""
    sequence = []
    for t in range(24):
        if t in missing:
            continue
        points = []
        phase = min(t // 8, 2)
        for name in JOINT_NAMES:
            side = -1 if name.startswith("left") else 1
            joint = name.split("_")[1]
            x = (
                0.5
                + side
                * {
                    "shoulder": 0.09,
                    "hip": 0.06,
                    "elbow": 0.13,
                    "wrist": 0.15,
                    "knee": 0.07,
                    "ankle": 0.08,
                }[joint]
            )
            y = {
                "shoulder": 0.25,
                "hip": 0.57,
                "elbow": 0.4,
                "wrist": 0.27 + phase * 0.18,
                "knee": 0.73,
                "ankle": 0.9,
            }[joint]
            x += translation
            points.append(
                {
                    "name": name,
                    "x": 1 - x if mirror else x,
                    "y": y,
                    "confidence": 0.0 if all_missing else 0.95,
                    "z": 0.0,
                    "is_interpolated": False,
                }
            )
        sequence.append({"frame_index": t, "keypoints": points})
    return sequence


@pytest.fixture(scope="module")
def fitted_model():
    features = [pose_features(synthetic_pose(translation=x), 640, 480) for x in (-0.03, 0.02, 0.0)]
    return TemporalPhaseModel.fit(
        features,
        [(8, 16)] * 3,
        config=TrainingConfig(max_iterations=100),
        provenance={"feature_source": "predicted_pose", "test": "synthetic_contract_only"},
    )


def test_learns_temporal_phases_and_roundtrips_without_pickle(fitted_model, tmp_path):
    features = pose_features(synthetic_pose(translation=0.06), 640, 480)
    prediction = fitted_model.predict(features)
    assert prediction["events"]["backswing_end"]["source_frame"] == 8
    assert prediction["events"]["contact_boundary"]["source_frame"] == 16
    assert (
        prediction["events"]["contact_boundary"]["semantics"]
        == "coarse_annotation_boundary_not_confirmed_contact"
    )
    assert fitted_model.metadata["training_objective"] < np.log(3)
    path = tmp_path / "model.npz"
    digest = fitted_model.save(path)
    loaded = TemporalPhaseModel.load(path, expected_sha256=digest)
    np.testing.assert_allclose(
        loaded.phase_probabilities(features),
        fitted_model.phase_probabilities(features),
        rtol=0,
        atol=0,
    )
    with np.load(path, allow_pickle=False) as archive:
        assert archive["metadata_json"].dtype.kind == "U"
    with pytest.raises(ValueError, match="SHA-256"):
        TemporalPhaseModel.load(path, expected_sha256="0" * 64)


def test_internal_checksum_detects_changed_parameters(fitted_model, tmp_path):
    original = tmp_path / "model.npz"
    corrupted = tmp_path / "changed.npz"
    fitted_model.save(original)
    with np.load(original, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    values["weights"] = values["weights"].copy()
    values["weights"][0, 0] += 1
    np.savez_compressed(corrupted, **values)
    with pytest.raises(ValueError, match="checksum"):
        TemporalPhaseModel.load(corrupted)


def test_v3_model_rejects_old_feature_version_even_when_array_checksum_matches(
    fitted_model,
    tmp_path,
):
    original = tmp_path / "model.npz"
    old_version = tmp_path / "old_feature_version.npz"
    fitted_model.save(original)
    with np.load(original, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(values["metadata_json"].item()))
    assert metadata["feature_version"] == "body_relative_context.v3"
    metadata["feature_version"] = "body_relative_context.v2"
    values["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(old_version, **values)
    with pytest.raises(ValueError, match="Unsupported temporal model or feature version"):
        TemporalPhaseModel.load(old_version)


def test_horizontal_reflection_has_identical_probabilities(fitted_model):
    original = pose_features(synthetic_pose(), 640, 480)
    reflected = pose_features(synthetic_pose(mirror=True), 640, 480)
    np.testing.assert_allclose(original.mirrored_values, reflected.values, atol=1e-12)
    np.testing.assert_allclose(
        fitted_model.phase_probabilities(original),
        fitted_model.phase_probabilities(reflected),
        atol=1e-12,
    )
    assert (
        fitted_model.predict(original)["events"]["backswing_end"]["source_frame"]
        == fitted_model.predict(reflected)["events"]["backswing_end"]["source_frame"]
    )


def horizontal_only_pose(boundaries):
    """Constant-y toy signal with phase information only in horizontal positions."""
    poses = synthetic_pose()
    for t, pose in enumerate(poses):
        phase = int(np.searchsorted(boundaries, t, side="right"))
        distance = (0.04, 0.14, 0.29)[phase]
        for point in pose["keypoints"]:
            if "wrist" in point["name"]:
                point["x"] = 0.5 + distance
                point["y"] = 0.35
    return poses


def test_even_descriptors_preserve_horizontal_information_under_mirror_training():
    # Zero context removes clip-edge padding/time-prior cues from this contract.
    config = FeatureConfig(context_offsets=(0,))
    boundaries = [(5, 13), (9, 18), (7, 16)]
    training = [
        pose_features(horizontal_only_pose(pair), 640, 480, config=config) for pair in boundaries
    ]
    evaluation = pose_features(horizontal_only_pose((11, 17)), 640, 480, config=config)
    model = TemporalPhaseModel.fit(training, boundaries)
    predicted = model.predict(evaluation)
    assert predicted["events"]["backswing_end"]["source_frame"] == 11
    assert predicted["events"]["contact_boundary"]["source_frame"] == 17
    expected = np.searchsorted([11, 17], np.arange(24), side="right")
    assert np.mean(np.argmax(model.phase_probabilities(evaluation), axis=1) == expected) > 0.95
    reflected = replace(evaluation, values=evaluation.mirrored_values)
    np.testing.assert_allclose(
        model.phase_probabilities(evaluation),
        model.phase_probabilities(reflected),
        atol=1e-12,
    )

    # Reproduce the v2 structural failure without reintroducing that format:
    # removing the even descriptors leaves only odd horizontal terms. Their
    # paired reflected gradients cancel and the convex head is constant.
    even_columns = [
        j * JOINT_FEATURE_COUNT + JOINT_FEATURE_NAMES.index(name)
        for j in range(len(JOINT_NAMES))
        for name in ("absolute_relative_x", "relative_speed")
    ]

    def remove_even_descriptors(features):
        values = features.values.copy()
        values[:, even_columns] = 0
        return replace(features, values=values)

    ablated = TemporalPhaseModel.fit(
        [remove_even_descriptors(features) for features in training],
        boundaries,
    )
    probabilities = ablated.phase_probabilities(remove_even_descriptors(evaluation))
    assert np.max(np.ptp(probabilities, axis=0)) < 1e-10
    assert model.metadata["feature_version"] == "body_relative_context.v3"


def test_missing_frames_are_masked_and_keep_source_mapping(fitted_model):
    sequence = synthetic_pose(missing=(7, 8, 9))
    source = [p["frame_index"] * 2 for p in sequence]
    features = pose_features(sequence, 640, 480, source)
    assert features.source_frames.tolist() == source
    assert features.diagnostics["missing_source_frames"] == 26
    cfg = FeatureConfig(context_offsets=(0, 1))
    consecutive = pose_features(sequence, 640, 480, source, config=cfg)
    # Every source-frame id is even, so offset +1 is never present.
    assert np.all(consecutive.values[:, -1] == 0)
    with pytest.raises(ValueError, match="strictly increasing"):
        pose_features(sequence, 640, 480, source[::-1])
    with pytest.raises(ValueError, match="one entry"):
        pose_features(sequence, 640, 480, source[:-1])


def test_decimated_source_cadence_reports_reduced_velocity_support(fitted_model):
    poses = synthetic_pose()
    features = pose_features(poses, 640, 480, [4 * i for i in range(len(poses))])
    diagnostics = fitted_model.predict(features)["diagnostics"]
    assert diagnostics["median_source_frame_step"] == 4
    assert diagnostics["direct_velocity_joint_samples"] == 0
    assert diagnostics["velocity_feature_coverage_all_joint_slots"] == 0
    assert diagnostics["sampling_warnings"][0]["code"] == (
        "source_cadence_exceeds_derivative_gap_limit"
    )


def test_missing_or_static_pose_abstains(fitted_model):
    missing = fitted_model.predict(pose_features(synthetic_pose(all_missing=True), 640, 480))
    assert all(event["status"] == "unavailable" for event in missing["events"].values())
    assert missing["events"]["contact_boundary"]["reason"] == "insufficient_direct_pose_support"
    poses = synthetic_pose()
    for pose in poses:
        pose["keypoints"] = deepcopy(poses[0]["keypoints"])
    static = fitted_model.predict(pose_features(poses, 640, 480))
    assert static["events"]["contact_boundary"]["reason"] == "insufficient_observed_hand_motion"
    empty = fitted_model.predict(pose_features([], 640, 480))
    assert empty["events"]["backswing_end"]["status"] == "unavailable"


def test_interpolated_joints_are_not_observed_support(fitted_model):
    poses = synthetic_pose()
    for pose in poses:
        for point in pose["keypoints"]:
            point["is_interpolated"] = True
    features = pose_features(poses, 640, 480)
    assert not features.valid_frames.any()
    assert features.observed_fraction.max() == 0
    assert fitted_model.predict(features)["events"]["contact_boundary"]["status"] == "unavailable"


def test_interpolated_wrist_or_hip_anchor_never_generates_velocity_evidence():
    poses = synthetic_pose()
    for point in poses[8]["keypoints"]:
        if point["name"] == "left_wrist":
            point["is_interpolated"] = True
    for point in poses[12]["keypoints"]:
        if point["name"] in ("left_hip", "right_hip"):
            point["is_interpolated"] = True
    features = pose_features(poses, 640, 480, config=FeatureConfig(context_offsets=(0,)))
    left_wrist = JOINT_NAMES.index("left_wrist")
    wrist_velocity_mask_column = left_wrist * JOINT_FEATURE_COUNT + JOINT_FEATURE_NAMES.index(
        "velocity_valid"
    )
    assert np.all(features.values[7:10, wrist_velocity_mask_column] == 0)
    assert not features.valid_frames[12]
    all_velocity_mask_columns = np.arange(
        len(JOINT_NAMES)
    ) * JOINT_FEATURE_COUNT + JOINT_FEATURE_NAMES.index("velocity_valid")
    assert np.all(features.values[11:14, all_velocity_mask_columns] == 0)
    wrist_speed_column = left_wrist * JOINT_FEATURE_COUNT + JOINT_FEATURE_NAMES.index(
        "relative_speed"
    )
    assert np.all(features.values[7:10, wrist_speed_column] == 0)


def test_only_verified_capture_timestamps_produce_time_units(fitted_model):
    features = pose_features(synthetic_pose(), 640, 480)
    timestamps = [t / 240 for t in range(24)]
    unverified = fitted_model.predict(features, timestamps=timestamps)
    assert unverified["events"]["contact_boundary"]["timestamp_seconds"] is None
    verified = fitted_model.predict(features, timestamps=timestamps, timestamps_verified=True)
    assert verified["events"]["contact_boundary"]["timestamp_seconds"] == 16 / 240
    with pytest.raises(ValueError, match="increasing"):
        fitted_model.predict(features, timestamps=timestamps[::-1], timestamps_verified=True)


def test_global_decoder_uses_future_evidence_and_missing_masks():
    probs = np.array([[0.9, 0.05, 0.05]] * 3 + [[0.05, 0.9, 0.05]] * 2 + [[0.05, 0.05, 0.9]] * 3)
    probs[3] = [1 / 3] * 3
    decoded = decode_ordered_phases(probs)
    assert decoded["boundary_indices"][1] == 5
    assert decoded["boundary_indices"][0] in (3, 4)
    np.testing.assert_allclose(decoded["boundary_scores"].sum(axis=1), 1)
    valid = np.ones(8, dtype=bool)
    valid[3] = False
    assert decode_ordered_phases(probs, valid)["boundary_indices"] == (4, 5)


def test_boundary_support_spans_unobserved_source_gap(fitted_model, monkeypatch):
    poses = synthetic_pose()
    sparse = [poses[i] for i in (0, 1, 8, 16, 17)]
    features = pose_features(sparse, 640, 480, [0, 1, 100, 101, 102])
    probability = np.full((5, 3), 1e-10)
    probability[np.arange(5), [0, 0, 1, 2, 2]] = 1 - 2e-10
    monkeypatch.setattr(fitted_model, "phase_probabilities", lambda _: probability)
    event = fitted_model.predict(features)["events"]["backswing_end"]
    assert event["source_frame"] == 100
    assert event["temporal_support"]["source_frame_start"] == 2
    assert event["temporal_support"]["source_frame_end"] == 100
    assert event["temporal_support"]["selected_boundary_follows_observation_gap"] is True
    assert event["reason"] == "boundary_localization_spans_unobserved_source_frames"


def test_normalizer_depends_only_on_training_input(fitted_model):
    saved_mean = fitted_model.mean.copy()
    validation = pose_features(synthetic_pose(), 640, 480)
    validation.values[:] = 10000
    fitted_model.predict(validation)
    np.testing.assert_array_equal(saved_mean, fitted_model.mean)
    assert fitted_model.metadata["training_clips"] == 3


@pytest.mark.parametrize("identity", ["clip_id", "media_sha256", "athlete_id", "source_video_id"])
def test_rejects_cross_split_identity_leakage(identity):
    train = {
        "clip_id": "a",
        "phase_split": "train",
        "media_sha256": "hash-a",
        "athlete_id": "one",
        "source_video_id": "video-a",
    }
    val = {
        "clip_id": "b",
        "phase_split": "val",
        "media_sha256": "hash-b",
        "athlete_id": "two",
        "source_video_id": "video-b",
    }
    val[identity] = train[identity]
    with pytest.raises(ValueError, match="(leakage|duplicate)"):
        validate_manifest_splits([train, val])


def test_unknown_athletes_and_seen_test_are_not_independent():
    report = validate_manifest_splits(
        [{"clip_id": "a", "phase_split": "train"}, {"clip_id": "b", "phase_split": "val"}]
    )
    assert report["athlete_disjointness_established"] is False
    assert report["independent_test_claim"] is False
    with pytest.raises(ValueError, match="Previously inspected"):
        validate_manifest_splits(
            [{"clip_id": "x", "phase_split": "test", "previously_inspected": True}]
        )


@pytest.mark.parametrize(
    "train_identity,val_identity",
    [
        ({"player_id": " same-athlete "}, {"athlete_id": "same-athlete"}),
        ({"subject_id": "same-athlete"}, {"player_id": "same-athlete"}),
        ({"media_sha256": "a" * 64}, {"canonical_media_sha256": "A" * 64}),
    ],
)
def test_group_and_content_aliases_share_a_leakage_namespace(train_identity, val_identity):
    with pytest.raises(ValueError, match="Cross-split leakage"):
        validate_manifest_splits(
            [
                {"clip_id": "a", "phase_split": "train", **train_identity},
                {"clip_id": "b", "phase_split": "val", **val_identity},
            ]
        )


def test_frame_ratio_baseline_fits_only_train():
    train = [
        {"frames": 21, "phase_1_start": 4, "phase_2_start": 12},
        {"frames": 41, "phase_1_start": 8, "phase_2_start": 24},
    ]
    val = [{"clip_id": "x", "frames": 101, "phase_1_start": 80, "phase_2_start": 95}]
    predictions, metadata = frame_ratio_baseline(train, val)
    assert [row["source_frame"] for row in predictions] == [20, 60]
    assert metadata["uses_video_evidence"] is False


@pytest.mark.parametrize("allow_missing", [False, True])
def test_mirrored_training_cache_requires_source_name_provenance(allow_missing):
    rows = [{"clip_id": "a", "frames": 24}]
    cached = {
        "a": {
            "clip_id": "a",
            "pose_sequence": synthetic_pose(),
            "raw_pose_sequence": synthetic_pose(),
            "video_width": 640,
            "video_height": 480,
            "timeline": AnalysisTimeline(
                tuple(range(24)), 640, 480, 640, 480, mirrored=True
            ).to_dict(),
        }
    }
    with pytest.raises(ValueError, match="restoration provenance"):
        prepare_features(rows, cached, FeatureConfig(), allow_missing_cache=allow_missing)
    cached["a"]["pose_label_transform"] = "swap_bilateral_names_after_pixel_mirroring"
    features, failures = prepare_features(
        rows,
        cached,
        FeatureConfig(),
        allow_missing_cache=allow_missing,
    )
    assert "a" in features
    assert not failures


def test_training_uses_raw_even_when_valid_service_payload_contains_tracked_alias():
    raw, tracked = synthetic_pose(), synthetic_pose()
    tracked[8]["keypoints"][0]["y"] += 0.2
    clip = {
        "pose_sequence": tracked,
        "raw_pose_sequence": raw,
        "timeline": AnalysisTimeline(tuple(range(24)), 640, 480, 640, 480).to_dict(),
        "source_frame_indices": list(range(24)),
    }
    features, failures = prepare_features(
        [{"clip_id": "a", "frames": 24}], {"a": clip}, FeatureConfig()
    )
    assert not failures
    np.testing.assert_array_equal(features["a"].values, pose_features(raw, 640, 480).values)
    assert not np.array_equal(features["a"].values, pose_features(tracked, 640, 480).values)


@pytest.mark.parametrize("allow_missing", [False, True])
@pytest.mark.parametrize("defect", ["canvas", "pose_map", "raw", "bounds", "mirror", "count"])
def test_training_and_cached_service_reject_same_invalid_input(allow_missing, defect):
    from app.services.accuracy_analysis import analyze_cached_clip

    clip = {
        "raw_pose_sequence": synthetic_pose(),
        "pose_sequence": synthetic_pose(),
        "video_width": 640,
        "video_height": 480,
        "source_frame_indices": list(range(24)),
        "timeline": AnalysisTimeline(tuple(range(24)), 640, 480, 640, 480).to_dict(),
        "legacy_prediction": {"decoded_frames": 24},
    }
    if defect == "canvas":
        clip["video_width"] = 639
    elif defect == "pose_map":
        clip["source_frame_indices"][-1] = 22
    elif defect == "raw":
        clip["raw_pose_sequence"] = None
    elif defect == "bounds":
        clip["timeline"]["source_frame_indices"] = [*range(23), 24]
    elif defect == "mirror":
        clip["pose_label_transform"] = "swap_bilateral_names_after_pixel_mirroring"
    else:
        clip["original_frame_count"] = 25
    with pytest.raises(ValueError):
        prepare_features(
            [{"clip_id": "a", "frames": 24}],
            {"a": clip},
            FeatureConfig(),
            allow_missing_cache=allow_missing,
        )
    with pytest.raises(ValueError):
        analyze_cached_clip(clip)


def test_empty_raw_training_evidence_does_not_fall_back_to_tracked_alias():
    clip = {
        "raw_pose_sequence": [],
        "pose_sequence": synthetic_pose(),
        "timeline": AnalysisTimeline(tuple(range(24)), 640, 480, 640, 480).to_dict(),
        "source_frame_indices": [],
    }
    features, failures = prepare_features(
        [{"clip_id": "a", "frames": 24}], {"a": clip}, FeatureConfig()
    )
    assert not features
    assert failures == [{"clip_id": "a", "reason": "empty_pose_sequence"}]


def test_inherited_oracle_provenance_cannot_be_lost_at_service_boundary(tmp_path):
    from app.services.accuracy_analysis import analyze_cached_clip

    clip = {
        "clip_id": "a",
        "pose_sequence": synthetic_pose(),
        "timeline": AnalysisTimeline(tuple(range(24)), 640, 480, 640, 480).to_dict(),
    }
    path = tmp_path / "oracle.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "feature_source": "ground_truth_pose_oracle",
                "clips": [clip],
            }
        )
    )
    clips, metadata = load_pose_cache(path)
    assert clips["a"]["feature_source"] == metadata["feature_source"]
    rows = [{"clip_id": "a", "frames": 24}]
    with pytest.raises(ValueError, match="feature source"):
        prepare_features(rows, clips, FeatureConfig())
    with pytest.raises(ValueError, match="feature source"):
        analyze_cached_clip(clips["a"])
    features, failures = prepare_features(
        rows, clips, FeatureConfig(), feature_source=metadata["feature_source"]
    )
    assert "a" in features
    assert not failures


def test_cli_training_evaluates_missing_validation_clip_in_denominator(tmp_path):
    rows = [
        {
            "clip_id": clip_id,
            "phase_split": split,
            "frames": 24,
            "phase_1_start": 8,
            "phase_2_start": 16,
            "media_sha256": clip_id * 64,
        }
        for clip_id, split in [("a", "train"), ("b", "train"), ("c", "val"), ("d", "val")]
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows))
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "feature_source": "ground_truth_pose_oracle",
                "clips": [
                    {
                        "clip_id": row["clip_id"],
                        "media_sha256": row["media_sha256"],
                        "video_width": 640,
                        "video_height": 480,
                        "pose_sequence": synthetic_pose(),
                        "timeline": AnalysisTimeline(
                            tuple(range(24)), 640, 480, 640, 480
                        ).to_dict(),
                    }
                    for row in rows[:-1]
                ],
            }
        )
    )
    report = run_training(
        manifest=manifest,
        pose_cache=cache,
        output=tmp_path / "model.npz",
        report_path=tmp_path / "report.json",
        allow_missing_cache=True,
        training_config=TrainingConfig(max_iterations=60),
    )
    assert report["model_metadata"]["provenance"]["production_eligible"] is False
    assert report["evaluation_role"] == "development_only"
    contact = report["evaluation"]["by_event"]["contact_boundary"]
    assert contact["observed_labels"] == 2
    assert contact["coverage"] == 0.5
    assert contact["within_tolerance_accuracy_all_observed"]["1"] == 0.5
    assert report["coarse_phase_segmentation"]["missing_or_abstained_frames"] == 24
