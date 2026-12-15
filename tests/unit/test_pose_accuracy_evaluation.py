"""Actual metric/coordinate contracts; synthetic points are not an accuracy study."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from app.pipeline.accuracy.config import AccuracyConfig
from app.services.analysis_timeline import AnalysisTimeline
from scripts import evaluate_pose_accuracy
from scripts.evaluate_pose_accuracy import (
    METHODS,
    PENN_BODY_NAMES,
    PoseGroundTruth,
    PosePrediction,
    ankle_assignment_preference,
    build_predictions,
    load_ground_truth,
    project_pose_predictions,
    residual_second_differences,
    run_evaluation,
    score_clip,
    swap_ground_truth_label_convention,
    validate_source_dimensions,
)


def ground_truth(frames=4):
    xy = np.zeros((frames, 12, 2))
    for j, name in enumerate(PENN_BODY_NAMES):
        xy[:, j, 0] = 30 if name.startswith("left") else 70
        xy[:, j, 1] = {
            "shoulder": 20,
            "elbow": 35,
            "wrist": 40,
            "hip": 50,
            "knee": 65,
            "ankle": 80,
        }[name.split("_")[1]]
    return PoseGroundTruth(xy, np.ones((frames, 12), dtype=bool), 100, 100, 100, "zero")


def prediction_from_truth(truth):
    return PosePrediction(truth.xy.copy(), truth.visible.copy(), np.zeros_like(truth.visible), {})


def cache_clip(truth, clip_id="0001"):
    timeline = AnalysisTimeline(tuple(range(len(truth.xy))), 100, 100, 100, 100)
    poses = []
    for frame, coordinates in enumerate(truth.xy):
        poses.append(
            {
                "frame_index": frame,
                "keypoints": [
                    {
                        "name": name,
                        "x": float(coordinates[j, 0] / 100),
                        "y": float(coordinates[j, 1] / 100),
                        "z": 0,
                        "confidence": 0.9,
                        "is_interpolated": False,
                    }
                    for j, name in enumerate(PENN_BODY_NAMES)
                ],
            }
        )
    return {
        "clip_id": clip_id,
        "video_width": 100,
        "video_height": 100,
        "pose_sequence": poses,
        "raw_pose_sequence": poses,
        "legacy_pose_sequence": deepcopy(poses),
        "timeline": timeline.to_dict(),
        "source_frame_indices": list(range(len(truth.xy))),
    }


def save_label(path, truth, *, origin=0):
    n = len(truth.xy)
    # Deliberately unrelated head position must never be compared to model nose.
    xy13 = np.concatenate((np.full((n, 1, 2), 999), truth.xy + origin), axis=1)
    savemat(
        path,
        {
            "x": xy13[:, :, 0],
            "y": xy13[:, :, 1],
            "visibility": np.concatenate((np.ones((n, 1)), truth.visible), axis=1),
            "nframes": n,
            "dimensions": [truth.height, truth.width, n],
            "bbox": np.tile([origin, origin, 100 + origin, 100 + origin], (n, 1)),
        },
    )


def test_missing_predictions_remain_in_all_visible_pck_denominator():
    truth = ground_truth()
    prediction = prediction_from_truth(truth)
    prediction.available[:2] = False
    summary, _ = score_clip(truth, {"raw": prediction})
    stats = summary["methods"]["raw"]
    assert stats["visible_labels"] == 48
    assert stats["returned"] == 24
    assert stats["coverage"] == 0.5
    assert stats["pck_all_visible"]["0.05"] == 0.5
    assert stats["localization_error_pixels_on_returned"]["mean"] == 0
    assert stats["pck_returned_only"]["0.05"] == 1


def test_pixel_origin_is_explicit_and_one_pixel_offset_is_measurable(tmp_path):
    truth = ground_truth()
    path = tmp_path / "label.mat"
    save_label(path, truth, origin=1)
    zero = load_ground_truth(path, annotation_origin="zero")
    one = load_ground_truth(path, annotation_origin="one")
    assert zero.xy.shape == (4, 12, 2)  # Head is not evaluated.
    prediction = prediction_from_truth(truth)
    zero_score, _ = score_clip(zero, {"raw": prediction})
    one_score, _ = score_clip(one, {"raw": prediction})
    assert zero_score["methods"]["raw"]["localization_error_pixels_on_returned"][
        "mean"
    ] == pytest.approx(np.sqrt(2))
    assert one_score["methods"]["raw"]["localization_error_pixels_on_returned"]["mean"] == 0
    with pytest.raises(ValueError, match="explicitly"):
        load_ground_truth(path, annotation_origin="unknown")


def test_crop_resize_mirror_and_sparse_frame_map_are_composed():
    timeline = AnalysisTimeline(
        (3, 7), 500, 300, 100, 50, crop_box=(100, 50, 200, 100), mirrored=True
    )
    poses = [
        {
            "frame_index": 1,
            "keypoints": [{"name": "left_ankle", "x": 0.25, "y": 0.4, "confidence": 0.9}],
        }
    ]
    result = project_pose_predictions(poses, timeline, frames=10)
    j = PENN_BODY_NAMES.index("left_ankle")
    np.testing.assert_allclose(result.xy[7, j], [248.5, 90.5])
    assert result.available.sum() == 1
    assert not result.available[1].any()
    # Geometric image mirroring is not an instruction to rename anatomical joints.
    assert not result.available[:, PENN_BODY_NAMES.index("right_ankle")].any()


def test_mirrored_cache_must_restore_anatomical_names_before_pose_evaluation():
    clip = cache_clip(ground_truth())
    clip["timeline"] = AnalysisTimeline(
        tuple(range(4)),
        100,
        100,
        100,
        100,
        mirrored=True,
    ).to_dict()
    with pytest.raises(ValueError, match="restoration provenance"):
        build_predictions(clip, frames=4, config=AccuracyConfig())
    clip["pose_label_transform"] = "swap_bilateral_names_after_pixel_mirroring"
    predictions, timeline = build_predictions(clip, frames=4, config=AccuracyConfig())
    assert timeline.mirrored
    assert predictions["raw"].available.sum() == 48


def test_one_pixel_annotation_canvas_mismatch_is_declared_without_rescaling():
    truth = ground_truth()
    truth.width = 101
    before = truth.xy.copy()
    timeline = AnalysisTimeline(tuple(range(4)), 100, 100, 100, 100)
    discrepancy = validate_source_dimensions(truth, timeline)
    assert discrepancy["annotation_dimensions_width_height"] == [101, 100]
    np.testing.assert_array_equal(truth.xy, before)
    with pytest.raises(ValueError, match="canvas"):
        validate_source_dimensions(truth, timeline, max_difference=0)
    truth.width = 102
    with pytest.raises(ValueError, match="canvas"):
        validate_source_dimensions(truth, timeline)


def test_residual_jitter_does_not_penalize_true_accelerating_motion():
    truth = ground_truth(5)
    truth.xy[:, :, 0] += (np.arange(5) ** 2)[:, None]
    perfect = prediction_from_truth(truth)
    jitter, triples = residual_second_differences(truth, perfect)
    assert len(jitter) == triples == 36
    assert np.max(jitter) == 0
    noisy = prediction_from_truth(truth)
    noisy.xy[:, :, 0] += np.array([0, 1, 0, 1, 0])[:, None]
    jitter, triples = residual_second_differences(truth, noisy)
    assert np.mean(jitter) == 2
    noisy.available[2] = False
    jitter, triples = residual_second_differences(truth, noisy)
    assert len(jitter) == 0  # No bridging the missing middle source frame.
    assert triples == 36


def test_assignment_preference_is_separate_from_anatomical_identity_truth():
    truth = ground_truth()
    prediction = prediction_from_truth(truth)
    left, right = [PENN_BODY_NAMES.index(name) for name in ("left_ankle", "right_ankle")]
    prediction.xy[2:, [left, right]] = prediction.xy[2:, [right, left]]
    result = ankle_assignment_preference(truth, prediction)
    assert result["gt_matching_prefers_swapped_assignment"] == 2
    assert result["gt_matching_prefers_direct_assignment"] == 2
    assert result["gt_matching_preference_transitions"] == 1
    assert "not_confirmed_anatomical" in result["semantics"]


def test_bilateral_convention_sensitivity_is_global_not_best_per_frame():
    truth = ground_truth()
    original = truth.xy.copy()
    alternate = swap_ground_truth_label_convention(truth)
    prediction = prediction_from_truth(truth)
    permutation = np.arange(12) ^ 1
    prediction.xy[2:] = prediction.xy[2:, permutation]
    primary, _ = score_clip(truth, {"raw": prediction})
    sensitivity, _ = score_clip(alternate, {"raw": prediction})
    # A best-per-frame oracle would yield 1.0; neither global convention does.
    assert primary["methods"]["raw"]["pck_all_visible"]["0.05"] == 0.5
    assert sensitivity["methods"]["raw"]["pck_all_visible"]["0.05"] == 0.5
    np.testing.assert_array_equal(truth.xy, original)
    np.testing.assert_array_equal(swap_ground_truth_label_convention(alternate).xy, truth.xy)


def test_close_or_equal_assignment_pairs_are_not_called_swaps():
    truth = ground_truth()
    left, right = [PENN_BODY_NAMES.index(name) for name in ("left_ankle", "right_ankle")]
    prediction = prediction_from_truth(truth)
    prediction.xy[:, [left, right], 0] = 50
    ambiguous = ankle_assignment_preference(truth, prediction)
    assert ambiguous["matching_preference_ambiguous"] == 4
    assert ambiguous["gt_matching_prefers_swapped_assignment"] == 0
    truth.xy[:, right] = truth.xy[:, left] + 0.1
    close = ankle_assignment_preference(truth, prediction)
    assert close["separated_gt_pairs"] == 0
    assert close["gt_pairs_too_close"] == 4
    assert close["swapped_preference_rate_on_returned_pairs"] is None


def test_abstention_cannot_improve_pck_or_paired_localization_by_itself():
    truth = ground_truth()
    raw = prediction_from_truth(truth)
    raw.xy[0] += 50
    candidate = deepcopy(raw)
    candidate.available[0] = False
    summary, _ = score_clip(truth, {"raw": raw, "refined_usable": candidate})
    assert (
        summary["methods"]["raw"]["localization_error_pixels_on_returned"]["mean"]
        > summary["methods"]["refined_usable"]["localization_error_pixels_on_returned"]["mean"]
    )
    pair = summary["paired"]["raw_vs_refined_usable"]
    assert pair["baseline_only_returned"] == 12
    assert pair["paired_mean_distance_delta_candidate_minus_baseline"] == 0
    assert pair["pck_all_visible_delta"]["0.1"] == 0


def test_bbox_normalization_is_per_clip_and_invisible_labels_are_excluded():
    truth = ground_truth()
    truth.bbox_scale_pixels = 60
    truth.visible[:, 0] = False
    prediction = prediction_from_truth(truth)
    prediction.xy[:, :, 0] += 5
    summary, _ = score_clip(truth, {"raw": prediction})
    stats = summary["methods"]["raw"]
    assert stats["visible_labels"] == 44
    assert stats["pck_all_visible"]["0.05"] == 0
    assert stats["pck_all_visible"]["0.1"] == 1


@pytest.mark.parametrize("script_location", ["absolute", "relative", "symlink"])
def test_real_mat_cache_path_verifies_hashes_and_counts_missing_clips(
    tmp_path, monkeypatch, script_location
):
    script = Path(evaluate_pose_accuracy.__file__).resolve()
    if script_location == "relative":
        monkeypatch.chdir(script.parents[1])
        monkeypatch.setattr(evaluate_pose_accuracy, "__file__", "scripts/evaluate_pose_accuracy.py")
    elif script_location == "symlink":
        alias = tmp_path / "pose_evaluation_alias.py"
        alias.symlink_to(script)
        monkeypatch.setattr(evaluate_pose_accuracy, "__file__", str(alias))
    truth = ground_truth(3)
    rows = []
    for clip in ("0001", "0002"):
        media = tmp_path / f"{clip}.avi"
        media.write_bytes(b"hash-only fixture; evaluator must not run new inference")
        label = tmp_path / f"{clip}.mat"
        save_label(label, truth)
        rows.append(
            {
                "clip_id": clip,
                "frames": 3,
                "phase_split": "val",
                "view": "left",
                "media": media.name,
                "label": label.name,
                "media_sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
                "label_sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
            }
        )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows))
    clip = cache_clip(truth)
    clip["media_sha256"] = rows[0]["media_sha256"]
    cache = tmp_path / "pose_cache.json"
    cache.write_text(
        json.dumps({"schema_version": 1, "feature_source": "predicted_pose", "clips": [clip]})
    )
    report = run_evaluation(
        manifest=manifest, data_root=tmp_path, pose_cache=cache, output=tmp_path / "report.json"
    )
    assert report["missing_cache_clips_counted_as_unavailable"] == ["0002"]
    assert report["code_sha256"]["scripts/evaluate_pose_accuracy.py"] == hashlib.sha256(
        script.read_bytes()
    ).hexdigest()
    assert set(report["origin_results"]) == {"zero", "one"}
    for method in METHODS:
        metrics = report["origin_results"]["zero"]["overall"]["methods"][method]
        assert metrics["visible_labels"] == 72
        assert metrics["coverage"] == 0.5
        assert metrics["pck_all_visible"]["0.05"] == 0.5
    (tmp_path / "0002.mat").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        run_evaluation(
            manifest=manifest, data_root=tmp_path, pose_cache=cache, output=tmp_path / "bad.json"
        )
