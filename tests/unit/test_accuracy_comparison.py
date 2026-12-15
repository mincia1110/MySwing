"""Comparison provenance checks, independent of expensive model inference."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import compare_accuracy_engines as comparison


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


@pytest.fixture
def comparison_case(tmp_path, monkeypatch):
    rows = [
        {
            "clip_id": cid,
            "phase_split": split,
            "frames": 12,
            "phase_1_start": 4,
            "phase_2_start": 8,
            "media_sha256": digest * 64,
        }
        for cid, split, digest in [
            ("train_clip", "train", "a"),
            ("val_a", "val", "b"),
            ("val_b", "val", "c"),
        ]
    ]
    manifest, cache, model, output = (
        tmp_path / name for name in ("manifest.jsonl", "cache.json", "model.npz", "report.json")
    )
    _write_manifest(manifest, rows)
    payload = {
        "schema_version": 1,
        "feature_source": "predicted_pose",
        "manifest_sha256": _hash(manifest),
        "repository_head_at_extraction": "working-tree-base",
        "extractor": {"code_sha256": "instrumented-extractor"},
        "clips": [
            {
                "clip_id": row["clip_id"],
                "media_sha256": row["media_sha256"],
                "pose_sequence": [],
                "legacy_prediction": {"frame": 8, "confidence": 0.7},
            }
            for row in rows
            if row["phase_split"] == "val"
        ],
    }
    cache.write_text(json.dumps(payload))
    # Artifact loading itself is tested in test_accuracy_learning; here the
    # preflight loader and deployment boundary are instrumented separately.
    model.write_bytes(b"synthetic comparison contract fixture")
    provenance = {
        "feature_source": "predicted_pose",
        "training_clip_ids": ["train_clip"],
        "manifest_sha256": _hash(manifest),
        "pose_cache_sha256": _hash(cache),
    }
    loader = Mock(return_value=SimpleNamespace(metadata={"provenance": provenance}))
    monkeypatch.setattr(comparison.TemporalPhaseModel, "load", loader)
    analyzer = Mock(
        side_effect=lambda clip, **kwargs: {
            "status": "completed",
            "events": {},
            "learned_phase_analysis": {
                "status": "completed",
                "model_sha256": _hash(model),
                "events": {
                    "contact_boundary": {
                        "status": "estimated",
                        "source_frame": 8,
                        "score": 0.8,
                    },
                },
            },
        }
    )
    monkeypatch.setattr(comparison, "analyze_cached_clip", analyzer)
    return SimpleNamespace(
        rows=rows,
        manifest=manifest,
        cache=cache,
        model=model,
        output=output,
        payload=payload,
        provenance=provenance,
        loader=loader,
        analyzer=analyzer,
    )


def _compare(case, **kwargs):
    return comparison.compare(case.manifest, case.cache, case.model, case.output, **kwargs)


def test_oracle_evidence_is_rejected_before_any_prediction(comparison_case):
    case = comparison_case
    case.payload["feature_source"] = "ground_truth_pose_oracle"
    case.cache.write_text(json.dumps(case.payload))
    with pytest.raises(ValueError, match="oracle caches"):
        _compare(case)
    case.loader.assert_not_called()
    case.analyzer.assert_not_called()
    assert not case.output.exists()


@pytest.mark.parametrize("source", ["ground_truth_pose_oracle", None])
def test_oracle_or_unattributed_model_is_rejected(comparison_case, source):
    case = comparison_case
    case.provenance["feature_source"] = source
    with pytest.raises(ValueError, match="predicted_pose training"):
        _compare(case)
    case.analyzer.assert_not_called()


@pytest.mark.parametrize("ids", [None, [], "train_clip", [""], ["x", "x"], [False]])
def test_training_identity_provenance_must_be_known(comparison_case, ids):
    case = comparison_case
    case.provenance["training_clip_ids"] = ids
    with pytest.raises(ValueError, match="training_clip_ids"):
        _compare(case)
    case.analyzer.assert_not_called()


def test_relabeling_a_training_clip_as_validation_cannot_hide_leakage(comparison_case):
    case = comparison_case
    case.provenance["training_clip_ids"].append("val_a")
    with pytest.raises(ValueError, match="overlap.*val_a"):
        _compare(case)
    case.analyzer.assert_not_called()


def test_genuinely_new_test_inputs_may_have_different_training_hashes(comparison_case):
    case = comparison_case
    case.provenance["manifest_sha256"] = "1" * 64
    case.provenance["pose_cache_sha256"] = "2" * 64
    test_rows = [dict(row, phase_split="test") for row in case.rows[1:]]
    _write_manifest(case.manifest, test_rows)
    report = _compare(case, split="test")
    assert report["feature_source"] == "predicted_pose"
    assert report["model_training_provenance"]["evaluation_training_clip_id_overlap"] == []
    assert report["model_training_provenance"]["training_input_matches_comparison"] == {
        "manifest": False,
        "pose_cache": False,
    }
    assert report["cache_manifest_provenance"]["matches_comparison_manifest"] is False
    assert report["independent_generalization_claim"] is False
    assert report["evaluation_role"] == "test_independence_not_established_by_this_script"
    assert report["comparison"]["candidate"]["overall"]["observed_labels"] == 2
    case.loader.assert_called_once_with(case.model, expected_sha256=_hash(case.model))


def test_absent_baseline_head_is_not_invented_from_extraction_revision(comparison_case):
    case = comparison_case
    report = _compare(case)
    assert report["baseline_reference_head"] is None
    assert report["baseline_reference_status"] == "unverified_no_frozen_baseline_head_declared"
    assert report["repository_head_at_extraction"] == "working-tree-base"
    assert report["extractor"] == {"code_sha256": "instrumented-extractor"}


def test_missing_cache_remains_in_full_cohort_denominators(comparison_case):
    case = comparison_case
    case.payload["clips"] = case.payload["clips"][:1]
    case.cache.write_text(json.dumps(case.payload))
    report = _compare(case)
    candidate = report["comparison"]["candidate"]["overall"]
    assert candidate["observed_labels"] == 2
    assert candidate["returned_observed"] == 1
    assert candidate["abstained_observed"] == 1
    assert candidate["within_tolerance_accuracy_all_observed"]["1"] == 0.5
    assert candidate["frame_error_on_returned"]["mae"] == 0
    assert len(report["candidate_predictions"]) == 2


def test_nonexistent_evaluation_split_does_not_emit_an_empty_success(comparison_case):
    case = comparison_case
    with pytest.raises(ValueError, match="no matched test evaluation clips"):
        _compare(case, split="test")
    case.loader.assert_not_called()
    assert not case.output.exists()


def test_training_split_is_never_a_comparison_evaluation_cohort(comparison_case):
    with pytest.raises(ValueError, match="never training data"):
        _compare(comparison_case, split="train")


def test_invalid_media_identity_cannot_bypass_missing_cache_checks(comparison_case):
    case = comparison_case
    case.rows[-1].pop("media_sha256")
    _write_manifest(case.manifest, case.rows)
    case.payload["clips"] = case.payload["clips"][:1]
    case.cache.write_text(json.dumps(case.payload))
    with pytest.raises(ValueError, match="val_b.*valid media SHA-256"):
        _compare(case)
    case.analyzer.assert_not_called()


def test_invalid_model_is_an_execution_failure_not_normal_abstention(comparison_case):
    case = comparison_case
    case.loader.side_effect = ValueError("invalid model parameters")
    with pytest.raises(ValueError, match="invalid model parameters"):
        _compare(case)
    case.analyzer.assert_not_called()
    assert not case.output.exists()


def test_model_replacement_during_run_invalidates_report(comparison_case):
    case = comparison_case
    case.analyzer.side_effect = lambda *args, **kwargs: {
        "status": "completed",
        "events": {},
        "learned_phase_analysis": {"model_sha256": "f" * 64, "events": {}},
    }
    with pytest.raises(ValueError, match="artifact changed"):
        _compare(case)
    assert not case.output.exists()


def test_comparison_forwards_manifest_frame_count_and_rejects_length_mismatch(comparison_case):
    case = comparison_case
    _compare(case)
    expected_counts = [
        call.kwargs["expected_original_frame_count"] for call in case.analyzer.call_args_list
    ]
    assert expected_counts == [row["frames"] for row in case.rows if row["phase_split"] == "val"]

    case.payload["clips"][0].update(
        raw_pose_sequence=[{"frame_index": i, "keypoints": []} for i in range(6)],
        timeline={
            "analysis_width": 100, "analysis_height": 100,
            "source_width": 100, "source_height": 100,
            "source_frame_indices": list(range(6)),
        },
        legacy_prediction={"frame": 2, "decoded_frames": 6},
    )
    case.cache.write_text(json.dumps(case.payload))
    from unittest.mock import patch

    from app.services.accuracy_analysis import analyze_cached_clip

    with patch(
        "scripts.compare_accuracy_engines.analyze_cached_clip",
        side_effect=analyze_cached_clip,
    ):
        with pytest.raises(ValueError, match="Cached original frame counts disagree"):
            _compare(case)
