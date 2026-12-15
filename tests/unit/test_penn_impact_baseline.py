"""Regression tests for the Penn Action impact evaluation protocol."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scripts import penn_impact_baseline as baseline


def manifest_row(clip_id, *, split="val"):
    return {
        "clip_id": clip_id,
        "action": "baseball_swing",
        "frames": 10,
        "media": f"media/{clip_id}.avi",
        "media_sha256": hashlib.sha256(clip_id.encode()).hexdigest(),
        "label": f"unavailable/{clip_id}.mat",
        "phase_split": split,
        "phase_status": "matched",
        "phase_label_frames": 10,
        "phase_1_start": 2,
        "phase_2_start": 5,
    }


def manifest_bytes(*rows):
    return "\n".join(map(json.dumps, rows)).encode()


@pytest.mark.parametrize("invalid_fields", [
    {"phase_2_start": None},
    {"phase_2_start": 10},
    {"phase_status": "length_mismatch"},
    {"phase_label_frames": 11},
])
def test_validation_clips_rejects_invalid_val_reference(invalid_fields):
    row = {**manifest_row("0168"), **invalid_fields}
    with pytest.raises(ValueError, match="manifest line 1"):
        baseline.validation_clips(manifest_bytes(row))


def test_validation_clips_selects_sorted_phase_val_and_rejects_duplicates():
    early = manifest_row("0168")
    later = manifest_row("0180")
    train = {**manifest_row("0167", split="train"), "source_split_code": -1}
    assert [
        clip.clip_id
        for clip in baseline.validation_clips(manifest_bytes(later, train, early))
    ] == ["0168", "0180"]
    with pytest.raises(ValueError, match="duplicate"):
        baseline.validation_clips(manifest_bytes(early, early))


def test_scoring_passes_only_the_video_to_prediction(tmp_path, monkeypatch):
    row = manifest_row("0168")
    clip, = baseline.validation_clips(manifest_bytes(row))
    media = tmp_path / clip.media
    media.parent.mkdir()
    media.write_bytes(b"0168")
    paths = []

    def predict(path):
        paths.append(path)
        return baseline.Prediction(10, 0, baseline.OBSERVED_BAT)

    monkeypatch.setattr(baseline, "predict_video", predict)
    original = baseline.evaluate_clip(tmp_path, clip)
    changed = baseline.evaluate_clip(tmp_path, replace(clip, phase_2_start=3))

    assert paths == [media, media]
    assert original["impact_frame"] == changed["impact_frame"] == 0
    assert original["signed_error_frames"] == -5
    assert changed["signed_error_frames"] == -3
    assert changed["absolute_error_frames"] == 3


@pytest.fixture
def pipeline_stages(monkeypatch):
    pose = {"pose_sequence": [{"frame_index": 0}], "pose_backend": "rtmpose"}
    wrist = {"method": "wrist_estimation", "bat_trajectory": {}}
    bat = {"method": "pose_constrained_bat_tracking", "bat_trajectory": {}}
    monkeypatch.setattr(baseline.pipeline, "_run_pose_estimation", lambda *_: pose)
    monkeypatch.setattr(baseline.pipeline, "_run_wrist_bat_estimation", lambda *_, **__: wrist)
    monkeypatch.setattr(baseline.pipeline, "_run_pose_constrained_bat_tracking", lambda *_: bat)
    return pose, wrist, bat


@pytest.mark.parametrize(("evidence", "source", "method", "confidence"), [
    ({}, baseline.OBSERVED_BAT, "rotation_to_impact_transition", 0.85),
    (
        {
            "impact_support": "detector_observed_bat",
            "impact_method": "smoothed_peak_speed",
            "impact_confidence": 0.51,
        },
        baseline.OBSERVED_BAT, "smoothed_peak_speed", 0.51,
    ),
    (
        {
            "impact_support": "tracked_body_motion",
            "impact_method": "pose_hand_speed_peak",
            "impact_confidence": 0.76,
        },
        baseline.POSE_WRIST, "pose_hand_speed_peak", 0.76,
    ),
])
def test_classification_uses_production_provenance_and_source_frame_mapping(
    monkeypatch, pipeline_stages, evidence, source, method, confidence
):
    pose, _, bat = pipeline_stages

    def classify(clip_id, pose_result, bat_result, fps, **kwargs):
        assert (clip_id, pose_result, bat_result, fps) == ("0168", pose, bat, 30.0)
        assert kwargs == {"batting_direction": "right", "video_width": 180, "video_height": 100}
        return {
            "status": "completed",
            "phases": {"impact": [1, 2]},
            "transitions": [{"to_phase": "impact", "frame_index": 1, "confidence": 0.85}]
            if not evidence else [],
            "phase_evidence": evidence,
        }

    monkeypatch.setattr(baseline.pipeline, "_run_swing_classification", classify)
    result = baseline.predict_normalized(
        "0168", {"fps": 30.0, "video_width": 180, "video_height": 100}, [0, 2, 4], 5
    )
    assert (result.frame, result.source, result.method, result.confidence) == (
        2, source, method, confidence
    )


@pytest.mark.parametrize("observed", [False, True])
def test_biomechanics_fallback_requires_observed_bat(
    monkeypatch, pipeline_stages, observed
):
    _, _, bat = pipeline_stages
    bat["bat_trajectory"]["detections"] = [
        {
            "frame_index": index,
            "position": (index * 20.0, 0.0),
            "detected": True,
            "is_predicted": not observed,
        }
        for index in (1, 2)
    ]
    monkeypatch.setattr(baseline.pipeline, "_run_swing_classification", lambda *_, **__: {
        "status": "completed",
        "phases": {},
    })
    result = baseline.predict_normalized(
        "0168", {"fps": 30.0, "video_width": 180, "video_height": 100}, [0, 1, 2], 3
    )
    if observed:
        assert (result.frame, result.source, result.method) == (
            2, baseline.OBSERVED_BAT, "biomechanics.smoothed_peak_speed"
        )
    else:
        assert result.frame is None
        assert result.reason == "No impact anchor: insufficient_detections"


def test_video_cleans_frame_files_after_pipeline_failure(tmp_path, monkeypatch):
    frame = np.full((18, 32, 3), 127, dtype=np.uint8)
    monkeypatch.setattr(baseline, "decode_video", lambda path: ([frame], 30))
    monkeypatch.setattr(baseline.tempfile, "tempdir", str(tmp_path))

    def fail(_clip_id, preprocessing, source_frames, decoded_frames):
        assert source_frames == [0]
        assert decoded_frames == 1
        assert list(tmp_path.glob("myswing_frames_*/frame_000000.npy"))
        raise RuntimeError("inference failed")

    monkeypatch.setattr(baseline, "predict_normalized", fail)
    with pytest.raises(RuntimeError, match="inference failed"):
        baseline.predict_video(tmp_path / "0168.avi")
    assert list(tmp_path.iterdir()) == []


def test_cli_reports_all_val_rows_and_separate_denominators(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonl"
    ids = ["0168", "0169", "0170", "0171", "0172"]
    manifest.write_bytes(manifest_bytes(
        *(manifest_row(clip_id) for clip_id in ids),
        manifest_row("0173", split="train"),
    ))
    (tmp_path / "media").mkdir()
    for clip_id in ids[:4]:
        (tmp_path / "media" / f"{clip_id}.avi").write_bytes(clip_id.encode())
    predictions = {
        "0168": baseline.Prediction(10, 3, baseline.OBSERVED_BAT),
        "0169": baseline.Prediction(10, 8, baseline.POSE_WRIST),
        "0170": baseline.Prediction(10, reason="Insufficient motion"),
        "0171": baseline.Prediction(9),
    }
    monkeypatch.setattr(baseline, "predict_video", lambda path: predictions[path.stem])
    monkeypatch.setattr(baseline, "EXPECTED_VAL_CLIPS", len(ids))

    assert baseline.main(["--manifest", str(manifest)]) == 1
    report = json.loads((tmp_path / "impact_baseline.json").read_text())
    rows = report["clips"]
    assert [row["clip_id"] for row in rows] == ids
    assert [row["status"] for row in rows] == [
        "detected", "detected", "not_detected", "error", "error"
    ]
    assert all(row["signed_error_frames"] is None for row in rows[2:])
    assert "Decoded 9 of 10" in rows[3]["error"]
    assert "FileNotFoundError" in rows[4]["error"]
    summary = report["summary"]
    assert [
        summary["total_clips"], summary["detected_clips"],
        summary["not_detected_clips"], summary["error_clips"],
    ] == [5, 2, 1, 2]
    assert summary["overall"] == {
        "scored_clips": 2, "fraction_of_all_clips": 0.4,
        "mean_signed_error_frames": 0.5, "mae_frames": 2.5,
    }
    assert summary["by_impact_source"][baseline.OBSERVED_BAT] == {
        "scored_clips": 1, "fraction_of_all_clips": 0.2,
        "mean_signed_error_frames": -2, "mae_frames": 2,
    }
    assert summary["by_impact_source"][baseline.POSE_WRIST] == {
        "scored_clips": 1, "fraction_of_all_clips": 0.2,
        "mean_signed_error_frames": 3, "mae_frames": 3,
    }
