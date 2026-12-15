import hashlib
import json
import sys

import numpy as np
import pytest

from app.core.config import settings
from app.services.accuracy_analysis import analyze_cached_clip
from app.services.analysis_timeline import AnalysisTimeline
from scripts import cache_swing_evidence as cache


def test_raw_only_and_legacy_only_cache_provenance():
    timeline = {
        "analysis_width": 100,
        "analysis_height": 100,
        "source_width": 100,
        "source_height": 100,
        "source_frame_indices": [0, 1],
    }
    raw = analyze_cached_clip({"timeline": timeline, "raw_pose_sequence": []})
    legacy = analyze_cached_clip({"timeline": timeline, "pose_sequence": []})
    assert raw["pose_input_kind"] == "raw"
    assert legacy["pose_input_kind"] == "legacy_tracked"


def test_overwrite_recovers_truncated_cache_and_records_verified_time(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    video = data / "test.avi"
    video.write_bytes(b"synthetic-media-content")
    row = {
        "clip_id": "0001",
        "media": "test.avi",
        "frames": 10,
        "source_fps": 240,
        "phase_status": "matched",
        "phase_split": "train",
        "media_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
    }
    manifest = data / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    out = tmp_path / "cache"
    out.mkdir()
    target = out / "0001.json"
    target.write_text('{"interrupted":')
    calls = []

    def extract(path, clip_id, *, verified_capture_fps):
        calls.append(verified_capture_fps)
        return {
            "clip_id": clip_id,
            "pose_sequence": [],
            "elapsed_seconds": 1,
            "verified_capture_fps": verified_capture_fps,
            "legacy_prediction": {"decoded_frames": 10, "frame": None},
        }

    monkeypatch.setattr(settings, "pose_backend", "mediapipe")
    monkeypatch.setattr(cache, "extractor_fingerprint", lambda: {"fixture": True})
    monkeypatch.setattr(cache, "extract_clip", extract)
    base = ["cache", "--manifest", str(manifest), "--data-root", str(data), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", base + ["--overwrite"])
    assert cache.main() == 0
    assert calls == [240]
    assert json.loads(target.read_text())["verified_capture_fps"] == 240
    assert not target.with_name("0001.json.tmp").exists()

    # Same bytes/extractor, but corrected capture provenance: old cache must fail closed.
    row["source_fps"] = None
    manifest.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(sys, "argv", base)
    assert cache.main() == 1
    aggregate = json.loads((out / "pose_cache.json").read_text())
    assert aggregate["clips"] == []
    assert "Stale cache" in aggregate["errors"][0]["error"]


def test_failed_atomic_serialization_preserves_previous_result(tmp_path):
    target = tmp_path / "result.json"
    target.write_text('{"valid":true}')
    with pytest.raises(ValueError):
        cache.write_json_atomic(target, {"invalid": float("nan")})
    assert json.loads(target.read_text()) == {"valid": True}


def cached_clip():
    return {
        "clip_id": "0001",
        "timeline": AnalysisTimeline((0, 1), 100, 100, 100, 100).to_dict(),
        "raw_pose_sequence": [
            {"frame_index": i, "keypoints": []} for i in range(2)
        ],
        "source_frame_indices": [0, 1],
        "legacy_prediction": {"decoded_frames": 2, "frame": None},
    }


def test_cached_source_map_respects_original_video_bounds_and_pose_map():
    clip = cached_clip()
    clip["timeline"]["source_frame_indices"] = [0, 999]
    with pytest.raises(ValueError, match="beyond the original video"):
        analyze_cached_clip(clip)

    clip = cached_clip()
    clip["original_frame_count"] = 3
    with pytest.raises(ValueError, match="original frame counts disagree"):
        analyze_cached_clip(clip)

    clip = cached_clip()
    clip["source_frame_indices"] = [0, 7]
    with pytest.raises(ValueError, match="pose source frames disagree"):
        analyze_cached_clip(clip)


def test_cached_transform_cannot_disagree_with_inference_geometry():
    clip = cached_clip()
    clip["timeline"]["analysis_to_source_matrix"][0][2] = 10
    with pytest.raises(ValueError, match="transform disagrees"):
        analyze_cached_clip(clip)

    # Serialization roundoff is harmless; differences measured in pixels are not.
    clip["timeline"]["analysis_to_source_matrix"][0][2] = 1e-8
    assert analyze_cached_clip(clip)["status"] == "completed"


@pytest.mark.parametrize("failure", ["decoded_count", "debug_geometry"])
def test_single_video_cli_preserves_previous_result_when_validation_fails(
    tmp_path, monkeypatch, failure
):
    from scripts import analyze_swing_accuracy as cli

    video = tmp_path / "0001.avi"
    video.write_bytes(b"test source bytes")
    clip = cached_clip()
    clip["media_sha256"] = cache.digest(video)
    evidence = tmp_path / "cache.json"
    evidence.write_text(json.dumps(clip))
    output = tmp_path / "result"
    output.mkdir()
    result = output / "analysis.json"
    result.write_text('{"previous_valid_result": true}')
    decoded = [np.zeros((100, 100, 3), dtype=np.uint8)] * (
        3 if failure == "decoded_count" else 2
    )
    monkeypatch.setattr(cli, "decode_video", lambda _: (decoded, 30))

    def invalid_debug(*_):
        raise ValueError("Invalid overlay geometry")

    monkeypatch.setattr(cli, "render_debug", invalid_debug)
    monkeypatch.setattr(
        sys, "argv", [
            "analyze", "--video", str(video), "--cache", str(evidence),
            "--output", str(output),
        ],
    )
    with pytest.raises(ValueError):
        cli.main()
    assert json.loads(result.read_text()) == {"previous_valid_result": True}
    assert not result.with_name("analysis.json.tmp").exists()


def test_single_video_all_frame_left_extraction_records_actual_policy(tmp_path, monkeypatch):
    from scripts import analyze_swing_accuracy as cli

    video = tmp_path / "0001.avi"
    video.write_bytes(b"test source bytes")
    clip = cached_clip()
    clip["timeline"] = AnalysisTimeline((0, 1), 100, 100, 100, 100, mirrored=True).to_dict()
    clip["pose_label_transform"] = "swap_bilateral_names_after_pixel_mirroring"

    def extract(path, clip_id, **kwargs):
        assert path == video
        assert clip_id == "0001"
        assert kwargs == {
            "verified_capture_fps": None, "target_fps": None, "batting_direction": "left"
        }
        return clip

    monkeypatch.setattr(cli, "extract_clip", extract)
    monkeypatch.setattr(cli, "extractor_fingerprint", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        cli, "decode_video", lambda _: ([np.zeros((100, 100, 3), dtype=np.uint8)] * 2, 120)
    )
    output = tmp_path / "result"
    monkeypatch.setattr(
        sys, "argv", [
            "analyze", "--video", str(video), "--output", str(output),
            "--batting-direction", "left",
        ],
    )
    assert cli.main() == 0
    stored = json.loads((output / "analysis.json").read_text())
    assert stored["extractor"] == {"target_fps": None, "batting_direction": "left"}
    assert stored["accuracy_analysis"]["status"] == "completed"
    assert (output / "debug.html").is_file()
    assert not (output / "analysis.json.tmp").exists()


def test_extractor_fingerprint_distinguishes_sampling_and_handedness(monkeypatch):
    # This test exercises metadata only; it must never load inference weights.
    monkeypatch.setattr(cache, "digest", lambda _: "metadata-test-hash")
    baseline = cache.extractor_fingerprint()
    all_frames_left = cache.extractor_fingerprint(target_fps=None, batting_direction="left")
    selected_rate_right = cache.extractor_fingerprint(target_fps=60, batting_direction="right")
    assert baseline["normalization_target_fps"] == 30
    assert baseline["handedness"].startswith("unknown")
    assert all_frames_left["normalization_target_fps"] is None
    assert all_frames_left["handedness"] == "left"
    assert selected_rate_right["normalization_target_fps"] == 60
    assert selected_rate_right["handedness"] == "right"


def test_legacy_classifier_failure_preserves_observations_for_independent_analysis(
    tmp_path, monkeypatch
):
    raw = []
    hand = 0.32
    for frame in range(60):
        if 28 <= frame <= 37:
            hand += [0.003, 0.008, 0.015, 0.025, 0.040, 0.045, 0.035, 0.025, 0.010, 0.005][
                frame - 28
            ]
        points = {
            "left_shoulder": (0.42, 0.30), "right_shoulder": (0.58, 0.30),
            "left_hip": (0.43, 0.55), "right_hip": (0.57, 0.55),
            "left_wrist": (hand, 0.40), "right_wrist": (hand + 0.02, 0.40),
        }
        raw.append({
            "frame_index": frame,
            "keypoints": [
                {"name": name, "x": x, "y": y, "confidence": 0.9}
                for name, (x, y) in points.items()
            ],
        })
    pose = {"raw_pose_sequence": raw, "pose_sequence": raw}
    monkeypatch.setattr(cache.pipeline, "_run_pose_estimation", lambda *_: pose)
    monkeypatch.setattr(cache.pipeline, "_run_wrist_bat_estimation", lambda *_, **__: {})
    monkeypatch.setattr(cache.pipeline, "_run_pose_constrained_bat_tracking", lambda *_: {})
    monkeypatch.setattr(
        cache.pipeline, "_run_swing_classification",
        lambda *_, **__: {"status": "partial_failure", "error": "synthetic classifier failure"},
    )
    # The frozen baseline remains strict; only the evidence wrapper decouples it.
    with pytest.raises(RuntimeError, match="Swing classification failed"):
        cache.predict_normalized(
            "0001", {"fps": 30, "video_width": 100, "video_height": 100},
            list(range(60)), 60, evidence_sink={},
        )
    frames = [np.zeros((100, 100, 3), dtype=np.uint8)] * 60
    monkeypatch.setattr(cache, "decode_video", lambda _: (frames, 30))
    saved = tmp_path / "frames"
    saved.mkdir()
    monkeypatch.setattr(cache.pipeline, "_save_frames_to_temp_dir", lambda _: str(saved))
    clip = cache.extract_clip(tmp_path / "video.avi", "0001")
    assert not saved.exists()
    assert clip["legacy_prediction"]["status"] == "unavailable"
    assert clip["legacy_prediction"]["failure_type"] == "RuntimeError"
    assert "synthetic classifier failure" in clip["legacy_prediction"]["reason"]
    assert clip["legacy_prediction"]["frame"] is None
    assert clip["raw_pose_sequence"] == raw
    result = analyze_cached_clip(clip)
    assert result["status"] == "completed"
    assert result["events"]["peak_hand_speed"]["status"] == "estimated"
    assert 31 <= result["events"]["peak_hand_speed"]["source_frame"] <= 34
    assert result["events"]["contact"]["status"] == "unavailable"


def test_evidence_wrapper_does_not_hide_failure_before_any_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cache, "decode_video", lambda _: ([np.zeros((100, 100, 3), dtype=np.uint8)], 30)
    )
    saved = tmp_path / "frames"
    saved.mkdir()
    monkeypatch.setattr(cache.pipeline, "_save_frames_to_temp_dir", lambda _: str(saved))

    def missing_backend(*_, evidence_sink, **__):
        evidence_sink["pose_result"] = {"pose_sequence": [], "error": "Backend unavailable"}
        raise RuntimeError("Backend unavailable")

    monkeypatch.setattr(cache, "predict_normalized", missing_backend)
    with pytest.raises(RuntimeError, match="Backend unavailable"):
        cache.extract_clip(tmp_path / "video.avi", "0001")
    assert not saved.exists()
