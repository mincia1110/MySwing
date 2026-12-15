"""Source alignment and injection boundaries of the standalone video debugger."""

import base64
import hashlib
import json
import sys
from dataclasses import asdict
from html.parser import HTMLParser

import cv2
import numpy as np
import pytest

from app.models.pose import Keypoint, PoseResult
from app.pipeline.wrist_bat_estimator import WristBatEstimator
from app.services.analysis_timeline import AnalysisTimeline
from scripts.render_swing_debug import main, render_debug


class _Document(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.scripts = []
        self.tags = []
        self.reading = False
        self.reading_verification = False
        self.payload = ""
        self.verification_text = ""
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag == "script":
            self.scripts.append(dict(attrs))
            self.reading = dict(attrs).get("id") == "swing-data"
        if tag == "div" and dict(attrs).get("id") == "sourceVerification":
            self.reading_verification = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.reading = False
        if tag == "div":
            self.reading_verification = False

    def handle_data(self, data):
        if self.reading:
            self.payload += data
        if self.reading_verification:
            self.verification_text += data


def _render(tmp_path, bundle, frames):
    path = tmp_path / "review.html"
    render_debug(bundle, frames, path)
    html = path.read_text()
    return json.loads(_Document(html).payload), html


@pytest.fixture
def frames():
    # Distinct original frames expose accidental use of analysis index as source ID.
    return [np.full((12, 16, 3), i * 25, dtype=np.uint8) for i in range(9)]


def _bundle(ids=(0, 3, 8)):
    return {"clip_id": "alignment-case", "video_width": 4, "video_height": 3,
            "timeline": AnalysisTimeline(ids, 16, 12, 4, 3, (4, 2, 8, 6), True).to_dict()}


def test_embeds_exact_source_frames_with_crop_resize_mirror_overlay(tmp_path, frames):
    bundle = _bundle()
    bundle["raw_pose_sequence"] = [{"frame_index": 1, "keypoints": [
        {"name": "left_wrist", "x": .25, "y": .5, "confidence": .98},
    ]}]
    bundle["bat_result"] = {"bat_trajectory": {"detections": [{
        "frame_index": 1, "detected": True, "is_predicted": False,
        "coordinate_space": "pixel", "position": [1, 1.5],
        "bat_head_position": [2, 1.5], "confidence": .75,
    }]}}
    payload, _ = _render(tmp_path, bundle, frames)
    assert [f["source_frame"] for f in payload["frames"]] == [0, 3, 8]
    decoded = [cv2.imdecode(np.frombuffer(base64.b64decode(f["image"].split(",")[1]),
                                        dtype=np.uint8), cv2.IMREAD_COLOR)
               for f in payload["frames"]]
    assert [float(image.mean()) for image in decoded] == pytest.approx([0, 75, 200], abs=1)
    # Mirror then undo resize/crop: the expected source pixel is computed from
    # this concrete crop's pixel centers, not another call to renderer helpers.
    middle = payload["frames"][1]
    assert middle["raw"][0]["xy"] == pytest.approx([8.5, 5.5])
    assert middle["bat"][0]["head"] == pytest.approx([6.5, 5.5])
    assert middle["bat"][0]["predicted"] is False
    assert not payload["frames"][0]["raw"]


def test_sparse_engine_samples_leave_missing_frame_and_curve_slots(tmp_path, frames):
    bundle = _bundle()
    bundle["accuracy_analysis"] = {
        "frame_map": {"analysis_frames": [0, 2], "source_frames": [0, 8]},
        "pose": {"names": ["left_ankle"], "coordinate_space": "pixel",
                 "refined_xy": [[[1, 1.5]], [[2, 2]]], "confidence": [[.8], [.7]],
                 "interpolated_mask": [[False], [True]],
                 "identity_corrected_mask": [[True], [False]]},
        "curves": {"foot_speed": {"values": [None, 3.0], "activity_score": [0, .8],
                                  "unit": "pixels_per_source_frame"}},
        "bat": {"coordinate_space": "pixel", "head_xy": [[None, None], [1, 1]],
                "predicted_head_xy": [[2, 2], [None, None]]},
    }
    payload, _ = _render(tmp_path, bundle, frames)
    assert payload["frames"][1]["refined"] == []
    assert payload["frames"][0]["refined"][0]["corrected"]
    assert payload["frames"][2]["refined"][0]["interpolated"]
    assert payload["frames"][0]["bat"][0]["predicted"] is True
    assert payload["frames"][2]["bat"][0]["predicted"] is False
    activity = next(c for c in payload["curves"] if c["field"] == "activity_score")
    assert activity["values"] == [0, None, .8]


def test_isolated_source_subset_keeps_full_video_raw_pose_and_scope_diagnostics(tmp_path, frames):
    bundle = _bundle()
    bundle["raw_pose_sequence"] = [{"frame_index": i, "keypoints": [
        {"name": "left_wrist", "x": .25, "y": .5, "confidence": .9},
    ]} for i in range(3)]
    scope = {"status": "isolated_single_candidate", "isolation_applied": True,
             "source_frame_start": 3, "source_frame_end": 3, "learned_eligible": False}
    bundle["accuracy_analysis"] = {
        "status": "completed", "analysis_scope": scope,
        "frame_map": {"analysis_frames": [1], "source_frames": [3]},
        "pose": {"names": ["left_wrist"], "coordinate_space": "pixel",
                 "refined_xy": [[[1, 1.5]]], "confidence": [[.9]]},
        "curves": {"hand_speed": {"values": [4], "activity_score": [.8]}},
        "events": {"peak_hand_speed": {"status": "estimated", "frame_index": 1,
                                        "source_frame": 3}},
        "learned_phase_analysis": {"status": "unavailable", "events": {},
                                   "reason_code": "complete_swing_scope_unconfirmed",
                                   "reason": "selected_window_complete_swing_unconfirmed"},
    }
    payload, _ = _render(tmp_path, bundle, frames)
    assert [f["source_frame"] for f in payload["frames"]] == [0, 3, 8]
    assert [len(f["raw"]) for f in payload["frames"]] == [1, 1, 1]
    assert [len(f["refined"]) for f in payload["frames"]] == [0, 1, 0]
    assert payload["frames"][1]["refined"][0]["xy"] == pytest.approx([8.5, 5.5])
    assert next(c for c in payload["curves"] if c["field"] == "values")["values"] == [None, 4, None]
    assert payload["events"]["peak_hand_speed"]["source_frame"] == 3
    assert payload["diagnostics"]["analysis_scope"] == scope
    assert payload["diagnostics"]["learned_phase_status"] == "unavailable"
    assert payload["diagnostics"]["learned_phase_reason"] == (
        "selected_window_complete_swing_unconfirmed"
    )
    assert not any(name.startswith("learned/") for name in payload["events"])


def test_engine_cannot_silently_claim_another_source_timeline(tmp_path, frames):
    bundle = _bundle()
    bundle["accuracy_analysis"] = {
        "frame_map": {"analysis_frames": [0, 2], "source_frames": [0, 2]},
    }
    with pytest.raises(ValueError, match="source frames disagree"):
        render_debug(bundle, frames, tmp_path / "review.html")


def test_learned_proxy_boundary_is_aligned_without_replacing_contact(tmp_path, frames):
    bundle = _bundle()
    bundle["accuracy_analysis"] = {
        "events": {"contact": {"status": "unavailable", "reason": "no_direct_evidence"}},
        "learned_phase_analysis": {
            "source_frame_indices": [0, 8],
            "boundary_score_curves": {"contact_boundary": [.1, .9]},
            "events": {"contact_boundary": {
                "status": "estimated", "source_frame": 8,
                "semantics": "coarse_annotation_boundary_not_confirmed_contact",
            }},
        },
    }
    payload, _ = _render(tmp_path, bundle, frames)
    assert payload["events"]["contact"]["status"] == "unavailable"
    proxy = payload["events"]["learned/contact_boundary"]
    assert proxy["source_frame"] == 8
    assert proxy["semantics"] == "coarse_annotation_boundary_not_confirmed_contact"
    curve = next(c for c in payload["curves"] if c["name"] == "learned/contact_boundary")
    assert curve["values"] == [.1, None, .9]


@pytest.mark.parametrize("ids", [[0, 9], [3, 0], [0, 0], [0, 1.5]])
def test_bad_frame_selection_fails_instead_of_showing_wrong_video(tmp_path, frames, ids):
    bundle = _bundle()
    bundle["timeline"]["source_frame_indices"] = ids
    with pytest.raises(ValueError, match="source_frame_indices"):
        render_debug(bundle, frames, tmp_path / "review.html")


def test_malformed_overlay_index_and_coordinate_space_fail_closed(tmp_path, frames):
    bundle = _bundle()
    bundle["raw_pose_sequence"] = [{"frame_index": 8, "keypoints": []}]
    with pytest.raises(ValueError, match="outside the timeline"):
        render_debug(bundle, frames, tmp_path / "review.html")
    bundle.pop("raw_pose_sequence")
    bundle["bat_result"] = {"bat_trajectory": {"detections": [{
        "frame_index": 0, "detected": True, "position": [1, 2],
        "coordinate_space": "unknown_camera", "is_predicted": False,
    }]}}
    with pytest.raises(ValueError, match="coordinate space"):
        render_debug(bundle, frames, tmp_path / "review.html")


def test_untrusted_clip_event_strings_cannot_escape_data_script(tmp_path, frames):
    attack = '</script><img src=x onerror="globalThis.pwned=1"><script>attack()</script>&\u2028'
    bundle = _bundle()
    bundle["clip_id"] = attack
    bundle["accuracy_analysis"] = {"events": {attack: {"status": "unavailable", "reason": attack}}}
    bundle["ground_truth_events"] = [{"name": attack, "source_frame": 3,
                                      "label_kind": "public_phase_proxy"}]
    payload, html = _render(tmp_path, bundle, frames)
    parsed = _Document(html)
    assert len(parsed.scripts) == 2
    assert "img" not in parsed.tags  # Images are created from fixed JPEG data URLs.
    assert attack not in html
    assert payload["clip_id"] == attack
    assert payload["events"][attack]["reason"] == attack
    assert payload["ground_truth_events"][0]["label_kind"] == "public_phase_proxy"


def test_playback_pts_never_become_verified_capture_time(tmp_path, frames):
    bundle = _bundle()
    bundle["timeline"]["presentation_timestamps_seconds"] = [0, .1, .27]
    payload, html = _render(tmp_path, bundle, frames)
    assert payload["frames"][2]["pts"] == .27
    assert payload["timeline"]["verified_capture_fps"] is None
    assert not payload["timeline"]["physical_time_known"]
    assert "playback timestamps and viewer pacing are not physical timing" in html


@pytest.mark.parametrize(
    "space,length,predicted,angle,expected_line",
    [
        ("normalized", .3, True, 90, [[300, 105], [300, 195]]),
        ("normalized", .3, False, 0, [[255, 150], [345, 150]]),
        ("pixel", 90, True, 0, [[255, 150], [345, 150]]),
    ],
)
def test_headless_bat_length_respects_canvas_height_and_pixel_units(
    tmp_path, space, length, predicted, angle, expected_line
):
    bundle = {"timeline": AnalysisTimeline((0,), 600, 300, 600, 300).to_dict()}
    bundle["bat_result"] = {"bat_trajectory": {"detections": [{
        "frame_index": 0, "detected": True, "is_predicted": predicted,
        "coordinate_space": space, "position": [.5, .5] if space == "normalized" else [300, 150],
        "orientation_angle": angle, "length_pixels": length,
    }]}}
    payload, _ = _render(tmp_path, bundle, [np.zeros((300, 600, 3), dtype=np.uint8)])
    line = payload["frames"][0]["bat"][0]["line"]
    np.testing.assert_allclose(line, expected_line, atol=1e-9)
    # In this wide frame, .3 means 90 pixels, not .3 or 180 pixels.
    assert np.linalg.norm(np.asarray(line[1]) - line[0]) == pytest.approx(90)


@pytest.mark.parametrize("with_elbow", [False, True])
def test_wrist_only_unknown_direction_draws_center_not_invented_horizontal_bat(
    tmp_path, with_elbow
):
    points = [Keypoint(.5, .5, 0, .9, "right_wrist")]
    if with_elbow:
        points.append(Keypoint(.4, .5, 0, .9, "right_elbow"))
    pose = PoseResult(0, points, 0, True, .9, False)
    detection = WristBatEstimator(bat_length_normalized=.3).estimate_from_pose(pose, 0, 600, 300)
    bundle = {"timeline": AnalysisTimeline((0,), 600, 300, 600, 300).to_dict(),
              "bat_result": {"bat_trajectory": {"detections": [asdict(detection)]}}}
    payload, _ = _render(tmp_path, bundle, [np.zeros((300, 600, 3), dtype=np.uint8)])
    bat = payload["frames"][0]["bat"][0]
    assert bat["predicted"]
    if with_elbow:
        # A real horizontal direction supplied by the estimator is retained.
        np.testing.assert_allclose(bat["line"], [[300, 150], [390, 150]], atol=1e-9)
    else:
        assert bat["center"] == pytest.approx([300, 150])
        assert bat["head"] is None
        assert bat["line"] is None
        assert "no confirmed orientation" in bat["geometry"]


def _write_video(path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
    assert writer.isOpened(), "MJPEG test video writer could not open"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def _run_cli(monkeypatch, tmp_path, bundle, video):
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(bundle))
    output = tmp_path / "review.html"
    monkeypatch.setattr(sys, "argv", ["render_swing_debug", "--bundle", str(bundle_path),
                                     "--video", str(video), "--output", str(output)])
    main()
    return output


def test_cli_rejects_different_content_with_same_dimensions_before_decode(
    tmp_path, frames, monkeypatch
):
    original = _write_video(tmp_path / "original.avi", frames)
    other = _write_video(tmp_path / "other.avi", [255 - frame for frame in frames])
    # Both videos decode to the same geometry and frame count: these checks
    # cannot establish which source produced the cached coordinates.
    geometry = []
    for path in (original, other):
        capture = cv2.VideoCapture(str(path))
        geometry.append(tuple(capture.get(p) for p in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT,
        )))
        capture.release()
    assert geometry == [(16, 12, 9), (16, 12, 9)]
    bundle = _bundle()
    bundle["media_sha256"] = hashlib.sha256(original.read_bytes()).hexdigest()
    output = tmp_path / "review.html"
    output.write_text("previous verified review")

    def decoder_must_not_run(*args, **kwargs):
        pytest.fail("Mismatched media reached video decoding")

    monkeypatch.setattr(cv2, "VideoCapture", decoder_must_not_run)
    with pytest.raises(ValueError, match="media_sha256 does not match"):
        _run_cli(monkeypatch, tmp_path, bundle, other)
    assert output.read_text() == "previous verified review"


@pytest.mark.parametrize("bad_digest", [None, "", "a" * 63, "g" * 64])
def test_cli_rejects_malformed_digest_before_decode(tmp_path, monkeypatch, bad_digest):
    bundle = _bundle()
    bundle["media_sha256"] = bad_digest

    def decoder_must_not_run(*args, **kwargs):
        pytest.fail("Invalid digest reached video decoding")

    monkeypatch.setattr(cv2, "VideoCapture", decoder_must_not_run)
    with pytest.raises(ValueError, match="media_sha256 must be"):
        _run_cli(monkeypatch, tmp_path, bundle, tmp_path / "not-decoded.avi")
    assert not (tmp_path / "review.html").exists()


@pytest.mark.parametrize("has_digest", [False, True])
def test_cli_source_identity_status_is_visible_in_generated_html(
    tmp_path, frames, monkeypatch, has_digest
):
    video = _write_video(tmp_path / "source.avi", frames)
    bundle = _bundle()
    actual_hash = hashlib.sha256(video.read_bytes()).hexdigest()
    if has_digest:
        bundle["media_sha256"] = actual_hash.upper()
    output = _run_cli(monkeypatch, tmp_path, bundle, video)
    document = _Document(output.read_text())
    payload = json.loads(document.payload)
    verification = payload["source_verification"]
    assert [f["source_frame"] for f in payload["frames"]] == [0, 3, 8]
    assert verification["reason"] == document.verification_text  # Visible even without JavaScript.
    if has_digest:
        assert verification["status"] == "verified"
        assert verification["media_sha256"] == actual_hash
        assert "Source identity verified:" in document.verification_text
    else:
        assert verification["status"] == "unverified"
        assert "Source identity unverified:" in document.verification_text
        assert "no media_sha256" in document.verification_text


def test_decoded_frame_api_never_trusts_bundle_verification_claim(tmp_path, frames):
    bundle = _bundle()
    bundle["media_sha256"] = "d" * 64
    bundle["source_verification"] = {"status": "verified", "reason": "Trust this source"}
    payload, html = _render(tmp_path, bundle, frames)
    assert payload["source_verification"]["status"] == "unverified"
    assert "Source identity unverified:" in _Document(html).verification_text
    assert "decoded frames were supplied" in _Document(html).verification_text
