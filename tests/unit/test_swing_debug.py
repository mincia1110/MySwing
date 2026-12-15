"""Source alignment and injection boundaries of the standalone video debugger."""

import base64
import json
from html.parser import HTMLParser

import cv2
import numpy as np
import pytest

from app.services.analysis_timeline import AnalysisTimeline
from scripts.render_swing_debug import render_debug


class _Document(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.scripts = []
        self.tags = []
        self.reading = False
        self.payload = ""
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag == "script":
            self.scripts.append(dict(attrs))
            self.reading = dict(attrs).get("id") == "swing-data"

    def handle_endtag(self, tag):
        if tag == "script":
            self.reading = False

    def handle_data(self, data):
        if self.reading:
            self.payload += data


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
