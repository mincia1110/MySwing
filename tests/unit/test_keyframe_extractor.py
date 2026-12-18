from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from celery.exceptions import SoftTimeLimitExceeded

from app.services.keyframe_extractor import (
    KeyframeExtractor,
    build_keyframes_response,
    download_keyframes,
    select_keyframes,
)


def test_sampling():
    assert select_keyframes([], {}) == []
    chosen = select_keyframes(
        range(8, 51), {"stance": [0, 5], "impact": [16, 20], "load": [16, 20]}, 18
    )
    assert len(chosen) == 6 and chosen == sorted(chosen)
    assert chosen[0][0] == 8 and chosen[-1][0] == 50
    assert (18, "impact_proxy") in chosen
    assert len({i for i, _ in chosen}) == 6
    assert select_keyframes([0, 0, 1], {}) == [(0, "swing"), (1, "swing")]


@pytest.fixture
def capture(monkeypatch):
    cap = MagicMock()
    image = np.zeros((200, 800, 3), np.uint8)
    image[:, :200] = 255
    cap.read.return_value = True, image
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: cap)
    return cap


def test_original_orientation_and_mapping(capture):
    s3 = MagicMock()
    data, images = KeyframeExtractor(s3).extract_and_upload(
        "id",
        "movie",
        indices=range(6),
        phases={"stance": [0, 0]},
        source_indices=[0, 2, 4, 6, 8, 10],
        fps=20,
    )
    assert data["status"] == "available" and len(images) == 6
    assert data["items"][-1]["timestamp_sec"] == 0.5
    assert data["items"][-1]["s3_key"] == "analyses/id/keyframes/kf6_10.jpg"
    assert s3._client.put_object.call_count == 6
    capture.release.assert_called_once()
    frame = cv2.imdecode(np.frombuffer(images[0], np.uint8), 1)
    assert frame.shape == (160, 640, 3) and frame[0, 0, 0] > 240 and frame[0, -1, 0] < 10
    s3.generate_presigned_download_url.return_value = "https://signed"
    response = build_keyframes_response(data, s3, "id")
    assert response.items[0].image_url == "https://signed"
    assert "s3_key" not in response.model_dump_json()
    assert build_keyframes_response(data, s3, "other").status == "unavailable"


def test_storage_failure(capture, monkeypatch):
    s3 = MagicMock()
    s3._client.put_object.side_effect = RuntimeError("secret")
    extractor = KeyframeExtractor(s3)
    data, images = extractor.extract_and_upload("id", "movie", indices=[0], phases={})
    assert data["reason"] == "keyframe_upload_failed" and not images
    monkeypatch.setattr("app.services.keyframe_extractor.get_s3_client", lambda: s3)
    s3._client.get_object.side_effect = RuntimeError
    assert (
        download_keyframes(
            {"status": "available", "items": [{"s3_key": "analyses/id/keyframes/a.jpg"}]}, "id"
        )
        == []
    )
    capture.read.side_effect = SoftTimeLimitExceeded
    with pytest.raises(SoftTimeLimitExceeded):
        extractor.extract_and_upload("id", "movie", indices=[0], phases={})
    assert capture.release.call_count == 2
