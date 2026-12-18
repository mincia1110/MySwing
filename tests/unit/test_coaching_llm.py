import json
from unittest.mock import MagicMock

import httpx
import pytest
from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import Settings
from app.services.coaching_llm import CoachingLLMService, resolve_coaching_response, update_store
from app.services.evidence_pack import build_evidence_pack
from app.tasks.pipeline import _coaching_artifacts

PACK = {"keyframes": [{"frame_index": 0}, {"frame_index": 12}]}
OUTPUT = dict(
    summary="Steady stance",
    strengths=[dict(title="Base", detail="Stable", evidence_frames=[0, -1, 12, 999])],
    priorities=[],
    drills=[],
    limitations=[],
    abstained_topics=[],
)


@pytest.fixture
def client(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(httpx, "Client", factory)
    post = factory.return_value.__enter__.return_value.post
    post.return_value.json.return_value = {
        "choices": [{"message": {"content": "```json\n" + json.dumps(OUTPUT) + "\n```"}}]
    }
    return post


@pytest.fixture
def service():
    return CoachingLLMService(
        Settings(
            coaching_llm_enabled=True,
            coaching_llm_api_key="example",
            coaching_llm_base_url="https://example.invalid/v1/",
            coaching_llm_input_mode="multimodal",
        )
    )


def test_no_credentials(client):
    for key in [None, "", "  "]:
        assert (
            CoachingLLMService(Settings(coaching_llm_api_key=key)).generate(PACK, "ko").reason
            == "llm_not_configured"
        )
    client.assert_not_called()


@pytest.mark.parametrize("mode", ["multimodal", "text_only"])
def test_generate(service, client, mode):
    service.config.coaching_llm_input_mode = mode
    r = service.generate(PACK, "en", [b"jpeg"])
    assert r.input_mode == mode and r.strengths[0].evidence_frames == [0, 12]
    assert r.limitations and "absolute depth" in r.abstained_topics
    assert client.call_args.args[0] == "https://example.invalid/v1/chat/completions"
    assert client.call_args.kwargs["headers"]["Authorization"] == "Bearer example"
    messages = client.call_args.kwargs["json"]["messages"]
    assert "English" in messages[0]["content"]
    content = messages[1]["content"]
    if mode == "text_only":
        assert json.loads(content) == PACK
    else:
        assert content[1]["image_url"] == dict(detail="low", url="data:image/jpeg;base64,anBlZw==")
    data = update_store(PACK, r)
    assert resolve_coaching_response(data, "ko").reason == "language_not_generated"
    assert resolve_coaching_response(data, "en").available_languages == ["en"]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "{}",
        json.dumps(dict(OUTPUT, summary="95 mph")),
        json.dumps(dict(OUTPUT, summary=float("inf"))),
        json.dumps(dict(OUTPUT, priorities=[{"rank": 3}])),
    ],
)
def test_bad_output(service, client, content):
    client.return_value.json.return_value = {"choices": [{"message": {"content": content}}]}
    assert service.generate(PACK, "en").reason == "invalid_llm_output"


@pytest.mark.parametrize(
    "error,reason",
    [
        (httpx.ReadTimeout, "llm_timeout"),
        (httpx.HTTPError, "llm_error"),
        (RuntimeError, "llm_error"),
    ],
)
def test_failure(service, client, error, reason):
    client.side_effect = error("secret")
    response = service.generate(PACK, "ko")
    assert response.reason == reason and "secret" not in response.model_dump_json()
    assert resolve_coaching_response(update_store(PACK, response), "en").reason == reason


def test_evidence():
    pack = build_evidence_pack(
        dict(name="secret", email="secret", level="advanced", camera_direction="side"),
        dict(
            original_fps=60, source_frame_indices=[0, 2, 4, 6], quality_result={"warnings": ["dim"]}
        ),
        dict(
            phases={"load": [0, 3]},
            phase_source="proxy",
            swing_window=dict(start_frame=1, end_frame=3, isolation_applied=True),
        ),
        dict(
            head_stability_cm=float("nan"),
            unmeasurable_metrics=[dict(metric_name="speed", reason="blur")],
        ),
        dict(status="available", frames=["secret"], descriptors={"caveats": ["monocular"]}),
        dict(items=[dict(frame_index=2, s3_key="secret")]),
    )
    assert "secret" not in json.dumps(pack, allow_nan=False)
    assert pack["phases"][0]["start_frame"] == 2 and pack["phases"][0]["end_frame"] == 6
    assert pack["biomechanics"]["metrics"]["head_stability_cm"] is None
    assert pack["pose3d"]["descriptors"]["caveats"] == ["monocular"]
    assert pack["video"]["quality_check"]["warnings"] == ["dim"]


def test_optional_stages(monkeypatch):
    monkeypatch.setattr(
        "app.pipeline.pose3d.Pose3DService.lift", MagicMock(side_effect=RuntimeError)
    )
    monkeypatch.setattr(
        "app.services.keyframe_extractor.KeyframeExtractor.extract_and_upload",
        MagicMock(side_effect=RuntimeError),
    )
    monkeypatch.setattr(CoachingLLMService, "generate", MagicMock(side_effect=RuntimeError))
    data = _coaching_artifacts("id", {"fps": 30}, {}, {}, {}, {})
    assert data["pose3d_data"]["status"] == data["keyframes_data"]["status"] == "unavailable"
    assert data["coaching_data"]["evidence_pack"]["video"]["fps"] == 30
    assert data["coaching_data"]["last_error"]["reason"] == "llm_error"


@pytest.mark.parametrize(
    "target",
    [
        "app.pipeline.pose3d.onnx_lifter.OnnxPose3DLifter.is_available",
        "app.services.keyframe_extractor.KeyframeExtractor.extract_and_upload",
        "app.services.coaching_llm.CoachingLLMService.generate",
    ],
)
def test_soft_limits(monkeypatch, target):
    monkeypatch.setattr(target, MagicMock(side_effect=SoftTimeLimitExceeded))
    with pytest.raises(SoftTimeLimitExceeded):
        _coaching_artifacts("id", {}, {}, {}, {}, {})


def test_pipeline_maps_source_window_and_persists_without_credentials(monkeypatch):
    from app.core.config import settings
    from app.schemas.pose3d import Pose3DResponse

    monkeypatch.setattr(settings, "coaching_llm_api_key", None)
    lift = MagicMock(return_value=Pose3DResponse(status="unavailable", reason="disabled"))
    monkeypatch.setattr("app.pipeline.pose3d.Pose3DService.lift", lift)
    extract = MagicMock(return_value=({"status": "unavailable", "items": []}, []))
    monkeypatch.setattr(
        "app.services.keyframe_extractor.KeyframeExtractor.extract_and_upload", extract
    )
    video = dict(frame_count=10, source_frame_indices=list(range(0, 20, 2)), original_fps=60)
    raw = [{"frame_index": i} for i in (0, 4, 5, 9)]
    phases = dict(swing_window=dict(isolation_applied=True, start_frame=2, end_frame=7))
    data = _coaching_artifacts(
        "id", video, {"pose_sequence": raw}, phases, {}, {"batting_direction": "left"}
    )
    assert [p.frame_index for p in lift.call_args.args[0]] == [8, 10]
    assert list(extract.call_args.kwargs["indices"]) == list(range(2, 8))
    assert raw[1]["frame_index"] == 4
    store = data["coaching_data"]
    assert store["last_error"]["reason"] == "llm_not_configured"
    assert store["evidence_pack"]["swing_window"] == dict(
        start_frame=4, end_frame=14, isolation_applied=True
    )


def test_pose_frame_timeout_propagates(monkeypatch):
    from app.tasks.pipeline import _infer_pose_backend

    estimator = MagicMock()
    estimator.process_frame.side_effect = SoftTimeLimitExceeded
    monkeypatch.setattr(
        "app.pipeline.pose_backend.create_pose_estimator", MagicMock(return_value=estimator)
    )
    with pytest.raises(SoftTimeLimitExceeded):
        _infer_pose_backend([object()], "rtmpose")
    estimator.close.assert_called_once()


def test_biomechanics_failure_does_not_expose_exception(monkeypatch):
    from app.tasks.pipeline import _run_biomechanics_analysis

    monkeypatch.setattr(
        "app.tasks.pipeline._deserialize_pose_sequence",
        MagicMock(side_effect=RuntimeError("private@example.org")),
    )
    result = _run_biomechanics_analysis("id", {"pose_sequence": [{}]}, {}, {}, {}, 30)
    assert result["status"] == "partial_failure"
    pack = build_evidence_pack({}, {}, {}, result, {}, {})
    assert "private@example.org" not in json.dumps(pack)
    assert pack["unmeasurable_metrics"][0]["reason"] == "Biomechanics analysis failed"


def test_reasoning_effort_forwarded_when_configured(monkeypatch):
    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "요약",
                                    "strengths": [],
                                    "priorities": [],
                                    "drills": [],
                                    "limitations": [],
                                    "abstained_topics": [],
                                }
                            )
                        },
                    }
                ]
            }

    class _Client:
        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            captured["json"] = json
            return _Resp()

    monkeypatch.setattr("app.services.coaching_llm.httpx.Client", _Client)
    cfg = Settings(
        coaching_llm_enabled=True,
        coaching_llm_api_key="test-key",
        coaching_llm_reasoning_effort="none",
        coaching_llm_input_mode="text_only",
    )
    report = CoachingLLMService(cfg).generate({"keyframes": []}, "ko")
    assert report.status == "available"
    assert captured["json"]["reasoning_effort"] == "none"
