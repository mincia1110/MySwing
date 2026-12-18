from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.coaching import (
    CoachingPriority,
    CoachingRegenerateRequest,
    CoachingReportResponse,
    KeyframesResponse,
)


def test_roundtrip():
    report = CoachingReportResponse(
        status="available",
        generated_at=datetime.now(timezone.utc),
        strengths=[dict(title="Balance", detail="steady", evidence_frames=[0])],
        priorities=[
            dict(rank=1, title="Head", observation="moves", why_it_matters="tracking", cue="look")
        ],
        drills=[dict(name="tee", target_priority="Head", instructions="look", reps_or_focus="5")],
    )
    assert CoachingReportResponse.model_validate_json(report.model_dump_json()) == report
    assert CoachingReportResponse.model_validate(report.model_dump(mode="json")) == report
    assert report.language == "ko" and report.priorities[0].confidence == "medium"
    assert CoachingReportResponse(status="unavailable").strengths == []
    assert CoachingRegenerateRequest().force is False
    assert (
        KeyframesResponse(
            status="available", items=[dict(keyframe_id="a", label="load", frame_index=0)]
        )
        .items[0]
        .frame_index
        == 0
    )


@pytest.mark.parametrize("fields", [dict(language="de"), dict(force=1), dict(extra=True)])
def test_strict(fields):
    with pytest.raises(ValidationError):
        CoachingRegenerateRequest(**fields)


@pytest.mark.parametrize("rank", [0, 3, "1"])
def test_rank(rank):
    with pytest.raises(ValidationError):
        CoachingPriority(rank=rank, title="", observation="", why_it_matters="", cue="")


def test_settings(monkeypatch):
    monkeypatch.setenv("MYSWING_COACHING_LLM_API_KEY", "abc123")
    assert "abc123" not in repr(Settings())
    with pytest.raises(ValidationError):
        Settings(coaching_llm_timeout_seconds=4)
