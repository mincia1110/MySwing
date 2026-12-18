from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api import analyses
from app.schemas.coaching import CoachingRegenerateRequest, CoachingReportResponse
from app.services.coaching_llm import unavailable, update_store

pytestmark = pytest.mark.asyncio


def db_for(*rows):
    db = AsyncMock()
    db.execute.side_effect = [
        SimpleNamespace(scalar_one_or_none=lambda value=row: value) for row in rows
    ]
    return db


@pytest.fixture
def analysis():
    return SimpleNamespace(
        id=uuid4(),
        user_id=uuid4(),
        status="completed",
        video_id=uuid4(),
        created_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def row(analysis):
    report = CoachingReportResponse(status="available", language="ko", summary="기존")
    return SimpleNamespace(
        coaching_data=update_store({"phase_source": "proxy"}, report),
        keyframes_data=dict(
            status="available",
            items=[
                dict(
                    keyframe_id="kf1",
                    frame_index=0,
                    label="stance",
                    s3_key=f"analyses/{analysis.id}/keyframes/kf1_0.jpg",
                )
            ],
        ),
        pose3d_data={"status": "unavailable", "reason": "missing"},
        overlay_video_key=None,
        biomechanics_data={},
        swing_phases_data={},
        evaluations_data=[],
        improvements_data=[],
        drill_recommendations=[],
    )


async def test_report(analysis, row, monkeypatch):
    s3 = MagicMock()
    s3.generate_presigned_download_url.return_value = "https://example.invalid/signed"
    monkeypatch.setattr(analyses, "get_s3_client", lambda: s3)
    monkeypatch.setattr(analyses, "build_user_trends", AsyncMock(side_effect=RuntimeError))
    r = await analyses.get_analysis_report(
        analysis.id, lang="en", current_user_id=analysis.user_id, db=db_for(analysis, row, None)
    )
    assert r.pose3d.reason == "missing" and r.coaching.reason == "language_not_generated"
    assert r.coaching.available_languages == ["ko"]
    assert r.keyframes.items[0].image_url.endswith("/signed")
    assert "s3_key" not in r.model_dump_json()


@pytest.mark.parametrize(
    "case,code",
    [("missing", 404), ("foreign", 404), ("pending", 409), ("no_result", 409), ("legacy", 409)],
)
async def test_gate(analysis, row, case, code):
    owner = analysis.user_id
    if case == "foreign":
        owner = uuid4()
    if case == "pending":
        analysis.status = "pending"
    if case == "legacy":
        row.coaching_data = None
    db = db_for(None if case == "missing" else analysis, None if case == "no_result" else row)
    with pytest.raises(HTTPException) as exc:
        await analyses.regenerate_coaching(analysis.id, CoachingRegenerateRequest(), owner, db)
    assert exc.value.status_code == code
    db.commit.assert_not_awaited()


async def test_cache(analysis, row, monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(analyses, "CoachingLLMService", factory)
    db = db_for(analysis, row)
    r = await analyses.regenerate_coaching(
        analysis.id, CoachingRegenerateRequest(), analysis.user_id, db
    )
    assert r.summary == "기존"
    factory.assert_not_called()
    db.commit.assert_not_awaited()


@pytest.mark.parametrize("lang,force", [("ko", True), ("en", False)])
async def test_regenerate(analysis, row, lang, force, monkeypatch):
    factory = MagicMock()
    service = factory.return_value
    service.config.coaching_llm_input_mode = "multimodal"
    service.generate.return_value = CoachingReportResponse(
        status="available", language=lang, summary="new"
    )
    monkeypatch.setattr(analyses, "CoachingLLMService", factory)
    download = MagicMock(return_value=[b"jpeg"])
    monkeypatch.setattr(analyses, "download_keyframes", download)
    db = db_for(analysis, row)
    request = CoachingRegenerateRequest(language=lang, force=force)
    r = await analyses.regenerate_coaching(analysis.id, request, analysis.user_id, db)
    service.generate.assert_called_once_with({"phase_source": "proxy"}, lang, [b"jpeg"])
    assert set(r.available_languages) == {"ko", lang}
    assert row.coaching_data["by_language"][lang]["summary"] == "new"
    db.refresh.assert_awaited_once()
    db.commit.assert_awaited()
    service.generate.return_value = unavailable(lang, "llm_timeout")
    r = await analyses.regenerate_coaching(
        analysis.id,
        CoachingRegenerateRequest(language=lang, force=True),
        analysis.user_id,
        db_for(analysis, row),
    )
    assert r.reason == "llm_timeout" and row.coaching_data["by_language"][lang]["summary"] == "new"


@pytest.mark.parametrize("missing", [True, False])
async def test_legacy_report(analysis, row, monkeypatch, missing):
    monkeypatch.setattr(analyses, "build_user_trends", AsyncMock(side_effect=RuntimeError))
    for field in ("pose3d_data", "keyframes_data", "coaching_data"):
        if missing:
            delattr(row, field)
        else:
            setattr(row, field, None)
    report = await analyses.get_analysis_report(
        analysis.id, lang="en", current_user_id=analysis.user_id, db=db_for(analysis, row, None)
    )
    assert report.pose3d is report.keyframes is report.coaching is None
