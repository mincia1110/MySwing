"""Only the public evidence contract may leave the authenticated report API."""

import copy
import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.api.analyses import get_analysis_report
from app.schemas.accuracy import AccuracyAnalysisResponse, public_accuracy_analysis


def research_result():
    return {
        "status": "completed", "engine": {"version": "0.1.0"},
        "pose": {"raw_xy": [[123.0, 456.0]]},
        "diagnostics": {"path": "/private/internal/cache"},
        "reason": "/private/internal/exception",
        "events": {
            "peak_hand_speed": {
                "status": "estimated", "source_frame": 0, "score": 0.8,
                "timestamp_seconds": 0.0, "timestamp_verified": True,
                "temporal_support": {"source_frame_start": 0, "source_frame_end": 2},
                "reason": "sensitive-free-form", "evidence": ["private-training-clip"],
            },
            "contact": {"status": "unavailable"},
            "private-event-id": {"status": "estimated", "source_frame": 9},
        },
        "analysis_scope": {
            "status": "full_clip_single_candidate", "isolation_applied": False,
            "learned_eligible": True, "analysis_frame_start": 0, "analysis_frame_end": 5,
            "source_frame_start": 0, "source_frame_end": 10, "candidate_count": 1,
            "raw_candidates": [{"private": "payload"}], "reason": "/private/internal/scope",
        },
        "learned_phase_analysis": {
            "status": "completed", "model_sha256": "a" * 64,
            "model_metadata": {
                "model_version": "myswing.temporal_phase.v1",
                "feature_version": "body_relative_context.v3",
                "decoder_version": "ordered_coarse_phase.v2_gap_aware_support",
                "provenance": {
                    "training_clip_ids": ["private-training-clip"],
                    "media_sha256": "b" * 64, "path": "/private/internal/model.npz",
                },
            },
            "events": {"contact_boundary": {
                "status": "estimated", "source_frame": 4, "score": 0.5,
                "timestamp_seconds": 2.0, "timestamp_verified": False,
                "temporal_support": {"source_frame_start": 3, "source_frame_end": 5},
            }},
            "phase_probabilities": [[0.1, 0.2, 0.7]],
        },
    }


def assert_no_research_details(value):
    serialized = json.dumps(value, allow_nan=False)
    for private in (
        "private", "provenance", "training_clip_ids", "raw_xy", "phase_probabilities",
        "sensitive-free-form", "raw_candidates", "b" * 64,
    ):
        assert private not in serialized


def test_projection_retains_units_support_and_model_identity_without_research_payload():
    original = research_result()
    before = copy.deepcopy(original)
    projected = public_accuracy_analysis(original)
    assert projected["frame_unit"] == "source_frame_zero_based"
    assert projected["timestamp_unit"] == "verified_capture_seconds_only"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    assert projected["events"]["peak_hand_speed"]["timestamp_seconds"] == 0
    learned = projected["learned_phase_analysis"]
    assert learned["model"]["sha256"] == "a" * 64
    assert learned["model"]["model_version"] == "myswing.temporal_phase.v1"
    assert "timestamp_seconds" not in learned["events"]["contact_boundary"]
    assert learned["events"]["contact_boundary"]["temporal_support"]["source_frame_start"] == 3
    assert projected["analysis_scope"]["source_frame_end"] == 10
    assert_no_research_details(projected)
    assert original == before
    assert public_accuracy_analysis(projected) == projected


def test_projection_handles_old_failure_payloads_and_malformed_optional_fields():
    projected = public_accuracy_analysis({
        "status": "unavailable", "reason": "File not found: /private/internal/model.npz",
        "reason_code": "private-error-code",
    })
    assert projected["reason_code"] == "analysis_unavailable"
    assert_no_research_details(projected)
    raw = research_result()
    raw["analysis_scope"]["status"] = ["malformed"]
    raw["events"]["peak_hand_speed"]["score"] = float("inf")
    raw["events"]["peak_hand_speed"]["timestamp_seconds"] = float("nan")
    raw["learned_phase_analysis"] = {
        "status": "unavailable", "reason": "/private/model.npz",
        "reason_code": "private-error-code", "events": raw["learned_phase_analysis"]["events"],
    }
    projected = public_accuracy_analysis(raw)
    assert projected["analysis_scope"] == {
        "status": "full_clip_unconfirmed",
        "isolation_applied": False,
        "learned_eligible": False,
        "reason_code": "single_swing_scope_unconfirmed",
    }
    assert "score" not in projected["events"]["peak_hand_speed"]
    assert projected["learned_phase_analysis"]["events"] == {}
    assert_no_research_details(projected)


def _scalar(value):
    query = MagicMock()
    query.scalar_one_or_none.return_value = value
    return query


def _legacy_research_result():
    value = research_result()
    del value["analysis_scope"]
    return value


def _single_candidate_window():
    return {
        "isolation_applied": False,
        "multiple_swing_detected": False,
        "candidate_count": 1,
        "start_frame": 0,
        "end_frame": 5,
        "selected_impact_frame": 3,
        "candidates": [{"start_frame": 1, "end_frame": 4, "peak_frame": 3}],
    }


def _assert_scope_round_trip(projected, window):
    serialized = AccuracyAnalysisResponse.model_validate(projected).model_dump(mode="json")
    assert public_accuracy_analysis(serialized) == projected
    assert public_accuracy_analysis(serialized, swing_window=window) == projected


async def _report_accuracy_payload(phases_data):
    """Exercise the real report response, including its nullable model defaults."""
    analysis_id, user_id = uuid.uuid4(), uuid.uuid4()
    analysis = MagicMock(
        id=analysis_id, user_id=user_id, video_id=uuid.uuid4(), status="completed",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    stored = MagicMock(
        biomechanics_data={}, evaluations_data=[], improvements_data=[],
        drill_recommendations=[], overlay_video_key=None,
        swing_phases_data=phases_data,
    )
    db = AsyncMock()
    db.execute.side_effect = [_scalar(analysis), _scalar(stored), _scalar(None)]
    with patch("app.api.analyses.build_user_trends", new_callable=AsyncMock) as trends:
        trends.side_effect = RuntimeError("trends not available in this test")
        report = await get_analysis_report(
            analysis_id=analysis_id, current_user_id=user_id, locale="en", db=db,
        )
    return report.model_dump(mode="json")["accuracy_analysis"]


@pytest.mark.asyncio
async def test_report_endpoint_filters_previously_persisted_research_results():
    analysis_id, user_id = uuid.uuid4(), uuid.uuid4()
    analysis = MagicMock(
        id=analysis_id, user_id=user_id, video_id=uuid.uuid4(), status="completed",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    stored = MagicMock(
        biomechanics_data={}, evaluations_data=[], improvements_data=[],
        drill_recommendations=[], overlay_video_key=None,
        swing_phases_data={"accuracy_analysis": research_result()},
    )
    db = AsyncMock()
    db.execute.side_effect = [_scalar(analysis), _scalar(stored), _scalar(None)]
    with patch("app.api.analyses.build_user_trends", new_callable=AsyncMock) as trends:
        trends.side_effect = RuntimeError("trends not available in this test")
        report = await get_analysis_report(
            analysis_id=analysis_id, current_user_id=user_id, locale="en", db=db,
        )
    payload = report.model_dump(mode="json")["accuracy_analysis"]
    assert payload["status"] == "completed"
    assert payload["events"]["peak_hand_speed"]["source_frame"] == 0
    assert_no_research_details(payload)


def test_projection_withholds_unscoped_legacy_rows_and_conflicting_learned_results():
    legacy_r1 = {
        "status": "completed",
        "events": {"peak_hand_speed": {"status": "estimated", "source_frame": 95}},
        "learned_phase_analysis": {
            "status": "completed",
            "events": {"contact_boundary": {"status": "estimated", "source_frame": 99}},
        },
    }
    isolated_window = {"isolation_applied": True, "start_frame": 0, "end_frame": 44}
    withheld = public_accuracy_analysis(legacy_r1, swing_window=isolated_window)
    assert withheld["status"] == "unavailable"
    assert withheld["reason_code"] == "single_swing_scope_unconfirmed"
    assert withheld["events"] == {}
    assert "learned_phase_analysis" not in withheld

    conflicting_isolated = research_result()
    conflicting_isolated["analysis_scope"].update(
        status="isolated_single_candidate", isolation_applied=True, learned_eligible=True,
        analysis_frame_start=0, analysis_frame_end=44,
    )
    projected = public_accuracy_analysis(conflicting_isolated, swing_window=isolated_window)
    assert projected["status"] == "completed"
    assert projected["analysis_scope"]["learned_eligible"] is False
    assert projected["learned_phase_analysis"]["status"] == "unavailable"
    assert projected["learned_phase_analysis"]["reason_code"] == "complete_swing_scope_unconfirmed"
    assert projected["learned_phase_analysis"]["events"] == {}

    mismatched_window = {"isolation_applied": True, "start_frame": 10, "end_frame": 44}
    mismatched = public_accuracy_analysis(conflicting_isolated, swing_window=mismatched_window)
    assert mismatched["status"] == "unavailable"
    assert mismatched["events"] == {}


@pytest.mark.asyncio
async def test_report_endpoint_withholds_legacy_r1_accuracy_on_isolated_swing():
    analysis_id, user_id = uuid.uuid4(), uuid.uuid4()
    analysis = MagicMock(
        id=analysis_id, user_id=user_id, video_id=uuid.uuid4(), status="completed",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    stored = MagicMock(
        biomechanics_data={}, evaluations_data=[], improvements_data=[],
        drill_recommendations=[], overlay_video_key=None,
        swing_phases_data={
            "swing_window": {"isolation_applied": True, "start_frame": 0, "end_frame": 44},
            "accuracy_analysis": {
                "status": "completed",
                "events": {"peak_hand_speed": {"status": "estimated", "source_frame": 95}},
                "learned_phase_analysis": {
                    "status": "completed",
                    "events": {"contact_boundary": {"status": "estimated", "source_frame": 99}},
                },
            },
        },
    )
    db = AsyncMock()
    db.execute.side_effect = [_scalar(analysis), _scalar(stored), _scalar(None)]
    with patch("app.api.analyses.build_user_trends", new_callable=AsyncMock) as trends:
        trends.side_effect = RuntimeError("trends not available in this test")
        report = await get_analysis_report(
            analysis_id=analysis_id, current_user_id=user_id, locale="en", db=db,
        )
    payload = report.model_dump(mode="json")["accuracy_analysis"]
    assert payload["status"] == "unavailable"
    assert payload["reason_code"] == "single_swing_scope_unconfirmed"
    assert payload["events"] == {}
    assert payload["learned_phase_analysis"] is None


@pytest.mark.parametrize("window", [None, {}, {
    "isolation_applied": False,
    "multiple_swing_detected": False,
    "candidate_count": 1,
}], ids=["null-window", "missing-evidence", "count-without-candidate"])
def test_legacy_unknown_scope_withholds_only_learned_events(window):
    projected = public_accuracy_analysis(_legacy_research_result(), swing_window=window)
    assert projected["status"] == "completed"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    learned = projected["learned_phase_analysis"]
    assert learned["status"] == "unavailable"
    assert learned["reason_code"] == "single_swing_scope_unconfirmed"
    assert learned["events"] == {}
    assert learned["model"]["sha256"] == "a" * 64
    assert public_accuracy_analysis(projected) == projected


@pytest.mark.parametrize("patch_window", [
    {"isolation_applied": 0},
    {"multiple_swing_detected": 0},
    {"multiple_swing_detected": True},
    {"candidate_count": True},
    {"candidate_count": 1.0},
    {"candidates": []},
    {"candidates": [
        {"start_frame": 1, "end_frame": 2, "peak_frame": 1},
        {"start_frame": 3, "end_frame": 4, "peak_frame": 3},
    ]},
    {"candidates": [{"start_frame": 1.0, "end_frame": 4, "peak_frame": 3}]},
    {"candidates": [{"start_frame": -1, "end_frame": 4, "peak_frame": 3}]},
    {"candidates": [{"start_frame": 4, "end_frame": 1, "peak_frame": 3}]},
    {"candidates": [{"start_frame": 1, "end_frame": 4, "peak_frame": 5}]},
    {"selected_impact_frame": True},
    {"selected_impact_frame": 5},
    {"start_frame": 0.0},
    {"start_frame": -1},
    {"start_frame": 5, "end_frame": 0},
    {"start_frame": 2},
], ids=[
    "nonboolean-isolation", "nonboolean-multiplicity", "explicit-multiplicity",
    "boolean-count", "float-count", "empty-candidates", "count-list-disagreement",
    "float-candidate-bound", "negative-candidate-bound", "reversed-candidate",
    "peak-outside-candidate", "boolean-anchor", "anchor-outside-candidate",
    "float-window-bound", "negative-window-bound", "reversed-window",
    "window-does-not-enclose-candidate",
])
def test_legacy_candidate_evidence_must_be_complete_and_consistent(patch_window):
    window = _single_candidate_window()
    window.update(patch_window)
    projected = public_accuracy_analysis(_legacy_research_result(), swing_window=window)
    assert projected["status"] == "completed"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    learned = projected["learned_phase_analysis"]
    assert learned["status"] == "unavailable"
    assert learned["reason_code"] == "single_swing_scope_unconfirmed"
    assert learned["events"] == {}


@pytest.mark.parametrize("null_scope", [False, True], ids=["missing-scope", "null-scope"])
def test_legacy_positive_scope_survives_projection_without_inventing_source_bounds(null_scope):
    original = _legacy_research_result()
    if null_scope:
        original["analysis_scope"] = None
    before = copy.deepcopy(original)
    projected = public_accuracy_analysis(original, swing_window=_single_candidate_window())
    assert projected["status"] == "completed"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    learned = projected["learned_phase_analysis"]
    assert learned["status"] == "completed"
    assert learned["events"]["contact_boundary"]["source_frame"] == 4
    assert learned["model"]["sha256"] == "a" * 64
    scope = projected["analysis_scope"]
    assert scope["status"] == "full_clip_single_candidate"
    assert scope["learned_eligible"] is True
    assert scope["isolation_applied"] is False
    assert scope["candidate_count"] == 1
    # Legacy window numbers are analysis-frame indices, not a source frame map
    # or full-clip bounds; neither kind of bounds can be reconstructed here.
    for field in (
        "analysis_frame_start", "analysis_frame_end", "source_frame_start", "source_frame_end",
    ):
        assert scope.get(field) is None
    assert_no_research_details(projected)
    assert original == before
    assert public_accuracy_analysis(projected) == projected
    serialized = AccuracyAnalysisResponse.model_validate(projected).model_dump(mode="json")
    assert serialized["analysis_scope"]["source_frame_start"] is None
    assert public_accuracy_analysis(serialized) == projected


@pytest.mark.parametrize(("timeline", "eligible"), [
    ({"source_frame_indices": [4, 6, 9, 13, 18, 24]}, True),
    ({"source_frame_indices": (4, 6, 9, 13, 18, 24)}, True),
    ({"source_frame_indices": [4, 6, 9, 13, 18]}, False),
    ({"source_frame_indices": [4, 6, 9, 13, 18, True]}, False),
    ({"source_frame_indices": [4, 6, 9, 13, 18, 24.0]}, False),
    ({"source_frame_indices": [4, 6, 9, 13, 18, -1]}, False),
    ({"source_frame_indices": {}}, False),
    ({"source_frame_indices": []}, False),
    ({}, False),
    (None, False),
    ([], False),
])
def test_legacy_recovery_uses_the_analysis_frame_count_from_a_valid_timeline(timeline, eligible):
    window = _single_candidate_window()
    raw = dict(_legacy_research_result(), timeline=timeline)
    projected = public_accuracy_analysis(raw, swing_window=window)
    assert projected["status"] == "completed"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    learned = projected["learned_phase_analysis"]
    scope = projected["analysis_scope"]
    assert scope["learned_eligible"] is eligible
    if eligible:
        assert scope["status"] == "full_clip_single_candidate"
        assert scope.get("source_frame_start") is None
        assert learned["status"] == "completed"
        assert learned["events"]["contact_boundary"]["source_frame"] == 4
    else:
        assert scope["status"] == "full_clip_unconfirmed"
        assert scope["reason_code"] == learned["reason_code"] == "single_swing_scope_unconfirmed"
        assert learned["status"] == "unavailable"
        assert learned["events"] == {}
    _assert_scope_round_trip(projected, window)


@pytest.mark.parametrize(("scope_patch", "window_patch", "eligible"), [
    ({"status": "full_clip_declared_single_swing", "candidate_count": None}, {}, True),
    ({"candidate_count": None}, {}, True),
    ({"candidate_count": 0}, {}, False),
    ({"candidate_count": 2}, {}, False),
    ({"status": "full_clip_declared_single_swing", "candidate_count": 2}, {}, False),
    ({"status": "full_clip_unconfirmed"}, {}, False),
    ({"isolation_applied": None}, {}, False),
    ({"isolation_applied": 0}, {}, False),
    ({}, {"multiple_swing_detected": True}, False),
    ({}, {"candidate_count": 2}, False),
    ({}, {"candidates": [{}, {}]}, False),
    ({}, {"candidates": ({}, {})}, False),
])
def test_persisted_scope_cannot_override_conflicting_evidence(scope_patch, window_patch, eligible):
    raw = research_result()
    raw["analysis_scope"].update(scope_patch)
    window = dict(_single_candidate_window(), **window_patch)
    projected = public_accuracy_analysis(raw, swing_window=window)
    assert projected["status"] == "completed"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    scope = projected["analysis_scope"]
    learned = projected["learned_phase_analysis"]
    assert scope["status"] == raw["analysis_scope"]["status"]
    assert scope["learned_eligible"] is eligible
    if eligible:
        assert learned["status"] == "completed"
        assert learned["events"]["contact_boundary"]["source_frame"] == 4
    else:
        assert scope["reason_code"] == learned["reason_code"] == "single_swing_scope_unconfirmed"
        assert learned["status"] == "unavailable"
        assert learned["events"] == {}
    _assert_scope_round_trip(projected, window)


@pytest.mark.parametrize(("scope_bounds", "window_bounds", "matches"), [
    ((0, 5), (0, 5), True),
    ((5, 5), (5, 5), True),
    ((4, 5), (0, None), False),
    ((4, 5), (None, 5), False),
    ((4, 5), (4, 6), False),
    ((5, 4), (5, 4), False),
    ((-1, 5), (-1, 5), False),
    ((0, 5), (False, 5), False),
    ((0, 5), (0, 5.0), False),
    ((False, 5), (0, 5), False),
    ((0, 5.0), (0, 5), False),
    ((0, None), (0, 5), False),
])
def test_isolated_scope_requires_matching_integer_bounds(scope_bounds, window_bounds, matches):
    raw = research_result()
    raw["analysis_scope"].update(
        status="isolated_single_candidate", isolation_applied=True,
        analysis_frame_start=scope_bounds[0], analysis_frame_end=scope_bounds[1],
    )
    window = {
        "isolation_applied": True, "start_frame": window_bounds[0], "end_frame": window_bounds[1],
    }
    projected = public_accuracy_analysis(raw, swing_window=window)
    if matches:
        assert projected["status"] == "completed"
        assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
        reason = "complete_swing_scope_unconfirmed"
        assert projected["analysis_scope"]["reason_code"] == reason
        assert projected["learned_phase_analysis"]["reason_code"] == reason
        assert projected["learned_phase_analysis"]["events"] == {}
    else:
        assert projected["status"] == "unavailable"
        assert projected["reason_code"] == "single_swing_scope_unconfirmed"
        assert projected["events"] == {}
        assert "learned_phase_analysis" not in projected
    _assert_scope_round_trip(projected, window)


@pytest.mark.parametrize("scope", [
    {"status": "full_clip_unconfirmed", "isolation_applied": False, "learned_eligible": False},
    {"status": "isolated_single_candidate", "isolation_applied": True, "learned_eligible": True},
    {"status": "invalid-existing-scope", "isolation_applied": False, "learned_eligible": True},
], ids=["existing-abstention", "existing-isolation", "invalid-existing-scope"])
def test_legacy_candidate_recovery_never_overrides_existing_scope_blockers(scope):
    original = _legacy_research_result()
    original["analysis_scope"] = scope
    projected = public_accuracy_analysis(original, swing_window=_single_candidate_window())
    assert projected["status"] == "completed"
    assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
    learned = projected["learned_phase_analysis"]
    assert learned["status"] == "unavailable"
    assert learned["events"] == {}
    assert learned["reason_code"] == (
        "complete_swing_scope_unconfirmed"
        if scope["isolation_applied"] else "single_swing_scope_unconfirmed"
    )


@pytest.mark.parametrize("scope", [[], False, {}, {"status": "unknown"}, {"status": ["malformed"]}])
@pytest.mark.parametrize("isolated", [False, True])
def test_malformed_scope_stays_explicitly_withheld(scope, isolated):
    raw = dict(research_result(), analysis_scope=scope)
    window = dict(_single_candidate_window(), isolation_applied=isolated)
    projected = public_accuracy_analysis(raw, swing_window=window)
    reason = "complete_swing_scope_unconfirmed" if isolated else "single_swing_scope_unconfirmed"
    assert projected["analysis_scope"] == {
        "status": "isolated_window_unconfirmed" if isolated else "full_clip_unconfirmed",
        "isolation_applied": isolated,
        "learned_eligible": False,
        "reason_code": reason,
    }
    if isolated:
        assert projected["status"] == "unavailable"
        assert projected["events"] == {}
    else:
        assert projected["status"] == "completed"
        assert projected["events"]["peak_hand_speed"]["source_frame"] == 0
        assert projected["learned_phase_analysis"]["status"] == "unavailable"
        assert projected["learned_phase_analysis"]["events"] == {}
        assert projected["learned_phase_analysis"]["reason_code"] == reason
    _assert_scope_round_trip(projected, window)


@pytest.mark.asyncio
@pytest.mark.parametrize("window_fields", [{}, {"swing_window": None}], ids=["missing", "null"])
async def test_report_endpoint_withholds_unknown_legacy_scope_after_serialization(window_fields):
    payload = await _report_accuracy_payload({
        **window_fields, "accuracy_analysis": _legacy_research_result(),
    })
    assert payload["status"] == "completed"
    assert payload["events"]["peak_hand_speed"]["source_frame"] == 0
    assert payload["analysis_scope"] is None
    learned = payload["learned_phase_analysis"]
    assert learned["status"] == "unavailable"
    assert learned["reason_code"] == "single_swing_scope_unconfirmed"
    assert learned["events"] == {}
    assert learned["model"]["sha256"] == "a" * 64
    again = public_accuracy_analysis(payload)
    assert again["events"]["peak_hand_speed"]["source_frame"] == 0
    assert again["learned_phase_analysis"]["status"] == "unavailable"
    assert again["learned_phase_analysis"]["reason_code"] == "single_swing_scope_unconfirmed"
    assert again["learned_phase_analysis"]["events"] == {}
    assert_no_research_details(payload)


@pytest.mark.asyncio
async def test_report_endpoint_recovers_supported_legacy_scope_and_model_identity():
    payload = await _report_accuracy_payload({
        "swing_window": _single_candidate_window(),
        "accuracy_analysis": _legacy_research_result(),
    })
    learned = payload["learned_phase_analysis"]
    assert payload["status"] == "completed"
    assert payload["events"]["peak_hand_speed"]["source_frame"] == 0
    assert learned["status"] == "completed"
    assert learned["events"]["contact_boundary"]["source_frame"] == 4
    assert learned["model"]["sha256"] == "a" * 64
    assert learned["model"]["model_version"] == "myswing.temporal_phase.v1"
    assert payload["analysis_scope"]["learned_eligible"] is True
    assert payload["analysis_scope"]["source_frame_start"] is None
    assert payload["analysis_scope"]["source_frame_end"] is None
    again = public_accuracy_analysis(payload)
    assert again["learned_phase_analysis"]["status"] == "completed"
    assert again["learned_phase_analysis"]["events"]["contact_boundary"]["source_frame"] == 4
    assert again["learned_phase_analysis"]["model"]["sha256"] == "a" * 64
    assert_no_research_details(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(("case", "status", "learned_status", "scope_status"), [
    ("ok", "completed", "completed", "full_clip_single_candidate"),
    ("missing", "completed", "unavailable", None),
    ("isolated", "unavailable", None, None),
    ("multi", "completed", "unavailable", None),
    ("far", "completed", "unavailable", "full_clip_unconfirmed"),
    ("partial", "completed", "unavailable", None),
    ("invalid", "completed", "unavailable", "full_clip_unconfirmed"),
    ("conflict", "completed", "unavailable", "full_clip_single_candidate"),
    ("unknown", "completed", "unavailable", "full_clip_unconfirmed"),
    ("badbounds", "unavailable", None, None),
], ids=[
    "ok", "missing", "isolated", "multi", "far", "partial",
    "invalid", "conflict", "unknown", "badbounds",
])
async def test_report_round_trip_covers_r3_cases(case, status, learned_status, scope_status):
    single = _single_candidate_window()
    multi = dict(single, candidate_count=2, multiple_swing_detected=True, candidates=[
        {"start_frame": index, "end_frame": index + 1, "peak_frame": index} for index in (0, 4)
    ])
    far = dict(single, end_frame=12, selected_impact_frame=10, candidates=[
        {"start_frame": 9, "end_frame": 11, "peak_frame": 10},
    ])
    stored_scope = {
        "status": "full_clip_single_candidate", "isolation_applied": False,
        "learned_eligible": True, "candidate_count": 1,
    }
    cases = {
        "ok": (single, None),
        "missing": (None, None),
        "isolated": (dict(single, isolation_applied=True), None),
        "multi": (multi, None),
        "far": (far, None),
        "partial": (dict(single, start_frame=2), None),
        "invalid": (single, {"status": "invalid"}),
        "conflict": (multi, stored_scope),
        "unknown": (None, dict(stored_scope, status="full_clip_unconfirmed", candidate_count=2)),
        "badbounds": (dict(single, isolation_applied=True, end_frame=None), {
            "status": "isolated_single_candidate", "isolation_applied": True,
            "analysis_frame_start": 4, "analysis_frame_end": 5,
        }),
    }
    window, scope = cases[case]
    raw = dict(_legacy_research_result(), analysis_scope=scope)
    raw["timeline"] = {"source_frame_indices": list(range(6))}
    projected = public_accuracy_analysis(raw, swing_window=window)
    payload = await _report_accuracy_payload({"accuracy_analysis": raw, "swing_window": window})
    assert payload == AccuracyAnalysisResponse.model_validate(projected).model_dump(mode="json")
    assert public_accuracy_analysis(payload) == projected
    assert public_accuracy_analysis(payload, swing_window=window) == projected
    assert payload["status"] == status
    if status == "completed":
        assert payload["events"]["peak_hand_speed"]["source_frame"] == 0
    else:
        assert payload["events"] == {}
    if scope_status is None:
        assert payload["analysis_scope"] is None
    else:
        assert payload["analysis_scope"]["status"] == scope_status
        assert payload["analysis_scope"]["learned_eligible"] is (learned_status == "completed")
    learned = payload["learned_phase_analysis"]
    if learned_status is None:
        assert learned is None
    else:
        assert learned["status"] == learned_status
        if learned_status == "completed":
            assert learned["events"]["contact_boundary"]["source_frame"] == 4
        else:
            assert learned["events"] == {}
            assert learned["reason_code"] == "single_swing_scope_unconfirmed"
    assert_no_research_details(payload)
