"""Metric contracts preventing inflated timing/coverage claims."""

import pytest

from app.pipeline.accuracy.evaluation import (
    compare_event_predictions,
    evaluate_events,
    evaluate_phase_segmentation,
)


def annotation(clip, *, status="observed", frame=10, event="contact_boundary", **kw):
    return {
        "clip_id": clip,
        "event": event,
        "status": status,
        **({"source_frame": frame} if status == "observed" else {}),
        **kw,
    }


def prediction(clip, *, frame=10, score=0.8, event="contact_boundary", **kw):
    return {
        "clip_id": clip,
        "event": event,
        "status": "estimated" if frame is not None else "unavailable",
        "source_frame": frame,
        "score": score,
        **kw,
    }


def test_full_cohort_tolerance_denominator_keeps_abstentions_and_missing_rows():
    labels = [annotation(clip) for clip in ("a", "b", "c", "d")]
    predictions = [
        prediction("a", frame=11),
        prediction("b", frame=13),
        prediction("c", frame=None),
    ]
    report = evaluate_events(labels, predictions)
    metrics = report["overall"]
    assert metrics["coverage"] == 0.5
    assert metrics["abstention_rate"] == 0.5
    assert metrics["missing_prediction_records"] == 1
    assert metrics["frame_error_on_returned"]["mae"] == 2
    assert metrics["frame_error_on_returned"]["signed_bias"] == 2
    assert metrics["within_tolerance_accuracy_all_observed"]["1"] == 0.25
    assert metrics["within_tolerance_accuracy_returned_only"]["1"] == 0.5
    assert metrics["within_tolerance_accuracy_all_observed"]["3"] == 0.5


def test_absent_false_positive_is_distinct_from_unclear():
    labels = [annotation("absent", status="absent"), annotation("unclear", status="unclear")]
    report = evaluate_events(labels, [prediction("absent"), prediction("unclear")])["overall"]
    assert report["false_positive_rate_on_absent"] == 1
    assert report["predictions_on_unclear"] == 1
    assert report["observed_labels"] == 0
    assert report["coverage"] is None
    assert report["frame_error_on_returned"]["mae"] is None


def test_interval_labels_do_not_invent_a_precise_midpoint():
    labels = [
        {
            "clip_id": c,
            "event": "foot_plant_candidate",
            "status": "observed",
            "interval_source_frames": [8, 12],
        }
        for c in ("early", "inside", "late")
    ]
    preds = [
        prediction(c, event="foot_plant_candidate", frame=f)
        for c, f in [("early", 6), ("inside", 11), ("late", 15)]
    ]
    records = evaluate_events(labels, preds)["records"]
    assert [r["signed_error_frames"] for r in records] == [-2, 0, 3]


def test_time_error_requires_verified_capture_timestamps_on_both_sides():
    labels = [
        annotation("a", timestamp_seconds=1.0, timestamp_verified=True),
        annotation("b", timestamp_seconds=1.0, timestamp_verified=False),
    ]
    preds = [
        prediction("a", frame=11, timestamp_seconds=1.01, timestamp_verified=True),
        prediction("b", frame=11, timestamp_seconds=1.01, timestamp_verified=True),
    ]
    summary = evaluate_events(labels, preds)["overall"]
    assert summary["frame_error_on_returned"]["n"] == 2
    assert summary["time_error_seconds_verified_only"]["n"] == 1
    assert summary["time_error_seconds_verified_only"]["mae"] == pytest.approx(0.01)


def test_coverage_curve_does_not_make_abstentions_correct():
    labels = [annotation("a"), annotation("b"), annotation("c")]
    report = evaluate_events(
        labels,
        [
            prediction("a", frame=10, score=0.9),
            prediction("b", frame=30, score=0.3),
            prediction("c", frame=10, score=None),
        ],
    )
    curve = report["coverage_error_curve_by_event"]["contact_boundary"]
    baseline = curve[0]
    threshold = next(row for row in curve if row["threshold"] == 0.5)
    assert baseline["coverage"] == 1
    assert threshold["coverage"] == pytest.approx(1 / 3)
    assert threshold["within_tolerance_accuracy_all_observed"]["1"] == pytest.approx(1 / 3)
    assert threshold["frame_error_on_returned"]["mae"] == 0


def test_pairwise_improvement_does_not_hide_lost_coverage():
    labels = [annotation("a"), annotation("b")]
    comparison = compare_event_predictions(
        labels,
        [prediction("a", frame=12), prediction("b", frame=12)],
        [prediction("a", frame=10), prediction("b", frame=None)],
    )
    paired = comparison["paired_by_event"]["contact_boundary"]
    assert paired["both_returned"] == 1
    assert paired["baseline_only_returned"] == 1
    assert paired["paired_mean_absolute_error_delta_candidate_minus_baseline"] == -2
    assert paired["all_observed_tolerance_accuracy_delta"]["2"] == -0.5


def test_strata_and_extra_predictions_are_explicit():
    report = evaluate_events(
        [annotation("a", strata={"view": "left"}), annotation("b", strata={"view": "right"})],
        [prediction("a"), prediction("b", frame=None), prediction("extra")],
    )
    assert report["by_stratum"]["view"]["left"]["coverage"] == 1
    assert report["by_stratum"]["view"]["right"]["coverage"] == 0
    assert report["predictions_without_annotations"] == [
        {"clip_id": "extra", "event": "contact_boundary"}
    ]


def test_does_not_confuse_analysis_frame_with_source_frame():
    with pytest.raises(ValueError, match="original source frame"):
        evaluate_events(
            [annotation("a")],
            [
                {
                    "clip_id": "a",
                    "event": "contact_boundary",
                    "status": "estimated",
                    "frame_index": 10,
                }
            ],
        )


def test_duplicate_and_contradictory_rows_fail_instead_of_being_dropped():
    with pytest.raises(ValueError, match="Duplicate annotation"):
        evaluate_events([annotation("a"), annotation("a")], [prediction("a")])
    with pytest.raises(ValueError, match="Duplicate prediction"):
        evaluate_events([annotation("a")], [prediction("a"), prediction("a")])
    with pytest.raises(ValueError, match="Absent/unclear"):
        evaluate_events([annotation("a", status="absent", source_frame=10)], [])
    with pytest.raises(ValueError, match="Unavailable prediction"):
        evaluate_events([annotation("a")], [prediction("a", status="unavailable")])
    with pytest.raises(ValueError, match="nonnegative integer"):
        evaluate_events([annotation("a")], [prediction("a", frame=1.5)])


def test_per_clip_engine_events_can_be_flattened_without_losing_mapping():
    row = prediction("a")
    row.pop("clip_id")
    row.pop("event")
    report = evaluate_events(
        [annotation("a")], [{"clip_id": "a", "events": {"contact_boundary": row}}]
    )
    assert report["overall"]["coverage"] == 1


def test_segmentation_counts_missing_original_frames_as_errors():
    labels = [{"clip_id": "a", "source_frame": i, "phase": i // 2} for i in range(6)]
    preds = [dict(row) for row in labels[:4]]
    preds[2]["phase"] = 0
    result = evaluate_phase_segmentation(labels, preds)
    assert result["labeled_frames"] == 6
    assert result["missing_or_abstained_frames"] == 2
    assert result["frame_accuracy_all_labeled"] == 0.5
    assert result["per_class_iou"]["2"] == 0
