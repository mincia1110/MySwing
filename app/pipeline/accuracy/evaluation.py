"""Event evaluation that retains failures, absence labels, and original frames.

An annotation is ``observed``, ``absent``, or ``unclear``.  These categories are
not interchangeable.  Timing error is conditional on a returned prediction;
tolerance accuracy always uses *all observable labels*, including abstentions.
Missing prediction records are explicitly counted as abstentions.  True time
errors require verified timestamps on both annotation and prediction.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

EVALUATION_VERSION = "myswing.event_evaluation.v1"
DEFAULT_TOLERANCES = (1, 2, 3, 5)


def _key(row: Mapping[str, Any]) -> tuple[str, str]:
    clip_id, event = row.get("clip_id"), row.get("event")
    if not isinstance(clip_id, str) or not clip_id or not isinstance(event, str) or not event:
        raise ValueError("Each annotation/prediction needs nonempty clip_id and event strings")
    return clip_id, event


def _integer(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer original source-frame index")
    return int(value)


def _finite(value: Any, field: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{field} must be finite numeric data")
    return float(value)


def _frame(row: Mapping[str, Any]) -> int | None:
    # frame_index is deliberately excluded: in production it is an analysis
    # frame and cannot be evaluated without the explicit original-frame map.
    value = row.get("source_frame", row.get("frame"))
    return None if value is None else _integer(value, "source_frame")


def _annotation_interval(row: Mapping[str, Any]) -> tuple[int, int] | None:
    if row["status"] != "observed":
        if _frame(row) is not None or row.get("interval_source_frames") is not None:
            raise ValueError("Absent/unclear labels must not contain a ground-truth event frame")
        return None
    interval = row.get("interval_source_frames")
    if interval is not None:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError("interval_source_frames must contain [start,end]")
        lo, hi = (_integer(v, "interval_source_frames") for v in interval)
        if lo > hi:
            raise ValueError("Ground-truth interval must be ordered")
        point = _frame(row)
        if point is not None and not lo <= point <= hi:
            raise ValueError("Annotation point lies outside its uncertainty interval")
        return lo, hi
    point = _frame(row)
    if point is None:
        raise ValueError("Observed annotations require a source frame or an explicit interval")
    return point, point


def flatten_predictions(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Accept event rows or per-clip engine dictionaries; do not invent clip ids."""
    flattened = []
    for row in rows:
        if "events" in row:
            if not isinstance(row["events"], Mapping):
                raise ValueError("events must be an event-name mapping")
            for name, event in row["events"].items():
                flattened.append({**event, "clip_id": row.get("clip_id"), "event": name})
        else:
            flattened.append(dict(row))
    return flattened


def _index_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    indexed = {}
    for row in flatten_predictions(rows):
        key = _key(row)
        if key in indexed:
            raise ValueError(f"Duplicate prediction for {key}")
        if row.get("status") not in {"estimated", "unavailable"}:
            raise ValueError(f"Invalid prediction status for {key}")
        frame = _frame(row)
        if row["status"] == "estimated" and frame is None:
            raise ValueError(f"Estimated prediction lacks an original source frame for {key}")
        if row["status"] == "unavailable" and frame is not None:
            raise ValueError(f"Unavailable prediction contains an event frame for {key}")
        if row.get("score") is not None:
            score = _finite(row["score"], "score")
            if not 0 <= score <= 1:
                raise ValueError("Score thresholds require a score in [0,1]")
        if row.get("timestamp_seconds") is not None:
            if _finite(row["timestamp_seconds"], "timestamp_seconds") < 0:
                raise ValueError("Timestamp must be nonnegative")
        indexed[key] = {**row, "source_frame": frame}
    return indexed


def _records(
    annotations: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    indexed = _index_predictions(predictions)
    used = set()
    records = []
    for annotation in annotations:
        key = _key(annotation)
        if key in used:
            raise ValueError(f"Duplicate annotation for {key}")
        used.add(key)
        if annotation.get("status") not in {"observed", "absent", "unclear"}:
            raise ValueError(f"Invalid annotation status for {key}")
        interval = _annotation_interval(annotation)
        prediction = indexed.get(key)
        returned = prediction is not None and prediction["status"] == "estimated"
        error = None
        if interval is not None and returned:
            frame = prediction["source_frame"]
            lo, hi = interval
            # Inside an annotated uncertainty interval there is no justified
            # signed error relative to an arbitrary midpoint.
            error = frame - lo if frame < lo else frame - hi if frame > hi else 0
        time_error = None
        annotation_time = annotation.get("timestamp_seconds")
        if annotation_time is not None:
            if _finite(annotation_time, "annotation timestamp") < 0:
                raise ValueError("Annotation timestamp must be nonnegative")
        if (
            interval is not None
            and interval[0] == interval[1]
            and returned
            and annotation.get("timestamp_verified") is True
            and prediction.get("timestamp_verified") is True
            and annotation_time is not None
            and prediction.get("timestamp_seconds") is not None
        ):
            time_error = float(prediction["timestamp_seconds"]) - float(annotation_time)
        strata = dict(annotation.get("strata", {}))
        for name in ("view", "handedness", "occlusion", "resolution", "camera"):
            if annotation.get(name) is not None:
                strata.setdefault(name, annotation[name])
        records.append(
            {
                "clip_id": key[0],
                "event": key[1],
                "annotation_status": annotation["status"],
                "annotation_interval_source_frames": list(interval) if interval else None,
                "prediction_status": prediction["status"] if prediction else "unavailable",
                "prediction_missing": prediction is None,
                "returned": returned,
                "source_frame": prediction["source_frame"] if prediction else None,
                "score": prediction.get("score") if prediction else None,
                "score_kind": prediction.get("score_kind") if prediction else None,
                "reason": prediction.get("reason") if prediction else "missing_prediction_record",
                "signed_error_frames": error,
                "signed_error_seconds": time_error,
                "strata": strata,
            }
        )
    return records, sorted(set(indexed) - used)


def _error_statistics(errors: Sequence[float]) -> dict[str, Any]:
    if not errors:
        return {
            "n": 0,
            "signed_bias": None,
            "mae": None,
            "median_absolute_error": None,
            "p90_absolute_error": None,
        }
    values = np.asarray(errors, dtype=float)
    absolute = np.abs(values)
    return {
        "n": len(values),
        "signed_bias": float(values.mean()),
        "mae": float(absolute.mean()),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.quantile(absolute, 0.9)),
    }


def _rate(count: int, denominator: int) -> float | None:
    return count / denominator if denominator else None


def _summarize(records: Sequence[Mapping[str, Any]], tolerances: Sequence[int]) -> dict[str, Any]:
    observed = [r for r in records if r["annotation_status"] == "observed"]
    absent = [r for r in records if r["annotation_status"] == "absent"]
    unclear = [r for r in records if r["annotation_status"] == "unclear"]
    returned = [r for r in observed if r["returned"]]
    errors = [r["signed_error_frames"] for r in returned]
    counts = {str(t): sum(abs(error) <= t for error in errors) for t in tolerances}
    absent_positive = sum(r["returned"] for r in absent)
    return {
        "labels": len(records),
        "observed_labels": len(observed),
        "absent_labels": len(absent),
        "unclear_labels": len(unclear),
        "returned_observed": len(returned),
        "abstained_observed": len(observed) - len(returned),
        "missing_prediction_records": sum(r["prediction_missing"] for r in records),
        "coverage": _rate(len(returned), len(observed)),
        "abstention_rate": _rate(len(observed) - len(returned), len(observed)),
        "frame_error_on_returned": _error_statistics(errors),
        "within_tolerance_counts": counts,
        "within_tolerance_accuracy_all_observed": {
            str(t): _rate(counts[str(t)], len(observed)) for t in tolerances
        },
        "within_tolerance_accuracy_returned_only": {
            str(t): _rate(counts[str(t)], len(returned)) for t in tolerances
        },
        "false_positives_on_absent": absent_positive,
        "false_positive_rate_on_absent": _rate(absent_positive, len(absent)),
        "predictions_on_unclear": sum(r["returned"] for r in unclear),
        "time_error_seconds_verified_only": _error_statistics(
            [r["signed_error_seconds"] for r in returned if r["signed_error_seconds"] is not None]
        ),
    }


def evaluate_events(
    annotations: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    tolerances: Sequence[int] = DEFAULT_TOLERANCES,
    score_thresholds: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, Any]:
    """Evaluate the entire annotation cohort, with explicit conditional metrics."""
    if any(type(t) is not int or t < 0 for t in tolerances) or len(set(tolerances)) != len(
        tolerances
    ):
        raise ValueError("Tolerance frames must be distinct nonnegative integers")
    thresholds = [_finite(t, "score threshold") for t in score_thresholds]
    if any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError("Score thresholds must be in [0,1]")
    records, extras = _records(annotations, predictions)
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    strata: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_event[record["event"]].append(record)
        for name, value in record["strata"].items():
            strata[str(name)][str(value)].append(record)

    def coverage_curve(group: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        curve = [
            {
                "threshold": None,
                "unscored_predictions_retained": True,
                **_summarize(group, tolerances),
            }
        ]
        for threshold in thresholds:
            retained = []
            for record in group:
                row = dict(record)
                if row["returned"] and (row["score"] is None or row["score"] < threshold):
                    row.update(returned=False, signed_error_frames=None, signed_error_seconds=None)
                retained.append(row)
            curve.append(
                {
                    "threshold": threshold,
                    "unscored_predictions_retained": False,
                    **_summarize(retained, tolerances),
                }
            )
        return curve

    return {
        "schema_version": EVALUATION_VERSION,
        "frame_units": "original_source_frames",
        "tolerance_accuracy_denominator": (
            "all_observed_labels_including_abstentions_and_missing_predictions"
        ),
        "timing_error_denominator": "returned_predictions_on_observed_labels_only",
        "interval_error_definition": (
            "signed distance to nearest annotation interval edge; zero inside"
        ),
        "score_calibration": (
            "not_assumed; coverage curves are descriptive, not confidence calibration"
        ),
        "overall": _summarize(records, tolerances),
        "by_event": {
            name: _summarize(group, tolerances) for name, group in sorted(by_event.items())
        },
        "by_stratum": {
            name: {value: _summarize(group, tolerances) for value, group in sorted(groups.items())}
            for name, groups in sorted(strata.items())
        },
        "coverage_error_curve_by_event": {
            name: coverage_curve(group) for name, group in sorted(by_event.items())
        },
        "predictions_without_annotations": [{"clip_id": c, "event": e} for c, e in extras],
        "records": records,
        "unmeasured": [
            "Ground-truth keypoint localization, anatomical identity switches, and bat endpoints "
            "require separate spatial annotations.",
            "Absent-event false positive rate is unmeasurable when there are no absent labels.",
            "Physical time error is unmeasurable without verified capture timestamps "
            "on both sides.",
            "Event timing metrics do not establish segment accuracy or true 3D biomechanics.",
        ],
    }


def compare_event_predictions(
    annotations: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    tolerances: Sequence[int] = DEFAULT_TOLERANCES,
) -> dict[str, Any]:
    """Compare a fixed full cohort, and separately show paired timing differences."""
    baseline_report = evaluate_events(annotations, baseline, tolerances=tolerances)
    candidate_report = evaluate_events(annotations, candidate, tolerances=tolerances)
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for old, new in zip(baseline_report["records"], candidate_report["records"]):
        groups[old["event"]].append((old, new))
    comparison = {}
    for event, pairs in sorted(groups.items()):
        observed = [(old, new) for old, new in pairs if old["annotation_status"] == "observed"]
        paired = [(old, new) for old, new in observed if old["returned"] and new["returned"]]
        deltas = [
            abs(new["signed_error_frames"]) - abs(old["signed_error_frames"]) for old, new in paired
        ]
        old_stats = baseline_report["by_event"][event]
        new_stats = candidate_report["by_event"][event]
        comparison[event] = {
            "all_observed_labels": len(observed),
            "both_returned": len(paired),
            "baseline_only_returned": sum(
                old["returned"] and not new["returned"] for old, new in observed
            ),
            "candidate_only_returned": sum(
                new["returned"] and not old["returned"] for old, new in observed
            ),
            "neither_returned": sum(
                not old["returned"] and not new["returned"] for old, new in observed
            ),
            "paired_baseline_frame_error": _error_statistics(
                [old["signed_error_frames"] for old, _ in paired]
            ),
            "paired_candidate_frame_error": _error_statistics(
                [new["signed_error_frames"] for _, new in paired]
            ),
            "paired_mean_absolute_error_delta_candidate_minus_baseline": float(np.mean(deltas))
            if deltas
            else None,
            "paired_improved": sum(delta < 0 for delta in deltas),
            "paired_worsened": sum(delta > 0 for delta in deltas),
            "paired_equal": sum(delta == 0 for delta in deltas),
            "all_observed_tolerance_accuracy_delta": {
                str(t): (
                    new_stats["within_tolerance_accuracy_all_observed"][str(t)]
                    - old_stats["within_tolerance_accuracy_all_observed"][str(t)]
                )
                if len(observed)
                else None
                for t in tolerances
            },
        }
    return {
        "schema_version": EVALUATION_VERSION,
        "comparison_cohort": "identical_annotation_keys_including_failed_and_missing_predictions",
        "baseline": baseline_report,
        "candidate": candidate_report,
        "paired_by_event": comparison,
        "claim_limit": (
            "Timing MAE alone is insufficient to claim improvement when coverage changes; "
            "inspect full-cohort tolerance accuracy and missing cases."
        ),
    }


def evaluate_phase_segmentation(
    ground_truth: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    classes: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Framewise accuracy/IoU keyed by original frame; missing frames are errors.

    Rows: {clip_id, source_frame, phase}. An unavailable prediction has phase
    None. This evaluates coarse annotation phases, not six MySwing UI phases.
    """
    if not classes or any(type(value) is not int for value in classes):
        raise ValueError("Segmentation classes must be nonempty integer labels")
    if len(set(classes)) != len(classes):
        raise ValueError("Segmentation classes must be unique")

    def index(
        rows: Sequence[Mapping[str, Any]], *, prediction: bool
    ) -> dict[tuple[str, int], int | None]:
        result = {}
        for row in rows:
            clip = row.get("clip_id")
            if not isinstance(clip, str) or not clip:
                raise ValueError("Segmentation row lacks clip_id")
            key = (clip, _integer(row.get("source_frame"), "segmentation source_frame"))
            if key in result:
                raise ValueError(f"Duplicate segmentation frame {key}")
            phase = row.get("phase")
            if not (prediction and phase is None) and (
                isinstance(phase, (bool, np.bool_))
                or not isinstance(phase, (int, np.integer))
                or phase not in classes
            ):
                raise ValueError(f"Invalid coarse phase {phase!r}")
            result[key] = phase
        return result

    truth = index(ground_truth, prediction=False)
    estimate = index(predictions, prediction=True)
    confusion = np.zeros((len(classes), len(classes) + 1), dtype=int)
    class_index = {value: i for i, value in enumerate(classes)}
    for key, phase in truth.items():
        predicted = estimate.get(key)
        confusion[
            class_index[phase], class_index[predicted] if predicted is not None else len(classes)
        ] += 1
    iou = {}
    for i, phase in enumerate(classes):
        intersection = int(confusion[i, i])
        union = int(confusion[i].sum() + confusion[:, i].sum() - intersection)
        iou[str(phase)] = _rate(intersection, union)
    available_ious = [value for value in iou.values() if value is not None]
    return {
        "labeled_frames": len(truth),
        "missing_or_abstained_frames": int(confusion[:, -1].sum()),
        "frame_accuracy_all_labeled": _rate(int(np.trace(confusion[:, :-1])), len(truth)),
        "per_class_iou": iou,
        "mean_iou_present_classes": float(np.mean(available_ious)) if available_ious else None,
        "confusion_rows_truth_columns_prediction_plus_missing": confusion.tolist(),
        "extra_unlabeled_prediction_frames": len(set(estimate) - set(truth)),
        "segmentation_semantics": (
            "three coarse annotation phases; missing labels cannot supervise other events"
        ),
    }
