"""Compare independent foot-plant annotations or evaluate detector results offline.

Run these commands from the repository root.

    python -m scripts.foot_plant_labels reader-a.jsonl reader-b.jsonl
    python -m scripts.foot_plant_labels combined.jsonl > foot-plant-report.json
    python -m scripts.foot_plant_labels --evaluate adjudicated.jsonl baseline.jsonl revised.jsonl

Each line is a JSON object with six required fields, as in this example.

    {"clip_id":"clip-1","swing_id":"swing-1","annotator_id":"reader-a","status":"observed","frame":0,"fps":60}

Use non-blank string IDs, a zero-based integer frame for observed, and null
for unclear or absent. All readers of a swing must agree on fps. Use a
positive finite fixed FPS when known and null when unknown.
The JSON report on stdout lists swings with fewer than two readers or any
difference in status or observed frame under review. The observed_pairs list
includes every pair of observed annotations for each swing, including exact
matches. Differences are absolute. Milliseconds are computed as
1000 * frame_difference / fps for numeric FPS and are null for unknown FPS.

Evaluation takes one human-adjudicated label per swing and one result per
adjudicated swing in each detector file. Each detector row has clip_id,
swing_id, and frame (a zero-based integer or null for no detection).
Evaluation uses adjudicated observed swings for detection rates and scores
frame errors as detector frame minus label frame on observed detections only.
It counts returns for unclear and absent separately and reports how many
results had no adjudicated label.

A valid report exits with status 0 even if it contains review items.
Invalid input exits with status 2 and a diagnostic on stderr.
"""

import argparse
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import NoReturn


@dataclass(frozen=True)
class Label:
    annotator_id: str
    status: str
    frame: int | None
    fps: int | float | None


SwingKey = tuple[str, str]
SwingLabels = dict[SwingKey, dict[str, Label]]


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"invalid JSON constant {value}")


def _jsonl_records(path: Path) -> Iterator[tuple[int, dict[str, object]]]:
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line.decode("utf-8"), parse_constant=_reject_json_constant)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield line_number, record


def _parse_id(record: dict[str, object], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-blank string")
    return value


def _parse_swing_key(record: dict[str, object]) -> SwingKey:
    return _parse_id(record, "clip_id"), _parse_id(record, "swing_id")


def _parse_label(record: dict[str, object]) -> tuple[SwingKey, Label]:
    swing = _parse_swing_key(record)
    annotator_id = _parse_id(record, "annotator_id")

    status = record.get("status")
    if not isinstance(status, str) or status not in ("observed", "unclear", "absent"):
        raise ValueError("status must be observed, unclear, or absent")

    if "frame" not in record:
        raise ValueError("frame is required")
    frame = record["frame"]
    if status == "observed":
        if type(frame) is not int or frame < 0:
            raise ValueError("observed frame must be a zero-based integer")
    elif frame is not None:
        raise ValueError("frame must be null for unclear or absent status")

    if "fps" not in record:
        raise ValueError("fps is required")
    fps = record["fps"]
    if fps is not None and (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or fps <= 0
        or (isinstance(fps, float) and not math.isfinite(fps))
    ):
        raise ValueError("fps must be a positive finite number or null")

    return swing, Label(annotator_id, status, frame, fps)


def load_labels(paths: Sequence[Path]) -> SwingLabels:
    """Read and validate annotations across input files."""
    swings: SwingLabels = {}
    for path in paths:
        for line_number, record in _jsonl_records(path):
            try:
                swing, label = _parse_label(record)
                readers = swings.setdefault(swing, {})
                if label.annotator_id in readers:
                    raise ValueError(
                        f"duplicate annotator_id {label.annotator_id!r} for swing {swing!r}"
                    )
                first = next(iter(readers.values()), None)
                if first is not None and label.fps != first.fps:
                    raise ValueError(
                        f"fps mismatch for swing {swing!r} ({label.fps} vs {first.fps})"
                    )
                readers[label.annotator_id] = label
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return swings


def build_report(swings: SwingLabels) -> dict[str, list[dict[str, object]]]:
    """Summarize review items and observed-pair differences in stable order."""
    review: list[dict[str, object]] = []
    observed_pairs: list[dict[str, object]] = []
    for (clip_id, swing_id), readers in sorted(swings.items()):
        labels = [readers[annotator_id] for annotator_id in sorted(readers)]
        fps = labels[0].fps
        fps_ratio = fps.as_integer_ratio() if fps is not None else None
        swing = {"clip_id": clip_id, "swing_id": swing_id, "fps": fps}
        reason = None
        if len(labels) < 2:
            reason = "insufficient_annotators"
        elif len({(label.status, label.frame) for label in labels}) > 1:
            reason = "disagreement"
        if reason is not None:
            review.append(
                {
                    **swing,
                    "reason": reason,
                    "labels": [
                        {
                            "annotator_id": label.annotator_id,
                            "status": label.status,
                            "frame": label.frame,
                        }
                        for label in labels
                    ],
                }
            )

        observed = [
            (label.annotator_id, label.frame) for label in labels if label.frame is not None
        ]
        for (left_id, left_frame), (right_id, right_frame) in combinations(observed, 2):
            frame_difference = abs(left_frame - right_frame)
            ms_difference = None
            if fps_ratio is not None:
                fps_numerator, fps_denominator = fps_ratio
                try:
                    ms_difference = (1000 * frame_difference * fps_denominator) / fps_numerator
                except OverflowError:
                    raise ValueError(
                        f"millisecond difference out of range for swing {(clip_id, swing_id)!r}"
                    ) from None
            observed_pairs.append(
                {
                    **swing,
                    "annotator_ids": [left_id, right_id],
                    "absolute_frame_difference": frame_difference,
                    "absolute_ms_difference": ms_difference,
                }
            )

    return {"review": review, "observed_pairs": observed_pairs}


def _load_adjudicated_labels(path: Path) -> dict[SwingKey, Label]:
    labels = {}
    for swing, readers in load_labels([path]).items():
        if len(readers) != 1:
            raise ValueError(f"{path}: expected one adjudicated label for swing {swing!r}")
        labels[swing] = next(iter(readers.values()))
    return labels


def _load_detections(path: Path) -> dict[SwingKey, int | None]:
    detections: dict[SwingKey, int | None] = {}
    for line_number, record in _jsonl_records(path):
        try:
            swing = _parse_swing_key(record)
            if swing in detections:
                raise ValueError(f"duplicate detector result for swing {swing!r}")
            if "frame" not in record:
                raise ValueError("frame is required (use null for no detection)")
            frame = record["frame"]
            if frame is not None and (type(frame) is not int or frame < 0):
                raise ValueError("frame must be a zero-based integer or null")
            detections[swing] = frame
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    return detections


def _evaluate_detector(path: Path, labels: dict[SwingKey, Label]) -> dict[str, object]:
    detections = _load_detections(path)
    missing = labels.keys() - detections.keys()
    if missing:
        raise ValueError(
            f"{path}: missing detector result for {len(missing)} adjudicated swing(s)"
            f" (first {min(missing)!r}). Use null for no detection."
        )

    counts = {status: {"labels": 0, "returned": 0} for status in ("observed", "unclear", "absent")}
    signed_errors: list[int] = []
    results = []
    for (clip_id, swing_id), label in sorted(labels.items()):
        frame = detections[clip_id, swing_id]
        counts[label.status]["labels"] += 1
        if frame is not None:
            counts[label.status]["returned"] += 1
        signed_error = None
        if label.frame is not None and frame is not None:
            signed_error = frame - label.frame
            signed_errors.append(signed_error)
        results.append(
            {
                "clip_id": clip_id,
                "swing_id": swing_id,
                "label_status": label.status,
                "label_frame": label.frame,
                "detected_frame": frame,
                "signed_frame_error": signed_error,
                "absolute_frame_error": abs(signed_error) if signed_error is not None else None,
            }
        )

    observed = counts["observed"]
    return {
        "counts_by_status": counts,
        "observed_detection_rate": observed["returned"] / observed["labels"]
        if observed["labels"]
        else None,
        "mean_signed_frame_error": mean(signed_errors) if signed_errors else None,
        "mean_absolute_frame_error": mean(map(abs, signed_errors)) if signed_errors else None,
        "ignored_unadjudicated_results": len(detections.keys() - labels.keys()),
        "results": results,
    }


def evaluate_detectors(
    adjudicated_path: Path, baseline_path: Path, revised_path: Path
) -> dict[str, dict[str, object]]:
    """Compare detector outputs using the same human-adjudicated swings."""
    labels = _load_adjudicated_labels(adjudicated_path)
    return {
        "baseline": _evaluate_detector(baseline_path, labels),
        "revised": _evaluate_detector(revised_path, labels),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jsonl", nargs="*", type=Path, help="independent annotation JSONL files")
    parser.add_argument(
        "--evaluate",
        nargs=3,
        type=Path,
        metavar=("ADJUDICATED", "BASELINE", "REVISED"),
        help="evaluate two detector JSONL files against human-adjudicated labels",
    )
    args = parser.parse_args(argv)
    if args.evaluate and args.jsonl:
        parser.error("use either annotation files or --evaluate")
    if not args.evaluate and not args.jsonl:
        parser.error("provide annotation files or --evaluate")

    try:
        if args.evaluate:
            report = evaluate_detectors(*args.evaluate)
        else:
            report = build_report(load_labels(args.jsonl))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
