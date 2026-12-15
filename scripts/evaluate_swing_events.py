"""Evaluate original-frame event annotations with full-cohort denominators.

Input JSONL annotations: {clip_id,event,status: observed|absent|unclear,
source_frame or interval_source_frames, optional strata}. Prediction JSONL
uses estimated|unavailable. JSON training reports containing labels/predictions
are also accepted. ``--baseline`` adds paired and full-cohort comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from app.pipeline.accuracy.evaluation import compare_event_predictions, evaluate_events


def read_rows(path: Path, kind: str) -> list[dict[str, Any]]:
    raw = path.read_text()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(payload, dict):
        keys = ("labels", "annotations") if kind == "labels" else ("predictions",)
        rows = next((payload[key] for key in keys if key in payload), None)
        # A one-row JSON file is valid interchange too.
        if rows is None and "clip_id" in payload:
            rows = [payload]
    else:
        rows = payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain {kind} as JSONL, a list, or a report field")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerances", type=int, nargs="+", default=[1, 2, 3, 5])
    args = parser.parse_args(argv)
    labels, predictions = (
        read_rows(args.labels, "labels"),
        read_rows(args.predictions, "predictions"),
    )
    if args.baseline:
        result = compare_event_predictions(
            labels, read_rows(args.baseline, "predictions"), predictions, tolerances=args.tolerances
        )
    else:
        result = evaluate_events(labels, predictions, tolerances=args.tolerances)
    result["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in (
            ("labels", args.labels),
            ("predictions", args.predictions),
            ("baseline", args.baseline),
        )
        if path is not None
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "metrics": result.get("paired_by_event", result.get("by_event")),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
