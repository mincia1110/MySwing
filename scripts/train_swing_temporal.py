"""Fit/evaluate the CPU temporal head on a fixed pose cache and manifest.

Run ``python -m scripts.train_swing_temporal --help``. Cache extraction belongs
to the video pipeline; this script never substitutes annotation keypoints for
inferred keypoints. Explicit oracle caches are accepted only as oracle studies
and permanently marked in the model's provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from app.pipeline.accuracy.evaluation import (
    compare_event_predictions,
    evaluate_events,
    evaluate_phase_segmentation,
)
from app.pipeline.accuracy.learned import (
    EVENT_NAMES,
    FeatureConfig,
    PoseFeatures,
    TemporalPhaseModel,
    TrainingConfig,
    pose_features,
    validate_manifest_splits,
)
from app.services.accuracy_input import validate_cached_accuracy_input


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read matched coarse annotations; retain the reason unmatched rows cannot supervise."""
    rows, ignored = [], []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("phase_status", "matched") != "matched":
            ignored.append(
                {"clip_id": row.get("clip_id"), "reason": "no_matched_three_phase_annotation"}
            )
            continue
        first, second, frames = (
            row.get(name) for name in ("phase_1_start", "phase_2_start", "frames")
        )
        if (
            any(type(value) is not int for value in (first, second, frames))
            or not 0 < first < second < frames
        ):
            raise ValueError(f"Invalid coarse phase boundaries on manifest line {number}")
        if row.get("phase_label_frames", frames) != frames:
            raise ValueError(f"Frame/annotation length mismatch for {row.get('clip_id')}")
        if row.get("action", "baseball_swing") != "baseball_swing":
            raise ValueError("This temporal model is defined only for baseball_swing clips")
        rows.append(row)
    integrity = validate_manifest_splits(rows)
    integrity["unmatched_rows_excluded_from_supervision"] = ignored
    return rows, integrity


def load_pose_cache(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Versioned JSON interchange, with frames explicitly mapped to original video."""
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported pose cache schema_version (expected 1)")
    feature_source = payload.get("feature_source")
    if feature_source not in {"predicted_pose", "ground_truth_pose_oracle"}:
        raise ValueError("Cache must explicitly declare predicted_pose or ground_truth_pose_oracle")
    if not isinstance(payload.get("clips"), list):
        raise ValueError("Pose cache clips must be a list")
    clips = {}
    for row in payload["clips"]:
        if not isinstance(row, Mapping):
            raise ValueError("Pose cache clips must be mappings")
        clip_id = row.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id or clip_id in clips:
            raise ValueError("Pose cache clip_id values must be nonempty and unique")
        if row.get("feature_source", feature_source) != feature_source:
            raise ValueError("Predicted and oracle poses cannot be mixed in one model cache")
        if not any(
            isinstance(row.get(key), list) for key in ("pose_sequence", "raw_pose_sequence")
        ):
            raise ValueError(
                f"Pose cache lacks a pose sequence for {clip_id}; "
                "use an empty list for failed extraction"
            )
        # Keep inherited oracle provenance when a clip leaves this container.
        # Otherwise a later service caller could mistake oracle pose_sequence
        # for an old predicted/tracked cache after losing the top-level marker.
        clips[clip_id] = {**row, "feature_source": feature_source}
    return clips, {key: value for key, value in payload.items() if key != "clips"}


def prepare_features(
    rows: Sequence[Mapping[str, Any]],
    cached: Mapping[str, Mapping[str, Any]],
    feature_config: FeatureConfig,
    *,
    allow_missing_cache: bool = False,
    feature_source: str = "predicted_pose",
) -> tuple[dict[str, PoseFeatures], list[dict[str, Any]]]:
    """Use the same canonical raw poses and timeline as service inference.

    A separate tracked pose_sequence can coexist with raw_pose_sequence. Only
    explicitly declared oracle studies may train from non-predicted input.
    Invalid provenance remains an error even when missing caches are allowed.
    """
    features, failures = {}, []
    for row in rows:
        clip_id = row["clip_id"]
        clip = cached.get(clip_id)
        if clip is None:
            if not allow_missing_cache:
                raise ValueError(
                    f"Cache is missing {clip_id}; explicitly --allow-missing-cache "
                    "to count unavailable predictions"
                )
            failures.append({"clip_id": clip_id, "reason": "missing_pose_cache"})
            continue
        if row.get("media_sha256") and clip.get("media_sha256") != row["media_sha256"]:
            raise ValueError(f"Cache media hash does not match the annotated video for {clip_id}")
        validated = validate_cached_accuracy_input(
            clip,
            feature_source=feature_source,
            expected_original_frame_count=row["frames"],
        )
        sequence = validated.pose_sequence
        if not sequence:
            failures.append(
                {"clip_id": clip_id, "reason": clip.get("error") or "empty_pose_sequence"}
            )
            continue
        # Bad coordinate/frame maps fail explicitly; no silent exclusion of
        # malformed examples whose errors would otherwise disappear from MAE.
        feature = pose_features(
            sequence,
            validated.timeline.analysis_width,
            validated.timeline.analysis_height,
            validated.source_frame_indices,
            config=feature_config,
        )
        features[clip_id] = feature
    return features, failures


def annotation_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    labels = []
    for row in rows:
        for event, field in zip(EVENT_NAMES, ("phase_1_start", "phase_2_start")):
            labels.append(
                {
                    "clip_id": row["clip_id"],
                    "event": event,
                    "status": "observed",
                    "source_frame": row[field],
                    "strata": {"view": row.get("view", "unknown")},
                    "label_semantics": (
                        "coarse_public_phase_annotation_not_verified_physical_contact"
                    ),
                    "timestamp_verified": False,
                }
            )
    return labels


def frame_ratio_baseline(
    train_rows: Sequence[Mapping[str, Any]],
    evaluation_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A train-only clip-progress prior; challenges apparent learned gains."""
    if not train_rows:
        raise ValueError("Frame-ratio baseline requires training labels")
    ratios = [
        float(np.median([row[field] / (row["frames"] - 1) for row in train_rows]))
        for field in ("phase_1_start", "phase_2_start")
    ]
    predictions = []
    for row in evaluation_rows:
        first = int(np.clip(np.rint(ratios[0] * (row["frames"] - 1)), 1, row["frames"] - 2))
        second = int(
            np.clip(np.rint(ratios[1] * (row["frames"] - 1)), first + 1, row["frames"] - 1)
        )
        for event, frame in zip(EVENT_NAMES, (first, second)):
            predictions.append(
                {
                    "clip_id": row["clip_id"],
                    "event": event,
                    "status": "estimated",
                    "source_frame": frame,
                    "score": None,
                    "score_kind": "none_train_median_frame_ratio",
                    "reason": "dataset_temporal_prior_without_video_evidence",
                }
            )
    return predictions, {
        "method": "median_boundary_source_frame_divided_by_last_source_frame_fit_on_train_only",
        "training_clips": len(train_rows),
        "ratios": dict(zip(EVENT_NAMES, ratios)),
        "uses_video_evidence": False,
        "claim_limit": (
            "May exploit dataset editing conventions; is not an event observation engine."
        ),
    }


def run_training(
    *,
    manifest: Path,
    pose_cache: Path,
    output: Path,
    report_path: Path,
    feature_config: FeatureConfig | None = None,
    training_config: TrainingConfig | None = None,
    evaluation_split: str = "val",
    allow_missing_cache: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    cfg, train_cfg = feature_config or FeatureConfig(), training_config or TrainingConfig()
    rows, integrity = load_manifest(manifest)
    cached, cache_metadata = load_pose_cache(pose_cache)
    train_rows = [r for r in rows if r.get("phase_split", r.get("split")) == "train"]
    evaluation_rows = [r for r in rows if r.get("phase_split", r.get("split")) == evaluation_split]
    if not train_rows or not evaluation_rows:
        raise ValueError(f"Manifest needs nonempty train and {evaluation_split} splits")
    features, failures = prepare_features(
        rows,
        cached,
        cfg,
        allow_missing_cache=allow_missing_cache,
        feature_source=cache_metadata["feature_source"],
    )
    train_sequences, train_labels, used_rows, excluded = [], [], [], []
    failure_by_id = {row["clip_id"]: row["reason"] for row in failures}
    for row in train_rows:
        clip_id = row["clip_id"]
        feature = features.get(clip_id)
        reason = None
        if feature is None:
            reason = failure_by_id[clip_id]
        elif feature.valid_frames.sum() < train_cfg.min_valid_frames:
            reason = "insufficient_observed_training_pose_frames"
        else:
            phase = np.searchsorted(
                [row["phase_1_start"], row["phase_2_start"]],
                feature.source_frames[feature.valid_frames],
                side="right",
            )
            if len(np.unique(phase)) != 3:
                reason = "no_observed_training_pose_in_all_three_phases"
        if reason:
            excluded.append({"clip_id": clip_id, "reason": reason})
            continue
        train_sequences.append(feature)
        train_labels.append((row["phase_1_start"], row["phase_2_start"]))
        used_rows.append(row)
    fit_start = time.perf_counter()
    provenance = {
        "feature_source": cache_metadata["feature_source"],
        "production_eligible": cache_metadata["feature_source"] == "predicted_pose",
        "production_eligible_scope": "feature_source_compatibility_only_not_accuracy_validation",
        "accuracy_validated_for_default": False,
        "manifest_sha256": _digest(manifest),
        "training_rows_sha256": hashlib.sha256(
            json.dumps(used_rows, sort_keys=True).encode()
        ).hexdigest(),
        "pose_cache_sha256": _digest(pose_cache),
        "training_clip_ids": [r["clip_id"] for r in used_rows],
        "pose_backends": sorted(
            {str(cached[r["clip_id"]].get("pose_backend", "unspecified")) for r in used_rows}
        ),
        "pose_label_transforms": sorted(
            {str(cached[r["clip_id"]].get("pose_label_transform", "none")) for r in used_rows}
        ),
        "pose_model_sha256": sorted(
            {
                str(cached[r["clip_id"]]["pose_model_sha256"])
                for r in used_rows
                if cached[r["clip_id"]].get("pose_model_sha256")
            }
        ),
        "cache_metadata": cache_metadata,
        "split_integrity": integrity,
        "normalization_fit_split": "train_only",
        "validation_used_for_parameter_fit": False,
        "hyperparameter_selection": (
            "CLI defaults or explicit user parameters; validation is development, "
            "not an independent test"
        ),
    }
    model = TemporalPhaseModel.fit(
        train_sequences, train_labels, config=train_cfg, provenance=provenance
    )
    fit_seconds = time.perf_counter() - fit_start
    model_sha = model.save(output)
    # Loading the serialized model for evaluation verifies actual deployment
    # parameters and the no-pickle artifact path, not an in-memory shortcut.
    model = TemporalPhaseModel.load(output, expected_sha256=model_sha)
    inference_start = time.perf_counter()
    predictions, clip_results, segment_predictions, segment_labels = [], [], [], []
    for row in evaluation_rows:
        clip_id = row["clip_id"]
        feature = features.get(clip_id)
        result = model.predict(feature) if feature is not None else None
        for event in EVENT_NAMES:
            if result is None:
                prediction = {
                    "status": "unavailable",
                    "source_frame": None,
                    "score": None,
                    "reason": failure_by_id.get(clip_id, "missing_pose_features"),
                }
            else:
                prediction = result["events"][event]
            predictions.append({"clip_id": clip_id, "event": event, **prediction})
        for frame in range(row["frames"]):
            segment_labels.append(
                {
                    "clip_id": clip_id,
                    "source_frame": frame,
                    "phase": int(
                        np.searchsorted(
                            [row["phase_1_start"], row["phase_2_start"]], frame, side="right"
                        )
                    ),
                }
            )
        if result is not None and result["phase_labels"] is not None:
            for frame, phase, valid in zip(
                feature.source_frames, result["phase_labels"], feature.valid_frames
            ):
                segment_predictions.append(
                    {
                        "clip_id": clip_id,
                        "source_frame": int(frame),
                        "phase": int(phase) if valid else None,
                    }
                )
        clip_results.append(
            {"clip_id": clip_id, "result": result, "reason": failure_by_id.get(clip_id)}
        )
    inference_seconds = time.perf_counter() - inference_start
    labels = annotation_rows(evaluation_rows)
    ratio_predictions, ratio_metadata = frame_ratio_baseline(train_rows, evaluation_rows)
    # Report memory units honestly across macOS (bytes) and Linux (KiB).
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory_bytes = int(rss if sys.platform == "darwin" else rss * 1024)
    report = {
        "schema_version": "myswing.temporal_training_report.v1",
        "feature_source": cache_metadata["feature_source"],
        "evaluation_split": evaluation_split,
        "evaluation_role": "development_only"
        if evaluation_split == "val"
        else "test_independence_not_established_by_this_script",
        "independent_generalization_claim": False,
        "model_path": str(output),
        "model_sha256": model_sha,
        "model_metadata": model.metadata,
        "feature_config": asdict(cfg),
        "training_config": asdict(train_cfg),
        "split_integrity": integrity,
        "training_manifest_clips": len(train_rows),
        "training_used_clips": len(used_rows),
        "training_excluded_clips": excluded,
        "evaluation_manifest_clips": len(evaluation_rows),
        "cache_failures": failures,
        "cache_extra_clips_without_matched_labels": sorted(
            set(cached) - {r["clip_id"] for r in rows}
        ),
        "labels": labels,
        "predictions": predictions,
        "evaluation": evaluate_events(labels, predictions),
        "coarse_phase_segmentation": evaluate_phase_segmentation(
            segment_labels, segment_predictions
        ),
        "frame_ratio_baseline": {
            "metadata": ratio_metadata,
            "predictions": ratio_predictions,
            "comparison": compare_event_predictions(labels, ratio_predictions, predictions),
        },
        "clip_results": clip_results,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "feature_and_fit_and_evaluation_seconds": time.perf_counter() - start,
            "fit_seconds": fit_seconds,
            "evaluation_inference_seconds": inference_seconds,
            "process_peak_resident_bytes": memory_bytes,
            "scope": "cached pose features; excludes video decoding and pose extraction",
        },
        "limitations": [
            "Penn AVI playback FPS does not establish capture timing; "
            "only original-frame metrics are reported.",
            "Previously inspected Penn validation and pilot clips are development data, "
            "not independent final evaluation.",
            "Athlete grouping is unverified where absent in the manifest; "
            "source-clip split is not proof of athlete disjointness.",
            "Only two coarse annotation boundaries are supervised; foot plant, true contact, "
            "bat tracking and absent events remain unlabeled.",
            "Any ground_truth_pose_oracle run is a representation study and cannot "
            "demonstrate deployed video accuracy.",
            "Compare the train-only frame-ratio prior before claiming useful "
            "learned video understanding.",
            "Training-data fit and synthetic regression tests do not establish new-video accuracy.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("datasets/penn_action_baseball/manifest.jsonl")
    )
    parser.add_argument(
        "--pose-cache",
        type=Path,
        required=True,
        help="Version-1 JSON pose cache; original source-frame mapping per pose",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Portable model .npz file (no pickle)"
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--evaluation-split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--allow-missing-cache",
        action="store_true",
        help="Count missing evaluation clips as abstentions; record excluded training clips",
    )
    parser.add_argument("--regularization", type=float, default=0.01)
    parser.add_argument("--max-iterations", type=int, default=250)
    parser.add_argument("--context-offsets", type=int, nargs="+", default=[-4, -2, 0, 2, 4])
    args = parser.parse_args(argv)
    report = run_training(
        manifest=args.manifest,
        pose_cache=args.pose_cache,
        output=args.output,
        report_path=args.report,
        evaluation_split=args.evaluation_split,
        allow_missing_cache=args.allow_missing_cache,
        feature_config=FeatureConfig(context_offsets=tuple(args.context_offsets)),
        training_config=TrainingConfig(
            regularization=args.regularization, max_iterations=args.max_iterations
        ),
    )
    print(
        json.dumps(
            {
                "model_sha256": report["model_sha256"],
                "feature_source": report["feature_source"],
                "training_used_clips": report["training_used_clips"],
                "evaluation_role": report["evaluation_role"],
                "evaluation": report["evaluation"]["by_event"],
                "frame_ratio_comparison": report["frame_ratio_baseline"]["comparison"][
                    "paired_by_event"
                ],
                "report": str(args.report),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
