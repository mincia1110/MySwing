"""Compare legacy and learned boundary predictions on the same complete cohort.

Independent movement-event candidates are inventoried but are NOT scored
against unrelated Penn phase labels. A contact-boundary agreement metric does
not measure physical bat/ball contact accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from app.pipeline.accuracy.evaluation import compare_event_predictions
from app.pipeline.accuracy.learned import TemporalPhaseModel
from app.services.accuracy_analysis import analyze_cached_clip
from scripts.train_swing_temporal import annotation_rows, load_manifest, load_pose_cache


def compare(manifest: Path, cache: Path, model: Path, output: Path, split: str = "val") -> dict:
    if split not in {"val", "test"}:
        raise ValueError("The comparison cohort must be val or test, never training data")
    rows, integrity = load_manifest(manifest)
    rows = [row for row in rows if row.get("phase_split", row.get("split")) == split]
    if not rows:
        raise ValueError(f"The manifest contains no matched {split} evaluation clips")
    for row in rows:
        media_hash = row.get("media_sha256")
        if (
            not isinstance(media_hash, str)
            or len(media_hash) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in media_hash)
        ):
            raise ValueError(f"{row['clip_id']}: evaluation requires a valid media SHA-256")
    clips, metadata = load_pose_cache(cache)
    if metadata["feature_source"] != "predicted_pose":
        raise ValueError(
            "Video-engine comparison requires predicted_pose evidence; "
            "ground-truth oracle caches belong in a separately labeled oracle study"
        )
    input_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in [("manifest", manifest), ("pose_cache", cache), ("model", model)]
    }
    # Validate once before the cohort loop. The service still loads the same
    # artifact per clip so comparison uses its actual deployment path.
    loaded_model = TemporalPhaseModel.load(model, expected_sha256=input_hashes["model"])
    provenance = loaded_model.metadata.get("provenance")
    if not isinstance(provenance, Mapping) or provenance.get("feature_source") != "predicted_pose":
        raise ValueError("Comparison requires model provenance from predicted_pose training")
    training_ids = provenance.get("training_clip_ids")
    if (
        not isinstance(training_ids, list)
        or not training_ids
        or any(not isinstance(cid, str) or not cid.strip() for cid in training_ids)
        or len(set(training_ids)) != len(training_ids)
    ):
        raise ValueError("Model provenance must include nonempty, unique training_clip_ids")
    overlap = sorted(set(training_ids) & {row["clip_id"] for row in rows})
    if overlap:
        raise ValueError(f"Evaluation clips overlap model training_clip_ids: {overlap}")

    # A new test cohort legitimately has different manifest/cache hashes from
    # training. Preserve both sets, and limit disjointness claims to known IDs.
    training_hashes = {
        "manifest": provenance.get("manifest_sha256"),
        "pose_cache": provenance.get("pose_cache_sha256"),
    }
    cache_manifest_hash = metadata.get("manifest_sha256")
    cache_manifest_matches = (
        cache_manifest_hash == input_hashes["manifest"] if cache_manifest_hash else None
    )
    labels = [row for row in annotation_rows(rows) if row["event"] == "contact_boundary"]
    legacy, candidate, clip_reports = [], [], []
    coverage: dict[str, int] = defaultdict(int)
    started = time.perf_counter()
    for row in rows:
        cid = row["clip_id"]
        clip = clips.get(cid)
        old: dict = {}
        new: dict = {"status": "unavailable", "reason": "missing_pose_cache", "events": {}}
        if clip is not None:
            if clip.get("media_sha256") != row["media_sha256"]:
                raise ValueError(f"{cid}: mismatched media cache/manifest SHA-256")
            old = clip.get("legacy_prediction", {})
            new = analyze_cached_clip(
                clip,
                temporal_model_path=str(model),
                expected_original_frame_count=row.get("frames"),
            )
        old_frame = old.get("frame")
        legacy.append(
            {
                "clip_id": cid,
                "event": "contact_boundary",
                "status": "estimated" if old_frame is not None else "unavailable",
                "source_frame": old_frame,
                "score": old.get("confidence"),
                "reason": old.get("reason"),
                "method": old.get("method"),
                "semantics": "legacy_impact_proxy_compared_to_coarse_public_boundary",
                "timestamp_verified": False,
            }
        )
        learned = new.get("learned_phase_analysis", {})
        if learned.get("model_sha256") not in {None, input_hashes["model"]}:
            raise ValueError("Temporal model artifact changed during comparison")
        predicted = learned.get("events", {}).get(
            "contact_boundary",
            {
                "status": "unavailable",
                "source_frame": None,
                "score": None,
                "reason": learned.get("reason", new.get("reason", "no_learned_output")),
            },
        )
        candidate.append({**predicted, "clip_id": cid, "event": "contact_boundary"})
        for name, event in new.get("events", {}).items():
            coverage[name] += int(event["status"] == "estimated")
        clip_reports.append(
            {
                "clip_id": cid,
                "source_view": row.get("view"),
                "legacy_phase_source": (clip or {}).get("legacy_phases", {}).get("phase_source"),
                "independent_events": new.get("events", {}),
                "learned_events": learned.get("events", {}),
                "handedness_provenance": new.get("handedness_provenance"),
                "status": new["status"],
                "reason": new.get("reason"),
                "video_and_legacy_extraction_seconds": (clip or {}).get("elapsed_seconds"),
                "extractor_process_peak_rss_bytes": (clip or {}).get("process_peak_rss_bytes"),
            }
        )
    report = {
        "schema_version": 1,
        "dataset": metadata.get("dataset", "baseball_swing_manifest"),
        "annotation_protocol": "three_phase_boundary_fields_phase_1_start_phase_2_start",
        "split": split,
        "evaluation_role": "development_not_independent_test"
        if split == "val"
        else "test_independence_not_established_by_this_script",
        "independent_generalization_claim": False,
        "feature_source": metadata["feature_source"],
        "baseline_reference_head": metadata.get("baseline_reference_head"),
        "baseline_reference_status": "declared_in_cache_metadata"
        if metadata.get("baseline_reference_head")
        else "unverified_no_frozen_baseline_head_declared",
        "repository_head_at_extraction": metadata.get("repository_head_at_extraction"),
        "reference": "phase_2_start; coarse public annotation, not verified physical contact",
        "comparison": compare_event_predictions(labels, legacy, candidate),
        "independent_event_coverage_not_accuracy": {
            name: {"estimated": count, "cohort": len(rows), "fraction": count / len(rows)}
            for name, count in sorted(coverage.items())
        },
        "unmeasured": {
            "physical_contact_timing": "No verified bat/ball contact references",
            "first_foot_ground_contact": "No independently human-adjudicated labels",
            "absent_event_false_positive_rate": "This cohort has no explicit absent-event labels",
            "bat_endpoint_accuracy": "No reference bat endpoint coordinates",
            "new_athlete_generalization": (
                "Exact clip-ID exclusion does not verify unseen athletes/source footage "
                "across model training and comparison inputs"
            ),
            "milliseconds_or_physical_speed": "Actual capture FPS unknown",
        },
        "split_integrity": integrity,
        "input_sha256": input_hashes,
        "model_training_provenance": {
            "feature_source": provenance["feature_source"],
            "training_clip_ids": training_ids,
            "training_input_sha256": training_hashes,
            "training_rows_sha256": provenance.get("training_rows_sha256"),
            "training_input_matches_comparison": {
                name: value == input_hashes[name] if value else None
                for name, value in training_hashes.items()
            },
            "evaluation_training_clip_id_overlap": overlap,
            "disjointness_scope": (
                "Exact clip IDs checked against model provenance. New manifests need "
                "separate source-content/athlete/duplicate review against training data."
            ),
        },
        "cache_manifest_provenance": {
            "declared_manifest_sha256": cache_manifest_hash,
            "matches_comparison_manifest": cache_manifest_matches,
            "note": (
                "Manifest differs from cache extraction; each available evaluated clip's "
                "media hash is still checked. Review label/split changes separately."
                if cache_manifest_matches is False
                else "Available clip media hashes are checked against comparison rows."
            ),
        },
        "extractor": metadata.get("extractor"),
        "runtime": {
            "platform": platform.platform(),
            "comparison_seconds": time.perf_counter() - started,
            "scope": "cached evidence only; video/pose extraction reported per clip",
        },
        "labels": labels,
        "baseline_predictions": legacy,
        "candidate_predictions": candidate,
        "clips": clip_reports,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pose-cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    result = compare(args.manifest, args.pose_cache, args.model, args.output, args.split)
    print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
