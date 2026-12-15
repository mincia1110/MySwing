"""Evaluate cached predicted poses against original visible Penn Action joints.

No ground-truth joint enters inference or refinement. All methods are mapped
through the cache's normalized-analysis-to-source-pixel matrix. Penn's public
documentation establishes the 13-joint order but not an explicit pixel-origin
contract, so the default reports BOTH zero- and one-based annotation origins.
Do not select the origin with the better score after looking at results.

PCK here uses each clip's median annotated bbox longer side, not an asserted
standard Penn/torso PCK protocol. Missing predictions are incorrect for PCK;
distance errors are necessarily conditional on a returned point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.io import loadmat

from app.models.pose import Keypoint, PoseResult
from app.pipeline.accuracy.config import AccuracyConfig
from app.pipeline.accuracy.refinement import refine_pose_sequence
from app.services.analysis_timeline import AnalysisTimeline

POSE_EVALUATION_VERSION = "myswing.penn_pose_evaluation.v1"
PENN_BODY_NAMES = tuple(
    f"{side}_{joint}"
    for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
)
METHODS = ("raw", "legacy_tracked", "refined_usable")
PRIMARY_SOURCES = [
    {
        "url": "https://dreamdragon.github.io/PennAction/",
        "supports": "13-joint order, 2D locations/visibility, framewise bbox and MAT dimensions",
    },
    {
        "url": "https://dreamdragon.github.io/vatic/",
        "supports": "Joint annotations are centers of small xmin/ymin/xmax/ymax boxes",
    },
    {
        "url": "https://github.com/dreamdragon/vatic/blob/master/public/instructions.js",
        "supports": "Author instructions define left/right relative to the annotated person's body",
    },
]


@dataclass
class PoseGroundTruth:
    xy: np.ndarray  # [source frames, 12, 2], zero-origin source pixel centers
    visible: np.ndarray  # includes only annotated visible joints
    bbox_scale_pixels: float
    width: int
    height: int
    annotation_origin: str
    invalid_bbox_frames: int = 0


@dataclass
class PosePrediction:
    xy: np.ndarray
    available: np.ndarray
    interpolated: np.ndarray
    diagnostics: dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_ground_truth(path: Path, *, annotation_origin: str) -> PoseGroundTruth:
    """Body-only mapping is fixed by the official order; Penn head != COCO nose."""
    if annotation_origin not in {"zero", "one"}:
        raise ValueError("annotation_origin must explicitly be zero or one")
    label = loadmat(path, squeeze_me=False)
    n = int(np.asarray(label["nframes"]).item())
    dims = np.asarray(label["dimensions"]).reshape(-1)
    if len(dims) != 3 or dims[2] != n or any(v <= 0 or v != int(v) for v in dims):
        raise ValueError("MAT dimensions must contain original height,width,frame_count")
    height, width = int(dims[0]), int(dims[1])
    x, y = (np.asarray(label[key], dtype=float) for key in ("x", "y"))
    visibility = np.asarray(label["visibility"])
    if x.shape != (n, 13) or y.shape != (n, 13) or visibility.shape != (n, 13):
        raise ValueError("Penn annotations must have [frames,13] x,y,visibility arrays")
    if not np.isin(visibility, [0, 1]).all():
        raise ValueError("Penn visibility must contain only boolean annotation labels")
    # Index zero is head. Do not compare that anatomical target to a nose alias.
    xy = np.stack((x[:, 1:], y[:, 1:]), axis=-1)
    visible = visibility[:, 1:].astype(bool)
    if not np.isfinite(xy[visible]).all():
        raise ValueError("Visible ground-truth joint contains nonfinite coordinates")
    if annotation_origin == "one":
        xy = xy - 1.0
    bbox = np.asarray(label["bbox"], dtype=float)
    if bbox.shape != (n, 4):
        raise ValueError("Penn bbox must contain [frames,xmin/ymin/xmax/ymax]")
    extent = bbox[:, 2:] - bbox[:, :2]
    valid_boxes = np.isfinite(bbox).all(axis=1) & (extent > 0).all(axis=1)
    if not valid_boxes.any():
        raise ValueError("No finite positive annotation bbox can define clip PCK scale")
    scale = float(np.median(extent[valid_boxes].max(axis=1)))
    return PoseGroundTruth(
        xy, visible, scale, width, height, annotation_origin, int((~valid_boxes).sum())
    )


def _timeline(payload: Mapping[str, Any]) -> AnalysisTimeline:
    """Verify stored transform against declared crop/resize/mirror parameters."""
    allowed = (
        "source_frame_indices",
        "source_width",
        "source_height",
        "analysis_width",
        "analysis_height",
        "crop_box",
        "mirrored",
        "presentation_timestamps_seconds",
        "verified_capture_fps",
    )
    data = {key: payload[key] for key in allowed if key in payload}
    for key in ("source_frame_indices", "crop_box", "presentation_timestamps_seconds"):
        if data.get(key) is not None:
            data[key] = tuple(data[key])
    timeline = AnalysisTimeline(**data)
    matrix = np.asarray(payload.get("analysis_to_source_matrix"), dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Cache requires an explicit finite analysis_to_source_matrix")
    if not np.allclose(matrix, timeline.analysis_to_source_matrix, rtol=0, atol=1e-9):
        raise ValueError(
            "Stored source-coordinate matrix conflicts with crop/resize/mirror metadata"
        )
    return timeline


def empty_prediction(frames: int, reason: str) -> PosePrediction:
    return PosePrediction(
        np.full((frames, 12, 2), np.nan),
        np.zeros((frames, 12), dtype=bool),
        np.zeros((frames, 12), dtype=bool),
        {"reason": reason},
    )


def swap_ground_truth_label_convention(truth: PoseGroundTruth) -> PoseGroundTruth:
    """Fixed whole-body alternative, applied identically without inspecting predictions.

    This is an annotation-convention sensitivity study. It is neither a pose
    correction nor the best assignment per frame. The documented order remains
    the primary metric and both outcomes must be retained.
    """
    permutation = np.arange(len(PENN_BODY_NAMES)) ^ 1
    return PoseGroundTruth(
        truth.xy[:, permutation].copy(),
        truth.visible[:, permutation].copy(),
        truth.bbox_scale_pixels,
        truth.width,
        truth.height,
        truth.annotation_origin,
        truth.invalid_bbox_frames,
    )


def project_pose_predictions(
    pose_sequence: Sequence[Mapping[str, Any]],
    timeline: AnalysisTimeline,
    *,
    frames: int,
    min_confidence: float = 0.5,
) -> PosePrediction:
    """Convert normalized cached coordinates without changing anatomical names."""
    if not 0 < min_confidence <= 1 or not math.isfinite(min_confidence):
        raise ValueError("min_confidence must be in (0,1]")
    result = empty_prediction(frames, "no_returned_keypoint")
    index = {name: i for i, name in enumerate(PENN_BODY_NAMES)}
    seen_frames = set()
    for pose in pose_sequence:
        frame = pose.get("frame_index")
        if type(frame) is not int:
            raise ValueError("Pose frame_index must be an integer analysis-frame index")
        source = timeline.source_frame(frame)
        if source >= frames or source in seen_frames:
            raise ValueError("Duplicate or out-of-range source pose frame")
        seen_frames.add(source)
        seen_names = set()
        for point in pose.get("keypoints", []):
            name = point.get("name")
            if name not in index:
                continue
            if name in seen_names:
                raise ValueError("Duplicate anatomical keypoint in cached pose")
            seen_names.add(name)
            values = [point.get(key) for key in ("x", "y", "confidence")]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                continue
            x, y, confidence = values
            if not min_confidence <= confidence <= 1:
                continue
            homogeneous = timeline.analysis_to_source_matrix @ np.array([x, y, 1.0])
            j = index[name]
            result.xy[source, j] = homogeneous[:2] / homogeneous[2]
            result.available[source, j] = True
            result.interpolated[source, j] = bool(point.get("is_interpolated", False))
    result.diagnostics = {
        "input_pose_samples": len(pose_sequence),
        "confidence_threshold": min_confidence,
        "coordinate_transform": "declared_analysis_to_source_matrix",
        "anatomical_names_swapped_for_mirror": False,
        "interpolated_predictions_included_if_confident": True,
    }
    return result


def build_predictions(
    clip: Mapping[str, Any] | None,
    *,
    frames: int,
    config: AccuracyConfig,
) -> tuple[dict[str, PosePrediction], AnalysisTimeline | None]:
    """Process inference-only cache; function never accepts GT positions."""
    if clip is None:
        return {method: empty_prediction(frames, "missing_pose_cache") for method in METHODS}, None
    if "timeline" not in clip:
        raise ValueError("Pose cache lacks explicit original-frame/coordinate timeline")
    timeline = _timeline(clip["timeline"])
    if timeline.mirrored and clip.get("pose_label_transform") != (
        "swap_bilateral_names_after_pixel_mirroring"
    ):
        raise ValueError(
            "Mirrored pose cache requires source anatomical-name restoration provenance"
        )
    if (
        timeline.analysis_width != clip["video_width"]
        or timeline.analysis_height != clip["video_height"]
    ):
        raise ValueError("Pose canvas dimensions disagree with the cache timeline")
    if timeline.source_frame_indices and timeline.source_frame_indices[-1] >= frames:
        raise ValueError("Timeline extends past the original annotated frame count")
    raw = clip.get("raw_pose_sequence", clip.get("pose_sequence", []))
    source_map = [timeline.source_frame(p["frame_index"]) for p in raw]
    if clip.get("source_frame_indices") is not None and source_map != clip["source_frame_indices"]:
        raise ValueError("Per-pose source map differs from the explicit timeline")
    predictions = {
        "raw": project_pose_predictions(
            raw, timeline, frames=frames, min_confidence=config.min_keypoint_confidence
        ),
        "legacy_tracked": project_pose_predictions(
            clip.get("legacy_pose_sequence", []),
            timeline,
            frames=frames,
            min_confidence=config.min_keypoint_confidence,
        ),
    }
    poses = []
    for pose in raw:
        points = [
            Keypoint(
                x=float(point["x"]),
                y=float(point["y"]),
                z=float(point.get("z", 0)),
                confidence=float(point["confidence"]),
                name=point["name"],
                is_interpolated=bool(point.get("is_interpolated", False)),
            )
            for point in pose.get("keypoints", [])
        ]
        poses.append(
            PoseResult(
                frame_index=pose["frame_index"],
                keypoints=points,
                person_id=int(pose.get("person_id", 0)),
                is_primary_batter=bool(pose.get("is_primary_batter", True)),
                overall_confidence=float(pose.get("overall_confidence", 0)),
                is_low_confidence=bool(pose.get("is_low_confidence", False)),
            )
        )
    # No truth, view annotation, batting phase or phase boundary is passed.
    refined = refine_pose_sequence(
        poses,
        video_width=timeline.analysis_width,
        video_height=timeline.analysis_height,
        source_frame_indices=source_map,
        config=config,
    )
    result = empty_prediction(frames, "not_usable_refined_evidence")
    for sample, source in enumerate(refined.source_frames):
        for j, name in enumerate(PENN_BODY_NAMES):
            k = refined.names.index(name)
            if not refined.usable_mask[sample, k]:
                continue
            x, y = refined.refined_xy[sample, k]
            normalized = np.array([x / timeline.analysis_width, y / timeline.analysis_height, 1.0])
            value = timeline.analysis_to_source_matrix @ normalized
            result.xy[source, j] = value[:2] / value[2]
            result.available[source, j] = True
            result.interpolated[source, j] = bool(refined.interpolated_mask[sample, k])
    result.diagnostics = {
        **refined.diagnostics,
        "mask": "refined.usable_mask; ambiguous/interpolated excluded",
        "config_sha256": config.fingerprint,
    }
    predictions["refined_usable"] = result
    return predictions, timeline


def _statistics(values: np.ndarray | Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float).reshape(-1)
    if not len(array):
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {
        "n": len(array),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.9)),
    }


def _rate(count: int, denominator: int) -> float | None:
    return count / denominator if denominator else None


def residual_second_differences(
    truth: PoseGroundTruth,
    prediction: PosePrediction,
) -> tuple[np.ndarray, int]:
    """Error acceleration only at contiguous, visible, predicted source triples."""
    gt_triples = truth.visible[:-2] & truth.visible[1:-1] & truth.visible[2:]
    usable = truth.visible & prediction.available
    predicted_triples = usable[:-2] & usable[1:-1] & usable[2:]
    residual = prediction.xy - truth.xy
    second = residual[2:] - 2.0 * residual[1:-1] + residual[:-2]
    return np.linalg.norm(second[predicted_triples], axis=1), int(gt_triples.sum())


def ankle_assignment_preference(
    truth: PoseGroundTruth,
    prediction: PosePrediction,
    *,
    min_separation_pixels: float = 2.0,
    min_separation_bbox_ratio: float = 0.02,
    preference_margin_pixels: float = 1.0,
) -> dict[str, Any]:
    """GT nearest-assignment diagnostic; not verified anatomical ID-switch truth."""
    ankles = [PENN_BODY_NAMES.index("left_ankle"), PENN_BODY_NAMES.index("right_ankle")]
    gt = truth.xy[:, ankles]
    both_visible = truth.visible[:, ankles].all(axis=1)
    separation = np.linalg.norm(gt[:, 0] - gt[:, 1], axis=1)
    minimum = max(min_separation_pixels, min_separation_bbox_ratio * truth.bbox_scale_pixels)
    separated = both_visible & (separation >= minimum)
    returned = separated & prediction.available[:, ankles].all(axis=1)
    predicted = prediction.xy[:, ankles]
    direct_cost = np.linalg.norm(predicted - gt, axis=2).sum(axis=1)
    swapped_cost = np.linalg.norm(predicted[:, ::-1] - gt, axis=2).sum(axis=1)
    difference = direct_cost - swapped_cost
    swapped = returned & (difference > preference_margin_pixels)
    direct = returned & (difference < -preference_margin_pixels)
    ambiguous = returned & ~(swapped | direct)
    classified = swapped | direct
    consecutive = classified[:-1] & classified[1:]
    transitions = consecutive & (swapped[:-1] != swapped[1:])
    return {
        "both_gt_ankles_visible_frames": int(both_visible.sum()),
        "separated_gt_pairs": int(separated.sum()),
        "gt_pairs_too_close": int((both_visible & ~separated).sum()),
        "both_predictions_returned_on_separated_gt": int(returned.sum()),
        "coverage_of_separated_gt_pairs": _rate(int(returned.sum()), int(separated.sum())),
        "gt_matching_prefers_swapped_assignment": int(swapped.sum()),
        "gt_matching_prefers_direct_assignment": int(direct.sum()),
        "matching_preference_ambiguous": int(ambiguous.sum()),
        "swapped_preference_rate_on_returned_pairs": _rate(int(swapped.sum()), int(returned.sum())),
        "consecutive_classified_pairs": int(consecutive.sum()),
        "gt_matching_preference_transitions": int(transitions.sum()),
        "minimum_gt_separation_pixels": minimum,
        "preference_margin_sum_distance_pixels": preference_margin_pixels,
        "semantics": "spatial_GT_assignment_preference_not_confirmed_anatomical_identity_switch",
    }


def score_clip(
    truth: PoseGroundTruth,
    predictions: Mapping[str, PosePrediction],
    *,
    pck_thresholds: Sequence[float] = (0.05, 0.1),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return JSON summary and internal accumulator arrays (never GT coordinates)."""
    summary, arrays = {"methods": {}, "paired": {}}, {"methods": {}, "paired": {}}
    visible = truth.visible
    n_visible = int(visible.sum())
    for method, prediction in predictions.items():
        if prediction.xy.shape != truth.xy.shape or prediction.available.shape != visible.shape:
            raise ValueError("Prediction/ground-truth source-frame shapes differ")
        if not np.isfinite(prediction.xy[prediction.available]).all():
            raise ValueError("Available predicted joints must be finite")
        available = visible & prediction.available
        distances = np.linalg.norm(prediction.xy - truth.xy, axis=2)
        errors = distances[available]
        residual_jitter, gt_triples = residual_second_differences(truth, prediction)
        normalized = errors / truth.bbox_scale_pixels
        by_joint = {}
        for j, name in enumerate(PENN_BODY_NAMES):
            selected = available[:, j]
            values = distances[selected, j]
            total = int(visible[:, j].sum())
            by_joint[name] = {
                "visible_labels": total,
                "returned": int(selected.sum()),
                "coverage": _rate(int(selected.sum()), total),
                "localization_error_pixels_on_returned": _statistics(values),
                "pck_all_visible": {
                    str(t): _rate(int((values <= t * truth.bbox_scale_pixels).sum()), total)
                    for t in pck_thresholds
                },
            }
        method_summary = {
            "visible_labels": n_visible,
            "returned": len(errors),
            "missing_predictions": n_visible - len(errors),
            "coverage": _rate(len(errors), n_visible),
            "localization_error_pixels_on_returned": _statistics(errors),
            "normalized_error_on_returned": _statistics(normalized),
            "pck_all_visible": {
                str(t): _rate(int((normalized <= t).sum()), n_visible) for t in pck_thresholds
            },
            "pck_returned_only": {
                str(t): _rate(int((normalized <= t).sum()), len(errors)) for t in pck_thresholds
            },
            "returned_interpolated_joints": int((available & prediction.interpolated).sum()),
            "residual_second_difference_pixels_per_source_frame_squared": _statistics(
                residual_jitter
            ),
            "contiguous_visible_gt_triples": gt_triples,
            "residual_jitter_triple_coverage": _rate(len(residual_jitter), gt_triples),
            "ankle_assignment_preference": ankle_assignment_preference(truth, prediction),
            "by_joint": by_joint,
            "diagnostics": prediction.diagnostics,
        }
        summary["methods"][method] = method_summary
        arrays["methods"][method] = {
            "visible_labels": n_visible,
            "errors": errors,
            "normalized_errors": normalized,
            "jitter": residual_jitter,
            "gt_triples": gt_triples,
            "joint_errors": {
                name: distances[available[:, j], j] for j, name in enumerate(PENN_BODY_NAMES)
            },
            "joint_normalized_errors": {
                name: distances[available[:, j], j] / truth.bbox_scale_pixels
                for j, name in enumerate(PENN_BODY_NAMES)
            },
            "joint_visible": {
                name: int(visible[:, j].sum()) for j, name in enumerate(PENN_BODY_NAMES)
            },
        }
    for baseline, candidate in (("raw", "refined_usable"), ("legacy_tracked", "refined_usable")):
        if baseline not in predictions or candidate not in predictions:
            continue
        old, new = predictions[baseline], predictions[candidate]
        common = visible & old.available & new.available
        old_errors = np.linalg.norm(old.xy[common] - truth.xy[common], axis=1)
        new_errors = np.linalg.norm(new.xy[common] - truth.xy[common], axis=1)
        old_common = PosePrediction(old.xy, common, old.interpolated, {})
        new_common = PosePrediction(new.xy, common, new.interpolated, {})
        old_jitter, _ = residual_second_differences(truth, old_common)
        new_jitter, _ = residual_second_differences(truth, new_common)
        key = f"{baseline}_vs_{candidate}"
        paired = {
            "visible_labels": n_visible,
            "both_returned": int(common.sum()),
            "baseline_only_returned": int((visible & old.available & ~new.available).sum()),
            "candidate_only_returned": int((visible & ~old.available & new.available).sum()),
            "neither_returned": int((visible & ~old.available & ~new.available).sum()),
            "baseline_matched_error_pixels": _statistics(old_errors),
            "candidate_matched_error_pixels": _statistics(new_errors),
            "baseline_matched_residual_second_difference": _statistics(old_jitter),
            "candidate_matched_residual_second_difference": _statistics(new_jitter),
            "paired_mean_distance_delta_candidate_minus_baseline": float(
                (new_errors - old_errors).mean()
            )
            if len(old_errors)
            else None,
            "pck_all_visible_delta": {
                str(t): summary["methods"][candidate]["pck_all_visible"][str(t)]
                - summary["methods"][baseline]["pck_all_visible"][str(t)]
                if n_visible
                else None
                for t in pck_thresholds
            },
        }
        summary["paired"][key] = paired
        arrays["paired"][key] = {
            "baseline_errors": old_errors,
            "candidate_errors": new_errors,
            "baseline_jitter": old_jitter,
            "candidate_jitter": new_jitter,
        }
    summary.update(
        bbox_scale_pixels=truth.bbox_scale_pixels,
        invalid_bbox_frames=truth.invalid_bbox_frames,
        annotation_origin=truth.annotation_origin,
    )
    return summary, arrays


def aggregate_results(
    clips: Sequence[Mapping[str, Any]],
    accumulators: Sequence[Mapping[str, Any]],
    *,
    pck_thresholds: Sequence[float] = (0.05, 0.1),
) -> dict[str, Any]:
    result: dict[str, Any] = {"clips": len(clips), "methods": {}, "paired": {}}

    def cat(parts: Sequence[np.ndarray]) -> np.ndarray:
        return np.concatenate(parts) if parts else np.array([], dtype=float)

    for method in METHODS:
        groups = [acc["methods"][method] for acc in accumulators]
        summaries = [clip["methods"][method] for clip in clips]
        visible = sum(group["visible_labels"] for group in groups)
        errors = cat([group["errors"] for group in groups])
        normalized = cat([group["normalized_errors"] for group in groups])
        jitter = cat([group["jitter"] for group in groups])
        triples = sum(group["gt_triples"] for group in groups)
        ankle_count_keys = (
            "both_gt_ankles_visible_frames",
            "separated_gt_pairs",
            "gt_pairs_too_close",
            "both_predictions_returned_on_separated_gt",
            "gt_matching_prefers_swapped_assignment",
            "gt_matching_prefers_direct_assignment",
            "matching_preference_ambiguous",
            "consecutive_classified_pairs",
            "gt_matching_preference_transitions",
        )
        ankles = {
            key: sum(s["ankle_assignment_preference"][key] for s in summaries)
            for key in ankle_count_keys
        }
        ankles["coverage_of_separated_gt_pairs"] = _rate(
            ankles["both_predictions_returned_on_separated_gt"], ankles["separated_gt_pairs"]
        )
        ankles["swapped_preference_rate_on_returned_pairs"] = _rate(
            ankles["gt_matching_prefers_swapped_assignment"],
            ankles["both_predictions_returned_on_separated_gt"],
        )
        joint_metrics = {}
        for name in PENN_BODY_NAMES:
            count = sum(group["joint_visible"][name] for group in groups)
            values = cat([group["joint_errors"][name] for group in groups])
            scaled = cat([group["joint_normalized_errors"][name] for group in groups])
            joint_metrics[name] = {
                "visible_labels": count,
                "returned": len(values),
                "coverage": _rate(len(values), count),
                "localization_error_pixels_on_returned": _statistics(values),
                "pck_all_visible": {
                    str(t): _rate(int((scaled <= t).sum()), count) for t in pck_thresholds
                },
            }
        result["methods"][method] = {
            "visible_labels": visible,
            "returned": len(errors),
            "missing_predictions": visible - len(errors),
            "coverage": _rate(len(errors), visible),
            "localization_error_pixels_on_returned": _statistics(errors),
            "normalized_error_on_returned": _statistics(normalized),
            "pck_all_visible": {
                str(t): _rate(int((normalized <= t).sum()), visible) for t in pck_thresholds
            },
            "macro_clip_pck_all_visible": {
                str(t): float(
                    np.mean(
                        [s["pck_all_visible"][str(t)] for s in summaries if s["visible_labels"]]
                    )
                )
                if any(s["visible_labels"] for s in summaries)
                else None
                for t in pck_thresholds
            },
            "returned_interpolated_joints": sum(
                s["returned_interpolated_joints"] for s in summaries
            ),
            "residual_second_difference_pixels_per_source_frame_squared": _statistics(jitter),
            "contiguous_visible_gt_triples": triples,
            "residual_jitter_triple_coverage": _rate(len(jitter), triples),
            "ankle_assignment_preference": ankles,
            "by_joint": joint_metrics,
        }
    for key in ("raw_vs_refined_usable", "legacy_tracked_vs_refined_usable"):
        paired = [clip["paired"][key] for clip in clips]
        baseline = key.split("_vs_")[0]
        old = cat([acc["paired"][key]["baseline_errors"] for acc in accumulators])
        new = cat([acc["paired"][key]["candidate_errors"] for acc in accumulators])
        old_jitter = cat([acc["paired"][key]["baseline_jitter"] for acc in accumulators])
        new_jitter = cat([acc["paired"][key]["candidate_jitter"] for acc in accumulators])
        result["paired"][key] = {
            **{
                name: sum(s[name] for s in paired)
                for name in (
                    "visible_labels",
                    "both_returned",
                    "baseline_only_returned",
                    "candidate_only_returned",
                    "neither_returned",
                )
            },
            "baseline_matched_error_pixels": _statistics(old),
            "candidate_matched_error_pixels": _statistics(new),
            "baseline_matched_residual_second_difference": _statistics(old_jitter),
            "candidate_matched_residual_second_difference": _statistics(new_jitter),
            "paired_mean_distance_delta_candidate_minus_baseline": float((new - old).mean())
            if len(old)
            else None,
            "pck_all_visible_delta": {
                str(t): result["methods"]["refined_usable"]["pck_all_visible"][str(t)]
                - result["methods"][baseline]["pck_all_visible"][str(t)]
                if len(old) or result["methods"][baseline]["visible_labels"]
                else None
                for t in pck_thresholds
            },
        }
    return result


def _load_cache(path: Path) -> tuple[dict[str, dict], dict[str, Any]]:
    if path.is_dir():
        files = sorted(p for p in path.glob("*.json") if p.stem.isdigit())
        rows = [json.loads(p.read_text()) for p in files]
        metadata = {
            "incremental_directory_snapshot": True,
            "file_sha256": {p.name: digest(p) for p in files},
        }
    else:
        payload = json.loads(path.read_text())
        if payload.get("schema_version") != 1 or payload.get("feature_source") != "predicted_pose":
            raise ValueError(
                "Pose accuracy requires schema-1 predicted_pose cache, never oracle poses"
            )
        rows = payload["clips"]
        metadata = {key: value for key, value in payload.items() if key != "clips"}
        metadata["pose_cache_sha256"] = digest(path)
    clips = {}
    for row in rows:
        key = row.get("clip_id")
        if not isinstance(key, str) or key in clips:
            raise ValueError("Invalid or duplicate cached clip ID")
        if row.get("feature_source", "predicted_pose") != "predicted_pose":
            raise ValueError("An oracle pose cannot be evaluated as a video inference result")
        clips[key] = row
    return clips, metadata


def _verified_path(root: Path, relative: str, expected_hash: str, description: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or digest(path) != expected_hash
    ):
        raise ValueError(f"{description} SHA-256 does not match manifest")
    return path


def validate_source_dimensions(
    truth: PoseGroundTruth,
    timeline: AnalysisTimeline,
    *,
    max_difference: int = 1,
) -> dict[str, Any] | None:
    """Declare a known one-pixel Penn metadata discrepancy without rescaling labels.

    Some distributed MAT files declare width 481 although their original JPEG
    is width 480. Larger disagreement has no established coordinate mapping and
    must fail. This tolerance is a schema assumption, never learned on scores.
    """
    if max_difference not in (0, 1):
        raise ValueError("Only strict or one-pixel metadata tolerance is supported")
    annotated = (truth.width, truth.height)
    source = (timeline.source_width, timeline.source_height)
    if annotated == source:
        return None
    if max(abs(a - b) for a, b in zip(annotated, source)) > max_difference:
        raise ValueError("Source canvas differs from original annotation dimensions")
    return {
        "annotation_dimensions_width_height": list(annotated),
        "decoded_source_dimensions_width_height": list(source),
        "handling": "within_one_pixel_metadata_tolerance; annotation_xy_not_rescaled",
    }


def run_evaluation(
    *,
    manifest: Path,
    data_root: Path,
    pose_cache: Path,
    output: Path,
    split: str = "val",
    annotation_origin: str = "both",
    min_confidence: float = 0.5,
    max_dimension_metadata_discrepancy: int = 1,
) -> dict[str, Any]:
    start = time.perf_counter()
    origins = ("zero", "one") if annotation_origin == "both" else (annotation_origin,)
    if any(origin not in {"zero", "one"} for origin in origins):
        raise ValueError("annotation_origin must be zero, one, or both")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = [
        row for row in rows if split == "all" or row.get("phase_split", row.get("split")) == split
    ]
    if not rows or len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("Evaluation manifest must contain unique clips in the requested split")
    cached, cache_metadata = _load_cache(pose_cache)
    config = AccuracyConfig(min_keypoint_confidence=min_confidence)
    results = {origin: [] for origin in origins}
    internal = {origin: [] for origin in origins}
    alternative_results = {origin: [] for origin in origins}
    alternative_internal = {origin: [] for origin in origins}
    missing = []
    verified = []
    dimension_discrepancies = []
    for row in rows:
        clip_id = row["clip_id"]
        _verified_path(data_root, row["media"], row["media_sha256"], f"{clip_id} media")
        label_path = _verified_path(
            data_root, row["label"], row["label_sha256"], f"{clip_id} label"
        )
        clip = cached.get(clip_id)
        if clip is not None and clip.get("media_sha256") != row["media_sha256"]:
            raise ValueError(f"{clip_id} cached pose belongs to different source media")
        if clip is None:
            missing.append(clip_id)
        # Prediction building accepts cache/video length/config only. Truth is
        # loaded afterwards and is used exclusively by the measurement code.
        predictions, timeline = build_predictions(clip, frames=row["frames"], config=config)
        for origin in origins:
            truth = load_ground_truth(label_path, annotation_origin=origin)
            if len(truth.xy) != row["frames"]:
                raise ValueError(f"{clip_id} GT frame count differs from original video manifest")
            if timeline is not None:
                discrepancy = validate_source_dimensions(
                    truth,
                    timeline,
                    max_difference=max_dimension_metadata_discrepancy,
                )
                if discrepancy is not None and origin == origins[0]:
                    dimension_discrepancies.append({"clip_id": clip_id, **discrepancy})
            summary, arrays = score_clip(truth, predictions)
            summary.update(
                clip_id=clip_id, view=row.get("view", "unknown"), cache_present=clip is not None
            )
            summary["label_convention"] = "as_documented_primary"
            results[origin].append(summary)
            internal[origin].append(arrays)
            alternative, alternate_arrays = score_clip(
                swap_ground_truth_label_convention(truth),
                predictions,
            )
            alternative.update(
                clip_id=clip_id,
                view=row.get("view", "unknown"),
                label_convention="fixed_all_bilateral_labels_swapped_sensitivity_only",
            )
            alternative_results[origin].append(alternative)
            alternative_internal[origin].append(alternate_arrays)
        verified.append(
            {
                "clip_id": clip_id,
                "media_sha256": row["media_sha256"],
                "label_sha256": row["label_sha256"],
                "canonical_media_sha256": row.get("canonical_media_sha256"),
                "source_jpeg_sequence_sha256": row.get("source_jpeg_sequence_sha256"),
            }
        )
    origin_results = {}
    for origin in origins:
        by_view = {}
        for view in sorted({clip["view"] for clip in results[origin]}):
            indices = [i for i, clip in enumerate(results[origin]) if clip["view"] == view]
            by_view[view] = aggregate_results(
                [results[origin][i] for i in indices], [internal[origin][i] for i in indices]
            )
        origin_results[origin] = {
            "label_convention": "as_documented_primary",
            "overall": aggregate_results(results[origin], internal[origin]),
            "by_view": by_view,
            "clips": results[origin],
            "fixed_global_bilateral_swap_sensitivity": {
                "label_convention": "fixed_all_bilateral_labels_swapped_sensitivity_only",
                "overall": aggregate_results(
                    alternative_results[origin],
                    alternative_internal[origin],
                ),
                "interpretation": (
                    "The same six left/right label pairs are swapped in every frame of "
                    "every clip, without inspecting predictions. This diagnoses convention "
                    "ambiguity and must not be reported as pose improvement."
                ),
            },
        }
    repo = Path(__file__).resolve().parents[1]
    code_paths = (
        Path(__file__).resolve(),
        repo / "app/pipeline/accuracy/refinement.py",
        repo / "app/pipeline/accuracy/config.py",
        repo / "app/services/analysis_timeline.py",
    )
    report = {
        "schema_version": POSE_EVALUATION_VERSION,
        "manifest_sha256": digest(manifest),
        "cache_metadata": cache_metadata,
        "split": split,
        "evaluation_role": "development_only_no_independent_test_claim",
        "annotation_origin_policy": annotation_origin,
        "coordinate_origin_verified_from_primary_docs": False,
        "max_dimension_metadata_discrepancy_pixels": max_dimension_metadata_discrepancy,
        "dimension_metadata_discrepancies": dimension_discrepancies,
        "coordinate_origin_note": (
            "Both source docs define positions/order but not an unambiguous exported zero/one "
            "pixel-origin contract; report both without selecting the better result."
        ),
        "primary_sources": PRIMARY_SOURCES,
        "joint_mapping": {name: i + 1 for i, name in enumerate(PENN_BODY_NAMES)},
        "alternative_fixed_bilateral_mapping": {
            name: (i ^ 1) + 1 for i, name in enumerate(PENN_BODY_NAMES)
        },
        "label_convention_policy": (
            "documented names are primary; one globally fixed bilateral permutation is "
            "reported separately as sensitivity, never selected per frame or by lower error"
        ),
        "intended_annotation_identity": "anatomical_per_author_VATIC_instructions",
        "distributed_MAT_column_identity_verified": False,
        "identity_convention_note": (
            "The author tool intends anatomical left/right. Strong global permutation "
            "sensitivity therefore calls for checking distributed MAT column semantics "
            "against the public joint-order documentation; it does not prove screen-side labels."
        ),
        "joint_mapping_index_convention": (
            "zero-based MAT columns; column 0 head is deliberately excluded"
        ),
        "coordinate_space": (
            "zero-origin original-source pixel centers, after declared crop/resize/mirror transform"
        ),
        "bbox_normalizer": (
            "per_clip_median_of_per_frame_max(xmax-xmin,ymax-ymin); "
            "not torso/head normalized literature PCK"
        ),
        "pck_denominator": (
            "all_visible_GT_joints_in_selected_manifest_including_missing_predictions"
        ),
        "error_denominator": "returned_predictions_on_visible_GT_only; Euclidean pixel distance",
        "residual_jitter_definition": (
            "norm(second_difference(prediction-GT)) on three consecutive original source frames "
            "with all GT visible and predictions returned"
        ),
        "assignment_diagnostic_definition": (
            "compare direct/swap summed ankle errors only on separated visible GT pairs; "
            "preference transitions are not verified anatomical identity-switch labels"
        ),
        "refinement_config": config.as_dict(),
        "refinement_config_sha256": config.fingerprint,
        "code_sha256": {str(path.relative_to(repo)): digest(path) for path in code_paths},
        "manifest_clips": len(rows),
        "cache_present_clips": len(rows) - len(missing),
        "missing_cache_clips_counted_as_unavailable": missing,
        "verified_media_and_labels": verified,
        "origin_results": origin_results,
        "elapsed_seconds": time.perf_counter() - start,
        "limitations": [
            "Pixel origin is not established; the two declared coordinate assumptions are "
            "sensitivity analysis, not two model experiments.",
            "Original Penn MAT dimensions can differ by one pixel from decoded JPEGs; "
            "accepted discrepancies are recorded and annotation XY is kept unchanged.",
            "Conditional localization MAE or jitter can decrease by abstaining; inspect "
            "all-visible PCK, coverage, and paired identical points together.",
            "GT ankle matching preference can reflect annotation identity ambiguity or gross "
            "localization error; it is not an independent anatomical identity proof.",
            "The fixed bilateral-label sensitivity is a data-convention analysis, "
            "not a new pose model, correction, or selected best result.",
            "Residual second differences contain annotation noise and are not a physical "
            "acceleration measurement.",
            "Pose accuracy on inspected validation clips cannot establish unseen-athlete "
            "or event-timing accuracy.",
            "Head/nose, bat endpoints, 3D rotation and physical time metrics "
            "are not measured here.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--pose-cache",
        type=Path,
        required=True,
        help="JSON cache or incremental per-clip cache directory",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="val")
    parser.add_argument("--annotation-origin", choices=("zero", "one", "both"), default="both")
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument(
        "--max-dimension-metadata-discrepancy",
        type=int,
        choices=(0, 1),
        default=1,
        help="Allow only the documented one-pixel MAT/JPEG dimension mismatch; 0 is strict",
    )
    args = parser.parse_args(argv)
    result = run_evaluation(
        manifest=args.manifest,
        data_root=args.data_root,
        pose_cache=args.pose_cache,
        output=args.output,
        split=args.split,
        annotation_origin=args.annotation_origin,
        min_confidence=args.min_confidence,
        max_dimension_metadata_discrepancy=args.max_dimension_metadata_discrepancy,
    )
    rows = []
    for origin, report in result["origin_results"].items():
        for convention, summary in (
            ("as_documented_primary", report["overall"]),
            (
                "fixed_global_bilateral_swap_sensitivity",
                report["fixed_global_bilateral_swap_sensitivity"]["overall"],
            ),
        ):
            for method, metrics in summary["methods"].items():
                rows.append(
                    {
                        "origin": origin,
                        "label_convention": convention,
                        "method": method,
                        "visible_labels": metrics["visible_labels"],
                        "returned": metrics["returned"],
                        "coverage": metrics["coverage"],
                        "mean_localization_error_px_on_returned": metrics[
                            "localization_error_pixels_on_returned"
                        ]["mean"],
                        "pck_all_visible": metrics["pck_all_visible"],
                    }
                )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "manifest_clips": result["manifest_clips"],
                "cache_present_clips": result["cache_present_clips"],
                "summary": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
