"""Measure actual RTMPose image-mirror consistency without ground-truth labels.

Example, after preparing the local Penn data:
    python -m scripts.diagnose_pixel_mirror --data-root /local/penn \
        --samples 0168:0 0170:27 0200:20 --output /local/mirror-diagnostic.json

Sample frame numbers are zero-based source indices. Penn JPEG filenames are
one-based. The reference is original-image RTMPose output, not anatomical truth.
This runs the same default balanced/ONNX/CPU model on actual flipped pixels;
it is distinct from reflecting an existing coordinate array algebraically.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import re
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from app.models.pose import PoseResult

BODY_JOINT_NAMES = tuple(
    f"{side}_{joint}"
    for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
)
SCHEMA_VERSION = "myswing.pixel_mirror_diagnostic.v1"
MIN_COMMON_CONFIDENCE = 0.5


def parse_sample(value: str) -> tuple[str, int]:
    match = re.fullmatch(r"(\d{4}):(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("Samples must be CLIP:ZERO_BASED_FRAME, e.g. 0170:27")
    return match[1], int(match[2])


def opposite_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    raise ValueError(f"Expected a bilateral body-joint name, got {name!r}")


def distance_statistics(distances: Sequence[float]) -> dict[str, Any]:
    values = np.asarray(distances, dtype=float)
    return {
        "joint_count": len(values),
        "rms_euclidean_joint_distance_px": float(np.sqrt(np.mean(values**2)))
        if len(values)
        else None,
        "mean_euclidean_joint_distance_px": float(np.mean(values)) if len(values) else None,
        "median_euclidean_joint_distance_px": float(np.median(values)) if len(values) else None,
        "maximum_euclidean_joint_distance_px": float(np.max(values)) if len(values) else None,
    }


def _pixel_keypoints(pose: PoseResult, width: int, height: int) -> dict[str, dict]:
    points = {}
    for kp in pose.keypoints:
        if kp.name not in BODY_JOINT_NAMES:
            continue
        if kp.name in points:
            raise ValueError(f"Duplicate body joint {kp.name!r}")
        if not all(math.isfinite(value) for value in (kp.x, kp.y, kp.confidence)):
            continue
        points[kp.name] = {
            "xy": [float(kp.x * width), float(kp.y * height)],
            "confidence": float(kp.confidence),
        }
    return points


def compare_mirror_predictions(
    original_pose: PoseResult,
    mirrored_pose: PoseResult,
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Compare both hypotheses on identical finite and confidence cohorts.

    RTMPose normalized x is pixel_x/width. Undoing cv2.flip therefore uses
    width-1-pixel_x, not width-pixel_x. Missing joints never get zero error.
    """
    if min(width, height) <= 0:
        raise ValueError("Positive image dimensions are required")
    original = _pixel_keypoints(original_pose, width, height)
    mirrored = _pixel_keypoints(mirrored_pose, width, height)
    restored = {
        name: {**point, "xy": [(width - 1) - point["xy"][0], point["xy"][1]]}
        for name, point in mirrored.items()
    }
    same, swapped, same_qualified, swapped_qualified, details = [], [], [], [], []
    for name in BODY_JOINT_NAMES:
        opposite = opposite_name(name)
        if name not in original or name not in restored or opposite not in restored:
            continue
        point = np.asarray(original[name]["xy"])
        same_point = np.asarray(restored[name]["xy"])
        opposite_point = np.asarray(restored[opposite]["xy"])
        same_distance = float(np.linalg.norm(point - same_point))
        swapped_distance = float(np.linalg.norm(point - opposite_point))
        qualified = (
            min(
                original[name]["confidence"],
                restored[name]["confidence"],
                restored[opposite]["confidence"],
            )
            >= MIN_COMMON_CONFIDENCE
        )
        same.append(same_distance)
        swapped.append(swapped_distance)
        if qualified:
            same_qualified.append(same_distance)
            swapped_qualified.append(swapped_distance)
        details.append(
            {
                "joint": name,
                "original_xy_px": point.tolist(),
                "mirror_mapped_same_name_xy_px": same_point.tolist(),
                "mirror_mapped_swapped_name_xy_px": opposite_point.tolist(),
                "original_confidence": original[name]["confidence"],
                "mirror_same_confidence": restored[name]["confidence"],
                "mirror_swapped_confidence": restored[opposite]["confidence"],
                "common_confidence_eligible": qualified,
                "same_name_distance_px": same_distance,
                "swapped_name_distance_px": swapped_distance,
            }
        )
    compared = {point["joint"] for point in details}
    return {
        "requested_body_joint_count": len(BODY_JOINT_NAMES),
        "missing_common_joint_names": [name for name in BODY_JOINT_NAMES if name not in compared],
        "confidence_excluded_common_joint_names": [
            point["joint"] for point in details if not point["common_confidence_eligible"]
        ],
        "original_keypoints": original,
        "mirror_keypoints_in_mirrored_canvas": mirrored,
        "same_names_all_finite": distance_statistics(same),
        "swapped_names_all_finite": distance_statistics(swapped),
        "same_names_common_confidence_at_least_0_5": distance_statistics(same_qualified),
        "swapped_names_common_confidence_at_least_0_5": distance_statistics(swapped_qualified),
        "joint_details": details,
    }


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_metadata(estimator: Any) -> list[dict]:
    result = []
    for kind, model in (
        ("detector", estimator._solution.det_model),
        ("pose", estimator._solution.pose_model),
    ):
        path = Path(model.onnx_model)
        options = model.session.get_session_options()
        result.append(
            {
                "kind": kind,
                "file": path.name,
                "sha256": _digest(path),
                "providers": model.session.get_providers(),
                "intra_op_threads": options.intra_op_num_threads,
                "inter_op_threads": options.inter_op_num_threads,
                "execution_mode": str(options.execution_mode),
                "graph_optimization": str(options.graph_optimization_level),
            }
        )
    return result


def run_diagnostic(
    *, data_root: Path, samples: Sequence[tuple[str, int]], output: Path
) -> dict[str, Any]:
    """Run actual image pairs, resetting tracking before both inferences.

    Models are re-created/released per pair to reproduce the original diagnostic
    exactly. No production monkeypatch, GT annotation, or threshold fitting is
    involved. The model's ordinary returned-point confidence gate is unchanged.
    """
    import onnxruntime as ort

    from app.pipeline.rtmpose_estimator import RTMPoseEstimator

    if not samples or len(set(samples)) != len(samples):
        raise ValueError("Supply distinct, nonempty source-frame samples")
    images = []
    for clip_id, source_frame in samples:
        if not re.fullmatch(r"\d{4}", clip_id) or type(source_frame) is not int or source_frame < 0:
            raise ValueError("Samples require a four-digit clip ID and nonnegative source frame")
        path = data_root / "frames" / clip_id / f"{source_frame + 1:06}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode original source JPEG: {path}")
        images.append((clip_id, source_frame, path, image))
    rows = []
    model_metadata = None
    confidence_gate = None
    for clip_id, source_frame, path, image in images:
        height, width = image.shape[:2]
        estimator = RTMPoseEstimator(mode="balanced", inference_backend="onnxruntime", device="cpu")
        try:
            if not estimator.is_available:
                raise RuntimeError("RTMPose is unavailable; install the project's rtmpose extra")
            current_models = _model_metadata(estimator)
            if model_metadata is not None and current_models != model_metadata:
                raise ValueError("Model content/settings changed between diagnostic pairs")
            model_metadata = current_models
            confidence_gate = estimator.min_confidence
            poses, bboxes, elapsed = [], [], []
            for canvas in (image, cv2.flip(image, 1)):
                estimator._previous_bbox = None
                started = time.perf_counter()
                poses.append(estimator.process_frame(canvas, frame_index=source_frame))
                elapsed.append(time.perf_counter() - started)
                bboxes.append(
                    estimator._previous_bbox.tolist()
                    if estimator._previous_bbox is not None
                    else None
                )
            comparison = compare_mirror_predictions(poses[0], poses[1], width=width, height=height)
            row = {
                "clip_id": clip_id,
                "source_frame": source_frame,
                "source_jpeg": str(path.resolve()),
                "source_jpeg_sha256": _digest(path),
                "width": width,
                "height": height,
                "runtimes_seconds_original_mirror": elapsed,
                "bbox_xyxy_original_mirror": bboxes,
                "original_raw_pose": asdict(poses[0]),
                "mirrored_raw_pose": asdict(poses[1]),
                **comparison,
            }
            rows.append(row)
            print(
                json.dumps(
                    {
                        key: row[key]
                        for key in (
                            "clip_id",
                            "source_frame",
                            "same_names_common_confidence_at_least_0_5",
                            "swapped_names_common_confidence_at_least_0_5",
                        )
                    }
                ),
                flush=True,
            )
        finally:
            del estimator
            gc.collect()
    pooled = {key: [] for key in ("same_all", "swapped_all", "same_common", "swapped_common")}
    for row in rows:
        for point in row["joint_details"]:
            pooled["same_all"].append(point["same_name_distance_px"])
            pooled["swapped_all"].append(point["swapped_name_distance_px"])
            if point["common_confidence_eligible"]:
                pooled["same_common"].append(point["same_name_distance_px"])
                pooled["swapped_common"].append(point["swapped_name_distance_px"])
    report = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "real_pixel_mirror_equivariance_not_anatomical_ground_truth",
        "script_sha256": _digest(Path(__file__)),
        "model_metadata": model_metadata,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnxruntime": ort.__version__,
        "rtmlib": version("rtmlib"),
        "pixel_transform": "cv2.flip(image,1); restore x=(width-1)-x_mirrored; preserve y",
        "identity_reset_before_each_inference": True,
        "new_estimator_per_pair": True,
        "default_returned_keypoint_confidence_gate": confidence_gate,
        "joint_names": list(BODY_JOINT_NAMES),
        "confidence_comparison": (
            "same joint cohort requires original, mirrored same-name, "
            "mirrored opposite-name all >=0.5"
        ),
        "pooled": {key: distance_statistics(values) for key, values in pooled.items()},
        "clips": rows,
        "limitations": [
            "Selected images only; not a statistical accuracy evaluation.",
            "No ground-truth keypoints or event labels are used.",
            "Named-joint consistency references original-image detector output, "
            "not verified anatomical truth.",
            "Missing or low-confidence points are explicitly excluded, "
            "never counted as zero error.",
            "Detector/crop/preprocessing errors contribute along with pose-model equivariance.",
            "Actual image+detector equivariance is distinct from algebraic "
            "coordinate-reflection invariance.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared local Penn root")
    parser.add_argument("--samples", type=parse_sample, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Local diagnostic JSON")
    args = parser.parse_args(argv)
    report = run_diagnostic(data_root=args.data_root, samples=args.samples, output=args.output)
    print(json.dumps({"output": str(args.output), "pooled": report["pooled"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
