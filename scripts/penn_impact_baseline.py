"""Evaluate MySwing impact timing on the Penn Action baseball validation split.

Run from the repository root with python -m scripts.penn_impact_baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np

from app.core.config import settings
from app.services.video_normalizer import normalize_frames_for_analysis
from app.tasks import pipeline

DEFAULT_MANIFEST = Path("datasets/penn_action_baseball/manifest.jsonl")
EXPECTED_VAL_CLIPS = 57
BATTING_DIRECTION = "right"
OBSERVED_BAT = "observed_bat"
POSE_WRIST = "pose_wrist"


@dataclass(frozen=True)
class Clip:
    clip_id: str
    media: str
    media_sha256: str
    frames: int
    phase_2_start: int


@dataclass(frozen=True)
class Prediction:
    decoded_frames: int
    frame: int | None = None
    source: str | None = None
    method: str | None = None
    confidence: float | None = None
    reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def validation_clips(manifest: bytes) -> list[Clip]:
    clips = []
    seen = set()
    for line_number, line in enumerate(manifest.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("phase_split") != "val":
            continue
        clip_id = row.get("clip_id")
        frames = row.get("frames")
        target = row.get("phase_2_start")
        digest = row.get("media_sha256")
        if (
            not isinstance(clip_id, str)
            or not re.fullmatch(r"[0-9]{4}", clip_id)
            or clip_id in seen
            or row.get("action") != "baseball_swing"
            or row.get("phase_status") != "matched"
            or type(frames) is not int
            or row.get("phase_label_frames") != frames
            or type(target) is not int
            or not 0 <= target < frames
            or row.get("media") != f"media/{clip_id}.avi"
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"Invalid or duplicate val entry at manifest line {line_number}")
        seen.add(clip_id)
        clips.append(Clip(clip_id, row["media"], digest, frames, target))
    return sorted(clips, key=lambda clip: clip.clip_id)


def decode_video(path: Path) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {path.name}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            raise ValueError(f"No decodable frames in {path.name}")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid container FPS for {path.name}")
        return frames, fps
    finally:
        capture.release()


def predict_video(path: Path) -> Prediction:
    """Run the production video stages with no dataset annotations."""
    frames, fps = decode_video(path)
    normalized = normalize_frames_for_analysis(frames, source_fps=fps)
    frames_dir = pipeline._save_frames_to_temp_dir(normalized.frames)
    try:
        prediction = predict_normalized(
            path.stem,
            {
                "frames_dir": frames_dir,
                "fps": normalized.fps,
                "video_width": normalized.video_width,
                "video_height": normalized.video_height,
            },
            normalized.sampled_frame_indices,
            len(frames),
        )
    finally:
        shutil.rmtree(frames_dir)
    return prediction


def predict_normalized(
    clip_id: str,
    preprocessing: dict[str, Any],
    source_frames: list[int],
    decoded_frames: int,
    *,
    evidence_sink: dict[str, Any] | None = None,
    batting_direction: str = BATTING_DIRECTION,
) -> Prediction:
    pose = pipeline._run_pose_estimation(clip_id, preprocessing)
    if evidence_sink is not None:
        evidence_sink["pose_result"] = pose
    attempts = pose.get("pose_backend_attempts", [])
    diagnostics = {
        "pose_backend": pose.get("pose_backend"),
        "pose_backend_attempts": attempts,
        "analyzed_frames": len(source_frames),
        "analysis_fps": preprocessing["fps"],
    }
    if not pose.get("pose_sequence"):
        reason = pose.get("error", "No usable pose")
        if not any(
            attempt["available"] and attempt["inference_failure_count"] < len(source_frames)
            for attempt in attempts
        ):
            raise RuntimeError(f"Pose estimation failed: {reason}")
        return Prediction(decoded_frames, reason=reason, diagnostics=diagnostics)

    wrist = pipeline._run_wrist_bat_estimation(
        clip_id, pose, preprocessing, dominant_hand=batting_direction
    )
    if wrist.get("error"):
        diagnostics["wrist_estimation_error"] = wrist["error"]
    bat = pipeline._run_pose_constrained_bat_tracking(clip_id, pose, preprocessing, wrist)
    fps = preprocessing["fps"]
    width = preprocessing["video_width"]
    height = preprocessing["video_height"]
    phases = pipeline._run_swing_classification(
        clip_id, pose, bat, fps, batting_direction=batting_direction,
        video_width=width, video_height=height,
    )
    if evidence_sink is not None:
        evidence_sink.update(bat_result=bat, legacy_phases=phases)
    if phases["status"] != "completed":
        raise RuntimeError(f"Swing classification failed: {phases.get('error')}")
    diagnostics["bat_trajectory_method"] = bat.get("method")
    diagnostics["phase_source"] = phases.get("phase_source")
    evidence = phases.get("phase_evidence", {})
    diagnostics["observed_bat_lines"] = evidence.get("observed_non_predicted_bat_lines", 0)
    impact = phases["phases"].get("impact")
    if impact is not None:
        index = impact[0]
        if evidence.get("impact_support") == "tracked_body_motion":
            source = POSE_WRIST
            method = evidence["impact_method"]
            confidence = evidence["impact_confidence"]
        elif evidence.get("impact_support") == "detector_observed_bat":
            source = OBSERVED_BAT
            method = evidence["impact_method"]
            confidence = evidence["impact_confidence"]
        else:
            # A classifier impact phase is constructed from a rotation-to-impact
            # transition that requires detector-observed bat lines.
            transition = next(
                t for t in phases["transitions"]
                if t["to_phase"] == "impact" and t["frame_index"] == index
            )
            source = OBSERVED_BAT
            method = "rotation_to_impact_transition"
            confidence = transition["confidence"]
    else:
        # Match the final biomechanics anchor when classification abstains.
        trajectory = pipeline._deserialize_bat_trajectory(bat.get("bat_trajectory", {}))
        trajectory = pipeline._filter_bat_trajectory_to_swing_window(
            trajectory, phases.get("swing_window")
        )
        index, confidence, method = pipeline._estimate_impact_frame_from_bat_speed(
            trajectory, width, height
        )
        if index <= 0:
            return Prediction(
                decoded_frames,
                reason=f"No impact anchor: {method}",
                diagnostics=diagnostics,
            )
        source = OBSERVED_BAT
        method = f"biomechanics.{method}"

    if not 0 <= index < len(source_frames):
        raise ValueError(f"Impact frame {index} is outside the analysis timeline")
    return Prediction(
        decoded_frames, source_frames[index], source, method, confidence, diagnostics=diagnostics
    )


def evaluate_clip(root: Path, clip: Clip) -> dict[str, Any]:
    row = {
        **asdict(clip),
        "status": "error",
        "impact_frame": None,
        "impact_source": None,
        "impact_method": None,
        "impact_confidence": None,
        "signed_error_frames": None,
        "absolute_error_frames": None,
    }
    try:
        path = root / clip.media
        with path.open("rb") as media:
            if hashlib.file_digest(media, "sha256").hexdigest() != clip.media_sha256:
                raise ValueError("Media SHA-256 differs from manifest")
        prediction = predict_video(path)
        row["decoded_frames"] = prediction.decoded_frames
        row["diagnostics"] = prediction.diagnostics
        if prediction.decoded_frames != clip.frames:
            raise ValueError(f"Decoded {prediction.decoded_frames} of {clip.frames} frames")
        if prediction.frame is None:
            row.update(status="not_detected", reason=prediction.reason)
        else:
            error = prediction.frame - clip.phase_2_start
            row.update(
                status="detected",
                impact_frame=prediction.frame,
                impact_source=prediction.source,
                impact_method=prediction.method,
                impact_confidence=prediction.confidence,
                signed_error_frames=error,
                absolute_error_frames=abs(error),
            )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    detected = [row for row in rows if row["status"] == "detected"]
    total = len(rows)

    def metrics(scored: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "scored_clips": len(scored),
            "fraction_of_all_clips": len(scored) / total,
            "mean_signed_error_frames": mean(row["signed_error_frames"] for row in scored)
            if scored else None,
            "mae_frames": mean(row["absolute_error_frames"] for row in scored)
            if scored else None,
        }

    return {
        "total_clips": total,
        "total_reference_frames": sum(row["frames"] for row in rows),
        "detected_clips": len(detected),
        "not_detected_clips": sum(row["status"] == "not_detected" for row in rows),
        "error_clips": sum(row["status"] == "error" for row in rows),
        "overall": metrics(detected),
        "by_impact_source": {
            source: metrics([row for row in detected if row["impact_source"] == source])
            for source in (OBSERVED_BAT, POSE_WRIST)
        },
    }


def run_metadata(manifest: Path, manifest_bytes: bytes) -> dict[str, Any]:
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=False,
    )
    packages = {}
    for package in ("rtmlib", "onnxruntime", "mediapipe", "numpy"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "dataset": "Penn Action baseball_swing",
        "phase_split": "val",
        "reference": "phase_2_start (zero-based phase boundary; contact proxy)",
        "signed_error": "predicted frame - reference frame",
        "error_metric_denominator": "clips with an impact prediction in each group",
        "coverage_denominator": "all clips in phase_split=val",
        "manifest": manifest.name,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "myswing_git_head": git.stdout.strip() if git.returncode == 0 else None,
        "batting_direction": BATTING_DIRECTION,
        "batting_direction_source": "MySwing default; dataset has no batter handedness",
        "timing": "source AVI frame indices; container FPS used for inference",
        "primary_pose_backend": settings.pose_backend,
        "rtmpose_mode": settings.rtmpose_mode,
        "rtmpose_inference_backend": settings.rtmpose_inference_backend,
        "rtmpose_device": settings.rtmpose_device,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "packages": packages,
        },
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        delete=False,
    ) as target:
        temporary = Path(target.name)
        try:
            json.dump(report, target, indent=2, allow_nan=False)
            target.write("\n")
            target.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, help="Defaults to impact_baseline.json by manifest")
    args = parser.parse_args(argv)
    manifest_bytes = args.manifest.read_bytes()
    clips = validation_clips(manifest_bytes)
    if len(clips) != EXPECTED_VAL_CLIPS:
        parser.error(f"Expected {EXPECTED_VAL_CLIPS} validation clips, found {len(clips)}")
    output = args.output or args.manifest.with_name("impact_baseline.json")
    if output.suffix != ".json":
        parser.error("--output must be a .json file")
    rows = []
    for progress, clip in enumerate(clips, start=1):
        row = evaluate_clip(args.manifest.parent, clip)
        rows.append(row)
        detail = row.get("error") or row.get("reason") or row["impact_source"]
        print(f"[{progress}/{len(clips)}] {clip.clip_id}: {row['status']} ({detail})",
              file=sys.stderr, flush=True)
    summary = summarize(rows)
    write_report(output, {
        "schema_version": 1,
        "run": run_metadata(args.manifest, manifest_bytes),
        "summary": summary,
        "clips": rows,
    })
    print(json.dumps(summary, indent=2))
    return int(summary["error_clips"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
