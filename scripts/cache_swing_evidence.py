"""Cache production pose/bat evidence and a frozen legacy prediction per video.

No annotations enter inference. Labels remain in the separate manifest used by
training/evaluation. Raw videos/pose caches stay local and must not be published
without the required data permissions. Resume checks content and pipeline hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2

from app.core.config import settings
from app.services.analysis_timeline import timeline_from_preprocessing
from app.services.video_normalizer import normalize_frames_for_analysis
from app.tasks import pipeline
from scripts.penn_impact_baseline import Prediction, decode_video, predict_normalized


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def extractor_fingerprint(
    *, target_fps: float | None = 30.0, batting_direction: str | None = None
) -> dict:
    """Record the actual extraction policy; None preserves all decoded frames."""
    root = Path(__file__).resolve().parents[1]
    # Content fingerprint, not merely HEAD: uncommitted implementation matters.
    paths = sorted((root / "app/pipeline").glob("*.py")) + [
        root / "app/__init__.py",
        root / "app/tasks/pipeline.py",
        root / "app/services/video_normalizer.py",
        root / "app/services/analysis_timeline.py",
        root / "app/models/pose.py",
        root / "app/models/bat.py",
        root / "scripts/cache_swing_evidence.py",
        root / "scripts/penn_impact_baseline.py",
    ]
    code = {str(p.relative_to(root)): digest(p) for p in paths}
    weights = sorted((Path.home() / ".cache/rtmlib").rglob("*.onnx"))
    packages = {}
    for name in (
        "numpy",
        "onnxruntime",
        "onnxruntime-gpu",
        "rtmlib",
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "code_sha256": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        "code_files": code,
        "pose_backend": settings.pose_backend,
        "rtmpose_mode": settings.rtmpose_mode,
        "rtmpose_backend": settings.rtmpose_inference_backend,
        "device": settings.rtmpose_device,
        "ORT_DISABLE_TELEMETRY": os.environ.get("ORT_DISABLE_TELEMETRY"),
        "model_sha256": {p.name: digest(p) for p in weights},
        "python": platform.python_version(),
        "packages": packages,
        "handedness": batting_direction or "unknown; existing baseline canonical right convention",
        "normalization_target_fps": target_fps,
    }


def extract_clip(
    path: Path,
    clip_id: str,
    *,
    verified_capture_fps: float | None = None,
    target_fps: float | None = 30.0,
    batting_direction: str | None = None,
) -> dict:
    started = time.perf_counter()
    frames, playback_fps = decode_video(path)
    normalized = normalize_frames_for_analysis(
        frames,
        source_fps=playback_fps,
        target_fps=playback_fps if target_fps is None else target_fps,
    )
    analysis_frames = normalized.frames
    if batting_direction == "left":
        analysis_frames = [cv2.flip(frame, 1) for frame in analysis_frames]
    temporary = pipeline._save_frames_to_temp_dir(analysis_frames)
    preprocessing = {
        "frames_dir": temporary,
        "fps": normalized.fps,
        "video_width": normalized.video_width,
        "video_height": normalized.video_height,
        "frame_count": len(normalized.frames),
        "original_video_width": normalized.original_width,
        "original_video_height": normalized.original_height,
        "original_frame_count": len(frames),
        "normalization_crop_box": normalized.crop_box,
        "source_frame_indices": normalized.sampled_frame_indices,
        "verified_capture_fps": verified_capture_fps,
        # For AVI JPEG packaging this is playback time only, not capture time.
        "presentation_timestamps_seconds": None,
        "flip_horizontal": batting_direction == "left",
    }
    evidence: dict = {}
    try:
        try:
            legacy = asdict(predict_normalized(
                clip_id,
                preprocessing,
                normalized.sampled_frame_indices,
                len(frames),
                evidence_sink=evidence,
                batting_direction=batting_direction or "right",
            ))
        except Exception as exc:
            pose_evidence = evidence.get("pose_result", {})
            raw_evidence = pose_evidence.get(
                "raw_pose_sequence", pose_evidence.get("pose_sequence", [])
            )
            bat_evidence = evidence.get("bat_result", {}).get("bat_trajectory", {})
            if not any(row.get("keypoints") for row in raw_evidence) and not bat_evidence.get(
                "detections"
            ):
                # Missing backends or failures before any observations remain
                # extraction errors. Do not disguise them as completed runs.
                raise
            legacy = asdict(Prediction(
                decoded_frames=len(frames),
                reason=f"Legacy prediction unavailable: {type(exc).__name__}: {exc}",
                diagnostics={"inference_evidence_retained": True},
            ))
            legacy.update(status="unavailable", failure_type=type(exc).__name__)
    finally:
        shutil.rmtree(temporary)
    pose = evidence.get("pose_result", {})
    raw = pose.get("raw_pose_sequence", pose.get("pose_sequence", []))
    timeline = timeline_from_preprocessing(preprocessing)
    return {
        "clip_id": clip_id,
        "batting_direction": batting_direction,
        "video_width": normalized.video_width,
        "video_height": normalized.video_height,
        "source_frame_indices": [timeline.source_frame(p["frame_index"]) for p in raw],
        "pose_sequence": raw,
        "raw_pose_sequence": raw,
        "legacy_pose_sequence": pose.get("pose_sequence", []),
        "pose_backend": pose.get("pose_backend"),
        "pose_label_transform": pose.get("pose_label_transform", "none"),
        "pose_quality": pose.get("pose_quality"),
        "timeline": timeline.to_dict(),
        "bat_result": evidence.get("bat_result", {}),
        "legacy_phases": evidence.get("legacy_phases", {}),
        "legacy_prediction": legacy,
        "playback_fps": playback_fps,
        "verified_capture_fps": verified_capture_fps,
        "elapsed_seconds": time.perf_counter() - started,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Local cache directory")
    parser.add_argument("--split", choices=["all", "train", "val"], default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    rows = [
        row
        for row in rows
        if row.get("phase_status") == "matched"
        and (args.split == "all" or row.get("phase_split") == args.split)
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    # Resolve model downloads once before calculating the fingerprint.
    if settings.pose_backend == "rtmpose":
        from app.pipeline.pose_backend import create_pose_estimator

        model = create_pose_estimator(min_confidence=0.3, backend="rtmpose")
        model.close()
    fingerprint = extractor_fingerprint()
    errors, clips = [], []
    for index, row in enumerate(rows, 1):
        clip_id = row["clip_id"]
        if not isinstance(clip_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", clip_id
        ):
            raise ValueError("clip_id must be a safe alphanumeric filename component")
        target = args.output / f"{clip_id}.json"
        try:
            media = (args.data_root / row["media"]).resolve()
            media.relative_to(args.data_root.resolve())  # reject path traversal
            if digest(media) != row["media_sha256"]:
                raise ValueError("Media SHA-256 differs from manifest")
            cached = (
                json.loads(target.read_text()) if target.exists() and not args.overwrite else None
            )
            if cached and not args.overwrite:
                if (
                    cached.get("extractor") != fingerprint
                    or cached.get("media_sha256") != row["media_sha256"]
                    or cached.get("verified_capture_fps") != row.get("source_fps")
                    or cached.get("legacy_prediction", {}).get("decoded_frames") != row["frames"]
                ):
                    raise ValueError("Stale cache; choose a new directory or --overwrite")
                clip = cached
            else:
                clip = extract_clip(media, clip_id, verified_capture_fps=row.get("source_fps"))
                if clip["legacy_prediction"]["decoded_frames"] != row["frames"]:
                    raise ValueError("Decoded frame count differs from manifest")
                clip.update(
                    media_sha256=row["media_sha256"],
                    extractor=fingerprint,
                    canonical_media_sha256=row.get("canonical_media_sha256"),
                    source_jpeg_sequence_sha256=row.get("source_jpeg_sequence_sha256"),
                )
                write_json_atomic(target, clip)
            clips.append(clip)
            print(
                f"[{index}/{len(rows)}] {clip_id}: {len(clip['pose_sequence'])} poses, "
                f"legacy={clip['legacy_prediction']['frame']}, {clip['elapsed_seconds']:.2f}s",
                flush=True,
            )
        except Exception as exc:
            errors.append({"clip_id": clip_id, "error": str(exc)})
            print(f"[{index}/{len(rows)}] {clip_id}: ERROR {exc}", flush=True)
    preparation_path = args.data_root / "preparation.json"
    preparation = json.loads(preparation_path.read_text()) if preparation_path.exists() else {}
    git = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    write_json_atomic(
        args.output / "pose_cache.json",
        {
            "schema_version": 1,
            "feature_source": "predicted_pose",
            "extractor": fingerprint,
            "manifest_sha256": digest(args.manifest),
            "canonical_manifest_sha256": preparation.get("canonical_manifest_sha256"),
            "local_manifest_sha256": digest(args.manifest),
            "repository_head_at_extraction": git.stdout.strip() if git.returncode == 0 else None,
            "clips": clips,
            "errors": errors,
        },
    )
    print(f"Cached {len(clips)}/{len(rows)} clips; errors={len(errors)}", flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
