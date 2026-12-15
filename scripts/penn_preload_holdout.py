"""Run the Penn preload comparison in two steps so pose inference can be replayed."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.core.config import settings
from app.services.video_normalizer import normalize_frames_for_analysis
from app.tasks import pipeline
from scripts.penn_impact_baseline import decode_video

DATASET = Path("datasets/penn_action_baseball")
MANIFEST = DATASET / "manifest.jsonl"
PILOT = DATASET / "pilot/blind/clips.jsonl"
PILOT_PRELOAD = DATASET / "pilot/admin/preload_pilot.json"
KNOWN_PILOT_SCENE_IDS = {"0207", "0208", "0227"}
RANK_PREFIX = "penn-preload-holdout-v1:"
SAMPLES_PER_VIEW = 6
RESULT_KEYS = ("baseline_window", "candidate_window", "baseline_frame", "candidate_frame")
# Visual stance assumptions from the original frames at 15/40/60/80% of each clip.
VISUAL_BATTING_DIRECTIONS = {
    "0190": "right", "0191": "right", "0201": "left", "0206": "right",
    "0214": "right", "0221": "left", "0226": "left", "0229": "left",
    "0249": "left", "0255": "left", "0300": "right", "0310": "right",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_clips(manifest: bytes, pilot: bytes) -> dict:
    pilot_ids = {json.loads(line)["clip_id"] for line in pilot.splitlines() if line.strip()}
    if len(pilot_ids) != 10:
        raise ValueError("Expected ten distinct pilot clip IDs")
    rows = [json.loads(line) for line in manifest.splitlines() if line.strip()]
    pilot_hashes = {row["media_sha256"] for row in rows if row["clip_id"] in pilot_ids}
    excluded_ids = pilot_ids | KNOWN_PILOT_SCENE_IDS
    selected = []
    eligible_by_view = {}
    for view in ("left", "right"):
        eligible = [
            row for row in rows
            if row["action"] == "baseball_swing"
            and row.get("phase_split") == "val"
            and row["view"] == view
            and row["clip_id"] not in excluded_ids
            and row["media_sha256"] not in pilot_hashes
        ]
        eligible_by_view[view] = len(eligible)
        ranked = sorted(eligible, key=lambda row: (
            sha256((RANK_PREFIX + row["clip_id"]).encode()), row["clip_id"],
        ))
        selected.extend(ranked[:SAMPLES_PER_VIEW])
    keys = ("clip_id", "media", "media_sha256", "view", "frames")
    clips = [{key: row[key] for key in keys} for row in sorted(
        selected, key=lambda row: row["clip_id"
        ]
    )]
    if (
        len(clips) != 2 * SAMPLES_PER_VIEW
        or len({clip["media_sha256"] for clip in clips}) != len(clips)
        or {clip["clip_id"] for clip in clips} != VISUAL_BATTING_DIRECTIONS.keys()
    ):
        raise ValueError("Unexpected selection or missing visual batting-direction assumptions")
    return {
        "rules": {
            "action": "baseball_swing",
            "phase_split": "val",
            "eligible_by_view": eligible_by_view,
            "per_view": SAMPLES_PER_VIEW,
            "rank": "ascending hex SHA-256 of UTF-8(prefix + clip_id), ties by clip_id",
            "rank_prefix": RANK_PREFIX,
            "excluded_pilot_ids": sorted(pilot_ids),
            "excluded_known_pilot_scene_ids": sorted(KNOWN_PILOT_SCENE_IDS),
            "exclude_pilot_media_sha256": True,
        },
        "manifest_sha256": sha256(manifest),
        "pilot_list_sha256": sha256(pilot),
        "clips": clips,
    }


def infer_clip(clip: dict) -> dict:
    clip_id = clip["clip_id"]
    handedness = VISUAL_BATTING_DIRECTIONS[clip_id]
    path = DATASET / clip["media"]
    if file_sha256(path) != clip["media_sha256"]:
        raise ValueError(f"{clip_id} AVI SHA-256 differs from the manifest")
    frames, fps = decode_video(path)
    if len(frames) != clip["frames"] or fps != 30:
        raise ValueError(f"{clip_id} has unexpected AVI frame count or playback FPS")
    normalized = normalize_frames_for_analysis(frames, source_fps=fps)
    if normalized.sampled_frame_indices != list(range(len(frames))):
        raise ValueError(f"{clip_id} analysis timeline differs from source AVI")
    mirrored = handedness == "left"
    model_frames = (
        [cv2.flip(frame, 1) for frame in normalized.frames] if mirrored else normalized.frames
    )
    frames_dir = pipeline._save_frames_to_temp_dir(model_frames)
    try:
        result = pipeline._run_pose_estimation(clip_id, {
            "frames_dir": frames_dir,
            "fps": normalized.fps,
            "video_width": normalized.video_width,
            "video_height": normalized.video_height,
        })
    finally:
        shutil.rmtree(frames_dir)
    if (
        result.get("status") != "completed"
        or result.get("pose_backend") != "rtmpose"
        or not result.get("pose_sequence")
    ):
        raise RuntimeError(f"{clip_id} did not produce RTMPose poses: {result.get('error')}")
    return {
        **clip,
        "batting_direction": handedness,
        "handedness_basis": "visual assumption from stance, lead foot and follow-through",
        "handedness_review_frames": [
            int((len(frames) - 1) * fraction) for fraction in (0.15, 0.4, 0.6, 0.8)
        ],
        "mirrored_for_inference": mirrored,
        "fps": normalized.fps,
        "pose_quality": result["pose_quality"],
        "pose_backend_attempts": result["pose_backend_attempts"],
        "pose_sequence": result["pose_sequence"],
    }


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def infer(path: Path) -> None:
    configuration = (
        settings.pose_backend, settings.rtmpose_mode,
        settings.rtmpose_inference_backend, settings.rtmpose_device,
    )
    if configuration != ("rtmpose", "balanced", "onnxruntime", "cpu"):
        raise ValueError("Holdout requires RTMPose balanced with ONNX Runtime on CPU")
    selection = select_clips(MANIFEST.read_bytes(), PILOT.read_bytes())
    clips = []
    for i, clip in enumerate(selection["clips"], start=1):
        clips.append(infer_clip(clip))
        print(f"[{i}/{len(selection['clips'])}] RTMPose {clip['clip_id']}", flush=True)
    write_json(path, {
        "selection": selection,
        "inference": {
            "backend": configuration[0],
            "mode": configuration[1],
            "runtime": configuration[2],
            "device": configuration[3],
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            **{package: version(package) for package in ("rtmlib", "onnxruntime", "numpy")},
            "fps_basis": "30 FPS AVI playback used by both methods; source capture FPS unknown",
            "pipeline": "normalize_frames_for_analysis and _run_pose_estimation",
        },
        "clips": clips,
    })


def compare_cache(cache: Path, out: Path) -> None:
    source = Path("scripts/preload_stride_experiment.py")
    source_digest = file_sha256(source)

    from scripts import preload_stride_experiment

    payload = json.loads(cache.read_bytes())
    selection = select_clips(MANIFEST.read_bytes(), PILOT.read_bytes())
    expected = [clip["clip_id"] for clip in selection["clips"]]
    if selection != payload["selection"] or expected != [
        clip["clip_id"] for clip in payload["clips"]
    ]:
        raise ValueError("Pose cache does not match the holdout selection")
    rows = []
    for entry in payload["clips"]:
        clip = dict(entry)
        pose_data = clip.pop("pose_sequence")
        poses = pipeline._deserialize_pose_sequence(pose_data)
        clip["pose_sha256"] = sha256(
            json.dumps(pose_data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        )
        media = DATASET / clip["media"]
        if file_sha256(media) != clip["media_sha256"]:
            raise ValueError(f"{clip['clip_id']} AVI changed after pose inference")
        frames, fps = decode_video(media)
        height, width = frames[0].shape[:2]
        clip["frame_size"] = {"width": width, "height": height}
        normalized = normalize_frames_for_analysis(frames, source_fps=fps)
        clip["analysis_frame_size"] = {
            "width": normalized.video_width, "height": normalized.video_height,
        }
        clip["analysis_crop_box"] = normalized.crop_box
        clip["direct"] = checked_comparison(
            preload_stride_experiment.compare(poses, clip["fps"], clip["batting_direction"]), clip
        )
        # Use the same diagnostic control as preload_pilot.json. Scope the factory
        # substitution to the comparator in this offline process.
        classifier = partial(
            preload_stride_experiment.SwingPhaseClassifier,
            video_width=width,
            video_height=height,
        )
        with patch.object(preload_stride_experiment, "SwingPhaseClassifier", classifier):
            clip["aspect_matched"] = checked_comparison(
                preload_stride_experiment.compare(poses, clip["fps"], clip["batting_direction"]),
                clip,
            )
        rows.append(clip)
    if file_sha256(source) != source_digest:
        raise RuntimeError("Comparison source changed during the run. Replay the pose cache.")
    pilot_metadata = json.loads(PILOT_PRELOAD.read_bytes())["execution"]
    new_detections = review_targets(rows)
    write_json(out, {
        "schema_version": 1,
        "selection": selection,
        "inference": payload["inference"],
        "compare_source": {
            "path": str(source),
            "sha256": source_digest,
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dependency_sha256": {
                name: file_sha256(Path(name))
                for name in (
                    "app/models/pose.py", "app/pipeline/pose_tracker.py",
                    "app/pipeline/rtmpose_estimator.py", "app/pipeline/swing_classifier.py",
                    "app/pipeline/swing_evaluator.py", "app/services/video_normalizer.py",
                    "app/tasks/pipeline.py",
                )
            },
        },
        "protocol": {
            "direct": "compare(poses, fps, batting_direction); classifier uses width=height=1",
            "aspect_matched": (
                "same pose cache and compare call; inject raw AVI width and height into only "
                "the comparator's SwingPhaseClassifier factory inside this process"
            ),
            "pilot_metadata": {
                "path": str(PILOT_PRELOAD),
                "sha256": file_sha256(PILOT_PRELOAD),
                "direct_run": pilot_metadata["direct_run"],
                "aspect_matched_control": pilot_metadata["aspect_matched_control"],
            },
            "frame_indices": "zero-based source AVI; windows include both endpoints",
            "independence": "pilot clip IDs and known repeats excluded; athlete identity unknown",
            "reference_scope": "No foot-plant ground truth. Counts are outputs of each method.",
        },
        "summary": {
            "selected_clips": len(rows),
            "source_frames": sum(row["frames"] for row in rows),
            "direct": summarize(rows, "direct"),
            "aspect_matched": summarize(rows, "aspect_matched"),
            "aspect_changed_baseline_windows": sum(
                row["direct"]["baseline_window"] != row["aspect_matched"]["baseline_window"]
                for row in rows
            ),
            "aspect_changed_baseline_frames": sum(
                row["direct"]["baseline_frame"] != row["aspect_matched"]["baseline_frame"]
                for row in rows
            ),
        },
        "new_detection_review_targets": new_detections,
        "clips": rows,
    })


def checked_comparison(result: dict, clip: dict) -> dict:
    checked = {key: pipeline._serialize_dataclass(result[key]) for key in RESULT_KEYS}
    for arm in ("baseline", "candidate"):
        frame = checked[f"{arm}_frame"]
        window = checked[f"{arm}_window"]
        if window is not None and (
            len(window) != 2 or not 0 <= window[0] <= window[1] < clip["frames"]
        ):
            raise ValueError(f"{clip['clip_id']} has invalid {arm} window: {window!r}")
        if frame is not None and (
            type(frame) is not int or window is None or not window[0] <= frame <= window[1]
        ):
            raise ValueError(f"{clip['clip_id']} has invalid {arm} detection: {frame!r}")
    return checked


def summarize(clips: list[dict], mode: str) -> dict:
    comparisons = [clip[mode] for clip in clips]
    return {
        "baseline_windows": sum(row["baseline_window"] is not None for row in comparisons),
        "candidate_windows": sum(row["candidate_window"] is not None for row in comparisons),
        "baseline_detected": sum(row["baseline_frame"] is not None for row in comparisons),
        "candidate_detected": sum(row["candidate_frame"] is not None for row in comparisons),
        "candidate_only": sum(
            row["baseline_frame"] is None and row["candidate_frame"] is not None
            for row in comparisons
        ),
        "baseline_only": sum(
            row["baseline_frame"] is not None and row["candidate_frame"] is None
            for row in comparisons
        ),
        "changed_windows": sum(row["baseline_window"] != row["candidate_window"]
                               for row in comparisons),
        "changed_frames": sum(row["baseline_frame"] != row["candidate_frame"]
                              for row in comparisons),
    }


def review_targets(clips: list[dict]) -> list[dict]:
    targets = []
    for clip in clips:
        reasons_by_frame = {}
        for mode in ("direct", "aspect_matched"):
            comparison = clip[mode]
            frame = comparison["candidate_frame"]
            if comparison["baseline_frame"] is None and frame is not None:
                reasons_by_frame.setdefault(frame, []).append(f"{mode}_candidate_only")
        for arm in ("baseline", "candidate"):
            frame_key = f"{arm}_frame"
            frame = clip["aspect_matched"][frame_key]
            if clip["direct"][frame_key] is None and frame is not None:
                reasons_by_frame.setdefault(frame, []).append(f"aspect_only_{arm}")
        for frame, reasons in sorted(reasons_by_frame.items()):
            targets.append({"clip_id": clip["clip_id"], "frame": frame, "reasons": reasons})
    return targets


def render_review(result: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(result.read_bytes())
    rows = {row["clip_id"]: row for row in report["clips"]}
    for target in report["new_detection_review_targets"]:
        row = rows[target["clip_id"]]
        center = target["frame"]
        frames, _ = decode_video(DATASET / row["media"])
        first, last = max(0, center - 8), min(len(frames) - 1, center + 8)
        height, width = frames[0].shape[:2]
        label_height = 24
        columns = 4
        tile_height = height + label_height
        sheet = np.full(
            (((last - first + columns) // columns) * tile_height, columns * width, 3),
            24, dtype=np.uint8,
        )
        for index in range(first, last + 1):
            y = ((index - first) // columns) * tile_height
            x = ((index - first) % columns) * width
            sheet[y:y + height, x:x + width] = frames[index]
            text = f"{row['clip_id']} | {index}" + (" | returned" if index == center else "")
            cv2.putText(
                sheet, text, (x + 8, y + height + 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (230, 230, 230), 1, cv2.LINE_AA,
            )
        if not cv2.imwrite(str(out / f"{row['clip_id']}-{center}.png"), sheet):
            raise OSError(f"Could not write contact sheet for {row['clip_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inference = commands.add_parser("infer")
    inference.add_argument("cache", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("cache", type=Path)
    comparison.add_argument("output", type=Path)
    review = commands.add_parser("review")
    review.add_argument("result", type=Path)
    review.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "infer":
        infer(args.cache)
    elif args.command == "compare":
        compare_cache(args.cache, args.output)
    else:
        render_review(args.result, args.directory)


if __name__ == "__main__":
    main()
