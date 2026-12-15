"""Replay the frozen seven-clip relative-load experiment from RTMPose caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from app.tasks import pipeline
from scripts import relative_load_experiment as experiment

DATASET = Path("datasets/penn_action_baseball")
LOAD_TIMING = DATASET / "pilot/admin/load_timing"


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pose_sha256(data: list) -> str:
    packed = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode()).hexdigest()


def relative_wrist_evidence(classifier, poses: list, frame: int, value: float | None) -> dict:
    evidence = {"value": value, "threshold": classifier.hand_backward_threshold}
    trio = poses[frame - 1:frame + 2]
    if len(trio) != 3 or len({pose.person_id for pose in trio}) != 1:
        return {**evidence, "reason": "missing_three_consecutive_same_person_frames"}
    front = classifier._front_ankle
    rear = classifier._back_hip.replace("_hip", "_ankle")
    names = (classifier._power_wrist, "left_shoulder", "right_shoulder", front, rear)
    coordinates = [[experiment._observed_x(pose, name) for name in names] for pose in trio]
    missing = {
        str(pose.frame_index): [name for name, x in zip(names, samples, strict=True) if x is None]
        for pose, samples in zip(trio, coordinates, strict=True)
        if None in samples
    }
    if missing:
        return {**evidence, "reason": "required_landmark_not_directly_observed", "missing": missing}
    separations = [(back - lead) * classifier.x_scale for _, _, _, lead, back in coordinates]
    low, high = min(separations), max(separations)
    ankle_threshold = classifier.ankle_stabilize_threshold
    evidence.update(
        three_source_frames=[pose.frame_index for pose in trio],
        rear_minus_front_ankle_x=separations,
        ankle_separation_range=high - low,
        ankle_threshold=ankle_threshold,
    )
    if high - low > ankle_threshold:
        return {**evidence, "reason": "ankle_separation_unstable"}
    if low > ankle_threshold:
        rear_direction = 1
    elif high < -ankle_threshold:
        rear_direction = -1
    else:
        return {**evidence, "reason": "rear_direction_ambiguous"}
    relative = [wrist - (left + right) / 2 for wrist, left, right, _, _ in coordinates]
    evidence["rearward_wrist_steps"] = [
        (after - before) * classifier.x_scale * rear_direction
        for before, after in zip(relative, relative[1:])
    ]
    if value is None:
        if min(evidence["rearward_wrist_steps"]) > 0:
            raise ValueError("Relative wrist diagnostics disagree with experiment")
        return {**evidence, "reason": "rearward_wrist_motion_not_sustained"}
    return {
        **evidence,
        "reason": "wrist_crossed_threshold" if value > classifier.hand_backward_threshold
        else "relative_wrist_below_or_at_threshold",
    }


def candidate_diagnostics(poses: list, prior: dict, candidate: int | None) -> dict:
    size = prior["classifier_frame_size"]
    classifier = experiment._RelativeWristClassifier(
        batting_direction=prior["batting_direction"],
        video_width=size["width"], video_height=size["height"],
    )
    hips = classifier._compute_hip_backward_signal(poses)
    wrists = classifier._compute_hand_backward_signal(poses)
    crossings = []
    for frame, (hip, wrist) in enumerate(zip(hips, wrists, strict=True), start=1):
        triggers = [
            name for name, value, threshold in (
                ("hip", hip, classifier.hip_backward_threshold),
                ("relative_wrist", wrist, classifier.hand_backward_threshold),
            ) if value is not None and value > threshold
        ]
        if triggers:
            crossings.append((frame, triggers))
    first_frame, first_triggers = crossings[0] if crossings else (None, [])
    if first_frame != candidate:
        raise ValueError(f"{prior['clip_id']}: candidate diagnostics disagree with compare")

    def evidence(frame: int | None) -> dict | None:
        if frame is None:
            return None
        return {
            "frame": frame,
            "hip": {"value": hips[frame - 1], "threshold": classifier.hip_backward_threshold},
            "relative_wrist": relative_wrist_evidence(classifier, poses, frame, wrists[frame - 1]),
        }

    return {
        "at_baseline_frame": evidence(prior["load_frame"]),
        "at_candidate_frame": evidence(candidate),
        "first_crossing_sources": first_triggers,
        "qualifying_interval_count": len(crossings),
        "reason": "first_candidate_threshold_crossing" if crossings else "no_threshold_crossing",
    }


def replay(pilot_path: Path, holdout_path: Path) -> dict:
    aliases = read_json(LOAD_TIMING / "protocol.json")["aliases"]
    frozen = read_json(LOAD_TIMING / "classifier.json")
    if len(aliases) != 7 or aliases != {alias: row["clip_id"] for alias, row in frozen.items()}:
        raise ValueError("Expected seven matching protocol and classifier aliases")
    pilot = read_json(pilot_path)
    holdout = {row["clip_id"]: row for row in read_json(holdout_path)["clips"]}
    experiment_path = Path(experiment.__file__).resolve()
    experiment_hash = file_sha256(experiment_path)
    classifier_hash = file_sha256(Path("app/pipeline/swing_classifier.py"))
    rows = {}
    for alias, clip_id in aliases.items():
        prior = frozen[alias]
        if prior["cohort"] == "pilot_discovery":
            if (
                pilot["clip"]["clip_id"] != clip_id
                or pilot["prior"]["batting_direction"] != prior["batting_direction"]
                or prior["mirrored_for_inference"]
                or pilot["pose"]["pose_backend"] != "rtmpose"
            ):
                raise ValueError(f"{alias}: pilot cache metadata differs")
            data = pilot["pose"]["pose_sequence"]
        else:
            entry = holdout[clip_id]
            for key in ("media_sha256", "batting_direction", "mirrored_for_inference"):
                if entry[key] != prior[key]:
                    raise ValueError(f"{alias}: holdout cache {key} differs")
            data = entry["pose_sequence"]
        if (
            classifier_hash != prior["classifier_sha256"]
            or file_sha256(DATASET / prior["media"]) != prior["media_sha256"]
            or pose_sha256(data) != prior["pose_sha256"]
        ):
            raise ValueError(f"{alias}: frozen classifier, AVI or pose hash differs")
        poses = pipeline._deserialize_pose_sequence(data)
        if [pose.frame_index for pose in poses] != list(range(prior["frame_count"])):
            raise ValueError(f"{alias}: cached frame indices differ from the frozen AVI timeline")
        size = prior["classifier_frame_size"]
        outcome = experiment.compare(
            poses, prior["batting_direction"], size["width"], size["height"]
        )
        baseline, candidate = outcome["baseline_frame"], outcome["candidate_frame"]
        if baseline != prior["load_frame"]:
            raise ValueError(f"{alias}: baseline {baseline!r}, expected {prior['load_frame']!r}")
        for frame in (baseline, candidate):
            if frame is not None and (type(frame) is not int or not 0 <= frame < len(poses)):
                raise ValueError(f"{alias}: invalid result frame {frame!r}")
        if pose_sha256(pipeline._serialize_dataclass(poses)) != prior["pose_sha256"]:
            raise ValueError(f"{alias}: compare changed the cached poses")
        rows[alias] = {
            **{key: prior[key] for key in (
                "clip_id", "cohort", "media", "media_sha256", "pose_sha256", "classifier_sha256",
                "frame_count", "batting_direction", "mirrored_for_inference", "coordinate_space",
                "classifier_frame_size", "analysis_frame_size", "analysis_crop_box_xywh",
            )},
            "experiment_sha256": experiment_hash,
            "baseline_frame": baseline,
            "candidate_frame": candidate,
            "baseline_reproduced": True,
            "candidate_delta_frames": (
                candidate - baseline if candidate is not None and baseline is not None else None
            ),
            "candidate_diagnostics": candidate_diagnostics(poses, prior, candidate),
        }
    if file_sha256(experiment_path) != experiment_hash:
        raise RuntimeError("Experiment source changed during replay")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-cache", type=Path, required=True)
    parser.add_argument("--holdout-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=LOAD_TIMING / "relative_predictions.json")
    args = parser.parse_args()
    rows = replay(args.pilot_cache, args.holdout_cache)
    report = json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report)
    for alias, row in rows.items():
        print(f"{alias} {row['clip_id']}: {row['baseline_frame']} -> {row['candidate_frame']}")


if __name__ == "__main__":
    main()
