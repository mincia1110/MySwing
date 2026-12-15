"""Replay all eight load conditions on the seven frozen Penn RTMPose inputs.

Run from the repository root with python -m scripts.run_load_ablation.
Use --output with a new path to replay without overwriting the saved report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.tasks import pipeline
from scripts.run_relative_load import DATASET, LOAD_TIMING, file_sha256, pose_sha256, read_json

ARMS = tuple(f"{index:03b}" for index in range(8))
FIELDS = ("frame", "source", "wrist_frame")


def replay(pilot_path: Path, holdout_path: Path) -> dict:
    from scripts import load_ablation

    protocol = read_json(LOAD_TIMING / "protocol.json")["aliases"]
    frozen = read_json(LOAD_TIMING / "classifier.json")
    relative = read_json(LOAD_TIMING / "relative_predictions.json")
    if (
        len(protocol) != 7
        or protocol != {alias: row["clip_id"] for alias, row in frozen.items()}
        or protocol != {alias: row["clip_id"] for alias, row in relative.items()}
    ):
        raise ValueError("The protocol and prior results must agree on all seven aliases")
    pilot = read_json(pilot_path)
    holdout = {row["clip_id"]: row for row in read_json(holdout_path)["clips"]}
    classifier_hash = file_sha256(Path("app/pipeline/swing_classifier.py"))
    ablation_path = Path(load_ablation.__file__)
    ablation_hash = file_sha256(ablation_path)
    rows = {}
    for alias, clip_id in protocol.items():
        prior = frozen[alias]
        reference = relative[alias]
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
        for key in (
            "media_sha256", "pose_sha256", "classifier_sha256",
            "batting_direction", "classifier_frame_size", "mirrored_for_inference",
        ):
            if reference[key] != prior[key]:
                raise ValueError(f"{alias}: relative experiment {key} differs")
        if (
            classifier_hash != prior["classifier_sha256"]
            or file_sha256(DATASET / prior["media"]) != prior["media_sha256"]
            or pose_sha256(data) != prior["pose_sha256"]
            or reference["baseline_frame"] != prior["load_frame"]
        ):
            raise ValueError(f"{alias}: frozen classifier, AVI, pose or baseline differs")
        poses = pipeline._deserialize_pose_sequence(data)
        if [pose.frame_index for pose in poses] != list(range(prior["frame_count"])):
            raise ValueError(f"{alias}: cached poses differ from the frozen AVI timeline")
        size = prior["classifier_frame_size"]
        result = load_ablation.evaluate(
            poses, prior["batting_direction"], size["width"], size["height"]
        )
        if result.keys() != set(ARMS):
            raise ValueError(f"{alias}: expected exactly the eight arms {ARMS}")
        arms = {}
        for arm in ARMS:
            payload = result[arm]
            if payload.keys() != set(FIELDS):
                raise ValueError(f"{alias}/{arm}: expected fields {FIELDS}")
            for key in ("frame", "wrist_frame"):
                frame = payload[key]
                if frame is not None and (type(frame) is not int or not 0 <= frame < len(poses)):
                    raise ValueError(f"{alias}/{arm}: invalid {key} {frame!r}")
            frame, source, wrist = (payload[key] for key in FIELDS)
            if (
                (source is None and (frame is not None or wrist is not None))
                or (source is not None and frame is None)
                or (source in {"wrist", "both"} and frame != wrist)
                or (source == "hip" and wrist is not None and frame >= wrist)
                or source not in {None, "wrist", "both", "hip"}
            ):
                raise ValueError(f"{alias}/{arm}: inconsistent source and frames")
            arms[arm] = {key: payload[key] for key in FIELDS}
        for arm, key in (("000", "baseline_frame"), ("111", "candidate_frame")):
            if arms[arm]["frame"] != reference[key]:
                raise ValueError(
                    f"{alias}/{arm}: frame {arms[arm]['frame']!r}, expected {reference[key]!r}"
                )
        if pose_sha256(pipeline._serialize_dataclass(poses)) != prior["pose_sha256"]:
            raise ValueError(f"{alias}: evaluation changed the cached poses")
        rows[alias] = arms
    if file_sha256(ablation_path) != ablation_hash:
        raise RuntimeError("Ablation source changed during replay")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-cache", type=Path, required=True)
    parser.add_argument("--holdout-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=LOAD_TIMING / "ablation_predictions.json")
    args = parser.parse_args()
    rows = replay(args.pilot_cache, args.holdout_cache)
    report = json.dumps(rows, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(f"{len(rows)} clips × {len(ARMS)} conditions. Both endpoint arms verified for each clip.")


if __name__ == "__main__":
    main()
