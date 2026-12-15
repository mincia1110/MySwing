"""Compare frozen relative-load outputs with the two independent Sol readings."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("baseline", "candidate")
READERS = ("reader_a", "reader_b")
INPUTS = ("protocol", "classifier", "relative_predictions", *READERS)


def check_frame(frame, count):
    if frame is not None and (type(frame) is not int or not 0 <= frame < count):
        raise ValueError(f"Invalid zero-based frame {frame!r} for {count} frames")


def check_event(event, kind, count):
    statuses = {"observed", "unclear"} if kind == "load" else {"observed", "unclear", "absent"}
    status, interval = event["status"], event["range"]
    if status not in statuses:
        raise ValueError(f"Invalid {kind} status {status!r}")
    if status == "observed":
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or any(type(frame) is not int for frame in interval)
        ):
            raise ValueError(f"Invalid {kind} range {interval!r}")
        for frame in interval:
            check_frame(frame, count)
        if interval[0] > interval[1]:
            raise ValueError(f"Reversed {kind} range {interval!r}")
    elif interval is not None:
        raise ValueError(f"Unobserved {kind} must have a null range")
    return {"status": status, "range": interval}


def signed_distance(frame, interval):
    if frame is None or interval is None:
        return None
    start, end = interval
    return frame - start if frame < start else max(0, frame - end)


def compare_plant(frame, interval):
    if frame is None or interval is None:
        return None
    start, end = interval
    if frame > end:
        return "late"
    if frame <= start:
        return "on_or_before"
    return "uncertain"


def combine_plant(readers, arm):
    relations = {readers[name]["plant_relation"][arm] for name in READERS}
    if None in relations:
        return None
    return relations.pop() if len(relations) == 1 else "uncertain"


def clip_row(alias, clip_id, sources):
    prediction = sources["relative_predictions"][alias]
    frozen = sources["classifier"][alias]
    count = frozen["frame_count"]
    if (
        type(count) is not int
        or count < 1
        or any(source["clip_id"] != clip_id for source in (prediction, frozen))
    ):
        raise ValueError(f"{alias}: mismatched clip metadata")
    for key in ("cohort", "frame_count", "media_sha256", "pose_sha256", "classifier_sha256"):
        if prediction[key] != frozen[key]:
            raise ValueError(f"{alias}: prediction does not match frozen {key}")
    frames = {arm: prediction[f"{arm}_frame"] for arm in ARMS}
    if frames["baseline"] != frozen["load_frame"] or prediction["baseline_reproduced"] is not True:
        raise ValueError(f"{alias}: frozen baseline was not reproduced")
    for frame in frames.values():
        check_frame(frame, count)

    readers = {}
    for name in READERS:
        raw = sources[name][alias]
        load = check_event(raw["load"], "load", count)
        plant = check_event(raw["plant"], "plant", count)
        readers[name] = {
            "load": load,
            "plant": plant,
            "load_signed_distance_frames": {
                arm: signed_distance(frame, load["range"]) for arm, frame in frames.items()
            },
            "plant_relation": {
                arm: compare_plant(frame, plant["range"]) for arm, frame in frames.items()
            },
        }
    return {
        "clip_id": clip_id,
        "cohort": frozen["cohort"],
        "frame_count": count,
        **{f"{arm}_frame": frame for arm, frame in frames.items()},
        "readers": readers,
        "both_reader_plant_relation": {arm: combine_plant(readers, arm) for arm in ARMS},
    }


def load_summary(rows, reader):
    events = {alias: row["readers"][reader] for alias, row in rows.items()}
    measured = {alias: event["load_signed_distance_frames"] for alias, event in events.items()}
    paired = {alias: errors for alias, errors in measured.items() if None not in errors.values()}
    distances = {arm: [errors[arm] for errors in paired.values()] for arm in ARMS}
    delta = [abs(errors["candidate"]) - abs(errors["baseline"]) for errors in paired.values()]
    return {
        "reference_status_counts": dict(
            Counter(event["load"]["status"] for event in events.values())
        ),
        "arm_scorable_counts": {
            arm: sum(errors[arm] is not None for errors in measured.values()) for arm in ARMS
        },
        "paired_denominator": len(paired),
        "paired_aliases": list(paired),
        "paired_mean_absolute_distance_frames": {
            arm: mean(map(abs, values)) if values else None for arm, values in distances.items()
        },
        "paired_mean_signed_distance_frames": {
            arm: mean(values) if values else None for arm, values in distances.items()
        },
        "paired_candidate_minus_baseline_absolute_distance_frames": mean(delta) if delta else None,
        "paired_candidate_closer_same_farther": [
            sum(value < 0 for value in delta),
            delta.count(0),
            sum(value > 0 for value in delta),
        ],
    }


def plant_summary(rows, reader=None):
    relations = {}
    statuses = Counter()
    for alias, row in rows.items():
        readers = row["readers"]
        if reader is None:
            observed = all(readers[name]["plant"]["status"] == "observed" for name in READERS)
            status = "observed" if observed else "not_observed_by_both"
            relations[alias] = row["both_reader_plant_relation"]
        else:
            status = readers[reader]["plant"]["status"]
            relations[alias] = readers[reader]["plant_relation"]
        statuses[status] += 1
    paired = {alias: rel for alias, rel in relations.items() if None not in rel.values()}
    definite = {alias: rel for alias, rel in paired.items() if "uncertain" not in rel.values()}
    return {
        "reference_status_counts": dict(statuses),
        "arm_scorable_counts": {
            arm: sum(rel[arm] is not None for rel in relations.values()) for arm in ARMS
        },
        "paired_denominator": len(paired),
        "paired_aliases": list(paired),
        "paired_counts": {
            arm: {
                key: sum(rel[arm] == key for rel in paired.values())
                for key in ("late", "on_or_before", "uncertain")
            }
            for arm in ARMS
        },
        "both_definite_paired_denominator": len(definite),
        "both_definite_paired_aliases": list(definite),
        "late_counts_on_both_definite_pairs": {
            arm: sum(rel[arm] == "late" for rel in definite.values()) for arm in ARMS
        },
    }


def summarize(rows):
    frames = {
        arm: {alias for alias, row in rows.items() if row[f"{arm}_frame"] is not None}
        for arm in ARMS
    }
    return {
        "clip_denominator": len(rows),
        "aliases": list(rows),
        "prediction_returned": {arm: len(aliases) for arm, aliases in frames.items()},
        "prediction_missing": {arm: len(rows) - len(aliases) for arm, aliases in frames.items()},
        "prediction_pair_counts": {
            "both": len(frames["baseline"] & frames["candidate"]),
            "baseline_only": len(frames["baseline"] - frames["candidate"]),
            "candidate_only": len(frames["candidate"] - frames["baseline"]),
            "neither": len(rows.keys() - frames["baseline"] - frames["candidate"]),
        },
        "load_by_reader": {name: load_summary(rows, name) for name in READERS},
        "plant_by_reader": {name: plant_summary(rows, name) for name in READERS},
        "plant_both_readers": plant_summary(rows),
    }


def report(root):
    raw = {name: (root / f"{name}.json").read_bytes() for name in INPUTS}
    sources = {name: json.loads(content) for name, content in raw.items()}
    aliases = sources["protocol"]["aliases"]
    if set(aliases) != {f"S{i}" for i in range(1, 8)} or len(set(aliases.values())) != 7:
        raise ValueError("Expected seven unique protocol aliases and clip IDs")
    for name in INPUTS[1:]:
        if set(sources[name]) != set(aliases):
            raise ValueError(f"{name}.json does not cover the frozen alias set")
    rows = {alias: clip_row(alias, aliases[alias], sources) for alias in sorted(aliases)}
    discovery = {alias: row for alias, row in rows.items() if row["clip_id"] == "0196"}
    if len(discovery) != 1:
        raise ValueError("Discovery clip 0196 is missing")
    holdout = {alias: row for alias, row in rows.items() if alias not in discovery}
    return {
        "schema_version": 1,
        "input_sha256": {
            f"{name}.json": hashlib.sha256(content).hexdigest() for name, content in raw.items()
        },
        "method": {
            "frame_axis": "Original zero-based frames, with distances measured in frames.",
            "load_distance": (
                "f−earliest for f < earliest, 0 inside the inclusive range, "
                "f−latest for f > latest."
            ),
            "plant_relation": (
                "late if f > latest, on_or_before if f <= earliest, otherwise uncertain."
            ),
            "plant_both_readers": (
                "With both plant readings observed, late after both latest frames, "
                "on_or_before at or before both earliest frames, otherwise uncertain. "
                "Null if either reading is unobserved or the prediction is missing."
            ),
            "paired_denominators": (
                "Same clip, both predictions present and the relevant reader reference observed. "
                "Definite plant subset requires both arms to be definite. "
                "Coverage and reader status counts have the full cohort as denominator."
            ),
            "reference": "Two independent Sol visual readings prior to human adjudication.",
        },
        "cohorts": {
            "discovery_0196": summarize(discovery),
            "holdout_6": summarize(holdout),
        },
        "clips": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(report(args.input_dir), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
