"""Compare the eight load-cue ablations on frozen clips and Sol readings."""

import hashlib
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from compare_relative_load import READERS, check_event, check_frame, signed_distance

ROOT = Path(__file__).resolve().parent
FACTORS = ("torso", "direction", "persistence")
ARMS = tuple(f"{n:03b}" for n in range(8))
INPUTS = ("protocol", "classifier", "relative_predictions", "ablation_predictions", *READERS)


def sources(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = ["hip", "wrist"] if value == "both" else [value]
    names = {"hip": "hip", "wrist": "wrist", "relative_wrist": "wrist"}
    if not value or any(name not in names for name in value):
        raise ValueError(f"Unknown prediction source {value!r}")
    return sorted({names[name] for name in value})


def compare_clip(alias, clip_id, inputs):
    frozen = inputs["classifier"][alias]
    previous = inputs["relative_predictions"][alias]
    predictions = inputs["ablation_predictions"][alias]
    if set(predictions) != set(ARMS):
        raise ValueError(f"{alias} is missing an ablation arm or has an unknown arm")
    count = frozen["frame_count"]
    for key in ("clip_id", "cohort", "frame_count", "media_sha256", "pose_sha256"):
        if frozen[key] != previous[key]:
            raise ValueError(f"{alias}: previous predictions differ on {key}")
    if frozen["clip_id"] != clip_id or frozen["load_frame"] != previous["baseline_frame"]:
        raise ValueError(f"{alias}: inconsistent baseline")
    load = {name: check_event(inputs[name][alias]["load"], "load", count) for name in READERS}
    arms = {}
    for arm in ARMS:
        prediction = predictions[arm]
        frame, wrist = prediction["frame"], prediction["wrist_frame"]
        check_frame(frame, count)
        check_frame(wrist, count)
        winner = sources(prediction["source"])
        if bool(winner) != (frame is not None):
            raise ValueError(f"{alias}/{arm}: source and detection disagree")
        if ("wrist" in winner and frame != wrist) or (
            wrist is not None and (frame is None or frame > wrist)
        ):
            raise ValueError(f"{alias}/{arm}: winner conflicts with first wrist frame")
        distances = {name: signed_distance(frame, load[name]["range"]) for name in READERS}
        arms[arm] = {
            "frame": frame,
            "source": prediction["source"],
            "selected_sources": winner,
            "wrist_frame": wrist,
            "reader_distances": {
                name: {"signed": dist, "absolute": abs(dist) if dist is not None else None}
                for name, dist in distances.items()
            },
        }
    expected = {
        "000": (previous["baseline_frame"], sources(frozen["trigger_sources"])),
        "111": (
            previous["candidate_frame"],
            sources(previous["candidate_diagnostics"]["first_crossing_sources"]),
        ),
    }
    reproduction = {
        arm: {
            "expected_frame": frame,
            "expected_sources": expected_sources,
            "frame_matches": arms[arm]["frame"] == frame,
            "sources_match": arms[arm]["selected_sources"] == expected_sources,
        }
        for arm, (frame, expected_sources) in expected.items()
    }
    return {
        "clip_id": clip_id,
        "cohort": frozen["cohort"],
        "readers": load,
        "arms": arms,
        "prior_reproduction": reproduction,
    }


def paired_delta(rows, terms, value):
    deltas = {}
    for alias, row in rows.items():
        values = [value(row["arms"][arm]) for arm, _ in terms]
        if None not in values:
            deltas[alias] = sum(number * weight for number, (_, weight) in zip(values, terms))
    return {
        "denominator": len(deltas),
        "excluded_clips": len(rows) - len(deltas),
        "by_alias": deltas,
        "mean": mean(deltas.values()) if deltas else None,
    }


def distances_by_arm(rows, arm, reader):
    found = sorted(alias for alias, row in rows.items() if row["arms"][arm]["frame"] is not None)
    distances = {
        alias: row["arms"][arm]["reader_distances"][reader]["signed"] for alias, row in rows.items()
    }
    scored = {alias: distance for alias, distance in distances.items() if distance is not None}
    return {
        "cohort_denominator": len(rows),
        "readable_reference": sum(
            row["readers"][reader]["status"] == "observed" for row in rows.values()
        ),
        "unclear_reference": sum(
            row["readers"][reader]["status"] == "unclear" for row in rows.values()
        ),
        "missing_model_frame": len(rows) - len(found),
        "missing_model_frame_with_readable_reference": sum(
            alias not in found and row["readers"][reader]["status"] == "observed"
            for alias, row in rows.items()
        ),
        "distance_denominator": len(scored),
        "scored_aliases": list(scored),
        "mean_signed": mean(scored.values()) if scored else None,
        "mean_absolute": mean(map(abs, scored.values())) if scored else None,
    }


def wrist_change(before, after):
    if before is None:
        return "missing_both" if after is None else "appeared"
    if after is None:
        return "disappeared"
    if after == before:
        return "unchanged"
    return "delayed" if after > before else "earlier"


def added_condition(rows, factor, before, after):
    by_alias = {}
    for alias, row in rows.items():
        old, new = (row["arms"][arm] for arm in (before, after))
        old_wrist, new_wrist = old["wrist_frame"], new["wrist_frame"]
        change = wrist_change(old_wrist, new_wrist)
        takeover = "wrist" in old["selected_sources"] and new["selected_sources"] == ["hip"]
        by_alias[alias] = {
            "first_wrist_frame_before_after": [old_wrist, new_wrist],
            "wrist_change": change,
            "wrist_delta_frames": new_wrist - old_wrist
            if old_wrist is not None and new_wrist is not None
            else None,
            "selected_frame_before_after": [old["frame"], new["frame"]],
            "selected_sources_before_after": [old["selected_sources"], new["selected_sources"]],
            "hip_takeover": takeover,
            "hip_takeover_wrist_change": change if takeover else None,
        }
    terms = [(before, -1), (after, 1)]
    return {
        "added_factor": factor,
        "before": before,
        "after": after,
        "clip_denominator": len(rows),
        "wrist_change_counts": dict(Counter(row["wrist_change"] for row in by_alias.values())),
        "hip_takeover_count": sum(row["hip_takeover"] for row in by_alias.values()),
        "paired_first_wrist_frame_delta": paired_delta(rows, terms, lambda arm: arm["wrist_frame"]),
        "paired_selected_frame_delta": paired_delta(rows, terms, lambda arm: arm["frame"]),
        "reader_paired_absolute_distance_delta": {
            reader: paired_delta(
                rows, terms, lambda arm: arm["reader_distances"][reader]["absolute"]
            )
            for reader in READERS
        },
        "clips": by_alias,
    }


def interactions(rows):
    results = []
    for degree in (2, 3):
        for indices in combinations(range(3), degree):
            other = tuple(i for i in range(3) if i not in indices)
            for context in product("01", repeat=len(other)):
                terms = [
                    (arm, (-1) ** (degree - sum(int(arm[i]) for i in indices)))
                    for arm in ARMS
                    if tuple(arm[i] for i in other) == context
                ]
                results.append(
                    {
                        "factors": [FACTORS[i] for i in indices],
                        "context": {FACTORS[i]: int(bit) for i, bit in zip(other, context)},
                        "arm_weights": dict(terms),
                        "first_wrist_frame": paired_delta(
                            rows, terms, lambda arm: arm["wrist_frame"]
                        ),
                        "wrist_detected": paired_delta(
                            rows, terms, lambda arm: int(arm["wrist_frame"] is not None)
                        ),
                        "selected_frame": paired_delta(rows, terms, lambda arm: arm["frame"]),
                        "reader_absolute_distance": {
                            reader: paired_delta(
                                rows, terms, lambda arm: arm["reader_distances"][reader]["absolute"]
                            )
                            for reader in READERS
                        },
                    }
                )
    return results


def summarize(rows):
    return {
        "aliases": list(rows),
        "clip_denominator": len(rows),
        "arm_summaries": {
            arm: {
                "first_wrist_returned": sum(
                    row["arms"][arm]["wrist_frame"] is not None for row in rows.values()
                ),
                "selected_source_counts": dict(
                    Counter(
                        "+".join(row["arms"][arm]["selected_sources"]) or "missing"
                        for row in rows.values()
                    )
                ),
                "reader_distances": {name: distances_by_arm(rows, arm, name) for name in READERS},
            }
            for arm in ARMS
        },
        "one_condition_additions": [
            added_condition(rows, factor, before, before[:i] + "1" + before[i + 1 :])
            for i, factor in enumerate(FACTORS)
            for before in ARMS
            if before[i] == "0"
        ],
        "factorial_interactions": interactions(rows),
    }


def report(root):
    raw = {name: (root / f"{name}.json").read_bytes() for name in INPUTS}
    inputs = {name: json.loads(data) for name, data in raw.items()}
    aliases = inputs["protocol"]["aliases"]
    if set(aliases) != {f"S{i}" for i in range(1, 8)} or len(set(aliases.values())) != 7:
        raise ValueError("Expected the seven unique frozen clips")
    if any(inputs[name].keys() != aliases.keys() for name in INPUTS[1:]):
        raise ValueError("Input aliases do not match the frozen protocol")
    rows = {alias: compare_clip(alias, aliases[alias], inputs) for alias in sorted(aliases)}
    discovery = {alias: row for alias, row in rows.items() if row["clip_id"] == "0196"}
    if len(discovery) != 1:
        raise ValueError("Missing discovery clip 0196")
    return {
        "schema_version": 1,
        "input_sha256": {
            f"{name}.json": hashlib.sha256(data).hexdigest() for name, data in raw.items()
        },
        "prior_reproduction": {
            arm: {
                "clip_denominator": len(rows),
                "matching_frames": sum(
                    row["prior_reproduction"][arm]["frame_matches"] for row in rows.values()
                ),
                "matching_sources": sum(
                    row["prior_reproduction"][arm]["sources_match"] for row in rows.values()
                ),
            }
            for arm in ("000", "111")
        },
        "method": {
            "bit_order": FACTORS,
            "distance": "Signed distance to the nearest point of each inclusive Sol load range.",
            "frame_axis": "Original zero-based frames.",
            "wrist_frame": "First wrist crossing, even when hip wins the selected load frame.",
            "hip_takeover": "Wrist was a selected source before and hip alone is selected after.",
            "differences": "All differences are within clip. Positive deltas mean later frames "
            "or greater absolute distance, as appropriate.",
            "interactions": "Per clip, 11−10−01+00 at a fixed third factor. The three-way "
            "contrast subtracts the two-way contrast with the third factor off "
            "from that with it on. All metric values must be present in a clip. "
            "Wrist presence is coded 0/1 before applying the contrast.",
            "reference": "Two separate Sol readings before human adjudication.",
        },
        "cohorts": {
            "discovery_0196": summarize(discovery),
            "holdout_6": summarize(
                {alias: row for alias, row in rows.items() if alias not in discovery}
            ),
        },
        "clips": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(ROOT), indent=2, ensure_ascii=False, allow_nan=False))
