"""Observation-aware, offline pose conditioning in declared image coordinates.

This module does not promote model confidence into localization accuracy.  A
shortest-path left/right assignment proposes ankle corrections using the entire
continuous run, lower-limb connectivity, and temporal continuity.  The first
observed assignment anchors anatomical identity; that anchor is not verified
ground truth.  Ambiguous assignments are excluded from motion evidence.

Missing samples can be interpolated for display, but never become observations
or usable event evidence.  No input PoseResult/Keypoint is mutated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from app.models.pose import Keypoint, PoseResult
from app.pipeline.accuracy.config import AccuracyConfig

CANONICAL_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_big_toe",
    "right_big_toe",
    "left_small_toe",
    "right_small_toe",
)


@dataclass(frozen=True)
class RefinedSequence:
    names: tuple[str, ...]
    raw_xy: np.ndarray
    raw_confidence: np.ndarray
    refined_xy: np.ndarray
    confidence: np.ndarray
    observed_mask: np.ndarray
    input_interpolated_mask: np.ndarray
    interpolated_mask: np.ndarray
    usable_mask: np.ndarray
    identity_corrected_mask: np.ndarray
    identity_ambiguous_mask: np.ndarray
    analysis_frames: np.ndarray
    source_frames: np.ndarray
    timestamps: np.ndarray | None
    time_values: np.ndarray
    continuous: np.ndarray
    nominal_step: float
    scale_pixels: float | None
    scale_source: str | None
    refined_poses: tuple[PoseResult, ...]
    diagnostics: dict


def continuous_runs(mask: np.ndarray, continuous: np.ndarray) -> list[np.ndarray]:
    """Indices of valid runs; continuous[i] describes the edge i-1 -> i."""
    runs: list[np.ndarray] = []
    start: int | None = None
    for i, valid in enumerate(mask):
        if valid:
            if start is None:
                start = i
            elif not continuous[i]:
                runs.append(np.arange(start, i, dtype=int))
                start = i
        elif start is not None:
            runs.append(np.arange(start, i, dtype=int))
            start = None
    if start is not None:
        runs.append(np.arange(start, len(mask), dtype=int))
    return runs


def _integer_indices(values: Sequence[int], count: int, label: str) -> np.ndarray:
    if len(values) != count:
        raise ValueError(f"{label} must have one entry per pose sample")
    if any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0
        for v in values
    ):
        raise ValueError(f"{label} must contain nonnegative integer frame indices")
    result = np.asarray(values, dtype=np.int64)
    if len(result) > 1 and np.any(np.diff(result) <= 0):
        raise ValueError(f"{label} must be strictly increasing and unique")
    return result


def _scale_reference(
    xy: np.ndarray, mask: np.ndarray, index: dict[str, int]
) -> tuple[float | None, str | None]:
    torso_lengths: list[float] = []
    leg_lengths: list[float] = []
    for side in ("left", "right"):
        shoulder, hip, knee, ankle = (
            index[f"{side}_{name}"] for name in ("shoulder", "hip", "knee", "ankle")
        )
        valid = mask[:, shoulder] & mask[:, hip]
        lengths = np.linalg.norm(xy[valid, shoulder] - xy[valid, hip], axis=1)
        torso_lengths.extend(float(v) for v in lengths if v > 1.0)
        valid = mask[:, hip] & mask[:, knee] & mask[:, ankle]
        lengths = np.linalg.norm(xy[valid, hip] - xy[valid, knee], axis=1) + np.linalg.norm(
            xy[valid, knee] - xy[valid, ankle], axis=1
        )
        leg_lengths.extend(float(v) for v in lengths if v > 1.0)
    if torso_lengths:
        return float(np.median(torso_lengths)), "median_projected_shoulder_to_hip_length"
    if leg_lengths:
        return float(np.median(leg_lengths)), "median_projected_leg_chain_length"
    return None, None


def _viterbi_two_state(unary: np.ndarray, transition: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost complete run and best alternative-state cost margins."""
    count = len(unary)
    forward = np.full((count, 2), np.inf)
    back_pointer = np.zeros((count, 2), dtype=np.int8)
    # Raw labels at the first frame are an explicit, unverified anchor.
    forward[0, 0] = unary[0, 0]
    for i in range(1, count):
        for state in range(2):
            candidates = forward[i - 1] + transition[i - 1, :, state]
            parent = int(np.argmin(candidates))
            forward[i, state] = candidates[parent] + unary[i, state]
            back_pointer[i, state] = parent
    state_path = np.zeros(count, dtype=np.int8)
    state_path[-1] = int(np.argmin(forward[-1]))
    for i in range(count - 1, 0, -1):
        state_path[i - 1] = back_pointer[i, state_path[i]]
    backward = np.zeros((count, 2))
    for i in range(count - 2, -1, -1):
        for state in range(2):
            backward[i, state] = np.min(transition[i, state] + unary[i + 1] + backward[i + 1])
    total = forward + backward
    margin = np.array([total[i, 1 - state] - total[i, state] for i, state in enumerate(state_path)])
    return state_path, margin


def _refine_ankle_identities(
    xy: np.ndarray,
    confidence: np.ndarray,
    observed: np.ndarray,
    continuous: np.ndarray,
    source_frames: np.ndarray,
    scale: float,
    index: dict[str, int],
    config: AccuracyConfig,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    corrected = np.zeros(observed.shape, dtype=bool)
    ambiguous = np.zeros(observed.shape, dtype=bool)
    details: list[dict] = []
    ankles = [index["left_ankle"], index["right_ankle"]]
    knees = [index["left_knee"], index["right_knee"]]
    hips = [index["left_hip"], index["right_hip"]]
    pair_valid = observed[:, ankles].all(axis=1)
    chain_valid = observed[:, ankles + knees + hips].all(axis=1)

    for run in continuous_runs(pair_valid, continuous):
        if len(run) < 3:
            continue
        pair = xy[run][:, ankles].copy() / scale
        knee = xy[run][:, knees].copy() / scale
        hip = xy[run][:, hips].copy() / scale
        chain = chain_valid[run]
        candidates = np.stack((pair, pair[:, ::-1]), axis=1)
        unary = np.zeros((len(run), 2))
        # Use observed early frames as reference.  No anthropometric truth or
        # equality of projected left/right limb lengths is assumed.
        early = np.flatnonzero(chain)[:5]
        reference = None
        if len(early):
            reference = np.median(np.linalg.norm(pair[early] - knee[early], axis=2), axis=0)
            reference = np.maximum(reference, 0.05)
            for j in np.flatnonzero(chain):
                shank = np.linalg.norm(candidates[j] - knee[j][None], axis=2)
                # Both hip-knee and knee-ankle segments must be supported; an
                # unobserved knee is never filled in to authorize a correction.
                thigh = np.linalg.norm(hip[j] - knee[j], axis=1)
                if np.any(thigh < 0.03):
                    chain[j] = False
                    continue
                unary[j] = 0.25 * np.square(np.log(np.maximum(shank, 0.01) / reference)).sum(axis=1)

        transition = np.zeros((len(run) - 1, 2, 2))
        nominal = max(1.0, float(np.median(np.diff(source_frames[run]))))
        for j in range(1, len(run)):
            dt = max(1.0, float(source_frames[run[j]] - source_frames[run[j - 1]]) / nominal)
            for previous in range(2):
                for current in range(2):
                    delta = (candidates[j, current] - candidates[j - 1, previous]) / dt
                    cost = np.minimum(np.square(delta).sum(axis=1), 2.0).sum()
                    if chain[j] and chain[j - 1]:
                        old_shank = candidates[j - 1, previous] - knee[j - 1]
                        new_shank = candidates[j, current] - knee[j]
                        # Whole-chain continuity contributes beyond ankle-only
                        # nearest-neighbour matching, especially during crossing.
                        old_leg = candidates[j - 1, previous] - hip[j - 1]
                        new_leg = candidates[j, current] - hip[j]
                        cost += (
                            0.25
                            * np.minimum(
                                np.square((new_shank - old_shank) / dt).sum(axis=1), 2.0
                            ).sum()
                        )
                        cost += (
                            0.10
                            * np.minimum(np.square((new_leg - old_leg) / dt).sum(axis=1), 2.0).sum()
                        )
                    if previous != current:
                        cost += config.identity_switch_penalty
                    transition[j - 1, previous, current] = cost
        states, margins = _viterbi_two_state(unary, transition)
        for j, sample in enumerate(run):
            close = np.linalg.norm(pair[j, 0] - pair[j, 1]) < config.identity_close_distance
            # A best path is not a proof of anatomical identity.  Missing limb
            # evidence, close crossings, or a low alternative-path margin make
            # the observation unusable for side-specific event timing.
            uncertain = close or margins[j] < config.identity_margin
            if states[j] == 1 and not chain[j]:
                uncertain = True
            if states[j] == 1 and chain[j] and unary[j, 1] > unary[j, 0] + 0.08:
                uncertain = True
            if uncertain:
                ambiguous[sample, ankles] = True
                if states[j] or close:
                    details.append(
                        {
                            "source_frame": int(source_frames[sample]),
                            "action": "masked_ambiguous_assignment",
                            "cost_margin": float(margins[j]) if np.isfinite(margins[j]) else None,
                        }
                    )
            elif states[j] == 1:
                xy[sample, ankles] = xy[sample, ankles[::-1]].copy()
                confidence[sample, ankles] = confidence[sample, ankles[::-1]].copy()
                corrected[sample, ankles] = True
                details.append(
                    {
                        "source_frame": int(source_frames[sample]),
                        "action": "continuity_supported_ankle_reassignment",
                        "cost_margin": float(margins[j]),
                    }
                )

        # Explicitly catch sudden raw exchanges without sufficient chain
        # observations even if the conservative path stays at raw labels.
        for j in range(1, len(run)):
            direct = np.linalg.norm(pair[j] - pair[j - 1], axis=1).sum()
            exchanged = np.linalg.norm(pair[j, ::-1] - pair[j - 1], axis=1).sum()
            if direct > 0.5 and exchanged < 0.25 * direct and not (chain[j] and chain[j - 1]):
                ambiguous[run[j], ankles] = True
                ambiguous[run[j - 1], ankles] = True
                details.append(
                    {
                        "source_frame": int(source_frames[run[j]]),
                        "action": "possible_swap_without_limb_chain_support",
                        "cost_margin": None,
                    }
                )
    return corrected, ambiguous, details


def _display_interpolation(
    xy: np.ndarray,
    confidence: np.ndarray,
    observed: np.ndarray,
    interpolated: np.ndarray,
    continuous: np.ndarray,
    time_values: np.ndarray,
    config: AccuracyConfig,
) -> None:
    for joint in range(xy.shape[1]):
        known = np.flatnonzero(observed[:, joint])
        for left, right in zip(known[:-1], known[1:]):
            gap = int(right - left - 1)
            if not 0 < gap <= config.max_display_interpolation_samples:
                continue
            if not continuous[left + 1 : right + 1].all():
                continue
            for i in range(left + 1, right):
                # Retain a caller-supplied interpolation as is; only fill missing
                # or rejected points for the separate display representation.
                if interpolated[i, joint] and np.isfinite(xy[i, joint]).all():
                    continue
                fraction = (time_values[i] - time_values[left]) / (
                    time_values[right] - time_values[left]
                )
                xy[i, joint] = xy[left, joint] * (1 - fraction) + xy[right, joint] * fraction
                confidence[i, joint] = min(confidence[left, joint], confidence[right, joint]) * 0.5
                interpolated[i, joint] = True


def refine_pose_sequence(
    pose_sequence: Sequence[PoseResult],
    *,
    video_width: int,
    video_height: int,
    source_frame_indices: Sequence[int] | None = None,
    timestamps: Sequence[float] | None = None,
    config: AccuracyConfig | None = None,
) -> RefinedSequence:
    """Return pixel-space tracks and evidence masks without mutating input.

    ``timestamps`` must be verified capture times in seconds.  Container playback
    FPS is not adequate provenance (notably for Penn Action).  Omit timestamps
    when capture timing is unknown; derivatives then use original source frames.
    Frame maps must be parallel to poses and strictly increasing.  Large gaps and
    person-id changes break evidence support rather than being bridged.
    """
    cfg = config or AccuracyConfig()
    if any(
        isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (video_width, video_height)
    ):
        raise ValueError("video dimensions must be positive finite numbers")
    poses = tuple(pose_sequence)
    n = len(poses)
    analysis = _integer_indices([pose.frame_index for pose in poses], n, "pose frame_index")
    source = _integer_indices(
        list(source_frame_indices) if source_frame_indices is not None else analysis.tolist(),
        n,
        "source_frame_indices",
    )
    capture_times: np.ndarray | None = None
    if timestamps is not None:
        if len(timestamps) != n:
            raise ValueError("timestamps must have one entry per pose sample")
        if any(isinstance(value, (bool, np.bool_)) for value in timestamps):
            raise ValueError("timestamps must be numeric capture seconds, not booleans")
        capture_times = np.asarray(timestamps, dtype=float)
        if (
            capture_times.ndim != 1
            or not np.isfinite(capture_times).all()
            or (n > 1 and np.any(np.diff(capture_times) <= 0))
        ):
            raise ValueError("timestamps must be finite, strictly increasing capture seconds")
    time_values = source.astype(float) if capture_times is None else capture_times.copy()
    nominal_step = float(np.median(np.diff(time_values))) if n > 1 else 1.0
    source_step = float(np.median(np.diff(source))) if n > 1 else 1.0
    continuous = np.zeros(n, dtype=bool)
    if n > 1:
        continuous[1:] = (
            (np.diff(source) <= source_step * cfg.max_sampling_gap_factor)
            & (np.diff(time_values) <= nominal_step * cfg.max_sampling_gap_factor)
            & np.array([poses[i].person_id == poses[i - 1].person_id for i in range(1, n)])
        )
    extra_names = sorted(
        {kp.name for pose in poses for kp in pose.keypoints} - set(CANONICAL_KEYPOINT_NAMES)
    )
    names = CANONICAL_KEYPOINT_NAMES + tuple(extra_names)
    index = {name: i for i, name in enumerate(names)}
    raw = np.full((n, len(names), 2), np.nan)
    confidence = np.zeros((n, len(names)))
    input_interpolated = np.zeros((n, len(names)), dtype=bool)
    invalid_confidence = 0
    for i, pose in enumerate(poses):
        seen = set()
        for kp in pose.keypoints:
            if kp.name in seen:
                raise ValueError(f"duplicate keypoint name {kp.name!r} in frame {pose.frame_index}")
            seen.add(kp.name)
            j = index[kp.name]
            if math.isfinite(kp.x) and math.isfinite(kp.y):
                raw[i, j] = (kp.x * video_width, kp.y * video_height)
            if math.isfinite(kp.confidence) and 0 <= kp.confidence <= 1:
                confidence[i, j] = kp.confidence
            else:
                invalid_confidence += 1
            input_interpolated[i, j] = bool(kp.is_interpolated)
    observed = (
        np.isfinite(raw).all(axis=2)
        & (confidence >= cfg.min_keypoint_confidence)
        & ~input_interpolated
    )
    raw_confidence = confidence.copy()
    refined = raw.copy()
    scale, scale_source = _scale_reference(raw, observed, index)
    corrected = np.zeros(observed.shape, dtype=bool)
    ambiguous = np.zeros(observed.shape, dtype=bool)
    identity_details: list[dict] = []
    if scale is not None:
        corrected, ambiguous, identity_details = _refine_ankle_identities(
            refined, confidence, observed, continuous, source, scale, index, cfg
        )
    interpolated = input_interpolated.copy()
    _display_interpolation(
        refined, confidence, observed & ~ambiguous, interpolated, continuous, time_values, cfg
    )
    usable = observed & ~ambiguous & ~interpolated
    refined_poses = []
    for i, pose in enumerate(poses):
        originals = {kp.name: kp for kp in pose.keypoints}
        keypoints = []
        for j, name in enumerate(names):
            if not np.isfinite(refined[i, j]).all():
                continue
            original = originals.get(name)
            if corrected[i, j]:
                opposite = "right_ankle" if name == "left_ankle" else "left_ankle"
                original = originals.get(opposite)
            # Exclusion is carried to the conventional PoseResult interface as
            # confidence zero, while the full diagnostic arrays retain evidence.
            usable_confidence = float(confidence[i, j]) if usable[i, j] else 0.0
            keypoints.append(
                Keypoint(
                    x=float(refined[i, j, 0] / video_width),
                    y=float(refined[i, j, 1] / video_height),
                    z=float(original.z)
                    if original is not None and math.isfinite(original.z)
                    else 0.0,
                    confidence=usable_confidence,
                    name=name,
                    is_interpolated=bool(interpolated[i, j]),
                )
            )
        refined_poses.append(replace(pose, keypoints=keypoints))
    diagnostics = {
        "identity_anchor": (
            "first_observed_raw_assignment_per_continuous_run_not_verified_anatomical_truth"
        ),
        "identity_corrections": identity_details,
        "corrected_ankle_samples": int(corrected.any(axis=1).sum()),
        "ambiguous_ankle_samples": int(ambiguous.any(axis=1).sum()),
        "interpolated_keypoints_excluded_from_evidence": int(interpolated.sum()),
        "invalid_confidence_values": invalid_confidence,
        "discontinuity_source_frames": [int(source[i]) for i in range(1, n) if not continuous[i]],
        "body_scale_pixels": scale,
        "body_scale_source": scale_source,
        "body_scale_is_projected_reference_not_physical_length": True,
    }
    # Frozen dataclasses alone do not protect array buffers from accidental
    # caller mutation.  Read-only arrays also make shared learned/eval features
    # consume the exact same refinement result.
    arrays = [
        raw,
        raw_confidence,
        refined,
        confidence,
        observed,
        input_interpolated,
        interpolated,
        usable,
        corrected,
        ambiguous,
        analysis,
        source,
        time_values,
        continuous,
    ]
    if capture_times is not None:
        arrays.append(capture_times)
    for array in arrays:
        array.flags.writeable = False
    return RefinedSequence(
        names,
        raw,
        raw_confidence,
        refined,
        confidence,
        observed,
        input_interpolated,
        interpolated,
        usable,
        corrected,
        ambiguous,
        analysis,
        source,
        capture_times,
        time_values,
        continuous,
        nominal_step,
        scale,
        scale_source,
        tuple(refined_poses),
        diagnostics,
    )
