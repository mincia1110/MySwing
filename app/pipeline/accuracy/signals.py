"""Masked relative-motion signals and full-run minimum-cost segmentation.

The two-state decoder estimates moving/stable intervals independently for each
signal.  It is not a sequence of baseball stages: intervals can overlap and a
missing foot event cannot suppress hand or body analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.pipeline.accuracy.config import AccuracyConfig
from app.pipeline.accuracy.refinement import RefinedSequence, continuous_runs


@dataclass(frozen=True)
class MotionSignal:
    positions: np.ndarray
    valid: np.ndarray
    confidence: np.ndarray
    support_signature: np.ndarray
    speed: np.ndarray
    speed_smoothed: np.ndarray
    acceleration: np.ndarray
    motion_mask: np.ndarray
    activity_score: np.ndarray
    threshold: float | None
    intervals: tuple[dict, ...]
    unit: str


def masked_derivative(
    values: np.ndarray,
    valid: np.ndarray,
    time_values: np.ndarray,
    continuous: np.ndarray,
    signature: np.ndarray | None = None,
) -> np.ndarray:
    """Backward differences; no differentiation across missing support or gaps."""
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    if len(values) < 2:
        return result
    eligible = valid[1:] & valid[:-1] & continuous[1:]
    if signature is not None:
        eligible &= signature[1:] == signature[:-1]
    indices = np.flatnonzero(eligible) + 1
    dt = time_values[indices] - time_values[indices - 1]
    if values.ndim > 1:
        dt = dt[:, None]
    result[indices] = (values[indices] - values[indices - 1]) / dt
    return result


def _median_three(values: np.ndarray, continuous: np.ndarray) -> np.ndarray:
    result = values.copy()
    for run in continuous_runs(np.isfinite(values), continuous):
        for offset, index in enumerate(run):
            if 0 < offset < len(run) - 1:
                result[index] = float(np.median(values[run[offset - 1 : offset + 2]]))
    return result


def _decode_motion(
    values: np.ndarray, continuous: np.ndarray, threshold: float, transition_penalty: float
) -> np.ndarray:
    moving = np.zeros(len(values), dtype=bool)
    for run in continuous_runs(np.isfinite(values), continuous):
        ratio = np.clip(values[run] / threshold, 0, 4)
        emissions = np.stack((ratio, np.maximum(0, 2 - ratio) + 0.15), axis=1)
        cost = np.zeros((len(run), 2))
        parent = np.zeros((len(run), 2), dtype=np.int8)
        cost[0] = emissions[0]
        for i in range(1, len(run)):
            for state in range(2):
                alternatives = cost[i - 1] + np.array(
                    [
                        0 if state == 0 else transition_penalty,
                        0 if state == 1 else transition_penalty,
                    ]
                )
                parent[i, state] = int(np.argmin(alternatives))
                cost[i, state] = alternatives[parent[i, state]] + emissions[i, state]
        state = int(np.argmin(cost[-1]))
        for i in range(len(run) - 1, -1, -1):
            moving[run[i]] = bool(state)
            state = int(parent[i, state])
    return moving


def build_motion_signal(
    positions: np.ndarray,
    valid: np.ndarray,
    confidence: np.ndarray,
    support_signature: np.ndarray,
    sequence: RefinedSequence,
    config: AccuracyConfig,
    *,
    min_travel: float,
    magnitude_divisor: float = 1.0,
) -> MotionSignal:
    """Segment a body-normalized trajectory using the whole continuous clip.

    ``min_travel`` is in projected body-reference lengths, independent of image
    resolution or input frame rate.  The rate floor scales with the sampling
    interval; it is an uncalibrated noise tolerance, not a biomechanical limit.
    """
    velocity = masked_derivative(
        positions, valid, sequence.time_values, sequence.continuous, support_signature
    )
    speed = np.linalg.norm(velocity, axis=1) / magnitude_divisor
    smooth = _median_three(speed, sequence.continuous)
    finite = smooth[np.isfinite(smooth)]
    unit = (
        "projected_body_lengths_per_second"
        if sequence.timestamps is not None
        else "projected_body_lengths_per_source_frame"
    )
    if not len(finite):
        return MotionSignal(
            positions,
            valid,
            confidence,
            support_signature,
            speed,
            smooth,
            np.full(len(valid), np.nan),
            np.zeros(len(valid), bool),
            np.full(len(valid), np.nan),
            None,
            (),
            unit,
        )
    floor = config.motion_noise_floor_scale / sequence.nominal_step
    low = finite[finite <= np.quantile(finite, 0.4)]
    background = float(np.median(low))
    deviation = float(np.median(np.abs(low - background))) * 1.4826
    threshold = max(floor, background + 3 * deviation)
    decoded = _decode_motion(
        smooth, sequence.continuous, threshold, config.motion_transition_penalty
    )
    accepted = np.zeros(len(valid), dtype=bool)
    intervals = []
    for run in continuous_runs(decoded & np.isfinite(smooth), sequence.continuous):
        dt = sequence.time_values[run] - sequence.time_values[run - 1]
        travel = float(np.sum(speed[run] * dt))
        if len(run) < config.min_motion_samples or travel < min_travel:
            continue
        accepted[run] = True
        quality = float(np.mean(confidence[run]))
        excess = float(np.sum(np.maximum(smooth[run] - threshold, 0) * dt))
        intervals.append(
            {
                "start_sample": int(run[0]),
                "end_sample": int(run[-1]),
                "travel_projected_body_lengths": travel,
                "integrated_excess_motion": excess,
                "mean_keypoint_confidence": quality,
                "ranking_score": excess * quality,
            }
        )
    score = np.full(len(valid), np.nan)
    finite_mask = np.isfinite(smooth)
    score[finite_mask] = smooth[finite_mask] / (smooth[finite_mask] + threshold)
    acceleration = masked_derivative(
        smooth, np.isfinite(smooth), sequence.time_values, sequence.continuous, support_signature
    )
    return MotionSignal(
        positions,
        valid,
        confidence,
        support_signature,
        speed,
        smooth,
        acceleration,
        accepted,
        score,
        threshold,
        tuple(intervals),
        unit,
    )


def _weighted_center(
    sequence: RefinedSequence, names: list[str], *, minimum: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    index = {name: i for i, name in enumerate(sequence.names)}
    joints = [index[name] for name in names]
    mask = sequence.usable_mask[:, joints]
    weights = np.where(mask, sequence.confidence[:, joints], 0)
    values = np.where(mask[:, :, None], sequence.refined_xy[:, joints], 0)
    sums = weights.sum(axis=1)
    valid = (mask.sum(axis=1) >= minimum) & (sums > 0)
    center = np.full((len(mask), 2), np.nan)
    # Confidence controls eligibility/quality, not position.  Reweighting static
    # joints when their detector scores fluctuate would invent physical motion.
    center[valid] = values.sum(axis=1)[valid] / mask.sum(axis=1)[valid, None]
    confidence = np.zeros(len(mask))
    confidence[valid] = sums[valid] / mask.sum(axis=1)[valid]
    signature = sum(mask[:, j].astype(np.int64) << j for j in range(len(joints)))
    return center, valid, confidence, signature


def pose_motion_signals(
    sequence: RefinedSequence, batting_direction: str, config: AccuracyConfig
) -> dict[str, MotionSignal]:
    n = len(sequence.source_frames)
    scale = sequence.scale_pixels
    index = {name: i for i, name in enumerate(sequence.names)}
    # With no reference length, no body-normalized metric is invented.  Bat
    # image motion is computed independently by the engine in pixel units.
    if scale is None:
        blank = np.full((n, 2), np.nan)
        result = {}
        for name, travel in (
            ("hand", config.min_hand_travel_scale),
            ("foot", config.min_foot_travel_scale),
            ("body", config.min_body_travel_scale),
        ):
            result[name] = build_motion_signal(
                blank.copy(),
                np.zeros(n, bool),
                np.zeros(n),
                np.zeros(n, dtype=np.int64),
                sequence,
                config,
                min_travel=travel,
            )
        return result
    hands, hand_valid, hand_conf, hand_support = _weighted_center(
        sequence, ["left_wrist", "right_wrist"]
    )
    shoulders, shoulder_valid, shoulder_conf, shoulder_support = _weighted_center(
        sequence, ["left_shoulder", "right_shoulder"], minimum=2
    )
    hips, hip_valid, hip_conf, hip_support = _weighted_center(
        sequence, ["left_hip", "right_hip"], minimum=2
    )
    torso = (shoulders + hips) / 2
    torso_valid = shoulder_valid & hip_valid
    hand_relative = (hands - torso) / scale
    hand_valid &= torso_valid
    hand_conf = np.minimum(hand_conf, np.minimum(shoulder_conf, hip_conf))
    hand_support = hand_support | (shoulder_support << 2) | (hip_support << 4)
    hand = build_motion_signal(
        hand_relative,
        hand_valid,
        hand_conf,
        hand_support,
        sequence,
        config,
        min_travel=config.min_hand_travel_scale,
    )

    lead = index["left_ankle" if batting_direction == "right" else "right_ankle"]
    trail = index["right_ankle" if batting_direction == "right" else "left_ankle"]
    foot_relative = (sequence.refined_xy[:, lead] - sequence.refined_xy[:, trail]) / scale
    foot_valid = sequence.usable_mask[:, lead] & sequence.usable_mask[:, trail]
    foot_conf = np.minimum(sequence.confidence[:, lead], sequence.confidence[:, trail])
    foot = build_motion_signal(
        foot_relative,
        foot_valid,
        foot_conf,
        foot_valid.astype(np.int64),
        sequence,
        config,
        min_travel=config.min_foot_travel_scale,
    )

    # Shoulder geometry relative to hip centre carries body-shape evidence even
    # if no foot step was found.  Use bilateral coordinates, not torso width
    # alone, to retain planar sway and rotation-related image changes.
    shoulder_indices = [index["left_shoulder"], index["right_shoulder"]]
    body_relative = ((sequence.refined_xy[:, shoulder_indices] - hips[:, None, :]) / scale).reshape(
        n, 4
    )
    body_conf = np.minimum(shoulder_conf, hip_conf)
    body_support = shoulder_support | (hip_support << 2)
    body = build_motion_signal(
        body_relative,
        torso_valid,
        body_conf,
        body_support,
        sequence,
        config,
        min_travel=config.min_body_travel_scale,
        magnitude_divisor=np.sqrt(2),
    )
    return {"hand": hand, "foot": foot, "body": body}
