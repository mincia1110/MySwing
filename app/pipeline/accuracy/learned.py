"""Small, trainable offline temporal baseline for coarse swing annotations.

This model learns the *three Penn Action annotation phases*.  Its boundaries
are ``backswing_end`` and ``contact_boundary``; the second name deliberately
does not mean visually confirmed bat/ball contact.  Missing foot, bat, or
contact evidence must be handled by other independent detectors.

All geometry is computed from poses, never from annotation boundaries or clip
progress.  Training and inference share the same feature function.  This is a
bidirectional context softmax head, not a pretrained video foundation model.
It is useful as an auditable CPU baseline, not proof of physical measurement.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MODEL_VERSION = "myswing.temporal_phase.v1"
FEATURE_VERSION = "body_relative_context.v3"
DECODER_VERSION = "ordered_coarse_phase.v2_gap_aware_support"
EVENT_NAMES = ("backswing_end", "contact_boundary")
JOINT_NAMES = tuple(
    f"{side}_{joint}"
    for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
)
JOINT_FEATURE_NAMES = (
    "relative_x",
    "relative_y",
    "confidence",
    "usable",
    "observed",
    "interpolated",
    "relative_vx",
    "relative_vy",
    "velocity_valid",
    "absolute_relative_x",
    "relative_speed",
)
JOINT_FEATURE_COUNT = len(JOINT_FEATURE_NAMES)


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _integers(values: Sequence[int], name: str) -> np.ndarray:
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values):
        raise ValueError(f"{name} must contain integer frame indices")
    result = np.asarray(values, dtype=np.int64)
    if result.ndim != 1 or np.any(result < 0) or np.any(np.diff(result) <= 0):
        raise ValueError(f"{name} must be nonnegative and strictly increasing")
    return result


@dataclass(frozen=True)
class FeatureConfig:
    """Offsets and derivatives use source frames, never container FPS."""

    context_offsets: tuple[int, ...] = (-4, -2, 0, 2, 4)
    confidence_threshold: float = 0.35
    max_derivative_gap: int = 3

    def __post_init__(self) -> None:
        offsets = tuple(self.context_offsets)
        object.__setattr__(self, "context_offsets", offsets)
        if not offsets or 0 not in offsets or sorted(set(offsets)) != list(offsets):
            raise ValueError("context_offsets must be unique, increasing, and include zero")
        if any(type(v) is not int for v in offsets):
            raise ValueError("context_offsets must be integer source-frame offsets")
        if not 0 <= self.confidence_threshold <= 1 or self.max_derivative_gap < 1:
            raise ValueError("Invalid feature confidence or derivative gap")


@dataclass
class PoseFeatures:
    values: np.ndarray
    reflection_sign: np.ndarray
    source_frames: np.ndarray
    analysis_frames: np.ndarray
    valid_frames: np.ndarray
    observed_fraction: np.ndarray
    motion_extent: float
    config: FeatureConfig
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def mirrored_values(self) -> np.ndarray:
        """Horizontal reflection with anatomical joint names unchanged."""
        return self.values * self.reflection_sign[None, :]


def pose_features(
    pose_sequence: Sequence[Any],
    video_width: int,
    video_height: int,
    source_frame_indices: Sequence[int] | None = None,
    *,
    config: FeatureConfig | None = None,
) -> PoseFeatures:
    """Encode PoseResult objects or serialized dictionaries without labels.

    Coordinates must be normalized to the supplied (possibly resized) canvas.
    Gaps remain gaps: context offsets missing in the source-frame map are zero
    with an explicit presence bit; large gaps never become one-frame motion.
    Interpolated joints are represented separately from directly observed ones.
    """
    cfg = config or FeatureConfig()
    if (
        not np.isfinite(video_width)
        or not np.isfinite(video_height)
        or min(video_width, video_height) <= 0
    ):
        raise ValueError("video_width and video_height must describe the pose canvas")
    n, k = len(pose_sequence), len(JOINT_NAMES)
    analysis = _integers([_field(p, "frame_index") for p in pose_sequence], "analysis frames")
    source = _integers(
        list(source_frame_indices) if source_frame_indices is not None else analysis.tolist(),
        "source frames",
    )
    if len(source) != n:
        raise ValueError("source frame map must have one entry per pose")
    xy = np.zeros((n, k, 2), dtype=np.float64)
    confidence = np.zeros((n, k), dtype=np.float64)
    interpolated = np.zeros((n, k), dtype=bool)
    lookup = {name: i for i, name in enumerate(JOINT_NAMES)}
    for t, pose in enumerate(pose_sequence):
        found: set[str] = set()
        for point in _field(pose, "keypoints", []):
            name = _field(point, "name")
            if name not in lookup:
                continue
            if name in found:
                raise ValueError(f"Duplicate keypoint {name} at frame {analysis[t]}")
            found.add(name)
            x, y, score = (_field(point, key) for key in ("x", "y", "confidence"))
            if not all(
                isinstance(v, (int, float, np.number)) and np.isfinite(v) for v in (x, y, score)
            ):
                continue
            j = lookup[name]
            # Coordinates outside the image can be legitimate. Extreme values
            # are invalid data, not a very long limb.
            if max(abs(x), abs(y)) > 4 or not 0 <= score <= 1:
                continue
            xy[t, j] = (x * video_width, y * video_height)
            confidence[t, j] = score
            interpolated[t, j] = bool(_field(point, "is_interpolated", False))
    usable = confidence >= cfg.confidence_threshold
    # Zero confidence is never evidence, even with a threshold of zero.
    usable &= confidence > 0
    observed = usable & ~interpolated
    hip_ids = [lookup["left_hip"], lookup["right_hip"]]
    shoulder_ids = [lookup["left_shoulder"], lookup["right_shoulder"]]
    wrist_ids = [lookup["left_wrist"], lookup["right_wrist"]]
    # An interpolated anchor can otherwise manufacture apparent wrist motion.
    # Only directly observed hips/torso establish a reference coordinate system.
    center_valid = np.all(observed[:, hip_ids], axis=1)
    torso_valid = center_valid & np.all(observed[:, shoulder_ids], axis=1)
    centers = xy[:, hip_ids].mean(axis=1)
    shoulders = xy[:, shoulder_ids].mean(axis=1)
    lengths = np.linalg.norm(shoulders - centers, axis=1)
    scale_values = lengths[torso_valid & (lengths >= 1.0)]
    scale = float(np.median(scale_values)) if len(scale_values) else None
    valid_xy = usable & center_valid[:, None]
    relative = np.zeros_like(xy)
    if scale is not None:
        relative = (xy - centers[:, None, :]) / scale
        relative[~valid_xy] = 0
    else:
        valid_xy[:] = False
    # Clip extreme normalization artifacts while retaining a missing mask.
    relative = np.clip(relative, -8.0, 8.0)
    velocity = np.zeros_like(relative)
    velocity_valid = np.zeros((n, k), dtype=bool)
    for t in range(n):
        lo, hi = max(0, t - 1), min(n - 1, t + 1)
        if hi == lo:
            continue
        if any(source[b] - source[a] > cfg.max_derivative_gap for a, b in ((lo, t), (t, hi))):
            continue
        valid = (
            valid_xy[lo] & valid_xy[t] & valid_xy[hi] & observed[lo] & observed[t] & observed[hi]
        )
        velocity[t, valid] = (relative[hi, valid] - relative[lo, valid]) / float(
            source[hi] - source[lo]
        )
        velocity_valid[t] = valid
    # A convex linear head trained on equal-weight reflected copies must assign
    # zero weight to reflection-odd x/vx terms. Explicit nonlinear EVEN features
    # retain horizontal geometry and motion while preserving reflection symmetry.
    absolute_x = np.abs(relative[:, :, :1])
    relative_speed = np.linalg.norm(velocity, axis=2, keepdims=True)
    base = np.concatenate(
        (
            relative,
            confidence[:, :, None],
            valid_xy[:, :, None],
            (observed & valid_xy)[:, :, None],
            (interpolated & valid_xy)[:, :, None],
            velocity,
            velocity_valid[:, :, None],
            absolute_x,
            relative_speed,
        ),
        axis=2,
    ).reshape(n, JOINT_FEATURE_COUNT * k)
    base_sign = np.tile(
        np.array(
            [-1.0 if name in {"relative_x", "relative_vx"} else 1.0 for name in JOINT_FEATURE_NAMES]
        ),
        k,
    )
    rows = {int(frame): i for i, frame in enumerate(source)}
    contexts, signs = [], []
    for offset in cfg.context_offsets:
        context = np.zeros((n, base.shape[1] + 1), dtype=float)
        for t, frame in enumerate(source):
            other = rows.get(int(frame) + offset)
            if other is not None:
                context[t, :-1] = base[other]
                context[t, -1] = 1.0
        contexts.append(context)
        signs.append(np.r_[base_sign, 1.0])
    values = np.concatenate(contexts, axis=1)
    valid_frames = (
        center_valid & (observed.sum(axis=1) >= 4) & np.any(observed[:, wrist_ids], axis=1)
    )
    if scale is None:
        valid_frames[:] = False
    extents = []
    for j in wrist_ids:
        points = relative[valid_xy[:, j] & observed[:, j], j]
        if len(points) >= 3:
            # Robust spatial extent in body-length units, independent of FPS.
            extents.append(
                float(
                    np.linalg.norm(
                        np.quantile(points, 0.9, axis=0) - np.quantile(points, 0.1, axis=0)
                    )
                )
            )
    median_source_step = float(np.median(np.diff(source))) if n > 1 else None
    sampling_warnings = []
    if median_source_step is not None and median_source_step > cfg.max_derivative_gap:
        sampling_warnings.append(
            {
                "code": "source_cadence_exceeds_derivative_gap_limit",
                "message": (
                    "The median original-frame step exceeds the derivative gap limit; "
                    "velocity and context feature coverage may be reduced. "
                    "Generalization across sampling cadences is unvalidated."
                ),
            }
        )
    return PoseFeatures(
        values=values,
        reflection_sign=np.concatenate(signs),
        source_frames=source,
        analysis_frames=analysis,
        valid_frames=valid_frames,
        observed_fraction=observed.mean(axis=1),
        motion_extent=max(extents, default=0.0),
        config=cfg,
        diagnostics={
            "feature_version": FEATURE_VERSION,
            "joint_feature_names": list(JOINT_FEATURE_NAMES),
            "feature_dimension": int(values.shape[1]),
            "scale_pixels": scale,
            "scale_kind": "median_projected_shoulder_to_hip_length",
            "valid_frames": int(valid_frames.sum()),
            "total_frames": n,
            "missing_source_frames": int(source[-1] - source[0] + 1 - n) if n else 0,
            "median_source_frame_step": median_source_step,
            "direct_velocity_joint_samples": int(velocity_valid.sum()),
            "velocity_feature_coverage_all_joint_slots": (
                float(velocity_valid.mean()) if n else None
            ),
            "sampling_warnings": sampling_warnings,
            "source_gap_note": (
                "Source-frame gaps can reflect intentional sampling or missing observations; "
                "the feature extractor does not infer which."
            ),
            "derivative_units": "body_lengths_per_source_frame",
            "interpolated_joint_fraction": float(interpolated.mean()) if n else None,
        },
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def decode_ordered_phases(
    probabilities: np.ndarray,
    valid_frames: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact offline maximum-likelihood decoding and boundary score marginals.

    All three coarse annotation phases must have at least one sampled frame.
    Candidates are valid samples. Missing frames have no likelihood weight.
    This structural prior is appropriate only for one complete annotated swing.
    The marginals are model scores, not calibrated event probabilities.
    """
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != 3 or len(probs) < 3:
        raise ValueError("At least three rows of three phase probabilities are required")
    if not np.isfinite(probs).all() or np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1.0):
        raise ValueError("Invalid phase probabilities")
    n = len(probs)
    valid = np.ones(n, dtype=bool) if valid_frames is None else np.asarray(valid_frames, dtype=bool)
    if valid.shape != (n,):
        raise ValueError("valid_frames shape mismatch")
    logp = np.log(np.clip(probs, 1e-12, 1.0)) * valid[:, None]
    cumulative = np.vstack((np.zeros(3), np.cumsum(logp, axis=0)))
    scores = np.full((n, n), -np.inf)
    for first in range(1, n - 1):
        if not valid[first] or not np.any(valid[:first]):
            continue
        for second in range(first + 1, n):
            if not valid[second]:
                continue
            scores[first, second] = (
                cumulative[first, 0]
                + cumulative[second, 1]
                - cumulative[first, 1]
                + cumulative[n, 2]
                - cumulative[second, 2]
            )
    finite = np.isfinite(scores)
    if not finite.any():
        raise ValueError("No ordered boundaries with directly supported samples")
    best = np.unravel_index(np.argmax(scores), scores.shape)
    weights = np.zeros_like(scores)
    weights[finite] = np.exp(scores[finite] - scores[finite].max())
    weights /= weights.sum()
    path = np.zeros(n, dtype=np.int64)
    path[best[0] :] = 1
    path[best[1] :] = 2
    return {
        "boundary_indices": tuple(int(x) for x in best),
        "boundary_scores": np.stack((weights.sum(axis=1), weights.sum(axis=0))),
        "phase_labels": path,
        "score_kind": "uncalibrated_ordered_sequence_likelihood",
    }


@dataclass(frozen=True)
class TrainingConfig:
    regularization: float = 0.01
    max_iterations: int = 250
    tolerance: float = 1e-8
    mirror_augmentation: bool = True
    class_balance: bool = True
    min_valid_frames: int = 5
    min_motion_extent: float = 0.03

    def __post_init__(self) -> None:
        if not np.isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("regularization must be finite and nonnegative")
        if self.max_iterations < 1 or self.tolerance <= 0 or self.min_valid_frames < 3:
            raise ValueError("Invalid optimization or minimum support configuration")
        if not np.isfinite(self.min_motion_extent) or self.min_motion_extent < 0:
            raise ValueError("Invalid motion support threshold")


@dataclass
class TemporalPhaseModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    feature_config: FeatureConfig
    training_config: TrainingConfig
    metadata: dict[str, Any]

    @classmethod
    def fit(
        cls,
        sequences: Sequence[PoseFeatures],
        labels: Sequence[Sequence[int]],
        *,
        config: TrainingConfig | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> "TemporalPhaseModel":
        """Fit on training clips only; labels are original source-frame boundaries."""
        from scipy.optimize import minimize

        cfg = config or TrainingConfig()
        if not sequences or len(sequences) != len(labels):
            raise ValueError("Nonempty aligned training sequences and boundary labels are required")
        feature_cfg = sequences[0].config
        x_parts, y_parts, sample_weights = [], [], []
        for sequence, boundaries in zip(sequences, labels):
            if (
                sequence.config != feature_cfg
                or sequence.values.shape[1] != sequences[0].values.shape[1]
            ):
                raise ValueError("All training clips must use the same feature transform")
            if len(boundaries) != 2 or any(
                type(v) not in (int, np.int64, np.int32) for v in boundaries
            ):
                raise ValueError(
                    "Each clip requires two integer source-frame annotation boundaries"
                )
            first, second = boundaries
            if not 0 <= first < second:
                raise ValueError("Coarse phase boundaries must be strictly ordered")
            valid = sequence.valid_frames
            if valid.sum() < cfg.min_valid_frames:
                raise ValueError("Training clip has insufficient directly observed pose support")
            y = np.searchsorted([first, second], sequence.source_frames[valid], side="right")
            if len(np.unique(y)) != 3:
                raise ValueError(
                    "Training clip must have observed samples in all three annotation phases"
                )
            variants = [sequence.values[valid]]
            if cfg.mirror_augmentation:
                variants.append(sequence.mirrored_values[valid])
            for x in variants:
                x_parts.append(x)
                y_parts.append(y)
                sample_weights.append(np.full(len(y), 1.0 / (len(y) * len(variants))))
        x = np.concatenate(x_parts)
        y = np.concatenate(y_parts)
        sample_weight = np.concatenate(sample_weights)
        # Every clip contributes equal weight regardless of video duration.
        if cfg.class_balance:
            class_mass = np.bincount(y, weights=sample_weight, minlength=3)
            sample_weight /= class_mass[y]
        sample_weight /= sample_weight.sum()
        # No validation sample, boundary, or held-out statistic enters this fit.
        mean = np.average(x, axis=0, weights=sample_weight)
        variance = np.average((x - mean) ** 2, axis=0, weights=sample_weight)
        scale = np.sqrt(variance)
        scale[scale < 1e-6] = 1.0
        normalized = np.ascontiguousarray(np.clip((x - mean) / scale, -12, 12))
        d = normalized.shape[1]

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            weights, bias = theta[: d * 3].reshape(d, 3), theta[d * 3 :]
            logits = normalized @ weights + bias
            shifted = logits - logits.max(axis=1, keepdims=True)
            logsum = np.log(np.exp(shifted).sum(axis=1))
            loss = np.sum(sample_weight * (logsum - shifted[np.arange(len(y)), y]))
            loss += 0.5 * cfg.regularization * np.sum(weights * weights)
            residual = _softmax(logits)
            residual[np.arange(len(y)), y] -= 1.0
            residual *= sample_weight[:, None]
            grad_w = normalized.T @ residual + cfg.regularization * weights
            grad_b = residual.sum(axis=0)
            return float(loss), np.r_[grad_w.ravel(), grad_b]

        result = minimize(
            objective,
            np.zeros(d * 3 + 3),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": cfg.max_iterations, "ftol": cfg.tolerance, "gtol": cfg.tolerance},
        )
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise RuntimeError("Temporal model optimization produced nonfinite parameters")
        metadata = {
            "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "joint_feature_names": list(JOINT_FEATURE_NAMES),
            "feature_dimension": d,
            "reflection_invariant_horizontal_evidence": [
                "absolute_relative_x",
                "relative_speed",
            ],
            "event_names": list(EVENT_NAMES),
            "decoder_version": DECODER_VERSION,
            "target_semantics": (
                "Penn coarse annotation boundaries; no confirmed physical contact label"
            ),
            "training_clips": len(sequences),
            "training_augmented_frames": len(y),
            "optimizer": "scipy.optimize.L-BFGS-B",
            "optimization_converged": bool(result.success),
            "optimization_message": str(result.message),
            "optimization_iterations": int(result.nit),
            "training_objective": float(result.fun),
            "score_calibrated": False,
            "provenance": dict(provenance or {}),
        }
        # Ensure provenance is safe, portable JSON before model persistence.
        json.dumps(metadata, allow_nan=False)
        return cls(
            mean,
            scale,
            result.x[: d * 3].reshape(d, 3),
            result.x[d * 3 :],
            feature_cfg,
            cfg,
            metadata,
        )

    def phase_probabilities(self, features: PoseFeatures) -> np.ndarray:
        if features.config != self.feature_config or features.values.shape[1] != len(self.mean):
            raise ValueError("Inference feature configuration differs from the trained model")
        if not np.isfinite(features.values).all():
            raise ValueError("Nonfinite inference features")
        if not len(features.values):
            return np.empty((0, 3))

        def predict(values: np.ndarray) -> np.ndarray:
            x = np.clip((values - self.mean) / self.scale, -12, 12)
            return _softmax(x @ self.weights + self.bias)

        probabilities = predict(features.values)
        if self.training_config.mirror_augmentation:
            probabilities = (probabilities + predict(features.mirrored_values)) / 2.0
        probabilities[~features.valid_frames] = 1.0 / 3.0
        return probabilities

    def predict(
        self,
        features: PoseFeatures,
        *,
        timestamps: Sequence[float | None] | None = None,
        timestamps_verified: bool = False,
    ) -> dict[str, Any]:
        """Predict two coarse boundaries with provenance and explicit support.

        Only a separately verified capture timestamp map may produce time
        units. Container/AVI playback FPS is deliberately not accepted here.
        """
        n = len(features.values)
        times: list[float | None] = [None] * n
        if timestamps is not None:
            if len(timestamps) != n:
                raise ValueError("timestamps must align with the pose samples")
            supplied = [float(v) for v in timestamps if v is not None]
            if any(not np.isfinite(v) or v < 0 for v in supplied) or any(
                b <= a for a, b in zip(supplied, supplied[1:])
            ):
                raise ValueError("Provided timestamps must be finite, nonnegative, and increasing")
            if timestamps_verified:
                times = [None if v is None else float(v) for v in timestamps]
        probs = self.phase_probabilities(features)
        reason = None
        if features.valid_frames.sum() < self.training_config.min_valid_frames:
            reason = "insufficient_direct_pose_support"
        elif features.motion_extent < self.training_config.min_motion_extent:
            reason = "insufficient_observed_hand_motion"
        decoded = None
        if reason is None:
            try:
                decoded = decode_ordered_phases(probs, features.valid_frames)
            except ValueError:
                reason = "no_supported_ordered_annotation_boundaries"
        events: dict[str, dict[str, Any]] = {}
        for i, name in enumerate(EVENT_NAMES):
            event: dict[str, Any] = {
                "status": "unavailable" if decoded is None else "estimated",
                "frame_index": None,
                "source_frame": None,
                "sample_index": None,
                "timestamp_seconds": None,
                "timestamp_verified": bool(timestamps_verified),
                "temporal_support": None,
                "score": None,
                "score_kind": "uncalibrated_ordered_sequence_likelihood",
                "evidence": [
                    "learned_body_relative_bidirectional_pose_features",
                    "three_phase_annotation_order_prior",
                ],
                "reason": reason,
                "semantics": "coarse_annotation_boundary_not_confirmed_contact"
                if name == "contact_boundary"
                else "coarse_backswing_annotation_boundary",
            }
            if decoded is not None:
                index = decoded["boundary_indices"][i]
                curve = decoded["boundary_scores"][i]
                cumulative = np.cumsum(curve)
                lo, hi = np.searchsorted(cumulative, [0.1, 0.9]).clip(0, n - 1)
                lo, hi = min(int(lo), index), max(int(hi), index)
                previous_for_lo = np.flatnonzero(features.valid_frames[:lo])
                lower_source = int(features.source_frames[lo])
                if len(previous_for_lo):
                    lower_source = int(features.source_frames[previous_for_lo[-1]]) + 1
                previous_for_selected = np.flatnonzero(features.valid_frames[:index])
                localization_gap = bool(
                    len(previous_for_selected)
                    and features.source_frames[index]
                    - features.source_frames[previous_for_selected[-1]]
                    > 1
                )
                event.update(
                    frame_index=int(features.analysis_frames[index]),
                    source_frame=int(features.source_frames[index]),
                    sample_index=index,
                    timestamp_seconds=times[index],
                    score=float(curve[index]),
                    temporal_support={
                        "source_frame_start": lower_source,
                        "source_frame_end": int(features.source_frames[hi]),
                        "kind": "model_mass_and_observation_gap_not_calibrated_ci",
                        "selected_boundary_follows_observation_gap": localization_gap,
                    },
                )
                if localization_gap:
                    event["reason"] = "boundary_localization_spans_unobserved_source_frames"
                    event["evidence"].append("source_observation_gap_limits_localization")
            events[name] = event
        return {
            "schema_version": MODEL_VERSION,
            "decoder_version": DECODER_VERSION,
            "events": events,
            "source_frame_indices": features.source_frames.tolist(),
            "phase_probabilities": probs.tolist(),
            "phase_labels": decoded["phase_labels"].tolist() if decoded is not None else None,
            "boundary_score_curves": {
                name: decoded["boundary_scores"][i].tolist() if decoded is not None else [None] * n
                for i, name in enumerate(EVENT_NAMES)
            },
            "diagnostics": {
                **features.diagnostics,
                "motion_extent_body_lengths": features.motion_extent,
            },
            "model_metadata": self.metadata,
            "limitations": [
                "Requires one complete swing; has no trained absent-event class.",
                "Penn contact boundary is not verified physical bat-ball contact.",
                "Model scores and support windows are not calibrated uncertainty.",
                "Horizontal reflection invariance assumes unchanged anatomical joint identities.",
            ],
        }

    def predict_pose_sequence(
        self,
        pose_sequence: Sequence[Any],
        *,
        video_width: int,
        video_height: int,
        source_frame_indices: Sequence[int] | None = None,
        timestamps: Sequence[float | None] | None = None,
        timestamps_verified: bool = False,
    ) -> dict[str, Any]:
        features = pose_features(
            pose_sequence,
            video_width,
            video_height,
            source_frame_indices,
            config=self.feature_config,
        )
        return self.predict(
            features, timestamps=timestamps, timestamps_verified=timestamps_verified
        )

    def save(self, path: str | Path) -> str:
        """Write portable NPZ (no pickle) and return its SHA-256 digest."""
        payload = {
            "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "feature_config": asdict(self.feature_config),
            "training_config": asdict(self.training_config),
            "metadata": self.metadata,
        }
        arrays = {
            key: np.asarray(getattr(self, key), dtype=np.float64)
            for key in ("mean", "scale", "weights", "bias")
        }
        payload["parameter_sha256"] = _parameter_checksum(arrays)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream,
                **arrays,
                metadata_json=np.array(json.dumps(payload, sort_keys=True, allow_nan=False)),
            )
        return hashlib.sha256(destination.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: str | Path, *, expected_sha256: str | None = None) -> "TemporalPhaseModel":
        path = Path(path)
        if (
            expected_sha256 is not None
            and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256
        ):
            raise ValueError("Model file SHA-256 mismatch")
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"mean", "scale", "weights", "bias", "metadata_json"}:
                raise ValueError("Unexpected model archive members")
            payload = json.loads(
                str(archive["metadata_json"].item()), parse_constant=_reject_json_constant
            )
            _validate_model_payload(payload)
            arrays = {
                key: np.asarray(archive[key], dtype=np.float64)
                for key in ("mean", "scale", "weights", "bias")
            }
        if (
            payload.get("model_version") != MODEL_VERSION
            or payload.get("feature_version") != FEATURE_VERSION
        ):
            raise ValueError("Unsupported temporal model or feature version")
        if payload.get("parameter_sha256") != _parameter_checksum(arrays):
            raise ValueError("Model parameter checksum mismatch")
        feature_data = payload["feature_config"]
        feature_data["context_offsets"] = tuple(feature_data["context_offsets"])
        feature_cfg = FeatureConfig(**feature_data)
        expected_d = len(feature_cfg.context_offsets) * (len(JOINT_NAMES) * JOINT_FEATURE_COUNT + 1)
        if (
            "feature_dimension" in payload["metadata"]
            and payload["metadata"]["feature_dimension"] != expected_d
        ):
            raise ValueError("Model metadata feature dimensions disagree with configuration")
        if arrays["mean"].shape != (expected_d,) or arrays["scale"].shape != (expected_d,):
            raise ValueError("Invalid model normalization dimensions")
        if arrays["weights"].shape != (expected_d, 3) or arrays["bias"].shape != (3,):
            raise ValueError("Invalid temporal model weight dimensions")
        if any(not np.isfinite(value).all() for value in arrays.values()) or np.any(
            arrays["scale"] <= 0
        ):
            raise ValueError("Model parameters must be finite and scales positive")
        return cls(
            **arrays,
            feature_config=feature_cfg,
            training_config=TrainingConfig(**payload["training_config"]),
            metadata=payload["metadata"],
        )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite number in model metadata: {value}")


def _validate_model_payload(payload: Any) -> None:
    """Keep external NPZ metadata a finite JSON object before it reaches reports.

    Parameter checksums do not cover metadata. Validate the envelope and the
    nested object types used by inference, as well as exponent overflow (1e999),
    which JSON's parse_constant hook alone cannot reject.
    """
    if not isinstance(payload, dict):
        raise ValueError("Model metadata envelope must be an object")
    for name in ("feature_config", "training_config", "metadata"):
        if not isinstance(payload.get(name), dict):
            raise ValueError(f"Model {name} must be an object")
    metadata = payload["metadata"]
    if "provenance" in metadata and not isinstance(metadata["provenance"], dict):
        raise ValueError("Model provenance must be an object")
    expected = {
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "decoder_version": DECODER_VERSION,
        "event_names": list(EVENT_NAMES),
        "joint_feature_names": list(JOINT_FEATURE_NAMES),
    }
    for name, value in expected.items():
        if name in metadata and metadata[name] != value:
            raise ValueError(f"Model metadata {name} disagrees with supported format")
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Model metadata must contain only finite JSON values") from exc


def _parameter_checksum(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.asarray(arrays[name], dtype="<f8", order="C")
        digest.update(name.encode())
        digest.update(json.dumps(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def validate_manifest_splits(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fail closed on clip/media/known-group leakage; unknown athletes stay unknown."""
    seen_ids: set[str] = set()
    ownership: dict[tuple[str, str], str] = {}
    splits: dict[str, int] = {}
    missing_groups, missing_hashes, inspected_test = [], [], []
    group_keys = ("player_id", "athlete_id", "subject_id", "group_id", "source_video_id")
    athlete_keys = {"player_id", "athlete_id", "subject_id"}
    for row in rows:
        clip_id = row.get("clip_id")
        split = row.get("phase_split", row.get("split"))
        if not isinstance(clip_id, str) or not clip_id or clip_id in seen_ids:
            raise ValueError(f"Missing or duplicate manifest clip_id: {clip_id!r}")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split for {clip_id}: {split!r}")
        seen_ids.add(clip_id)
        splits[split] = splits.get(split, 0) + 1
        known_groups = [
            ("athlete_identity" if key in athlete_keys else key, str(row[key]).strip())
            for key in group_keys
            if row.get(key) is not None and str(row[key]).strip()
        ]
        if not any(
            row.get(key) is not None and str(row[key]).strip()
            for key in ("player_id", "athlete_id", "subject_id")
        ):
            missing_groups.append(clip_id)
        # Different annotation or crop ids are insufficient if source media is identical.
        media_identities = [
            (
                "media_content_sha256" if key != "source_jpeg_sequence_sha256" else key,
                str(row[key]).strip().lower(),
            )
            for key in ("media_sha256", "canonical_media_sha256", "source_jpeg_sequence_sha256")
            if row.get(key) and str(row[key]).strip()
        ]
        if not media_identities:
            missing_hashes.append(clip_id)
        identities = known_groups + media_identities
        for identity in identities:
            previous = ownership.setdefault(identity, split)
            if previous != split:
                raise ValueError(
                    f"Cross-split leakage for {identity[0]}={identity[1]}: {previous}/{split}"
                )
        if split == "test" and (
            row.get("previously_inspected")
            or row.get("used_for_tuning")
            or row.get("evaluation_role") == "development"
        ):
            inspected_test.append(clip_id)
    if inspected_test:
        raise ValueError(
            f"Previously inspected development clips cannot be final test: {inspected_test}"
        )
    return {
        "split_counts": splits,
        "clip_media_and_known_group_overlap": False,
        "media_identity_missing_clips": missing_hashes,
        "media_identity_checked_for_all_clips": not missing_hashes,
        "athlete_identity_missing_clips": missing_groups,
        "athlete_disjointness_established": not missing_groups,
        "athlete_disjointness_basis": (
            "provided_athlete_player_subject_identifiers_not_visual_verification"
        ),
        "validation_role": "development_only",
        "independent_test_claim": False,
        "independent_test_note": (
            "Requires a predeclared unseen test set and verified athlete/source grouping; "
            "validation metrics alone cannot establish generalization."
        ),
    }
