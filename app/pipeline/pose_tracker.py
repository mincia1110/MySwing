"""Multi-frame pose tracking, conditioning, and confidence flagging module.

This module provides a PoseTracker class that handles:
- Tracking keypoint identity across consecutive frames (person_id maintenance)
- Interpolating occluded keypoints from adjacent frame data
- Conditioning observed keypoint trajectories for temporal stability
- Flagging low-confidence frames when occlusion exceeds thresholds

Requirements:
- 3.2: Track keypoints across frames, maintain identity with ≤3 frame gap
- 3.3: Interpolate occluded keypoints (≤5 frames, <40% occluded)
- 3.4: Flag low-confidence frames (>5 frames or ≥40% occluded)
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from app.models.pose import Keypoint, PoseResult

logger = logging.getLogger(__name__)

# Tracking constants
MAX_IDENTITY_GAP_FRAMES: int = 3
MAX_INTERPOLATION_GAP_FRAMES: int = 5
MAX_OCCLUSION_RATIO: float = 0.4
MAX_FULL_FRAME_INTERPOLATION_GAP: int = 2
ANALYSIS_KEYPOINT_CONFIDENCE: float = 0.5
DEFAULT_SMOOTHING_WINDOW: int = 5
MIN_SMOOTHING_SAMPLES: int = 3


class PoseTracker:
    """Multi-frame pose tracker with interpolation and temporal conditioning.

    Tracks a person's identity across frames, interpolates missing keypoints
    when occlusion is within acceptable bounds, conditions existing keypoint
    trajectories, and flags frames as low-confidence when thresholds are exceeded.

    Args:
        max_identity_gap: Maximum consecutive frames of tracking loss before
            re-detection is triggered. Defaults to 3.
        max_interpolation_gap: Maximum consecutive occluded frames for which
            interpolation is applied. Defaults to 5.
        max_occlusion_ratio: Maximum ratio of occluded keypoints for
            interpolation to be applied. Defaults to 0.4.
        enable_smoothing: Whether to apply offline temporal conditioning.
            Defaults to False; enable only after dataset-specific validation.
        smoothing_window: Odd number of samples in each local polynomial window.
            Defaults to 5.
    """

    def __init__(
        self,
        max_identity_gap: int = MAX_IDENTITY_GAP_FRAMES,
        max_interpolation_gap: int = MAX_INTERPOLATION_GAP_FRAMES,
        max_occlusion_ratio: float = MAX_OCCLUSION_RATIO,
        max_full_frame_interpolation_gap: int = MAX_FULL_FRAME_INTERPOLATION_GAP,
        min_keypoint_confidence: float = ANALYSIS_KEYPOINT_CONFIDENCE,
        recover_low_confidence: bool = False,
        enable_smoothing: bool = False,
        smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
    ) -> None:
        if smoothing_window < 1 or smoothing_window % 2 == 0:
            raise ValueError("smoothing_window must be a positive odd integer")
        if not 0.0 <= min_keypoint_confidence <= 1.0:
            raise ValueError("min_keypoint_confidence must be between 0 and 1")
        if max_full_frame_interpolation_gap < 0:
            raise ValueError("max_full_frame_interpolation_gap cannot be negative")

        self.max_identity_gap = max_identity_gap
        self.max_interpolation_gap = max_interpolation_gap
        self.max_occlusion_ratio = max_occlusion_ratio
        self.max_full_frame_interpolation_gap = max_full_frame_interpolation_gap
        self.min_keypoint_confidence = min_keypoint_confidence
        self.recover_low_confidence = recover_low_confidence
        self.enable_smoothing = enable_smoothing
        self.smoothing_window = smoothing_window
        self._next_person_id: int = 0

    def _generate_person_id(self) -> int:
        """Generate a new unique person_id."""
        person_id = self._next_person_id
        self._next_person_id += 1
        return person_id

    def track_across_frames(
        self, pose_results: list[PoseResult]
    ) -> list[PoseResult]:
        """Process a sequence of pose results maintaining identity across frames.

        Assigns consistent person_id values across frames. If tracking is lost
        for more than max_identity_gap consecutive frames, a new person_id is
        assigned (re-detection).

        Args:
            pose_results: List of PoseResult objects ordered by frame_index.

        Returns:
            List of PoseResult objects with consistent person_id assignments,
            interpolated and conditioned keypoints where applicable, and
            low-confidence flags set.
        """
        if not pose_results:
            return []

        # Sort by frame_index to ensure correct ordering
        sorted_results = sorted(pose_results, key=lambda r: r.frame_index)

        # Phase 1: Assign person IDs based on tracking gaps
        tracked_results = self._assign_person_ids(sorted_results)

        # Phase 2: Interpolate occluded keypoints
        interpolated_results = self._interpolate_occluded(tracked_results)

        # Phase 3: Condition existing keypoint trajectories offline
        conditioned_results = self._condition_temporally(interpolated_results)

        # Phase 4: Flag low-confidence frames
        flagged_results = self._apply_low_confidence_flags(conditioned_results)

        return flagged_results

    def _assign_person_ids(
        self, sorted_results: list[PoseResult]
    ) -> list[PoseResult]:
        """Assign person IDs based on frame gaps.

        Maintains identity when gap ≤ max_identity_gap frames.
        Assigns new person_id when gap > max_identity_gap frames.
        """
        if not sorted_results:
            return []

        current_person_id = self._generate_person_id()
        result_list: list[PoseResult] = []

        prev_frame_index: int | None = None

        for pose_result in sorted_results:
            if prev_frame_index is not None:
                gap = pose_result.frame_index - prev_frame_index - 1

                if not self._maintain_identity(
                    pose_result, result_list[-1], gap
                ):
                    # Gap exceeds threshold: re-detection, assign new ID
                    current_person_id = self._generate_person_id()

            updated_result = replace(pose_result, person_id=current_person_id)
            result_list.append(updated_result)
            prev_frame_index = pose_result.frame_index

        return result_list

    def _maintain_identity(
        self,
        current: PoseResult,
        previous: PoseResult,
        gap_frames: int,
    ) -> bool:
        """Determine if the current detection is the same person as previous.

        Identity is maintained if the gap between detections is within
        the allowed threshold (≤ max_identity_gap consecutive frames).

        Args:
            current: Current frame's pose result.
            previous: Previous frame's pose result.
            gap_frames: Number of frames between previous and current detection
                where tracking was lost (exclusive of both endpoints).

        Returns:
            True if identity should be maintained, False if re-detection needed.
        """
        return gap_frames <= self.max_identity_gap

    def _interpolate_occluded(
        self,
        pose_sequence: list[PoseResult],
        max_gap: int | None = None,
        max_occlusion_ratio: float | None = None,
    ) -> list[PoseResult]:
        """Interpolate occluded keypoints using adjacent frame data.

        For each frame, if keypoints are missing (occluded) and the occlusion
        is within acceptable bounds (≤ max_gap consecutive frames AND
        < max_occlusion_ratio of keypoints missing), linearly interpolate
        between the nearest preceding and following frames that have those
        keypoints.

        Args:
            pose_sequence: List of PoseResult objects with assigned person_ids.
            max_gap: Maximum consecutive frames of occlusion for interpolation.
                Defaults to self.max_interpolation_gap.
            max_occlusion_ratio: Maximum ratio of missing keypoints for
                interpolation. Defaults to self.max_occlusion_ratio.

        Returns:
            List of PoseResult objects with interpolated keypoints where applicable.
        """
        if max_gap is None:
            max_gap = self.max_interpolation_gap
        if max_occlusion_ratio is None:
            max_occlusion_ratio = self.max_occlusion_ratio

        if len(pose_sequence) < 2:
            return list(pose_sequence)

        # Group by person_id for interpolation within same identity
        person_groups: dict[int, list[tuple[int, PoseResult]]] = {}
        for idx, result in enumerate(pose_sequence):
            if result.person_id not in person_groups:
                person_groups[result.person_id] = []
            person_groups[result.person_id].append((idx, result))

        interpolated = list(pose_sequence)

        for person_id, group in person_groups.items():
            if len(group) < 2:
                continue

            # Collect keypoints with at least one analysis-grade observation.
            # A name seen only at very low confidence is not a recoverable track.
            all_keypoint_names: set[str] = set()
            for _, result in group:
                for kp in result.keypoints:
                    if self._is_reliable_keypoint(kp):
                        all_keypoint_names.add(kp.name)

            # For each frame in the group, check for missing keypoints
            for group_idx in range(len(group)):
                seq_idx, result = group[group_idx]
                present_names = {
                    kp.name
                    for kp in result.keypoints
                    if self._is_reliable_keypoint(kp)
                }
                missing_names = all_keypoint_names - present_names

                if not missing_names:
                    continue

                # Calculate occlusion ratio
                total_expected = len(all_keypoint_names)
                if total_expected == 0:
                    continue
                occlusion_ratio = len(missing_names) / total_expected

                # Find the consecutive occlusion gap for this frame
                occlusion_gap = self._calculate_occlusion_gap(
                    group, group_idx, missing_names
                )

                # Dense partial poses are too ambiguous to reconstruct safely.
                # A very short *complete* detector dropout is different: both
                # surrounding skeletons constrain every joint and can bridge it.
                is_full_frame_dropout = not present_names
                if occlusion_ratio >= max_occlusion_ratio and not (
                    is_full_frame_dropout
                    and occlusion_gap <= self.max_full_frame_interpolation_gap
                ):
                    continue

                if occlusion_gap > max_gap:
                    continue

                # Interpolate missing keypoints from adjacent frames
                interpolated_keypoints = self._linear_interpolate_keypoints(
                    group, group_idx, missing_names
                )

                if interpolated_keypoints:
                    interpolated_names = {
                        keypoint.name for keypoint in interpolated_keypoints
                    }
                    # Replace weak observations instead of appending duplicate
                    # names that downstream lookup order could resolve wrongly.
                    new_keypoints = [
                        keypoint
                        for keypoint in result.keypoints
                        if keypoint.name not in interpolated_names
                    ] + interpolated_keypoints
                    new_confidence = (
                        sum(kp.confidence for kp in new_keypoints) / len(new_keypoints)
                        if new_keypoints
                        else result.overall_confidence
                    )
                    interpolated[seq_idx] = replace(
                        result,
                        keypoints=new_keypoints,
                        overall_confidence=new_confidence,
                        is_low_confidence=(
                            new_confidence < self.min_keypoint_confidence
                        ),
                    )

        return interpolated

    def _calculate_occlusion_gap(
        self,
        group: list[tuple[int, PoseResult]],
        current_group_idx: int,
        missing_names: set[str],
    ) -> int:
        """Calculate the consecutive occlusion gap for missing keypoints.

        Counts how many consecutive frames (including current) have the same
        keypoints missing.

        Returns:
            Number of consecutive frames with these keypoints occluded.
        """
        gap = 1  # Current frame counts

        # Look backward
        for i in range(current_group_idx - 1, -1, -1):
            _, prev_result = group[i]
            prev_present = {
                kp.name
                for kp in prev_result.keypoints
                if self._is_reliable_keypoint(kp)
            }
            if missing_names - prev_present:  # Still missing some
                gap += 1
            else:
                break

        # Look forward
        for i in range(current_group_idx + 1, len(group)):
            _, next_result = group[i]
            next_present = {
                kp.name
                for kp in next_result.keypoints
                if self._is_reliable_keypoint(kp)
            }
            if missing_names - next_present:  # Still missing some
                gap += 1
            else:
                break

        return gap

    def _linear_interpolate_keypoints(
        self,
        group: list[tuple[int, PoseResult]],
        current_group_idx: int,
        missing_names: set[str],
    ) -> list[Keypoint]:
        """Linearly interpolate missing keypoints from adjacent frames.

        Finds the nearest previous and next frames that have the missing
        keypoints and performs linear interpolation based on frame distance.

        Returns:
            List of interpolated Keypoint objects.
        """
        interpolated: list[Keypoint] = []
        current_frame_index = group[current_group_idx][1].frame_index

        for name in missing_names:
            # Find nearest previous frame with this keypoint
            prev_kp: Keypoint | None = None
            prev_frame_idx: int | None = None
            for i in range(current_group_idx - 1, -1, -1):
                _, prev_result = group[i]
                kp = next(
                    (
                        k
                        for k in prev_result.keypoints
                        if k.name == name and self._is_reliable_keypoint(k)
                    ),
                    None,
                )
                if kp is not None:
                    prev_kp = kp
                    prev_frame_idx = prev_result.frame_index
                    break

            # Find nearest next frame with this keypoint
            next_kp: Keypoint | None = None
            next_frame_idx: int | None = None
            for i in range(current_group_idx + 1, len(group)):
                _, next_result = group[i]
                kp = next(
                    (
                        k
                        for k in next_result.keypoints
                        if k.name == name and self._is_reliable_keypoint(k)
                    ),
                    None,
                )
                if kp is not None:
                    next_kp = kp
                    next_frame_idx = next_result.frame_index
                    break

            # Interpolate if we have both endpoints
            if prev_kp is not None and next_kp is not None:
                assert prev_frame_idx is not None
                assert next_frame_idx is not None
                total_dist = next_frame_idx - prev_frame_idx
                if total_dist > 0:
                    t = (current_frame_index - prev_frame_idx) / total_dist
                    # The old 0.5 multiplier made almost every interpolated
                    # point fall below the consumers' 0.5 confidence threshold.
                    # Decay with gap length while retaining short, well-bracketed
                    # observations as usable analysis evidence.
                    missing_span = max(1, total_dist - 1)
                    confidence_decay = max(0.60, 1.0 - 0.08 * missing_span)
                    interpolated.append(
                        Keypoint(
                            x=prev_kp.x + t * (next_kp.x - prev_kp.x),
                            y=prev_kp.y + t * (next_kp.y - prev_kp.y),
                            z=prev_kp.z + t * (next_kp.z - prev_kp.z),
                            confidence=confidence_decay
                            * min(prev_kp.confidence, next_kp.confidence),
                            name=name,
                            is_interpolated=True,
                        )
                    )

        return interpolated

    def _condition_temporally(
        self, pose_sequence: list[PoseResult]
    ) -> list[PoseResult]:
        """Condition existing keypoint trajectories within each identity.

        Each target sample is estimated from a centered local polynomial fit in
        actual frame time. Confidence weights and one robust residual-reweighting
        step reduce the influence of isolated, low-confidence spatial outliers.
        Missing keypoints are never created by this stage.
        """
        if not self.enable_smoothing or len(pose_sequence) < MIN_SMOOTHING_SAMPLES:
            return list(pose_sequence)

        series: dict[
            tuple[int, str], list[tuple[int, int, int, Keypoint]]
        ] = {}
        for sequence_index, result in enumerate(pose_sequence):
            for keypoint_index, keypoint in enumerate(result.keypoints):
                series.setdefault((result.person_id, keypoint.name), []).append(
                    (
                        sequence_index,
                        keypoint_index,
                        result.frame_index,
                        keypoint,
                    )
                )

        conditioned_keypoints = [list(result.keypoints) for result in pose_sequence]
        modified_results: set[int] = set()
        half_window = self.smoothing_window // 2

        for samples in series.values():
            samples.sort(key=lambda sample: sample[2])
            if len(samples) < MIN_SMOOTHING_SAMPLES:
                continue

            for target_index, sample in enumerate(samples):
                sequence_index, keypoint_index, frame_index, keypoint = sample
                start = max(0, target_index - half_window)
                stop = min(len(samples), target_index + half_window + 1)
                local_samples = samples[start:stop]

                coordinates = self._local_polynomial_coordinates(
                    local_samples, frame_index
                )
                if coordinates is None:
                    continue

                conditioned_keypoints[sequence_index][keypoint_index] = replace(
                    keypoint,
                    x=coordinates[0],
                    y=coordinates[1],
                    z=coordinates[2],
                )
                modified_results.add(sequence_index)

        conditioned = list(pose_sequence)
        for sequence_index in modified_results:
            result = pose_sequence[sequence_index]
            keypoints = conditioned_keypoints[sequence_index]
            overall_confidence = (
                sum(keypoint.confidence for keypoint in keypoints) / len(keypoints)
            )
            conditioned[sequence_index] = replace(
                result,
                keypoints=keypoints,
                overall_confidence=overall_confidence,
            )

        return conditioned

    def _local_polynomial_coordinates(
        self,
        samples: list[tuple[int, int, int, Keypoint]],
        target_frame_index: int,
    ) -> tuple[float, float, float] | None:
        """Estimate one target coordinate with confidence-aware local regression."""
        frame_indices = np.asarray(
            [sample[2] for sample in samples], dtype=np.float64
        )
        coordinates = np.asarray(
            [
                (sample[3].x, sample[3].y, sample[3].z)
                for sample in samples
            ],
            dtype=np.float64,
        )
        confidences = np.asarray(
            [sample[3].confidence for sample in samples], dtype=np.float64
        )

        usable = (
            np.isfinite(frame_indices)
            & np.all(np.isfinite(coordinates), axis=1)
            & np.isfinite(confidences)
            & (confidences > 0.0)
        )
        if int(np.count_nonzero(usable)) < MIN_SMOOTHING_SAMPLES:
            return None

        frame_indices = frame_indices[usable]
        coordinates = coordinates[usable]
        confidences = confidences[usable]

        relative_times = frame_indices - float(target_frame_index)
        time_scale = max(float(np.max(np.abs(relative_times))), 1.0)
        relative_times /= time_scale

        base_weights = np.clip(confidences, 0.0, 1.0)
        base_weights /= float(np.max(base_weights))

        initial_fit = self._weighted_polynomial_fit(
            relative_times, coordinates, base_weights, max_degree=2
        )
        if initial_fit is None:
            return None

        initial_prediction, fitted_coordinates, degree = initial_fit
        residual_norms = np.linalg.norm(coordinates - fitted_coordinates, axis=1)
        coordinate_scale = max(float(np.max(np.abs(coordinates))), 1.0)
        numerical_floor = 100.0 * np.finfo(np.float64).eps * coordinate_scale

        if float(np.max(residual_norms)) <= numerical_floor:
            prediction = initial_prediction
        else:
            robust_scale = max(
                1.4826 * float(np.median(residual_norms)), numerical_floor
            )
            cutoff = 1.345 * robust_scale
            robust_weights = np.ones_like(residual_norms)
            large_residuals = residual_norms > cutoff
            robust_weights[large_residuals] = (
                cutoff / residual_norms[large_residuals]
            )

            robust_fit = self._weighted_polynomial_fit(
                relative_times,
                coordinates,
                base_weights * robust_weights,
                max_degree=degree,
            )
            prediction = (
                robust_fit[0] if robust_fit is not None else initial_prediction
            )

        return (float(prediction[0]), float(prediction[1]), float(prediction[2]))

    @staticmethod
    def _weighted_polynomial_fit(
        relative_times: np.ndarray,
        coordinates: np.ndarray,
        weights: np.ndarray,
        max_degree: int,
    ) -> tuple[np.ndarray, np.ndarray, int] | None:
        """Fit the highest supported weighted polynomial up to ``max_degree``."""
        positive_weights = weights > 0.0
        support = int(np.count_nonzero(positive_weights))

        for degree in range(min(max_degree, support - 1), -1, -1):
            design = np.vander(relative_times, N=degree + 1, increasing=True)
            square_root_weights = np.sqrt(weights[positive_weights])[:, None]
            weighted_design = design[positive_weights] * square_root_weights
            weighted_coordinates = (
                coordinates[positive_weights] * square_root_weights
            )
            coefficients, _, rank, _ = np.linalg.lstsq(
                weighted_design, weighted_coordinates, rcond=None
            )
            if rank != degree + 1 or not np.all(np.isfinite(coefficients)):
                continue

            fitted_coordinates = design @ coefficients
            return coefficients[0], fitted_coordinates, degree

        return None

    def _apply_low_confidence_flags(
        self, pose_sequence: list[PoseResult]
    ) -> list[PoseResult]:
        """Apply low-confidence flags to frames exceeding occlusion thresholds.

        Flags frames where:
        - Occlusion persists beyond max_interpolation_gap consecutive frames, OR
        - More than max_occlusion_ratio of keypoints are occluded

        Args:
            pose_sequence: List of PoseResult objects.

        Returns:
            List of PoseResult objects with is_low_confidence flags set.
        """
        if not pose_sequence:
            return []

        # Group by person_id
        person_groups: dict[int, list[tuple[int, PoseResult]]] = {}
        for idx, result in enumerate(pose_sequence):
            if result.person_id not in person_groups:
                person_groups[result.person_id] = []
            person_groups[result.person_id].append((idx, result))

        flagged = list(pose_sequence)

        for person_id, group in person_groups.items():
            if len(group) < 2:
                continue

            # Determine expected analysis-grade keypoints from the group.
            all_keypoint_names: set[str] = set()
            for _, result in group:
                for kp in result.keypoints:
                    if self._is_reliable_keypoint(kp):
                        all_keypoint_names.add(kp.name)

            total_expected = len(all_keypoint_names)
            if total_expected == 0:
                continue

            for group_idx in range(len(group)):
                seq_idx, result = group[group_idx]
                present_names = {
                    kp.name
                    for kp in result.keypoints
                    if self._is_reliable_keypoint(kp)
                }
                missing_names = all_keypoint_names - present_names
                occlusion_ratio = len(missing_names) / total_expected

                # Check occlusion ratio threshold
                if occlusion_ratio >= self.max_occlusion_ratio:
                    flagged[seq_idx] = self._flag_low_confidence(
                        result, 0, occlusion_ratio
                    )
                    continue

                # Check consecutive occlusion gap
                if missing_names:
                    occlusion_gap = self._calculate_occlusion_gap(
                        group, group_idx, missing_names
                    )
                    if occlusion_gap > self.max_interpolation_gap:
                        flagged[seq_idx] = self._flag_low_confidence(
                            result, occlusion_gap, occlusion_ratio
                        )

        return flagged

    def _is_reliable_keypoint(self, keypoint: Keypoint) -> bool:
        """Return whether a keypoint can anchor or satisfy temporal recovery."""
        return (
            not self.recover_low_confidence
            or keypoint.confidence >= self.min_keypoint_confidence
        )

    def _flag_low_confidence(
        self,
        pose_result: PoseResult,
        occlusion_frames: int,
        occlusion_ratio: float,
    ) -> PoseResult:
        """Flag a frame as low-confidence due to excessive occlusion.

        Sets is_low_confidence=True on the PoseResult, indicating it should
        be excluded from downstream analysis.

        Args:
            pose_result: The PoseResult to flag.
            occlusion_frames: Number of consecutive frames with occlusion.
            occlusion_ratio: Ratio of occluded keypoints (0.0 to 1.0).

        Returns:
            Updated PoseResult with is_low_confidence=True.
        """
        logger.debug(
            f"Frame {pose_result.frame_index} flagged as low-confidence: "
            f"occlusion_frames={occlusion_frames}, "
            f"occlusion_ratio={occlusion_ratio:.2f}"
        )
        return replace(pose_result, is_low_confidence=True)
