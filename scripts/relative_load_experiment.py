"""Compare baseline and body-relative wrist load cues on normalized pose data.

Call compare(poses, batting_direction, width, height) with the actual video
dimensions. Both arms run the existing pose classifier, including its original
hip cue. The candidate changes only the power-wrist signal.

The wrist must move rearward relative to the shoulder midpoint on both
intervals of a directly observed, same-person three-frame sequence. The
projected rear-minus-front ankle separation must have a consistent sign,
exceed the existing ankle stability threshold in magnitude, and vary by no
more than that threshold over the three frames. Both horizontal signals use
width / height, as in the baseline. The classifier applies its existing hand
threshold to the mean of the two wrist movements at the first interval.

The returned frames are original frame indices. Missing load events are None
(JSON null). This experiment does not change the production classifier.
"""

import math
from collections import Counter
from collections.abc import Sequence

from app.models.bat import BatTrajectory
from app.models.enums import SwingPhase
from app.models.pose import PoseResult
from app.pipeline.swing_classifier import KEYPOINT_CONFIDENCE_THRESHOLD, SwingPhaseClassifier


def _observed_x(pose: PoseResult, name: str) -> float | None:
    for kp in pose.keypoints:
        if (
            kp.name == name
            and not kp.is_interpolated
            and math.isfinite(kp.confidence)
            and kp.confidence >= KEYPOINT_CONFIDENCE_THRESHOLD
            and math.isfinite(kp.x)
        ):
            return kp.x
    return None


class _RelativeWristClassifier(SwingPhaseClassifier):
    def _compute_hand_backward_signal(self, pose_sequence: list[PoseResult]) -> list[float | None]:
        """Align confirmed mean wrist movements to their first interval."""
        rear_ankle = "left_ankle" if self._front_ankle == "right_ankle" else "right_ankle"
        ankle_threshold = self.ankle_stabilize_threshold
        samples = []
        frame_counts = Counter(pose.frame_index for pose in pose_sequence)
        for pose in pose_sequence:
            wrist = _observed_x(pose, self._power_wrist)
            left_shoulder = _observed_x(pose, "left_shoulder")
            right_shoulder = _observed_x(pose, "right_shoulder")
            front = _observed_x(pose, self._front_ankle)
            rear = _observed_x(pose, rear_ankle)
            if (
                frame_counts[pose.frame_index] != 1
                or wrist is None
                or left_shoulder is None
                or right_shoulder is None
                or front is None
                or rear is None
            ):
                samples.append(None)
                continue
            shoulder_midpoint = (left_shoulder + right_shoulder) / 2
            samples.append((wrist - shoulder_midpoint, (rear - front) * self.x_scale))

        signals: list[float | None] = [None] * max(0, len(pose_sequence) - 1)
        for i in range(len(pose_sequence) - 2):
            first, middle, last = pose_sequence[i : i + 3]
            if not (
                first.frame_index + 1 == middle.frame_index == last.frame_index - 1
                and first.person_id == middle.person_id == last.person_id
            ):
                continue

            start, midpoint, end = samples[i : i + 3]
            if start is None or midpoint is None or end is None:
                continue

            separations = (start[1], midpoint[1], end[1])
            smallest, largest = min(separations), max(separations)
            if largest - smallest > ankle_threshold:
                continue
            if smallest > ankle_threshold:
                rear_direction = 1
            elif largest < -ankle_threshold:
                rear_direction = -1
            else:
                continue

            first_move = (midpoint[0] - start[0]) * self.x_scale * rear_direction
            second_move = (end[0] - midpoint[0]) * self.x_scale * rear_direction
            if first_move > 0 and second_move > 0:
                signals[i] = (first_move + second_move) / 2
        return signals


def compare(
    poses: Sequence[PoseResult], batting_direction: str, width: float, height: float
) -> dict[str, int | None]:
    """Return stance-to-load frames from the baseline and candidate classifiers."""
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError("video dimensions must be positive finite numbers")
    ordered = sorted(poses, key=lambda pose: pose.frame_index)
    result: dict[str, int | None] = {}
    for key, classifier_type in (
        ("baseline_frame", SwingPhaseClassifier),
        ("candidate_frame", _RelativeWristClassifier),
    ):
        classifier = classifier_type(
            batting_direction=batting_direction.lower(),
            video_width=width,
            video_height=height,
        )
        result[key] = next(
            (
                transition.frame_index
                for transition in classifier.find_transition_frames(ordered, BatTrajectory())
                if transition.from_phase == SwingPhase.STANCE
                and transition.to_phase == SwingPhase.LOAD
            ),
            None,
        )
    return result
