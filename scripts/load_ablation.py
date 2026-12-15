"""Evaluate eight offline wrist-cue variants with the same baseline hip cue.

Arm bits are torso, direction, persistence. Torso subtracts the midpoint of
both shoulders from the power wrist's x coordinate. Direction requires motion
toward the rear ankle, using stable front-to-rear ankle separation in the
observed image. Persistence requires two consecutive nonzero movements with
the same sign, scored by their mean absolute displacement at the first
interval. All horizontal displacements use the supplied video aspect ratio.
The reference arms 000 and 111 reuse the baseline and relative classifier.

An arm returns the earliest load frame, its source (hip, wrist, both, or
None), and the first wrist-only frame even when hip wins. Frames are original
indices. The original minimum swing length and thresholds apply to all arms.

The contrast for direction combines a rearward sign test with visibility,
separation, and stability requirements on both ankles. Torso also changes
shoulder visibility requirements, and persistence adds a frame to every
enabled observation requirement. Unlike legacy 000, all other wrist arms
require direct, finite observations from one person at unique, consecutive
frames. The eight arms do not separately identify these accompanying effects.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import pairwise, product
from typing import TypedDict

from app.models.pose import PoseResult
from app.pipeline.swing_classifier import MIN_SWING_FRAMES, SwingPhaseClassifier
from scripts.relative_load_experiment import _observed_x, _RelativeWristClassifier


class LoadDetection(TypedDict):
    frame: int | None
    source: str | None
    wrist_frame: int | None


def _wrist_sample(
    pose: PoseResult, classifier: SwingPhaseClassifier, torso: bool, direction: bool
) -> tuple[float, float] | None:
    wrist = _observed_x(pose, classifier._power_wrist)
    if wrist is None:
        return None
    if torso:
        left = _observed_x(pose, "left_shoulder")
        right = _observed_x(pose, "right_shoulder")
        if left is None or right is None:
            return None
        wrist -= (left + right) / 2

    separation = 0.0
    if direction:
        front_name = classifier._front_ankle
        rear_name = "left_ankle" if front_name == "right_ankle" else "right_ankle"
        front = _observed_x(pose, front_name)
        rear = _observed_x(pose, rear_name)
        if front is None or rear is None:
            return None
        separation = (rear - front) * classifier.x_scale
    return wrist, separation


def _wrist_signal(
    poses: list[PoseResult],
    frame_counts: Counter[int],
    classifier: SwingPhaseClassifier,
    torso: bool,
    direction: bool,
    persistence: bool,
) -> list[float | None]:
    samples = [
        _wrist_sample(pose, classifier, torso, direction)
        if frame_counts[pose.frame_index] == 1
        else None
        for pose in poses
    ]
    signals: list[float | None] = [None] * (len(poses) - 1)
    window_size = 3 if persistence else 2
    for i in range(len(poses) - window_size + 1):
        window = poses[i : i + window_size]
        if any(
            right.frame_index != left.frame_index + 1 or right.person_id != left.person_id
            for left, right in pairwise(window)
        ):
            continue
        observed = [sample for sample in samples[i : i + window_size] if sample is not None]
        if len(observed) != window_size:
            continue

        moves = [(right[0] - left[0]) * classifier.x_scale for left, right in pairwise(observed)]
        if direction:
            separations = [sample[1] for sample in observed]
            smallest, largest = min(separations), max(separations)
            threshold = classifier.ankle_stabilize_threshold
            if largest - smallest > threshold:
                continue
            if smallest > threshold:
                rear_direction = 1
            elif largest < -threshold:
                rear_direction = -1
            else:
                continue
            if not all(move * rear_direction > 0 for move in moves):
                continue
        elif persistence and not (
            all(move > 0 for move in moves) or all(move < 0 for move in moves)
        ):
            continue

        signals[i] = sum(abs(move) for move in moves) / len(moves)
    return signals


def _detection(hip_frame: int | None, wrist_frame: int | None) -> LoadDetection:
    if hip_frame is None:
        return {
            "frame": wrist_frame,
            "source": "wrist" if wrist_frame is not None else None,
            "wrist_frame": wrist_frame,
        }
    if wrist_frame is None or hip_frame < wrist_frame:
        return {"frame": hip_frame, "source": "hip", "wrist_frame": wrist_frame}
    return {
        "frame": wrist_frame,
        "source": "both" if hip_frame == wrist_frame else "wrist",
        "wrist_frame": wrist_frame,
    }


def evaluate(
    poses: Sequence[PoseResult], batting_direction: str, width: float, height: float
) -> dict[str, LoadDetection]:
    """Return original load frames and their evidence source for arms 000 through 111."""
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError("video dimensions must be positive finite numbers")
    classifier = SwingPhaseClassifier(
        batting_direction=batting_direction.lower(), video_width=width, video_height=height
    )
    ordered = sorted(poses, key=lambda pose: pose.frame_index)
    frame_counts = Counter(pose.frame_index for pose in ordered)
    has_minimum_length = len(ordered) >= MIN_SWING_FRAMES
    unavailable: list[float | None] = [None] * max(0, len(ordered) - 1)
    hip_frame = None
    if has_minimum_length:
        hip_signal = classifier._compute_hip_backward_signal(ordered)
        hip_frame = classifier._find_stance_to_load(ordered, hip_signal, unavailable)

    results: dict[str, LoadDetection] = {}
    for torso, direction, persistence in product((False, True), repeat=3):
        arm = f"{int(torso)}{int(direction)}{int(persistence)}"
        if not has_minimum_length:
            results[arm] = _detection(None, None)
            continue

        if arm == "000":
            wrist_signal = classifier._compute_hand_backward_signal(ordered)
        elif arm == "111":
            relative = _RelativeWristClassifier(
                batting_direction=batting_direction.lower(),
                video_width=width,
                video_height=height,
            )
            wrist_signal = relative._compute_hand_backward_signal(ordered)
        else:
            wrist_signal = _wrist_signal(
                ordered, frame_counts, classifier, torso, direction, persistence
            )
        wrist_frame = classifier._find_stance_to_load(ordered, unavailable, wrist_signal)
        results[arm] = _detection(hip_frame, wrist_frame)
    return results
