"""Camera axes x right, y down, z away. Motion statistics use reliable samples only."""

import numpy as np

from app.schemas.pose3d import Pose3DDescriptors, Pose3DFrame


def _peak_time(angles, times):
    dt = np.diff(times)
    if np.any(dt <= 0):
        return None
    speed = np.abs(np.diff(angles) / dt)
    peaks = np.flatnonzero(np.isclose(speed, speed.max()))
    if len(peaks) != 1 or speed.max() < 1e-6:
        return None
    i = peaks[0]
    return (times[i] + times[i + 1]) / 2


def compute_descriptors(
    frames: list[Pose3DFrame],
    *,
    total_frames: int | None = None,
    root_relative=False,
    estimated_depth=False,
) -> Pose3DDescriptors:
    """Coverage counts valid torsos over requested frames. Require majority support."""
    d = Pose3DDescriptors(caveats=["monocular_depth_uncertain"])
    if estimated_depth:
        d.caveats.append("depth_estimated_from_2d_monocular_pose")
    ordered = sorted(frames, key=lambda f: f.frame_index)
    total = max(len(frames), total_frames or 0)
    valid = []
    for f in ordered:
        j = np.asarray(f.joints)
        if (
            min(j[0, 3], j[4, 3], j[1, 3], j[2, 3], j[7, 3], j[8, 3]) >= 0.5
            and np.linalg.norm(j[4, :3] - j[0, :3]) > 1e-6
        ):
            valid.append(f)
    d.coverage_ratio = len(valid) / total if total else 0
    if len(valid) < 2 or d.coverage_ratio < 0.5:
        d.caveats.append("insufficient_joint_coverage")
        return d
    if d.coverage_ratio < 1:
        d.caveats.append("partial_joint_coverage")
    joints = np.array([f.joints for f in valid])
    xyz = joints[:, :, :3]
    trunk = xyz[:, 4] - xyz[:, 0]
    lengths = np.linalg.norm(trunk, axis=1)
    scale = np.median(lengths)
    d.trunk_tilt_deg_median = float(
        np.median(np.degrees(np.arccos((-trunk[:, 1] / lengths).clip(-1, 1))))
    )
    head = xyz[joints[:, 6, 3] >= 0.5, 6]
    if len(head) >= max(2, total / 2):
        d.head_stability_ratio = float(np.max(np.linalg.norm(head - head[0], axis=1)) / scale)
    else:
        d.caveats.append("insufficient_head_coverage")
    if root_relative:
        d.caveats.append("root_relative_translation_unavailable")
    else:
        # Pelvis displacement approximates COM for a canonical side view.
        shift = (xyz[-1, 0, 0] - xyz[0, 0, 0]) / scale
        d.com_shift_direction = (
            "neutral"
            if abs(shift) < 0.1
            else ("toward_pitcher" if shift > 0 else "away_from_pitcher")
        )
        d.caveats.append("pelvis_shift_assumes_pitcher_at_positive_x")
    if estimated_depth:
        return d
    angles = []
    for left, right, field in [
        (1, 2, "pelvis_rotation_deg_range"),
        (7, 8, "shoulder_rotation_deg_range"),
    ]:
        axis = xyz[:, right] - xyz[:, left]
        if np.any(np.hypot(axis[:, 0], axis[:, 2]) < 1e-6):
            d.caveats.append("degenerate_" + field)
            continue
        yaw = np.degrees(np.unwrap(np.arctan2(axis[:, 2], axis[:, 0])))
        setattr(d, field, float(np.ptp(yaw)))
        angles.append(yaw)
    if len(angles) == 2:
        hip, shoulder = angles
        d.peak_hip_shoulder_separation_deg = float(
            np.max(np.abs((hip - shoulder + 180) % 360 - 180))
        )
        if len(valid) >= 3 and len(valid) == total:
            times = np.array(
                [f.timestamp_sec for f in valid]
                if all(f.timestamp_sec is not None for f in valid)
                else [f.frame_index for f in valid]
            )
            a, b = _peak_time(hip, times), _peak_time(shoulder, times)
            if a is not None and b is not None:
                d.kinematic_sequence_hint = (
                    "simultaneous" if a == b else ("pelvis_first" if a < b else "upper_first")
                )
    if d.kinematic_sequence_hint == "unclear":
        d.caveats.append("insufficient_sequence_evidence")
    return d
