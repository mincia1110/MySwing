"""Shared anatomy. Upstream normalized poses already use the mirrored RHB view."""

from typing import Protocol

import numpy as np

from app.models.pose import PoseResult
from app.schemas.pose3d import CANONICAL_3D_JOINTS, Pose3DFrame, Pose3DResponse

from .descriptors import compute_descriptors


class Pose3DBackend(Protocol):
    name: str

    def is_available(self) -> bool: ...
    def lift(
        self,
        poses: list[PoseResult],
        *,
        video_path: str | None = None,
        fps: float | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        batting_direction: str = "right",
    ) -> Pose3DResponse: ...


def canonical(points: dict) -> np.ndarray:
    joints = np.array([points.get(name, (0, 0, 0, 0)) for name in CANONICAL_3D_JOINTS], dtype=float)
    if "nose" in points:
        joints[6] = points["nose"]
    joints[~np.isfinite(joints).all(axis=1)] = 0
    joints[:, 3] = joints[:, 3].clip(0, 1)
    for target, a, b, t in [(0, 1, 2, 0.5), (4, 7, 8, 0.5), (3, 0, 4, 0.5), (5, 4, 6, 0.45)]:
        joints[target] = (1 - t) * joints[a] + t * joints[b]
        joints[target, 3] = min(joints[a, 3], joints[b, 3])
    return joints


def normalized(pose: PoseResult) -> np.ndarray:
    return canonical({k.name: (k.x, k.y, k.z, k.confidence) for k in pose.keypoints})


def usable(joints: np.ndarray) -> bool:
    return (
        min(joints[0, 3], joints[4, 3]) >= 0.5
        and np.linalg.norm(joints[0, :2] - joints[4, :2]) > 1e-6
    )


def result(name, samples, total, fps, direction, *, root_relative=False, caveats=()):
    frames = [
        Pose3DFrame(frame_index=i, timestamp_sec=i / fps if fps else None, joints=j.tolist())
        for i, j in samples
        if usable(j)
    ]
    if not frames or len(frames) * 2 < total:
        return Pose3DResponse(
            status="unavailable", reason="insufficient_pose_coverage", backend=name
        )
    descriptors = compute_descriptors(
        frames,
        total_frames=total,
        root_relative=root_relative,
        estimated_depth=name == "pseudo_3d_kinematic",
    )
    descriptors.caveats.extend(caveats)
    return Pose3DResponse(
        status="available",
        backend=name,
        frames=frames,
        fps=fps,
        batting_direction=direction,
        descriptors=descriptors,
    )
