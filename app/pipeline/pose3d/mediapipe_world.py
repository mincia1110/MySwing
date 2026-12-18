"""World landmarks from the original video or explicitly approximate 2D projection."""

import logging
from importlib.util import find_spec

import numpy as np
from celery.exceptions import SoftTimeLimitExceeded

from app.models.pose import PoseResult
from app.pipeline.constants import MEDIAPIPE_TO_ESSENTIAL
from app.schemas.pose3d import Pose3DResponse

from .base import canonical, normalized, result


def pose_2d_pseudo_3d(
    poses, *, fps=None, frame_width=None, frame_height=None, batting_direction="right"
):
    """Center normalized camera positions in width units. Add a shallow limb depth prior."""
    aspect = frame_height / frame_width if frame_height and frame_width else 1.0
    samples = []
    for pose in poses:
        j = normalized(pose)
        j[:, 0] -= 0.5
        j[:, 1] = (j[:, 1] - 0.5) * aspect
        torso = np.linalg.norm(j[4, :2] - j[0, :2])
        # Forearms ahead of the torso, knees slightly bent. Never infer axial twist.
        j[:, 2] = torso * np.array(
            [0, 0, 0, 0, 0, -0.05, -0.1, 0, 0, -0.12, -0.12, -0.3, -0.3, -0.1, -0.1, 0, 0]
        )
        samples.append((pose.frame_index, j))
    return result(
        "pseudo_3d_kinematic",
        samples,
        len(poses),
        fps,
        batting_direction,
        caveats=() if frame_height and frame_width else ("unknown_frame_aspect_ratio",),
    )


def _world_samples(video_path, indices, left):
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(video_path)
    samples = []
    try:
        if not capture.isOpened():
            return []
        with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as detector:
            for index in sorted(indices):
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    continue
                ok, image = capture.read()
                if not ok:
                    continue
                landmarks = detector.process(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                ).pose_world_landmarks
                if landmarks is None:
                    continue
                # Reflect the original video's world positions after inference to retain anatomy.
                points = {}
                for i, name in MEDIAPIPE_TO_ESSENTIAL.items():
                    lm = landmarks.landmark[i]
                    points[name] = (-lm.x if left else lm.x, lm.y, lm.z, lm.visibility)
                samples.append((index, canonical(points)))
    finally:
        capture.release()
    return samples


class MediaPipeWorldPose3DBackend:
    name = "mediapipe_world"

    def is_available(self) -> bool:
        return find_spec("mediapipe") is not None

    def lift(
        self,
        poses: list[PoseResult],
        *,
        video_path: str | None = None,
        fps: float | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        batting_direction: str = "right",
    ) -> Pose3DResponse:
        if video_path and poses:
            try:
                samples = _world_samples(
                    video_path, {p.frame_index for p in poses}, batting_direction == "left"
                )
                response = result(
                    self.name, samples, len(poses), fps, batting_direction, root_relative=True
                )
                if response.status == "available":
                    return response
            except SoftTimeLimitExceeded:
                raise
            except Exception:
                logging.getLogger(__name__).warning("World pose extraction failed", exc_info=True)
        return pose_2d_pseudo_3d(
            poses,
            fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
            batting_direction=batting_direction,
        )
