"""Explicit source-frame and pixel-coordinate provenance for offline analysis.

Container presentation time is useful for playback; it is NOT evidence of the
camera's capture cadence (e.g. exported slow motion or Penn Action JPEGs).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from app.models.pose import PoseResult


def restore_source_joint_names(poses: list[PoseResult]) -> list[PoseResult]:
    """Undo bilateral label inversion caused by pixel mirroring BEFORE inference.

    This is different from reflecting already-labeled coordinates: a pose model
    assigns left/right on the reflected human image. Coordinates remain in the
    mirrored analysis canvas; AnalysisTimeline restores the source geometry.
    The transform is an involution and never changes confidence or interpolation.
    """

    def source_name(name: str) -> str:
        if name.startswith("left_"):
            return "right_" + name[5:]
        if name.startswith("right_"):
            return "left_" + name[6:]
        return name

    return [
        replace(pose, keypoints=[replace(kp, name=source_name(kp.name)) for kp in pose.keypoints])
        for pose in poses
    ]


@dataclass(frozen=True)
class AnalysisTimeline:
    source_frame_indices: tuple[int, ...]
    source_width: int
    source_height: int
    analysis_width: int
    analysis_height: int
    crop_box: tuple[int, int, int, int] | None = None
    mirrored: bool = False
    presentation_timestamps_seconds: tuple[float, ...] | None = None
    verified_capture_fps: float | None = None

    def __post_init__(self) -> None:
        if any(type(x) is not int or x < 0 for x in self.source_frame_indices):
            raise ValueError("Source frame IDs must be non-negative integers")
        if any(b <= a for a, b in zip(self.source_frame_indices, self.source_frame_indices[1:])):
            raise ValueError("Source frame IDs must be strictly increasing")
        if (
            min(self.source_width, self.source_height, self.analysis_width, self.analysis_height)
            <= 0
        ):
            raise ValueError("Source and analysis image dimensions must be positive")
        x, y, w, h = self.crop_box or (0, 0, self.source_width, self.source_height)
        if (
            min(x, y) < 0
            or min(w, h) <= 0
            or x + w > self.source_width
            or y + h > self.source_height
        ):
            raise ValueError("Crop must be a non-empty rectangle inside the source image")
        pts = self.presentation_timestamps_seconds
        if pts is not None and (
            len(pts) != len(self.source_frame_indices)
            or any(not math.isfinite(t) or t < 0 for t in pts)
            or any(b <= a for a, b in zip(pts, pts[1:]))
        ):
            raise ValueError("Presentation timestamps must match frames and increase")
        if self.verified_capture_fps is not None and (
            not math.isfinite(self.verified_capture_fps) or self.verified_capture_fps <= 0
        ):
            raise ValueError("Verified capture FPS must be positive and finite")

    @property
    def analysis_to_source_matrix(self) -> np.ndarray:
        """Map normalized analysis coordinates to source pixel centers.

        Includes crop, optional resize, and cv2.flip's (width - 1 - x) rule.
        Pose x/y conventions divide pixel coordinates by width/height.
        """
        x, y, w, h = self.crop_box or (0, 0, self.source_width, self.source_height)
        sx, sy = w / self.analysis_width, h / self.analysis_height
        offset_x = x + (sx - 1) / 2
        if self.mirrored:
            offset_x = x + w - (sx + 1) / 2
        return np.array(
            [
                [-w if self.mirrored else w, 0.0, offset_x],
                [0.0, h, y + (sy - 1) / 2],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def source_frame(self, analysis_index: int) -> int:
        if not 0 <= analysis_index < len(self.source_frame_indices):
            raise ValueError("Analysis frame is outside the source-frame mapping")
        return self.source_frame_indices[analysis_index]

    def capture_seconds(self, analysis_index: int) -> float | None:
        source = self.source_frame(analysis_index)
        return source / self.verified_capture_fps if self.verified_capture_fps is not None else None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            schema_version=1,
            coordinate_convention="normalized_analysis_xy_to_source_pixel_centers",
            analysis_to_source_matrix=self.analysis_to_source_matrix.tolist(),
            physical_time_known=self.verified_capture_fps is not None,
        )
        return result


def timeline_from_preprocessing(preprocessing: dict[str, Any]) -> AnalysisTimeline:
    """Require mapping when downsampling; never silently invent source IDs."""
    count = int(preprocessing.get("frame_count", 0))
    source_ids = preprocessing.get("source_frame_indices")
    if source_ids is None:
        original_count = int(preprocessing.get("original_frame_count", count))
        if original_count != count:
            raise ValueError("Downsampled video is missing its source-frame mapping")
        source_ids = list(range(count))
    if len(source_ids) != count:
        raise ValueError("Source-frame mapping length differs from decoded analysis frames")
    if source_ids and "original_frame_count" in preprocessing:
        if max(source_ids) >= int(preprocessing["original_frame_count"]):
            raise ValueError("Source-frame mapping extends beyond the original video")
    width, height = int(preprocessing["video_width"]), int(preprocessing["video_height"])
    crop = preprocessing.get("normalization_crop_box")
    pts = preprocessing.get("presentation_timestamps_seconds")
    return AnalysisTimeline(
        source_frame_indices=tuple(source_ids),
        source_width=int(preprocessing.get("original_video_width", width)),
        source_height=int(preprocessing.get("original_video_height", height)),
        analysis_width=width,
        analysis_height=height,
        crop_box=tuple(crop) if crop is not None else None,
        mirrored=bool(preprocessing.get("flip_horizontal", False)),
        presentation_timestamps_seconds=tuple(pts) if pts is not None else None,
        verified_capture_fps=preprocessing.get("verified_capture_fps"),
    )
