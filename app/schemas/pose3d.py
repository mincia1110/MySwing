from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CANONICAL_3D_JOINTS = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine",
    "thorax",
    "neck",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
CANONICAL_3D_BONES = [
    [0, 1],
    [1, 13],
    [13, 15],
    [0, 2],
    [2, 14],
    [14, 16],
    [0, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [4, 7],
    [7, 9],
    [9, 11],
    [4, 8],
    [8, 10],
    [10, 12],
]


class _Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Pose3DFrame(_Model):
    frame_index: int
    timestamp_sec: float | None = None
    joints: list[Annotated[list[float], Field(min_length=4, max_length=4)]] = Field(
        min_length=17, max_length=17
    )

    @field_validator("joints")
    @classmethod
    def check_confidence(cls, joints):
        if any(not 0 <= joint[3] <= 1 for joint in joints):
            raise ValueError("confidence outside [0,1]")
        return joints


class Pose3DDescriptors(_Model):
    pelvis_rotation_deg_range: float | None = None
    shoulder_rotation_deg_range: float | None = None
    peak_hip_shoulder_separation_deg: float | None = None
    kinematic_sequence_hint: Literal["pelvis_first", "simultaneous", "upper_first", "unclear"] = (
        "unclear"
    )
    trunk_tilt_deg_median: float | None = None
    com_shift_direction: Literal["toward_pitcher", "neutral", "away_from_pitcher", "unclear"] = (
        "unclear"
    )
    head_stability_ratio: float | None = None
    coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    caveats: list[str] = Field(default_factory=list)


class Pose3DResponse(_Model):
    schema_version: Literal["myswing.pose3d.v1"] = "myswing.pose3d.v1"
    status: Literal["available", "unavailable"]
    reason: str | None = None
    backend: str | None = None
    coordinate_space: str = "canonical_rhb_camera_centered"
    batting_direction: Literal["left", "right"] | None = None
    fps: float | None = None
    joint_names: list[str] = Field(default_factory=lambda: list(CANONICAL_3D_JOINTS))
    bones: list[Annotated[list[int], Field(min_length=2, max_length=2)]] = Field(
        default_factory=lambda: [list(b) for b in CANONICAL_3D_BONES]
    )
    frames: list[Pose3DFrame] = Field(default_factory=list)
    descriptors: Pose3DDescriptors | None = None
