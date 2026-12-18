"""Optional lifting isolated from the main analysis."""

from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import Settings, settings
from app.models.pose import PoseResult
from app.schemas.pose3d import Pose3DResponse

from .mediapipe_world import MediaPipeWorldPose3DBackend
from .onnx_lifter import OnnxPose3DLifter


class Pose3DService:
    def __init__(self, config: Settings = settings):
        self.config = config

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
        mode = self.config.pose3d_backend
        if not self.config.pose3d_enabled or mode == "off":
            return Pose3DResponse(status="unavailable", reason="pose3d_disabled")
        kwargs = dict(
            video_path=video_path,
            fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
            batting_direction=batting_direction,
        )
        if mode in ("auto", "onnx_lifter"):
            try:
                lifter = OnnxPose3DLifter(
                    self.config.pose3d_onnx_model_path,
                    self.config.pose3d_cache_dir,
                    self.config.pose3d_onnx_auto_download,
                )
                response = lifter.lift(poses, **kwargs)
                if mode == "onnx_lifter" or response.status == "available":
                    return response
            except SoftTimeLimitExceeded:
                raise
            except Exception:
                if mode == "onnx_lifter":
                    return Pose3DResponse(status="unavailable", reason="onnx_lift_failed")
        try:
            return MediaPipeWorldPose3DBackend().lift(poses, **kwargs)
        except SoftTimeLimitExceeded:
            raise
        except Exception:
            return Pose3DResponse(status="unavailable", reason="pose3d_lift_failed")
