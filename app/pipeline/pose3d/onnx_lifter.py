"""CPU adapter for canonical-order float32 [1,17,2|3] -> [1,17,3] models.

Optional third input is confidence. Output is assumed pelvis-relative. Only an
explicit operator-supplied HTTPS model URL can initiate an opt-in download.
"""

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from celery.exceptions import SoftTimeLimitExceeded

from app.core.config import settings
from app.models.pose import PoseResult
from app.schemas.pose3d import Pose3DResponse

from .base import normalized, result, usable


class OnnxPose3DLifter:
    name = "onnx_lifter"

    def __init__(self, model_path=None, cache_dir=None, auto_download=None):
        source = str(model_path or settings.pose3d_onnx_model_path or "")
        cache = Path(cache_dir or settings.pose3d_cache_dir)
        self.url = source if source.startswith("https://") else None
        self.download = (
            settings.pose3d_onnx_auto_download if auto_download is None else auto_download
        )
        if self.url:
            self.path = cache / (hashlib.sha256(source.encode()).hexdigest() + ".onnx")
        else:
            self.path = Path(source) if source else cache / "pose3d.onnx"

    def is_available(self) -> bool:
        return self.path.is_file() or bool(self.url and self.download)

    def _fetch(self):
        import httpx

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", self.url, timeout=30) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as file:
                temp = Path(file.name)
                try:
                    for chunk in response.iter_bytes():
                        if file.tell() + len(chunk) > 256 * 1024**2:
                            raise ValueError("model too large")
                        file.write(chunk)
                    file.flush()
                    temp.replace(self.path)
                finally:
                    temp.unlink(missing_ok=True)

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
        try:
            if not self.is_available():
                return Pose3DResponse(
                    status="unavailable", backend=self.name, reason="model_missing"
                )
            import onnxruntime as ort

            if not self.path.is_file():
                self._fetch()
            session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
            (inp,) = session.get_inputs()
            (out,) = session.get_outputs()
            for shape in [inp.shape, out.shape]:
                if (
                    len(shape) != 3
                    or (isinstance(shape[0], int) and shape[0] != 1)
                    or shape[1] != 17
                ):
                    raise ValueError("unexpected joint layout")
            channels = inp.shape[-1]
            if channels not in (2, 3) or out.shape[-1] != 3:
                raise ValueError("unexpected channels")
            samples = []
            for pose in poses:
                j = normalized(pose)
                if not usable(j):
                    continue
                data = j[None, :, [0, 1, 3][:channels]].astype(np.float32)
                (xyz,) = session.run(None, {inp.name: data})
                if xyz.shape != (1, 17, 3) or not np.isfinite(xyz).all():
                    raise ValueError("invalid output")
                j[:, :3] = xyz[0]
                samples.append((pose.frame_index, j))
            return result(
                self.name, samples, len(poses), fps, batting_direction, root_relative=True
            )
        except SoftTimeLimitExceeded:
            raise
        except Exception:
            return Pose3DResponse(
                status="unavailable", backend=self.name, reason="onnx_lift_failed"
            )
