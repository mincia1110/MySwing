import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.models.pose import Keypoint, PoseResult
from app.pipeline.pose3d import Pose3DService
from app.pipeline.pose3d.descriptors import compute_descriptors
from app.pipeline.pose3d.onnx_lifter import OnnxPose3DLifter
from app.schemas.pose3d import CANONICAL_3D_BONES, Pose3DFrame


def pose(index=0):
    points = [
        Keypoint(x, y, 0, 1, side + "_" + part)
        for side, x in [("left", 0.3), ("right", 0.7)]
        for part, y in [("hip", 0.7), ("shoulder", 0.3)]
    ]
    return PoseResult(index, points, 1, True, 1, False)


@pytest.fixture
def service(tmp_path):
    return Pose3DService(Settings(pose3d_cache_dir=str(tmp_path), pose3d_backend="auto"))


def test_projection(service):
    r = service.lift(
        [pose(), pose(12)], fps=24, frame_width=800, frame_height=400, batting_direction="left"
    )
    assert r.backend == "pseudo_3d_kinematic"
    assert "depth_estimated_from_2d_monocular_pose" in r.descriptors.caveats
    assert r.frames[1].timestamp_sec == 0.5 and r.frames[0].frame_index == 0
    assert r.frames[0].joints[1] == pytest.approx([-0.2, 0.1, 0, 1])
    assert r.descriptors.pelvis_rotation_deg_range is None
    assert r.descriptors.head_stability_ratio is None
    assert len(CANONICAL_3D_BONES) == 16


def test_missing(service):
    assert service.lift([]).status == "unavailable"
    weak = pose()
    weak.keypoints[0].confidence = 0.1
    assert service.lift([weak]).status == "unavailable"
    service.config.pose3d_backend = "onnx_lifter"
    assert service.lift([pose()]).reason == "model_missing"
    service.config.pose3d_backend = "off"
    assert service.lift([pose()]).status == "unavailable"


@pytest.mark.parametrize("row", [[0, 0, 1], [0, 0, float("nan"), 1], [0, 0, 0, 2]])
def test_shape(row):
    with pytest.raises(ValidationError):
        Pose3DFrame(frame_index=1, joints=[row] * 17)
    with pytest.raises(ValidationError):
        Pose3DFrame(frame_index=1, joints=[])


def test_world(service, monkeypatch):
    import cv2

    cap = MagicMock()
    cap.read.return_value = True, np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: cap)
    detector = MagicMock()
    lm = [SimpleNamespace(x=float(i), y=0.0, z=0.0, visibility=0.9) for i in range(33)]
    detector.__enter__.return_value.process.return_value = SimpleNamespace(
        pose_world_landmarks=SimpleNamespace(landmark=lm)
    )
    monkeypatch.setitem(
        sys.modules,
        "mediapipe",
        SimpleNamespace(
            solutions=SimpleNamespace(pose=SimpleNamespace(Pose=lambda **kw: detector))
        ),
    )
    r = service.lift([pose(7)], video_path="input", batting_direction="left")
    cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 7)
    cap.release.assert_called_once()
    assert r.backend == "mediapipe_world"
    assert [p[0] for p in r.frames[0].joints] == pytest.approx(
        [
            -23.5,
            -23,
            -24,
            -17.5,
            -11.5,
            -11.5 * 0.55,
            0,
            -11,
            -12,
            -13,
            -14,
            -15,
            -16,
            -25,
            -26,
            -27,
            -28,
        ]
    )
    assert r.descriptors.trunk_tilt_deg_median is None
    cap.read.side_effect = RuntimeError
    assert service.lift([pose()], video_path="input").backend == "pseudo_3d_kinematic"
    assert cap.release.call_count == 2


def test_onnx(service, tmp_path, monkeypatch):
    (tmp_path / "pose3d.onnx").touch()
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(shape=[None, 17, 2], name="x")]
    session.get_outputs.return_value = [SimpleNamespace(shape=[1, 17, 3])]
    xyz = np.zeros((1, 17, 3))
    xyz[0, 4, 1] = -1
    session.run.return_value = [xyz]
    factory = MagicMock(return_value=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=factory))
    r = service.lift([pose(8)])
    assert r.backend == "onnx_lifter" and r.frames[0].frame_index == 8
    assert factory.call_args.kwargs["providers"] == ["CPUExecutionProvider"]
    assert session.run.call_args.args[1]["x"].shape == (1, 17, 2)
    session.run.return_value = [np.zeros((1, 16, 3))]
    assert service.lift([pose()]).backend == "pseudo_3d_kinematic"
    session.get_inputs.return_value = [SimpleNamespace(shape=[1, 12, 2])]
    assert OnnxPose3DLifter(cache_dir=tmp_path).lift([pose()]).status == "unavailable"


def test_interrupt(service, monkeypatch):
    monkeypatch.setattr(OnnxPose3DLifter, "lift", MagicMock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        service.lift([pose()])


def frame(i, hip, shoulder):
    j = np.zeros((17, 4))
    j[:, 3] = 1
    j[:, 0] = i * 0.1
    j[4, 1] = -1
    for k, angle in [(1, hip), (7, shoulder)]:
        a = np.radians(angle)
        j[k + 1, :3] = j[k, :3] + [np.cos(a), 0, np.sin(a)]
    return Pose3DFrame(frame_index=i, joints=j.tolist())


def test_descriptors():
    frames = [frame(0, 170, 170), frame(1, -170, 171), frame(2, -169, -160)]
    d = compute_descriptors(frames)
    assert d.pelvis_rotation_deg_range == pytest.approx(21)
    assert d.shoulder_rotation_deg_range == pytest.approx(30)
    assert d.peak_hip_shoulder_separation_deg == pytest.approx(19)
    assert d.kinematic_sequence_hint == "pelvis_first"
    assert d.trunk_tilt_deg_median == 0
    assert d.head_stability_ratio == pytest.approx(0.2)
    assert d.com_shift_direction == "toward_pitcher"
    frames[0].joints[1][3] = 0
    d = compute_descriptors(frames, total_frames=5)
    assert d.coverage_ratio == 0.4 and d.trunk_tilt_deg_median is None
    assert "insufficient_joint_coverage" in d.caveats


def test_velocity_uses_time():
    frames = [frame(0, 0, 0), frame(1, 10, 3), frame(2, 30, 4)]
    frames[0].timestamp_sec = 0.0
    frames[1].timestamp_sec = 0.1
    frames[2].timestamp_sec = 1.0
    assert compute_descriptors(frames).kinematic_sequence_hint == "simultaneous"


def test_sparse_pose_abstains(service):
    poses = [pose(i) for i in range(3)]
    for p in poses[1:]:
        p.keypoints.clear()
    assert service.lift(poses).status == "unavailable"


def test_download_requires_opt_in_and_reuses_cache(tmp_path, monkeypatch):
    import httpx

    stream = MagicMock()
    stream.return_value.__enter__.return_value.iter_bytes.return_value = [b"fixture"]
    monkeypatch.setattr(httpx, "stream", stream)
    url = "https://example.invalid/pose.onnx"
    offline = OnnxPose3DLifter(url, tmp_path, False)
    assert offline.lift([pose()]).reason == "model_missing"
    stream.assert_not_called()
    online = OnnxPose3DLifter(url, tmp_path, True)
    online._fetch()
    assert offline.is_available() and offline.path.read_bytes() == b"fixture"
    stream.assert_called_once()


@pytest.mark.parametrize("bone", [[1], [0, 1, 2]])
def test_bones_are_pairs(bone):
    from app.schemas.pose3d import Pose3DResponse

    with pytest.raises(ValidationError):
        Pose3DResponse(status="available", bones=[bone])
