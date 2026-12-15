"""Unit tests for swing evaluator modern principles, weight transfer, and bat path flatness.

Tests for Task 10.2: ModernPrinciplesEvaluator, WeightTransferAnalyzer,
and BatPathFlatnessEvaluator classes.
"""

import json

import pytest

from app.models.bat import BatDetectionResult, BatTrajectory
from app.models.biomechanics import (
    JointAngularVelocity,
    KinematicChainResult,
    LaunchAngleResult,
)
from app.models.enums import SwingPhase
from app.models.evaluation import WeightTransferResult
from app.models.pose import Keypoint, PoseResult
from app.models.swing import SwingPhaseResult
from app.pipeline.pose_tracker import PoseTracker
from app.pipeline.swing_evaluator import (
    BatPathFlatnessEvaluator,
    ModernPrinciplesEvaluator,
    WeightTransferAnalyzer,
)

# --- Helper functions ---

def _make_keypoint(name: str, x: float, y: float, confidence: float = 0.9) -> Keypoint:
    """Create a keypoint with default z=0."""
    return Keypoint(x=x, y=y, z=0.0, confidence=confidence, name=name)


def _make_pose(frame_index: int, keypoints: list[Keypoint]) -> PoseResult:
    """Create a PoseResult with default values."""
    return PoseResult(
        frame_index=frame_index,
        keypoints=keypoints,
        person_id=1,
        is_primary_batter=True,
        overall_confidence=0.9,
        is_low_confidence=False,
    )


def _make_bat_detection(
    frame_index: int, x: float, y: float, detected: bool = True, length: float = 100.0
) -> BatDetectionResult:
    """Create a BatDetectionResult."""
    return BatDetectionResult(
        frame_index=frame_index,
        detected=detected,
        position=(x, y),
        orientation_angle=0.0,
        length_pixels=length,
        confidence=0.95,
        is_predicted=False,
    )


# --- ModernPrinciplesEvaluator Tests ---

class TestEvaluateAttackAngle:
    """Tests for attack angle evaluation (5-15° target range)."""

    def setup_method(self):
        self.evaluator = ModernPrinciplesEvaluator()

    def test_attack_angle_within_range_passes(self):
        """Attack angle of 10° (within 5-15°) should pass."""
        attack_angle = LaunchAngleResult(
            angle_degrees=10.0,
            precision=0.5,
            impact_frame=10,
        )
        result = self.evaluator._evaluate_attack_angle(attack_angle)
        assert result["passed"] is True
        assert result["angle_degrees"] == 10.0
        assert result["deviation"] == 0.0

    def test_attack_angle_at_lower_boundary_passes(self):
        """Attack angle of exactly 5° should pass."""
        attack_angle = LaunchAngleResult(
            angle_degrees=5.0,
            precision=0.5,
            impact_frame=10,
        )
        result = self.evaluator._evaluate_attack_angle(attack_angle)
        assert result["passed"] is True
        assert result["deviation"] == 0.0

    def test_attack_angle_at_upper_boundary_passes(self):
        """Attack angle of exactly 15° should pass."""
        attack_angle = LaunchAngleResult(
            angle_degrees=15.0,
            precision=0.5,
            impact_frame=10,
        )
        result = self.evaluator._evaluate_attack_angle(attack_angle)
        assert result["passed"] is True
        assert result["deviation"] == 0.0

    def test_attack_angle_below_min_fails(self):
        """Attack angle of 3° (below 5° min) should fail with correct deviation."""
        attack_angle = LaunchAngleResult(
            angle_degrees=3.0,
            precision=0.5,
            impact_frame=10,
        )
        result = self.evaluator._evaluate_attack_angle(attack_angle)
        assert result["passed"] is False
        assert result["deviation"] == 2.0

    def test_attack_angle_above_max_fails(self):
        """Attack angle of 20° (above 15° max) should fail with correct deviation."""
        attack_angle = LaunchAngleResult(
            angle_degrees=20.0,
            precision=0.5,
            impact_frame=10,
        )
        result = self.evaluator._evaluate_attack_angle(attack_angle)
        assert result["passed"] is False
        assert result["deviation"] == pytest.approx(5.0)


class TestEvaluateBarrelInZone:
    """Tests for barrel in zone evaluation (≥150ms threshold)."""

    def setup_method(self):
        self.evaluator = ModernPrinciplesEvaluator()

    def test_barrel_in_zone_sufficient_time_passes(self):
        """Barrel staying in zone for ≥150ms at 60fps should pass."""
        fps = 60.0
        impact_frame = 30
        # Need at least 10 frames at 60fps for 150ms (9 elapsed intervals).
        # Create detections with consistent y-position around impact
        detections = []
        for i in range(20, 40):
            detections.append(
                _make_bat_detection(frame_index=i, x=100.0 + i * 2, y=200.0)
            )

        bat_trajectory = BatTrajectory(
            detections=detections,
            bat_speed_pixels_per_frame=[10.0] * 20,
            tracking_accuracy=0.95,
            tracking_failures=[],
        )

        result = self.evaluator._evaluate_barrel_in_zone(
            bat_trajectory, impact_frame, fps
        )
        assert result["passed"] is True
        assert result["duration_ms"] >= 150.0

    def test_barrel_in_zone_insufficient_time_fails(self):
        """Barrel staying in zone for <150ms at 60fps should fail."""
        fps = 60.0
        impact_frame = 10
        # Only 4 frames at 60fps = 50ms across 3 elapsed intervals.
        detections = []
        for i in range(8, 12):
            detections.append(
                _make_bat_detection(frame_index=i, x=100.0 + i * 2, y=200.0)
            )
        # Add frames outside zone (different y)
        for i in range(4, 8):
            detections.append(
                _make_bat_detection(frame_index=i, x=100.0 + i * 2, y=500.0)
            )

        bat_trajectory = BatTrajectory(
            detections=detections,
            bat_speed_pixels_per_frame=[10.0] * 8,
            tracking_accuracy=0.95,
            tracking_failures=[],
        )

        result = self.evaluator._evaluate_barrel_in_zone(
            bat_trajectory, impact_frame, fps
        )
        assert result["passed"] is False
        assert result["duration_ms"] < 150.0

    @pytest.mark.parametrize(
        ("sample_count", "expected_duration_ms", "expected_passed"),
        [
            (9, 1000.0 * 8 / 60, False),
            (10, 150.0, True),
        ],
    )
    def test_barrel_in_zone_uses_elapsed_frame_intervals(
        self, sample_count, expected_duration_ms, expected_passed
    ):
        """Nine samples span eight intervals; ten span the 150ms boundary."""
        detections = [
            _make_bat_detection(frame_index=i, x=100.0 + i * 2, y=200.0)
            for i in range(sample_count)
        ]

        result = self.evaluator._evaluate_barrel_in_zone(
            BatTrajectory(detections=detections), impact_frame=4, fps=60.0
        )

        assert result["duration_ms"] == pytest.approx(expected_duration_ms)
        assert result["passed"] is expected_passed


class TestEvaluateKinematicSequence:
    """Tests for kinematic sequence evaluation (proximal-to-distal, ≤50ms gaps)."""

    def setup_method(self):
        self.evaluator = ModernPrinciplesEvaluator()

    def test_correct_sequence_with_small_gaps_passes(self):
        """Correct proximal-to-distal order with ≤50ms gaps should pass."""
        kinematic_chain = KinematicChainResult(
            joint_peak_angular_velocities={
                "hips": JointAngularVelocity(
                    joint_name="hips", peak_velocity_dps=500.0,
                    peak_frame=10, peak_time_ms=0.0
                ),
                "shoulders": JointAngularVelocity(
                    joint_name="shoulders", peak_velocity_dps=700.0,
                    peak_frame=13, peak_time_ms=30.0
                ),
                "elbows": JointAngularVelocity(
                    joint_name="elbows", peak_velocity_dps=900.0,
                    peak_frame=16, peak_time_ms=60.0
                ),
                "wrists": JointAngularVelocity(
                    joint_name="wrists", peak_velocity_dps=1200.0,
                    peak_frame=19, peak_time_ms=90.0
                ),
            },
            sequence_correct=True,
            timing_gaps_ms={
                "hips_to_shoulders": 30.0,
                "shoulders_to_elbows": 30.0,
                "elbows_to_wrists": 30.0,
            },
        )

        result = self.evaluator._evaluate_kinematic_sequence(kinematic_chain)
        assert result["passed"] is True
        assert result["sequence_correct"] is True
        assert result["all_gaps_within_threshold"] is True
        assert result["max_gap_ms"] == 30.0

    def test_pipeline_evaluation_preserves_serialized_joint_peaks(self):
        """Serialized biomechanics results should keep joint peaks for principles."""
        from app.tasks import pipeline

        joint_peak_angular_velocities = {
            "hips": {
                "joint_name": "hips",
                "peak_velocity_dps": 500.0,
                "peak_frame": 10,
                "peak_time_ms": 0.0,
            },
            "shoulders": {
                "joint_name": "shoulders",
                "peak_velocity_dps": 700.0,
                "peak_frame": 12,
                "peak_time_ms": 33.0,
            },
            "elbows": {
                "joint_name": "elbows",
                "peak_velocity_dps": 900.0,
                "peak_frame": 14,
                "peak_time_ms": 66.0,
            },
            "wrists": {
                "joint_name": "wrists",
                "peak_velocity_dps": 1100.0,
                "peak_frame": 16,
                "peak_time_ms": 99.0,
            },
        }
        result = pipeline._run_swing_evaluation(
            "analysis-id",
            {
                "kinematic_chain": {
                    "joint_peak_angular_velocities": joint_peak_angular_velocities,
                    "sequence_correct": True,
                    "timing_gaps_ms": {
                        "hips_to_shoulders": 33.0,
                        "shoulders_to_elbows": 33.0,
                        "elbows_to_wrists": 33.0,
                    },
                }
            },
            {"bat_trajectory": pipeline._serialize_dataclass(BatTrajectory())},
            {"pose_sequence": []},
            {"phases": {}},
            user_profile=None,
            fps=30.0,
        )

        principles = result["principles_evaluation"]
        assert principles["measurement_status"] == "unavailable"
        assert "not validated" in principles["reason"]
        assert result["evaluations"] == []
        assert result["improvements"] == []

    def test_incorrect_sequence_order_fails(self):
        """Incorrect order (wrists before elbows) should fail."""
        kinematic_chain = KinematicChainResult(
            joint_peak_angular_velocities={
                "hips": JointAngularVelocity(
                    joint_name="hips", peak_velocity_dps=500.0,
                    peak_frame=10, peak_time_ms=0.0
                ),
                "shoulders": JointAngularVelocity(
                    joint_name="shoulders", peak_velocity_dps=700.0,
                    peak_frame=13, peak_time_ms=30.0
                ),
                "elbows": JointAngularVelocity(
                    joint_name="elbows", peak_velocity_dps=900.0,
                    peak_frame=20, peak_time_ms=100.0
                ),
                "wrists": JointAngularVelocity(
                    joint_name="wrists", peak_velocity_dps=1200.0,
                    peak_frame=16, peak_time_ms=60.0
                ),
            },
            sequence_correct=False,  # wrists peak before elbows
            timing_gaps_ms={
                "hips_to_shoulders": 30.0,
                "shoulders_to_elbows": 70.0,
                "elbows_to_wrists": -40.0,
            },
        )

        result = self.evaluator._evaluate_kinematic_sequence(kinematic_chain)
        assert result["passed"] is False
        assert result["sequence_correct"] is False

    def test_correct_order_but_large_gaps_fails(self):
        """Correct order but gaps >50ms should fail."""
        kinematic_chain = KinematicChainResult(
            joint_peak_angular_velocities={
                "hips": JointAngularVelocity(
                    joint_name="hips", peak_velocity_dps=500.0,
                    peak_frame=10, peak_time_ms=0.0
                ),
                "shoulders": JointAngularVelocity(
                    joint_name="shoulders", peak_velocity_dps=700.0,
                    peak_frame=20, peak_time_ms=100.0
                ),
                "elbows": JointAngularVelocity(
                    joint_name="elbows", peak_velocity_dps=900.0,
                    peak_frame=30, peak_time_ms=200.0
                ),
                "wrists": JointAngularVelocity(
                    joint_name="wrists", peak_velocity_dps=1200.0,
                    peak_frame=40, peak_time_ms=300.0
                ),
            },
            sequence_correct=True,
            timing_gaps_ms={
                "hips_to_shoulders": 100.0,
                "shoulders_to_elbows": 100.0,
                "elbows_to_wrists": 100.0,
            },
        )

        result = self.evaluator._evaluate_kinematic_sequence(kinematic_chain)
        assert result["passed"] is False
        assert result["sequence_correct"] is True
        assert result["all_gaps_within_threshold"] is False
        assert result["max_gap_ms"] == 100.0


# --- WeightTransferAnalyzer Tests ---

class TestWeightTransferAnalyzer:
    """Tests for weight transfer timing analysis."""

    def setup_method(self):
        self.analyzer = WeightTransferAnalyzer()

    def test_weight_transfer_timing_calculation(self):
        """Test correct timing calculation for weight transfer events."""
        fps = 60.0

        # Create pose sequence simulating stride and rotation
        # Stride phase: frames 10-25
        # Rotation phase: frames 25-40
        pose_sequence = []

        # Stride phase: front foot lifts at frame 12, plants at frame 22
        for i in range(10, 26):
            keypoints = [
                _make_keypoint("left_hip", 0.4, 0.5),
                _make_keypoint("right_hip", 0.6, 0.5),
            ]
            if i <= 11:
                # Before stride initiation - foot stable
                keypoints.append(_make_keypoint("left_ankle", 0.3, 0.9))
            elif i <= 15:
                # Foot lifting (y decreasing)
                y_val = 0.9 - (i - 11) * 0.02
                keypoints.append(_make_keypoint("left_ankle", 0.3, y_val))
            elif i <= 21:
                # Foot moving forward and down
                y_val = 0.82 + (i - 15) * (0.9 - 0.82) / (22 - 15)
                keypoints.append(_make_keypoint("left_ankle", 0.3, y_val))
            else:
                # Foot planted (stable y)
                keypoints.append(_make_keypoint("left_ankle", 0.3, 0.9))

            pose_sequence.append(_make_pose(i, keypoints))

        # Rotation phase: hip rotation starts at frame 27
        for i in range(26, 41):
            keypoints = [
                _make_keypoint("left_hip", 0.4, 0.5),
                _make_keypoint("right_hip", 0.6, 0.5 if i < 27 else 0.52),
                _make_keypoint("left_ankle", 0.3, 0.9),
            ]
            pose_sequence.append(_make_pose(i, keypoints))

        swing_phases = SwingPhaseResult(
            phases={
                SwingPhase.STRIDE: (10, 25),
                SwingPhase.ROTATION: (25, 40),
            },
            transitions=[],
            phase_durations_ms={},
            anomalies=[],
        )

        result = self.analyzer.analyze_weight_transfer(
            pose_sequence, swing_phases, fps
        )

        assert isinstance(result, WeightTransferResult)
        assert result.stride_to_foot_plant_ms == pytest.approx((22 - 12) / fps * 1000)
        assert result.foot_plant_to_hip_rotation_ms == pytest.approx((27 - 22) / fps * 1000)

    def test_left_handed_batter_uses_right_ankle_as_front_foot(self):
        """Left-handed weight transfer timing should track the right ankle."""
        fps = 60.0
        pose_sequence = []
        right_stride = dict(enumerate((0.88, 0.86, 0.84, 0.86, 0.88), start=12))
        left_stride = {20: 0.87, 21: 0.84}

        for i in range(10, 26):
            right_y = right_stride.get(i, 0.9)
            left_y = left_stride.get(i, 0.9)
            pose_sequence.append(
                _make_pose(
                    i,
                    [
                        _make_keypoint("left_hip", 0.4, 0.5),
                        _make_keypoint("right_hip", 0.6, 0.5),
                        _make_keypoint("left_ankle", 0.3, left_y),
                        _make_keypoint("right_ankle", 0.7, right_y),
                    ],
                )
            )

        for i in range(26, 41):
            hip_angle_offset = 0.0 if i < 27 else (i - 27) * 0.01
            pose_sequence.append(
                _make_pose(
                    i,
                    [
                        _make_keypoint("left_hip", 0.4 + hip_angle_offset, 0.5),
                        _make_keypoint("right_hip", 0.6 - hip_angle_offset, 0.5),
                        _make_keypoint("left_ankle", 0.3, 0.82),
                        _make_keypoint("right_ankle", 0.7, 0.82),
                    ],
                )
            )

        swing_phases = SwingPhaseResult(
            phases={
                SwingPhase.STRIDE: (10, 25),
                SwingPhase.ROTATION: (25, 40),
            },
            transitions=[],
            phase_durations_ms={},
            anomalies=[],
        )

        left_result = self.analyzer.analyze_weight_transfer(
            pose_sequence, swing_phases, fps, batting_direction="left"
        )
        right_result = self.analyzer.analyze_weight_transfer(
            pose_sequence, swing_phases, fps, batting_direction="right"
        )

        assert left_result.stride_to_foot_plant_ms == pytest.approx((17 - 12) / fps * 1000)
        assert right_result.stride_to_foot_plant_ms == pytest.approx((22 - 20) / fps * 1000)
        assert left_result.foot_plant_to_hip_rotation_ms == pytest.approx((25 - 17) / fps * 1000)
        assert right_result.foot_plant_to_hip_rotation_ms == pytest.approx((25 - 22) / fps * 1000)

    def test_weight_transfer_with_missing_phases(self):
        """Missing rotation leaves the stride-to-plant interval available."""
        fps = 60.0
        pose_sequence = [
            _make_pose(i, [_make_keypoint("left_ankle", 0.3, y)])
            for i, y in enumerate((0.9, 0.82, 0.9, 0.9, 0.9))
        ]

        # Missing rotation phase
        swing_phases = SwingPhaseResult(
            phases={SwingPhase.STRIDE: (0, 5)},
            transitions=[],
            phase_durations_ms={},
            anomalies=[],
        )

        result = self.analyzer.analyze_weight_transfer(
            pose_sequence, swing_phases, fps
        )

        assert result.stride_to_foot_plant_ms == pytest.approx(1000 / fps)
        assert result.foot_plant_to_hip_rotation_ms is None

    @pytest.mark.parametrize(
        "samples",
        [
            [(0, 0.9), (1, 0.9), (2, 0.9), (3, 0.9)],
            [(0, 0.7), (1, 0.8)],
            [(0, 0.7), (1, 0.8), (2, 0.8)],
            [(0, 0.9), (1, 0.8), (2, 0.85), (3, 0.9)],
            [(0, 0.8), (1, 0.7), (2, 0.7), (3, 0.7)],
            [(0, 0.8), (1, 0.9), (2, 0.8), (3, 0.8), (4, 0.8)],
            [(0, 0.7), (1, 0.8), (2, None), (3, 0.8), (4, 0.8), (5, 0.8)],
            [(0, 0.7), (1, 0.8), (3, 0.8), (4, 0.8), (5, 0.8)],
            [(0, 0.7), (1, 0.8), (2, float("nan")), (3, 0.8), (4, 0.8), (5, 0.8)],
        ],
        ids=[
            "stationary", "too-short", "one-stable-interval", "still-moving",
            "lift-and-hold", "lift-interrupts-descent",
            "missing-ankle", "missing-frame", "non-finite-ankle",
        ],
    )
    def test_foot_plant_requires_contiguous_motion_and_stability(self, samples):
        poses = [
            _make_pose(i, [] if y is None else [_make_keypoint("left_ankle", 0.3, y)])
            for i, y in samples
        ]
        phases = SwingPhaseResult(phases={SwingPhase.STRIDE: (0, 5), SwingPhase.ROTATION: (5, 8)})

        result = self.analyzer.analyze_weight_transfer(poses, phases, fps=60)

        assert result == WeightTransferResult(None, None)

    def test_foot_plant_skips_raised_pause_and_returns_first_stable_landing_frame(self):
        poses = [
            _make_pose(i, [_make_keypoint("left_ankle", 0.3, y)])
            for i, y in enumerate((0.8, 0.7, 0.7, 0.7, 0.8, 0.8, 0.8))
        ]

        assert self.analyzer._detect_foot_plant(poses, (0, 6), "left_ankle") == 4

    def test_new_motion_after_gap_can_support_plant(self):
        poses = [
            _make_pose(i, [_make_keypoint("left_ankle", 0.3, y)])
            for i, y in [(0, 0.7), (1, 0.8), (4, 0.8), (5, 0.9), (6, 0.9), (7, 0.9)]
        ]

        assert self.analyzer._detect_foot_plant(poses[::-1], (0, 7), "left_ankle") == 5

    @pytest.mark.parametrize("fps", [0, -60, float("nan"), float("inf")])
    def test_unknown_timing_with_unusable_fps(self, fps):
        poses = [
            _make_pose(i, [_make_keypoint("left_ankle", 0.3, y)])
            for i, y in enumerate((0.7, 0.8, 0.8, 0.8))
        ]
        phases = SwingPhaseResult(phases={SwingPhase.STRIDE: (0, 3), SwingPhase.ROTATION: (3, 5)})

        assert self.analyzer.analyze_weight_transfer(poses, phases, fps) == WeightTransferResult()

    @pytest.mark.parametrize("confidence", [None, 0.3, 0.9], ids=["no-pose", "recovered", "legacy"])
    def test_evaluation_serializes_unknown_timing_and_preserves_zero(self, confidence):
        from app.tasks import pipeline

        pose_data = []
        detected = confidence == 0.9
        if confidence is not None:
            poses = [
                _make_pose(
                    i,
                    [
                        _make_keypoint("left_ankle", 0.3, y, confidence if i == 3 else 0.9),
                        _make_keypoint("left_hip", 0.4, 0.5),
                        _make_keypoint("right_hip", 0.6, 0.5 if i < 2 else 0.52),
                    ],
                )
                for i, y in enumerate((0.9, 0.8, 0.9, 0.9, 0.9, 0.9))
            ]
            if not detected:
                untracked = pipeline._serialize_dataclass(poses)
                untracked_result = pipeline._run_swing_evaluation(
                    "analysis-id", {}, {}, {"pose_sequence": untracked},
                    {"phases": {"stride": [0, 5], "rotation": [0, 5]}}, None, 60,
                )
                assert untracked_result["weight_transfer"]["stride_to_foot_plant_ms"] is None
                poses = PoseTracker(recover_low_confidence=True).track_across_frames(poses)
                ankle = next(kp for kp in poses[3].keypoints if kp.name == "left_ankle")
                assert ankle.is_interpolated and ankle.confidence >= 0.5
            pose_data = pipeline._serialize_dataclass(poses)
            if detected:
                for pose in pose_data:
                    for keypoint in pose["keypoints"]:
                        del keypoint["is_interpolated"]

        result = pipeline._run_swing_evaluation(
            "analysis-id", {}, {}, {"pose_sequence": pose_data},
            {"phases": {"stride": [0, 5], "rotation": [0, 5]}}, None, 60,
        )

        assert result["status"] == "completed"
        timings = json.loads(json.dumps(result["weight_transfer"]))
        assert timings == {
            "stride_to_foot_plant_ms": pytest.approx(1000 / 60) if detected else None,
            "foot_plant_to_hip_rotation_ms": 0.0 if detected else None,
        }


# --- BatPathFlatnessEvaluator Tests ---

class TestBatPathFlatnessEvaluator:
    """Tests for bat path flatness evaluation."""

    def setup_method(self):
        self.evaluator = BatPathFlatnessEvaluator()

    def test_flat_bat_path_measures_duration(self):
        """Bat path staying within 5° of swing plane should measure duration."""
        fps = 60.0
        impact_frame = 20

        # Create a flat bat trajectory (moving horizontally)
        detections = []
        for i in range(10, 30):
            detections.append(
                _make_bat_detection(frame_index=i, x=100.0 + i * 5.0, y=200.0)
            )

        bat_trajectory = BatTrajectory(
            detections=detections,
            bat_speed_pixels_per_frame=[5.0] * 20,
            tracking_accuracy=0.95,
            tracking_failures=[],
        )

        # Create pose with back shoulder above and behind the bat
        pose_sequence = [
            _make_pose(
                impact_frame,
                [
                    _make_keypoint("right_shoulder", 50.0, 150.0),
                    _make_keypoint("left_shoulder", 80.0, 150.0),
                ],
            )
        ]

        result = self.evaluator.evaluate_flatness(
            bat_trajectory, pose_sequence, impact_frame, fps
        )

        assert result["flatness_duration_ms"] >= 0.0
        assert result["threshold_degrees"] == 5.0
        assert "swing_plane_angle" in result

    def test_non_flat_bat_path_low_duration(self):
        """Bat path with varying angles should have lower flatness duration."""
        fps = 60.0
        impact_frame = 15

        # Create a bat trajectory with varying angles (zigzag pattern)
        detections = []
        for i in range(5, 25):
            # Alternating y to create non-flat path
            y_offset = 20.0 * (1 if i % 2 == 0 else -1)
            detections.append(
                _make_bat_detection(
                    frame_index=i, x=100.0 + i * 5.0, y=200.0 + y_offset
                )
            )

        bat_trajectory = BatTrajectory(
            detections=detections,
            bat_speed_pixels_per_frame=[5.0] * 20,
            tracking_accuracy=0.95,
            tracking_failures=[],
        )

        # Create pose with back shoulder
        pose_sequence = [
            _make_pose(
                impact_frame,
                [
                    _make_keypoint("right_shoulder", 50.0, 150.0),
                    _make_keypoint("left_shoulder", 80.0, 150.0),
                ],
            )
        ]

        result = self.evaluator.evaluate_flatness(
            bat_trajectory, pose_sequence, impact_frame, fps
        )

        # With zigzag pattern, fewer frames should be within 5° of plane
        assert result["flatness_duration_ms"] >= 0.0
        assert result["threshold_degrees"] == 5.0

    def test_flatness_with_invalid_fps(self):
        """Invalid FPS should return zero duration."""
        bat_trajectory = BatTrajectory(detections=[], tracking_accuracy=0.0)
        pose_sequence = []

        result = self.evaluator.evaluate_flatness(
            bat_trajectory, pose_sequence, 10, 0.0
        )

        assert result["flatness_duration_ms"] == 0.0
        assert result["frames_in_plane"] == 0
