"""Versioned operating settings for the experimental offline evidence engine.

These are engineering defaults, not fitted biomechanical thresholds.  Keeping
them in an immutable, serializable object makes an experiment reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AccuracyConfig:
    version: str = "independent-evidence-1"
    min_keypoint_confidence: float = 0.5
    max_sampling_gap_factor: float = 1.5
    max_display_interpolation_samples: int = 2
    identity_switch_penalty: float = 0.08
    identity_margin: float = 0.06
    identity_close_distance: float = 0.08
    motion_noise_floor_scale: float = 0.008
    motion_transition_penalty: float = 1.25
    min_motion_samples: int = 3
    min_stable_samples: int = 3
    min_hand_travel_scale: float = 0.12
    min_foot_travel_scale: float = 0.06
    min_body_travel_scale: float = 0.06

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError("config version must be nonempty")
        for name, value in asdict(self).items():
            if name == "version":
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.min_keypoint_confidence <= 1:
            raise ValueError("min_keypoint_confidence must be in (0, 1]")
        if self.max_sampling_gap_factor < 1:
            raise ValueError("max_sampling_gap_factor must be at least 1")
        for name in ("min_motion_samples", "min_stable_samples"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer of at least 2")
        if not isinstance(self.max_display_interpolation_samples, int):
            raise ValueError("max_display_interpolation_samples must be an integer")
        if self.motion_noise_floor_scale <= 0:
            raise ValueError("motion_noise_floor_scale must be positive")

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        serialized = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
