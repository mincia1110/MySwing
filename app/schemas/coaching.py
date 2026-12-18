from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class KeyframeItem(_Model):
    keyframe_id: str
    label: str
    frame_index: int
    timestamp_sec: float | None = None
    image_url: str | None = None


class KeyframesResponse(_Model):
    status: Literal["available", "unavailable"]
    reason: str | None = None
    items: list[KeyframeItem] = Field(default_factory=list)


class CoachingObservation(_Model):
    title: str
    detail: str
    evidence_frames: list[int] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class CoachingPriority(_Model):
    rank: int = Field(..., ge=1, le=2)
    title: str
    observation: str
    why_it_matters: str
    cue: str
    evidence_frames: list[int] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class CoachingDrill(_Model):
    name: str
    target_priority: str
    instructions: str
    reps_or_focus: str


class CoachingReportResponse(_Model):
    schema_version: Literal["myswing.coaching.v1"] = "myswing.coaching.v1"
    status: Literal["available", "unavailable"]
    language: Literal["ko", "en"] = "ko"
    reason: str | None = None
    provider_model: str | None = None
    input_mode: Literal["multimodal", "text_only"] | None = None
    generated_at: datetime | None = None
    available_languages: list[str] = Field(default_factory=list)
    summary: str | None = None
    strengths: list[CoachingObservation] = Field(default_factory=list)
    priorities: list[CoachingPriority] = Field(default_factory=list)
    drills: list[CoachingDrill] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    abstained_topics: list[str] = Field(default_factory=list)

    @field_validator("generated_at", mode="before")
    @classmethod
    def parse_stored_datetime(cls, value):
        """JSONB returns ISO timestamps as Python strings even under strict validation."""
        return datetime.fromisoformat(value) if isinstance(value, str) else value


class CoachingRegenerateRequest(_Model):
    language: Literal["ko", "en"] = "ko"
    force: bool = False
