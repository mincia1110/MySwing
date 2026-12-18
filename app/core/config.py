"""Application configuration using pydantic-settings."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    app_name: str = "MySwing"
    debug: bool = False

    # Authentication
    # Production-facing deployments fail closed unless a trusted reverse proxy
    # signs the authenticated user identity. Local development must opt in to
    # the intentionally insecure convenience mode explicitly.
    auth_mode: Literal["signed_proxy", "development"] = "signed_proxy"
    auth_proxy_secret: SecretStr | None = None
    auth_signature_ttl_seconds: int = Field(default=60, ge=1, le=300)

    # Pose inference
    pose_backend: Literal["mediapipe", "rtmpose"] = "rtmpose"
    rtmpose_mode: Literal["lightweight", "balanced", "performance"] = "balanced"
    rtmpose_inference_backend: str = "onnxruntime"
    rtmpose_device: str = "cpu"
    pose3d_enabled: bool = True
    pose3d_backend: Literal["auto", "onnx_lifter", "mediapipe_world", "off"] = "auto"
    pose3d_onnx_model_path: str | None = None
    pose3d_onnx_auto_download: bool = False
    pose3d_cache_dir: str = ".cache/myswing/pose3d"
    coaching_llm_enabled: bool = True
    coaching_llm_base_url: str = "https://api.openai.com/v1"
    coaching_llm_api_key: SecretStr | None = None
    coaching_llm_model: str = "gpt-4o-mini"
    coaching_llm_input_mode: Literal["multimodal", "text_only"] = "multimodal"
    coaching_llm_reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    coaching_llm_timeout_seconds: float = Field(default=45.0, ge=5.0, le=180.0)
    coaching_llm_max_tokens: int = Field(default=1600, ge=256, le=16384)
    coaching_default_language: Literal["ko", "en"] = "ko"

    # Experimental evidence timeline. Legacy reports remain the default until
    # independent video evaluation supports promotion of the new engine.
    accuracy_engine_mode: Literal["off", "shadow"] = "off"
    accuracy_temporal_model_path: str | None = None

    # Database
    database_url: str = "postgresql://myswing:myswing@localhost:5432/myswing"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Celery
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # S3/MinIO
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket_name: str = "myswing-videos"
    s3_region: str = "us-east-1"

    # CORS - frontend dev server origins by default
    cors_allow_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Video Upload Constraints
    max_file_size_bytes: int = 500 * 1024 * 1024  # 500MB
    recommended_min_video_duration_seconds: float = 3.0
    recommended_max_video_duration_seconds: float = 7.0
    max_video_duration_seconds: float = 10.0
    ideal_video_duration_seconds: float = 5.0
    min_resolution_width: int = 1280
    min_resolution_height: int = 720
    min_frame_rate: float = 30.0
    supported_formats: list[str] = ["mp4", "mov", "avi"]

    model_config = {"env_prefix": "MYSWING_", "env_file": ".env"}


settings = Settings()
