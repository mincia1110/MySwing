# MySwing - AI Baseball Swing Analysis

English | [한국어](README.ko.md)

MySwing is a file-upload based baseball swing analysis service optimized for short clips that contain exactly one baseball swing. The ideal input is about 5 seconds; the recommended range is 3-7 seconds, and videos longer than 10 seconds are rejected before expensive analysis starts. It uses an RTMPose ONNX backend (and a configurable MediaPipe fallback) plus pose-guided image-based bat tracking to produce reports of projected body and bat motion, with measurement limitations recorded alongside the results.

> This project is currently designed for local development and validation with Docker Compose. Production deployments must configure storage, CORS, file visibility, and a trusted authentication proxy; the API fails closed by default when that proxy is not configured.

## Features

### Experimental accuracy engine

An opt-in offline engine now provides independent motion-event evidence, conservative
temporal pose identity refinement, a trainable NumPy/SciPy temporal boundary head,
full-cohort evaluation, and a synchronized source-frame debugger. The production
default remains the legacy path; a learned Penn phase boundary is not confirmed
bat–ball contact. Normative scoring and 3D kinematic-sequence measurements are
unavailable; the legacy projected estimates retain the limitations described below.

- [Run and reproduce the experiments (한국어)](docs/accuracy_engine_runbook.ko.md)
- [Measured results and limitations](docs/accuracy_engine_results.md)
- [Architecture/research decision](docs/accuracy_engine_research.md)
- [Engine contract](docs/accuracy_engine_contract.md) · [Frame debugger](docs/accuracy_debugging.md)

### Existing service

- **Single-swing video upload**: Direct S3-compatible upload with presigned URLs (mp4/mov/avi, up to 500 MB, hard maximum 10 seconds)
- **Pose estimation**: RTMPose-m ONNX inference with single-batter selection, multi-frame tracking, and interpolation; MediaPipe remains available for comparison/fallback
- **Bat tracking**: `PoseConstrainedBatTracker` combines image-line evidence with pose constraints and distinguishes observed segments from predicted positions
- **Swing classification**: Legacy six-phase labels: Stance -> Load -> Stride -> Rotation -> Impact -> Follow-through; the impact label is an estimate, not verified contact
- **Motion measurements**: Conditional image-plane bat, joint-angle, displacement, and hand-path estimates; unavailable measurements include reasons
- **Evaluation status**: Normative grades and hitting-principle evaluations remain unavailable because the reference ranges and required physical measurements are not validated
- **Left-handed hitter support**: Mirrors left-handed videos into the canonical right-handed coordinate system and exposes normalization metadata
- **Report generation**: H.264 overlay video, available measurements, measurement limitations, and trend charts

## Architecture

```text
Frontend -> FastAPI REST API -> Celery Worker
                |                    |
             PostgreSQL           MinIO/S3
                |
              Redis
```

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | FastAPI, Python 3.12, SQLAlchemy, Pydantic |
| Task Queue | Celery + Redis |
| CV/ML | RTMPose/ONNX Runtime, MediaPipe Pose, OpenCV |
| Video | ffmpeg (H.264 encoding) |
| Storage | PostgreSQL, MinIO (S3-compatible) |
| Frontend | React, TypeScript, Vite |
| Testing | pytest, Hypothesis (property-based testing), Vitest |
| Infra | Docker Compose |

## Quick Start

### Prerequisites

- Python 3.12+
- Docker & Docker Compose
- ffmpeg
- Node.js 18+ for the frontend
- Linux, macOS, or WSL recommended

### 1. Start Infrastructure

```bash
docker compose up -d postgres redis minio minio-init
```

Default local services:

| Service | URL/port |
|---------|----------|
| PostgreSQL | `localhost:5432` |
| Redis | `localhost:6379` |
| MinIO API | `http://localhost:9000` |
| MinIO Console | `http://localhost:9001` |

The credentials and keys in `docker-compose.yml` and `.env.example` are local development defaults. Replace them before public deployment or external access.

### 2. Configure Backend

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"

cp .env.example .env
alembic upgrade head
python scripts/create_test_user.py
python scripts/seed_reference_data.py
```

`create_test_user.py` idempotently creates the fixed user used only by the
local `development` authentication mode. Do not use development authentication
for a public deployment.

### 3. Run Services

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

celery -A app.core.celery_app:celery_app worker \
  --loglevel=info \
  -Q default,video_processing,analysis \
  --include=app.tasks.pipeline
```

Health checks:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/status
```

API documentation is available through FastAPI:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### 4. Run Frontend

```bash
cd frontend
npm install
npm run dev
```

The default frontend dev server runs at `http://localhost:5173`; the API server runs at `http://localhost:8000`.
Vite proxies `/api` requests to the backend. If the backend runs elsewhere, set the following in `frontend/.env.local`:

```bash
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

### Authentication modes

`.env.example` explicitly enables `MYSWING_AUTH_MODE=development` for the local-only UI. That mode accepts an unsigned `X-User-Id` and falls back to the fixed development user when the header is absent. Do not expose it publicly.

The default `signed_proxy` mode requires a random `MYSWING_AUTH_PROXY_SECRET` of at least 32 bytes and these headers from a trusted reverse proxy after it authenticates the user:

- `X-User-Id`: canonical UUID
- `X-MySwing-Auth-Timestamp`: current Unix timestamp in seconds
- `X-MySwing-Auth-Signature`: lowercase HMAC-SHA256 hex digest

The signed byte payload is `timestamp + "\n" + HTTP_METHOD + "\n" + request_path + "\n" + canonical_user_uuid`. The proxy must strip all client-supplied identity/signature headers before recreating them, use HTTPS, and keep its clock synchronized. Signatures expire after 60 seconds by default (`MYSWING_AUTH_SIGNATURE_TTL_SECONDS`, maximum 300).

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/upload/presigned-url` | Create an upload URL |
| POST | `/api/v1/users/{id}/profile` | Create or update a user profile |
| GET | `/api/v1/users/{id}/profile` | Read a user profile |
| POST | `/api/v1/videos/{file_key}/metadata` | Extract metadata and register an uploaded video |
| POST | `/api/v1/analyses` | Create an analysis job with `file_key` and `user_id` |
| GET | `/api/v1/analyses/{id}/status` | Read analysis status |
| GET | `/api/v1/analyses/{id}/report` | Read the generated report |
| GET | `/api/v1/analyses/{id}/overlay` | Read the overlay video URL |
| GET | `/api/v1/analyses/{id}/metrics` | Read metrics data |
| GET | `/api/v1/users/{id}/analyses` | Read analysis history |
| GET | `/api/v1/users/{id}/trends` | Read trend data |


## Video Input Policy

MySwing is optimized for **one swing per video**, not long-session analysis.

- Recommended clip length: **3-7 seconds**
- Ideal clip length: **about 5 seconds**
- Hard maximum duration: **10 seconds**; longer videos are rejected before the analysis task is queued
- Long videos, batting practice sessions, and full game clips are not supported
- If several substantial swing-like motion bursts are detected inside an accepted short clip, MySwing isolates and analyzes the earliest candidate and records the candidate/window evidence in `swing_phases_data.swing_window`
- This is a conservative safety fallback rather than long-video segmentation; trim to one swing before uploading for the most reliable result

## Analysis Pipeline

```text
Video Upload -> Preprocessing -> Pose Estimation -> Pose-guided Bat Tracking
    -> Swing Classification -> Biomechanics Analysis
    -> Measurement Availability -> Report Generation
```

Each stage can fail independently. The pipeline uses graceful degradation to return the best available result when possible.

### Metrics

These are legacy API fields for projected estimates. Values depend on the camera,
tracking, estimated event frames, and any scale/FPS assumptions; they are not
validated 3D measurements. A field can be unavailable when its current eligibility
checks fail. The experimental engine reports its own evidence and observability
status separately.

| Metric | Unit | Description |
|--------|------|-------------|
| bat_speed | km/h | Legacy image-plane speed estimate from observed bat segments, assumed scale, and FPS near estimated impact; physical barrel speed is unvalidated |
| attack_angle | degrees | Image-plane bat-path magnitude near estimated impact, with a signed diagnostic angle retained internally; neither pitch-relative nor validated 3D attack angle |
| hip_shoulder_separation | degrees | Difference between projected shoulder and hip lines; not anatomical 3D axial separation |
| hand_path_efficiency | ratio | Projected hand-path straightness from 0.0 to 1.0; not a swing-quality grade |
| kinematic_chain | unavailable | Validated 3D segment angular velocities cannot be recovered from this monocular pose stream |
| stride_length | cm | Scaled projected ankle spacing at estimated rotation start, with legacy fallback frames |
| cog_sway / cog_drop | cm | Scaled projected hip-midpoint horizontal range / absolute vertical change; not measured center of mass or weight transfer |
| head_stability | cm | Scaled 95th-percentile projected nose displacement from its mean |
| front_knee_flexion | degrees | Projected hip-knee-ankle angle at estimated stride end; the legacy name denotes extension, with 180° near straight |
| spine_angle | degrees | Projected shoulder-to-hip midpoint line relative to image vertical at estimated load |

### Drill Recommendation Logic

The current service leaves normative evaluations empty and marks hitting-principle
evaluation unavailable. As a result, it does not generate reference-range-based
corrective drill recommendations. The existing recommendation modules are retained
for future validation; bundled reference ranges are not established norms for these
monocular measurements.

## User Profile

The following profile data improves analysis accuracy:

- **Required**: height in cm, bat length in inches, batting direction
- **Optional**: weight, camera direction, age group, level, bat weight

## Filming Guide

| Item | Recommendation |
|------|----------------|
| Camera position | Front or rear view from the third-base or first-base side |
| Resolution | 1280x720 or higher |
| Frame rate | 30 fps or higher, 60 fps recommended |
| Lighting | Bright environment, at least 40 lux |
| Framing | Full body visible from head to ankles |
| Length | One swing per video; 3-7 seconds recommended, about 5 seconds ideal, 10 seconds hard maximum |
| File format | MP4, MOV, AVI |

> Side-view footage limits rotation analysis such as `hip_shoulder_separation`.
> Portrait videos are supported, but full-body landscape footage produces the best results.
> For left-handed hitters, set `batting_direction: left`; the video is mirrored and analyzed in the canonical right-handed coordinate system. Check `analysis_metadata` for `analysis_coordinate_system`, `canonical_batting_direction`, and `video_normalization`.

## Tests

Backend:

```bash
python -m pytest tests/ -q

python -m pytest \
  tests/unit/test_biomechanics_calibration.py \
  tests/unit/test_biomechanics_angles.py \
  tests/unit/test_biomechanics_orchestrator.py \
  tests/unit/test_impact_frame_estimation.py \
  tests/unit/test_swing_classifier.py \
  tests/unit/test_pipeline_integration.py \
  tests/unit/test_mirror_invariance_benchmark.py -q

python -m pytest tests/ -k "property" -v
```

Frontend:

```bash
cd frontend
npm run lint
npm run test:run
```

## Project Structure

```text
MySwing/
├── app/
│   ├── api/            # FastAPI routers for upload, analyses, history, profile
│   ├── core/           # Configuration, Celery, database wiring
│   ├── db/             # SQLAlchemy models and sessions
│   ├── models/         # Domain dataclass models
│   ├── pipeline/       # CV/ML pipeline modules
│   ├── schemas/        # Pydantic request/response schemas
│   ├── services/       # Business logic for S3, validation, quality checks
│   └── tasks/          # Celery pipeline orchestration
├── frontend/           # React + TypeScript
├── tests/              # pytest + Hypothesis
├── alembic/            # Database migrations
├── scripts/            # Development and operations helpers
├── docker-compose.yml
└── pyproject.toml
```


## Known Limitations

- Bat tracking uses image-line evidence constrained by pose and predicted positions when observations fail. Physical bat endpoints and ball contact have not been validated against ground truth.
- Metrics are approximate and should not be treated as professional tracking-device measurements.
- Poor framing, occlusion, low light, low FPS, or multiple people can degrade results.
- Long-video swing extraction is not currently supported; upload a short clip containing exactly one swing.

## Development Notes

- `.env.example` contains local Docker Compose defaults.
- Real video analysis requires an ML backend; `.[ml]` installs both RTMPose/ONNX Runtime and MediaPipe, while `.[rtmpose]` installs only the default RTMPose runtime.
- RTMPose model files are downloaded by `rtmlib` on first use and cached outside the repository. Set `MYSWING_POSE_BACKEND=mediapipe` to use the legacy comparison backend.
- Bat tracking uses `PoseConstrainedBatTracker`; wrist/elbow-only estimation remains a legacy component. An observed line is image evidence, not proof of correct barrel localization or contact.
- Uploaded source and overlay videos are stored in S3-compatible storage. Local development uses MinIO.

## License

Apache License 2.0. See [LICENSE](LICENSE).
