# MySwing - AI 야구 스윙 분석 서비스

[English](README.md) | 한국어

파일 업로드 기반 야구 스윙 분석 서비스. MySwing은 정확히 한 번의 야구 스윙만 담긴 짧은 클립에 최적화되어 있습니다. 이상적인 입력은 약 5초이며, 권장 길이는 3~7초입니다. 10초를 초과하는 영상은 비용이 큰 분석 작업에 들어가기 전에 거절됩니다. RTMPose ONNX 백엔드(MediaPipe 비교/대체 설정 지원)와 포즈 제약을 적용한 영상 기반 배트 추적으로 화면에 투영된 신체·배트 움직임을 분석하고, 측정 한계를 함께 기록한 리포트를 제공합니다.

> 현재 프로젝트는 로컬 개발/검증용 Docker Compose 구성을 기준으로 합니다. 실제 배포 환경에서는 저장소, CORS, 파일 공개 범위와 신뢰할 수 있는 인증 프록시를 설정해야 하며, 프록시 미설정 시 API는 기본적으로 요청을 차단합니다.

## 주요 기능

### 실험적 정확도 분석 엔진

스윙 동작별 독립 이벤트, 관측 마스크를 보존한 시간축 포즈 보정, 실제 학습 가능한
NumPy/SciPy temporal head, 전체 평가 코호트를 유지하는 계측 도구와 원본 프레임
디버거를 추가했습니다. 서비스 기본값은 기존 경로를 유지합니다. 학습된 단계 경계는
배트와 공의 실제 접촉을 확인한 값이 아닙니다. 규범 점수와 3D 운동 연쇄 측정은
사용 불가 상태이며, 기존 경로의 투영 추정값에는 아래에 설명한 한계가 적용됩니다.

- [실행·재현 안내](docs/accuracy_engine_runbook.ko.md)
- [실측 결과와 한계](docs/accuracy_engine_results.md)
- [연구와 아키텍처 선정](docs/accuracy_engine_research.md)
- [엔진 계약](docs/accuracy_engine_contract.md) · [프레임 디버거](docs/accuracy_debugging.md)

### 기존 서비스

- **단일 스윙 비디오 업로드**: Presigned URL 기반 S3 직접 업로드 (mp4/mov/avi, 최대 500MB, 최대 10초)
- **포즈 추정**: RTMPose-m ONNX 추론 + 단일 타자 선택 + 다중 프레임 추적/보간; MediaPipe 비교/대체 지원
- **배트 추적**: `PoseConstrainedBatTracker`가 영상의 선분 증거와 포즈 제약을 결합하고, 관측된 선분과 예측 위치를 구분
- **스윙 분류**: 기존 6단계 라벨 (Stance -> Load -> Stride -> Rotation -> Impact -> Follow-through); Impact는 추정값이며 실제 접촉을 확인한 결과가 아님
- **동작 측정**: 조건을 충족할 때 화면 평면의 배트·관절각·변위·손 경로를 추정하고, 측정 불가 항목에는 사유 기록
- **평가 상태**: 참조 범위와 필요한 물리량의 타당성이 검증되지 않아 규범 점수와 타격 원칙 평가는 사용 불가
- **좌타자 지원**: 영상 좌우반전으로 canonical RHB 좌표계 분석 -> 결과 metadata에 정규화/좌표계 정보 노출
- **리포트 생성**: 오버레이 비디오(H.264), 측정 가능한 값과 한계, 트렌드 차트

## 아키텍처

```text
Frontend -> FastAPI REST API -> Celery Worker
                |                    |
             PostgreSQL           MinIO/S3
                |
              Redis
```

## 기술 스택

| 레이어 | 기술 |
|--------|------|
| Backend | FastAPI, Python 3.12, SQLAlchemy, Pydantic |
| Task Queue | Celery + Redis |
| CV/ML | RTMPose/ONNX Runtime, MediaPipe Pose, OpenCV |
| Video | ffmpeg (H.264 인코딩) |
| Storage | PostgreSQL, MinIO (S3 호환) |
| Frontend | React, TypeScript, Vite |
| Testing | pytest, Hypothesis (Property-Based Testing), Vitest |
| Infra | Docker Compose |

## 빠른 시작

### 사전 요구사항

- Python 3.12+
- Docker & Docker Compose
- ffmpeg
- Node.js 18+ (Frontend)
- Linux/macOS 또는 WSL 권장

### 1. 인프라 실행

```bash
docker compose up -d postgres redis minio minio-init
```

로컬 기본 서비스:

| 서비스 | URL/포트 |
|--------|----------|
| PostgreSQL | `localhost:5432` |
| Redis | `localhost:6379` |
| MinIO API | `http://localhost:9000` |
| MinIO Console | `http://localhost:9001` |

`docker-compose.yml`과 `.env.example`의 계정/키는 로컬 개발용 기본값입니다. 공개 배포나 외부 접근 환경에서는 반드시 별도 값으로 교체하세요.

### 2. Backend 설정

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"

cp .env.example .env
alembic upgrade head
python scripts/create_test_user.py
python scripts/seed_reference_data.py
```

`create_test_user.py`는 로컬 `development` 인증 모드에서만 사용하는 고정
사용자를 멱등하게 생성합니다. 공개 배포에서는 development 인증을 사용하지 마세요.

### 3. 서비스 실행

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

celery -A app.core.celery_app:celery_app worker \
  --loglevel=info \
  -Q default,video_processing,analysis \
  --include=app.tasks.pipeline
```

실행 확인:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/status
```

API 문서는 FastAPI 기본 문서 화면에서 확인할 수 있습니다:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### 4. Frontend 실행

```bash
cd frontend
npm install
npm run dev
```

기본 프론트엔드 개발 서버는 `http://localhost:5173`, API 서버는 `http://localhost:8000`에서 실행됩니다.
Vite 개발 서버는 `/api` 요청을 백엔드로 프록시합니다. 백엔드를 다른 주소에서 실행한다면 `frontend/.env.local`에 아래 값을 지정하세요:

```bash
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

### 인증 모드

`.env.example`은 로컬 UI 실행을 위해 `MYSWING_AUTH_MODE=development`를 명시적으로 켭니다. 이 모드는 서명 없는 `X-User-Id`를 허용하고 헤더가 없으면 고정 개발 사용자를 사용하므로 외부에 공개하면 안 됩니다.

기본값인 `signed_proxy` 모드는 32바이트 이상의 무작위 `MYSWING_AUTH_PROXY_SECRET`과, 사용자 인증을 마친 신뢰 프록시가 생성한 다음 헤더를 요구합니다.

- `X-User-Id`: 정규화된 UUID
- `X-MySwing-Auth-Timestamp`: 현재 Unix timestamp(초)
- `X-MySwing-Auth-Signature`: 소문자 HMAC-SHA256 hex digest

서명할 byte payload는 `timestamp + "\n" + HTTP_METHOD + "\n" + request_path + "\n" + canonical_user_uuid`입니다. 프록시는 외부 요청에 실린 동일 헤더를 모두 제거한 뒤 다시 만들어야 하며, HTTPS와 시간 동기화를 사용해야 합니다. 기본 만료 시간은 60초이고 `MYSWING_AUTH_SIGNATURE_TTL_SECONDS`로 최대 300초까지 설정할 수 있습니다.

## API 엔드포인트

| Method | Path | 설명 |
|--------|------|------|
| POST | `/api/v1/upload/presigned-url` | 업로드 URL 생성 |
| POST | `/api/v1/users/{id}/profile` | 사용자 프로필 생성/수정 |
| GET | `/api/v1/users/{id}/profile` | 프로필 조회 |
| POST | `/api/v1/videos/{file_key}/metadata` | 업로드 영상 metadata 추출/DB 등록 |
| POST | `/api/v1/analyses` | 분석 작업 생성 (`file_key`, `user_id`) |
| GET | `/api/v1/analyses/{id}/status` | 분석 상태 조회 |
| GET | `/api/v1/analyses/{id}/report` | 리포트 조회 |
| GET | `/api/v1/analyses/{id}/overlay` | 오버레이 비디오 URL |
| GET | `/api/v1/analyses/{id}/metrics` | 메트릭 데이터 |
| GET | `/api/v1/users/{id}/analyses` | 분석 이력 |
| GET | `/api/v1/users/{id}/trends` | 트렌드 데이터 |


## 비디오 입력 정책

MySwing은 긴 영상 분석이 아니라 **영상 하나에 스윙 한 번**이 담긴 짧은 클립 분석에 최적화되어 있습니다.

- 권장 클립 길이: **3~7초**
- 이상적인 클립 길이: **약 5초**
- 하드 최대 길이: **10초**. 더 긴 영상은 분석 작업 큐에 들어가기 전에 거절됩니다.
- 긴 영상, 배팅 연습 세션, 전체 경기 클립은 지원하지 않습니다.
- 허용된 짧은 클립에서 강한 스윙성 움직임이 여러 구간 탐지되면 최초 후보만 자동 격리해 분석하고, 후보와 선택 창 근거를 `swing_phases_data.swing_window`에 기록합니다.
- 이는 긴 영상 분할 기능이 아니라 보수적인 안전장치입니다. 가장 안정적인 결과를 위해 업로드 전에 한 번의 스윙만 남기도록 잘라 주세요.

## 분석 파이프라인

```text
Video Upload -> Preprocessing -> Pose Estimation -> Pose-guided Bat Tracking
    -> Swing Classification -> Biomechanics Analysis
    -> Measurement Availability -> Report Generation
```

각 단계는 독립적으로 실패할 수 있으며, Graceful Degradation으로 가능한 범위 내 결과를 제공합니다.

### 측정 메트릭

아래는 기존 API의 투영 추정값입니다. 카메라, 추적 결과, 추정 이벤트 프레임,
스케일·FPS 가정에 의존하며 검증된 3D 측정값이 아닙니다. 현재의 측정 조건 검사를
통과하지 못하면 해당 값은 사용 불가로 반환됩니다. 실험적 엔진은 별도의 관측 근거와
측정 가능 상태를 제공합니다.

| 메트릭 | 단위 | 설명 |
|--------|------|------|
| bat_speed | km/h | 추정 임팩트 주변의 관측 배트 선분, 스케일 가정, FPS로 계산한 기존 화면 평면 속도 추정값; 실제 배럴 속도는 미검증 |
| attack_angle | degrees | 추정 임팩트 주변 화면 평면 배트 경로 각도의 크기; 내부 signed 진단값은 별도 보존하며 투구 경로 기준 또는 검증된 3D 공격각이 아님 |
| hip_shoulder_separation | degrees | 화면에 투영된 어깨선과 골반선의 각도 차이; 해부학적 3D 축회전 분리각이 아님 |
| hand_path_efficiency | ratio | 화면 평면 손 경로의 직선성 (0.0~1.0); 스윙 품질 점수가 아님 |
| kinematic_chain | 사용 불가 | 이 단일 카메라 포즈만으로 검증된 3D 분절 각속도를 복원할 수 없음 |
| stride_length | cm | 추정 rotation 시작 프레임의 투영 발목 간격에 스케일 적용; 기존 대체 프레임 선택 경로 포함 |
| cog_sway / cog_drop | cm | 투영 골반 중점의 수평 범위 / 절대 수직 변화량에 스케일 적용; 실제 질량중심이나 체중 이동 측정이 아님 |
| head_stability | cm | 투영 코 좌표가 평균 위치에서 벗어난 거리의 95백분위에 스케일 적용 |
| front_knee_flexion | degrees | 추정 stride 종료 시 투영 골반-무릎-발목 각도; 기존 이름과 달리 신전각이며 180°에 가까울수록 펴진 상태 |
| spine_angle | degrees | 추정 load 시 어깨 중점-골반 중점 선과 화면 수직선의 각도 |

### 드릴 추천 로직

현재 서비스는 규범 평가 목록을 비워 두고 타격 원칙 평가를 사용 불가로 표시하므로,
참조 범위를 근거로 교정 드릴을 생성하지 않습니다. 기존 추천 모듈은 향후 검증을 위해
남겨 두었으며, 포함된 참조 범위는 이 단일 카메라 측정법에 대해 확립된 기준이 아닙니다.

## 사용자 프로필

분석 정확도를 위해 다음 정보가 필요합니다:

- **필수**: 신장(cm), 배트 길이(inch), 타격 방향(좌/우)
- **선택**: 체중, 카메라 방향, 연령대, 레벨, 배트 무게

## 촬영 가이드

| 항목 | 권장 |
|------|------|
| 카메라 위치 | 정면 또는 후면 (3루/1루 측) |
| 해상도 | 1280x720 이상 |
| 프레임레이트 | 30fps 이상 (60fps 권장) |
| 조명 | 밝은 환경 (40 lux 이상) |
| 프레이밍 | 전신이 보이도록 (머리~발목) |
| 길이 | 영상당 스윙 1회. 3~7초 권장, 약 5초 이상적, 최대 10초 |
| 파일 형식 | MP4, MOV, AVI |

> 측면 촬영 시 회전 분석(hip_shoulder_separation)이 제한됩니다.
> 세로 영상도 지원되지만, 전신이 보이는 가로 영상에서 최적의 결과를 얻을 수 있습니다.
> 좌타자는 프로필에 `batting_direction: left` 설정 시 자동으로 영상 반전 후 canonical RHB 좌표계에서 분석됩니다. 리포트의 `analysis_metadata`에서 `analysis_coordinate_system`, `canonical_batting_direction`, `video_normalization` 정보를 확인할 수 있습니다.

## 테스트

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

## 프로젝트 구조

```text
MySwing/
├── app/
│   ├── api/            # FastAPI 라우터 (upload, analyses, history, profile)
│   ├── core/           # 설정, Celery, DB 연결
│   ├── db/             # SQLAlchemy 모델, 세션
│   ├── models/         # 도메인 데이터 모델 (dataclass)
│   ├── pipeline/       # CV/ML 파이프라인 모듈
│   ├── schemas/        # Pydantic 요청/응답 스키마
│   ├── services/       # 비즈니스 로직 (S3, 검증, 품질 체크)
│   └── tasks/          # Celery 태스크 (파이프라인 오케스트레이션)
├── frontend/           # React + TypeScript
├── tests/              # pytest + Hypothesis
├── alembic/            # DB 마이그레이션
├── scripts/            # 개발/운영 보조 스크립트
├── docker-compose.yml
└── pyproject.toml
```


## 알려진 제한사항

- 배트 추적은 포즈 제약을 적용한 영상 선분 증거를 사용하며, 관측 실패 시 예측 위치를 사용합니다. 실제 배트 endpoint와 공 접촉의 정확도는 정답 데이터로 검증하지 못했습니다.
- 메트릭은 근사값이며 전문 트래킹 장비의 측정값처럼 취급해서는 안 됩니다.
- 프레이밍 불량, 가림, 어두운 조명, 낮은 FPS, 여러 사람이 등장하는 영상은 결과 품질을 떨어뜨릴 수 있습니다.
- 긴 영상에서 스윙 구간을 자동 추출하는 기능은 현재 지원하지 않습니다. 한 번의 스윙만 담긴 짧은 클립을 업로드하세요.

## 개발 메모

- `.env.example`은 로컬 Docker Compose 기본값을 담고 있습니다.
- 실제 영상 분석에는 ML 백엔드가 필요합니다. `.[ml]`은 RTMPose/ONNX Runtime과 MediaPipe를 함께 설치하고, `.[rtmpose]`는 기본 RTMPose 런타임만 설치합니다.
- RTMPose 모델은 첫 실행 때 `rtmlib`이 저장소 외부 캐시에 내려받습니다. 기존 비교 백엔드를 사용하려면 `MYSWING_POSE_BACKEND=mediapipe`로 설정하세요.
- 배트 추적은 `PoseConstrainedBatTracker`를 사용하며, 손목/팔꿈치만 사용하는 추정기는 기존 구성 요소로 남아 있습니다. 관측된 선분은 영상 증거이며 정확한 배럴 위치나 접촉을 보장하지 않습니다.
- 업로드된 원본/오버레이 영상은 S3 호환 스토리지에 저장됩니다. 로컬 개발에서는 MinIO를 사용합니다.

## 라이선스

Apache License 2.0. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
