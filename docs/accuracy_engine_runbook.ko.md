# Accuracy-first 엔진 실행·재현 안내

이 변경은 기존 서비스를 유지하면서 **독립적인 동작 근거와 학습된 단계 경계**를
분리해 추가한다. 기본 엔진을 교체하지 않는다. 실행한 실험과 측정값은
[평가 결과](accuracy_engine_results.md), 알고리즘 계약은
[engine contract](accuracy_engine_contract.md), 모델 조사와 선택 근거는
[research](accuracy_engine_research.md)를 참고한다.

## 1. 실제 구현 구조

```mermaid
flowchart TD
  V["원본 영상 · 프레임 지도"] --> P["RTMPose 원본 관절"]
  V --> B["영상 기반 배트선 후보"]
  P --> R["시간축 관절 정합 · 관측 마스크"]
  R --> E["독립 동작 구간 · 이벤트 후보"]
  B --> E
  P --> T["학습된 양방향 temporal head"]
  E --> A["근거와 불확실성을 보존한 결과"]
  T --> A
  A --> D["프레임 디버거 · 실험적 API/UI"]
```

학습기는 실제로 학습·저장·재로딩·추론할 수 있는 NumPy/SciPy 모델이다.
관절의 몸통 상대 좌표, confidence, 관측/보간 마스크, 속도와 앞뒤 문맥을 사용하고,
세 개의 공개 단계에 대해 softmax head를 학습한다. 전체 영상의 단계 순서는
전역 decoding으로 결정한다. TCN, Transformer 또는 VLM을 학습한 구현은 아니다.

독립 엔진은 신체·손·발·배트의 구간을 각각 계산한다. 발 움직임을 찾지 못해도
손과 몸통 분석은 계속된다. 횡방향 발 이동은 수직 레그킥을 필수로 요구하지 않는다.
여러 구간의 중첩, 관측 공백, 좌우 identity의 모호함을 출력에 남긴다.
학습된 `contact_boundary`와 실제 `contact`는 별도 필드다.

현재 보정기는 발목 이름의 순간적/지속적 교환을 보수적으로 제안한다. 첫 관측의
좌우 이름을 기준으로 삼으므로, 영상 전체의 잘못된 anatomical label 또는 여러
관절이 함께 교환된 상황을 해결했다고 주장하지 않는다. confidence는 위치 정답률이 아니다.

## 2. 환경 준비

저장소 루트에서 Python 3.11 또는 3.12와 FFmpeg/ffprobe를 준비한다. 이 작업의
실측 환경은 Linux CPU다. 아래 M4 명령 경로는 동일한 ONNX CPU backend를 사용하지만,
실제 M4·RTX 3070·Colab의 실행 속도나 정확도를 측정했다는 의미는 아니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,rtmpose,temporal]'
export ORT_DISABLE_TELEMETRY=1
ffmpeg -version
ffprobe -version
```

ONNX Runtime의 [공식 비활성화 설정](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md)에
따라 이 환경 변수는 **ORT 초기화 전에** 지정한다. 앱도 import 초기에 기본값을 설정한다.
이번 실행에서는 텔레메트리 통신의 미검증 payload를 이유로 환경의 자동 승인 검토가
초기 실행을 중단했다. 완료된 캐시는 보존하고, 초기화 전 비활성화 설정으로 남은 추론을
재개했다. 모델·provider·임계값을 변경한 실험은 아니며, 두 추출 구간의 fingerprint를
별도로 남겼다. 초기화 후 API 호출만으로는 초기 이벤트를 막지 못할 수 있다.

`SQLAlchemy<2.1`을 지정한 이유는 기존 `postgresql://` 연결과 psycopg2 의존성을
유지하기 위해서다. 새 환경에서 2.1을 설치하면 기본 드라이버가 달라져 기존 앱의
import와 테스트가 실패했다. 데이터베이스 스키마 변경은 필요하지 않다.

새 스크립트는 모두 `python -m scripts.<이름>`으로 실행한다. 파일 경로를 바로
실행하면 Python의 모듈 탐색 경로에 따라 `scripts` import가 실패할 수 있다.

## 3. 자신의 영상 한 개 분석

```bash
python -m scripts.analyze_swing_accuracy \
  --video /absolute/path/swing.mp4 \
  --output .accuracy-local/my_swing
```

기본 오프라인 경로는 decode된 프레임을 모두 유지한다. 비용을 줄이려고
`--analysis-fps 30`을 지정하면 그만큼 시간 해상도를 잃는다. 원본 프레임 지도는
유지된다. 서비스 shadow 경로는 기존 30 FPS 정규화 입력을 공유한다.

- `--batting-direction left|right`: 실제 타격 방향을 알고 있을 때 제공한다.
  왼손 타자는 서비스와 동일하게 영상 좌표를 mirror하고 원본으로의 역변환을 보존한다.
  pixel mirror 후 모델이 부여하는 좌우 관절 이름도 원본 사람의 이름으로 복원한다.
  좌표만 반전하는 경우와 다르며, 이번 변경에서 실제 RTMPose 영상 반사 실험으로
  확인한 변환 오류를 수정했다. source-side 이름 provenance가 없는 오래된 mirrored
  캐시는 재추출해야 한다. 반사하지 않은 Penn baseline에는 이 수정이 적용되지 않는다.
- `--verified-capture-fps 240`: 실제 촬영 cadence가 확인된 경우에만 제공한다.
  AVI 재생 FPS 또는 슬로모션 export metadata를 확인된 촬영 FPS로 넣지 않는다.
- `--model .accuracy-local/models/phase_head.npz`: 아래에서 학습한 모델을 추가한다.
- `--single-swing-confirmed`: 영상을 직접 검토해 완전한 스윙 한 개임을 확인한
  오프라인 입력에만 명시한다. 이미 검출된 복수 후보를 덮어쓰거나, 기존 분류기가
  잘라낸 구간에 전체 세 단계가 있다고 승인하는 옵션은 아니다.
- `--labels review.jsonl`: 독립적으로 판독한 이벤트 또는 출처가 명확한 reference를
  표시할 때 사용한다. 자세한 형식은 [디버거 문서](accuracy_debugging.md)에 있다.

출력은 `analysis.json`과 `debug.html`이다. HTML은 원본 프레임을 내장하므로 브라우저에서
외부 서버 없이 열 수 있다. 영상·관절 캐시·디버거에는 개인 영상이 포함될 수 있으므로
`.accuracy-local/`은 Git에서 제외한다. 공개 PR에는 원본 영상과 캐시를 넣지 않는다.

이미 추출한 입력을 재분석할 때는 동일한 미디어 해시를 요구한다.

```bash
python -m scripts.analyze_swing_accuracy \
  --video /absolute/path/swing.mp4 \
  --cache .accuracy-local/my_swing/analysis.json \
  --model .accuracy-local/models/phase_head.npz \
  --output .accuracy-local/my_swing_replay
```

기존 캐시의 시간 지도나 handedness를 바꾸려면 영상을 다시 추출한다.
legacy tracked pose만 있는 캐시에서는 deterministic 분석을 실행할 수 있지만,
raw pose로 학습된 temporal 모델에 그 값을 몰래 대입하지 않는다.

학습과 서비스/재생은 같은 입력 검증기를 사용한다. raw/추적 관절이 함께 있으면 raw를
선택하고, 캔버스·프레임 지도·원본 길이·반전 이력의 모순을 거절한다. 기존 분류기가
스윙을 분리했다면 독립 분석도 같은 구간만 사용하며 원본 번호를 유지한다. 그 구간이
학습기의 세 단계 전체를 포함한다고 입증할 수 없어 학습된 경계는 보류한다. `--model`을
요청했는데 경계가 보류된 경우 CLI는 종료 코드 1을 반환하지만, 원인을 확인할 수 있는
JSON/HTML과 독립 동작 근거는 생성한다.

## 4. Penn 데이터 준비

원본은 [공식 Penn Action 페이지](https://dreamdragon.github.io/PennAction/)에서 받는다.
저장소의 [데이터 README](../datasets/penn_action_baseball/README.md)를 함께 확인한다.
공개 다운로드가 원본 영상의 무제한 재배포 권한을 뜻하지 않으므로 원본·MAT·추출
캐시·학습 가중치는 이 PR에 포함하지 않는다. 공개된 coarse phase 라벨은 기존
manifest의 출처와 정의를 유지한다.

```bash
mkdir -p .accuracy-local
curl --fail --location \
  --output .accuracy-local/Penn_Action.tar.gz \
  https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz

python -m scripts.prepare_penn_accuracy \
  --archive .accuracy-local/Penn_Action.tar.gz \
  --output .accuracy-local/penn
```

준비 도구는 고정된 공식 archive SHA-256, MAT 라벨 해시, 원본 JPEG와 AVI의 **모든
압축 영상 패킷**을 검증한다. FFmpeg 버전 때문에 AVI 컨테이너 해시가 달라지는 경우
기존 해시를 덮어쓴 것으로 숨기지 않고, 로컬 manifest에 canonical/local 해시를
함께 저장한다. 프레임을 재인코딩하거나 단계 라벨을 재생성하지 않는다.

173개 영상 중 공개 단계 라벨과 프레임 수가 일치하는 170개를 학습/경계 평가에
사용한다. 기존 분할은 train 113개, val 57개다. 이미 연구에 사용한 val과 pilot은
**development set**이며 독립 final test로 부르지 않는다. 선수/원본 방송 단위의
분리 여부를 확인하지 못한 상태에서 선수 일반화 성능을 주장하지 않는다.

## 5. 실제 포즈 추론과 baseline 고정

```bash
python -m scripts.cache_swing_evidence \
  --manifest .accuracy-local/penn/manifest.jsonl \
  --data-root .accuracy-local/penn \
  --output .accuracy-local/evidence
```

이 경로는 영상에서 실제 RTMPose 추론을 수행하고, 같은 입력에서 기존 손목/배트/
분류 경로를 실행한다. raw pose와 legacy tracked pose를 따로 보존한다. MAT의 정답
관절 좌표를 모델 입력으로 사용하지 않는다. source frame, 크롭/미러링 행렬, 모델
파일 해시, 코드 해시, 패키지 버전, 처리 시간과 프로세스 peak RSS를 남긴다.

재실행 시 동일한 해시와 시간 provenance인 캐시는 재사용한다. 중단된 JSON을
복구하거나 모델/설정/코드를 바꾼 경우 `--overwrite` 또는 새 출력 디렉터리를 사용한다.
출력 디렉터리 하나에 여러 추출 프로세스를 동시에 쓰지 않는다.

`source_fps=null`인 Penn에서는 per-frame 속도와 프레임 오차만 사용한다. 30 FPS로
포장한 AVI로 밀리초 오차, m/s, 실제 운동사슬 지연을 만들어내지 않는다.

## 6. 학습과 정량 비교

```bash
python -m scripts.train_swing_temporal \
  --manifest .accuracy-local/penn/manifest.jsonl \
  --pose-cache .accuracy-local/evidence/pose_cache.json \
  --output .accuracy-local/models/phase_head.npz \
  --report .accuracy-local/temporal_report.json

python -m scripts.compare_accuracy_engines \
  --manifest .accuracy-local/penn/manifest.jsonl \
  --pose-cache .accuracy-local/evidence/pose_cache.json \
  --model .accuracy-local/models/phase_head.npz \
  --output .accuracy-local/engine_comparison.json

python -m scripts.evaluate_pose_accuracy \
  --manifest .accuracy-local/penn/manifest.jsonl \
  --data-root .accuracy-local/penn \
  --pose-cache .accuracy-local/evidence/pose_cache.json \
  --output .accuracy-local/pose_accuracy.json
```

정규화와 모델 파라미터는 train에서만 학습한다. 모델 NPZ를 저장한 뒤 다시 로드해
val 추론을 수행한다. pickle을 사용하지 않으며 파라미터 checksum과 feature version을
검사한다. 모델 설정을 바꾸는 후속 실험은 별도 run으로 기록한다.

### 이미 학습된 실험 모델 사용

별도로 제공한 `MySwing_accuracy_v1_model_and_full_results.zip`에는 실제로 평가한
`phase_head.npz`, 전체 수치 리포트와 사용 안내가 들어 있다. 원본 영상·MAT·관절 캐시나
RTMPose 가중치는 포함하지 않는다. 압축을 푼 모델 경로를 위의 `--model`에 전달하면
temporal head를 다시 학습하지 않고 자신의 영상에서 시험할 수 있다.

- NPZ 크기: 36,727 bytes
- SHA-256: `1ff5837c731ba19cf17b1f99e29b4b42adb92c7a690323aac73c013a32d10a4d`
- Feature version: `body_relative_context.v3`, 665차원
- 학습: 실제 RTMPose raw 관절, Penn train 113개, NumPy/SciPy softmax
- 상태: 개발 실험용. 한 개의 완전한 세 단계 스윙을 가정하며, 새 선수·다른 cadence·
  잘린 영상·복수 스윙·스윙이 없는 영상의 성능은 확인하지 않았다.

이 모델의 `contact_boundary`는 공개된 단계 경계다. 실제 배트–공 접촉이나 앞발 최초
접지를 계측하는 모델이 아니며, 다운로드해서 연결하더라도 기본 엔진 전환 근거가
생기지는 않는다. 모델 metadata의 `accuracy_validated_for_default`는 `false`다.

### 학습기 입력의 원본 프레임 간격

현재 학습기의 context offset `[-4, -2, 0, 2, 4]`와 `max_derivative_gap=3`은
**원본 프레임 번호 단위**다. 예를 들어 120 FPS 원본을 초당 30장으로 분석하면
원본 번호가 `0, 4, 8, ...`이 된다. 현재 설정에서는 모든 속도 feature가 마스킹되고,
`-2`, `+2` context도 비어 있게 된다. 위치 등 다른 feature는 남아 있으므로 경계가
출력되더라도 속도 정보까지 충분히 관측했다고 해석할 수 없다.

결과의 `diagnostics`에서 `median_source_frame_step`,
`direct_velocity_joint_samples`, `velocity_feature_coverage_all_joint_slots`,
`sampling_warnings`를 확인한다. 프레임 증가폭 중앙값이 derivative gap 한계를
넘으면 경고를 남긴다. 경고를 표시하기 위해 계산식이나 기본 설정을 바꾸지는 않는다.

독립 offline CLI는 기본적으로 디코딩한 모든 프레임을 보존하지만, 기존 서비스의
다운샘플링 경로에서는 원본 간격이 커질 수 있다. 모든 프레임을 보존한 영상에서도
Penn과 다른 실제 촬영 FPS·동작 속도에 대한 일반화는 별도 검증이 필요하다.
새 sampling protocol은 학습·평가·서비스 입력을 함께 맞춘 별도 실험으로 기록하며,
이 검증 전에는 learned head의 기본 비활성 상태를 유지한다.

### 동일 코호트의 비교와 분모

학습 리포트는 train의 경계 위치 비율 중앙값만 쓰는 **영상 정보를 보지 않는 baseline**도
제공한다. 이보다 못한 결과를 복잡한 모델의 성공으로 설명하지 않는다. 기존 엔진과의
비교는 같은 57개 영상의 `phase_2_start`에 대해서만 수행하며, 관계없는 foot plant나
물리적 contact 이벤트를 해당 라벨로 채점하지 않는다.

MAE/median/P90은 예측을 반환한 표본의 조건부 오차다. 별도로 미검출, coverage,
전체 관측 가능한 라벨을 분모로 하는 ±1/2/3/5프레임 정확도와 score별
coverage–accuracy를 제공한다. 예측이 사라져 조건부 MAE만 좋아지는 현상을
개선으로 계산하지 않는다. `absent`와 `unclear` reference는 구분한다.

Pose 평가는 13개 Penn 관절 중 head와 nose의 정의가 다른 점을 고려하여 body 12개만
비교한다. 공식 라벨의 pixel origin과 좌우 이름 대응에 불확실성이 있으므로 원래
이름을 기준으로 한 결과와 **전체 영상에 동일한 좌우 permutation**을 적용한 민감도를
분리한다. 매 프레임 정답에 맞춰 더 좋은 이름을 고르는 방식은 사용하지 않는다.
보정 전후에는 같은 관측점 집합의 오차와 전체 visible-GT 분모를 함께 보고한다.

## 7. 서비스에서 shadow 결과 보기

worker가 읽을 수 있는 모델 경로를 지정하고 worker를 재시작한다.

```bash
export MYSWING_ACCURACY_ENGINE_MODE=shadow
export MYSWING_ACCURACY_TEMPORAL_MODEL_PATH=/absolute/path/phase_head.npz
```

모델 경로를 지정하지 않으면 독립 deterministic 분석만 추가한다. 새 결과는 기존
`swing_phases_data` JSONB의 `accuracy_analysis`에 저장되고, report API와 React 화면에
실험적 이벤트 표가 추가된다. 기존 phases, biomechanics anchor, 평가/추천 점수는
새 후보로 변경하지 않는다. 새 엔진 또는 선택적 모델이 실패하면 그 원인과 unavailable
상태를 기록하며 기존 결과를 유지한다. 기본 설정은 `off`다.

worker의 `accuracy_analysis` JSONB 필드 및 공개 API에는 `myswing.accuracy.public.v1`의 허용된 이벤트·단위·
지원 구간·선택 범위·모델 버전/해시·안전한 오류 코드만 저장/노출한다. 학습 코호트와
상세 provenance, 관절 배열, 내부 경로와 예외 문자열은 오프라인 결과에만 남긴다.
이전 DB에 저장된 전체 연구 결과도 API 조회 때 같은 허용 목록을 적용한다.
worker soft timeout은 선택 기능 실패로 바꾸지 않고 기존 task 실패 처리에 전달한다.

## 8. 외부 GPU와 Colab으로 넘길 때

이번 실행 환경에는 사용자의 RTX 3070 SSH 설정, NVIDIA 장치, Colab 인증 세션이 없었다.
연결되었다고 가정하거나 원격 작업을 실행한 것으로 기록하지 않는다. temporal head
학습 자체는 CPU에서 동작한다. 외부 GPU는 포즈/영상 특징 추출 후보 실험에 유용하다.

외부 환경에서 같은 브랜치와 private 데이터 준비 절차를 사용하고, ONNX Runtime의
[공식 CUDA 설치 조건](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)에
맞춘 별도 환경에서 provider를 먼저 확인한다.

```bash
python -c 'import onnxruntime as ort; print(ort.get_available_providers())'
```

실제로 `CUDAExecutionProvider`가 확인된 환경에서만 `MYSWING_RTMPOSE_DEVICE=cuda`로
추출한다. 모델·코드·입력 해시를 유지하고 CPU와 동일 프레임의 좌표/이벤트 결과를
비교한 뒤 성능 차이를 기록한다. M4의 CoreML/MPS 경로도 별도 검증 대상으로 남긴다.

## 9. 다음 실험의 우선순위

1. 새 선수/새 촬영의 원본 영상을 별도 보관하고 first-foot-contact, 손 전진 시작,
   물리적 contact의 프레임 또는 구간을 두 명이 독립 판독한다. 실제 없는 이벤트,
   보이지 않는 이벤트, 영상이 잘린 경우를 구분한다. 기존 pilot은 개발 회귀용으로 유지한다.
2. 정면/측면/대각, 노스트라이드/토탭/레그킥, 가림/블러를 포함한 분할에서 이벤트별
   오류와 coverage를 비교한다. VLM 판독과 기존 예측은 사람의 adjudicated GT가 아니다.
3. 배트 handle/barrel 직접 관측 라벨과 foot heel/toe 라벨을 확보하고 RTMW·point tracker·
   배트 detector를 같은 입력에 비교한다. endpoint 오차와 이벤트 오차가 줄어야 채택한다.
4. pose-only 학습기가 clip 편집 비율 baseline을 안정적으로 넘는지 확인한 뒤,
   frozen RGB/video feature를 추가하는 ablation을 수행한다. 큰 모델 도입 자체를 성과로 삼지 않는다.
5. 독립 test에서 주요 이벤트의 정밀도, abstention, 임팩트/착지의 실제 의미를 검증한
   후에만 기본 엔진 전환을 검토한다.

## 10. 테스트

```bash
python -m pytest tests/unit -q
cd frontend
npm ci
npm run build
npm run test:run
```

synthetic 테스트는 상태 의존성, mirroring, 공백, 마스크, 원본 프레임 매핑, split leakage,
직렬화의 회귀를 검증한다. 실제 새 영상의 정확도 입증을 대신하지 않는다. 디버거의
브라우저 상호작용 검증 여부와 외부 서비스가 필요한 integration test 결과는 실험
리포트에 별도로 명시한다.
