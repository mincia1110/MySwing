# Accuracy-first 엔진: 실제 실행 결과와 해석

실행일: **2026-12-15**. 기준 커밋:
`ea5d91af8ef6ef77478cddee76c8ec1a0f735f20`.

이 문서의 원래 수치는 PR 최초 커밋 `506c5ce`의 전체 클립 실험 기록이다. 리뷰 반영 후
서비스는 기존 분류기가 잘라낸 구간에서 학습 경계를 보류한다. 동일한 저장 모델의
전체 클립 직접 추론 114개 결과는 그대로지만, 현재 서비스는 57개 중 54개를 반환한다.
최신 서비스의 전체 분모·보류율과 리뷰 수정 내용은
[PR 리뷰 반영 및 재검증](accuracy_pr_review_fixes.md)에 별도로 기록했다.

이번 변경은 실제 영상 추론, CPU temporal model 학습, 저장 artifact 재로드 평가,
서비스와 같은 추론 경로의 비교, 관절 위치 평가, 프레임 디버거까지 실행하는 구현이다.
다만 **기존 엔진을 기본값에서 교체할 근거는 아직 충분하지 않다.** Penn의 기존 val은
개발 데이터이며, 물리적 contact·첫 발 착지·새로운 선수에 대한 정답 검증이 없다.
`MYSWING_ACCURACY_ENGINE_MODE=off`를 유지한다.

## 1. 무엇을 입력하고 비교했는가

공식 Penn archive에서 야구 타격 **173개 영상, 7,561프레임**을 준비했다.
공개 coarse phase 라벨과 프레임 수가 맞는 170개를 대상으로 실제 RTMPose-m/ONNX CPU
추론을 실행했다. 기존 train 113개와 val 57개를 유지했다. 원본 JPEG와 재포장 AVI의
모든 압축 JPEG 패킷이 같음을 확인했으며, FFmpeg 컨테이너 해시 차이는 별도 기록했다.

정답 MAT 관절은 포즈 위치 평가에만 사용했다. 학습 입력은 실제 영상에서 얻은 raw pose다.
좌표 정규화와 모델 파라미터는 train에서만 fit했다. val을 독립 test로 부르지 않으며,
선수 단위 분리를 입증하지 못했다. 실제 촬영 FPS가 미확인인 데이터이므로 모든 이벤트
오차는 원본 프레임 단위다. 30 FPS AVI를 근거로 밀리초 오차를 계산하지 않았다.

첫 실제 temporal fit 전에 [설정과 v3 수정 사유](../experiments/accuracy_v1/protocol.json)를
고정했다. 수평 반사 augmentation이 선형 모델의 수평 성분을 상쇄하는 문제는 수학적
검토와 synthetic 회귀 테스트로 수정했으며, 실제 val 점수를 보고 조정하지 않았다.
모델은 NumPy/SciPy의 665차원 양방향 context softmax head다. 대형 video foundation
model이나 Transformer를 실행했다고 주장하지 않는다.

### 기존 baseline 보존

원래 커밋을 별도 detached checkout에 보존했다. 핵심 pose/tracker/bat/classifier 파일과
주요 분석 함수의 동일성을 확인했다. 영상 `0168`을 원래 checkout에서 다시 실행한
예측과 진단은 계측용 캐시 경로와 완전히 일치했다. 두 경로 모두 기존 예측은 source
frame 7이었다. 전체 170개를 두 checkout에서 각각 실행한 것은 아니다.

원래 단위 테스트 1,219개가 통과했다. 세부 코드 해시와 단일 영상 재현 범위는
[baseline provenance](../experiments/accuracy_v1/baseline_provenance.json)에 있다.
긴 추론 작업 중 이루어진 캐시 검증 보강을 추출 시점의 코드인 것처럼 소급 기록하지 않는다.

## 2. 스윙 경계 정량 비교

### 공개 후반 스윙 경계 (`phase_2_start`)

| 방법 | 반환 | Bias | MAE | Median AE | P90 AE | ±1 | ±2 | ±3 | ±5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 기존 엔진 | 55/57 | -4.04 | 8.40 | 6.00 | 18.20 | 5.3% | 24.6% | 29.8% | 45.6% |
| train 경계 비율 중앙값 | 57/57 | +0.12 | 2.58 | 2.00 | 5.00 | 38.6% | 63.2% | 70.2% | 91.2% |
| 신규 temporal head | 57/57 | +0.04 | 0.74 | 0.00 | 1.40 | 89.5% | 93.0% | 94.7% | 98.2% |

동시에 예측한 55개만 비교해도 MAE는 **8.40→0.65프레임**이었다. 53개에서 오차가 줄고,
1개에서 늘었으며, 1개는 같았다. 기존 미검출 2개에서도 새 모델이 경계를 반환했다.
전체 57개 분모의 ±3프레임 정확도는 **29.8%→94.7%**였다.

### 공개 백스윙 경계 (`phase_1_start`)

| 방법 | 반환 | Bias | MAE | Median AE | P90 AE | ±1 | ±2 | ±3 | ±5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train 경계 비율 중앙값 | 57/57 | -1.98 | 3.35 | 3.00 | 7.00 | 31.6% | 47.4% | 57.9% | 77.2% |
| 신규 temporal head | 57/57 | -0.79 | 1.98 | 2.00 | 3.00 | 40.4% | 77.2% | 91.2% | 93.0% |

세 coarse phase의 전체 **2,555프레임** 정확도는 **93.9%**, mean IoU는 **86.4%**였다.
관측이 부족한 4프레임도 분모에 포함했다. 기존 UI의 여섯 phase와 동일한 ontology가 아니다.

모든 이벤트 예측은 정수 source frame이다. 소수점 MAE/P90은 집계 통계값이다.
저장소의 과거 baseline 수치를 가져오지 않고 이번 실행 환경에서 다시 측정했다.

![전체 검증 분모 기준 경계 오차 허용 범위 곡선](../experiments/accuracy_v1/boundary_accuracy.svg)

공개 `view` annotation별 신규 후반 경계 결과도 남긴다. front/back 각 4개로 표본이 작고,
이 annotation을 좌우 타격 방향이나 독립 카메라 일반화 검증으로 바꾸어 해석하지 않는다.

| view | 영상 수 | MAE (frame) | ±3 정확도 |
| --- | ---: | ---: | ---: |
| back | 4 | 1.75 | 75.0% |
| front | 4 | 2.25 | 75.0% |
| left | 22 | 0.59 | 95.5% |
| right | 27 | 0.48 | 100.0% |

[동일 cohort 비교](../experiments/accuracy_v1/engine_comparison.json),
[학습·재로드 평가](../experiments/accuracy_v1/temporal_report.json),
[전체 경계 예측 CSV](../experiments/accuracy_v1/event_predictions.csv)에 근거를 보존했다.

`contact_boundary`는 공개 라벨 `phase_2_start`와의 일치도다. 이를 실제 배트–공 접촉
검출 정확도로 읽으면 안 된다. 기존 엔진의 impact proxy도 같은 coarse reference에
대해서만 비교했다. `backswing_end` 역시 공개된 첫 경계의 정의를 따른다.

시간 비율 baseline은 train 영상의 `boundary / (frames - 1)` 중앙값만 사용한다.
입력 영상의 동작을 관찰하지 않는 기준선이다. 학습 모델이 기존 엔진을 앞서더라도
이 기준선 대비 이점을 함께 검토해야 한다. 편집된 짧은 영상의 경계 위치를 외우는 것이
실제 동작 이해로 보이는 문제를 확인하기 위한 비교다.

MAE·median·P90은 반환한 예측에서의 조건부 오차다. ±1/2/3/5프레임 정확도는 **전체
관측 가능한 val 라벨**을 분모로 하며, 미검출도 실패로 포함한다. score threshold별
coverage–accuracy 곡선은 원본 JSON에 있다. score를 보정된 정답 확률로 해석하지 않는다.

### 저장 결과의 독립 점검

학습을 다시 하거나 파라미터를 조정하지 않은 별도 읽기 전용 감사에서 저장 NPZ를
다시 로드해 57개 영상의 두 이벤트, 총 114개 결과가 모두 같음을 확인했다. 실제 서비스
경로에서도 두 이벤트가 모두 일치했다. train만으로 다시 계산한 정규화 mean/scale은
저장 배열과 최대 차이가 0이었고, 원본 JPEG 7,440개의 해시 검사에서 train/val 사이의
완전히 동일한 JPEG는 없었다. 집계 오차와 누락을 포함한 segmentation 분모도 재계산했다.

이는 같은 선수·세션이나 유사 영상까지 독립이라는 증명이 아니다. 원래 phase-label
`.npy` archive가 로컬에 없어 라벨 출처를 새로 유도하지는 못했고, 체크인된 manifest와
builder의 프레임 convention을 확인했다. 영상 편집 길이에 의존하는 shortcut도 완전히
배제하지 못한다. [독립 감사 기록](../experiments/accuracy_v1/independent_audit.json)에
검사 범위와 한계를 남긴다.

## 3. 관절 위치·시간축 정합 평가

개발 val 57개에서 **visible GT 관절 25,823개**를 분모로 평가했다.
아래 표는 공개 이름을 유지한 0-based origin 가정의 결과다.

| 경로 | 좌표 반환 coverage | 조건부 평균 거리 오차 | PCK@0.05 (전체 GT) | PCK@0.10 (전체 GT) |
| --- | ---: | ---: | ---: | ---: |
| raw | 98.4% | 47.55 px | 5.7% | 17.7% |
| legacy_tracked | 98.6% | 47.49 px | 5.8% | 17.8% |
| refined_usable | 97.9% | 47.58 px | 5.7% | 17.5% |

`legacy_tracked`의 반환 좌표에는 보간 관절 59개가 포함된다. raw와 refined_usable의
반환 좌표에는 보간 관절이 없으므로, 이 표를 세 방법의 직접 관측률 비교로 읽지 않는다.

**이 결과로 pose refinement의 위치 정확도 개선을 주장하지 않는다.** 공통으로 반환한
25,287개 관절에서 평균 거리 차이는 −0.021 px, 잔차 2차 차분 평균은 3.783→3.754였다.
그러나 128개 관절을 추가로 보류하면서 전체 GT 기준 PCK는 낮아졌다. 큰 품질 향상이
확인된 결과가 아니며, 이 보정기의 주된 역할은 모호함 표시와 보수적 근거 선택이다.

고정된 전체 좌우 permutation 민감도에서 raw 평균 오차는 **7.95 px**로 크게 달라졌다.
1-based origin 가정에서는 공개 이름 47.56 px, 고정 permutation 8.34 px였다.
이 47.55→7.95 차이는 **동일 예측과 다른 라벨 대응을 비교한 진단**이며 모델 개선량이 아니다.
발목 matching은 2,450쌍 중 2,385쌍에서 반대 이름을 선호했다. 이를 2,385회의 시간축
identity switch로 계산하지 않았다. 검증 cohort의 MAT/JPEG 1픽셀 크기 불일치는 3개였다.

[관절 평가 집계](../experiments/accuracy_v1/pose_accuracy.json)와
[영상·방법별 342행 CSV](../experiments/accuracy_v1/pose_per_clip.csv)에 나쁜 결과와
모든 origin 가정을 함께 보존했다.


Penn의 공개 관절 이름 순서와 모델 출력의 좌우 의미 대응에 큰 차이가 관찰되었다.
공식 annotator 지침은 사람 기준의 anatomical left/right를 요구한다. 따라서 이 차이를
확인 없이 화면 좌우 convention이나 매 프레임 identity switch로 단정하지 않았다.
원래 이름 기준을 주 결과로 남기고, 모든 영상·모든 프레임에 **같은 좌우 permutation**을
적용한 민감도를 함께 제시한다. 프레임마다 정답에 더 가까운 이름을 선택하지 않는다.

PCK 분모는 전체 visible GT이며, 누락 관절은 정답으로 계산하지 않는다. 이 실험의 scale은
영상별 annotation bbox 긴 변의 중앙값이다. 일반 논문의 torso-normalized PCK와 같은
프로토콜이라고 주장하지 않는다. Penn head와 COCO nose가 다른 점을 고려해 body 12개
관절만 비교했다. 0-based/1-based pixel origin 결과를 모두 보존하고, 더 좋은 값을 골라
주 결과로 삼지 않았다. MAT/JPEG 크기 차이가 1픽셀인 경우 명시적으로 기록하고 좌표를
재조정하지 않았다.

## 4. 실제 픽셀 반전 처리 오류

원본 이미지와 실제 `cv2.flip` 이미지 각각에서 RTMPose를 다시 실행했다. 추론 전마다
bbox tracking 상태를 초기화하고 반전 결과를 원본 pixel 좌표로 복원했다.

| source 이미지 | 양쪽 가설에서 공통으로 관측된 body 관절 | 이름 유지 RMS | 좌우 이름 복원 RMS |
| --- | ---: | ---: | ---: |
| `0168:0` | 12/12 | 36.99 px | 1.27 px |
| `0170:27` | 12/12 | 46.62 px | 1.03 px |
| `0200:20` | 8/12 | 47.23 px | 8.03 px |
| 합계 | 32/36 | 43.43 px | 4.14 px |

비교 기준은 **원본 이미지의 모델 출력**이다. anatomical GT 정확도나 좌타자 전체 성능을
측정한 값이 아니다. 누락 4개 관절을 0오차로 처리하지 않았다. 이 결과에 따라 픽셀 반전
후 모델이 붙인 양측 이름을 PoseTracker 이전에 복원하도록 수정했다. 실제 픽셀 추론과
이미 계산된 좌표 배열의 대수적 반사는 서로 다른 검증이다.

[파생 수치](../experiments/accuracy_v1/pixel_mirror_summary.json)와
`python -m scripts.diagnose_pixel_mirror --help`로 재현 범위를 확인할 수 있다.

**영상 `0170`의 49프레임 전체**를 새로 추론하는
왼손 타자 preprocessing 경로도 실행했다. 실제 모델·가중치 SHA는 기존 캐시와 동일했다.
공통 source frame의 body 관절 588개 슬롯 중 원본 579개, 반전 경로 574개가 기준을
충족했으며, 공통 571개에서 source 좌표 RMS 차이는 **1.73 px**였다.

다만 손 속도 정점은 34→35, 발 이동 시작은 24→11로 바뀌었고, 발 안정화 42와 배트선
속도 정점 14는 반전 경로에서 unavailable이 되었다. 이 명령은 handedness routing도
함께 바꾸므로 원인을 픽셀 반전 하나에만 돌릴 수 없다. 성공한 것은 좌표·이름 복원과
전체 실행 경로이며, 모든 이벤트의 반사 불변성이나 좌타자 정확도를 입증한 것은 아니다.
[영상 전체 통합 검증 기록](../experiments/accuracy_v1/mirrored_clip_summary.json)을 남긴다.

## 5. 독립 이벤트 엔진에서 달라진 점

load/stride 상태가 없으면 다음 움직임도 찾지 못하는 구조를 제거했다. 몸통 구성 변화,
발 이동과 안정화, 손 이동·속도 정점, 관측된 배트선의 속도 정점을 독립적으로 계산한다.
구간이 겹칠 수 있고, 일부 모달리티가 없으면 해당 근거만 unavailable로 남는다.
기존 classifier 예외가 발생해도 이미 얻은 pose/bat 근거를 버리지 않는다.

| 이벤트 | 반환 / 57개 | coverage |
| --- | ---: | ---: |
| `bat_speed_peak` | 13/57 | 22.8% |
| `body_motion_onset` | 56/57 | 98.2% |
| `contact` | 0/57 | 0.0% |
| `foot_motion_onset` | 54/57 | 94.7% |
| `foot_plant_candidate` | 47/57 | 82.5% |
| `hand_motion_onset` | 56/57 | 98.2% |
| `motion_end` | 3/57 | 5.3% |
| `peak_hand_speed` | 56/57 | 98.2% |


이 표는 **반환 coverage이며 정확도가 아니다.** 첫 발 착지 정답이 없으므로
`foot_plant_candidate`를 착지 정확도로 채점하지 않았다. 실제 영상 `0170`에서 발 안정화
후보 42는 눈으로 확인한 최초 접지 시점과 달랐다. 관측 배트선의 속도 정점 14도 접촉으로
볼 수 없었다. 이런 실패를 숨기지 않고, 두 후보의 의미를 제한했다. 물리적 `contact`는
근거가 없으므로 unavailable로 남긴다.

새로운 생체역학 숫자를 만들어내지 않았다. 몸통 상대 손 이동은 2D 투영 속도이며,
배트선 속도 정점은 물리적 배트 속도가 아니다. 체중 이동, 실제 3D 분리각, 운동사슬 순서,
정확한 attack angle을 이 결과로 승인하지 않는다.

## 6. 실행 시간과 자동화 검증

실제 추론 170개, **7,440프레임**의 완료 캐시를 확보했으며 추출 실패는 0개였다.
클립별 영상·포즈·기존 엔진 처리 시간 합계는 **45.4분**이었다.
두 추출 프로세스 중 최대 peak RSS는 **653.2 MiB**였다.
이 값은 프로세스 누적 high-water mark이며 영상 한 개의 독립 peak 메모리가 아니다.

| 작업 | 측정 시간 | 범위 |
| --- | ---: | --- |
| Temporal parameter fit | 3.27초 | 이미 추출한 포즈, CPU L-BFGS 107회 반복, 수렴 |
| 특징 생성·학습·재로드 평가 전체 | 4.90초 | 영상 추출 제외 |
| 57개 validation head 추론 | 0.078초 | 이미 계산한 특징, 파일 재로드 후 |
| 서비스 경로의 신규 분석·비교 | 1.80초 | 57개 캐시, 독립 엔진과 모델 재로드 포함 |
| 관절 GT 평가·민감도 계산 | 4.55초 | 57개, 양쪽 pixel-origin 가정 |

학습 프로세스 peak RSS는 **525.2 MiB**였다.
모델 NPZ는 **36,727 bytes**다. 추론·테스트 등 다른 작업이 동시 실행되었으므로 제어된
하드웨어 성능 비교가 아니다. 학습/평가에는 `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`을 사용했다.

초기 121개 추출 후 SDK 기본 텔레메트리가 자동 승인 검토에서 차단되어,
공식 `ORT_DISABLE_TELEMETRY=1`을 **프로세스 초기화 전에** 설정하고 남은 49개를 재개했다.
완료된 캐시의 fingerprint는 변경하지 않았고, 모델·provider·수치 설정이 같은지 확인했다.
[두 추출 구간의 provenance](../experiments/accuracy_v1/extraction_summary.json)를 보존했다.


백엔드 전체 자동화 테스트 **1,422개**가 통과했다. 프론트엔드 **23개 파일의 131개
테스트**와 production build가 통과했다. 새 Python 코드 Ruff, `pip check`,
`git diff --check`도 통과했다.
[검증 기록](../experiments/accuracy_v1/verification.json)과
[실행 환경](../experiments/accuracy_v1/environment.json)을 함께 남긴다.

실제 영상에서 standalone HTML/JSON 생성과 source-coordinate overlay를 확인했다.
브라우저 설치 다운로드가 차단되어 실제 브라우저 interaction 검증은 수행하지 못했다.
프론트엔드 자동화 테스트를 사람이 브라우저에서 검토한 결과로 바꾸어 표현하지 않는다.
실행 환경은 Linux CPU다. 사용자의 M4, RTX 3070 SSH, 인증된 Colab에는 접근할 수 없었다.
GPU 학습이나 해당 장비에서의 속도를 측정한 것으로 기록하지 않는다.

## 7. 기본 엔진 전환 전에 필요한 근거

1. 새로운 선수·촬영의 영상으로 별도 test를 만들고, 첫 발 접지와 실제 contact를
   두 명 이상이 독립 판독한다. absent, unobservable, ambiguous를 구분한다.
2. source FPS·좌우타자·카메라 방향·stride 스타일·가림에 따른 오류를 분리한다.
   현재 temporal context와 미분 gap은 원본 프레임 단위이므로 cadence 불변성이 없다.
   120→30 FPS처럼 source step이 4가 되면 현재 기본값에서는 속도 feature가 비활성화된다.
3. 실제 배트 handle/barrel 관측 라벨과 발 heel/toe 라벨을 확보해 endpoint/접지 오차를
   검증한다. 현 시점에는 Hough/edge 기반 배트선 후보가 실제 endpoint라는 보장이 없다.
4. 고정된 독립 test에서 단순 시간 비율 baseline을 포함한 성능과 coverage를 비교한 뒤,
   frozen RGB/video feature 또는 더 큰 temporal model의 필요성을 판단한다.

실행 명령, 데이터 준비, 모델 학습·재사용, M4 및 외부 GPU handoff는
[실행·재현 안내](accuracy_engine_runbook.ko.md)에 있다. 후보 기술과 세 가지 아키텍처의
선택 근거는 [기술 조사](accuracy_engine_research.md)에 있다.
