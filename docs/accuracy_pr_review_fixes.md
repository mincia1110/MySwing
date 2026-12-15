# PR #2 리뷰 반영 및 재검증

대상: [리뷰 코멘트](https://github.com/mincia1110/MySwing/pull/2#issuecomment-7721975859).
수정 기준 커밋은 `506c5ce29034f296a3a9692f00f6d1c2edff1481`이다.
모델 재학습, 가중치·추론 임계값 변경, 기존 실험 리포트 덮어쓰기는 하지 않았다.
기본 엔진은 계속 `off`, 기존 phase/생체역학 anchor도 유지한다.
`d5ff39e` 후속 리뷰의 과거 리포트 scope 보완과 최신 검증은 6절에 기록했다.

## 1. 요청별 구현

| 리뷰 항목 | 변경 | 주요 회귀 검증 |
| --- | --- | --- |
| High 1: 기존 리포트와 shadow가 다른 스윙을 선택 | 같은 `swing_window`로 raw/tracked pose와 배트를 제한. 원래 frame index와 전체 source map 유지. 빈 관절은 선택 구간 안에서만 보완 | 뒤쪽 스윙이 더 큰 두 스윙 입력, 비연속 source 번호·확인된 timestamp, 빈 pose의 bat-only 분석, 잘못된 isolation 범위 |
| Medium 1: 학습·서비스 캐시 검증 불일치 | `accuracy_input.py`의 공통 검증기로 raw 관절·캔버스·원본 길이·source map·mirror 이력 확정 | 학습/재생에서 같은 모순 거절, raw와 별도 tracked 데이터 공존, 명시적 oracle 격리, 기존 170개 캐시 검증 |
| Medium 2: soft timeout 삼킴 | 두 선택 기능 예외 처리기에서 `SoftTimeLimitExceeded` 재전파 | 독립 엔진·model load·predict 타임아웃 및 실제 task의 failed 상태·저장 미호출 |
| Medium 3: 비유한 모델 metadata | NPZ metadata 구조와 중첩 NaN/Inf/숫자 overflow 검증. 선택 결과와 전체 결과를 strict JSON으로 사전 검사 | parameter checksum이 그대로인 악성 metadata, `1e999`, 잘못된 object 구조, 직렬화 실패 시 기존 리포트 보존 |
| Medium 4: 내부 provenance/예외 노출 | 타입이 있는 공개 응답 allowlist. 이벤트·단위·지원 구간·선택 범위·모델 버전/해시·고정 오류 코드만 노출 | 전체 cohort/path/예외 제거, 기존에 DB에 저장된 연구 결과도 API에서 다시 제한, frontend에 내부 문자열 미노출 |
| Low 1: normalized 배트 길이 | head 없는 정규화 길이에 캔버스 높이 적용. wrist-only 미확인 방향은 중심만 표시 | 비정사각 캔버스, 알려진 방향·head, pixel 길이 보존 |
| Low 2: 디버거의 다른 영상 허용 | `media_sha256`을 디코딩 전에 비교. 해시 없는 구형 bundle은 미검증 배너 | 크기·길이가 같은 서로 다른 실제 MJPEG 영상, decode 미호출, 기존 출력 보존 |
| Low 3: 심볼릭 링크 경로 실패 | evaluator의 script와 repo 경로 모두 resolve 후 상대 경로 계산 | 절대·상대·symlink 실행 경로 |

추가로 RTMPose/MediaPipe 설정의 좌타 orchestration 회귀에서 source-side 관절 이름,
실제 handedness와 스윙 범위 전달을 검증했다. 이는 mock backend로 경로를 검증한 것이며
MediaPipe 실모델 정확도 실험을 수행한 결과는 아니다.

## 2. 스윙 구간 일치와 완전한 스윙은 다른 조건이다

초기 수정에서는 기존 리포트와 같은 구간을 선택한 뒤, 그 안에 후보가 하나 있으면
학습기를 실행했다. 실제 개발 영상 재생에서 이 조건의 한계가 드러났다. `0259`의
기존 분류기는 원본 프레임 0–11을 선택했지만 공개 후반 경계 라벨은 39였다. 잘린
동작에 세 단계를 강제하면 frame 7을 반환해 −32프레임 오차가 발생했다.

따라서 **기존 분류기가 잘라낸 모든 구간에서는 학습된 세 단계 경계를 보류**한다.
해당 구간의 독립 동작·배트 분석은 계속한다. `isolated_single_candidate`는 후보 수에
관한 정보이며, 학습 모델이 요구하는 준비·스윙·후속 동작 전체가 있다는 증거가 아니다.
공개 오류 코드는 `complete_swing_scope_unconfirmed`다. 원래 전체 영상에 대한
`--single-swing-confirmed` 선언도 잘린 구간을 승인하지 않는다.

이는 특정 영상에 맞춘 임계값 수정이 아니라 모델의 입력 계약을 지키는 보류 규칙이다.
다만 규칙을 개발 검증 영상에서의 통합 실패를 본 뒤 보강했으므로, 아래 결과를 새로운
독립 test로 부르지 않는다. 전체 클립의 heuristic 후보 하나도 실제 스윙 수나 모든
물리적 단계를 독립적으로 확인한 정답은 아니다.

## 3. 같은 저장 모델로 57개를 다시 비교한 결과

입력 manifest·170개 pose cache·저장 NPZ를 그대로 사용했다. 검증 영상 57개 중 54개는
전체 클립 분석을 유지하고, 세 개(`0221`, `0229`, `0259`)는 기존 선택 구간 안에서
독립 분석을 하면서 학습 경계를 보류한다. 반환한 54개의 후반 경계는 이전과 모두 같다.

| 공개 후반 경계 지표 | 최초 전체 클립 실험 | 리뷰 반영 서비스 |
| --- | ---: | ---: |
| 반환 / 전체 라벨 | 57/57 | 54/57 |
| Coverage | 100.0% | 94.7% |
| 보류 | 0/57 | 3/57 |
| 반환한 예측의 MAE | 0.74 frame | 0.56 frame |
| 전체 57개 기준 ±1 정확도 | 51/57 = 89.5% | 50/57 = 87.7% |
| 전체 57개 기준 ±3 정확도 | 54/57 = 94.7% | 53/57 = 93.0% |
| 전체 57개 기준 ±5 정확도 | 56/57 = 98.2% | 54/57 = 94.7% |

**조건부 MAE가 낮아진 것은 세 개의 보류 때문이며 예측 모델 정확도가 높아졌다는
뜻이 아니다.** 모든 허용 오차 지표의 분모에는 보류한 세 개도 포함했다.
스윙 구간이 섞이거나 불완전한 구간에서 경계를 강제로 생성하는 실패를 막는 변경이다.

NPZ를 엄격한 새 loader로 불러와 전체 클립에 직접 적용한 별도 점검에서는 57개 ×
두 이벤트, **114개 전체 event dictionary가 기존 실험과 정확히 같았다.** 기존 전체
클립의 0.74프레임 실험은 그대로 재현되지만 현재 scoped service의 수치로 혼용하지 않는다.
이벤트 이름의 `contact_boundary`는 공개 단계 경계이며 물리적 배트–공 접촉이 아니다.

근거:

- [두 이벤트·중간 실패·최종 서비스 요약](../experiments/accuracy_v1/review_service_summary.json)
- [57개 스윙 범위와 입력·코드 해시 감사](../experiments/accuracy_v1/review_service_scope_audit.json)
- [전체 클립 모델 114개 결과 일치](../experiments/accuracy_v1/review_full_clip_head_parity.json)
- [리뷰 수정 후 테스트·실행 기록](../experiments/accuracy_v1/review_validation.json)

## 4. 공개 결과와 오프라인 연구 결과

새 엔진의 `accuracy_analysis` 저장 및 API 응답은 `myswing.accuracy.public.v1` 스키마로 제한한다. 내부
`model_metadata.provenance`, 학습 clip ID, 파일 경로, 원본/보정 관절 배열과 임의의
예외 문구는 공개 응답에 포함하지 않는다. 기존 DB에 전체 연구 결과가 있더라도 API
경계에서 같은 projection을 적용한다. 상세 데이터는 오프라인 디버거/평가에 남긴다.

새 frontend는 같은 선택 구간의 원본 프레임 범위와 학습 경계 보류 사유를 보여준다.
학습 상태가 unavailable이면 오래된 event 필드가 남아 있어도 합쳐서 표시하지 않는다.

## 5. 재현 방법 및 미실행 검증

첫 리뷰 반영 커밋 `3143be5`의 백엔드 전체 테스트 **1,540개**가 통과했다(경고 3개). 프론트엔드 **23개 파일의
134개 테스트**, lint와 production build도 통과했다. 변경 Python 파일 Ruff 및
patch 공백 검증을 통과했다. 디버거의 25개 테스트는 백엔드 전체 수에 포함된다.

실제 `0259` 캐시 재생에서는 원본/raw 48프레임을 유지하고 refined 결과만 원본 0–11의
12프레임에 배치했다. Raw 960점/refined 240점의 source 좌표 대응을 확인했다.
학습 경계가 보류되어 분석 CLI는 예상대로 exit 1이었으며 JSON/HTML은 생성됐다.
독립 renderer는 실제 원본 SHA-256을 검증하고 exit 0으로 verified HTML을 생성했다.

이전 [데이터·모델 준비 절차](accuracy_engine_runbook.ko.md)로 만든 동일 캐시와 NPZ를
사용해 새 파일로 비교한다. 이 명령은 학습하지 않는다.

```bash
export ORT_DISABLE_TELEMETRY=1
python -m scripts.compare_accuracy_engines \
  --manifest .accuracy-local/penn/manifest.jsonl \
  --pose-cache .accuracy-local/evidence/pose_cache.json \
  --model .accuracy-local/models/phase_head.npz \
  --output .accuracy-local/review_service_comparison.json

python -m pytest -q
npm --prefix frontend run test:run
npm --prefix frontend run lint
npm --prefix frontend run build
```

실제 브라우저 실행은 시도했지만 로컬 Chromium 경로에는 실행 래퍼만 있고 실제 바이너리가
없어 종료 코드 127로 실패했다. DOM/Vitest, HTML 생성, JavaScript 구문 검사 결과를
브라우저 시각 검증으로 표현하지 않는다. 실제 M4/외부 GPU, live DB/MinIO/Celery 배포는
이번 리뷰 작업의 실행 환경에서도 검증하지 못했다.

## 6. 후속 리뷰: scope가 없는 과거 저장 결과

후속 기준 커밋은 `d5ff39ea177ec83e470633b16120a0ff0e2f3410`이다. 과거 결과에
`analysis_scope`가 없고 기존 분류기의 `swing_window`도 null이면, 새 서비스는 학습
경계를 보류하지만 API는 과거 `completed` 결과를 계속 노출하는 P2 문제를 확인했다.

이제 과거 결과도 **단일 후보라는 적극적인 근거가 있을 때만** 학습 경계를 허용한다.
isolation/multiplicity 플래그가 명시적으로 false이고, 후보 수와 목록이 정확히 하나이며,
정수·비음수·순서가 일치하는 구간/peak, 후보 안의 선택 anchor, 후보를 포함하는 분석
window가 필요하다. 정보가 없거나 모순되면 학습 결과만
`single_swing_scope_unconfirmed`로 보류하고 독립 신체 이벤트는 유지한다.

허용 근거를 복구한 경우 최소한의 `full_clip_single_candidate` 공개 scope를 함께
반환한다. 외부 window 없이 다시 projection하거나 Pydantic이 null 기본값을 넣어
직렬화해도 같은 의미를 유지한다. 과거 분석 window에서 원본 좌표나 전체 영상 범위를
추정하지 않는다. 기존의 명시적 보류 또는 잘못된 non-null scope를 복구로 덮어쓰지 않는다.

실제 pose cache와 저장 모델을 그대로 사용해 원래 `506c5ce` 서비스 결과 형식을
생성하고, 수정 전후 projection 및 실제 API 함수(DB 조회만 mock)를 비교했다.

| 영상 | 과거 API | 수정 후 API | 현재 서비스 재분석 |
| --- | --- | --- | --- |
| `0198`: 기존 window 없음 | 학습 경계 19/28 반환 | 학습 경계 보류, 독립 이벤트 유지 | 같은 이유로 보류 |
| `0168`: 일관된 단일 후보 | 학습 경계 22/30 반환 | 같은 경계와 모델 식별자 유지 | 같은 경계 반환 |

기존 170개 캐시의 window에서 복구 판정과 서비스 판정을 별도로 비교했다. 양쪽 모두
허용 161개·보류 9개였고 불일치는 0개였다. 이 window들에 합성 과거 event payload를
붙인 직렬화/재투영 점검도 불일치 0개였다. 이는 scope 정책과 호환성 점검이며, 이벤트
정확도 측정이나 새 독립 데이터 평가가 아니다. 새 pose 추론·재학습은 수행하지 않았다.

검증 결과:

- 공개 응답 회귀 테스트 28개 추가, 해당 파일 총 **33 passed**. 수정 전 코드에서는
  새 테스트 5개가 실패하는 것을 확인한 뒤 `--maxfail=5`로 중지했다.
- 백엔드 전체 **1,572 passed**(경고 3개).
- 관련 `AccuracyEvents` 프론트엔드 **6 passed**, 변경 Python Ruff 통과.
- 원본 모델 SHA-256과 예측 수학은 그대로이며 실제 DB·브라우저 배포 검증은 수행하지 않았다.

수치·입력/모델/코드 해시는
[후속 scope 검증 기록](../experiments/accuracy_v1/review_legacy_scope_validation.json)에 보존했다.
데이터 없이 실행할 회귀 검증은 다음과 같다.

```bash
python -m pytest tests/unit/test_accuracy_public_response.py -q
```
