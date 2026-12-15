# Accuracy v1: Penn 개발 실험 기록

이 디렉터리는 **2026-12-15에 실제 실행한 개발 실험**의 설정과 파생 수치만 보관한다.
원본 영상·JPEG·MAT 정답·관절 캐시·학습 가중치는 포함하지 않는다.
독립 test set 또는 새로운 선수에 대한 일반화 검증 결과가 아니다.

해석과 결론은 [평가 결과](../../docs/accuracy_engine_results.md), 실행 명령은
[재현 안내](../../docs/accuracy_engine_runbook.ko.md)에 있다.

## 실험 계약

- 기준 커밋: `ea5d91af8ef6ef77478cddee76c8ec1a0f735f20`.
- 공식 archive에서 야구 영상 173개, 원본 프레임 7,561개를 준비했다.
- 공개 phase 라벨과 길이가 일치하는 170개: train 113개, 개발 val 57개.
- 학습 입력은 실제 RTMPose 영상 추론 결과다. MAT 관절은 위치 평가에만 사용한다.
- 원본 JPEG와 재포장 AVI의 모든 압축 JPEG 패킷을 대조했다. 컨테이너 해시 차이는
  FFmpeg 버전 차이로 남기고 canonical/local 해시를 별도로 보존했다.
- 촬영 FPS는 미확인이다. 이벤트 오차의 단위는 원본 프레임이며, AVI 재생 FPS를
  실제 촬영 FPS로 사용하지 않는다.
- 검출 실패와 누락 영상은 전체 평가 분모에서 제거하지 않는다. MAE는 반환된
  예측의 조건부 오차이며, 전체 관측 가능 라벨 기준 허용 오차 정확도를 함께 읽는다.
- `contact_boundary`는 공개된 세 단계 중 세 번째 단계 시작의 근사 경계다.
  실제 배트–공 접촉 정확도나 앞발 최초 착지 정확도를 검증한 수치가 아니다.

## 파일

| 파일 | 의미 |
| --- | --- |
| `protocol.json` | 첫 실제 temporal fit 전에 고정한 설정과 v3 feature 설계 수정 사유 |
| `data_preparation.json` | archive/MAT/JPEG 패킷 검증 및 재포장 기록 |
| `environment.json` | 실제 추론·학습 환경의 주요 패키지와 검증 한계 |
| `verification.json` | 자동화 테스트·빌드·lint 결과와 실제 실행하지 못한 검증 |
| `baseline_provenance.json` | 핵심 코드 동일성, 원래 커밋 테스트, 별도 baseline 영상 실행과 계측 경로의 일치 |
| `extraction_summary.json` | 완료된 170개·7,440프레임의 검증, 두 추출 구간의 원래 fingerprint와 시간·메모리 |
| `pixel_mirror_summary.json` | 실제 픽셀 반사 3쌍의 수치 실험; anatomical GT 정확도와 구분 |
| `mirrored_clip_summary.json` | 영상 `0170` 전체 49프레임의 실제 반전 추론과 원본 좌표·이벤트 비교 |
| `temporal_report.json` | 학습·저장·재로드 후 두 경계 및 coarse segmentation 평가, 단순 시간 비율 baseline |
| `engine_comparison.json` | 같은 개발 cohort의 기존 엔진과 신규 학습 경계 비교 및 독립 이벤트 반환 현황 |
| `pose_accuracy.json` | 공개 관절 이름 기준 위치 오차와 고정 좌우 permutation/pixel-origin 민감도 |
| `event_predictions.csv` | 세 방법의 전체 경계 예측 285행; 미검출 상태 포함 |
| `pose_per_clip.csv` | 57개 영상 × 두 pixel origin × 세 관절 경로의 342행 |
| `boundary_accuracy.svg` | 전체 57개를 분모로 한 허용 오차별 정확도 곡선 |
| `independent_audit.json` | 저장 모델 재실행·서비스 일치·train 전용 정규화·원본 해시의 별도 읽기 전용 감사 |
| `review_service_summary.json` | PR 리뷰 반영 후 동일 모델·57개 서비스 재생의 coverage/오차, 중간 실패와 최종 보류 정책 |
| `review_service_scope_audit.json` | 리뷰 반영 서비스의 영상별 선택 범위와 입력·코드 해시 검증 |
| `review_full_clip_head_parity.json` | 수정 후에도 원래 전체 클립 모델 114개 이벤트가 동일함을 확인 |
| `review_validation.json` | 리뷰 반영 후 최종 테스트·CLI 실행과 미실행 항목 |

공개 JSON은 반복되는 프레임별 score curve 등을 덜어낸 수치 요약이다. 각 파일의
`artifact_projection`에 원래 전체 리포트의 SHA-256과 생략 항목을 명시했다.
집계, 실패 수, 분모와 전체 이벤트 예측은 보존한다. 원래 전체 JSON은 별도로 제공하는
실험 모델·결과 묶음에 포함하며, 실행 스크립트로도 다시 생성할 수 있다.

## 재현 시 주의할 구분

긴 영상 추론 작업이 진행되는 동안 캐시 검증과 단일 영상 CLI의 오류 처리도 보강했다.
실행 중인 프로세스는 시작할 때 로드한 코드를 계속 사용했다. 추출 당시의 코드 해시와
모델 해시는 그대로 남긴다. 최종 소스의 해시로 소급해 덮어쓰지 않는다.

첫 추론 구간에서 121개 캐시가 완성된 뒤 ONNX Runtime의 기본 텔레메트리 전송이
자동 승인 검토에 의해 차단되었다. `ORT_DISABLE_TELEMETRY=1`을 프로세스 시작 시
지정하는 공식 opt-out으로 남은 49개를 재개했다. 서로 다른 추출 구간의 fingerprint와
실행 조건을 보존한다. 이 변경은 모델 가중치·provider·추론 임계값을 바꾸지 않는다.

비교에 사용한 기존 엔진의 핵심 포즈·추적·배트·분류 파일은 기준 커밋과 동일하며,
주요 orchestration 함수도 AST로 동일성을 확인했다. 계측에 필요한 raw pose 보존과
출력 수집을 추가했다. 기준 커밋 자체를 별도 checkout에서 실행한 영상 `0168`의
예측과 진단은 계측 경로의 결과와 완전히 일치했다. 이는 전체 170개를 두 checkout에서
각각 재실행했다는 뜻은 아니다. 좌우 픽셀 반전 후 관절 이름을 복원하는 수정은 이번
반사하지 않은 Penn cohort에서는 실행되지 않는다.

`protocol.json`의 “첫 fit 미실행” 필드는 설계 수정이 기록된 시점의 사실이다.
이후 실제 실행 결과와 학습 여부는 `temporal_report.json`에 기록한다.

공개 관절 이름 기준 오차와 전체 좌우 이름 교환 민감도의 차이를 알고리즘 개선량으로
계산하지 않는다. 후자는 데이터/모델 의미 대응을 확인하기 위한 별도 진단이다.
프레임마다 정답에 맞는 관절 이름을 고르지 않는다. 정답이 없는 발 착지, 배트 endpoint,
물리적 contact, absent-event 오검출, 실제 3D 지표는 측정 불가로 남긴다.

`review_*`는 이후 PR 리뷰 반영의 별도 기록이다. 최초 전체 클립 실험 JSON/CSV를
덮어쓰지 않는다. 새 서비스는 기존 분류기가 분리한 구간에서 learned head를 보류하므로
원래 전체 클립의 57/57 반환과 현재 서비스의 54/57 반환을 혼용하지 않는다.
