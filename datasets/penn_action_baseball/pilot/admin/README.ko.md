# 관리자용 앞발 착지 예측 비교

`predictions_baseline.jsonl`과 `predictions_revised.jsonl`은 파일럿 10개에 대한 모델 출력이다. 독립 판독이 끝날 때까지 이 디렉터리는 관리자만 열람한다.

- 기준 검출기는 `d1fbbfe79d9b3fcab6cd658aa7d502c7a8a3dde5`의 `WeightTransferAnalyzer._detect_foot_plant`다. 수정 검출기는 t4f의 작업 트리에 있는 같은 메서드로, 발목이 내려간 뒤 유효한 두 프레임 간격 연속으로 안정될 때 착지를 반환한다. 실행한 두 파일의 SHA-256은 각 행의 `version.detector_sha256`에 있다.
- AVI 원본 474프레임을 순서대로 디코딩했다. 거울 반전이나 프레임 재샘플링 없이 MySwing의 RTMPose balanced CPU 추론과 포즈 추적을 사용했고, 보간 표식을 보존했다. 타석 방향은 원영상에서 타자의 자세와 스윙 방향을 확인해 정했다. 공개 관절·단계 주석과 합성 정답은 입력에 사용하지 않았다.
- 기준 커밋의 분류기로 영상 추론 포즈에서 공통 stride 구간을 구했다. AVI의 재생용 30 FPS는 분류기 내부에만 사용했다. 결과의 `fps`는 촬영 속도 미확인으로 전 행 `null`이다. 두 검출기에 같은 포즈와 같은 양끝 포함 구간을 전달했고 `pose_sha256`, `media_sha256`, `stride_window`로 행별 입력을 대조할 수 있다.
- 공통 구간을 확보한 3개에서 기준판은 3개, 수정판은 2개에 프레임을 반환했다. 구간이 없는 7개는 두 파일에서 `reason`이 `no_shared_stride_window`다. 정확도는 독립 판독과 조정이 끝나면 계산한다.

사람이 조정한 JSONL을 받은 뒤 저장소 루트에서 비교한다. `adjudicated.jsonl`은 조정본의 실제 경로로 바꾼다.

```sh
.venv/bin/python -m scripts.foot_plant_labels --evaluate adjudicated.jsonl \
  datasets/penn_action_baseball/pilot/admin/predictions_baseline.jsonl \
  datasets/penn_action_baseball/pilot/admin/predictions_revised.jsonl
```
