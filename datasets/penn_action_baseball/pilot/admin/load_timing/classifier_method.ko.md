# Load 타이밍 분류기 재현

`protocol.json`에 고정된 별칭 7개를 사용했다. S1 (`0196`)은 파일럿에서 발견한 사례이고 S2–S7은 기존 측면 홀드아웃이다. 파일럿과 홀드아웃의 기존 타석 방향, 원본 AVI 가로세로비, 앱 RTMPose balanced CPU/ONNX Runtime 포즈를 그대로 사용했다. 7개 AVI SHA-256과 포즈 SHA-256을 기존 모델 실험 기록과 대조했다. 포즈 해시는 키를 정렬하고 구분자를 `,`, `:`로 고정한 JSON의 UTF-8 바이트로 계산했다.

- S1은 AVI를 크롭·미러링 없이 추론한 파일럿 캐시를 재사용했다. 나머지는 앱 정규화 후 좌타로 기록된 S4·S5·S6만 좌우 반전한 홀드아웃 캐시를 재사용했다. 미러링 후에도 원래 타석 방향 인자와 해부학적 관절 이름을 유지했다.
- 분류기에는 기존 파일럿·홀드아웃 실제 영상비 대조와 같이 **원본 AVI 폭·높이**를 전달했다. S3 (`0191`)은 입력 영상이 480×360이고 포즈 좌표는 레터박스 제거 후의 480×271 좌표계에 있다. 이 사례도 기존 대조 조건인 480/360을 적용했다. 프레임은 원본 AVI의 0부터 시작하는 인덱스다. 30 FPS는 AVI 재생값이며 원래 촬영 FPS는 미확인이다.
- `_compute_hand_backward_signal`은 파워 손목, `_compute_hip_backward_signal`은 뒷골반을 사용한다. 우타는 오른쪽 관절, 좌타는 왼쪽 관절이다. 두 끝점의 신뢰도가 0.5 이상일 때 정규화된 `|Δx| × (AVI 폭 / AVI 높이) / 프레임 간격`을 계산한다. `_find_stance_to_load`는 손목 0.010 또는 골반 0.008을 **엄격히 초과**하는 첫 구간의 끝 프레임을 반환한다. 절댓값이므로 이 신호는 뒤쪽 이동 방향이나 동작의 지속성을 판정하지 않는다.
- 7개 모두 전체 `classify_phases`의 `stance → load` 전환과 헬퍼 반환이 일치했다. 첫 임계 초과는 모두 손목이었으며, 해당 구간의 손목과 골반 끝점에는 보간 표식이 없었다. S1은 파일럿의 기존 17프레임과 일치했다. 이 기록은 분류기의 반환값을 다루며 영상 판독을 포함하지 않는다.

## 캐시 재실행

저장소 루트에서 아래 명령을 실행하면 기존 캐시로 프레임과 두 신호를 재현한다. 임시 디렉터리가 정리된 환경에서는 같은 해시의 캐시가 필요하다. 홀드아웃 생성 절차는 [preload_holdout.json](../preload_holdout.json)의 `reproduction`에 있다.

```sh
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
from app.pipeline.swing_classifier import SwingPhaseClassifier
from app.tasks import pipeline

root = Path("datasets/penn_action_baseball")
admin = root / "pilot/admin"
read = lambda p: json.loads(Path(p).read_bytes())
aliases = read(admin / "load_timing/protocol.json")["aliases"]
saved = read(admin / "load_timing/classifier.json")
pilot = read("/tmp/myswing-stride-diag.AkbdNnZv/0196.json")
holdout = read("/tmp/myswing-preload-holdout.SrIKTm/poses.json")
poses_by_id = {r["clip_id"]: r["pose_sequence"] for r in holdout["clips"]}
poses_by_id["0196"] = pilot["pose"]["pose_sequence"]

for alias, clip_id in aliases.items():
    row = saved[alias]
    data = poses_by_id[clip_id]
    packed = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(packed.encode()).hexdigest() == row["pose_sha256"]
    with (root / row["media"]).open("rb") as avi:
        assert hashlib.file_digest(avi, "sha256").hexdigest() == row["media_sha256"]
    size = row["classifier_frame_size"]
    c = SwingPhaseClassifier(batting_direction=row["batting_direction"],
                             video_width=size["width"], video_height=size["height"])
    poses = pipeline._deserialize_pose_sequence(data)
    hip = c._compute_hip_backward_signal(poses)
    wrist = c._compute_hand_backward_signal(poses)
    load = c._find_stance_to_load(poses, hip, wrist)
    assert load == row["load_frame"]
    if load is not None:
        i = next(i for i, p in enumerate(poses[1:]) if p.frame_index == load)
        assert wrist[i] == row["signals"]["wrist"]["value"]
        assert hip[i] == row["signals"]["hip"]["value"]
    print(alias, clip_id, load, row["trigger_sources"])
PY
```
