# Penn Action 앞발 착지 독립 판독 안내

`clips.jsonl` 순서로 영상 10개를 판독한다. 영상은 `media/`에 있으며, 각 영상에서 지정된 `swing_id`에 대해 한 줄만 작성한다.

## 작업 파일 준비

`annotation_template.jsonl`을 복사해 `annotation_<판독자ID>.jsonl`로 저장한다. 지정받은 가명 ID를 각 줄의 `annotator_id`에 JSON 문자열로 넣는다. `clip_id`와 `swing_id`의 선행 0과 문자열 표기를 보존한다. 원본 촬영 FPS가 확인되지 않아 `fps`는 모든 줄에 JSON `null`을 유지한다.

## 프레임 확인

영상 전체를 먼저 재생해 타자의 준비 자세와 앞발을 확인한다. 앞발은 타격 자세에서 투수 쪽 발이다. 우타의 왼발과 좌타의 오른발은 선수 자신의 해부학적 좌우를 기준으로 한다.

프레임별로 번호가 표시되는 도구를 쓰거나, FFmpeg가 설치된 환경에서 이 안내 파일이 있는 디렉터리를 열어 아래처럼 추출한다. `clip_id`를 현재 판독 중인 ID로 바꾼다. 출력 경로의 PNG를 파일명 순서대로 보면 `000000.png`가 원본의 첫 프레임이고 `000001.png`가 두 번째다. `clips.jsonl`의 `frame_count`에서 1을 뺀 값이 마지막 프레임 번호다.

```sh
clip_id=0170
frame_dir=$(mktemp -d "${TMPDIR:-/tmp}/myswing-penn-frames.XXXXXXXX")
ffmpeg -hide_banner -loglevel error -i "media/${clip_id}.avi" -map 0:v:0 \
  -fps_mode passthrough -start_number 0 "${frame_dir}/%06d.png"
printf '%s\n' "$frame_dir"
```

## 상태와 프레임 기입

앞발이 스윙에 들어가며 이동한 뒤 지면에 닿고, 이후 접촉을 유지하는지 후보 앞뒤 프레임으로 확인한다. 유지가 확인되면 접촉이 처음 시작된 프레임에 표시한다. 발끝이 먼저 닿은 채 뒤꿈치가 내려오는 경우 발끝이 닿은 프레임을 쓴다. 잠깐 닿았다가 발을 다시 들어 옮기면 이후 지지로 이어지는 접촉을 본다. 스윙 직후 균형을 잡는 별도 발걸음은 제외한다.

| `status` | 기준 | `frame` |
| --- | --- | --- |
| `observed` | 앞발 이동 후 첫 접촉과 접촉 유지를 확인했다. | 첫 프레임 번호를 JSON 정수로 기입 |
| `unclear` | 가림, 흐림, 화면 이탈 또는 구간 누락으로 착지 여부나 첫 접촉 프레임을 결정할 수 없다. | JSON `null` |
| `absent` | 필요한 구간 전체에서 앞발을 확인했고, 제자리 체중 이동이나 회전 등 노스트라이드로 해당 착지가 없었다. | JSON `null` |

## 독립 제출

판독 중에는 제공된 원영상만 보고 다른 판독자와 사례를 상의하지 않는다. `status`가 비어 있는 줄 없이 10줄을 완성하고, `observed`의 정수 프레임이 영상 범위 안에 있는지 확인한다. 완성한 JSONL은 조정 담당자에게 개별 제출한다.
