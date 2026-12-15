# Penn Action 야구 타격 데이터셋

Penn Action의 동작명이 `baseball_swing`인 시퀀스에 원본 관절 라벨을 연결하고, 같은 시퀀스 ID의 공개 타격 단계 라벨을 대조했다. 매니페스트 한 줄이 한 시퀀스다. 자료는 로컬 연구용으로 구성했다. 공식 안내에는 인용 요청이 있으며, 검토한 안내에서 영상 재배포 허락은 확인하지 못했다. 영상과 원본 MAT는 로컬에 보관한다.

## 수록 범위

총 173개 클립, 7,561프레임이다. 170개(7,440프레임)는 단계 라벨과 일치하며, 배포본 기준 train 113개와 val 57개다. 나머지 3개에는 관절 라벨이 있다. 145개 클립은 모든 프레임에서 두 발목 모두 가시로 표시돼 있다.

예를 들어 `0168`은 38프레임이며, 프레임 25와 31에서 단계가 바뀐다. [영상](media/0168.avi) · [관절 라벨](source_labels/0168.mat)

## 파일과 시간축

- `media/<id>.avi`는 순서대로 정렬한 원본 JPEG를 재인코딩 없이 담은 MJPEG 영상이다. AVI의 프레임 0이 원본 `000001.jpg`와 MAT 배열의 첫 행에 대응한다.
- `source_labels/<id>.mat`는 원본 그대로 보관한다. `x`, `y`, `visibility`는 프레임 × 13관절이다. Python 열 11이 왼쪽 발목, 열 12가 오른쪽 발목이다. 측면과 타자의 좌·우타는 별도 개념이다.
- `manifest.jsonl`은 상대경로, 영상·라벨 SHA-256, 프레임 수, 원본 시점 분류와 양 발목이 함께 보이는 프레임 수를 제공한다. `source_split_code`는 MAT 원본 값, `phase_split`은 단계 라벨 배포본의 분할이다. 선수 독립 분할 여부는 미확인이다.
- `phase_status=matched`인 항목은 영상 ID와 전체 프레임 수가 일치한다. `phase_1_start`, `phase_2_start`는 각각 두 번째와 세 번째 단계에 처음 들어간 **0부터 시작하는 프레임**이다. 단계 배열은 경계 전까지 0, 두 경계 사이에서 1, 이후 2로 정확히 복원된다. 연구의 백스윙 끝과 공 접촉 경계에 대응하며, 접촉을 직접 계측한 시각과는 차이가 있을 수 있다. 길이가 다르면 경계를 비워 둔다.
- AVI는 프레임 탐색용으로 30 FPS를 지정했다. 원래 촬영 속도는 미확인으로 저장했다. 비교 단위는 프레임이며, 착지 판독 CLI의 실측 FPS 입력으로 30을 사용하면 안 된다. 원본의 관절 가시성과 단계 라벨만으로 앞발 접지를 확정할 수 없다.

## 재생성과 확인

저장소 루트에서 공식 영상 아카이브와 추가 라벨 ZIP을 내려받은 뒤 실행한다. FFmpeg와 프로젝트 Python 환경이 필요하다.

```sh
.venv/bin/python scripts/build_penn_swing_dataset.py /path/to/Penn_Action.tar.gz /path/to/penn_action_labels.zip datasets/penn_action_baseball
```

생성기는 JPEG 번호의 연속성, 관절 배열의 길이와 열 수, 실제 디코딩 프레임 수를 검사한다. 추가 라벨은 단계 순서와 영상 길이를 검사한 뒤 연결한다.

## 자료 출처

- Zhang, Zhu, Derpanis. *From Actemes to Action*, ICCV 2013. 영상 프레임과 관절 주석. [공식 데이터 설명](https://dreamdragon.github.io/PennAction/) · [영상 아카이브](https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz)
- Haresh 외. *Learning by Aligning Videos in Time*, CVPR 2021. 배포자가 작성한 프레임별 단계 주석. [라벨 ZIP과 인용 안내](https://drive.google.com/drive/folders/1rEnTfMopORljtEv6EGcNUKNEGTGj7_RZ)
- Dwibedi 외. *Temporal Cycle-Consistency Learning*, CVPR 2019. 야구 타격의 두 경계 정의는 표 2를 따른다. [논문](https://openaccess.thecvf.com/content_CVPR_2019/papers/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.pdf)

다운로드한 영상 아카이브의 SHA-256은 `e3e41bd99deb7b3beb9785f78b209de272bb0fa60ff4432ffa88118907a797de`, 단계 라벨 ZIP은 `4fce4c6eb1bde2e83015eea3a5a09c51870a960f313581831a3f2a0e314d8b09`이다.
