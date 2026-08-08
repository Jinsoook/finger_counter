# Finger Counter — 웹캠 실시간 손가락 숫자 인식

노트북 웹캠 영상에서 손을 인식하고, 펴진 손가락 개수(0~5, 양손이면 최대 10)를
실시간으로 판정해 화면에 표시하는 데스크톱 프로그램입니다.

- 손 검출·21개 랜드마크: [MediaPipe HandLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- 카메라 입출력·오버레이 렌더링: OpenCV
- GPU 없이 CPU만으로 동작 (실측 약 25~29 FPS)

## 1. 요구 사항

- OS: Windows 11
- **Python 3.12** (MediaPipe 휠 호환 문제로 3.13/3.14는 사용하지 않습니다)
- 웹캠 (노트북 내장 카메라 또는 USB 웹캠)

## 2. 설치

### 2-1. Python 3.12 준비

시스템에 Python 3.12가 없다면 설치합니다.

```powershell
winget install --id Python.Python.3.12 -e
```

### 2-2. 가상환경(venv) 생성

프로젝트 폴더(`finger_counter/`)에서 실행합니다.

```powershell
cd finger_counter
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

> PowerShell 실행 정책 때문에 `Activate.ps1`이 막히면, 활성화 없이
> `.\venv\Scripts\python.exe` 를 직접 사용해도 됩니다.

### 2-3. 패키지 설치

```powershell
pip install -r requirements.txt
```

`requirements.txt`는 이 프로젝트에서 실제로 설치·동작까지 검증한 정확한 버전으로
고정되어 있습니다(`mediapipe==1.0.0`, `opencv-contrib-python==5.0.0.93` 등).

> **왜 `opencv-python`이 아니라 `opencv-contrib-python`만 있나요?**
> `mediapipe`가 `opencv-contrib-python`을 직접 요구합니다. 여기에 `opencv-python`을
> 추가로 설치하면 둘 다 `cv2` 네임스페이스에 파일을 깔아 충돌(한쪽을 제거하면
> 다른 쪽도 깨짐)이 발생하는 것을 확인했습니다. `opencv-contrib-python` 하나만으로
> `cv2.VideoCapture`, `imshow`, `putText` 등 필요한 기능이 전부 제공되므로
> 이것만 설치합니다.

### 2-4. 손 검출 모델 파일

`models/hand_landmarker.task` 파일이 필요합니다. 이미 저장소에 포함되어 있다면
그대로 사용하면 되고, 없다면 아래에서 받아 같은 경로에 저장하세요.

```powershell
curl -L -o models\hand_landmarker.task ^
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

모델이 없으면 `hand_tracker.py`가 실행 시 이 URL을 한국어 에러 메시지로 안내합니다.

## 3. 실행

```powershell
.\venv\Scripts\python.exe main.py
```

- 카메라 앞에 손을 비추면 21개 랜드마크와 연결선, 손별 개수, 좌측 상단 합계가 표시됩니다.
- `d` : 디버그 표시(펴진 손가락 이름 리스트) on/off
- `q` : 종료

## 4. 화면 구성

| 위치 | 내용 |
|---|---|
| 좌측 상단 큰 숫자 | 검출된 모든 손의 합계(손 1개면 그 손의 개수, 2개면 둘의 합) |
| 큰 숫자 아래 | 양손이 동시에 검출됐을 때만 "왼손 X + 오른손 Y" 세부 내역 |
| 그 아래 | 현재 FPS |
| `d` 키로 토글 | 손별로 펴진 손가락 이름 리스트 (디버그용) |
| 손목 옆 | 해당 손의 개수 (작은 숫자) |
| 손 위 | 21개 랜드마크 점 + 연결선 |

## 5. 판정 로직 개요

1. **좌우 반전**: OpenCV로 프레임을 거울처럼 좌우 반전한 뒤 MediaPipe에 넘깁니다.
   (MediaPipe의 handedness 판정은 이렇게 미러링된 입력을 전제로 하므로, 화면에
   보이는 손과 "왼손/오른손" 라벨이 실제 사용자 기준과 일치합니다.)
2. **회전 정규화**: 손목(landmark 0) → 중지 MCP(landmark 9) 벡터가 항상 이미지의
   '위쪽'을 향하도록 21개 랜드마크 전체를 회전시킵니다. 손이 기울어져도 아래
   판정 기준이 흔들리지 않게 하기 위함입니다.
3. **검지·중지·약지·새끼**: 정규화된 좌표에서 TIP이 PIP보다 위(y가 작음)면 폄.
4. **엄지**: y 비교가 불가능하므로 TIP과 IP의 x좌표를 비교하되, handedness(Left/Right)에
   따라 비교 부호를 반대로 적용합니다 (`config.THUMB_EXTENSION_SIGN`).
5. **다수결 안정화**: 손(handedness)별로 최근 5프레임의 판정 개수 중 가장 많이 나온
   값을 최종 개수로 채택해 프레임 단위 노이즈를 줄입니다 (`counter.CountStabilizer`).

## 6. 파일 구조

```
finger_counter/
├── main.py           # 진입점, 메인 루프 (카메라 열기 → 검출 → 판정 → 표시)
├── hand_tracker.py   # MediaPipe HandLandmarker 래퍼 (초기화, 프레임별 검출)
├── counter.py        # 랜드마크 → 손가락 개수 판정 + 다수결 안정화(CountStabilizer)
├── visualizer.py      # 오버레이 렌더링 (랜드마크, 숫자, FPS, 디버그 리스트)
├── config.py          # 임계값, 카메라 인덱스, 랜드마크 인덱스, 폰트/색상 등 상수
├── models/
│   └── hand_landmarker.task  # MediaPipe 손 검출 모델 (약 7.4MB)
├── requirements.txt
└── README.md
```

## 7. 알려진 환경 이슈 (Windows + 한글 사용자 경로)

이 프로젝트를 개발/검증하면서 실제로 재현된 문제들입니다. 코드에는 이미 대응이
되어 있지만, 비슷한 환경에서 다른 기능을 추가할 때 참고하세요.

- **MediaPipe 모델 로드 시 한글 경로 실패**: 사용자 폴더 경로에 한글(예:
  `C:\Users\옥진수\...`)이 포함되면, MediaPipe 네이티브 파일 로더가
  `model_asset_path`로 모델을 열지 못하고 `Unable to open file, errno=-1`
  오류를 냅니다. → `hand_tracker.py`에서 Python으로 파일을 직접 바이트로 읽어
  `model_asset_buffer`로 넘기는 방식으로 우회했습니다.
- **`cv2.imwrite`/`cv2.imread`도 한글 경로에서 실패**: 텍스트를 화면에 **그리는**
  것(`cv2.putText`)은 한글이 잘 나오지만, 파일 **경로**에 한글이 들어가면 조용히
  실패(예외 없이 저장 안 됨)할 수 있습니다. 스크린샷 저장 등 파일 저장 기능을
  추가할 때는 저장 경로에 한글이 섞이지 않게 하거나, `open()`으로 바이트를 직접
  읽고/쓰는 방식을 쓰세요.
- **mediapipe==1.0.0부터 예전 `mediapipe.solutions.hands` API가 제거됨**: 이
  프로젝트는 신규 Tasks API(`mediapipe.tasks.python.vision.HandLandmarker`)를
  사용합니다. 예전 튜토리얼 코드는 그대로 동작하지 않습니다.

## 8. 문제 해결

| 증상 | 확인할 것 |
|---|---|
| "카메라를 열 수 없습니다" | 다른 프로그램(Zoom, Teams 등)이 카메라를 쓰고 있는지, Windows 설정 > 개인정보 > 카메라 권한이 앱에 허용되어 있는지 확인 |
| "손 검출 모델 파일을 찾을 수 없습니다" | `models/hand_landmarker.task`가 있는지 확인, 없으면 2-4 단계로 다시 받기 |
| 엄지만 반대로 인식됨 | `config.py`의 `THUMB_EXTENSION_SIGN`에서 해당 손(Left/Right) 부호를 반대로 바꾸기 |
| FPS가 너무 낮음 | `config.py`의 `FRAME_WIDTH`/`FRAME_HEIGHT`를 낮추거나, `MAX_NUM_HANDS`를 1로 줄이기 |
