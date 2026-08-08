"""프로젝트 전역 설정값 모음.

매직 넘버를 코드 곳곳에 흩어놓지 않고 이 파일에서 관리한다.
단계가 진행되면서 필요한 상수가 계속 추가될 예정이다.
"""

# --- 카메라 설정 ---
CAMERA_INDEX: int = 0
"""OpenCV VideoCapture에 넘길 카메라 장치 인덱스. 노트북 내장 웹캠은 보통 0번이다."""

FRAME_WIDTH: int = 1280
"""캡처할 프레임의 가로 해상도(px)."""

FRAME_HEIGHT: int = 720
"""캡처할 프레임의 세로 해상도(px)."""

# --- 창(윈도우) 설정 ---
WINDOW_NAME: str = "Finger Counter"
"""cv2.imshow에 사용할 창 제목."""

# --- 키 입력 ---
QUIT_KEY: str = "q"
"""프로그램 종료 키."""

# --- MediaPipe HandLandmarker (Tasks API) 설정 ---
# 참고: mediapipe==1.0.0부터 예전 mediapipe.solutions.hands(Solutions API)가 제거되고
# mediapipe.tasks.python.vision.HandLandmarker(Tasks API)로 대체되었다.
# 이 API는 .task 확장자의 모델 파일을 직접 로드해야 한다.
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_LANDMARKER_MODEL_PATH: str = os.path.join(_THIS_DIR, "models", "hand_landmarker.task")
"""HandLandmarker가 로드할 .task 모델 파일 경로."""

HAND_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
"""모델 파일이 없을 때 안내할 다운로드 URL (README 참고)."""

MAX_NUM_HANDS: int = 2
"""동시에 검출할 최대 손 개수."""

MIN_HAND_DETECTION_CONFIDENCE: float = 0.5
"""손 검출을 성공으로 간주할 최소 신뢰도."""

MIN_HAND_PRESENCE_CONFIDENCE: float = 0.5
"""손 존재(추적 유지) 판단에 필요한 최소 신뢰도."""

MIN_TRACKING_CONFIDENCE: float = 0.5
"""프레임 간 손 추적을 성공으로 간주할 최소 신뢰도."""

# --- 손 랜드마크 인덱스 상수 (MediaPipe Hand 21포인트 표준 순서) ---
# 인덱스를 코드에 직접 숫자로 쓰지 않고 이 상수들을 사용한다.
WRIST: int = 0
THUMB_CMC: int = 1
THUMB_MCP: int = 2
THUMB_IP: int = 3
THUMB_TIP: int = 4
INDEX_FINGER_MCP: int = 5
INDEX_FINGER_PIP: int = 6
INDEX_FINGER_DIP: int = 7
INDEX_FINGER_TIP: int = 8
MIDDLE_FINGER_MCP: int = 9
MIDDLE_FINGER_PIP: int = 10
MIDDLE_FINGER_DIP: int = 11
MIDDLE_FINGER_TIP: int = 12
RING_FINGER_MCP: int = 13
RING_FINGER_PIP: int = 14
RING_FINGER_DIP: int = 15
RING_FINGER_TIP: int = 16
PINKY_MCP: int = 17
PINKY_PIP: int = 18
PINKY_DIP: int = 19
PINKY_TIP: int = 20

# --- 손가락 개수 판정 설정 ---
FINGER_NAMES: tuple[str, str, str, str, str] = ("엄지", "검지", "중지", "약지", "새끼")
"""손가락 이름 (엄지부터 새끼까지). 디버그 표시에 사용."""

FINGER_TIP_INDICES: tuple[int, int, int, int, int] = (
    THUMB_TIP,
    INDEX_FINGER_TIP,
    MIDDLE_FINGER_TIP,
    RING_FINGER_TIP,
    PINKY_TIP,
)
"""FINGER_NAMES와 같은 순서의 손가락별 끝(TIP) 랜드마크 인덱스."""

FINGER_PIP_INDICES: tuple[int, int, int, int, int] = (
    THUMB_IP,  # 엄지는 PIP가 없어 IP로 대체. _is_thumb_extended에서 별도 처리하므로 참고용.
    INDEX_FINGER_PIP,
    MIDDLE_FINGER_PIP,
    RING_FINGER_PIP,
    PINKY_PIP,
)
"""FINGER_NAMES와 같은 순서의 손가락별 중간(PIP) 관절 인덱스."""

THUMB_EXTENSION_SIGN: dict[str, int] = {"Right": 1, "Left": -1}
"""엄지 폄 판정 부호. handedness별로 TIP-IP의 x 방향이 반대이므로 부호를 뒤집는다.
주의: 실제 카메라로 왼손/오른손 각각 테스트해서 부호가 맞는지 확인 필요.
(엄지만 접고 나머지를 편 경우 / 엄지만 편 경우로 검증할 것)"""

# --- 랜드마크/연결선 시각화 설정 ---
LANDMARK_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)
"""랜드마크 점 색상 (BGR)."""

CONNECTION_COLOR_BGR: tuple[int, int, int] = (224, 224, 224)
"""랜드마크 연결선 색상 (BGR)."""

LANDMARK_RADIUS_PX: int = 3
"""랜드마크 점 반지름(px)."""

CONNECTION_THICKNESS_PX: int = 2
"""연결선 두께(px)."""

# --- 손별 개수 표시 설정 (손목 옆 작은 숫자) ---
PER_HAND_COUNT_FONT_SCALE: float = 1.2
"""손목 옆에 표시할 개수 글자 크기 배율."""

PER_HAND_COUNT_FONT_THICKNESS: int = 3
"""손목 옆에 표시할 개수 글자 두께."""

PER_HAND_COUNT_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)
"""손목 옆에 표시할 개수 글자 색상 (BGR)."""

# --- 다수결 안정화 설정 ---
STABILIZATION_WINDOW_SIZE: int = 5
"""최근 몇 프레임의 판정 결과로 다수결을 낼지. 손(handedness)별로 별도 이력을 유지한다."""

# --- 좌측 상단 큰 숫자(합계) 표시 설정 ---
BIG_NUMBER_POSITION: tuple[int, int] = (30, 100)
"""큰 숫자를 그릴 좌측 상단 기준 좌표 (x, y)."""

BIG_NUMBER_FONT_SCALE: float = 3.0
"""큰 숫자 글자 크기 배율."""

BIG_NUMBER_FONT_THICKNESS: int = 6
"""큰 숫자 글자 두께."""

BIG_NUMBER_COLOR_BGR: tuple[int, int, int] = (0, 255, 255)
"""큰 숫자 글자 색상 (BGR)."""

BREAKDOWN_POSITION: tuple[int, int] = (30, 130)
"""양손 검출 시 '왼손 X + 오른손 Y' 세부 내역을 그릴 좌표 (x, y)."""

BREAKDOWN_FONT_SCALE: float = 0.8
"""세부 내역 글자 크기 배율."""

BREAKDOWN_COLOR_BGR: tuple[int, int, int] = (255, 255, 255)
"""세부 내역 글자 색상 (BGR)."""

HANDEDNESS_KOREAN: dict[str, str] = {"Left": "왼손", "Right": "오른손"}
"""MediaPipe handedness 라벨을 한국어로 표시하기 위한 매핑."""

# --- FPS 표시 설정 ---
FPS_POSITION: tuple[int, int] = (30, 160)
"""FPS 텍스트를 그릴 좌표 (x, y)."""

FPS_FONT_SCALE: float = 0.8
"""FPS 텍스트 글자 크기 배율."""

FPS_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)
"""FPS 텍스트 글자 색상 (BGR)."""

FPS_SMOOTHING_ALPHA: float = 0.9
"""FPS 지수이동평균 계수. 값이 클수록 이전 값의 영향이 커져 더 부드럽게 표시된다."""

# --- 디버그(펴진 손가락 이름 리스트) 표시 설정 ---
DEBUG_TOGGLE_KEY: str = "d"
"""디버그 표시 on/off 토글 키."""

DEBUG_LIST_START_POSITION: tuple[int, int] = (30, 200)
"""디버그 리스트 첫 줄을 그릴 좌표 (x, y)."""

DEBUG_LIST_LINE_HEIGHT_PX: int = 30
"""디버그 리스트 줄 간격(px)."""

DEBUG_LIST_FONT_SCALE: float = 0.7
"""디버그 리스트 글자 크기 배율."""

DEBUG_LIST_COLOR_BGR: tuple[int, int, int] = (255, 200, 0)
"""디버그 리스트 글자 색상 (BGR)."""
