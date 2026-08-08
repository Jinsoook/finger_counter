"""손 랜드마크로부터 펴진 손가락 개수를 판정하고, 프레임 간 다수결로 안정화하는 모듈.

판정 순서:
1. 손목(WRIST) → 중지 MCP(MIDDLE_FINGER_MCP) 벡터가 항상 이미지의 '위쪽'을
   향하도록 21개 랜드마크 전체를 회전 정규화한다. 손이 기울어져 있어도
   판정이 흔들리지 않게 하기 위함이다.
2. 검지/중지/약지/새끼: 정규화된 좌표에서 TIP이 PIP보다 위(y가 작음)면 폄으로 판정한다.
3. 엄지: y 비교로는 판정할 수 없으므로 TIP과 IP의 x좌표를 비교하되,
   MediaPipe가 제공하는 handedness(Left/Right)에 따라 부호를 분기한다.
4. 프레임 단위 판정은 흔들림(노이즈)이 있으므로 CountStabilizer가 최근 N프레임의
   다수결로 최종 숫자를 안정화한다.
"""

from collections import Counter, deque
from typing import Sequence

import numpy as np
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

import config


def _to_pixel_points(
    hand_landmarks: Sequence[NormalizedLandmark], frame_width: int, frame_height: int
) -> np.ndarray:
    """정규화(0~1) 랜드마크를 픽셀 좌표 (21, 2) 배열로 변환한다.

    x, y를 각각 프레임 가로/세로 크기로 스케일링해야 회전 각도 계산 시
    가로세로 비율 왜곡 없이 실제 기하학적 기울기를 반영할 수 있다.

    Args:
        hand_landmarks: MediaPipe가 반환한 21개 정규화 랜드마크.
        frame_width: 원본 프레임 가로 픽셀 수.
        frame_height: 원본 프레임 세로 픽셀 수.

    Returns:
        (21, 2) 형태의 픽셀 좌표 배열.
    """
    return np.array(
        [[landmark.x * frame_width, landmark.y * frame_height] for landmark in hand_landmarks],
        dtype=np.float64,
    )


def _normalize_rotation(points: np.ndarray) -> np.ndarray:
    """손목→중지 MCP 벡터가 항상 (0, -1) 방향(이미지 기준 위쪽)을 향하도록 회전시킨다.

    Args:
        points: (21, 2) 픽셀 좌표 배열.

    Returns:
        손목을 중심으로 회전시킨 (21, 2) 좌표 배열.
    """
    wrist = points[config.WRIST]
    middle_mcp = points[config.MIDDLE_FINGER_MCP]
    axis_vector = middle_mcp - wrist

    # "위쪽"(0, -1) 방향과 axis_vector 사이의 각도를 구해 반대로 회전시킨다.
    angle_from_up = np.arctan2(axis_vector[0], -axis_vector[1])
    cos_a, sin_a = np.cos(-angle_from_up), np.sin(-angle_from_up)
    rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    return (points - wrist) @ rotation_matrix.T + wrist


def _is_curl_finger_extended(points: np.ndarray, tip_index: int, pip_index: int) -> bool:
    """검지/중지/약지/새끼 판정: 회전 정규화된 좌표에서 TIP이 PIP보다 위에 있으면 폄.

    Args:
        points: 회전 정규화된 (21, 2) 좌표 배열.
        tip_index: 손가락 끝 랜드마크 인덱스.
        pip_index: 손가락 중간 관절(PIP) 랜드마크 인덱스.

    Returns:
        폄으로 판정되면 True.
    """
    return points[tip_index][1] < points[pip_index][1]


def _is_thumb_extended(points: np.ndarray, handedness_label: str) -> bool:
    """엄지 판정: TIP과 IP의 x좌표를 handedness에 따라 부호를 뒤집어 비교한다.

    Args:
        points: 회전 정규화된 (21, 2) 좌표 배열.
        handedness_label: MediaPipe가 반환한 "Left" 또는 "Right".

    Returns:
        폄으로 판정되면 True.
    """
    sign = config.THUMB_EXTENSION_SIGN.get(handedness_label, 1)
    tip_x = points[config.THUMB_TIP][0]
    ip_x = points[config.THUMB_IP][0]
    return sign * (tip_x - ip_x) > 0


def count_extended_fingers(
    hand_landmarks: Sequence[NormalizedLandmark],
    handedness_label: str,
    frame_width: int,
    frame_height: int,
) -> tuple[int, list[str]]:
    """손 하나에 대해 펴진 손가락 개수와 이름 목록을 판정한다.

    Args:
        hand_landmarks: MediaPipe가 반환한 21개 정규화 랜드마크.
        handedness_label: MediaPipe가 반환한 "Left" 또는 "Right".
        frame_width: 원본 프레임 가로 픽셀 수.
        frame_height: 원본 프레임 세로 픽셀 수.

    Returns:
        (펴진 손가락 개수, 펴진 손가락 이름 리스트) 튜플.
        이름 리스트는 config.FINGER_NAMES 순서(엄지→새끼)를 따른다.
    """
    points = _to_pixel_points(hand_landmarks, frame_width, frame_height)
    points = _normalize_rotation(points)

    extended_names: list[str] = []

    # 엄지는 별도 규칙(x좌표 + handedness)으로 판정한다.
    if _is_thumb_extended(points, handedness_label):
        extended_names.append(config.FINGER_NAMES[0])

    # 나머지 네 손가락은 TIP/PIP의 y좌표 비교로 판정한다.
    for name, tip_index, pip_index in zip(
        config.FINGER_NAMES[1:], config.FINGER_TIP_INDICES[1:], config.FINGER_PIP_INDICES[1:]
    ):
        if _is_curl_finger_extended(points, tip_index, pip_index):
            extended_names.append(name)

    return len(extended_names), extended_names


class CountStabilizer:
    """손(handedness)별로 최근 N프레임의 판정 개수를 모아 다수결로 안정화한다.

    프레임 단위 판정은 랜드마크 좌표의 미세한 흔들림 때문에 노이즈가 섞이기
    쉬우므로, 최근 config.STABILIZATION_WINDOW_SIZE개 프레임 중 가장 많이
    나온 개수를 최종 값으로 채택한다.
    """

    def __init__(self, window_size: int = config.STABILIZATION_WINDOW_SIZE) -> None:
        """다수결 이력을 초기화한다.

        Args:
            window_size: 다수결에 사용할 최근 프레임 개수.
        """
        self._window_size = window_size
        self._history: dict[str, deque[int]] = {}

    def update(self, handedness_label: str, raw_count: int) -> int:
        """이번 프레임의 판정 개수를 이력에 추가하고, 다수결로 안정화된 개수를 반환한다.

        Args:
            handedness_label: 손을 구분하는 키 ("Left" 또는 "Right").
            raw_count: 이번 프레임에서 판정된(안정화 전) 개수.

        Returns:
            최근 window_size 프레임 중 가장 많이 나온 개수(다수결 결과).
        """
        history = self._history.setdefault(handedness_label, deque(maxlen=self._window_size))
        history.append(raw_count)
        most_common_count, _ = Counter(history).most_common(1)[0]
        return most_common_count

    def forget_missing_hands(self, seen_handedness_labels: set[str]) -> None:
        """이번 프레임에 검출되지 않은 손의 이력을 제거한다.

        손이 화면 밖으로 나갔다가 다시 들어왔을 때, 예전 이력이 남아있으면
        다수결이 몇 프레임 동안 과거 값에 끌려가므로 미리 지워준다.

        Args:
            seen_handedness_labels: 이번 프레임에서 검출된 handedness 라벨 집합.
        """
        for label in list(self._history.keys()):
            if label not in seen_handedness_labels:
                del self._history[label]
