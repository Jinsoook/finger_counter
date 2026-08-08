"""검출 결과를 화면에 그리는 오버레이 렌더링 모듈.

- 21개 랜드마크 + 연결선
- 손목 옆 손별 개수
- 좌측 상단 큰 숫자(합계) + 양손일 때 세부 내역
- FPS
- 디버그(펴진 손가락 이름 리스트, 토글 가능)
를 프레임 위에 그린다.
"""

from typing import Sequence

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from mediapipe.tasks.python.vision import drawing_utils

import config


def draw_hand_landmarks(frame_bgr: np.ndarray, result: vision.HandLandmarkerResult) -> None:
    """검출된 모든 손에 대해 21개 랜드마크와 연결선을 프레임 위에 그린다.

    Args:
        frame_bgr: 그림을 그릴 대상 프레임 (in-place로 수정됨).
        result: HandTracker.detect()가 반환한 검출 결과.
    """
    landmark_spec = drawing_utils.DrawingSpec(
        color=config.LANDMARK_COLOR_BGR,
        thickness=config.CONNECTION_THICKNESS_PX,
        circle_radius=config.LANDMARK_RADIUS_PX,
    )
    connection_spec = drawing_utils.DrawingSpec(
        color=config.CONNECTION_COLOR_BGR,
        thickness=config.CONNECTION_THICKNESS_PX,
    )

    for hand_landmarks in result.hand_landmarks:
        drawing_utils.draw_landmarks(
            frame_bgr,
            hand_landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            landmark_drawing_spec=landmark_spec,
            connection_drawing_spec=connection_spec,
        )


def draw_per_hand_count(
    frame_bgr: np.ndarray, hand_landmarks: Sequence[NormalizedLandmark], count: int
) -> None:
    """손목 위치 옆에 해당 손의 펴진 손가락 개수를 임시로 표시한다 (Step 3 검증용).

    Args:
        frame_bgr: 그림을 그릴 대상 프레임 (in-place로 수정됨).
        hand_landmarks: 개수를 표시할 손의 21개 정규화 랜드마크.
        count: 표시할 펴진 손가락 개수.
    """
    frame_height, frame_width = frame_bgr.shape[:2]
    wrist = hand_landmarks[config.WRIST]
    position = (int(wrist.x * frame_width) - 30, int(wrist.y * frame_height) + 40)

    cv2.putText(
        frame_bgr,
        str(count),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        config.PER_HAND_COUNT_FONT_SCALE,
        config.PER_HAND_COUNT_COLOR_BGR,
        config.PER_HAND_COUNT_FONT_THICKNESS,
        cv2.LINE_AA,
    )


def draw_big_number(frame_bgr: np.ndarray, total_count: int) -> None:
    """좌측 상단에 인식된 숫자(모든 손의 합계)를 큰 폰트로 표시한다.

    손이 한 개면 그 손의 개수, 두 개면 둘을 합한 값이 된다.

    Args:
        frame_bgr: 그림을 그릴 대상 프레임 (in-place로 수정됨).
        total_count: 표시할 합계 값.
    """
    cv2.putText(
        frame_bgr,
        str(total_count),
        config.BIG_NUMBER_POSITION,
        cv2.FONT_HERSHEY_SIMPLEX,
        config.BIG_NUMBER_FONT_SCALE,
        config.BIG_NUMBER_COLOR_BGR,
        config.BIG_NUMBER_FONT_THICKNESS,
        cv2.LINE_AA,
    )


def draw_breakdown(frame_bgr: np.ndarray, per_hand_counts: dict[str, int]) -> None:
    """양손이 동시에 검출됐을 때 손별 세부 내역("왼손 3 + 오른손 4")을 표시한다.

    손이 한 개 이하면 세부 내역이 큰 숫자와 중복되므로 그리지 않는다.

    Args:
        frame_bgr: 그림을 그릴 대상 프레임 (in-place로 수정됨).
        per_hand_counts: handedness 라벨("Left"/"Right") → 안정화된 개수.
    """
    if len(per_hand_counts) < 2:
        return

    parts = [
        f"{config.HANDEDNESS_KOREAN.get(label, label)} {count}"
        for label, count in sorted(per_hand_counts.items())
    ]
    text = " + ".join(parts)

    cv2.putText(
        frame_bgr,
        text,
        config.BREAKDOWN_POSITION,
        cv2.FONT_HERSHEY_SIMPLEX,
        config.BREAKDOWN_FONT_SCALE,
        config.BREAKDOWN_COLOR_BGR,
        1,
        cv2.LINE_AA,
    )


def draw_fps(frame_bgr: np.ndarray, fps: float) -> None:
    """현재 FPS를 화면에 표시한다.

    Args:
        frame_bgr: 그림을 그릴 대상 프레임 (in-place로 수정됨).
        fps: 표시할 FPS 값.
    """
    cv2.putText(
        frame_bgr,
        f"FPS: {fps:.1f}",
        config.FPS_POSITION,
        cv2.FONT_HERSHEY_SIMPLEX,
        config.FPS_FONT_SCALE,
        config.FPS_COLOR_BGR,
        1,
        cv2.LINE_AA,
    )


def draw_debug_finger_names(frame_bgr: np.ndarray, per_hand_names: dict[str, list[str]]) -> None:
    """디버그 모드일 때, 손별로 펴진 손가락 이름 리스트를 표시한다.

    Args:
        frame_bgr: 그림을 그릴 대상 프레임 (in-place로 수정됨).
        per_hand_names: handedness 라벨("Left"/"Right") → 펴진 손가락 이름 리스트.
    """
    x, y = config.DEBUG_LIST_START_POSITION
    for line_index, (label, names) in enumerate(sorted(per_hand_names.items())):
        hand_name_korean = config.HANDEDNESS_KOREAN.get(label, label)
        names_text = ", ".join(names) if names else "(없음)"
        line = f"{hand_name_korean}: {names_text}"

        cv2.putText(
            frame_bgr,
            line,
            (x, y + line_index * config.DEBUG_LIST_LINE_HEIGHT_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.DEBUG_LIST_FONT_SCALE,
            config.DEBUG_LIST_COLOR_BGR,
            1,
            cv2.LINE_AA,
        )
