"""MediaPipe HandLandmarker(Tasks API) 래퍼.

주의: mediapipe==1.0.0부터 예전 mediapipe.solutions.hands(Solutions API)가
완전히 제거되고, .task 모델 파일을 로드하는 신규 Tasks API
(mediapipe.tasks.python.vision.HandLandmarker)로 대체되었다.
이 모듈은 그 차이를 감추고, 이전과 비슷한 방식으로 프레임을 넘기면
손 랜드마크 결과를 돌려주는 형태로 감싼다.
"""

import os
import time

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config


class HandTracker:
    """웹캠 프레임을 받아 MediaPipe HandLandmarker로 손을 검출하는 래퍼 클래스."""

    def __init__(
        self,
        model_path: str = config.HAND_LANDMARKER_MODEL_PATH,
        max_num_hands: int = config.MAX_NUM_HANDS,
    ) -> None:
        """HandLandmarker 모델을 초기화한다.

        Args:
            model_path: .task 모델 파일 경로.
            max_num_hands: 동시에 검출할 최대 손 개수.

        Raises:
            RuntimeError: 모델 파일이 없거나 초기화에 실패한 경우.
        """
        if not os.path.isfile(model_path):
            raise RuntimeError(
                f"손 검출 모델 파일을 찾을 수 없습니다: {model_path}\n"
                f"다음 URL에서 내려받아 해당 경로에 저장하세요:\n{config.HAND_LANDMARKER_MODEL_URL}"
            )

        try:
            # 주의: model_asset_path로 넘기면 MediaPipe 네이티브 파일 로더가
            # 사용자 이름 등 경로에 포함된 비-ASCII(한글) 문자를 처리하지 못해
            # "Unable to open file" 오류가 난다 (Windows에서 실제로 재현됨).
            # 파이썬에서 직접 바이트로 읽어 model_asset_buffer로 넘겨 우회한다.
            with open(model_path, "rb") as model_file:
                model_bytes = model_file.read()
            base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
                min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as error:  # noqa: BLE001 - 초기화 실패 원인을 그대로 감싸 보여준다
            raise RuntimeError(f"손 검출 모델 초기화에 실패했습니다: {error}") from error

        # detect_for_video는 매 호출마다 이전보다 큰 타임스탬프(ms)를 요구한다.
        self._start_time_ms = time.time_ns() // 1_000_000

    def detect(self, frame_bgr: np.ndarray) -> vision.HandLandmarkerResult:
        """BGR 프레임 한 장에서 손 랜드마크를 검출한다.

        Args:
            frame_bgr: OpenCV가 읽은 BGR 컬러 프레임.

        Returns:
            hand_landmarks(정규화 좌표), handedness(Left/Right)를 담은 검출 결과.
        """
        # MediaPipe는 RGB 순서를 기대하므로 변환해서 넘긴다.
        rgb_frame = frame_bgr[:, :, ::-1]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))

        timestamp_ms = (time.time_ns() // 1_000_000) - self._start_time_ms
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self) -> None:
        """내부 리소스를 해제한다."""
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
