"""손가락 숫자 인식 프로그램의 진입점(Step 4: 안정화/FPS/디버그 토글/양손 처리).

웹캠 프레임을 캡처하고, MediaPipe HandLandmarker로 손을 검출해
21개 랜드마크·연결선·손별 개수(다수결로 안정화)·합계·FPS를 화면에 표시한다.
'd' 키로 디버그(펴진 손가락 이름 리스트) 표시를 켜고 끌 수 있고, 'q' 키로 종료한다.
"""

import sys
import time

import cv2
from cv2 import VideoCapture

import config
import counter
import visualizer
from hand_tracker import HandTracker


def open_camera(camera_index: int) -> VideoCapture:
    """웹캠 장치를 연다.

    Args:
        camera_index: cv2.VideoCapture에 넘길 장치 인덱스.

    Returns:
        정상적으로 열린 cv2.VideoCapture 객체.

    Raises:
        RuntimeError: 카메라를 열지 못한 경우.
    """
    # Windows에서는 CAP_DSHOW 백엔드가 기본 MSMF보다 초기화가 빠르고 안정적인 경우가 많다.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"카메라(인덱스={camera_index})를 열 수 없습니다. "
            "웹캠이 연결되어 있는지, 다른 프로그램이 카메라를 사용 중인지, "
            "카메라 권한이 허용되어 있는지 확인하세요."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap


def main() -> None:
    """메인 루프: 웹캠 프레임을 캡처하고 손 랜드마크를 검출해 화면에 표시한다."""
    try:
        cap = open_camera(config.CAMERA_INDEX)
    except RuntimeError as error:
        print(f"[오류] {error}", file=sys.stderr)
        sys.exit(1)

    try:
        tracker = HandTracker()
    except RuntimeError as error:
        print(f"[오류] {error}", file=sys.stderr)
        cap.release()
        sys.exit(1)

    stabilizer = counter.CountStabilizer()
    debug_mode = False
    fps_smoothed = 0.0
    previous_timestamp = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[오류] 프레임을 읽어오지 못했습니다. 카메라 연결을 확인하세요.", file=sys.stderr)
                break

            # 좌우 반전: 사용자가 거울을 보듯 자연스럽게 느끼도록 한다.
            frame = cv2.flip(frame, 1)

            result = tracker.detect(frame)
            visualizer.draw_hand_landmarks(frame, result)

            frame_height, frame_width = frame.shape[:2]
            stabilized_counts: dict[str, int] = {}
            extended_names_by_hand: dict[str, list[str]] = {}
            seen_handedness_labels: set[str] = set()

            for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
                handedness_label = result.handedness[hand_index][0].category_name
                seen_handedness_labels.add(handedness_label)

                raw_count, extended_names = counter.count_extended_fingers(
                    hand_landmarks, handedness_label, frame_width, frame_height
                )
                stabilized_count = stabilizer.update(handedness_label, raw_count)

                stabilized_counts[handedness_label] = stabilized_count
                extended_names_by_hand[handedness_label] = extended_names

                visualizer.draw_per_hand_count(frame, hand_landmarks, stabilized_count)

            # 이번 프레임에 없던 손의 다수결 이력은 지워서, 다시 등장했을 때
            # 과거 값에 끌려가지 않도록 한다.
            stabilizer.forget_missing_hands(seen_handedness_labels)

            total_count = sum(stabilized_counts.values())
            visualizer.draw_big_number(frame, total_count)
            visualizer.draw_breakdown(frame, stabilized_counts)

            # FPS 계산: 프레임 간 경과 시간의 역수를 지수이동평균으로 부드럽게 만든다.
            current_timestamp = time.perf_counter()
            elapsed = current_timestamp - previous_timestamp
            previous_timestamp = current_timestamp
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                alpha = config.FPS_SMOOTHING_ALPHA
                fps_smoothed = fps_smoothed * alpha + instant_fps * (1 - alpha) if fps_smoothed else instant_fps
            visualizer.draw_fps(frame, fps_smoothed)

            if debug_mode:
                visualizer.draw_debug_finger_names(frame, extended_names_by_hand)

            cv2.imshow(config.WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(config.QUIT_KEY):
                break
            if key == ord(config.DEBUG_TOGGLE_KEY):
                debug_mode = not debug_mode
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
