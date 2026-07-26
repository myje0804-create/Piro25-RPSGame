import mediapipe as mp
import math, time
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
import cv2 as cv

from visualization import draw_manual, print_RSP_result

MODEL_PATH = "hand_landmarker.task"


## 필요한 함수 작성

def calc_distance(p1, p2):
    """두 랜드마크 사이의 유클리드 거리 계산"""
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def is_finger_open(landmarks, tip_idx, pip_idx, wrist_idx=0):
    """TIP-손목 거리가 PIP-손목 거리보다 크면 펴진 상태로 판단"""
    tip_dist = calc_distance(landmarks[tip_idx], landmarks[wrist_idx])
    pip_dist = calc_distance(landmarks[pip_idx], landmarks[wrist_idx])
    return tip_dist > pip_dist


def classify_rps(hand_landmarks):
    """펴진 손가락 개수로 가위/바위/보 판별 (0=Rock, 1=Paper, 2=Scissors)"""
    # (TIP index, PIP index) - 검지, 중지, 약지, 소지
    fingers = [
        (8, 6),    # 검지
        (12, 10),  # 중지
        (16, 14),  # 약지
        (20, 18),  # 소지
    ]

    open_count = 0
    for tip_idx, pip_idx in fingers:
        if is_finger_open(hand_landmarks, tip_idx, pip_idx):
            open_count += 1

    if open_count == 0:
        return 0  # Rock (주먹)
    elif open_count == 2:
        return 2  # Scissors (검지+중지만 펴짐)
    elif open_count == 4:
        return 1  # Paper (다 펴짐)
    else:
        return None  # 판별 애매한 상태


if __name__ == "__main__":
    # 실행 로직

    base_options = BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        frame = cv.flip(frame, 1)  # 거울 모드
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(time.time() * 1000)
        detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

        rps_result = None
        if detection_result.hand_landmarks:
            rps_result = classify_rps(detection_result.hand_landmarks[0])

        frame = draw_manual(frame, detection_result)
        frame = print_RSP_result(frame, rps_result)

        cv.imshow("RPS Game", frame)

        if cv.waitKey(1) == ord("q"):
            break

    cap.release()
    cv.destroyAllWindows()