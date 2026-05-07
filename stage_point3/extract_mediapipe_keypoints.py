import os
import cv2
import numpy as np
from glob import glob
import mediapipe as mp

# 配置
MODEL_PATH = "/root/autodl-tmp/graduate_work/stage_point3/hand_landmarker.task"
DATA_ROOTS = [
    "/root/autodl-tmp/graduate_work/OUHANDS_train_offline_aug/train/hand_data/colour",
    "/root/autodl-tmp/graduate_work/OUHANDS_test/test/hand_data/colour",
]
IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
NUM_HANDS = 1
SAVE_FAILED_LOG = True
FAILED_LOG_NAME = "kp_failed_samples.txt"

MIRROR_LEFT_TO_RIGHT = True

MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# MediaPipe初始化
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def collect_image_paths(root_dir, image_exts=IMAGE_EXTS):
    image_paths = []
    for ext in image_exts:
        image_paths.extend(glob(os.path.join(root_dir, "**", ext), recursive=True))
    image_paths = sorted(image_paths)
    return image_paths


def safe_read_image(image_path):
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def select_best_hand(result):
    if not result.hand_landmarks:
        return None, None

    if len(result.hand_landmarks) == 1:
        handedness = "Unknown"
        if result.handedness and len(result.handedness) > 0 and len(result.handedness[0]) > 0:
            handedness = result.handedness[0][0].category_name
        return result.hand_landmarks[0], handedness

    best_idx = 0
    best_score = -1.0
    for i, hand_lms in enumerate(result.hand_landmarks):
        score = 0.0
        for lm in hand_lms:
            score += 1.0
        score /= max(len(hand_lms), 1)
        if score > best_score:
            best_score = score
            best_idx = i

    handedness = "Unknown"
    if result.handedness and len(result.handedness) > best_idx and len(result.handedness[best_idx]) > 0:
        handedness = result.handedness[best_idx][0].category_name

    return result.hand_landmarks[best_idx], handedness


def extract_landmarks(image_path, landmarker):
    bgr = safe_read_image(image_path)
    if bgr is None:
        return np.zeros((21, 2), dtype=np.float32), "Unknown", False

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    try:
        result = landmarker.detect(mp_image)
    except Exception:
        return np.zeros((21, 2), dtype=np.float32), "Unknown", False

    hand_landmarks, handedness = select_best_hand(result)
    if hand_landmarks is None:
        return np.zeros((21, 2), dtype=np.float32), "Unknown", False

    coords = []
    for lm in hand_landmarks:
        x = float(lm.x)
        y = float(lm.y)

        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)

        coords.append([x, y])

    coords = np.array(coords, dtype=np.float32)

    if MIRROR_LEFT_TO_RIGHT and handedness.lower() == "left":
        coords[:, 0] = 1.0 - coords[:, 0]

    return coords, handedness, True


def save_kp_npy(image_path, coords):
    save_path = os.path.splitext(image_path)[0] + "_kp.npy"
    np.save(save_path, coords)
    return save_path


def process_root(root_dir, landmarker):
    print(f"\nProcessing root: {root_dir}")
    image_paths = collect_image_paths(root_dir)

    if len(image_paths) == 0:
        print("No images found.")
        return

    print(f"Found {len(image_paths)} images.")

    failed_samples = []
    success_count = 0

    for idx, image_path in enumerate(image_paths, 1):
        coords, handedness, ok = extract_landmarks(image_path, landmarker)
        save_kp_npy(image_path, coords)

        if ok:
            success_count += 1
        else:
            failed_samples.append(image_path)

        if idx % 100 == 0 or idx == len(image_paths):
            print(
                f"[{idx}/{len(image_paths)}] "
                f"success={success_count}, failed={len(failed_samples)}"
            )

    print(f"Done: {root_dir}")
    print(f"Success: {success_count}")
    print(f"Failed : {len(failed_samples)}")

    if SAVE_FAILED_LOG:
        log_path = os.path.join(root_dir, FAILED_LOG_NAME)
        with open(log_path, "w", encoding="utf-8") as f:
            for p in failed_samples:
                f.write(p + "\n")
        print(f"Failed log saved to: {log_path}")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Cannot find model file: {MODEL_PATH}\n"
            f"Please download hand_landmarker.task and set MODEL_PATH correctly."
        )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    with HandLandmarker.create_from_options(options) as landmarker:
        for root_dir in DATA_ROOTS:
            if not os.path.exists(root_dir):
                print(f"Skip, path not found: {root_dir}")
                continue
            process_root(root_dir, landmarker)

    print("\nAll done.")


if __name__ == "__main__":
    main()