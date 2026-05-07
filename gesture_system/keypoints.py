import cv2
import numpy as np

from config import IMAGE_SIZE, SIGMA

# MediaPipe Tasks API
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
import mediapipe as mp


# Heatmap 生成
def coords_to_heatmaps(coords, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1], sigma=SIGMA):
    num_points = coords.shape[0]
    heatmaps = np.zeros((num_points, height, width), dtype=np.float32)

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    for i in range(num_points):
        x, y = coords[i]
        if x == 0 and y == 0:
            continue
        cx = x * (width - 1)
        cy = y * (height - 1)

        heatmaps[i] = np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)
        )
    return heatmaps


class HandKeypointExtractor:
    def __init__(self, model_path="hand_landmarker.task"):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=1,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

    def extract(self, image_rgb):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        result = self.landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return None, result

        landmarks = result.hand_landmarks[0]

        coords = np.array(
            [[lm.x, lm.y] for lm in landmarks],
            dtype=np.float32
        )

        coords = np.clip(coords, 0.0, 1.0)

        return coords, result

    def draw(self, image_bgr, result):

        if result is None or not result.hand_landmarks:
            return image_bgr

        image = image_bgr.copy()
        h, w = image.shape[:2]

        hand_connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17)
        ]

        for hand_landmarks in result.hand_landmarks:
            points = []

            for lm in hand_landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                points.append((x, y))

            for start_idx, end_idx in hand_connections:
                if start_idx < len(points) and end_idx < len(points):
                    cv2.line(
                        image,
                        points[start_idx],
                        points[end_idx],
                        (255, 0, 0),
                        2,
                        cv2.LINE_AA
                    )

            for x, y in points:
                cv2.circle(
                    image,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1,
                    cv2.LINE_AA
                )

        return image