from pathlib import Path

IMAGE_SIZE = (320, 320)
SIGMA = 6

CLASS_NAMES = ["A", "B", "C", "D", "E", "F", "H", "I", "J", "K"]

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
SEG_WEIGHT_PATH = WEIGHTS_DIR / "best_seg_model.pth"
REC_WEIGHT_PATH = WEIGHTS_DIR / "best_rec_model_mediapipe.pth"

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5