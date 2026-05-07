import argparse
import cv2
import numpy as np

from config import CLASS_NAMES, SEG_WEIGHT_PATH, REC_WEIGHT_PATH
from inference import GestureRecognizer


def main():
    parser = argparse.ArgumentParser(description="OpenCV real-time gesture recognition demo")
    parser.add_argument("--camera", type=int, default=0, help="camera index, default 0")
    parser.add_argument("--seg", type=str, default=str(SEG_WEIGHT_PATH), help="segmentation weight path")
    parser.add_argument("--rec", type=str, default=str(REC_WEIGHT_PATH), help="recognition weight path")
    parser.add_argument("--width", type=int, default=960, help="camera display width")
    parser.add_argument("--height", type=int, default=720, help="camera display height")
    args = parser.parse_args()

    recognizer = GestureRecognizer(seg_weight_path=args.seg, rec_weight_path=args.rec)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    print("Press q or ESC to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame.")
            break

        frame = cv2.flip(frame, 1)
        result = recognizer.predict_bgr(frame)
        frame = recognizer.keypoint_extractor.draw(
            frame,
            result.get("mp_results")
        )


        if result["ok"]:
            text = f"Gesture: {result['label']}  Conf: {result['confidence']:.2f}"
            color = (0, 255, 0)
        else:
            text = "No hand detected"
            color = (0, 0, 255)

        cv2.rectangle(frame, (10, 10), (520, 70), (0, 0, 0), -1)
        cv2.putText(frame, text, (25, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        cv2.imshow("Two-stream Gesture Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
