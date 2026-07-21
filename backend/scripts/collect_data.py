"""Webcam data-collection tool for training the mudra MLP.

Usage:
    python scripts/collect_data.py --label pataka
    python scripts/collect_data.py --label kapitham --samples 150

Controls while the window is focused:
    c       capture the current frame's hand landmarks as a labeled sample
    SPACE   toggle continuous auto-capture (~6 samples/sec) while held pose is steady
    q       quit

Samples are appended to backend/app/data/training_samples.csv as rows of
`label,f0,f1,...,f62` (63 = 21 landmarks x xyz, wrist-centered & scale
normalized - see app/ml/landmarks.py::hand_to_feature_vector).

Record ~100-200 samples per mudra, varying hand angle/distance slightly,
for a usable training set. Then run scripts/train_model.py.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from app.config import DATA_DIR
from app.ml.landmarks import PoseDetector, hand_to_feature_vector

DATASET_PATH = DATA_DIR / "training_samples.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Mudra id, e.g. 'pataka' (see knowledge_base.json)")
    parser.add_argument("--samples", type=int, default=100, help="Target number of samples to collect")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    args = parser.parse_args()

    detector = PoseDetector()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: could not open camera index {args.camera}")
        sys.exit(1)

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = DATASET_PATH.exists()
    csv_file = open(DATASET_PATH, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    captured = 0
    auto_capture = False
    last_capture_time = 0.0
    mp_drawing = __import__("mediapipe").solutions.drawing_utils
    mp_holistic = __import__("mediapipe").solutions.holistic

    print(f"Collecting samples for label='{args.label}'. Target: {args.samples}")
    print("Press 'c' to capture a single sample, SPACE to toggle auto-capture, 'q' to quit.")

    try:
        while captured < args.samples:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            landmarks = detector.process(frame)

            hand = landmarks.right_hand if landmarks.right_hand is not None else landmarks.left_hand
            if landmarks.raw_result is not None:
                if landmarks.raw_result.right_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, landmarks.raw_result.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                    )
                if landmarks.raw_result.left_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, landmarks.raw_result.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                    )

            status = f"label={args.label} captured={captured}/{args.samples} auto={auto_capture}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("KalaVision AI - Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            do_capture = key == ord("c")
            if key == ord(" "):
                auto_capture = not auto_capture
            if key == ord("q"):
                break

            now = time.time()
            if hand is not None and (do_capture or (auto_capture and now - last_capture_time > 0.16)):
                feature = hand_to_feature_vector(hand)
                writer.writerow([args.label] + feature.tolist())
                captured += 1
                last_capture_time = now
    finally:
        csv_file.close()
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    print(f"Done. {captured} samples appended to {DATASET_PATH}")


if __name__ == "__main__":
    main()
