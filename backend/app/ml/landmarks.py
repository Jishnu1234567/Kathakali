"""Pose / hand / face landmark extraction using MediaPipe Holistic.

This is the 'Video Capture & Pose Detection Module' described in the
project abstract: given a BGR video frame, it returns normalized hand,
face and body landmarks that downstream modules (rule-based classifier,
trained model) consume as features.
"""

from dataclasses import dataclass, field

import numpy as np

try:
    import mediapipe as mp

    _MEDIAPIPE_AVAILABLE = True
except ImportError:  # pragma: no cover - allows the rest of the app to import without mediapipe installed
    _MEDIAPIPE_AVAILABLE = False


NUM_HAND_LANDMARKS = 21
NUM_POSE_LANDMARKS = 33
NUM_FACE_LANDMARKS = 468


@dataclass
class FrameLandmarks:
    right_hand: np.ndarray | None = None  # (21, 3)
    left_hand: np.ndarray | None = None  # (21, 3)
    pose: np.ndarray | None = None  # (33, 4) incl. visibility
    face: np.ndarray | None = None  # (468, 3)
    face_present: bool = False
    raw_result: object = field(default=None, repr=False)

    @property
    def has_any_hand(self) -> bool:
        return self.right_hand is not None or self.left_hand is not None


class PoseDetector:
    """Thin wrapper around mediapipe.solutions.holistic.Holistic."""

    def __init__(self, min_detection_confidence: float = 0.6, min_tracking_confidence: float = 0.6):
        if not _MEDIAPIPE_AVAILABLE:
            raise RuntimeError(
                "mediapipe is not installed. Run `pip install -r requirements.txt` in the backend venv."
            )
        self._mp_holistic = mp.solutions.holistic
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            refine_face_landmarks=False,
        )

    def process(self, frame_bgr: np.ndarray) -> FrameLandmarks:
        import cv2

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        result = self._holistic.process(frame_rgb)

        right_hand = self._landmarks_to_array(result.right_hand_landmarks, NUM_HAND_LANDMARKS)
        left_hand = self._landmarks_to_array(result.left_hand_landmarks, NUM_HAND_LANDMARKS)
        pose = self._pose_to_array(result.pose_landmarks)
        face = self._landmarks_to_array(result.face_landmarks, NUM_FACE_LANDMARKS)
        face_present = face is not None

        return FrameLandmarks(
            right_hand=right_hand,
            left_hand=left_hand,
            pose=pose,
            face=face,
            face_present=face_present,
            raw_result=result,
        )

    @staticmethod
    def _landmarks_to_array(landmark_list, expected_len: int) -> np.ndarray | None:
        if landmark_list is None:
            return None
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmark_list.landmark], dtype=np.float32)
        if pts.shape[0] != expected_len:
            return None
        return pts

    @staticmethod
    def _pose_to_array(landmark_list) -> np.ndarray | None:
        if landmark_list is None:
            return None
        pts = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmark_list.landmark], dtype=np.float32
        )
        return pts

    def close(self):
        self._holistic.close()


def normalize_hand_landmarks(hand: np.ndarray) -> np.ndarray:
    """Translate to the wrist and scale by the hand's bounding box so the
    feature vector is invariant to hand position/size in the frame."""
    wrist = hand[0:1, :]
    centered = hand - wrist
    scale = np.linalg.norm(centered, axis=1).max()
    if scale < 1e-6:
        scale = 1.0
    return (centered / scale).astype(np.float32)


def hand_to_feature_vector(hand: np.ndarray) -> np.ndarray:
    """Flatten a normalized (21, 3) hand landmark array into a 63-d vector
    used as the input feature for both the rule engine and the trained MLP."""
    return normalize_hand_landmarks(hand).flatten()
