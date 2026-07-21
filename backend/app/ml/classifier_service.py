"""Unifies the rule-based classifier and the (optional) trained model into
a single recognition call used by the FastAPI websocket endpoint."""

from ..config import MODELS_DIR, settings
from ..knowledge_base import build_interpretation, get_mudra
from ..schemas import RecognitionResult
from .landmarks import FrameLandmarks, hand_to_feature_vector
from .model import TrainedMudraClassifier
from .rule_classifier import classify_hand

CHECKPOINT_PATH = MODELS_DIR / "mudra_mlp.pt"
LABELS_PATH = MODELS_DIR / "labels.json"


class ClassifierService:
    def __init__(self):
        self.trained = TrainedMudraClassifier(CHECKPOINT_PATH, LABELS_PATH)

    @property
    def trained_model_available(self) -> bool:
        return self.trained.available

    def classify(self, landmarks: FrameLandmarks) -> RecognitionResult:
        hand, hand_side = self.pick_primary_hand(landmarks)
        if hand is None:
            return RecognitionResult(
                mudra_id=None,
                mudra_name=None,
                confidence=0.0,
                method="none",
                interpretation="No hand detected in frame.",
                hand=None,
            )

        feature = hand_to_feature_vector(hand)

        # Prefer the trained model when it's available and confident;
        # otherwise fall back to the zero-shot geometric rule engine.
        if self.trained.available:
            label, confidence = self.trained.predict(feature)
            if confidence >= settings.recognition_confidence_threshold:
                return self._build_result(label, confidence, "trained_model", hand_side)

        mudra_id, confidence = classify_hand(hand)
        if mudra_id and confidence >= settings.recognition_confidence_threshold:
            return self._build_result(mudra_id, confidence, "rule_based", hand_side)

        return RecognitionResult(
            mudra_id=None,
            mudra_name=None,
            confidence=confidence,
            method="none",
            interpretation="Gesture detected but not confidently recognized.",
            hand=hand_side,
        )

    @staticmethod
    def pick_primary_hand(landmarks: FrameLandmarks):
        if landmarks.right_hand is not None:
            return landmarks.right_hand, "Right"
        if landmarks.left_hand is not None:
            return landmarks.left_hand, "Left"
        return None, None

    @staticmethod
    def _build_result(mudra_id: str, confidence: float, method: str, hand_side: str) -> RecognitionResult:
        mudra = get_mudra(mudra_id)
        return RecognitionResult(
            mudra_id=mudra_id,
            mudra_name=mudra.name if mudra else mudra_id,
            confidence=round(confidence, 3),
            method=method,
            interpretation=build_interpretation(mudra_id),
            hand=hand_side,
        )


classifier_service = ClassifierService()
