"""Geometric rule-based classifier for a subset of Kathakali Asamyukta
Hastas (single-hand mudras).

This does NOT require any training data: it works directly off MediaPipe
hand landmarks using finger-joint angles and fingertip distances. It is a
deliberately simplified engineering heuristic (not a certified classical
reference) covering the 8 mudras whose finger-state patterns are cleanly
distinguishable from 21 hand landmarks alone. See knowledge_base.json's
`supported_by_rule_engine` flag for the covered set.

For the remaining mudras, use the trainable model in `ml/model.py`
(populated via `scripts/collect_data.py` + `scripts/train_model.py`).
"""

from dataclasses import dataclass

import numpy as np

from .landmarks import normalize_hand_landmarks

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_JOINTS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

EXTENDED_ANGLE_DEG = 160.0
FOLDED_ANGLE_DEG = 100.0


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b formed by points a-b-c, in degrees."""
    v1 = a - b
    v2 = c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_angle = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


@dataclass
class FingerStates:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool
    margins: dict  # finger name -> distance (degrees/units) from decision threshold, for confidence


def _finger_extended(landmarks: np.ndarray, mcp: int, pip: int, tip: int) -> tuple[bool, float]:
    angle = _angle_deg(landmarks[mcp][:2], landmarks[pip][:2], landmarks[tip][:2])
    extended = angle > EXTENDED_ANGLE_DEG
    # margin: how far the angle is from the ambiguous zone midpoint, normalized to [0, 1]
    midpoint = (EXTENDED_ANGLE_DEG + FOLDED_ANGLE_DEG) / 2
    margin = min(abs(angle - midpoint) / midpoint, 1.0)
    return extended, margin


def _thumb_extended(landmarks: np.ndarray) -> tuple[bool, float]:
    angle = _angle_deg(landmarks[THUMB_CMC][:2], landmarks[THUMB_MCP][:2], landmarks[THUMB_TIP][:2])
    extended = angle > 140.0
    margin = min(abs(angle - 140.0) / 140.0, 1.0)
    return extended, margin


def compute_finger_states(raw_hand: np.ndarray) -> FingerStates:
    states = {}
    margins = {}
    for name, (mcp, pip, tip) in FINGER_JOINTS.items():
        extended, margin = _finger_extended(raw_hand, mcp, pip, tip)
        states[name] = extended
        margins[name] = margin
    thumb_extended, thumb_margin = _thumb_extended(raw_hand)
    margins["thumb"] = thumb_margin
    return FingerStates(thumb=thumb_extended, **states, margins=margins)


def _fingertip_cluster_spread(norm_hand: np.ndarray) -> float:
    tips = norm_hand[[THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]][:, :2]
    centroid = tips.mean(axis=0)
    return float(np.mean(np.linalg.norm(tips - centroid, axis=1)))


def _pinch_distance(norm_hand: np.ndarray) -> float:
    return float(np.linalg.norm(norm_hand[THUMB_TIP][:2] - norm_hand[INDEX_TIP][:2]))


MUDRA_RULES = [
    # (mudra_id, predicate(states) -> bool, base_confidence)
    ("mushti", lambda s: not s.index and not s.middle and not s.ring and not s.pinky and not s.thumb, 0.85),
    ("shikharam", lambda s: not s.index and not s.middle and not s.ring and not s.pinky and s.thumb, 0.85),
    ("soochi", lambda s: s.index and not s.middle and not s.ring and not s.pinky, 0.85),
    ("kartarimukham", lambda s: s.index and s.middle and not s.ring and not s.pinky, 0.85),
    ("chatura", lambda s: s.index and s.middle and s.ring and s.pinky and not s.thumb, 0.8),
    ("pataka", lambda s: s.index and s.middle and s.ring and s.pinky and s.thumb, 0.8),
]


def classify_hand(raw_hand: np.ndarray) -> tuple[str | None, float]:
    """Returns (mudra_id, confidence) or (None, 0.0) if nothing matches."""
    norm_hand = normalize_hand_landmarks(raw_hand)

    # Continuous-metric mudras checked first (they don't map cleanly onto
    # the binary extended/folded state vector).
    pinch = _pinch_distance(norm_hand)
    if pinch < 0.18:
        states = compute_finger_states(raw_hand)
        if states.middle and states.ring and states.pinky:
            confidence = 0.75 + (0.18 - pinch)
            return "katakamukham", min(confidence, 0.97)

    spread = _fingertip_cluster_spread(norm_hand)
    if spread < 0.28:
        confidence = 0.7 + (0.28 - spread)
        return "mukulam", min(confidence, 0.95)

    states = compute_finger_states(raw_hand)
    for mudra_id, predicate, base_confidence in MUDRA_RULES:
        if predicate(states):
            avg_margin = float(np.mean(list(states.margins.values())))
            confidence = min(base_confidence + 0.15 * avg_margin, 0.97)
            return mudra_id, confidence

    return None, 0.0


# Target finger-state vectors for the predicate-based mudras above, used by
# diagnose_hand() to explain *which* finger is wrong (Story Mode guidance).
TARGET_FINGER_STATES = {
    "mushti": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
    "shikharam": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
    "soochi": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
    "kartarimukham": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
    "chatura": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True},
    "pataka": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
}

FINGER_LABELS = {
    "thumb": "thumb",
    "index": "index finger",
    "middle": "middle finger",
    "ring": "ring finger",
    "pinky": "little finger",
}


def diagnose_hand(raw_hand: np.ndarray, target_mudra_id: str) -> list[str]:
    """Compares the observed hand against a target mudra and returns
    specific, actionable corrections (e.g. "Extend your ring finger.").
    Returns an empty list if the target isn't diagnosable this way."""
    norm_hand = normalize_hand_landmarks(raw_hand)

    if target_mudra_id == "katakamukham":
        if _pinch_distance(norm_hand) >= 0.18:
            return ["Touch your thumb tip and index fingertip together to form a small ring."]
        return []

    if target_mudra_id == "mukulam":
        if _fingertip_cluster_spread(norm_hand) >= 0.28:
            return ["Bring all your fingertips and thumb together to a point, like a closing flower bud."]
        return []

    target = TARGET_FINGER_STATES.get(target_mudra_id)
    if target is None:
        return []

    states = compute_finger_states(raw_hand)
    observed = {
        "thumb": states.thumb,
        "index": states.index,
        "middle": states.middle,
        "ring": states.ring,
        "pinky": states.pinky,
    }
    tips = []
    for finger, want_extended in target.items():
        if observed[finger] == want_extended:
            continue
        label = FINGER_LABELS[finger]
        tips.append(f"Extend your {label}." if want_extended else f"Fold your {label} in.")
    return tips
