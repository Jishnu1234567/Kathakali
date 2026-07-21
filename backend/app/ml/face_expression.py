"""Rule-based facial expression (rasa) classifier over MediaPipe FaceMesh
landmarks.

Kathakali performers use large, deliberate 'Navarasa' facial expressions.
This module applies the same zero-training-data philosophy as the hand
mudra rule engine (see rule_classifier.py) to a subset of 5 rasas, using
geometric ratios (mouth openness, mouth-corner lift, eyebrow raise, eye
openness) normalized by face size.

This is the least mature part of the platform: face geometry varies more
between individuals than hand geometry, and the thresholds below are
reasonable defaults rather than values calibrated against a labeled
dataset (none exists for this use case, same caveat as the mudra engine).
Treat it as a coaching aid that rewards exaggerated, theatrical
expressions - not a certified expression grader. Tune the THRESHOLDS dict
if it consistently misreads your face.
"""

import numpy as np

# Key MediaPipe FaceMesh landmark indices (468-point canonical mesh)
FOREHEAD, CHIN = 10, 152
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
UPPER_LIP, LOWER_LIP = 13, 14
LEFT_BROW, RIGHT_BROW = 105, 334
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374

THRESHOLDS = {
    "mouth_open_wide": 0.09,
    "brow_raised": 0.16,
    "eye_wide": 0.045,
    "brow_lowered": 0.09,
    "eye_narrow": 0.035,
    "mouth_closed": 0.06,
    "corner_lift_smile": 0.02,
    "corner_lift_frown": -0.015,
}


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def face_metrics(face: np.ndarray) -> dict:
    face_height = _dist(face[FOREHEAD], face[CHIN]) or 1e-6
    mouth_open = _dist(face[UPPER_LIP], face[LOWER_LIP]) / face_height
    mid_mouth_y = (face[UPPER_LIP][1] + face[LOWER_LIP][1]) / 2
    corner_y = (face[MOUTH_LEFT][1] + face[MOUTH_RIGHT][1]) / 2
    # Image y grows downward, so corners physically raised (a smile) have a
    # smaller y than the mouth center -> positive corner_lift.
    corner_lift = (mid_mouth_y - corner_y) / face_height
    brow_raise = (
        (face[LEFT_EYE_TOP][1] - face[LEFT_BROW][1]) + (face[RIGHT_EYE_TOP][1] - face[RIGHT_BROW][1])
    ) / 2 / face_height
    eye_open = (
        _dist(face[LEFT_EYE_TOP], face[LEFT_EYE_BOTTOM]) + _dist(face[RIGHT_EYE_TOP], face[RIGHT_EYE_BOTTOM])
    ) / 2 / face_height
    return {
        "mouth_open": mouth_open,
        "corner_lift": corner_lift,
        "brow_raise": brow_raise,
        "eye_open": eye_open,
    }


def classify_face(face: np.ndarray) -> tuple[str, float]:
    """Returns (rasa_id, confidence). Always returns a rasa - 'shanta'
    (neutral/peaceful) is the fallback when no stronger expression fires."""
    m = face_metrics(face)
    t = THRESHOLDS

    if m["mouth_open"] > t["mouth_open_wide"] and m["brow_raise"] > t["brow_raised"] and m["eye_open"] > t["eye_wide"]:
        return "adbhuta", 0.8

    if m["brow_raise"] < t["brow_lowered"] and m["eye_open"] < t["eye_narrow"] and m["mouth_open"] < t["mouth_closed"]:
        return "raudra", 0.75

    if m["corner_lift"] > t["corner_lift_smile"]:
        return "hasya", 0.75

    if m["corner_lift"] < t["corner_lift_frown"]:
        return "karuna", 0.7

    return "shanta", 0.6
