"""Landmark → feature-vector conversion.

There is exactly ONE implementation of this, used by both training and live
inference. The browser sends raw MediaPipe landmarks and the server normalises
them here, so a training/serving skew is impossible by construction.
"""
from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
COORDS = 3
PER_HAND = NUM_LANDMARKS * COORDS       # 63
FEATURE_DIM = PER_HAND * 2              # 126 — left hand then right hand
SEQUENCE_LENGTH = 30
HAND_ORDER = ("left", "right")


def normalise_hand(landmarks: np.ndarray) -> np.ndarray:
    """21x3 landmarks → 63 translation- and scale-invariant features.

    Origin moves to the wrist and the hand is scaled by its own span, so the
    same sign gives the same vector regardless of where in frame the hand is
    or how far from the camera.
    """
    pts = np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, COORDS)
    pts = pts - pts[0]                       # wrist to origin
    scale = float(np.linalg.norm(pts, axis=1).max())
    if scale > 1e-6:
        pts = pts / scale
    return pts.reshape(-1)


def frame_features(hands: dict[str, np.ndarray | None]) -> np.ndarray:
    """One frame → 126 features. A missing hand contributes zeros, which is a
    real signal (one-handed signs) rather than a gap to be imputed."""
    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    for i, side in enumerate(HAND_ORDER):
        lms = hands.get(side)
        if lms is None:
            continue
        out[i * PER_HAND : (i + 1) * PER_HAND] = normalise_hand(lms)
    return out
