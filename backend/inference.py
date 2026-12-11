"""Live sign recognition.

Holds a rolling window of landmark frames per client and classifies it when the
window is full. If no trained model exists this module produces NOTHING — it
does not fall back to heuristics, random choices, or canned output. That is the
difference between DEMO MODE and REAL ML MODE.
"""
from __future__ import annotations

import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

import model_state
from paths import MODEL_WEIGHTS

from features import FEATURE_DIM, SEQUENCE_LENGTH, frame_features  # noqa: E402

# A prediction is only emitted when the model is at least this confident AND
# has said the same thing on this many consecutive windows. Both guards exist
# so a single noisy window cannot put a word in someone's mouth.
CONFIDENCE_THRESHOLD = 0.80
CONSECUTIVE_AGREEMENT = 3
# Frames to advance before re-classifying, so we do not spam every frame.
STRIDE = 5


class SignRecogniser:
    """One rolling buffer per connected client."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._labels: list[str] | None = None
        self._buffers: dict[str, deque] = {}
        self._recent: dict[str, list[str]] = {}
        self._since_infer: dict[str, int] = {}
        self._last_emitted: dict[str, str | None] = {}
        self.load()

    # -- model ------------------------------------------------------------

    def load(self) -> bool:
        """(Re)load weights if they exist. Returns whether a model is active."""
        with self._lock:
            self._model = None
            self._labels = None
            labels = model_state.label_map()
            if not (MODEL_WEIGHTS.is_file() and labels):
                return False
            try:
                import torch
                from model import SignLSTM

                net = SignLSTM(len(labels))
                ckpt = torch.load(MODEL_WEIGHTS, map_location="cpu")
                net.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
                net.eval()
                self._model, self._labels = net, labels
                return True
            except Exception as exc:  # noqa: BLE001
                print(f"[inference] refusing to run: {exc}")
                self._model = None
                self._labels = None
                return False

    @property
    def ready(self) -> bool:
        return self._model is not None

    # -- streaming --------------------------------------------------------

    def reset(self, client: str) -> None:
        self._buffers.pop(client, None)
        self._recent.pop(client, None)
        self._since_infer.pop(client, None)
        self._last_emitted.pop(client, None)

    def push(self, client: str, hands: dict[str, Any]) -> dict[str, Any] | None:
        """Add one frame of raw landmarks. Returns a prediction event or None.

        `hands` maps "left"/"right" to a 21x3 nested list, exactly as MediaPipe
        produced it in the browser; normalisation happens here so training and
        serving cannot drift apart.
        """
        parsed: dict[str, np.ndarray | None] = {}
        for side in ("left", "right"):
            lms = hands.get(side)
            if not lms:
                continue
            arr = np.asarray(lms, dtype=np.float32)
            if arr.shape == (21, 3):
                parsed[side] = arr

        buf = self._buffers.setdefault(client, deque(maxlen=SEQUENCE_LENGTH))
        buf.append(frame_features(parsed))

        self._since_infer[client] = self._since_infer.get(client, 0) + 1
        if not self.ready or len(buf) < SEQUENCE_LENGTH:
            return None
        if self._since_infer[client] < STRIDE:
            return None
        self._since_infer[client] = 0
        return self._classify(client, np.stack(buf))

    def _classify(self, client: str, window: np.ndarray) -> dict[str, Any] | None:
        import torch

        assert self._model is not None and self._labels is not None
        with torch.no_grad():
            probs = torch.softmax(
                self._model(torch.from_numpy(window[None, ...])), dim=1
            ).numpy()[0]

        top = int(probs.argmax())
        label = self._labels[top]
        confidence = float(probs[top])

        recent = self._recent.setdefault(client, [])
        recent.append(label if confidence >= CONFIDENCE_THRESHOLD else "")
        del recent[:-CONSECUTIVE_AGREEMENT]

        stable = (
            len(recent) == CONSECUTIVE_AGREEMENT
            and recent[0] != ""
            and all(r == recent[0] for r in recent)
        )

        event: dict[str, Any] = {
            "label": label,
            "confidence": confidence,
            "stable": stable,
            "threshold": CONFIDENCE_THRESHOLD,
            "probabilities": {l: float(p) for l, p in zip(self._labels, probs)},
            "emit": False,
        }

        if stable and self._last_emitted.get(client) != recent[0]:
            self._last_emitted[client] = recent[0]
            event["emit"] = True
        elif not stable:
            self._last_emitted[client] = None
        return event


RECOGNISER = SignRecogniser()
