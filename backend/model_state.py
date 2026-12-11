"""Truthful reporting of whether a trained model actually exists.

The whole app keys REAL ML MODE off this module. It never guesses: a model
counts as usable only when the weights file AND the label map are both present
on disk and the label map parses.
"""
from __future__ import annotations

import json
from typing import Any

from paths import LABEL_MAP, METRICS_JSON, MODEL_WEIGHTS


def label_map() -> list[str] | None:
    """Ordered class list, or None when no usable label map exists."""
    if not LABEL_MAP.is_file():
        return None
    try:
        raw = json.loads(LABEL_MAP.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    # Accept either {"HELLO": 0, ...} or {"labels": [...]}.
    if isinstance(raw, dict) and "labels" in raw and isinstance(raw["labels"], list):
        return [str(x) for x in raw["labels"]]
    if isinstance(raw, dict):
        try:
            return [k for k, _ in sorted(raw.items(), key=lambda kv: int(kv[1]))]
        except (TypeError, ValueError):
            return None
    return None


def is_trained() -> bool:
    return MODEL_WEIGHTS.is_file() and label_map() is not None


def metrics() -> dict[str, Any] | None:
    """Real evaluation metrics written by training/evaluate.py, if any."""
    if not METRICS_JSON.is_file():
        return None
    try:
        return json.loads(METRICS_JSON.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def describe() -> dict[str, Any]:
    """Status payload for /api/status.

    `mode` is the single source of truth for the REAL ML / DEMO badge.
    DEMO means: no classifier exists, so no predictions are produced at all.
    It never means 'predictions are being simulated'.
    """
    trained = is_trained()
    labels = label_map()
    return {
        "trained": trained,
        "mode": "REAL_ML" if trained else "DEMO",
        "reason": None if trained else _why_not_trained(),
        "weights_path": str(MODEL_WEIGHTS) if MODEL_WEIGHTS.is_file() else None,
        "labels": labels,
        "num_classes": len(labels) if labels else 0,
        "metrics": metrics(),
    }


def _why_not_trained() -> str:
    missing = []
    if not MODEL_WEIGHTS.is_file():
        missing.append("no trained weights (models/signbridge_lstm.pt)")
    if label_map() is None:
        missing.append("no usable label map (models/label_map.json)")
    return (
        f"{' and '.join(missing)}. Recognition is disabled — "
        "run training/collect_data.py then training/train.py to enable REAL ML MODE."
    )
