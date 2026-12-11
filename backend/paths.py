"""Canonical filesystem locations for SIGNBRIDGE.

Everything is resolved relative to the repository root so the app can be
started from any working directory.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FRONTEND_DIST = ROOT / "frontend" / "dist"

AVATAR_DIR = ROOT / "avatar"
SIGNS_DIR = AVATAR_DIR / "signs"
SIGN_REGISTRY = SIGNS_DIR / "registry.json"
AVATAR_MODELS_DIR = AVATAR_DIR / "models"

MODELS_DIR = ROOT / "models"
MODEL_WEIGHTS = MODELS_DIR / "signbridge_lstm.pt"
LABEL_MAP = MODELS_DIR / "label_map.json"

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SEQUENCES_DIR = DATA_DIR / "sequences"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = ROOT / "results"
METRICS_JSON = RESULTS_DIR / "metrics.json"
