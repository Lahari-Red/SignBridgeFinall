"""Evaluate the trained model on the held-out test split.

    python training/evaluate.py

Writes results/metrics.json, results/classification_report.txt and
results/confusion_matrix.png. These are the ONLY numbers the project is allowed
to quote as model performance.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, precision_recall_fscore_support,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model import SignLSTM  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEQ = ROOT / "data" / "sequences"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def main() -> None:
    weights = MODELS / "signbridge_lstm.pt"
    if not weights.is_file():
        raise SystemExit("No trained model. Run: python training/train.py")
    test_path = SEQ / "test.npz"
    if not test_path.is_file():
        raise SystemExit("No test split. Run: python training/preprocess.py")

    labels = json.loads((MODELS / "label_map.json").read_text())["labels"]
    ckpt = torch.load(weights, map_location="cpu")
    model = SignLSTM(len(labels))
    model.load_state_dict(ckpt["model"])
    model.eval()

    d = np.load(test_path)
    X, y = torch.from_numpy(d["X"]), d["y"]
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).numpy()
    pred = probs.argmax(1)

    acc = float(accuracy_score(y, pred))
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(len(labels))))
    report = classification_report(y, pred, labels=list(range(len(labels))),
                                   target_names=labels, zero_division=0)

    RESULTS.mkdir(parents=True, exist_ok=True)
    card_path = SEQ / "dataset_card.json"
    card = json.loads(card_path.read_text()) if card_path.is_file() else {}

    metrics = {
        "test_accuracy": acc,
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "num_test_sequences": int(len(y)),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "trained_epoch": ckpt.get("epoch"),
        "dataset": card,
        "caveat": card.get("caveat"),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (RESULTS / "classification_report.txt").write_text(
        report + "\n\n" + json.dumps(card.get("caveat", ""), indent=2) + "\n"
    )

    fig, ax = plt.subplots(figsize=(1.4 * len(labels) + 2, 1.2 * len(labels) + 2))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"SIGNBRIDGE test confusion matrix (n={len(y)})")
    plt.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)

    print(report)
    print(f"accuracy={acc:.4f} macro_f1={f1:.4f} on {len(y)} test sequences")
    print("→ results/metrics.json, classification_report.txt, confusion_matrix.png")


if __name__ == "__main__":
    main()
