"""Train the sign classifier on recorded sequences.

    python training/train.py [--epochs 120]

Writes models/signbridge_lstm.pt. Selection is on validation loss; the test
split is never touched here — evaluate.py owns it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import SignLSTM

ROOT = Path(__file__).resolve().parent.parent
SEQ = ROOT / "data" / "sequences"
MODELS = ROOT / "models"


def load(split: str):
    path = SEQ / f"{split}.npz"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run: python training/preprocess.py")
    d = np.load(path)
    return torch.from_numpy(d["X"]), torch.from_numpy(d["y"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    torch.manual_seed(17)
    labels = json.loads((MODELS / "label_map.json").read_text())["labels"]

    Xtr, ytr = load("train")
    Xva, yva = load("val")
    train_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(TensorDataset(Xva, yva), batch_size=args.batch_size)

    model = SignLSTM(len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()

    best = float("inf")
    best_epoch = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(Xtr)

        model.eval()
        va_loss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                out = model(xb)
                va_loss += lossf(out, yb).item() * len(xb)
                correct += int((out.argmax(1) == yb).sum())
        va_loss /= len(Xva)
        va_acc = correct / len(Xva)
        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "val_loss": va_loss, "val_acc": va_acc})

        if va_loss < best - 1e-4:
            best, best_epoch = va_loss, epoch
            MODELS.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "labels": labels,
                        "epoch": epoch, "val_loss": va_loss, "val_acc": va_acc},
                       MODELS / "signbridge_lstm.pt")
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3}  train {tr_loss:.4f}  val {va_loss:.4f}  val_acc {va_acc:.3f}")
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (no val improvement for {args.patience})")
            break

    (MODELS / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"\nbest epoch {best_epoch}, val loss {best:.4f} → models/signbridge_lstm.pt")
    print("Next: python training/evaluate.py")


if __name__ == "__main__":
    main()
