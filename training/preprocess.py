"""Build train/val/test splits from recorded sequences.

    python training/preprocess.py

Splits are stratified by class and grouped so that sequences from the same
recording session cannot straddle train and test — otherwise near-duplicate
takes leak across the split and the reported accuracy is inflated.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from features import FEATURE_DIM, SEQUENCE_LENGTH

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEQ = ROOT / "data" / "sequences"
MODELS = ROOT / "models"

VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 17


def main() -> None:
    if not RAW.is_dir() or not any(RAW.iterdir()):
        raise SystemExit(
            "No recorded data in data/raw/.\n"
            "Run: python training/collect_data.py --signs HELLO YES NO HELP THANK_YOU NEUTRAL"
        )

    labels = sorted(d.name for d in RAW.iterdir() if d.is_dir() and any(d.glob("*.npy")))
    if len(labels) < 2:
        raise SystemExit(f"Need at least 2 classes with data; found {labels}.")

    rng = np.random.default_rng(SEED)
    X: dict[str, list] = {"train": [], "val": [], "test": []}
    y: dict[str, list] = {"train": [], "val": [], "test": []}
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    sessions: set[str] = set()

    for idx, label in enumerate(labels):
        files = sorted((RAW / label).glob("*.npy"))
        # Group by recording session so takes from one sitting stay together.
        by_session: dict[str, list[Path]] = defaultdict(list)
        for f in files:
            by_session[f.stem.split("_")[0]].append(f)
        sessions |= set(by_session)

        groups = sorted(by_session)
        rng.shuffle(groups)
        # With a single session we cannot group-split; fall back to a
        # sequence-level split and record that fact in the metadata.
        if len(groups) == 1:
            items = files[:]
            rng.shuffle(items)
            n = len(items)
            n_test = max(1, int(round(n * TEST_FRACTION)))
            n_val = max(1, int(round(n * VAL_FRACTION)))
            parts = {"test": items[:n_test], "val": items[n_test : n_test + n_val],
                     "train": items[n_test + n_val :]}
        else:
            n = len(groups)
            n_test = max(1, int(round(n * TEST_FRACTION)))
            n_val = max(1, int(round(n * VAL_FRACTION)))
            parts = {
                "test": [f for g in groups[:n_test] for f in by_session[g]],
                "val": [f for g in groups[n_test : n_test + n_val] for f in by_session[g]],
                "train": [f for g in groups[n_test + n_val :] for f in by_session[g]],
            }

        for split, items in parts.items():
            for f in items:
                arr = np.load(f).astype(np.float32)
                if arr.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
                    print(f"  skipping {f.name}: shape {arr.shape}")
                    continue
                X[split].append(arr)
                y[split].append(idx)
                counts[label][split] += 1

    SEQ.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        if not X[split]:
            raise SystemExit(f"Split '{split}' is empty — record more sequences.")
        np.savez_compressed(SEQ / f"{split}.npz",
                            X=np.stack(X[split]), y=np.array(y[split], dtype=np.int64))

    (MODELS / "label_map.json").write_text(
        json.dumps({"labels": labels}, indent=2) + "\n"
    )
    (SEQ / "dataset_card.json").write_text(json.dumps({
        "labels": labels,
        "counts": {k: dict(v) for k, v in counts.items()},
        "sessions": sorted(sessions),
        "num_sessions": len(sessions),
        "split_strategy": "grouped-by-session" if len(sessions) > 1 else "sequence-level (single session)",
        "caveat": (
            "Single-signer development dataset. Accuracy figures describe this "
            "recording setup only and are not a generalisation claim."
        ),
    }, indent=2) + "\n")

    print(f"labels: {labels}")
    for split in ("train", "val", "test"):
        print(f"  {split:5} {len(X[split]):4} sequences")
    print(f"sessions: {len(sessions)} → split strategy: "
          f"{'grouped-by-session' if len(sessions) > 1 else 'sequence-level (single session)'}")


if __name__ == "__main__":
    main()
