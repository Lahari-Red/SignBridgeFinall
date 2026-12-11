"""Regenerate the paper tables from the saved checkpoints.

    python training/reproduce_tables.py

Task 1 reuses results/paper/task1_raw/<checkpoint>.npz when those files
already exist, and decodes again only for a checkpoint whose file is
missing. Pass --rerun to decode every checkpoint again.

The bootstrap seed, beam width, and held-out sets are fixed in
training/paper_task1_ablation.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

import paper_task1_ablation as task1  # noqa: E402


def task1_tables(rerun: bool) -> None:
    if rerun:
        for path in task1.RAW.glob("*.npz"):
            path.unlink()
    missing = [tag for tag, _fn, _ing in task1.CHECKPOINTS if not (task1.RAW / f"{tag}.npz").is_file()]
    if missing:
        task1.main()
    else:
        import numpy as np

        rng = np.random.default_rng(task1.BOOT_SEED)
        rows = [task1.summarise(tag, ingredient, rng) for tag, _fn, ingredient in task1.CHECKPOINTS]
        task1.write_tables(rows)
    src = task1.OUT / "task1_ablation.md"
    (task1.OUT / "tables.md").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {task1.OUT / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rerun", action="store_true",
                    help="Delete saved per-example arrays and decode every checkpoint again")
    args = ap.parse_args()
    task1.OUT.mkdir(parents=True, exist_ok=True)
    task1_tables(args.rerun)


if __name__ == "__main__":
    main()
