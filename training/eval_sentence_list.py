"""Closed-set sign -> text accuracy on the backend sentence list (CUDA only).

    python training/eval_sentence_list.py

Every held-out iSign clip (val + test splits, never seen in training) whose
sentence is in backend/sentences.txt is scored against the whole list.
The margin threshold is tuned on val and reported on test, for two inputs:
  full        body + hands, as the model was trained
  hands-only  body zeroed — what a hands-only landmark stream provides
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training"))

from sentence import ISIGN_DIR, SENTENCE  # noqa: E402
from seqdata import BODY_DIM, SplitData  # noqa: E402

THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]


def collect(split: str, hands_only: bool):
    data = SplitData(ISIGN_DIR, split)
    idx = {k: i for i, k in enumerate(SENTENCE.keys)}
    rows = []
    for k in SENTENCE.keys:
        for s, i in SENTENCE.clips[k]:
            if s != split:
                continue
            feats = data.clip(i)
            if hands_only:
                feats = feats.copy()
                feats[:, :BODY_DIM] = 0
            scores = SENTENCE.score(feats)
            order = np.argsort(-scores)
            rows.append({"true": idx[k], "pred": int(order[0]),
                         "margin": float(scores[order[0]] - scores[order[1]])})
    return rows


def at(rows, th):
    acc = [r for r in rows if r["margin"] >= th]
    right = sum(r["pred"] == r["true"] for r in acc)
    n = len(rows)
    return {"threshold": th, "accepted": len(acc) / n, "rejected": 1 - len(acc) / n,
            "precision": right / len(acc) if acc else 1.0,
            "wrong_of_all": (len(acc) - right) / n, "correct_of_all": right / n}


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    assert SENTENCE.load(), SENTENCE.error
    n_list = len(SENTENCE.sentences)
    no_heldout = [s for s, k in zip(SENTENCE.sentences, SENTENCE.keys)
                  if not any(sp != "train" for sp, _ in SENTENCE.clips[k])]
    print(f"{n_list} sentences in list; {len(no_heldout)} have no held-out clip: {no_heldout}")

    report = {}
    for cond in ("full", "hands-only"):
        val = collect("val", cond == "hands-only")
        test = collect("test", cond == "hands-only")
        top1 = np.mean([r["pred"] == r["true"] for r in test])
        # Smallest threshold keeping wrong answers <= 2% of val clips (fallback: best precision).
        cands = [at(val, t) for t in THRESHOLDS]
        ok = [c for c in cands if c["wrong_of_all"] <= 0.02]
        chosen = (ok[0] if ok else max(cands, key=lambda c: c["precision"]))["threshold"]
        print(f"\n== {cond}: val {len(val)} clips, test {len(test)} clips")
        print(f"   test top-1 accuracy (no rejection): {top1:.1%}")
        print("   threshold | val wrong | test accepted | test precision | test wrong(all) | test rejected")
        for t in THRESHOLDS:
            v, s = at(val, t), at(test, t)
            mark = "  <- chosen" if t == chosen else ""
            print(f"   {t:9.1f} | {v['wrong_of_all']:9.1%} | {s['accepted']:13.1%} | "
                  f"{s['precision']:14.1%} | {s['wrong_of_all']:15.1%} | {s['rejected']:13.1%}{mark}")
        wrong = [r for r in test if r["pred"] != r["true"] and r["margin"] >= chosen]
        for r in wrong[:10]:
            print(f"   wrong: '{SENTENCE.sentences[r['true']]}' -> '{SENTENCE.sentences[r['pred']]}' "
                  f"(margin {r['margin']:.2f})")
        report[cond] = {"val_clips": len(val), "test_clips": len(test), "test_top1": float(top1),
                        "chosen_threshold": chosen, "test_at_chosen": at(test, chosen),
                        "sweep_test": [at(test, t) for t in THRESHOLDS]}
    out = ROOT / "results" / "sentence_list_metrics.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
