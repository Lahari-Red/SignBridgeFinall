"""Paired bootstrap of the iSign-test BLEU difference, v6 minus v5.

Uses the hypotheses already stored in results/paper/task1_raw/. No decoding.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sacrebleu

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "paper" / "task1_raw"
N_BOOT = 1000
SEED = 20261018


def main() -> None:
    v5 = np.load(RAW / "v5.npz", allow_pickle=True)
    v6 = np.load(RAW / "v6.npz", allow_pickle=True)
    r5 = [str(x) for x in v5["isign_ref"]]
    r6 = [str(x) for x in v6["isign_ref"]]
    if r5 != r6:
        raise SystemExit("v5 and v6 references differ; refusing to pair them.")
    h5 = [str(x) for x in v5["isign_hyp"]]
    h6 = [str(x) for x in v6["isign_hyp"]]
    n = len(r5)
    point = sacrebleu.corpus_bleu(h6, [r5]).score - sacrebleu.corpus_bleu(h5, [r5]).score
    rng = np.random.default_rng(SEED)
    diffs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        ix = rng.integers(0, n, n)
        refs = [r5[i] for i in ix]
        diffs[b] = (sacrebleu.corpus_bleu([h6[i] for i in ix], [refs]).score
                    - sacrebleu.corpus_bleu([h5[i] for i in ix], [refs]).score)
        if b % 100 == 0:
            print(f"paired BLEU {b}/{N_BOOT}", flush=True)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    out = {
        "n": n, "resamples": N_BOOT, "seed": SEED,
        "bleu_v6_minus_v5": {"value": float(point), "lo": float(lo), "hi": float(hi)},
    }
    path = ROOT / "results" / "paper" / "paired_bleu.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"v6 - v5 BLEU {point:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
