"""Bootstrap intervals for the saved text-to-sign back-translation.

Same 300 sentences, seed 3, and judge as training/eval_text2sign.py.
Writes per-sentence ranks and 1,000-resample intervals. No training.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from eval_text2sign import Generators, motion_stats, rank_of_truth  # noqa: E402
from evaluate_seq2seq import load_model  # noqa: E402
from seqdata import SplitData  # noqa: E402
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"
OUT = ROOT / "results" / "paper"
N_BOOT = 1000
BOOT_SEED = 20261018


def ci(values: np.ndarray, rng: np.random.Generator, kind: str) -> dict:
    x = np.asarray(values, dtype=np.float64)
    if kind == "top1":
        point = float((x == 1).mean())
        stats = np.empty(N_BOOT)
        for b in range(N_BOOT):
            s = x[rng.integers(0, len(x), len(x))]
            stats[b] = (s == 1).mean()
    elif kind == "top5":
        point = float((x <= 5).mean())
        stats = np.empty(N_BOOT)
        for b in range(N_BOOT):
            s = x[rng.integers(0, len(x), len(x))]
            stats[b] = (s <= 5).mean()
    elif kind == "median":
        point = float(np.median(x))
        stats = np.empty(N_BOOT)
        for b in range(N_BOOT):
            stats[b] = np.median(x[rng.integers(0, len(x), len(x))])
    else:
        point = float(x.mean())
        stats = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(axis=1)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"n": int(len(x)), "value": point, "lo": float(lo), "hi": float(hi)}


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    device = torch.device("cuda")
    s2t, _cfg, vocab, _ = load_model(MODELS / "signbridge_seq2seq_full.pt", device)
    test = SplitData(ROOT / "data" / "sequences_isign_full", "test")
    rng = np.random.default_rng(3)
    seen, picks = set(), []
    for i in rng.permutation(len(test)):
        k = normalise_text(test.text[i])
        if 3 <= len(k.split()) <= 12 and k not in seen and test.length(i) >= 8:
            seen.add(k)
            picks.append(int(i))
        if len(picks) >= 300:
            break
    texts = [test.text[i] for i in picks]
    ids = [vocab.encode(t) for t in texts]
    L = max(len(x) for x in ids)
    tgt = torch.full((len(ids), L), vocab.pad_idx, dtype=torch.long)
    for k, x in enumerate(ids):
        tgt[k, : len(x)] = torch.tensor(x)
    cand_in = tgt[:, :-1].to(device)
    cand_out = tgt[:, 1:].to(device)
    cand_pad = cand_in == vocab.pad_idx
    cand_in = cand_in.masked_fill(cand_pad, vocab.eos_idx)
    gens = Generators(type("A", (), {"t2m": "text2motion.pt", "old": "signbridge_text2pose.pt"})(), device, vocab)
    methods = {
        "real": lambda k: test.clip(picks[k]),
        "mismatched": lambda k: test.clip(picks[(k + 1) % len(picks)]),
        "frame_regression": lambda k: gens.old_model(texts[k]),
        "greedy": lambda k: gens.new(texts[k], greedy=True),
        "sampled": lambda k: gens.new(texts[k], greedy=False, seed=k),
    }
    saved = {}
    t0 = time.time()
    for name, fn in methods.items():
        ranks, travel = [], []
        for k in range(len(picks)):
            fr = fn(k)
            ranks.append(rank_of_truth(s2t, vocab, fr, cand_in, cand_out, cand_pad, k, device))
            travel.append(motion_stats(fr)[0])
            if k % 50 == 0:
                print(f"{name} {k}/300  {time.time() - t0:.0f}s", flush=True)
        saved[f"{name}_rank"] = np.asarray(ranks)
        saved[f"{name}_wrist"] = np.asarray(travel, dtype=np.float64)
        print(f"{name} top1 {(saved[f'{name}_rank'] == 1).mean():.3f}  {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "production_raw.npz", **saved)
    boot = np.random.default_rng(BOOT_SEED)
    report = {"n": 300, "bootstrap": N_BOOT, "seed": BOOT_SEED}
    for name in methods:
        report[name] = {
            "top1": ci(saved[f"{name}_rank"], boot, "top1"),
            "top5": ci(saved[f"{name}_rank"], boot, "top5"),
            "median_rank": ci(saved[f"{name}_rank"], boot, "median"),
            "wrist": ci(saved[f"{name}_wrist"], boot, "mean"),
        }
        m = report[name]
        print(f"{name} top1 {m['top1']['value']:.3f} [{m['top1']['lo']:.3f}, {m['top1']['hi']:.3f}] "
              f"median {m['median_rank']['value']:.1f} [{m['median_rank']['lo']:.1f}, {m['median_rank']['hi']:.1f}] "
              f"wrist {m['wrist']['value']:.3f} [{m['wrist']['lo']:.3f}, {m['wrist']['hi']:.3f}]", flush=True)
    (OUT / "production_ci.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'production_ci.json'}", flush=True)


if __name__ == "__main__":
    main()
