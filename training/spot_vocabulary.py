"""Run sign spotting (training/sign_spotting.py) over a word list, resumably.

    python training/spot_vocabulary.py --words-file <one word per line>

Saves each spotted segment to results/spotted/<word>.npy and appends one JSON
line per word (score, consensus, source clip) to results/spotted/index.jsonl.
Words already in the index are skipped, so the run can be stopped and resumed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

import sign_spotting as S  # noqa: E402

OUT = ROOT / "results" / "spotted"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--words-file", required=True)
    ap.add_argument("--n-pos", type=int, default=100)
    ap.add_argument("--n-neg", type=int, default=400)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index = OUT / "index.jsonl"
    done = set()
    if index.exists():
        done = {json.loads(line)["word"] for line in index.read_text(encoding="utf-8").splitlines() if line.strip()}
    words = [w.strip() for w in Path(args.words_file).read_text(encoding="utf-8").splitlines() if w.strip()]
    assert S.SENTENCE.load() and S.SENTENCE.open is not None
    rng = np.random.default_rng(0)
    t0, n = time.time(), 0
    for w in words:
        if w in done:
            continue
        r = S.spot(w, rng, n_pos=args.n_pos, n_neg=args.n_neg)
        rec = {"word": w, "ok": r is not None}
        if r is not None:
            np.save(OUT / f"{w}.npy", r["segment"].astype(np.float16))
            rec.update({k: r[k] for k in ("positives", "uid", "text", "start", "length", "score", "consensus")})
            rec["best_windows"] = r["best_windows"]
        with open(index, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        n += 1
        if n % 25 == 0:
            print(f"{n} words in {time.time() - t0:.0f}s", flush=True)
    print("SPOTTING DONE", flush=True)


if __name__ == "__main__":
    main()
