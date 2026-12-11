"""Pick the confidence cut-off for open (free) sign->text recognition (CUDA only).

    python training/calibrate_open.py --checkpoint signbridge_seq2seq_v5.pt

Confidence = mean per-token log-probability of the beam-search winner. For
held-out clips from three sources — unseen INCLUDE signers (random 1-4 word
sequences), iSign validation sentences, and held-out clips of the app's
reviewed sentence list — an answer counts as correct only if it matches the
reference exactly. Reports, per cut-off, how often each source is answered
and how often those answers are right; picks the lowest cut-off whose
answers are >= --precision correct over all sources pooled.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "backend"))

from evaluate_seq2seq import batch_clips, load_model  # noqa: E402
from seqdata import SplitData  # noqa: E402
from stitch_data import WordBank, stitch  # noqa: E402
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"


@torch.no_grad()
def decode(model, cfg, vocab, clips, device):
    hyps, confs = [], []
    for i in range(0, len(clips), 64):
        src, mask = batch_clips(clips[i: i + 64], device)
        out, c = model.beam_decode(src, vocab.bos_idx, vocab.eos_idx, beam=5,
                                   max_len=cfg.max_tgt_len, src_key_padding_mask=mask,
                                   return_scores=True)
        hyps += [normalise_text(vocab.decode(o)) for o in out]
        confs += c
    return hyps, np.array(confs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="signbridge_seq2seq_v5.pt")
    ap.add_argument("--precision", type=float, default=0.9)
    ap.add_argument("--n", type=int, default=1500)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    device = torch.device("cuda")
    model, cfg, vocab, _ = load_model(MODELS / args.checkpoint, device)
    data_dir = ROOT / "data" / "sequences_isign_full"

    sources = {}
    bank = WordBank(ROOT / "data" / "include", data_dir)
    pool = [w for w, s in bank.source.items() if s == "include" and bank.clips["test"].get(w) and " " not in w]
    rng = np.random.default_rng(11)
    clips, refs = [], []
    for _ in range(args.n):
        ws = [pool[i] for i in rng.choice(len(pool), int(rng.integers(1, 5)), replace=False)]
        clips.append(stitch([bank.clips["test"][w][rng.integers(len(bank.clips["test"][w]))] for w in ws], rng))
        refs.append(" ".join(ws))
    sources["INCLUDE unseen signers"] = (clips, refs)

    val = SplitData(data_dir, "val")
    idx = rng.choice(len(val), args.n, replace=False)
    sources["iSign validation"] = ([val.clip(int(i)) for i in idx], [normalise_text(val.text[int(i)]) for i in idx])

    from sentence import load_sentence_list
    keys = {normalise_text(s) for s in load_sentence_list()}
    test = SplitData(data_dir, "test")
    sel = [i for i, t in enumerate(test.text) if normalise_text(t) in keys]
    sources["reviewed sentences"] = ([test.clip(i) for i in sel], [normalise_text(test.text[i]) for i in sel])

    results = {}
    for name, (c, r) in sources.items():
        h, conf = decode(model, cfg, vocab, c, device)
        results[name] = (np.array([a == b for a, b in zip(h, r)]), conf, h, r)
        print(f"{name}: {len(c)} clips, exact without cut-off {results[name][0].mean():.1%}", flush=True)

    allc = np.concatenate([v[1] for v in results.values()])
    allok = np.concatenate([v[0] for v in results.values()])
    cands = np.quantile(allc, np.linspace(0, 0.995, 200))
    chosen = None
    for t in cands:
        m = allc >= t
        if m.sum() >= 20 and allok[m].mean() >= args.precision:
            chosen = float(t)
            break
    report = {"checkpoint": args.checkpoint, "precision_target": args.precision, "threshold": chosen}
    print(f"\nchosen cut-off: {chosen}  (mean token log-prob; per-token probability "
          f"{np.exp(chosen) if chosen is not None else float('nan'):.3f})")
    print("cut-off | " + " | ".join(f"{n}: answered / right" for n in results))
    for t in sorted(set([chosen] if chosen is not None else []) | set(np.quantile(allc, [0.5, 0.7, 0.8, 0.9, 0.95]).tolist())):
        row = []
        for name, (ok, conf, _, _) in results.items():
            m = conf >= t
            row.append(f"{m.mean():6.1%} / {ok[m].mean() if m.any() else float('nan'):6.1%}")
        print(f"{t:7.3f} | " + " | ".join(row) + ("   <- chosen" if t == chosen else ""))
    if chosen is not None:
        for name, (ok, conf, h, r) in results.items():
            m = conf >= chosen
            report[name] = {"answered": float(m.mean()), "right_when_answered": float(ok[m].mean()) if m.any() else None,
                            "examples": [{"hyp": a, "ref": b} for a, b, keep in zip(h, r, m) if keep][:8]}
            shown = [f"{a!r}<-{b!r}" for a, b, keep in zip(h, r, m) if keep][:3]
            print(f"  {name}: e.g. " + "; ".join(shown))
    out = ROOT / "results" / f"open_calibration_{Path(args.checkpoint).stem}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
