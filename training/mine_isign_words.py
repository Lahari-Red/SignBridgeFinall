"""Mine extra word examples from iSign SENTENCE clips (Indian Sign Language).

iSign clips are labelled with an English sentence, not with word boundaries.
A trained stream-CTC model (or an ensemble) reads each training-split clip;
wherever it confidently emits a word that the sentence's English text also
contains, the frames around that word are cut out as a new training example.
This adds many new signers per word without any human labelling.

Only the iSign TRAIN split is read, and the held-out INCLUDE test signers are
never touched, so evaluation stays clean.

    python training/mine_isign_words.py --ckpt models/a.pt,models/b.pt --min-prob 0.85
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seqdata import SplitData  # noqa: E402
from stream_model import greedy_ctc, load_stream_model, reduce_features  # noqa: E402
from train_stream_ctc import alias_canon  # noqa: E402
from vocab import normalise_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "isign_mined" / "mined.npz"
BEFORE, AFTER = 15, 6      # frames kept before / after the CTC peak (12.5 fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="comma-separated checkpoints (averaged)")
    ap.add_argument("--min-prob", type=float, default=0.85)
    ap.add_argument("--per-word", type=int, default=40)
    ap.add_argument("--per-video", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=400)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    dev = torch.device("cuda")
    models = [load_stream_model(ROOT / p, dev) for p in a.ckpt.split(",")]
    vocab = models[0][1].vocab
    for m in models:
        m[0].eval()
    canon = alias_canon()
    sd = SplitData(ROOT / "data" / "sequences_isign_full", "train")
    print(f"iSign train clips: {len(sd)}", flush=True)

    # sentence clips only (single-word clips are already training data), sorted by length
    idx = []
    for i, t in enumerate(sd.text):
        norm = normalise_text(t)
        if norm and " " in norm and 8 <= sd.length(i) <= a.max_len:
            idx.append(i)
    idx.sort(key=sd.length)
    print(f"sentence clips to read: {len(idx)}", flush=True)

    found: dict[str, list] = defaultdict(list)
    B = 64
    with torch.no_grad():
        for b0 in range(0, len(idx), B):
            ids = idx[b0:b0 + B]
            clips = [sd.clip(i) for i in ids]
            red = [reduce_features(c) for c in clips]
            T = max(len(r) for r in red)
            X = np.zeros((len(red), T, red[0].shape[1]), np.float32)
            pad = np.ones((len(red), T), bool)
            for k, r in enumerate(red):
                X[k, :len(r)] = r
                pad[k, :len(r)] = False
            x = torch.from_numpy(X).to(dev)
            p = torch.from_numpy(pad).to(dev)
            lp = torch.stack([m[0](x, p).float().exp() for m in models]).mean(0).log().cpu().numpy()
            for k, i in enumerate(ids):
                L = lp[k, :len(red[k])]
                text = " " + normalise_text(sd.text[i]) + " "
                dec = greedy_ctc(L, vocab)
                peaks = [f for _, f, _ in dec]
                for j, (w, f, prob) in enumerate(dec):
                    if prob < a.min_prob:
                        continue
                    if f" {w} " not in text:
                        continue        # the English sentence must contain the word
                    lo = max(f - BEFORE, (peaks[j - 1] + f) // 2 + 1 if j else 0)
                    hi = min(f + AFTER + 1, (f + peaks[j + 1]) // 2 + 1 if j + 1 < len(peaks) else len(clips[k]))
                    if hi - lo < 6:
                        continue
                    found[canon.get(w, w)].append((prob, sd.uid[i].split("-")[0], clips[k][lo:hi].copy()))
            if (b0 // B) % 200 == 0:
                print(f"  {b0 + len(ids)}/{len(idx)} clips, words found {len(found)}, "
                      f"segments {sum(len(v) for v in found.values())}", flush=True)

    words, segs, offs, probs, vids = [], [], [0], [], []
    for w, items in sorted(found.items()):
        items.sort(key=lambda t: -t[0])
        per_vid: dict[str, int] = defaultdict(int)
        kept = 0
        for prob, vid, seg in items:
            if kept >= a.per_word or per_vid[vid] >= a.per_video:
                continue
            per_vid[vid] += 1
            kept += 1
            words.append(w); probs.append(prob); vids.append(vid)
            segs.append(seg); offs.append(offs[-1] + len(seg))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, feats=np.concatenate(segs).astype(np.float32), offsets=np.array(offs),
                        word=np.array(words), prob=np.array(probs, np.float32), video=np.array(vids))
    per = defaultdict(int)
    for w in words:
        per[w] += 1
    print(f"saved {len(words)} segments for {len(per)} words -> {a.out}")
    print("median per word:", int(np.median(list(per.values()))) if per else 0)


if __name__ == "__main__":
    main()
