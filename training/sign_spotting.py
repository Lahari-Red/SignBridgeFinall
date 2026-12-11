"""Find a word's sign inside iSign sentence clips by cross-sentence contrast.

    python training/sign_spotting.py --validate          # INCLUDE words as ground truth
    python training/sign_spotting.py --words name,study   # spot new words

iSign labels whole sentences only. A sign that means "name" should recur in
clips whose sentence contains "name" and be rare in clips whose sentence does
not (multiple-instance "sign spotting", as used to mine BSL signs from
subtitled broadcasts). Every short window of the positive clips is embedded
on its own with the v5 encoder; a window's score is how closely it matches
some window of the *other* positive clips minus how closely it matches
windows of negative clips. The best window of each positive clip competes;
the one most similar to the other clips' best windows is the word's sign.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training"))

from sentence import SENTENCE  # noqa: E402
from vocab import normalise_text  # noqa: E402

LENGTHS = (8, 12, 16)   # 0.64-1.28 s at 12.5 fps
STRIDE = 3


@torch.no_grad()
def embed_windows(clips: list[np.ndarray]) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Unit embeddings of every window of every clip, plus (clip, start, length)."""
    model, dev = SENTENCE.open, SENTENCE.device
    wins, meta = [], []
    for ci, c in enumerate(clips):
        for L in LENGTHS:
            for s in range(0, max(1, len(c) - L + 1), STRIDE):
                w = c[s: s + L]
                if len(w) == L:
                    wins.append(w)
                    meta.append((ci, s, L))
    out = []
    for L in LENGTHS:
        idx = [k for k, m in enumerate(meta) if m[2] == L]
        for b in range(0, len(idx), 1024):
            chunk = idx[b: b + 1024]
            x = torch.from_numpy(np.stack([wins[k] for k in chunk]).astype(np.float32)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model.encode(x).float().mean(1)
            out.append((chunk, torch.nn.functional.normalize(e, dim=-1)))
    E = torch.zeros(len(wins), out[0][1].size(1), device=dev)
    for chunk, e in out:
        E[chunk] = e
    return E, meta


@torch.no_grad()
def max_sim_per_clip(Q: torch.Tensor, E: torch.Tensor, meta, n_clips: int, skip_clip=None) -> torch.Tensor:
    """(len(Q), n_clips): best cosine similarity of each query to each clip's windows."""
    clip_of = torch.tensor([m[0] for m in meta], device=Q.device)
    out = torch.full((len(Q), n_clips), -1.0, device=Q.device)
    for b in range(0, len(E), 8192):
        s = Q @ E[b: b + 8192].T
        c = clip_of[b: b + 8192]
        out.scatter_reduce_(1, c.expand(len(Q), -1), s, reduce="amax", include_self=True)
    if skip_clip is not None:
        out[torch.arange(len(Q)), skip_clip] = -1.0
    return out


def spot(word: str, rng, n_pos: int = 150, n_neg: int = 600):
    data = SENTENCE._split("train")
    texts = [normalise_text(t).split() for t in data.text]
    pos = [i for i, t in enumerate(texts) if word in t and 2 <= len(t) <= 14 and data.length(i) >= 10]
    neg_all = [i for i, t in enumerate(texts) if word not in t and 2 <= len(t) <= 14]
    if len(pos) < 8:
        return None
    pos = list(rng.choice(pos, min(n_pos, len(pos)), replace=False))
    neg = list(rng.choice(neg_all, n_neg, replace=False))
    pclips = [data.clip(int(i)) for i in pos]
    nclips = [data.clip(int(i)) for i in neg]
    Ep, mp = embed_windows(pclips)
    En, mn = embed_windows(nclips)
    clip_p = torch.tensor([m[0] for m in mp], device=Ep.device)
    # Score every positive window (in chunks): support among other positives vs negatives.
    scores = torch.empty(len(Ep), device=Ep.device)
    for b in range(0, len(Ep), 2048):
        q = Ep[b: b + 2048]
        sp = max_sim_per_clip(q, Ep, mp, len(pclips), skip_clip=clip_p[b: b + 2048])
        sn = max_sim_per_clip(q, En, mn, len(nclips))
        k = max(3, len(pclips) // 5)
        # top-k support: the sign need not appear in every clip (translations are loose)
        scores[b: b + 2048] = sp.topk(k, dim=1).values.mean(1) - sn.topk(k, dim=1).values.mean(1)
    # Best window per positive clip, then the medoid of those.
    best = []
    for ci in range(len(pclips)):
        m = (clip_p == ci).nonzero().flatten()
        if len(m):
            best.append(int(m[scores[m].argmax()]))
    B = Ep[best]
    cons = (B @ B.T).mean(1)
    top = best[int(cons.argmax())]
    ci, s, L = mp[top]
    return {"word": word, "positives": len(pclips), "segment": pclips[ci][s: s + L],
            "uid": data.uid[int(pos[ci])], "text": data.text[int(pos[ci])], "start": s, "length": L,
            "score": float(scores[top]), "consensus": float(cons.max()),
            "best_windows": [(data.uid[int(pos[mp[k][0]])], mp[k][1], mp[k][2]) for k in
                             [best[j] for j in torch.argsort(cons, descending=True)[:6].tolist()]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--words", default="")
    args = ap.parse_args()
    assert SENTENCE.load() and SENTENCE.open is not None
    rng = np.random.default_rng(0)
    if args.validate:
        from stitch_data import WordBank
        from word_cut_v5 import WORDS, embed
        bank = WordBank(ROOT / "data" / "include", ROOT / "data" / "sequences_isign_full")
        words = [w for w in WORDS if bank.clips["test"].get(w)]
        refs = np.stack([np.mean([embed(SENTENCE.open, c) for c in bank.clips["test"][w]], 0) for w in words])
        refs /= np.linalg.norm(refs, axis=1, keepdims=True)
        right, rows = 0, {}
        for w in words:
            r = spot(w, rng)
            if r is None:
                continue
            guess = words[int((refs @ embed(SENTENCE.open, r["segment"])).argmax())]
            right += guess == w
            rows[w] = guess
            print(f"  {w:10} -> nearest INCLUDE word: {guess:10} (score {r['score']:.3f}, consensus {r['consensus']:.2f})", flush=True)
        print(f"spotted sign matches INCLUDE's own word for {right}/{len(rows)} words "
              f"({right / max(len(rows), 1):.0%}); chance {1 / max(len(rows), 1):.0%}")
        (ROOT / "results" / "sign_spotting_validation.json").write_text(json.dumps(
            {"words": rows, "accuracy": right / max(len(rows), 1)}, indent=2))
    if args.words:
        out = {}
        for w in args.words.split(","):
            r = spot(w.strip(), rng)
            if r is None:
                print(f"  {w}: too few sentences")
                continue
            print(f"  {w:10} from {r['positives']} sentences: {r['uid']} frames {r['start']}-{r['start'] + r['length']} "
                  f"(score {r['score']:.3f}, consensus {r['consensus']:.2f})", flush=True)
            out[w] = {k: v for k, v in r.items() if k != "segment"}
            np.save(ROOT / "results" / f"spotted_{w.strip()}.npy", r["segment"])
        (ROOT / "results" / "sign_spotting_words.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
