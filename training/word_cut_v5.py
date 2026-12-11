"""Can the v5 model find a single word inside iSign sentence clips? (CUDA only)

    python training/word_cut_v5.py

For words that INCLUDE also has, the word is cut out of up to 40 iSign
sentences using v5's CTC forced alignment, and the cut most similar to the
others (medoid, by v5 encoder embedding) is kept. It is then compared with
INCLUDE's clips of every test word (held-out signers, mean embedding per
word): a correct cut should be nearest to its own word. Random segments of
sentence clips give the chance level.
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

from sentence import SENTENCE  # noqa: E402
from stitch_data import WordBank  # noqa: E402
from vocab import normalise_text  # noqa: E402

WORDS = ["teacher", "school", "mother", "doctor", "happy", "water", "book", "friend", "today",
         "time", "father", "police", "money", "family", "house", "city", "night", "morning",
         "hospital", "market", "sad", "rich", "poor", "court"]


@torch.no_grad()
def embed(model, clip: np.ndarray) -> np.ndarray:
    src = torch.from_numpy(np.ascontiguousarray(clip[None], np.float32)).to(SENTENCE.device)
    e = model.encode(src)[0].mean(0).float()
    return (e / e.norm()).cpu().numpy()


@torch.no_grad()
def cut(model, feats, sentence, word, pad=1):
    from torchaudio.functional import forced_align, merge_tokens

    sp = SENTENCE.vocab.sp
    ids = sp.encode(normalise_text(sentence))
    pieces = [sp.id_to_piece(i) for i in ids]
    spans, words = [], []
    for k, p in enumerate(pieces):
        if p.startswith("▁") or not spans:
            words.append(p.lstrip("▁"))
            spans.append([k, k])
        else:
            words[-1] += p
            spans[-1][1] = k
    if word not in words:
        return None
    a, b = spans[words.index(word)]
    src = torch.from_numpy(np.ascontiguousarray(feats[None], np.float32)).to(SENTENCE.device)
    logp = model.ctc_proj(model.encode(src)).float().log_softmax(-1)
    if logp.size(1) < 2 * len(ids) + 1:
        return None
    ali, sc = forced_align(logp, torch.tensor([ids], dtype=torch.int32, device=logp.device),
                           blank=SENTENCE.vocab.pad_idx)
    tok = merge_tokens(ali[0], sc[0].exp())
    if len(tok) != len(ids):
        return None
    # CTC fires one-frame spikes, so a word spans from halfway after the
    # previous word's spike to halfway before the next word's.
    s = (tok[a - 1].end + tok[a].start) // 2 if a > 0 else max(0, tok[a].start - 3)
    e = (tok[b].end + tok[b + 1].start) // 2 if b + 1 < len(tok) else min(len(feats), tok[b].end + 3)
    seg = feats[max(0, s - pad): min(len(feats), e + pad)]
    return seg if len(seg) >= 4 else None


def main() -> None:
    assert SENTENCE.load(), SENTENCE.error
    bank = WordBank(ROOT / "data" / "include", ROOT / "data" / "sequences_isign_full")
    words = [w for w in WORDS if bank.clips["test"].get(w)]
    data = SENTENCE._split("train")
    texts = [normalise_text(t).split() for t in data.text]
    rng = np.random.default_rng(0)
    report = {}
    for name, model in (("v5 (INCLUDE + iSign)", SENTENCE.open), ("v1 (iSign only)", SENTENCE.s2t)):
        refs = {w: np.mean([embed(model, c) for c in bank.clips["test"][w]], 0) for w in words}
        ref_mat = np.stack([refs[w] / np.linalg.norm(refs[w]) for w in words])
        right = rand_right = 0
        rows = {}
        for w in words:
            idx = [i for i, t in enumerate(texts) if w in t and 3 <= len(t) <= 14][:40]
            segs = [s for s in (cut(model, data.clip(i), data.text[i], w) for i in idx) if s is not None]
            if len(segs) < 5:
                continue
            E = np.stack([embed(model, s) for s in segs])
            med = E[int((E @ E.T).sum(1).argmax())]
            guess = words[int((ref_mat @ med).argmax())]
            right += guess == w
            j = int(rng.integers(len(data)))
            c = data.clip(j)
            L = min(len(c), max(4, len(segs[0])))
            st = int(rng.integers(0, max(1, len(c) - L)))
            rand_right += words[int((ref_mat @ embed(model, c[st: st + L])).argmax())] == w
            rows[w] = {"cuts": len(segs), "nearest_include_word": guess}
        n = len(rows)
        report[name] = {"words": n, "cut_matches_include": right / max(n, 1),
                        "random_segment_matches": rand_right / max(n, 1), "per_word": rows}
        print(f"{name}: iSign cut is nearest to INCLUDE's own word for {right}/{n} words "
              f"({right / max(n, 1):.0%}); random segments {rand_right}/{n}; chance {1 / max(n, 1):.0%}")
        print("   " + ", ".join(f"{w}->{r['nearest_include_word']}" for w, r in rows.items()))
    (ROOT / "results" / "word_cut_v5.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
