"""Cut single-word signs out of iSign sentence clips (CUDA only).

iSign labels whole clips with whole sentences, never with word timings. The
sign->text model's CTC head scores every frame against every subword, so a
forced alignment of the known sentence against those scores gives a rough
frame span for each word. One cut is noisy; the same word cut from many
sentences by many signers should agree when the cut is right, so the medoid
(the cut most similar to all the others, by DTW) is kept as the word's sign.

    python training/word_segments.py --validate      # measure the method first

Validation cuts words that iSign ALSO has as isolated clips (never used for
the cuts) and checks whether each cut is closest to its own word's isolated
clips among all test words — against chance, and against a naive cut placed
by word position alone.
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

from sentence import SENTENCE, _trim_active  # noqa: E402
from seqdata import BODY_DIM, HAND_DIM  # noqa: E402
from vocab import normalise_text  # noqa: E402

PAD = 2
MAX_SENT_WORDS = 12
P_L_WRIST, P_R_WRIST = 15, 16


def descriptor(seg: np.ndarray) -> np.ndarray:
    """Per-frame shape used for comparing signs: wrist positions + hand shapes."""
    body = seg[:, :BODY_DIM].reshape(-1, 33, 3)
    wrists = body[:, [P_L_WRIST, P_R_WRIST], :2].reshape(len(seg), -1)
    hands = seg[:, BODY_DIM:]
    return np.concatenate([wrists * 2.0, hands * 0.5], axis=1).astype(np.float32)


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        row = cost[i - 1]
        prev = acc[i - 1]
        cur = acc[i]
        for j in range(1, m + 1):
            cur[j] = row[j - 1] + min(prev[j], prev[j - 1], cur[j - 1])
    return float(acc[n, m] / (n + m))


def word_piece_span(sentence: str, word: str):
    """(first, last) SentencePiece index of `word`'s first occurrence, or None."""
    sp = SENTENCE.vocab.sp
    ids = sp.encode(normalise_text(sentence))
    pieces = [sp.id_to_piece(i) for i in ids]
    words, spans = [], []
    for k, p in enumerate(pieces):
        if p.startswith("▁") or not spans:
            words.append(p.lstrip("▁"))
            spans.append([k, k])
        else:
            words[-1] += p
            spans[-1][1] = k
    for w, (a, b) in zip(words, spans):
        if w == word:
            return ids, a, b
    return None


@torch.no_grad()
def ctc_cut(feats: np.ndarray, sentence: str, word: str) -> np.ndarray | None:
    from torchaudio.functional import forced_align, merge_tokens

    found = word_piece_span(sentence, word)
    if found is None:
        return None
    ids, a, b = found
    src = torch.from_numpy(np.ascontiguousarray(feats[None])).to(SENTENCE.device)
    logp = SENTENCE.s2t.ctc_proj(SENTENCE.s2t.encode(src)).float().log_softmax(-1)
    if logp.size(1) < 2 * len(ids) + 1:
        return None
    targets = torch.tensor([ids], dtype=torch.int32, device=logp.device)
    ali, scores = forced_align(logp, targets, blank=SENTENCE.vocab.pad_idx)
    spans = merge_tokens(ali[0], scores[0].exp())
    if len(spans) != len(ids):
        return None
    s, e = spans[a].start, spans[b].end
    seg = feats[max(0, s - PAD): min(len(feats), e + PAD)]
    return seg if len(seg) >= 4 else None


def naive_cut(feats: np.ndarray, sentence: str, word: str) -> np.ndarray | None:
    """Baseline: assume every word takes an equal share of the clip."""
    words = normalise_text(sentence).split()
    if word not in words:
        return None
    k, n = words.index(word), len(words)
    s, e = int(len(feats) * k / n), int(len(feats) * (k + 1) / n)
    seg = feats[max(0, s - PAD): min(len(feats), e + PAD)]
    return seg if len(seg) >= 4 else None


def sentence_clips(word: str, limit: int):
    """Training-split sentence clips (3+ words) containing `word`."""
    data = SENTENCE._split("train")
    out = []
    for i, t in enumerate(data.text):
        w = normalise_text(t).split()
        if 3 <= len(w) <= MAX_SENT_WORDS and word in w:
            out.append((i, t))
            if len(out) >= limit:
                break
    return data, out


def medoid(segs: list[np.ndarray]) -> tuple[int, float]:
    """Index of the cut most similar to all others, and its mean distance."""
    descs = [descriptor(s) for s in segs]
    n = len(descs)
    d = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = dtw(descs[i], descs[j])
    mean = d.sum(1) / max(n - 1, 1)
    k = int(mean.argmin())
    return k, float(mean[k])


def extract(word: str, method: str = "ctc", limit: int = 40):
    """(medoid segment, number of cuts, medoid mean distance), or None."""
    data, clips = sentence_clips(word, limit)
    cut = ctc_cut if method == "ctc" else naive_cut
    segs = []
    for i, t in clips:
        seg = cut(data.clip(i), t, word)
        if seg is not None:
            segs.append(seg)
    if len(segs) < 5:
        return None
    k, spread = medoid(segs)
    return segs[k], len(segs), spread


def isolated_refs(word: str, limit: int = 8) -> list[np.ndarray]:
    refs = []
    for split, i in SENTENCE.word_clips.get(word, [])[:limit]:
        refs.append(descriptor(_trim_active(SENTENCE._split(split).clip(i))))
    return refs


def validate(words: list[str]) -> dict:
    refs = {w: isolated_refs(w) for w in words}
    words = [w for w in words if len(refs[w]) >= 2]
    report = {"words": words, "chance": 1.0 / len(words)}
    rng = np.random.default_rng(0)
    for method in ("ctc", "naive", "random"):
        cuts = {}
        for w in words:
            if method == "random":
                data = SENTENCE._split("train")
                i = int(rng.integers(len(data)))
                c = data.clip(i)
                L = min(len(c), 15)
                s = int(rng.integers(0, max(1, len(c) - L)))
                cuts[w] = c[s: s + L]
            else:
                r = extract(w, method)
                if r is not None:
                    cuts[w] = r[0]
        correct, rows = 0, {}
        for w, seg in cuts.items():
            desc = descriptor(seg)
            dist = {v: float(np.mean([dtw(desc, r) for r in refs[v]])) for v in words}
            ranked = sorted(dist, key=dist.get)
            rows[w] = {"best": ranked[0], "rank_of_true": ranked.index(w) + 1}
            correct += ranked[0] == w
        report[method] = {"top1": correct / max(len(cuts), 1), "n": len(cuts),
                          "mean_rank": float(np.mean([r["rank_of_true"] for r in rows.values()])),
                          "per_word": rows}
        print(f"{method:6}: top-1 {report[method]['top1']:.0%} of {len(cuts)} words "
              f"(chance {report['chance']:.0%}), mean rank of true word "
              f"{report[method]['mean_rank']:.1f} / {len(words)}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--words", default="teacher,school,happy,mother,doctor,friend,today,book,"
                                        "water,time,night,day,sorry,please,where,what,why,"
                                        "tomorrow,yesterday,go")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    assert SENTENCE.load(), SENTENCE.error
    if args.validate:
        report = validate(args.words.split(","))
        out = ROOT / "results" / "word_segments_validation.json"
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
