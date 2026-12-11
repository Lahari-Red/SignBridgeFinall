"""How a checkpoint copes with what a live learner does and dataset signers do
not (CUDA only). Written to results/robustness_<checkpoint>.json.

    python training/eval_robustness.py --checkpoint signbridge_seq2seq_v5.pt

Every held-out INCLUDE clip (unseen signers) is decoded freely under:
  clean          as recorded
  rest_0.5s      hands held still for 0.5 s before and after the sign
  rest_1.5s      the same with 1.5 s
  slow_2x        signed at half speed
  fast_0.5x      signed at double speed
  hold_mid       a pose held for ~0.6 s in the middle of the sign
and 300 two-to-three-word stitched sentences with long pauses between words
and 1 s of rest at both ends ("sentence_paused").

For each condition: exact-word accuracy, the share that passes the live
single-word gate (score >= --word-gate), and the share spoken *and* right.
Also writes per-word clean accuracy so the practice list can be chosen from
words the model actually knows.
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

from evaluate_seq2seq import batch_clips, load_model  # noqa: E402
from stitch_data import WordBank, resample, transition  # noqa: E402
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"
FPS = 12.5


def hold(frame: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    present = (np.abs(frame) > 0).astype(np.float32)
    return frame[None] + rng.normal(0, 0.01, (n, len(frame))).astype(np.float32) * present


def rest_pad(c: np.ndarray, secs: float, rng: np.random.Generator) -> np.ndarray:
    n = int(round(secs * FPS))
    return np.concatenate([hold(c[0], n, rng), c, hold(c[-1], n, rng)])[:240]


def hold_mid(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = len(c) // 2
    return np.concatenate([c[:k], hold(c[k], 8, rng), c[k:]])[:240]


def paused_sentence(clips: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    parts = []
    for c in clips:
        if parts:
            parts.append(transition(parts[-1][-1], c[0], 4))
            parts.append(hold(c[0], int(rng.integers(6, 13)), rng))  # ~0.5-1 s pause
        parts.append(c)
    out = np.concatenate(parts)
    return rest_pad(out, 1.0, rng)


@torch.no_grad()
def decode(model, cfg, vocab, clips, device):
    hyps, scores = [], []
    for i in range(0, len(clips), 48):
        src, mask = batch_clips(clips[i: i + 48], device)
        ids, conf = model.beam_decode(src, vocab.bos_idx, vocab.eos_idx, beam=5,
                                      max_len=cfg.max_tgt_len, src_key_padding_mask=mask,
                                      return_scores=True)
        hyps += [normalise_text(vocab.decode(x)) for x in ids]
        scores += [float(s) for s in conf]
    return hyps, scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--include-dir", default=str(ROOT / "data" / "include"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--word-gate", type=float, default=-0.25,
                    help="Live single-word gate (backend/sentence.py WORD_CONF_THRESHOLD)")
    ap.add_argument("--sentences", type=int, default=300)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    device = torch.device("cuda")
    model, cfg, vocab, _ = load_model(MODELS / args.checkpoint, device)
    bank = WordBank(Path(args.include_dir), Path(args.data_dir))
    rng = np.random.default_rng(11)

    words = sorted(w for w, s in bank.source.items() if s == "include")
    clips, truth = [], []
    for w in words:
        for c in bank.clips["test"].get(w, []):
            clips.append(c)
            truth.append(w)

    conditions = {
        "clean": clips,
        "rest_0.5s": [rest_pad(c, 0.5, rng) for c in clips],
        "rest_1.5s": [rest_pad(c, 1.5, rng) for c in clips],
        "slow_2x": [resample(c, 2.0)[:240] for c in clips],
        "fast_0.5x": [resample(c, 0.5) for c in clips],
        "hold_mid": [hold_mid(c, rng) for c in clips],
    }
    report: dict = {"checkpoint": args.checkpoint, "include_test_clips": len(clips),
                    "word_gate": args.word_gate, "conditions": {}}
    per_word: dict[str, list[int]] = {w: [] for w in words}
    for name, cs in conditions.items():
        hyp, sc = decode(model, cfg, vocab, cs, device)
        right = np.array([h == t for h, t in zip(hyp, truth)])
        passed = np.array([s >= args.word_gate for s in sc])
        report["conditions"][name] = {
            "accuracy": float(right.mean()),
            "gate_pass": float(passed.mean()),
            "spoken_and_right": float((right & passed).mean()),
            "right_of_spoken": float(right[passed].mean()) if passed.any() else None,
        }
        if name == "clean":
            for h, t in zip(hyp, truth):
                per_word[t].append(int(h == t))
        r = report["conditions"][name]
        print(f"{name:12} right {r['accuracy']:.1%}  passes gate {r['gate_pass']:.1%}  "
              f"spoken and right {r['spoken_and_right']:.1%}", flush=True)

    pool = [w for w in words if bank.clips["test"].get(w) and " " not in w]
    seqs = []
    for _ in range(args.sentences):
        ws = [pool[i] for i in rng.choice(len(pool), int(rng.integers(2, 4)), replace=False)]
        seqs.append((ws, paused_sentence(
            [bank.clips["test"][w][rng.integers(len(bank.clips["test"][w]))] for w in ws], rng)))
    hyp, sc = decode(model, cfg, vocab, [s[1] for s in seqs], device)
    hits = [[w in h.split() for w in ws] for (ws, _), h in zip(seqs, hyp)]
    report["sentence_paused"] = {
        "sentences": len(seqs),
        "word_recall": float(np.mean([x for h in hits for x in h])),
        "all_words_found": float(np.mean([all(h) for h in hits])),
        "exact": float(np.mean([h == " ".join(ws) for (ws, _), h in zip(seqs, hyp)])),
    }
    s = report["sentence_paused"]
    print(f"paused 2-3 word sentences: words found {s['word_recall']:.1%}  "
          f"all found {s['all_words_found']:.1%}  exact order {s['exact']:.1%}")

    report["per_word_clean_accuracy"] = {
        w: {"accuracy": float(np.mean(v)), "clips": len(v)} for w, v in per_word.items() if v}
    out = ROOT / "results" / f"robustness_{Path(args.checkpoint).stem}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
