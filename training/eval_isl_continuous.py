"""Word and continuous-sentence accuracy on held-out ISL signers (CUDA only).

    python training/eval_isl_continuous.py --checkpoint signbridge_seq2seq_v4.pt

1. Isolated words: every held-out INCLUDE clip, decoded freely (does the
   model write the right word?) and scored against the INCLUDE vocabulary
   (does it pick the right word from the list?).
2. Continuous sentences: stitched from held-out INCLUDE signers' clips (words
   only iSign has borrow training clips), decoded freely: exact match,
   BLEU, and the share of signed words that appear in the output.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sacrebleu
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from evaluate_seq2seq import batch_clips, load_model  # noqa: E402
from model_seq2seq import _causal_mask  # noqa: E402
from stitch_data import StitchedSentences, WordBank  # noqa: E402
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"


@torch.no_grad()
def decode(model, cfg, vocab, clips, device, beam=5):
    out = []
    for i in range(0, len(clips), 64):
        src, mask = batch_clips(clips[i: i + 64], device)
        ids = model.beam_decode(src, vocab.bos_idx, vocab.eos_idx, beam=beam,
                                max_len=cfg.max_tgt_len, src_key_padding_mask=mask)
        out += [normalise_text(vocab.decode(x)) for x in ids]
    return out


@torch.no_grad()
def closed_set(model, vocab, clips, words, device):
    ids = [vocab.encode(w) for w in words]
    L = max(len(x) for x in ids)
    tgt = torch.full((len(ids), L), vocab.pad_idx, dtype=torch.long)
    for k, x in enumerate(ids):
        tgt[k, : len(x)] = torch.tensor(x)
    cin, cout = tgt[:, :-1].to(device), tgt[:, 1:].to(device)
    cpad = cin == vocab.pad_idx
    cin = cin.masked_fill(cpad, vocab.eos_idx)
    picks = []
    for c in clips:
        src = torch.from_numpy(np.ascontiguousarray(c[None], np.float32)).to(device)
        mem = model.encode(src).expand(len(words), -1, -1)
        lp = model.decode(mem, cin, tgt_mask=_causal_mask(cin.size(1), device),
                          tgt_key_padding_mask=cpad).float().log_softmax(-1)
        s = lp.gather(-1, cout.unsqueeze(-1)).squeeze(-1).masked_fill(cpad, 0).sum(-1)
        picks.append(words[int(s.argmax())])
    return picks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--include-dir", default=str(ROOT / "data" / "include"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--sentences", type=int, default=1000)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    device = torch.device("cuda")
    model, cfg, vocab, _ = load_model(MODELS / args.checkpoint, device)
    bank = WordBank(Path(args.include_dir), Path(args.data_dir))

    include_words = sorted(w for w, s in bank.source.items() if s == "include")
    clips, truth = [], []
    for w in include_words:
        for c in bank.clips["test"].get(w, []):
            clips.append(c)
            truth.append(w)
    hyp = decode(model, cfg, vocab, clips, device)
    free = float(np.mean([h == t for h, t in zip(hyp, truth)]))
    picked = closed_set(model, vocab, clips, include_words, device)
    listed = float(np.mean([p == t for p, t in zip(picked, truth)]))

    # Template-free: 1-4 random INCLUDE words from unseen signers, so no
    # sentence pattern can hint at which word fills which slot.
    from stitch_data import stitch
    rng = np.random.default_rng(7)
    pool = [w for w in include_words if bank.clips["test"].get(w) and " " not in w]
    seqs = []
    for _ in range(args.sentences):
        ws = [pool[i] for i in rng.choice(len(pool), int(rng.integers(1, 5)), replace=False)]
        seqs.append((ws, stitch([bank.clips["test"][w][rng.integers(len(bank.clips["test"][w]))]
                                 for w in ws], rng)))
    r_hyp = decode(model, cfg, vocab, [s[1] for s in seqs], device)
    hits = [[w in h.split() for w in ws] for (ws, _), h in zip(seqs, r_hyp)]
    word_recall = float(np.mean([x for h in hits for x in h]))
    all_found = float(np.mean([all(h) for h in hits]))
    by_len = {n: float(np.mean([x for h, (ws, _) in zip(hits, seqs) if len(ws) == n for x in h]))
              for n in (1, 2, 3, 4)}

    gen = StitchedSentences(bank, "test", seed=123)
    samples = [gen.sample(random_share=0.0) for _ in range(args.sentences)]
    s_hyp = decode(model, cfg, vocab, [s[0] for s in samples], device)
    refs = [normalise_text(s[1]) for s in samples]
    exact = float(np.mean([h == r for h, r in zip(s_hyp, refs)]))
    bleu = sacrebleu.corpus_bleu(s_hyp, [refs]).score
    recall = float(np.mean([np.mean([w in h.split() or w in h for w in s[2]])
                            for h, s in zip(s_hyp, samples)]))

    report = {"checkpoint": args.checkpoint, "include_test_clips": len(clips),
              "include_words": len(include_words),
              "isolated_word_free_accuracy": free, "isolated_word_closed_set_accuracy": listed,
              "random_word_recall": word_recall, "random_all_words_found": all_found,
              "random_recall_by_length": by_len,
              "stitched_sentences": len(samples), "sentence_exact_match": exact,
              "sentence_bleu": bleu, "signed_word_recall": recall,
              "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, s_hyp))[:15]]}
    print(f"isolated INCLUDE words, unseen signers ({len(clips)} clips, {len(include_words)} words):")
    print(f"  written exactly right: {free:.1%}   picked right from the word list: {listed:.1%}")
    print(f"random 1-4 word sequences, unseen signers ({len(seqs)}):")
    print(f"  signed words recognised: {word_recall:.1%}   all words found: {all_found:.1%}   "
          f"by length 1-4: " + " ".join(f"{by_len[n]:.0%}" for n in (1, 2, 3, 4)))
    print(f"template sentences, unseen signers ({len(samples)}):")
    print(f"  exact sentence: {exact:.1%}   BLEU {bleu:.1f}   signed words present: {recall:.1%}")
    for e in report["examples"][:10]:
        print(f"    ref: {e['ref']}\n    hyp: {e['hyp']}")
    out = ROOT / "results" / f"isl_continuous_{Path(args.checkpoint).stem}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
