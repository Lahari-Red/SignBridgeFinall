"""Rebuild the target-side tokens of already-preprocessed data.

    python training/retokenize_seq2seq.py --tokenizer spm --vocab-size 1000
    python training/retokenize_seq2seq.py --tokenizer word --min-freq 2

Landmark features are untouched; only tgt / tgt_len in
data/sequences_seq2seq/{train,val,test}.npz are rewritten from the stored
`text` field, and models/seq2seq_config.json is updated to match.
The vocabulary is always built from the train split only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_seq2seq import Seq2SeqConfig
from vocab import SubwordVocab, Vocabulary, normalise_text

ROOT = Path(__file__).resolve().parent.parent
SEQ = ROOT / "data" / "sequences_seq2seq"
MODELS = ROOT / "models"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", choices=["spm", "word"], default="spm")
    ap.add_argument("--vocab-size", type=int, default=1000,
                    help="SentencePiece vocabulary size (spm only)")
    ap.add_argument("--min-freq", type=int, default=2,
                    help="Minimum word frequency (word only)")
    args = ap.parse_args()

    splits = {s: dict(np.load(SEQ / f"{s}.npz", allow_pickle=False))
              for s in ("train", "val", "test")}
    train_text = [str(t) for t in splits["train"]["text"]]

    if args.tokenizer == "spm":
        vocab = SubwordVocab.train(train_text, MODELS / "spm_seq2seq",
                                   args.vocab_size)
    else:
        vocab = Vocabulary.build([normalise_text(t) for t in train_text],
                                 min_freq=args.min_freq)
        vocab.save(MODELS / "vocab_seq2seq.json")
    print(f"{args.tokenizer} vocabulary: {len(vocab)} tokens")

    max_len = 0
    for name, d in splits.items():
        if args.tokenizer == "spm":
            ids = [vocab.encode(str(t)) for t in d["text"]]
        else:
            ids = [vocab.encode(normalise_text(str(t))) for t in d["text"]]
        n_unk = sum(i == vocab.unk_idx for seq in ids for i in seq)
        n_tok = sum(len(seq) - 2 for seq in ids)
        width = max(len(s) for s in ids)
        max_len = max(max_len, width)
        tgt = np.full((len(ids), width), vocab.pad_idx, dtype=np.int64)
        for j, seq in enumerate(ids):
            tgt[j, : len(seq)] = seq
        d["tgt"] = tgt
        d["tgt_len"] = np.array([len(s) for s in ids], dtype=np.int32)
        np.savez_compressed(SEQ / f"{name}.npz", **d)
        print(f"  {name:5} {len(ids):5} clips, {n_tok / len(ids):.1f} tokens/clip, "
              f"unk {100 * n_unk / max(n_tok, 1):.2f}%, longest {width}")

    cfg = Seq2SeqConfig.load(MODELS / "seq2seq_config.json")
    cfg.tokenizer = args.tokenizer
    cfg.vocab_size = len(vocab)
    cfg.max_tgt_len = max_len + 5
    cfg.save(MODELS / "seq2seq_config.json")
    print("Updated models/seq2seq_config.json")


if __name__ == "__main__":
    main()
