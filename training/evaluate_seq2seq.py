"""Evaluate the sentence-translation model on the held-out test split (CUDA only).

    python training/evaluate_seq2seq.py [--samples 15] [--checkpoint signbridge_seq2seq.pt]

Reports BLEU, chrF (sacrebleu) and WER on data/sequences_seq2seq/test.npz.
References are the original sentences passed through the same
normalisation as training (lower-case, no punctuation); words the model
cannot produce still count against it.

Also reports an input ablation: teacher-forced test loss with the real
landmarks vs. zeroed landmarks vs. another clip's landmarks. If the
shuffled loss equals the real loss, the model is ignoring what was signed
and only modelling English.

Writes results/seq2seq_metrics.json and results/seq2seq_translations.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_seq2seq import Seq2SeqConfig, SignTranslationModel, apply_frame_stride
from seqdata import SplitData, is_flat_dir
from vocab import load_vocab, normalise_text

ROOT = Path(__file__).resolve().parent.parent
SEQ = ROOT / "data" / "sequences_seq2seq"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


# ------------------------------------------------------------------
# WER
# ------------------------------------------------------------------

def word_error_rate(hypotheses: list[str], references: list[str]) -> float:
    """Corpus-level word error rate (Levenshtein at word level)."""
    total_edits, total_ref_len = 0, 0
    for hyp, ref in zip(hypotheses, references):
        h, r = hyp.split(), ref.split()
        nr, nh = len(r), len(h)
        d = list(range(nh + 1))
        for i in range(1, nr + 1):
            prev, d[0] = d[0], i
            for j in range(1, nh + 1):
                cost = 0 if r[i - 1] == h[j - 1] else 1
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + cost)
        total_edits += d[nh]
        total_ref_len += nr
    return total_edits / max(total_ref_len, 1)


# ------------------------------------------------------------------
# Shared loading (also used by the demo app)
# ------------------------------------------------------------------

def load_model(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = Seq2SeqConfig(**ckpt["config"])
    vocab = load_vocab(MODELS, cfg.tokenizer, cfg.vocab_file)
    if len(vocab) != cfg.vocab_size:
        raise SystemExit(
            f"Vocabulary on disk ({len(vocab)}) does not match the checkpoint "
            f"({cfg.vocab_size}); re-run retokenize_seq2seq.py with the "
            "settings the model was trained with."
        )
    model = SignTranslationModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, vocab, ckpt


def batch_clips(clips, device):
    """Pad a list of (T_i, D) float arrays; returns (src, padding_mask)."""
    max_s = max(len(c) for c in clips)
    src = np.zeros((len(clips), max_s, clips[0].shape[-1]), dtype=np.float32)
    mask = np.ones((len(clips), max_s), dtype=bool)
    for k, c in enumerate(clips):
        src[k, : len(c)] = c
        mask[k, : len(c)] = False
    return torch.from_numpy(src).to(device), torch.from_numpy(mask).to(device)


def batch_src(src_all, src_len, idx, stride, device):
    """Stride + pad clips from a padded (N, T, D) array; returns (src, mask)."""
    clips = [apply_frame_stride(src_all[i], src_len[i], stride) for i in idx]
    return batch_clips([c[:n] for c, n in clips], device)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=15,
                    help="Number of sample translations to print")
    ap.add_argument("--checkpoint", default="signbridge_seq2seq.pt")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--data-dir", default=str(SEQ),
                    help="Data directory (5k padded format or full-iSign flat format)")
    ap.add_argument("--limit", type=int, default=0, help="Evaluate at most N clips")
    ap.add_argument("--beam", type=int, default=1, help="Beam width (1 = greedy)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to evaluate on CPU.")
    device = torch.device("cuda")
    print(f"device: {device} ({torch.cuda.get_device_name(0)})")

    weights = MODELS / args.checkpoint
    if not weights.is_file():
        raise SystemExit(f"Missing {weights}.\nRun: python training/train_seq2seq.py")
    model, cfg, vocab, ckpt = load_model(weights, device)

    data_dir = Path(args.data_dir)
    if is_flat_dir(data_dir):
        split = SplitData(data_dir, args.split)
        texts, uids = split.text, split.uid
        get_clip = lambda i: split.clip(i)[:: cfg.frame_stride]  # noqa: E731
    else:
        d = np.load(data_dir / f"{args.split}.npz", allow_pickle=False)
        src_all, src_len = d["src"], d["src_len"]
        texts, uids = [str(t) for t in d["text"]], [str(u) for u in d["uid"]]

        def get_clip(i):
            c, n = apply_frame_stride(src_all[i], src_len[i], cfg.frame_stride)
            return c[:n]
    if args.limit:
        texts, uids = texts[: args.limit], uids[: args.limit]
    refs = [normalise_text(t) for t in texts]
    N = len(refs)
    tgt_ids = [vocab.encode(t)[: cfg.max_tgt_len] for t in texts]

    # ── Decode + ablation losses ───────────────────────────────────
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx, reduction="sum")
    hyps: list[str] = []
    loss_real = loss_zero = loss_shuf = 0.0
    n_tok = 0
    BATCH = 64
    # Shuffled ablation: each clip gets another clip's landmarks
    # (realistic input, wrong signing). Fixed permutation for repeatability.
    perm = np.random.default_rng(1).permutation(N)
    with torch.no_grad():
        for i in range(0, N, BATCH):
            idx = list(range(i, min(i + BATCH, N)))
            src, mask = batch_clips([get_clip(k) for k in idx], device)
            s_src, s_mask = batch_clips([get_clip(int(perm[k])) for k in idx], device)
            if args.beam > 1:
                decoded = model.beam_decode(src, vocab.bos_idx, vocab.eos_idx, beam=args.beam,
                                            max_len=cfg.max_tgt_len, src_key_padding_mask=mask)
            else:
                decoded = model.greedy_decode(src, vocab.bos_idx, vocab.eos_idx,
                                              max_len=cfg.max_tgt_len,
                                              src_key_padding_mask=mask)
            hyps.extend(vocab.decode(ids) for ids in decoded)

            t_max = max(len(tgt_ids[k]) for k in idx)
            t_np = np.full((len(idx), t_max), vocab.pad_idx, dtype=np.int64)
            for r, k in enumerate(idx):
                t_np[r, : len(tgt_ids[k])] = tgt_ids[k]
            t = torch.from_numpy(t_np).to(device)
            t_mask = t == vocab.pad_idx
            losses = []
            for inp, m in ((src, mask), (torch.zeros_like(src), mask),
                           (s_src, s_mask)):
                logits = model(inp, t[:, :-1], src_key_padding_mask=m,
                               tgt_key_padding_mask=t_mask[:, :-1])
                losses.append(loss_fn(logits.reshape(-1, len(vocab)),
                                      t[:, 1:].reshape(-1)).item())
            loss_real += losses[0]
            loss_zero += losses[1]
            loss_shuf += losses[2]
            n_tok += int((~t_mask[:, 1:]).sum())
    loss_real /= n_tok
    loss_zero /= n_tok
    loss_shuf /= n_tok

    # ── Metrics ────────────────────────────────────────────────────
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    wer = word_error_rate(hyps, refs)
    n_empty = sum(1 for h in hyps if not h.strip())
    n_distinct = len(set(hyps))

    print(f"\nResults on {N} {args.split} clips ({args.checkpoint}, epoch {ckpt.get('epoch')}):")
    print(f"  BLEU:  {bleu.score:.2f}")
    print(f"  chrF:  {chrf.score:.2f}")
    print(f"  WER:   {wer * 100:.1f}%")
    print(f"  empty outputs: {n_empty}/{N}, distinct outputs: {n_distinct}")
    print(f"  input ablation (token loss): real {loss_real:.3f} | "
          f"zeroed {loss_zero:.3f} (gap {loss_zero - loss_real:+.3f}) | "
          f"other clip's landmarks {loss_shuf:.3f} (gap {loss_shuf - loss_real:+.3f})")

    rng = np.random.default_rng(0)
    idx = sorted(rng.choice(N, size=min(args.samples, N), replace=False))
    print(f"\nSample translations ({len(idx)} random {args.split} clips):")
    for i in idx:
        print(f"  [{uids[i]}]")
        print(f"    ref: {refs[i]}")
        print(f"    hyp: {hyps[i] or '<empty>'}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = {
        "split": args.split,
        "data_dir": str(data_dir),
        "checkpoint": args.checkpoint,
        "bleu": bleu.score,
        "chrf": chrf.score,
        "wer": wer,
        "num_samples": N,
        "empty_outputs": n_empty,
        "distinct_outputs": n_distinct,
        "loss_real_input": loss_real,
        "loss_zeroed_input": loss_zero,
        "loss_shuffled_input": loss_shuf,
        "trained_epoch": ckpt.get("epoch"),
        "config": ckpt["config"],
    }
    tag = f"{Path(args.checkpoint).stem}_{args.split}_beam{args.beam}"
    (RESULTS / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with open(RESULTS / f"{tag}_translations.txt", "w", encoding="utf-8") as f:
        for u, r, h in zip(uids, refs, hyps):
            f.write(f"{u}\n  ref: {r}\n  hyp: {h}\n")
    print(f"\nSaved results/{tag}_metrics.json and results/{tag}_translations.txt")


if __name__ == "__main__":
    main()
