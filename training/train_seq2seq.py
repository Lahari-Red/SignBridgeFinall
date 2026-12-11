"""Train the Transformer sentence translator (CUDA only).

    python training/train_seq2seq.py [--epochs 60] [--d-model 256 ...]

Reads  data/sequences_seq2seq/{train,val}.npz
       models/seq2seq_config.json (+ the vocabulary it names)
Writes models/signbridge_seq2seq.pt   (weights + the exact config used)
       models/seq2seq_config.json     (updated with any CLI overrides)
       models/seq2seq_training_history.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_seq2seq import Seq2SeqConfig, SignTranslationModel, apply_frame_stride
from seqdata import SplitData, is_flat_dir, load_data_config
from vocab import SubwordVocab, load_vocab

ROOT = Path(__file__).resolve().parent.parent
SEQ = ROOT / "data" / "sequences_seq2seq"
MODELS = ROOT / "models"


# ------------------------------------------------------------------
# Dataset & collate
# ------------------------------------------------------------------

class Seq2SeqDataset(Dataset):
    """Loads a preprocessed .npz split, applying the frame stride."""

    def __init__(self, path: Path, stride: int = 1):
        d = np.load(path, allow_pickle=False)
        self.src = d["src"]            # (N, T_src, D)
        self.src_len = d["src_len"]    # (N,)
        self.tgt = d["tgt"]            # (N, T_tgt)
        self.tgt_len = d["tgt_len"]    # (N,)
        self.stride = stride

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, idx: int):
        src, sl = apply_frame_stride(self.src[idx], self.src_len[idx], self.stride)
        return src, sl, self.tgt[idx], int(self.tgt_len[idx])


class FlatSeqDataset(Dataset):
    """Full-iSign flat storage; target text is tokenised once up front."""

    def __init__(self, split: SplitData, vocab, stride: int, max_tgt: int,
                 augment: bool = False, max_src: int = 240):
        self.split, self.stride = split, stride
        self.augment, self.max_src = augment, max_src
        self.rng = np.random.default_rng()
        self.ids = [np.array(vocab.encode(t)[:max_tgt], dtype=np.int64)
                    for t in split.text]

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, idx: int):
        src = self.split.clip(idx)[:: self.stride]
        if self.augment:
            src = augment_clip(src, self.rng, self.max_src)
        return src, len(src), self.ids[idx], len(self.ids[idx])


class MixedDataset(Dataset):
    """iSign clips mixed with stitched synthetic ISL sentences.

    The share of real iSign clips rises linearly from `start` to `end` over
    `anneal_steps` training samples (PoseStitch-SLT's schedule: synthetic
    first, then mostly real data). Needs num_workers=0 so the counter is
    shared with the training loop.
    """

    def __init__(self, isign: FlatSeqDataset, stitched, vocab, max_tgt: int,
                 anneal_steps: int, start: float = 0.0, end: float = 0.85):
        self.isign, self.stitched, self.vocab = isign, stitched, vocab
        self.max_tgt, self.anneal, self.start, self.end = max_tgt, anneal_steps, start, end
        self.seen = 0
        self.rng = np.random.default_rng(5)

    def __len__(self) -> int:
        return len(self.isign)

    def __getitem__(self, idx: int):
        self.seen += 1
        share = self.start + (self.end - self.start) * min(1.0, self.seen / max(self.anneal, 1))
        if self.rng.random() < share:
            return self.isign[idx]
        feats, eng, _ = self.stitched.sample()
        if self.isign.augment:
            feats = augment_clip(feats, self.rng, self.isign.max_src)
        ids = np.array(self.vocab.encode(eng)[: self.max_tgt], dtype=np.int64)
        return feats, len(feats), ids, len(ids)


ROBUST = False  # set by --robust: live-signer variation beyond the dataset's own


def _hold(frame: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """A pose held still for n frames: the same frame with a little tracker jitter."""
    present = (np.abs(frame) > 0).astype(np.float32)
    return frame[None] + rng.normal(0, 0.01, (n, len(frame))).astype(np.float32) * present


def augment_clip(src: np.ndarray, rng: np.random.Generator, max_src: int) -> np.ndarray:
    """Signer/camera variation the model must be robust to: overall scale,
    in-plane rotation, signing speed, and a hand briefly lost by the tracker.
    Every body/hand block is already centred, so scale and rotate act about
    that block's own origin; missing (all-zero) blocks stay zero.

    With ROBUST, also what a live learner does and dataset signers do not:
    sign at half to double speed, hold a pose mid-sign, and start or finish
    with the hands resting for up to 1.5 s (measured to drop v5 from 73% to
    49% of clips passing the gate at 0.5 s, and to 0% at 1.5 s)."""
    T = len(src)
    pts = src.reshape(T, -1, 3).copy()
    present = np.abs(pts).sum(-1, keepdims=True) > 0
    a = np.deg2rad(rng.uniform(-10, 10))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    pts[..., :2] = pts[..., :2] @ rot.T
    pts *= rng.uniform(0.9, 1.1)
    pts = np.where(present, pts, 0.0)
    out = pts.reshape(T, -1)
    speed = rng.uniform(0.5, 2.0) if ROBUST else rng.uniform(0.8, 1.2)
    n = int(np.clip(round(T / speed), 4, max_src))
    out = out[np.clip(np.round(np.linspace(0, T - 1, n)).astype(int), 0, T - 1)]
    if rng.random() < (0.3 if ROBUST else 0.2):  # drop one hand for a short stretch
        s = rng.integers(0, len(out))
        e = min(len(out), s + rng.integers(2, 8))
        block = slice(99, 162) if rng.random() < 0.5 else slice(162, 225)
        out[s:e, block] = 0.0
    if ROBUST:
        if rng.random() < 0.4:  # hold a pose mid-sign
            k = int(rng.integers(0, len(out)))
            out = np.concatenate([out[:k], _hold(out[k], int(rng.integers(3, 13)), rng), out[k:]])
        if rng.random() < 0.6:  # rest before and/or after (at 12.5 fps, 19 frames = 1.5 s)
            head = _hold(out[0], int(rng.integers(0, 20)), rng)
            tail = _hold(out[-1], int(rng.integers(0, 20)), rng)
            out = np.concatenate([head, out, tail])
        out = out[:max_src]
    return out.astype(np.float32)


def collate(batch, pad_idx: int = 0):
    """Trim to the batch's actual max lengths and build padding masks."""
    srcs, slens, tgts, tlens = zip(*batch)
    max_s = max(slens)
    max_t = max(tlens)
    D = srcs[0].shape[-1]
    B = len(batch)

    src_pad = np.zeros((B, max_s, D), dtype=np.float32)
    src_mask = np.ones((B, max_s), dtype=bool)       # True = padding
    tgt_pad = np.full((B, max_t), pad_idx, dtype=np.int64)
    tgt_mask = np.ones((B, max_t), dtype=bool)

    for i in range(B):
        sl, tl = slens[i], tlens[i]
        src_pad[i, :sl] = srcs[i][:sl]
        src_mask[i, :sl] = False
        tgt_pad[i, :tl] = tgts[i][:tl]
        tgt_mask[i, :tl] = False

    return (torch.from_numpy(src_pad), torch.from_numpy(src_mask),
            torch.from_numpy(tgt_pad), torch.from_numpy(tgt_mask))


def run_epoch(model, dl, loss_fn, device, vocab_size, opt=None, sched=None,
              grad_clip=1.0, noise=0.0, ctc_weight=0.0, pad_idx=0, amp=False):
    """One pass over *dl*; trains when *opt* is given. Returns mean token loss."""
    training = opt is not None
    model.train(training)
    total, tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, src_m, tgt, tgt_m in dl:
            src, src_m = src.to(device), src_m.to(device)
            tgt, tgt_m = tgt.to(device), tgt_m.to(device)
            if training and noise > 0:
                # Jitter only real (non-padding, non-missing) landmarks.
                present = (src != 0).float()
                src = src + noise * torch.randn_like(src) * present

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, ctc_logits = model.forward_with_ctc(
                    src, tgt[:, :-1],
                    src_key_padding_mask=src_m,
                    tgt_key_padding_mask=tgt_m[:, :-1])
            loss = loss_fn(logits.float().reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
            if training and ctc_weight > 0 and ctc_logits is not None:
                # CTC targets: tokens without BOS/EOS/padding; blank = pad id.
                lengths = (~tgt_m).sum(1) - 2
                targets = torch.cat([tgt[b, 1: 1 + lengths[b]]
                                     for b in range(tgt.size(0))])
                ctc = nn.functional.ctc_loss(
                    ctc_logits.log_softmax(-1).transpose(0, 1).float(),
                    targets, (~src_m).sum(1), lengths,
                    blank=pad_idx, zero_infinity=True)
                loss = (1 - ctc_weight) * loss + ctc_weight * ctc
            if training and not torch.isfinite(loss):
                opt.zero_grad()
                sched.step()
                continue  # one bad batch must not poison the weights
            if training:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                sched.step()
            n_tok = int((~tgt_m[:, 1:]).sum())
            total += loss.item() * n_tok
            tokens += n_tok
    return total / max(tokens, 1)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--warmup-steps", type=int, default=400,
                    help="Linear LR warmup steps (0 disables)")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="Std of Gaussian jitter added to landmarks in training")
    # Architecture overrides (default: whatever seq2seq_config.json holds)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--nhead", type=int)
    ap.add_argument("--layers", type=int, help="Encoder and decoder layers")
    ap.add_argument("--ff", type=int, help="Feed-forward width")
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--frame-stride", type=int)
    ap.add_argument("--velocity", action="store_true", help="Add frame deltas")
    ap.add_argument("--input-norm", action="store_true")
    ap.add_argument("--conv", action="store_true", help="Temporal conv front-end")
    ap.add_argument("--ctc-weight", type=float, default=0.0,
                    help="Weight of the auxiliary encoder CTC loss (0 = off)")
    ap.add_argument("--out", default="signbridge_seq2seq.pt",
                    help="Checkpoint filename under models/")
    ap.add_argument("--data-dir", default=str(SEQ),
                    help="5k padded data (default) or a full-iSign flat data directory")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader worker processes")
    ap.add_argument("--augment", action="store_true",
                    help="Scale/rotation/speed/hand-dropout augmentation (flat data)")
    ap.add_argument("--robust", action="store_true",
                    help="With --augment: half-to-double speed, held poses, resting hands "
                         "before/after, longer pauses between stitched words")
    ap.add_argument("--init", help="Start from this checkpoint in models/ (fine-tuning)")
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="Also write models/<out>_epN.pt each epoch, to pick by another benchmark")
    ap.add_argument("--amp", action="store_true", help="bfloat16 mixed precision")
    ap.add_argument("--cosine", action="store_true",
                    help="Cosine-decay the LR to 5%% after warmup")
    ap.add_argument("--limit", type=int, default=0, help="Train on at most N clips (smoke test)")
    ap.add_argument("--pre-ln", action="store_true", help="Pre-LayerNorm Transformer (stable when large)")
    ap.add_argument("--stitch", action="store_true",
                    help="Mix in synthetic sentences stitched from ISL word clips (INCLUDE + iSign)")
    ap.add_argument("--include-dir", default=str(ROOT / "data" / "include"))
    ap.add_argument("--stitch-anneal-steps", type=int, default=1_000_000,
                    help="Samples over which the real-iSign share rises from 0 to --stitch-end-share")
    ap.add_argument("--stitch-end-share", type=float, default=0.85,
                    help="Final share of real iSign clips when mixing in stitched sentences")
    args = ap.parse_args()

    torch.manual_seed(17)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to train on CPU.")
    device = torch.device("cuda")
    global ROBUST
    ROBUST = args.robust
    if ROBUST:
        import stitch_data
        stitch_data.ROBUST = True
    print(f"device: {device} ({torch.cuda.get_device_name(0)})")

    # ── Config, vocab & data ───────────────────────────────────────
    data_dir = Path(args.data_dir)
    flat = is_flat_dir(data_dir)
    if flat:
        dcfg = load_data_config(data_dir)
        vocab_path = (data_dir / dcfg["vocab_file"]).resolve()
        try:
            rel = str(vocab_path.relative_to(ROOT))
        except ValueError:
            rel = str(vocab_path)
        vocab = SubwordVocab(vocab_path)
        train_split, val_split = SplitData(data_dir, "train"), SplitData(data_dir, "val")
        lens = sorted(len(vocab.encode(t)) for t in train_split.text)
        cfg = Seq2SeqConfig(input_dim=dcfg["feature_dim"], max_src_len=dcfg["max_frames"],
                            max_tgt_len=min(160, lens[int(0.999 * (len(lens) - 1))] + 5),
                            tokenizer="spm", vocab_file=rel, frame_stride=1)
    else:
        cfg = Seq2SeqConfig.load(MODELS / "seq2seq_config.json")
    for flag, field in (("d_model", "d_model"), ("nhead", "nhead"),
                        ("ff", "dim_feedforward"), ("dropout", "dropout"),
                        ("frame_stride", "frame_stride")):
        if getattr(args, flag) is not None:
            setattr(cfg, field, getattr(args, flag))
    if args.layers is not None:
        cfg.num_encoder_layers = cfg.num_decoder_layers = args.layers
    cfg.use_velocity = args.velocity
    cfg.input_norm = args.input_norm
    cfg.conv_frontend = args.conv
    cfg.ctc_head = args.ctc_weight > 0
    cfg.norm_first = args.pre_ln
    if flat:
        cfg.vocab_size = len(vocab)
        train_ds = FlatSeqDataset(train_split, vocab, cfg.frame_stride, cfg.max_tgt_len,
                                  augment=args.augment, max_src=cfg.max_src_len)
        val_ds = FlatSeqDataset(val_split, vocab, cfg.frame_stride, cfg.max_tgt_len)
        if args.stitch:
            from stitch_data import StitchedSentences, WordBank
            bank = WordBank(Path(args.include_dir), data_dir)
            print(f"word bank: {len(bank.words('train'))} signable words "
                  f"({sum(1 for s in bank.source.values() if s == 'include')} from INCLUDE)")
            train_ds = MixedDataset(train_ds, StitchedSentences(bank, "train", seed=17), vocab,
                                    cfg.max_tgt_len, args.stitch_anneal_steps,
                                    end=args.stitch_end_share)
        if args.limit:
            train_ds = torch.utils.data.Subset(train_ds, range(min(args.limit, len(train_ds))))
            val_ds = torch.utils.data.Subset(val_ds, range(min(max(args.limit // 8, 64), len(val_ds))))
    else:
        vocab = load_vocab(MODELS, cfg.tokenizer, cfg.vocab_file)
        cfg.vocab_size = len(vocab)
        cfg.save(MODELS / "seq2seq_config.json")
        train_ds = Seq2SeqDataset(SEQ / "train.npz", cfg.frame_stride)
        val_ds = Seq2SeqDataset(SEQ / "val.npz", cfg.frame_stride)
    coll = partial(collate, pad_idx=vocab.pad_idx)
    loader = dict(collate_fn=coll, pin_memory=True, num_workers=args.num_workers,
                  persistent_workers=args.num_workers > 0)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, **loader)
    print(f"train: {len(train_ds)} clips, val: {len(val_ds)} clips")
    print(f"vocab: {len(vocab)} ({cfg.tokenizer}), frame stride {cfg.frame_stride}")
    print(f"model: d_model {cfg.d_model}, layers {cfg.num_encoder_layers}, "
          f"heads {cfg.nhead}, ff {cfg.dim_feedforward}, dropout {cfg.dropout}, "
          f"velocity {cfg.use_velocity}, input_norm {cfg.input_norm}, "
          f"conv {cfg.conv_frontend}, ctc {args.ctc_weight}")

    # ── Model ──────────────────────────────────────────────────────
    model = SignTranslationModel(cfg).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")
    if args.init:
        ck = torch.load(MODELS / args.init, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"initialised from models/{args.init} (epoch {ck.get('epoch')}, "
              f"val {ck.get('val_loss', float('nan')):.4f})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.98), eps=1e-9,
                            weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_dl)

    def lr_at(step: int) -> float:
        warm = min(1.0, (step + 1) / max(args.warmup_steps, 1))
        if not args.cosine or step < args.warmup_steps:
            return warm
        p = min(1.0, (step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx,
                                  label_smoothing=args.label_smoothing)

    best_val, best_epoch = float("inf"), -1
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_dl, loss_fn, device, len(vocab), opt, sched,
                       args.grad_clip, args.noise, args.ctc_weight, vocab.pad_idx, args.amp)
        va = run_epoch(model, val_dl, loss_fn, device, len(vocab), amp=args.amp)
        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va,
                        "elapsed_s": round(elapsed, 1)})
        print(f"epoch {epoch:3}  train {tr:.4f}  val {va:.4f}  ({elapsed:.0f}s)",
              flush=True)

        state = {"model": model.state_dict(), "config": asdict(cfg),
                 "epoch": epoch, "val_loss": va}
        if args.save_every_epoch:
            torch.save(state, MODELS / f"{Path(args.out).stem}_ep{epoch}.pt")
        if va < best_val - 1e-4:
            best_val, best_epoch = va, epoch
            torch.save(state, MODELS / args.out)
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (no improvement for {args.patience})")
            break

        (MODELS / (Path(args.out).stem + "_history.json")).write_text(
            json.dumps(history, indent=2) + "\n")
    print(f"\nbest epoch {best_epoch}, val loss {best_val:.4f} -> models/{args.out}")


if __name__ == "__main__":
    main()
