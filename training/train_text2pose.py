"""Train the Transformer text -> sign-pose generator (CUDA only).

    python training/train_text2pose.py --data-dir data/sequences_isign_full

Loss: L1 on each body/hand block only where that block was actually
detected in the target frame (missing hands are not taught as "zeros"),
plus BCE on the end-of-signing flag. Teacher-forced inputs get Gaussian
noise so generation does not drift or freeze at inference.

Reports each epoch the val L1 of the model next to a trivial baseline
(always output the mean training pose): if the model does not beat it,
it has learned nothing about the sentence.

Writes models/<--out> (weights + config).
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

from model_text2pose import Text2PoseConfig, Text2PoseModel  # noqa: E402
from seqdata import BODY_DIM, FEATURE_DIM, HAND_DIM, SplitData, load_data_config  # noqa: E402
from vocab import SubwordVocab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
BLOCKS = [(0, BODY_DIM), (BODY_DIM, BODY_DIM + HAND_DIM),
          (BODY_DIM + HAND_DIM, FEATURE_DIM)]


class Text2PoseDataset(Dataset):
    def __init__(self, split: SplitData, vocab, max_text: int, max_frames: int):
        self.split, self.max_frames = split, max_frames
        self.ids = [np.array(vocab.encode(t)[:max_text], dtype=np.int64) for t in split.text]

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int):
        return self.ids[i], self.split.clip(i)[: self.max_frames]


def collate(batch, pad_idx: int = 0):
    texts, poses = zip(*batch)
    B = len(batch)
    lt, lp = max(len(t) for t in texts), max(len(p) for p in poses)
    text = np.full((B, lt), pad_idx, dtype=np.int64)
    pose = np.zeros((B, lp, FEATURE_DIM), dtype=np.float32)
    pose_pad = np.ones((B, lp), dtype=bool)
    stop = np.zeros((B, lp), dtype=np.float32)
    for b, (t, p) in enumerate(zip(texts, poses)):
        text[b, : len(t)] = t
        pose[b, : len(p)] = p
        pose_pad[b, : len(p)] = False
        stop[b, len(p) - 1] = 1.0
    present = np.stack([(np.abs(pose[..., a:e]).sum(-1) > 0) for a, e in BLOCKS], -1)
    t = torch.from_numpy
    return t(text), t(text == pad_idx), t(pose), t(pose_pad), t(stop), t(present)


def block_l1(pred, target, present, pose_pad):
    """Mean absolute error over present blocks of real (non-padding) frames."""
    total = pred.new_zeros(())
    count = pred.new_zeros(())
    valid = ~pose_pad
    for k, (a, e) in enumerate(BLOCKS):
        m = (present[..., k] & valid).float()
        err = (pred[..., a:e] - target[..., a:e]).abs().mean(-1)
        total = total + (err * m).sum()
        count = count + m.sum()
    return total / count.clamp(min=1)


def run_epoch(model, dl, device, opt=None, sched=None, noise=0.0, stop_w=0.2,
              mean_pose=None):
    training = opt is not None
    model.train(training)
    tot = base = n = 0.0
    with torch.set_grad_enabled(training):
        for text, text_pad, pose, pose_pad, stop, present in dl:
            text, text_pad = text.to(device), text_pad.to(device)
            pose, pose_pad = pose.to(device), pose_pad.to(device)
            stop, present = stop.to(device), present.to(device)
            inp = pose + noise * torch.randn_like(pose) * (pose != 0) if training and noise else pose
            pred, stop_logit = model(text, text_pad, inp, pose_pad)
            l1 = block_l1(pred, pose, present, pose_pad)
            bce = nn.functional.binary_cross_entropy_with_logits(
                stop_logit[~pose_pad], stop[~pose_pad],
                pos_weight=torch.tensor(20.0, device=device))
            loss = l1 + stop_w * bce
            if training:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            tot += l1.item()
            if mean_pose is not None:
                base += block_l1(mean_pose.expand_as(pose), pose, present, pose_pad).item()
            n += 1
    return tot / n, (base / n if mean_pose is not None else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0, help="Train on at most N clips (debug)")
    ap.add_argument("--out", default="signbridge_text2pose.pt")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to train on CPU.")
    device = torch.device("cuda")
    torch.manual_seed(17)
    print(f"device: {device} ({torch.cuda.get_device_name(0)})")

    data_dir = Path(args.data_dir)
    dcfg = load_data_config(data_dir)
    vocab_path = (data_dir / dcfg["vocab_file"]).resolve()
    vocab = SubwordVocab(vocab_path)
    train_split, val_split = SplitData(data_dir, "train"), SplitData(data_dir, "val")
    try:
        rel = str(vocab_path.relative_to(ROOT))
    except ValueError:
        rel = str(vocab_path)
    cfg = Text2PoseConfig(vocab_size=len(vocab), pose_dim=FEATURE_DIM,
                          d_model=args.d_model, num_decoder_layers=args.layers,
                          dropout=args.dropout, max_frames=dcfg["max_frames"],
                          vocab_file=rel)

    train_ds = Text2PoseDataset(train_split, vocab, cfg.max_text_len, cfg.max_frames)
    val_ds = Text2PoseDataset(val_split, vocab, cfg.max_text_len, cfg.max_frames)
    if args.limit:
        train_ds = torch.utils.data.Subset(train_ds, range(min(args.limit, len(train_ds))))
        val_ds = torch.utils.data.Subset(val_ds, range(min(max(args.limit // 8, 64), len(val_ds))))
    coll = partial(collate, pad_idx=vocab.pad_idx)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=coll, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=coll, pin_memory=True)

    # Mean training pose (over detected blocks) for the trivial baseline.
    sample = np.asarray(train_split.feats[:: max(1, len(train_split.feats) // 200000)],
                        dtype=np.float32)
    mean = np.zeros(FEATURE_DIM, dtype=np.float32)
    for a, e in BLOCKS:
        blk = sample[:, a:e]
        blk = blk[np.abs(blk).sum(1) > 0]
        if len(blk):
            mean[a:e] = blk.mean(0)
    mean_pose = torch.from_numpy(mean).to(device)

    model = Text2PoseModel(cfg).to(device)
    print(f"train {len(train_ds)} clips, val {len(val_ds)} clips, vocab {len(vocab)}, "
          f"params {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98),
                            eps=1e-9, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(args.warmup_steps, 1)))

    best, best_ep, hist = float("inf"), -1, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr, _ = run_epoch(model, train_dl, device, opt, sched, args.noise)
        va, va_base = run_epoch(model, val_dl, device, mean_pose=mean_pose)
        hist.append({"epoch": ep, "train_l1": tr, "val_l1": va, "val_mean_pose_l1": va_base})
        print(f"epoch {ep:3}  train L1 {tr:.4f}  val L1 {va:.4f}  "
              f"(mean-pose baseline {va_base:.4f})  ({time.time() - t0:.0f}s)", flush=True)
        if va < best - 1e-5:
            best, best_ep = va, ep
            torch.save({"model": model.state_dict(), "config": asdict(cfg),
                        "mean_pose": mean, "epoch": ep, "val_l1": va,
                        "val_mean_pose_l1": va_base}, MODELS / args.out)
        if ep - best_ep >= args.patience:
            print(f"early stop at epoch {ep}")
            break
    (MODELS / (Path(args.out).stem + "_history.json")).write_text(json.dumps(hist, indent=2) + "\n")
    print(f"best epoch {best_ep}, val L1 {best:.4f} -> models/{args.out}")


if __name__ == "__main__":
    main()
