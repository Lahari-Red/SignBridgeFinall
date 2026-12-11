"""Motion vocabulary for text -> sign: a VQ-VAE over iSign pose sequences (CUDA only).

The first text->pose model regressed frames directly with an L1 loss. When a
sentence could be signed in many ways, that loss is minimised by the average
of those ways — small, muted motion that commits to nothing. Following
text-to-motion work (VQ-VAE + GPT), motion is instead encoded as a sequence
of discrete codes (one per 4 frames = 0.32 s). A second model then *chooses*
codes with a cross-entropy loss, so it has to commit to specific movements.

    python training/motion_vq.py --data-dir data/sequences_isign_full

Writes models/<--out> with the weights, config and feature normalisation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seqdata import BODY_DIM, FEATURE_DIM, HAND_DIM, SplitData  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
BLOCKS = [(0, BODY_DIM), (BODY_DIM, BODY_DIM + HAND_DIM), (BODY_DIM + HAND_DIM, FEATURE_DIM)]


@dataclass
class VQConfig:
    dim: int = FEATURE_DIM
    width: int = 512
    code_dim: int = 512
    codes: int = 512
    down: int = 2          # number of stride-2 stages: tokens every 2**down frames
    depth: int = 3         # residual blocks per stage
    beta: float = 0.02     # commitment weight
    decay: float = 0.99    # EMA codebook decay


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.net = nn.Sequential(nn.GELU(), nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
                                 nn.GELU(), nn.Conv1d(ch, ch, 1))

    def forward(self, x):
        return x + self.net(x)


class Quantizer(nn.Module):
    """EMA codebook with dead-code restarts from the current batch."""

    def __init__(self, codes: int, dim: int, decay: float):
        super().__init__()
        self.codes, self.decay = codes, decay
        self.register_buffer("embed", torch.randn(codes, dim) * 0.1)
        self.register_buffer("ema_count", torch.ones(codes))
        self.register_buffer("ema_sum", self.embed.clone())

    def indices(self, z: torch.Tensor) -> torch.Tensor:  # z: (N, D)
        d = (z.pow(2).sum(1, keepdim=True) - 2 * z @ self.embed.t()
             + self.embed.pow(2).sum(1)[None])
        return d.argmin(1)

    def forward(self, z: torch.Tensor, valid: torch.Tensor):
        # z: (B, D, T'), valid: (B, T') bool
        B, D, T = z.shape
        flat = z.permute(0, 2, 1).reshape(-1, D)
        idx = self.indices(flat)
        q = self.embed[idx]
        if self.training:
            with torch.no_grad():
                v = valid.reshape(-1)
                fv, iv = flat[v], idx[v]
                onehot = F.one_hot(iv, self.codes).float()
                self.ema_count.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.ema_sum.mul_(self.decay).add_(onehot.t() @ fv, alpha=1 - self.decay)
                n = self.ema_count.sum()
                count = (self.ema_count + 1e-5) / (n + self.codes * 1e-5) * n
                self.embed.copy_(self.ema_sum / count[:, None])
                dead = self.ema_count < 1e-3 * n / self.codes
                if dead.any() and len(fv) > 0:
                    pick = fv[torch.randint(len(fv), (int(dead.sum()),), device=fv.device)]
                    self.embed[dead] = pick
                    self.ema_sum[dead] = pick
                    self.ema_count[dead] = 1.0
        commit = ((flat - q.detach()).pow(2).sum(1) * valid.reshape(-1)).sum() / valid.sum().clamp(min=1)
        q = flat + (q - flat).detach()
        return q.reshape(B, T, D).permute(0, 2, 1), idx.reshape(B, T), commit


class MotionVQ(nn.Module):
    def __init__(self, cfg: VQConfig):
        super().__init__()
        self.cfg = cfg
        enc = [nn.Conv1d(cfg.dim, cfg.width, 3, padding=1)]
        for _ in range(cfg.down):
            enc.append(nn.Conv1d(cfg.width, cfg.width, 4, stride=2, padding=1))
            enc += [ResBlock(cfg.width, 3 ** k) for k in range(cfg.depth)]
        enc.append(nn.Conv1d(cfg.width, cfg.code_dim, 3, padding=1))
        self.encoder = nn.Sequential(*enc)
        self.quant = Quantizer(cfg.codes, cfg.code_dim, cfg.decay)
        dec = [nn.Conv1d(cfg.code_dim, cfg.width, 3, padding=1)]
        for _ in range(cfg.down):
            dec += [ResBlock(cfg.width, 3 ** k) for k in reversed(range(cfg.depth))]
            dec += [nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv1d(cfg.width, cfg.width, 3, padding=1)]
        dec += [nn.GELU(), nn.Conv1d(cfg.width, cfg.dim, 3, padding=1)]
        self.decoder = nn.Sequential(*dec)

    @property
    def stride(self) -> int:
        return 2 ** self.cfg.down

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        # x: (B, T, dim) normalised, T divisible by stride; valid: (B, T)
        z = self.encoder(x.transpose(1, 2))
        v_tok = valid[:, :: self.stride][:, : z.size(-1)]
        q, idx, commit = self.quant(z, v_tok)
        out = self.decoder(q).transpose(1, 2)
        return out, idx, commit

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x.transpose(1, 2))
        B, D, T = z.shape
        return self.quant.indices(z.permute(0, 2, 1).reshape(-1, D)).reshape(B, T)

    @torch.no_grad()
    def decode(self, idx: torch.Tensor) -> torch.Tensor:
        q = self.quant.embed[idx].permute(0, 2, 1)
        return self.decoder(q).transpose(1, 2)


# ------------------------------------------------------------------ data

def feature_stats(split: SplitData, n: int = 300_000):
    """Per-dimension mean/std over frames where that block was detected."""
    step = max(1, len(split.feats) // n)
    x = np.asarray(split.feats[::step], dtype=np.float32)
    mean = np.zeros(FEATURE_DIM, np.float32)
    std = np.ones(FEATURE_DIM, np.float32)
    for a, e in BLOCKS:
        blk = x[:, a:e]
        blk = blk[np.abs(blk).sum(1) > 0]
        mean[a:e] = blk.mean(0)
        std[a:e] = blk.std(0) + 1e-3
    return mean, std


def present_mask(x: np.ndarray) -> np.ndarray:
    """(T, 3) bool: body / left / right block detected."""
    return np.stack([np.abs(x[:, a:e]).sum(1) > 0 for a, e in BLOCKS], 1)


class CropSampler:
    def __init__(self, split: SplitData, mean, std, crop: int, stride: int):
        self.split, self.mean, self.std = split, mean, std
        self.crop, self.stride = crop, stride
        lens = np.diff(split.offsets)
        self.ok = np.flatnonzero(lens >= stride * 2)
        self.p = lens[self.ok] / lens[self.ok].sum()
        self.rng = np.random.default_rng(0)

    def batch(self, B: int):
        x = np.zeros((B, self.crop, FEATURE_DIM), np.float32)
        pres = np.zeros((B, self.crop, 3), bool)
        valid = np.zeros((B, self.crop), bool)
        for b, i in enumerate(self.rng.choice(self.ok, B, p=self.p)):
            clip = self.split.clip(int(i))
            if len(clip) > self.crop:
                s = self.rng.integers(0, len(clip) - self.crop + 1)
                clip = clip[s: s + self.crop]
            n = len(clip)
            pm = present_mask(clip)
            norm = (clip - self.mean) / self.std
            for k, (a, e) in enumerate(BLOCKS):
                norm[~pm[:, k], a:e] = 0.0
            x[b, :n], pres[b, :n], valid[b, :n] = norm, pm, True
        return torch.from_numpy(x), torch.from_numpy(pres), torch.from_numpy(valid)


def recon_loss(pred, target, pres, valid):
    """L1 over detected blocks of real frames, plus the same on velocities."""
    total = pred.new_zeros(())
    count = pred.new_zeros(())
    vel_p, vel_t = pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1]
    for k, (a, e) in enumerate(BLOCKS):
        m = (pres[..., k] & valid).float()
        total = total + ((pred[..., a:e] - target[..., a:e]).abs().mean(-1) * m).sum()
        mv = m[:, 1:] * m[:, :-1]
        total = total + 0.5 * ((vel_p[..., a:e] - vel_t[..., a:e]).abs().mean(-1) * mv).sum()
        count = count + m.sum()
    return total / count.clamp(min=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--codes", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--out", default="motion_vq.pt")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to train on CPU.")
    device = torch.device("cuda")
    torch.manual_seed(17)

    data_dir = Path(args.data_dir)
    train, val = SplitData(data_dir, "train"), SplitData(data_dir, "val")
    mean, std = feature_stats(train)
    cfg = VQConfig(codes=args.codes)
    model = MotionVQ(cfg).to(device)
    tr = CropSampler(train, mean, std, args.crop, model.stride)
    va = CropSampler(val, mean, std, args.crop, model.stride)
    va.rng = np.random.default_rng(1)
    val_batches = [va.batch(args.batch_size) for _ in range(8)]
    print(f"device {torch.cuda.get_device_name(0)}; params "
          f"{sum(p.numel() for p in model.parameters()):,}; codes {cfg.codes}, "
          f"one code per {model.stride} frames", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 1000) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / args.steps))))
    best, hist, t0 = float("inf"), [], time.time()
    for step in range(1, args.steps + 1):
        model.train()
        x, pres, valid = (t.to(device) for t in tr.batch(args.batch_size))
        out, _, commit = model(x, valid)
        loss = recon_loss(out, x, pres, valid) + cfg.beta * commit
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vl, used = 0.0, set()
                for x, pres, valid in val_batches:
                    x, pres, valid = x.to(device), pres.to(device), valid.to(device)
                    out, idx, _ = model(x, valid)
                    vl += recon_loss(out, x, pres, valid).item()
                    used.update(idx[valid[:, :: model.stride]].tolist())
                vl /= len(val_batches)
            hist.append({"step": step, "val_recon": vl, "codes_used": len(used)})
            print(f"step {step:6}  train {loss.item():.4f}  val recon {vl:.4f}  "
                  f"codes used {len(used)}/{cfg.codes}  ({time.time() - t0:.0f}s)", flush=True)
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "config": asdict(cfg),
                            "mean": mean, "std": std, "step": step, "val_recon": vl},
                           MODELS / args.out)
            (MODELS / (Path(args.out).stem + "_history.json")).write_text(json.dumps(hist, indent=2))
    print(f"best val recon {best:.4f} -> models/{args.out}")


if __name__ == "__main__":
    main()
