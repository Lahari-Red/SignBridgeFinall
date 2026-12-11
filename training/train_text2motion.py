"""Text -> sign as next-motion-code prediction (CUDA only).

Every iSign clip is turned into motion codes with the trained VQ-VAE
(training/motion_vq.py). A Transformer then reads the sentence and writes the
codes one by one, trained with cross-entropy — so, unlike frame regression,
it has to pick a specific movement instead of averaging all possible ones.
As in T2M-GPT, a share of the teacher-forced input codes is replaced with
random ones so the model learns to recover from its own mistakes.

    python training/train_text2motion.py --vq motion_vq.pt

Writes models/<--out> (weights + config).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_seq2seq import PositionalEncoding, _causal_mask  # noqa: E402
from motion_vq import BLOCKS, MotionVQ, VQConfig, present_mask  # noqa: E402
from seqdata import SplitData, load_data_config  # noqa: E402
from vocab import SubwordVocab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@dataclass
class T2MConfig:
    text_vocab: int = 4000
    codes: int = 512
    d_model: int = 512
    nhead: int = 8
    enc_layers: int = 4
    dec_layers: int = 6
    ff: int = 2048
    dropout: float = 0.1
    max_text: int = 96
    max_codes: int = 62
    vocab_file: str = ""
    vq_file: str = ""

    @property
    def pad(self) -> int:
        return self.codes

    @property
    def bos(self) -> int:
        return self.codes + 1

    @property
    def eos(self) -> int:
        return self.codes + 2


class Text2Motion(nn.Module):
    def __init__(self, cfg: T2MConfig):
        super().__init__()
        self.cfg = cfg
        self.text_embed = nn.Embedding(cfg.text_vocab, cfg.d_model, padding_idx=0)
        self.code_embed = nn.Embedding(cfg.codes + 3, cfg.d_model, padding_idx=cfg.pad)
        self.pos = PositionalEncoding(cfg.d_model, max(cfg.max_text, cfg.max_codes) + 10, cfg.dropout)
        self.tf = nn.Transformer(cfg.d_model, cfg.nhead, cfg.enc_layers, cfg.dec_layers,
                                 cfg.ff, cfg.dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(cfg.d_model, cfg.codes + 3)

    def encode(self, text, text_pad):
        return self.tf.encoder(self.pos(self.text_embed(text)), src_key_padding_mask=text_pad)

    def decode(self, memory, text_pad, codes, code_pad=None):
        h = self.tf.decoder(self.pos(self.code_embed(codes)), memory,
                            tgt_mask=_causal_mask(codes.size(1), codes.device),
                            tgt_key_padding_mask=code_pad, memory_key_padding_mask=text_pad)
        return self.out(h)

    def forward(self, text, text_pad, codes_in, code_pad):
        return self.decode(self.encode(text, text_pad), text_pad, codes_in, code_pad)

    @torch.no_grad()
    def generate(self, text, text_pad, temperature: float = 0.7, top_p: float = 0.9,
                 greedy: bool = False, generator: torch.Generator | None = None,
                 min_codes: int = 3) -> list[list[int]]:
        self.eval()
        cfg = self.cfg
        memory = self.encode(text, text_pad)
        B = text.size(0)
        ys = torch.full((B, 1), cfg.bos, dtype=torch.long, device=text.device)
        done = torch.zeros(B, dtype=torch.bool, device=text.device)
        for t in range(cfg.max_codes):
            logits = self.decode(memory, text_pad, ys)[:, -1].float()
            logits[:, cfg.pad] = float("-inf")
            logits[:, cfg.bos] = float("-inf")
            if t < min_codes:
                logits[:, cfg.eos] = float("-inf")
            if greedy:
                nxt = logits.argmax(-1)
            else:
                probs = (logits / temperature).softmax(-1)
                sp, si = probs.sort(-1, descending=True)
                keep = sp.cumsum(-1) - sp < top_p
                sp = sp * keep
                pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=generator)
                nxt = si.gather(-1, pick).squeeze(-1)
            nxt = torch.where(done, torch.full_like(nxt, cfg.eos), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == cfg.eos
            if done.all():
                break
        out = []
        for row in ys[:, 1:].tolist():
            out.append(row[: row.index(cfg.eos)] if cfg.eos in row else row)
        return out


def load_vq(name: str, device):
    ck = torch.load(MODELS / name, map_location=device, weights_only=False)
    vq = MotionVQ(VQConfig(**ck["config"])).to(device)
    vq.load_state_dict(ck["model"])
    vq.eval()
    return vq, ck["mean"], ck["std"]


@torch.no_grad()
def encode_split(split: SplitData, vq, mean, std, device, max_codes: int,
                 n: int | None = None) -> list[np.ndarray]:
    """Motion codes for every clip (clips shorter than one code get none)."""
    out = []
    s = vq.stride
    for i in range(len(split) if n is None else n):
        clip = split.clip(i)
        m = (len(clip) // s) * s
        if m < s:
            out.append(np.zeros(0, np.int64))
            continue
        clip = clip[:m]
        pm = present_mask(clip)
        norm = (clip - mean) / std
        for k, (a, e) in enumerate(BLOCKS):
            norm[~pm[:, k], a:e] = 0.0
        idx = vq.encode(torch.from_numpy(norm[None].astype(np.float32)).to(device))[0]
        out.append(idx.cpu().numpy()[: max_codes - 1])
    return out


def batches(texts, codes, order, B, cfg: T2MConfig, rng, corrupt: float):
    for k in range(0, len(order), B):
        idx = order[k: k + B]
        lt = max(len(texts[i]) for i in idx)
        lc = max(len(codes[i]) for i in idx) + 1
        text = np.zeros((len(idx), lt), np.int64)
        cin = np.full((len(idx), lc), cfg.pad, np.int64)
        cout = np.full((len(idx), lc), cfg.pad, np.int64)
        for r, i in enumerate(idx):
            t, c = texts[i], codes[i]
            text[r, : len(t)] = t
            seq_in = np.concatenate([[cfg.bos], c])
            if corrupt > 0 and len(c):
                m = rng.random(len(c)) < corrupt
                seq_in[1:][m] = rng.integers(0, cfg.codes, int(m.sum()))
            cin[r, : len(seq_in)] = seq_in
            cout[r, : len(c) + 1] = np.concatenate([c, [cfg.eos]])
        t = torch.from_numpy
        yield t(text), t(text == 0), t(cin), t(cin == cfg.pad), t(cout)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--vq", default="motion_vq.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--corrupt", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="text2motion.pt")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to train on CPU.")
    device = torch.device("cuda")
    torch.manual_seed(17)
    rng = np.random.default_rng(17)

    data_dir = Path(args.data_dir)
    dcfg = load_data_config(data_dir)
    vocab_path = (data_dir / dcfg["vocab_file"]).resolve()
    vocab = SubwordVocab(vocab_path)
    vq, mean, std = load_vq(args.vq, device)
    cfg = T2MConfig(text_vocab=len(vocab), codes=vq.cfg.codes,
                    vocab_file=str(vocab_path.relative_to(ROOT)), vq_file=args.vq)

    data = {}
    for split in ("train", "val"):
        sd = SplitData(data_dir, split)
        n = len(sd) if not args.limit else min(len(sd), args.limit if split == "train" else max(args.limit // 8, 64))
        t0 = time.time()
        codes = encode_split(sd, vq, mean, std, device, cfg.max_codes, n)
        texts = [np.array(vocab.encode(t, add_bos=False, add_eos=False)[: cfg.max_text], np.int64)
                 for t in sd.text[:n]]
        keep = [i for i in range(n) if len(codes[i]) >= 2 and len(texts[i]) >= 1]
        data[split] = ([texts[i] for i in keep], [codes[i] for i in keep])
        print(f"{split}: {len(keep)} clips encoded ({time.time() - t0:.0f}s)", flush=True)

    model = Text2Motion(cfg).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps = args.epochs * ((len(data["train"][0]) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 2000) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps))))
    loss_fn = nn.CrossEntropyLoss(ignore_index=cfg.pad, label_smoothing=0.1)
    eval_fn = nn.CrossEntropyLoss(ignore_index=cfg.pad, reduction="sum")

    best, best_ep, hist = float("inf"), 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr, n_b = 0.0, 0
        order = rng.permutation(len(data["train"][0]))
        for text, tpad, cin, cpad, cout in batches(*data["train"], order, args.batch_size, cfg, rng, args.corrupt):
            text, tpad, cin, cpad, cout = (x.to(device) for x in (text, tpad, cin, cpad, cout))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(text, tpad, cin, cpad)
            loss = loss_fn(logits.float().reshape(-1, logits.size(-1)), cout.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr += loss.item()
            n_b += 1
        model.eval()
        vl, vt, correct = 0.0, 0, 0
        with torch.no_grad():
            order = np.arange(len(data["val"][0]))
            for text, tpad, cin, cpad, cout in batches(*data["val"], order, args.batch_size, cfg, rng, 0.0):
                text, tpad, cin, cpad, cout = (x.to(device) for x in (text, tpad, cin, cpad, cout))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(text, tpad, cin, cpad).float()
                m = cout != cfg.pad
                vl += eval_fn(logits.reshape(-1, logits.size(-1)), cout.reshape(-1)).item()
                vt += int(m.sum())
                correct += int(((logits.argmax(-1) == cout) & m).sum())
        vl /= max(vt, 1)
        hist.append({"epoch": ep, "train_loss": tr / n_b, "val_nll": vl, "val_code_acc": correct / max(vt, 1)})
        print(f"epoch {ep:3}  train {tr / n_b:.4f}  val nll {vl:.4f}  val code acc "
              f"{correct / max(vt, 1):.3f}  ({time.time() - t0:.0f}s)", flush=True)
        (MODELS / (Path(args.out).stem + "_history.json")).write_text(json.dumps(hist, indent=2))
        if vl < best - 1e-4:
            best, best_ep = vl, ep
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": ep,
                        "val_nll": vl}, MODELS / args.out)
        if ep - best_ep >= args.patience:
            print(f"early stop at epoch {ep}")
            break
    print(f"best epoch {best_ep}, val nll {best:.4f} -> models/{args.out}")


if __name__ == "__main__":
    main()
