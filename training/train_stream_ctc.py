"""Train the streaming continuous word recogniser (training/stream_model.py).

Data (Indian Sign Language only):
  * INCLUDE isolated words (data/include), signer-approximate split from
    training/stitch_data.WordBank (last two recording runs of a word held out);
  * iSign clips whose whole annotation is one word (train split only).
Word clips are stitched on the fly into continuous 1-5 word streams with the
things a live webcam user actually does: no pause between words, holds,
returning to rest, idle hands, a missing left hand, camera roll / scale /
offset, speed changes, frame-rate jitter and landmark noise. CTC needs no
word boundaries, so the model learns to emit each word as it is signed.

    python training/train_stream_ctc.py --steps 30000
    python training/train_stream_ctc.py --eval-only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seqdata import BODY_DIM, HAND_DIM  # noqa: E402
from stitch_data import WordBank, resample, transition  # noqa: E402
from stream_model import (IN_DIM, StreamConfig, StreamCTC, greedy_ctc,  # noqa: E402
                          load_stream_model, reduce_features)

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "models" / "stream_ctc.pt"
HIST = ROOT / "results" / "stream_ctc_history.json"
EVAL = ROOT / "results" / "stream_ctc_eval.json"
MAX_T = 220


# ------------------------------------------------------------------ data

def alias_canon() -> dict[str, str]:
    """INCLUDE folders such as "Big Large" or "Store or Shop" hold ONE sign that
    stitch_data files under several words (big + large). For recognition those
    words are the same class: map each extra word to the folder's first word."""
    from stitch_data import INCLUDE_ALIASES
    return {w: words[0] for words in INCLUDE_ALIASES.values() for w in words[1:]}


def merge_aliases(bank) -> None:
    """Move every alias word's clips into its canonical word, without counting
    the same INCLUDE clip twice."""
    for dup, canon in alias_canon().items():
        for split in ("train", "test"):
            moved = bank.clips[split].pop(dup, [])
            if not moved:
                continue
            pool = bank.clips[split].setdefault(canon, [])
            seen = {id(c) for c in pool}
            pool.extend(c for c in moved if id(c) not in seen)
        bank.source.setdefault(canon, bank.source.get(dup, "include"))


def build_bank(min_isign: int, merge: bool = False):
    bank = WordBank(ROOT / "data" / "include", ROOT / "data" / "sequences_isign_full")
    if merge:
        merge_aliases(bank)
    vocab = sorted(w for w, clips in bank.clips["train"].items()
                   if bank.source.get(w) == "include" or len(clips) >= min_isign)
    vocab = [w for w in vocab if w and all(c.isalpha() or c in " '" for c in w)]
    return bank, vocab


def rest_frames() -> np.ndarray:
    """First/last frames of raw INCLUDE clips: the signer's rest pose."""
    meta = np.load(ROOT / "data" / "include" / "include_meta.npz")
    feats = np.load(ROOT / "data" / "include" / "include_feats.npy", mmap_mode="r")
    off = meta["offsets"]
    out = []
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        if b - a >= 6:
            out.append(np.asarray(feats[a:a + 2], np.float32))
            out.append(np.asarray(feats[b - 2:b], np.float32))
    return np.concatenate(out)


def _rot(xy: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return xy @ np.array([[c, s], [-s, c]], np.float32)


class Streams:
    def __init__(self, bank, vocab, split, rest, seed):
        self.rng = np.random.default_rng(seed)
        self.idx = {w: i + 1 for i, w in enumerate(vocab)}
        self.split = split
        self.pools = {}
        for w in vocab:
            p = bank.clips[split].get(w)
            if p is None and split != "train" and bank.source.get(w) != "include":
                continue  # held-out streams use only unseen-signer INCLUDE clips
            if p:
                self.pools[w] = [c for c in p if len(c) >= 3]
        self.words = [w for w, p in self.pools.items() if p]
        self.rest = rest
        self.personal: dict[str, list] = {}   # the app user's own takes, favoured when set

    def add_personal(self, clips: dict[str, list]):
        self.personal = {w: c for w, c in clips.items() if c}
        for w in self.personal:
            if w not in self.pools:
                self.pools[w] = []
                self.words.append(w)
        self.personal_words = sorted(self.personal)

    def _rest(self, n):
        r = self.rest[self.rng.integers(len(self.rest))]
        return np.repeat(r[None], n, 0) + self.rng.normal(0, 0.01, (n, r.shape[0])).astype(np.float32) * (np.abs(r) > 0)

    def sample(self, n_words=None, augment=True):
        rng = self.rng
        n = n_words or int(rng.choice([1, 1, 2, 2, 3, 3, 4, 5]))
        ws = [self.words[i] for i in rng.choice(len(self.words), n, replace=n > len(self.words))]
        if self.personal:
            # most streams are built mainly from the user's own words
            ws = [self.personal_words[rng.integers(len(self.personal_words))]
                  if rng.random() < 0.6 else w for w in ws]
        parts = []

        def join(c):
            if parts:
                parts.append(transition(parts[-1][-1], c[0], int(rng.integers(1, 6))))
            parts.append(c)

        if rng.random() < 0.6:
            join(self._rest(int(rng.integers(1, 16))))
        for k, w in enumerate(ws):
            pool = self.pools[w]
            mine = self.personal.get(w)
            if mine and (not pool or rng.random() < 0.7):
                pool = mine
            c = pool[rng.integers(len(pool))]
            c = resample(c, rng.uniform(0.7, 1.4) if augment else 1.0)
            join(c)
            if k < n - 1:
                u = rng.random()
                if u < 0.25:      # hold the end of the sign
                    parts.append(np.repeat(c[-1:], int(rng.integers(1, 8)), 0))
                elif u < 0.45:    # drop back to rest between words
                    join(self._rest(int(rng.integers(2, 12))))
        if rng.random() < 0.7:
            if rng.random() < 0.5:
                parts.append(np.repeat(parts[-1][-1:], int(rng.integers(1, 10)), 0))
            else:
                join(self._rest(int(rng.integers(1, 16))))
        x = np.concatenate(parts).astype(np.float32)
        if len(x) > MAX_T:  # too long: retry shorter
            return self.sample(max(1, n - 1), augment)
        if augment:
            x = self.augment(x)
        return reduce_features(x), [self.idx[w] for w in ws], ws

    arm_aug = False   # set by --arm-aug: vary body proportions like different signers

    def _proportions(self, body, present):
        """Different signers have different arm and forearm lengths relative to
        their shoulder width (the body is already shoulder-normalised). Stretch
        each upper arm and forearm independently, carry the wrist-attached pose
        hand points along, and nudge the head."""
        rng = self.rng
        b = body[present]
        for sh, el, wr, hand_pts in ((11, 13, 15, (17, 19, 21)), (12, 14, 16, (18, 20, 22))):
            s_up, s_fore = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
            new_el = b[:, sh] + (b[:, el] - b[:, sh]) * s_up
            new_wr = new_el + (b[:, wr] - b[:, el]) * s_fore
            shift = new_wr - b[:, wr]
            b[:, el], b[:, wr] = new_el, new_wr
            for k in hand_pts:
                b[:, k] += shift
        b[:, :11] += rng.normal(0, 0.04, 3).astype(np.float32)   # head height / lean
        body[present] = b

    def augment(self, x):
        rng = self.rng
        T = len(x)
        body = x[:, :BODY_DIM].reshape(T, 33, 3)
        present = np.abs(body).sum((1, 2)) > 0
        if self.arm_aug and present.any() and rng.random() < 0.8:
            self._proportions(body, present)
        ang = rng.normal(0, 0.12)
        sc = rng.uniform(0.85, 1.15)
        sh = rng.normal(0, 0.06, 2).astype(np.float32)
        body[present, :, :2] = _rot(body[present, :, :2], ang) * sc + sh
        x[:, :BODY_DIM] = body.reshape(T, -1)
        for s in (BODY_DIM, BODY_DIM + HAND_DIM):
            h = x[:, s:s + HAND_DIM].reshape(T, 21, 3)
            hp = np.abs(h).sum((1, 2)) > 0
            h[hp, :, :2] = _rot(h[hp, :, :2], ang + rng.normal(0, 0.1)) * rng.uniform(0.9, 1.1)
            h[hp, :, 2] *= rng.uniform(0.7, 1.4)
            x[:, s:s + HAND_DIM] = h.reshape(T, -1)
        # missing hands: whole left hand often unseen on webcams; random dropouts
        if rng.random() < 0.25:
            x[:, BODY_DIM:BODY_DIM + HAND_DIM] = 0
        elif rng.random() < 0.05:
            x[:, BODY_DIM + HAND_DIM:] = 0
        drop = rng.random((T, 2)) < rng.uniform(0, 0.15)
        x[drop[:, 0], BODY_DIM:BODY_DIM + HAND_DIM] = 0
        x[drop[:, 1], BODY_DIM + HAND_DIM:] = 0
        nz = np.abs(x) > 0
        x = x + rng.normal(0, rng.uniform(0.003, 0.02), x.shape).astype(np.float32) * nz
        # frame-rate jitter: duplicate / skip a few frames
        if rng.random() < 0.5:
            keep = np.sort(np.clip(np.arange(T) + rng.integers(-1, 2, T) * (rng.random(T) < 0.1), 0, T - 1))
            x = x[keep]
        return x


def batch(streams, bs, augment=True, n_words=None):
    xs, ys = [], []
    for _ in range(bs):
        x, y, _ = streams.sample(n_words, augment)
        xs.append(x)
        ys.append(y)
    T = max(len(x) for x in xs)
    X = np.zeros((bs, T, IN_DIM), np.float32)
    pad = np.ones((bs, T), bool)
    for i, x in enumerate(xs):
        X[i, :len(x)] = x
        pad[i, :len(x)] = False
    return X, pad, [len(x) for x in xs], ys


# ------------------------------------------------------------------ eval

@torch.no_grad()
def evaluate(model, streams, vocab, device, n=600, seed=7):
    model.eval()
    streams.rng = np.random.default_rng(seed)
    res = {}
    for name, nw in (("isolated", 1), ("two_words", 2), ("four_words", 4)):
        right = words = hits = exact = 0
        for _ in range(n // 50):
            X, pad, lens, ys = batch(streams, 50, augment=False, n_words=nw)
            lp = model(torch.from_numpy(X).to(device), torch.from_numpy(pad).to(device)).float().cpu().numpy()
            for i in range(len(ys)):
                hyp = [w for w, _, _ in greedy_ctc(lp[i, :lens[i]], vocab)]
                ref = [vocab[k - 1] for k in ys[i]]
                exact += hyp == ref
                words += len(ref)
                hits += sum(1 for k, w in enumerate(ref) if k < len(hyp) and hyp[k] == w)
                right += len(ref) - _edit(hyp, ref)
        res[name] = {"exact": exact / (n // 50 * 50), "word_acc_1_minus_wer": right / words,
                     "positional_recall": hits / words}
    model.train()
    return res


def _edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[len(b)]


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-isign", type=int, default=3)
    ap.add_argument("--all-data", action="store_true",
                    help="final model: also train on the held-out INCLUDE runs")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--personal", action="store_true",
                    help="fine-tune the base model on the app user's takes in data/personal_clips")
    ap.add_argument("--out", default=str(CKPT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.0,
                    help="keep an exponential moving average of the weights (e.g. 0.999) and save that")
    ap.add_argument("--arm-aug", action="store_true", help="vary arm/forearm proportions per stream")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--merge-aliases", action="store_true",
                    help="one class per INCLUDE folder (big/large, shop/store ... become one word)")
    ap.add_argument("--extra", default="",
                    help="npz of mined word segments (training/mine_isign_words.py) added to the TRAIN split")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--tag", default="",
                    help="write history/eval to results/stream_ctc_<tag>_*.json instead of the main files")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    global HIST, EVAL
    if args.tag:
        HIST = ROOT / "results" / f"stream_ctc_{args.tag}_history.json"
        EVAL = ROOT / "results" / f"stream_ctc_{args.tag}_eval.json"
    device = torch.device("cuda")
    if args.personal:
        return finetune_personal(args, device)

    t0 = time.time()
    bank, vocab = build_bank(args.min_isign, merge=args.merge_aliases)
    if args.extra:
        ex = np.load(args.extra)
        off, added = ex["offsets"], 0
        for k, w in enumerate(ex["word"]):
            w = str(w)
            if w in vocab:
                bank.clips["train"].setdefault(w, []).append(np.asarray(ex["feats"][off[k]:off[k + 1]], np.float32))
                added += 1
        print(f"extra mined segments added to train: {added}", flush=True)
    rest = rest_frames()
    n_inc = sum(1 for w in vocab if bank.source.get(w) == "include")
    print(f"vocab {len(vocab)} words ({n_inc} INCLUDE, {len(vocab) - n_inc} iSign); "
          f"rest frames {len(rest)}; loaded in {time.time() - t0:.0f}s", flush=True)
    if args.all_data:
        for w, clips in bank.clips["test"].items():
            bank.clips["train"].setdefault(w, []).extend(clips)
    train = Streams(bank, vocab, "train", rest, seed=1 + 100 * args.seed)
    train.arm_aug = args.arm_aug
    test = Streams(bank, vocab, "test", rest, seed=2)
    print(f"test words with unseen-signer clips: {len(test.words)}", flush=True)

    if args.eval_only:
        model, cfg, _ = load_stream_model(args.out, device)
        r = evaluate(model, test, cfg.vocab, device)
        print(json.dumps(r, indent=2))
        return

    cfg = StreamConfig(vocab=vocab, dropout=args.dropout, d_model=args.d_model,
                       layers=args.layers, nhead=args.heads, ff=4 * args.d_model)
    model = StreamCTC(cfg).to(device)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    ema = None
    if args.ema:
        import copy
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    hist, best, run = [], -math.inf, 0.0   # 1-WER can go negative early on
    t0 = time.time()
    for step in range(1, args.steps + 1):
        X, pad, lens, ys = batch(train, args.bs)
        x = torch.from_numpy(X).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = model(x, torch.from_numpy(pad).to(device))
        tgt = torch.tensor([k for y in ys for k in y], dtype=torch.long)
        loss = ctc(lp.float().transpose(0, 1), tgt, torch.tensor(lens), torch.tensor([len(y) for y in ys]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            d = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                    else:
                        pe.copy_(pm)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0:
            print(f"step {step} loss {run:.3f} {time.time() - t0:.0f}s", flush=True)
        if step % 2500 == 0 or step == args.steps:
            keep = ema if ema is not None else model
            r = evaluate(keep, test, vocab, device, n=300)
            if ema is not None:
                ema.eval()   # evaluate() leaves the model in train mode
            score = r["isolated"]["exact"] + r["four_words"]["word_acc_1_minus_wer"]
            hist.append({"step": step, "loss": run, **r})
            print(f"  eval {json.dumps(r)}", flush=True)
            if score > best or args.all_data:
                best = score
                torch.save({"model": keep.state_dict(), "config": cfg.to_dict(), "step": step,
                            "eval": r, "all_data": args.all_data}, args.out)
            HIST.write_text(json.dumps(hist, indent=2))
    model, cfg, ck = load_stream_model(args.out, device)
    final = evaluate(model, test, cfg.vocab, device, n=1000, seed=11)
    EVAL.write_text(json.dumps({"checkpoint": Path(args.out).name, "step": ck["step"],
                                "vocab": len(cfg.vocab), "heldout_unseen_signers": final,
                                "all_data": args.all_data}, indent=2))
    print("final", json.dumps(final, indent=2), flush=True)


PERSONAL_CLIPS = ROOT / "data" / "personal_clips"
BASE = ROOT / "models" / "stream_ctc_base.pt"
PERSONAL_LOG = ROOT / "results" / "stream_ctc_personal.json"


def load_personal_clips() -> dict[str, list]:
    from stitch_data import trim_active
    out: dict[str, list] = {}
    if PERSONAL_CLIPS.is_dir():
        for d in sorted(p for p in PERSONAL_CLIPS.iterdir() if p.is_dir()):
            clips = [trim_active(np.load(f).astype(np.float32)) for f in sorted(d.glob("*.npy"))]
            clips = [c for c in clips if len(c) >= 3]
            if clips:
                out[d.name.replace("_", " ")] = clips
    return out


def finetune_personal(args, device, steps: int = 2500):
    """Start from the dataset-only model (kept as stream_ctc_base.pt), add the
    user's words to the vocabulary if new, and fine-tune on streams built mostly
    from the user's takes mixed with dataset clips (so other words survive)."""
    import shutil
    if not BASE.is_file():
        shutil.copy(CKPT, BASE)
    personal = load_personal_clips()
    if not personal:
        raise SystemExit("no takes in data/personal_clips -- record some with 'Teach it your sign'")
    model, cfg, ck = load_stream_model(BASE, device)
    vocab = list(cfg.vocab)
    new = [w for w in sorted(personal) if w not in vocab]
    if new:  # grow the output layer; new rows start from the mean word row
        old = model.head
        model.head = torch.nn.Linear(old.in_features, len(vocab) + len(new) + 1).to(device)
        with torch.no_grad():
            model.head.weight[: old.out_features] = old.weight
            model.head.bias[: old.out_features] = old.bias
            model.head.weight[old.out_features:] = old.weight[1:].mean(0)
            model.head.bias[old.out_features:] = old.bias[1:].mean()
        vocab += new
        cfg.vocab = vocab
    print(f"personal takes: {sum(len(c) for c in personal.values())} for {len(personal)} words "
          f"({', '.join(personal)}); new words {new}", flush=True)

    bank, _ = build_bank(args.min_isign)
    rest = rest_frames()
    train = Streams(bank, vocab, "train", rest, seed=5)
    train.add_personal(personal)
    test = Streams(bank, vocab, "test", rest, seed=2)
    before = evaluate(model, test, vocab, device, n=300)["isolated"]["exact"]

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    for step in range(1, steps + 1):
        X, pad, lens, ys = batch(train, args.bs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = model(torch.from_numpy(X).to(device), torch.from_numpy(pad).to(device))
        tgt = torch.tensor([k for y in ys for k in y], dtype=torch.long)
        loss = ctc(lp.float().transpose(0, 1), tgt, torch.tensor(lens), torch.tensor([len(y) for y in ys]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0:
            print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)

    # how well the user's own takes are read back (training takes, so optimistic)
    model.eval()
    got = {}
    with torch.no_grad():
        for w, clips in personal.items():
            ok = 0
            for c in clips:
                r = rest[0]
                x = np.concatenate([np.repeat(r[None], 4, 0), c, np.repeat(r[None], 4, 0)])
                lp = model(torch.from_numpy(reduce_features(x)[None]).to(device))[0].float().cpu().numpy()
                ok += [a for a, _, _ in greedy_ctc(lp, vocab)] == [w]
            got[w] = f"{ok}/{len(clips)}"
    after = evaluate(model, test, vocab, device, n=300)["isolated"]["exact"]
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": f"personal+{steps}",
                "eval": {"dataset_isolated_before": before, "dataset_isolated_after": after},
                "personal": {w: len(c) for w, c in personal.items()}}, args.out)
    PERSONAL_LOG.write_text(json.dumps({"takes_read_back": got, "dataset_isolated_before": before,
                                        "dataset_isolated_after": after, "new_words": new}, indent=2))
    print(f"done: own takes read back {got}; dataset words {before:.2f} -> {after:.2f}", flush=True)


if __name__ == "__main__":
    main()
