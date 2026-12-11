"""Does generated signing carry the sentence's meaning? (CUDA only)

Back-translation test: for N held-out test sentences, produce motion from the
text, then ask the sign->text model which of the N sentences that motion is.
Same test for the real clip (ceiling), a different sentence's real clip
(floor), the old frame-regression generator, and the new motion-code model.

    python training/eval_text2sign.py --t2m text2motion.pt --s2t signbridge_seq2seq_full.pt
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

from evaluate_seq2seq import load_model  # noqa: E402
from model_seq2seq import _causal_mask  # noqa: E402
from model_text2pose import Text2PoseConfig, Text2PoseModel  # noqa: E402
from seqdata import BODY_DIM, HAND_DIM, SplitData  # noqa: E402
from train_text2motion import T2MConfig, Text2Motion, load_vq  # noqa: E402
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"


def motion_stats(frames: np.ndarray) -> tuple[float, float]:
    """Wrist travel per second (shoulder widths) and finger-shape variation."""
    body = frames[:, :BODY_DIM].reshape(-1, 33, 3)
    w = body[:, [15, 16], :2]
    travel = np.linalg.norm(np.diff(w, axis=0), axis=-1).sum() / max(len(frames) / 12.5, 1e-3)
    hands = frames[:, BODY_DIM:].reshape(len(frames), 2, 21, 3)
    return float(travel), float(hands.std(0).mean())


class Generators:
    def __init__(self, args, device, vocab):
        self.device, self.vocab = device, vocab
        ck = torch.load(MODELS / args.t2m, map_location=device, weights_only=False)
        self.t2m = Text2Motion(T2MConfig(**ck["config"])).to(device)
        self.t2m.load_state_dict(ck["model"])
        self.t2m.eval()
        self.vq, self.mean, self.std = load_vq(self.t2m.cfg.vq_file, device)
        ck = torch.load(MODELS / args.old, map_location=device, weights_only=False)
        self.old = Text2PoseModel(Text2PoseConfig(**ck["config"])).to(device)
        self.old.load_state_dict(ck["model"])
        self.old.eval()

    @torch.no_grad()
    def new(self, text: str, greedy: bool, seed: int = 0) -> np.ndarray:
        ids = self.vocab.encode(text, add_bos=False, add_eos=False)[: self.t2m.cfg.max_text]
        t = torch.tensor([ids], device=self.device)
        g = torch.Generator(device=self.device).manual_seed(seed)
        codes = self.t2m.generate(t, t == 0, greedy=greedy, generator=g)[0]
        if not codes:
            return np.zeros((4, BODY_DIM + 2 * HAND_DIM), np.float32)
        out = self.vq.decode(torch.tensor([codes], device=self.device))[0].float().cpu().numpy()
        return out * self.std + self.mean

    @torch.no_grad()
    def old_model(self, text: str) -> np.ndarray:
        ids = self.vocab.encode(text)[: self.old.cfg.max_text_len]
        t = torch.tensor([ids], device=self.device)
        return self.old.generate(t, torch.zeros_like(t, dtype=torch.bool))[0].float().cpu().numpy()


@torch.no_grad()
def rank_of_truth(s2t, vocab, frames: np.ndarray, cand_in, cand_out, cand_pad, truth: int, device) -> int:
    src = torch.from_numpy(np.ascontiguousarray(frames[None], np.float32)).to(device)
    mem = s2t.encode(src).expand(cand_in.size(0), -1, -1)
    logits = s2t.decode(mem, cand_in, tgt_mask=_causal_mask(cand_in.size(1), device),
                        tgt_key_padding_mask=cand_pad).float()
    lp = logits.log_softmax(-1).gather(-1, cand_out.unsqueeze(-1)).squeeze(-1)
    score = lp.masked_fill(cand_pad, 0.0).sum(-1)
    return int((score > score[truth]).sum()) + 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--t2m", default="text2motion.pt")
    ap.add_argument("--old", default="signbridge_text2pose.pt")
    ap.add_argument("--s2t", default="signbridge_seq2seq_full.pt")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    device = torch.device("cuda")

    s2t, cfg, vocab, _ = load_model(MODELS / args.s2t, device)
    test = SplitData(Path(args.data_dir), "test")
    rng = np.random.default_rng(3)
    seen, picks = set(), []
    for i in rng.permutation(len(test)):
        k = normalise_text(test.text[i])
        if 3 <= len(k.split()) <= 12 and k not in seen and test.length(i) >= 8:
            seen.add(k)
            picks.append(int(i))
        if len(picks) >= args.n:
            break
    texts = [test.text[i] for i in picks]
    ids = [vocab.encode(t) for t in texts]
    L = max(len(x) for x in ids)
    tgt = torch.full((len(ids), L), vocab.pad_idx, dtype=torch.long)
    for k, x in enumerate(ids):
        tgt[k, : len(x)] = torch.tensor(x)
    cand_in = tgt[:, :-1].to(device)
    cand_out = tgt[:, 1:].to(device)
    cand_pad = cand_in == vocab.pad_idx
    cand_in = cand_in.masked_fill(cand_pad, vocab.eos_idx)

    gens = Generators(args, device, vocab)
    methods = {
        "real clip (ceiling)": lambda k: test.clip(picks[k]),
        "other sentence's clip (floor)": lambda k: test.clip(picks[(k + 1) % len(picks)]),
        "old frame-regression model": lambda k: gens.old_model(texts[k]),
        "new motion-code model (greedy)": lambda k: gens.new(texts[k], greedy=True),
        "new motion-code model (sampled)": lambda k: gens.new(texts[k], greedy=False, seed=k),
    }
    report = {"n": len(picks), "s2t": args.s2t, "t2m": args.t2m}
    for name, fn in methods.items():
        ranks, travel, fingers = [], [], []
        for k in range(len(picks)):
            fr = fn(k)
            ranks.append(rank_of_truth(s2t, vocab, fr, cand_in, cand_out, cand_pad, k, device))
            tv, fv = motion_stats(fr)
            travel.append(tv)
            fingers.append(fv)
        r = np.array(ranks)
        report[name] = {"top1": float((r == 1).mean()), "top5": float((r <= 5).mean()),
                        "median_rank": float(np.median(r)), "wrist_travel_per_s": float(np.mean(travel)),
                        "finger_variation": float(np.mean(fingers))}
        m = report[name]
        print(f"{name:34} top-1 {m['top1']:6.1%}  top-5 {m['top5']:6.1%}  median rank "
              f"{m['median_rank']:5.0f}/{len(picks)}  wrist travel {m['wrist_travel_per_s']:.2f}/s  "
              f"fingers {m['finger_variation']:.3f}", flush=True)
    out = ROOT / "results" / f"text2sign_backtranslation_{Path(args.t2m).stem}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
