"""Replay recorded live segments (data/live_dumps, written when the backend runs
with SIGNBRIDGE_DUMP_DIR) through the streaming CTC recogniser, emulating the
live sliding window, and print the words it would have emitted and when.

    python training/replay_live_dumps.py [--ckpt models/stream_ctc.pt]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "backend"))

from stream_model import greedy_ctc, load_stream_model, reduce_features  # noqa: E402
import stream as S  # noqa: E402

FRAME_MS = S.FRAME_MS


def replay(model, vocab, feats, device):
    step = max(1, int(round(S.STEP_MS / FRAME_MS)))
    committed, out = [], []
    for end in list(range(6, len(feats) + 1, step)) + [len(feats)]:
        win = feats[max(0, end - S.WINDOW_FRAMES): end]
        t0 = (end - len(win)) * FRAME_MS
        t_end = (end - 1) * FRAME_MS
        final = end == len(feats)
        with torch.no_grad():
            lp = model(torch.from_numpy(reduce_features(win)[None]).to(device))[0].float().cpu().numpy()
        last_t = committed[-1][1] if committed else -1e18
        for w, k, p in greedy_ctc(lp, vocab):
            tw = t0 + k * FRAME_MS
            if (not final and tw > t_end - S.COMMIT_LAG_MS) or tw <= last_t + 200 or p < S.MIN_PROB:
                continue
            if any(cw == w and abs(ct - tw) < S.SAME_WORD_MS for cw, ct in committed[-3:]):
                continue
            committed.append((w, tw))
            last_t = tw
            out.append(f"{w}@{tw / 1000:.1f}s(+{(t_end - tw) / 1000:.1f}s,p{p:.2f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "stream_ctc.pt"))
    ap.add_argument("--dumps", default=str(ROOT / "data" / "live_dumps"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ck = load_stream_model(args.ckpt, device)
    print(f"{Path(args.ckpt).name} step {ck.get('step')} vocab {len(cfg.vocab)}")
    for f in sorted(glob.glob(str(Path(args.dumps) / "*.npz"))):
        feats = np.load(f)["features"].astype(np.float32)
        old = json.load(open(f[:-4] + ".json"))
        words = replay(model, cfg.vocab, feats, device)
        print(f"{Path(f).stem} ({len(feats) / 12.5:.1f}s) old: {old['best']!r}\n   new: {' '.join(words) or '(nothing)'}")


if __name__ == "__main__":
    main()
