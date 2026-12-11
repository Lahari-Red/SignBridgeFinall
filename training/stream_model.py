"""Streaming continuous ISL word recogniser (CTC).

Shared by training/train_stream_ctc.py and backend/stream.py.

Input: the 225-d per-frame layout of training/seqdata.py, reduced to what a
webcam reliably sees of a signer:
  * upper body joints 0..22 (face, shoulders, elbows, wrists, hand points), x/y only
    -- hips and legs (23..32) are dropped: a seated user's legs are out of frame
       and MediaPipe invents them, which wrecked the earlier sentence model;
  * both hands, 21 x 3 each, wrist-centred and palm-scaled as before;
  * two presence flags (left / right hand seen).
Output: per-frame log-probabilities over [blank] + word vocabulary; greedy CTC
decoding turns them into a word sequence, so words come out while signing
continues -- no pause is needed between signs.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

BODY_DIM = 99
HAND_DIM = 63
UPPER = 23                     # pose joints 0..22
IN_DIM = UPPER * 2 + 2 * HAND_DIM + 2   # 174


def reduce_features(feats: np.ndarray) -> np.ndarray:
    """(T, 225) seqdata features -> (T, 174) model input."""
    feats = np.asarray(feats, np.float32)
    T = len(feats)
    body = feats[:, :BODY_DIM].reshape(T, 33, 3)[:, :UPPER, :2].reshape(T, -1)
    hands = feats[:, BODY_DIM:]
    lp = (np.abs(hands[:, :HAND_DIM]).sum(1) > 0).astype(np.float32)[:, None]
    rp = (np.abs(hands[:, HAND_DIM:]).sum(1) > 0).astype(np.float32)[:, None]
    return np.concatenate([body, hands, lp, rp], 1)


@dataclass
class StreamConfig:
    vocab: list
    d_model: int = 256
    nhead: int = 4
    layers: int = 4
    ff: int = 1024
    dropout: float = 0.2
    max_len: int = 400

    def to_dict(self):
        return asdict(self)


class PosEnc(nn.Module):
    def __init__(self, d: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class StreamCTC(nn.Module):
    def __init__(self, cfg: StreamConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.inp = nn.Sequential(nn.Linear(IN_DIM * 2, d), nn.LayerNorm(d), nn.GELU())
        self.conv = nn.Sequential(
            nn.Conv1d(d, d, 5, padding=2), nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2), nn.GELU())
        self.pos = PosEnc(d, cfg.max_len)
        layer = nn.TransformerEncoderLayer(d, cfg.nhead, cfg.ff, cfg.dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(cfg.vocab) + 1)   # 0 = blank
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, pad_mask=None):
        """x: (B, T, IN_DIM) -> (B, T, V+1) log-probs."""
        vel = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
        h = self.inp(torch.cat([x, vel], -1))
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.pos(h))
        h = self.enc(h, src_key_padding_mask=pad_mask)
        return self.head(self.norm(h)).log_softmax(-1)


def greedy_ctc(logp: np.ndarray, vocab: list, min_prob: float = 0.0):
    """(T, V+1) log-probs -> list of (word, peak_frame, peak_prob)."""
    ids = logp.argmax(-1)
    out, prev = [], 0
    start = 0
    for t, k in enumerate(ids):
        if k != prev:
            if prev != 0:
                seg = logp[start:t, prev]
                j = int(seg.argmax())
                out.append((vocab[prev - 1], start + j, float(np.exp(seg[j]))))
            start = t
        prev = k
    if prev != 0:
        seg = logp[start:, prev]
        j = int(seg.argmax())
        out.append((vocab[prev - 1], start + j, float(np.exp(seg[j]))))
    return [w for w in out if w[2] >= min_prob]


def load_stream_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = StreamConfig(**ck["config"])
    m = StreamCTC(cfg).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, cfg, ck
