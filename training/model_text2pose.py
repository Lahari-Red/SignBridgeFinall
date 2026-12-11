"""Transformer text -> sign-pose generator (speech/text -> avatar direction).

Encoder: English sentence (SentencePiece ids).
Decoder: autoregressive over pose frames in the shared 225-d layout from
training/seqdata.py; each step predicts the next frame plus an
end-of-signing probability. Output frames can be retargeted onto the VRM
avatar with training/retarget.py (directions only are used).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from model_seq2seq import PositionalEncoding, _causal_mask


@dataclass
class Text2PoseConfig:
    vocab_size: int = 0
    pose_dim: int = 225
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_text_len: int = 160
    max_frames: int = 240
    vocab_file: str = ""

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


class Text2PoseModel(nn.Module):
    def __init__(self, cfg: Text2PoseConfig):
        super().__init__()
        self.cfg = cfg
        self.text_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pose_in = nn.Sequential(nn.Linear(cfg.pose_dim, cfg.d_model), nn.GELU(),
                                     nn.Linear(cfg.d_model, cfg.d_model))
        self.pos_enc = PositionalEncoding(
            cfg.d_model, max(cfg.max_text_len, cfg.max_frames) + 10, cfg.dropout)
        self.transformer = nn.Transformer(
            d_model=cfg.d_model, nhead=cfg.nhead,
            num_encoder_layers=cfg.num_encoder_layers,
            num_decoder_layers=cfg.num_decoder_layers,
            dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout,
            batch_first=True,
        )
        self.pose_out = nn.Linear(cfg.d_model, cfg.pose_dim)
        self.stop_out = nn.Linear(cfg.d_model, 1)
        # Learned "start" frame fed to the decoder before the first real frame.
        self.start = nn.Parameter(torch.zeros(cfg.pose_dim))

    def encode(self, text: Tensor, text_pad: Tensor) -> Tensor:
        return self.transformer.encoder(self.pos_enc(self.text_embed(text)),
                                        src_key_padding_mask=text_pad)

    def decode(self, memory: Tensor, text_pad: Tensor, prev: Tensor,
               prev_pad: Tensor | None = None) -> tuple[Tensor, Tensor]:
        x = self.pos_enc(self.pose_in(prev))
        h = self.transformer.decoder(
            x, memory, tgt_mask=_causal_mask(prev.size(1), prev.device),
            tgt_key_padding_mask=prev_pad, memory_key_padding_mask=text_pad)
        return self.pose_out(h), self.stop_out(h).squeeze(-1)

    def forward(self, text: Tensor, text_pad: Tensor, poses: Tensor,
                pose_pad: Tensor) -> tuple[Tensor, Tensor]:
        """Teacher forcing: predicts frames 0..T-1 from [start, frames 0..T-2]."""
        start = self.start.expand(poses.size(0), 1, -1)
        prev = torch.cat([start, poses[:, :-1]], dim=1)
        return self.decode(self.encode(text, text_pad), text_pad, prev, pose_pad)

    @torch.no_grad()
    def generate(self, text: Tensor, text_pad: Tensor, max_frames: int | None = None,
                 stop_threshold: float = 0.5, min_frames: int = 6) -> list[Tensor]:
        """Autoregressive generation; returns one (T_i, pose_dim) tensor per item."""
        self.eval()
        max_frames = max_frames or self.cfg.max_frames
        memory = self.encode(text, text_pad)
        B = text.size(0)
        prev = self.start.expand(B, 1, -1)
        frames: list[Tensor] = []
        done = torch.zeros(B, dtype=torch.bool, device=text.device)
        lengths = torch.full((B,), max_frames, dtype=torch.long, device=text.device)
        for t in range(max_frames):
            pose, stop = self.decode(memory, text_pad, prev)
            nxt = pose[:, -1]
            frames.append(nxt)
            ended = (torch.sigmoid(stop[:, -1]) > stop_threshold) & ~done & (t + 1 >= min_frames)
            lengths[ended] = t + 1
            done |= ended
            if done.all():
                break
            prev = torch.cat([prev, nxt.unsqueeze(1)], dim=1)
        out = torch.stack(frames, dim=1)
        return [out[b, : int(lengths[b])] for b in range(B)]
