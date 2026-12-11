"""Transformer encoder-decoder for sign-to-text translation.

Encodes a variable-length sequence of per-frame landmark features and
decodes an English sentence auto-regressively.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn


@dataclass
class Seq2SeqConfig:
    """Hyperparameters for the Transformer model."""

    input_dim: int = 225          # pose (99) + left hand (63) + right hand (63)
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_src_len: int = 300        # frames
    max_tgt_len: int = 80         # tokens
    vocab_size: int = 0           # set after building vocab
    tokenizer: str = "word"       # "word" (vocab_seq2seq.json) or "spm"
    vocab_file: str = ""          # explicit vocab path (relative to repo root)
    frame_stride: int = 1         # keep every Nth frame
    use_velocity: bool = False    # append frame-to-frame deltas to the input
    input_norm: bool = False      # LayerNorm on the raw input features
    conv_frontend: bool = False   # temporal Conv1d block before the encoder
    ctc_head: bool = False        # encoder-side CTC head (auxiliary loss)
    norm_first: bool = False      # pre-LayerNorm: stable for large models

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Seq2SeqConfig:
        return cls(**json.loads(Path(path).read_text()))


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def apply_frame_stride(src, src_len: int, stride: int):
    """Keep every *stride*-th frame of one clip (numpy (T, D) array).
    Returns (subsampled_src, new_length)."""
    if stride <= 1:
        return src, int(src_len)
    return src[: int(src_len): stride], -(-int(src_len) // stride)

def _causal_mask(sz: int, device: torch.device) -> Tensor:
    """Boolean upper-triangular mask (True = blocked), matching the
    boolean key-padding masks so PyTorch doesn't mix mask types."""
    return torch.triu(
        torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1
    )


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al. 2017)."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10_000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------

class SignTranslationModel(nn.Module):
    """Transformer encoder-decoder: landmark features -> text tokens."""

    def __init__(self, cfg: Seq2SeqConfig):
        super().__init__()
        self.cfg = cfg

        in_dim = cfg.input_dim * (2 if cfg.use_velocity else 1)
        self.in_norm = nn.LayerNorm(in_dim) if cfg.input_norm else None
        self.src_proj = nn.Linear(in_dim, cfg.d_model)
        self.conv = (
            nn.Sequential(
                nn.Conv1d(cfg.d_model, cfg.d_model, 5, padding=2),
                nn.GELU(),
                nn.Conv1d(cfg.d_model, cfg.d_model, 5, padding=2),
                nn.GELU(),
            )
            if cfg.conv_frontend else None
        )
        self.tgt_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(
            cfg.d_model,
            max(cfg.max_src_len, cfg.max_tgt_len) + 10,
            cfg.dropout,
        )

        self.transformer = nn.Transformer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_encoder_layers=cfg.num_encoder_layers,
            num_decoder_layers=cfg.num_decoder_layers,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=cfg.norm_first,
        )
        self.out_proj = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.ctc_proj = (nn.Linear(cfg.d_model, cfg.vocab_size)
                         if cfg.ctc_head else None)

    # -- building blocks ------------------------------------------------

    def encode(self, src: Tensor,
               src_key_padding_mask: Tensor | None = None) -> Tensor:
        if src_key_padding_mask is not None:
            src = src.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
        if self.cfg.use_velocity:
            vel = torch.zeros_like(src)
            vel[:, 1:] = src[:, 1:] - src[:, :-1]
            if src_key_padding_mask is not None:
                vel = vel.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
            src = torch.cat([src, vel], dim=-1)
        if self.in_norm is not None:
            src = self.in_norm(src)
        x = self.src_proj(src)
        if self.conv is not None:
            x = x + self.conv(x.transpose(1, 2)).transpose(1, 2)
            if src_key_padding_mask is not None:
                x = x.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
        x = self.pos_enc(x)
        return self.transformer.encoder(
            x, src_key_padding_mask=src_key_padding_mask
        )

    def decode(self, memory: Tensor, tgt: Tensor,
               tgt_mask: Tensor | None = None,
               tgt_key_padding_mask: Tensor | None = None,
               memory_key_padding_mask: Tensor | None = None) -> Tensor:
        x = self.pos_enc(self.tgt_embed(tgt))
        out = self.transformer.decoder(
            x, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.out_proj(out)

    # -- teacher-forced forward pass ------------------------------------

    def forward(self, src: Tensor, tgt: Tensor,
                src_key_padding_mask: Tensor | None = None,
                tgt_key_padding_mask: Tensor | None = None) -> Tensor:
        """Returns logits of shape (B, T, vocab_size)."""
        tgt_mask = _causal_mask(tgt.size(1), tgt.device)
        memory = self.encode(src, src_key_padding_mask)
        return self.decode(
            memory, tgt,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

    def forward_with_ctc(self, src: Tensor, tgt: Tensor,
                         src_key_padding_mask: Tensor | None = None,
                         tgt_key_padding_mask: Tensor | None = None,
                         ) -> tuple[Tensor, Tensor | None]:
        """Like :meth:`forward` but also returns encoder CTC logits
        (B, S, vocab_size), or None when the model has no CTC head."""
        tgt_mask = _causal_mask(tgt.size(1), tgt.device)
        memory = self.encode(src, src_key_padding_mask)
        logits = self.decode(
            memory, tgt,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        ctc = self.ctc_proj(memory) if self.ctc_proj is not None else None
        return logits, ctc

    # -- greedy inference -----------------------------------------------

    @torch.no_grad()
    def greedy_decode(self, src: Tensor, bos_idx: int, eos_idx: int,
                      max_len: int = 80,
                      src_key_padding_mask: Tensor | None = None,
                      ) -> list[list[int]]:
        """Greedy auto-regressive decoding for a batch."""
        self.eval()
        memory = self.encode(src, src_key_padding_mask)
        B = src.size(0)
        device = src.device

        ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_mask = _causal_mask(ys.size(1), device)
            logits = self.decode(
                memory, ys,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1)          # (B,)
            next_tok = next_tok.masked_fill(finished, eos_idx)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_idx)
            if finished.all():
                break

        return [row.tolist() for row in ys]

    @torch.no_grad()
    def beam_decode(self, src: Tensor, bos_idx: int, eos_idx: int,
                    beam: int = 5, max_len: int = 80, alpha: float = 1.0,
                    src_key_padding_mask: Tensor | None = None,
                    return_scores: bool = False):
        """Batched beam search. Hypotheses are ranked by log-probability
        divided by length**alpha; with return_scores, also returns each
        winner's mean per-token log-probability (a confidence signal)."""
        self.eval()
        B, K = src.size(0), beam
        device = src.device
        memory = self.encode(src, src_key_padding_mask).repeat_interleave(K, 0)
        mem_mask = (src_key_padding_mask.repeat_interleave(K, 0)
                    if src_key_padding_mask is not None else None)
        ys = torch.full((B * K, 1), bos_idx, dtype=torch.long, device=device)
        scores = torch.zeros(B, K, device=device)
        scores[:, 1:] = float("-inf")
        finished = torch.zeros(B * K, dtype=torch.bool, device=device)
        base = (torch.arange(B, device=device) * K).unsqueeze(1)

        for _ in range(max_len):
            logits = self.decode(memory, ys, tgt_mask=_causal_mask(ys.size(1), device),
                                 memory_key_padding_mask=mem_mask)[:, -1].float()
            logp = logits.log_softmax(-1)
            logp[finished] = float("-inf")
            logp[finished, eos_idx] = 0.0
            V = logp.size(-1)
            cand = (scores.view(-1, 1) + logp).view(B, K * V)
            top, idx = cand.topk(K, dim=1)
            sel = (base + idx // V).view(-1)
            tok = (idx % V).view(-1, 1)
            ys = torch.cat([ys[sel], tok], dim=1)
            finished = finished[sel] | (tok.view(-1) == eos_idx)
            scores = top
            if finished.all():
                break

        is_eos = ys[:, 1:] == eos_idx
        first = torch.where(is_eos.any(1), is_eos.float().argmax(1),
                            torch.full_like(is_eos[:, 0], ys.size(1) - 1, dtype=torch.long))
        length = (first + 1).float().view(B, K)
        best = (scores / length.pow(alpha)).argmax(1)
        rows = (base.view(-1) + best)
        out = [ys[r].tolist() for r in rows]
        if return_scores:
            conf = (scores.gather(1, best.unsqueeze(1)).squeeze(1)
                    / length.gather(1, best.unsqueeze(1)).squeeze(1))
            return out, conf.tolist()
        return out
