"""Smoke test for the sentence-translation pipeline.

Uses synthetic data — no real dataset or MediaPipe needed.
Should finish in seconds and validate that every component connects correctly.

    python training/smoke_test_seq2seq.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# Ensure training/ is on the path (same convention as the other scripts).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_seq2seq import Seq2SeqConfig, SignTranslationModel
from vocab import Vocabulary


def main() -> None:
    print("smoke_test_seq2seq: starting\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")

    # ── 1. Vocabulary ──────────────────────────────────────────────
    sentences = [
        "hello world",
        "good morning",
        "how are you",
        "thank you very much",
        "nice to meet you",
        "please sit down",
        "i am fine",
        "see you later",
    ]
    vocab = Vocabulary.build(sentences)
    assert len(vocab) >= 4 + len(set(" ".join(sentences).split())), (
        f"vocab too small: {len(vocab)}"
    )

    enc = vocab.encode("hello world")
    dec = vocab.decode(enc)
    assert dec == "hello world", f"round-trip failed: {dec!r}"
    print(f"  vocab size: {len(vocab)}, round-trip OK")

    # Save / load round-trip
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_vocab = f.name
    vocab.save(tmp_vocab)
    vocab2 = Vocabulary.load(tmp_vocab)
    assert vocab2.encode("hello world") == enc
    Path(tmp_vocab).unlink()
    print("  vocab save/load OK")

    # ── 2. Synthetic dataset ───────────────────────────────────────
    N, INPUT_DIM, MAX_FRAMES = 40, 225, 50
    np.random.seed(42)
    torch.manual_seed(42)

    src_data, src_lens, tgt_data = [], [], []
    for i in range(N):
        slen = np.random.randint(10, MAX_FRAMES + 1)
        src_data.append(np.random.randn(slen, INPUT_DIM).astype(np.float32))
        src_lens.append(slen)
        tgt_data.append(vocab.encode(sentences[i % len(sentences)]))

    # Pad source
    src_padded = np.zeros((N, MAX_FRAMES, INPUT_DIM), dtype=np.float32)
    src_mask = np.ones((N, MAX_FRAMES), dtype=bool)  # True = padding
    for i in range(N):
        sl = src_lens[i]
        src_padded[i, :sl] = src_data[i]
        src_mask[i, :sl] = False

    # Pad target
    max_tgt_len = max(len(t) for t in tgt_data)
    tgt_padded = np.full((N, max_tgt_len), vocab.pad_idx, dtype=np.int64)
    tgt_pmask = np.ones((N, max_tgt_len), dtype=bool)
    for i in range(N):
        tl = len(tgt_data[i])
        tgt_padded[i, :tl] = tgt_data[i]
        tgt_pmask[i, :tl] = False

    src_t = torch.from_numpy(src_padded).to(device)
    tgt_t = torch.from_numpy(tgt_padded).to(device)
    src_mask_t = torch.from_numpy(src_mask).to(device)
    tgt_pmask_t = torch.from_numpy(tgt_pmask).to(device)
    print(
        f"  synthetic data: {N} samples, "
        f"src ({MAX_FRAMES},{INPUT_DIM}), tgt max len {max_tgt_len}"
    )

    # ── 3. Model ───────────────────────────────────────────────────
    cfg = Seq2SeqConfig(
        input_dim=INPUT_DIM,
        d_model=64,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=128,
        dropout=0.0,
        max_src_len=MAX_FRAMES,
        max_tgt_len=max_tgt_len + 5,
        vocab_size=len(vocab),
    )
    model = SignTranslationModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params:,}")

    # Forward pass
    tgt_in = tgt_t[:, :-1]
    tgt_out = tgt_t[:, 1:]
    tgt_pad_mask = tgt_pmask_t[:, :-1]

    logits = model(
        src_t, tgt_in,
        src_key_padding_mask=src_mask_t,
        tgt_key_padding_mask=tgt_pad_mask,
    )
    assert logits.shape == (N, tgt_in.size(1), len(vocab)), (
        f"bad logits shape: {logits.shape}"
    )
    print(f"  forward pass OK: logits {tuple(logits.shape)}")

    # ── 4. Training loop (overfit on the small set) ────────────────
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    losses: list[float] = []

    model.train()
    for step in range(1, 101):
        opt.zero_grad()
        logits = model(
            src_t, tgt_in,
            src_key_padding_mask=src_mask_t,
            tgt_key_padding_mask=tgt_pad_mask,
        )
        loss = loss_fn(logits.reshape(-1, len(vocab)), tgt_out.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 25 == 0:
            print(f"    step {step:3}  loss {loss.item():.4f}")

    assert losses[-1] < losses[0], (
        f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
    print(f"  training OK: {losses[0]:.4f} -> {losses[-1]:.4f}")

    # ── 5. Greedy decoding ─────────────────────────────────────────
    model.eval()
    decoded = model.greedy_decode(
        src_t[:4], vocab.bos_idx, vocab.eos_idx,
        max_len=max_tgt_len,
        src_key_padding_mask=src_mask_t[:4],
    )
    for i, ids in enumerate(decoded):
        text = vocab.decode(ids)
        print(f"    sample {i}: {text!r}")
    print("  greedy decode OK")

    # ── 6. Config save / load ──────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_cfg = f.name
    cfg.save(tmp_cfg)
    cfg2 = Seq2SeqConfig.load(tmp_cfg)
    assert cfg2.d_model == cfg.d_model and cfg2.vocab_size == cfg.vocab_size
    Path(tmp_cfg).unlink()
    print("  config save/load OK")

    print("\nsmoke test passed")


if __name__ == "__main__":
    main()
