"""Ablation of the existing sign-to-text checkpoints. No training.

    python training/paper_task1_ablation.py

v3, v4, v5 and v6 are decoded once each, with beam width 5 (the width
already used by training/eval_isl_continuous.py and training/eval_robustness.py).
Nothing is chosen on the test split.

Held-out sets, copied from those scripts so the clips match:
  INCLUDE unseen signers — WordBank test clips (training/stitch_data.py)
  random 1-4 word sequences — numpy seed 7, 1000 sequences
  robustness — numpy seed 11, same augmentations and the same 300
    paused sentences as training/eval_robustness.py
  iSign test — data/sequences_isign_full, split "test"

Bootstrap: 1,000 resamples of the examples, seed 20261018, percentile
interval [2.5, 97.5]. Accuracy intervals resample clips or sentences.
BLEU and chrF intervals resample test sentences and recompute the corpus
score. Per-example outputs are written under results/paper/task1_raw/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import sacrebleu
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from eval_isl_continuous import decode as decode_text  # noqa: E402
from eval_robustness import (  # noqa: E402
    hold_mid,
    paused_sentence,
    resample,
    rest_pad,
)
from evaluate_seq2seq import batch_clips, load_model  # noqa: E402
from seqdata import SplitData  # noqa: E402
from stitch_data import WordBank, stitch  # noqa: E402
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"
DATA = ROOT / "data" / "sequences_isign_full"
INCLUDE = ROOT / "data" / "include"
OUT = ROOT / "results" / "paper"
RAW = OUT / "task1_raw"

CHECKPOINTS = [
    ("v3", "signbridge_seq2seq_v3.pt", "iSign only"),
    ("v4", "signbridge_seq2seq_v4.pt", "+INCLUDE, stitched"),
    ("v5", "signbridge_seq2seq_v5.pt", "+random-sequence training"),
    ("v6", "signbridge_seq2seq_v6.pt", "+robustness augmentation"),
]
BEAM = 5
N_BOOT = 1000
BOOT_SEED = 20261018
SEQ_SEED = 7
ROBUST_SEED = 11
N_SEQUENCES = 1000
N_PAUSED = 300


def ci_mean(values: np.ndarray, rng: np.random.Generator) -> dict:
    x = np.asarray(values, dtype=np.float64)
    point = float(x.mean()) if len(x) else float("nan")
    if len(x) == 0:
        return {"n": 0, "value": point, "lo": point, "hi": point}
    ix = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    stats = x[ix].mean(axis=1)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"n": int(len(x)), "value": point, "lo": float(lo), "hi": float(hi)}


def ci_micro(hits: np.ndarray, counts: np.ndarray, rng: np.random.Generator) -> dict:
    """Resample sentences, then recompute (sum of hits) / (sum of words)."""
    hits = np.asarray(hits, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    point = float(hits.sum() / counts.sum()) if counts.sum() else float("nan")
    ix = rng.integers(0, len(hits), size=(N_BOOT, len(hits)))
    stats = hits[ix].sum(axis=1) / np.maximum(counts[ix].sum(axis=1), 1)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"n": int(len(hits)), "value": point, "lo": float(lo), "hi": float(hi)}


def ci_corpus(hyps: list[str], refs: list[str], kind: str, rng: np.random.Generator) -> dict:
    def score(h, r):
        if kind == "bleu":
            return float(sacrebleu.corpus_bleu(h, [r]).score)
        return float(sacrebleu.corpus_chrf(h, [r]).score)

    point = score(hyps, refs)
    n = len(hyps)
    stats = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        ix = rng.integers(0, n, size=n)
        stats[b] = score([hyps[i] for i in ix], [refs[i] for i in ix])
        if b % 100 == 0:
            print(f"    {kind} bootstrap {b}/{N_BOOT}", flush=True)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"n": n, "value": point, "lo": float(lo), "hi": float(hi)}


def include_test_clips(bank: WordBank):
    words = sorted(w for w, s in bank.source.items() if s == "include")
    clips, truth = [], []
    for w in words:
        for c in bank.clips["test"].get(w, []):
            clips.append(c)
            truth.append(w)
    return words, clips, truth


def random_sequences(bank: WordBank, words: list[str]):
    rng = np.random.default_rng(SEQ_SEED)
    pool = [w for w in words if bank.clips["test"].get(w) and " " not in w]
    seqs = []
    for _ in range(N_SEQUENCES):
        ws = [pool[i] for i in rng.choice(len(pool), int(rng.integers(1, 5)), replace=False)]
        clips = [bank.clips["test"][w][int(rng.integers(len(bank.clips["test"][w])))] for w in ws]
        seqs.append((ws, stitch(clips, rng)))
    return seqs


def robustness_sets(clips, bank: WordBank, words: list[str]):
    """Same generator order as training/eval_robustness.py."""
    rng = np.random.default_rng(ROBUST_SEED)
    conditions = {
        "clean": clips,
        "rest_0.5s": [rest_pad(c, 0.5, rng) for c in clips],
        "rest_1.5s": [rest_pad(c, 1.5, rng) for c in clips],
        "slow_2x": [resample(c, 2.0)[:240] for c in clips],
        "fast_0.5x": [resample(c, 0.5) for c in clips],
        "hold_mid": [hold_mid(c, rng) for c in clips],
    }
    pool = [w for w in words if bank.clips["test"].get(w) and " " not in w]
    paused = []
    for _ in range(N_PAUSED):
        ws = [pool[i] for i in rng.choice(len(pool), int(rng.integers(2, 4)), replace=False)]
        chosen = [bank.clips["test"][w][int(rng.integers(len(bank.clips["test"][w])))] for w in ws]
        paused.append((ws, paused_sentence(chosen, rng)))
    return conditions, paused


def sequence_hits(word_lists, hyps):
    exact = []
    hit_n, word_n = [], []
    for ws, h in zip(word_lists, hyps):
        exact.append(h == " ".join(ws))
        found = [w in h.split() for w in ws]
        hit_n.append(sum(found))
        word_n.append(len(ws))
    return np.asarray(exact, dtype=np.float64), np.asarray(hit_n), np.asarray(word_n)


@torch.no_grad()
def decode_isign(model, cfg, vocab, device):
    split = SplitData(DATA, "test")
    refs = [normalise_text(t) for t in split.text]
    hyps = []
    n = len(refs)
    t0 = time.time()
    for i in range(0, n, 64):
        idx = range(i, min(i + 64, n))
        clips = [split.clip(k)[:: cfg.frame_stride] for k in idx]
        src, mask = batch_clips(clips, device)
        ids = model.beam_decode(
            src, vocab.bos_idx, vocab.eos_idx, beam=BEAM,
            max_len=cfg.max_tgt_len, src_key_padding_mask=mask,
        )
        hyps.extend(normalise_text(vocab.decode(x)) for x in ids)
        if i % 640 == 0:
            print(f"    iSign {i}/{n}  {time.time() - t0:.0f}s", flush=True)
    return hyps, refs


def evaluate_one(tag, filename, bank, clips, truth, seqs, conditions, paused, device):
    raw_path = RAW / f"{tag}.npz"
    if raw_path.is_file():
        print(f"{tag}: reusing {raw_path}", flush=True)
        return
    print(f"\n=== {tag} {filename} ===", flush=True)
    model, cfg, vocab, _ = load_model(MODELS / filename, device)
    t0 = time.time()
    saved = {"truth": np.array(truth)}
    for name, cs in conditions.items():
        hyps = decode_text(model, cfg, vocab, cs, device, beam=BEAM)
        saved[f"{name}_hyp"] = np.array(hyps)
        saved[f"{name}_right"] = np.array([h == t for h, t in zip(hyps, truth)], dtype=np.float64)
        print(f"  {name}: {saved[f'{name}_right'].mean():.3f}  {time.time() - t0:.0f}s", flush=True)
    word_lists = [ws for ws, _ in seqs]
    seq_hyps = decode_text(model, cfg, vocab, [c for _, c in seqs], device, beam=BEAM)
    exact, hit_n, word_n = sequence_hits(word_lists, seq_hyps)
    saved["seq_hyp"] = np.array(seq_hyps)
    saved["seq_ref"] = np.array([" ".join(ws) for ws in word_lists])
    saved["seq_exact"] = exact
    saved["seq_hits"] = hit_n
    saved["seq_words"] = word_n
    print(f"  sequences: recall {hit_n.sum() / word_n.sum():.3f} exact {exact.mean():.3f}", flush=True)
    paused_lists = [ws for ws, _ in paused]
    paused_hyps = decode_text(model, cfg, vocab, [c for _, c in paused], device, beam=BEAM)
    p_exact, p_hits, p_words = sequence_hits(paused_lists, paused_hyps)
    saved["paused_exact"] = p_exact
    saved["paused_hits"] = p_hits
    saved["paused_words"] = p_words
    print(f"  paused: recall {p_hits.sum() / p_words.sum():.3f} exact {p_exact.mean():.3f}", flush=True)
    hyps, refs = decode_isign(model, cfg, vocab, device)
    saved["isign_hyp"] = np.array(hyps)
    saved["isign_ref"] = np.array(refs)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_path, **saved)
    del model
    torch.cuda.empty_cache()
    print(f"  saved {raw_path}  {time.time() - t0:.0f}s", flush=True)


def summarise(tag, ingredient, rng: np.random.Generator) -> dict:
    z = np.load(RAW / f"{tag}.npz", allow_pickle=True)
    row = {"checkpoint": tag, "ingredient": ingredient}
    row["isolated_exact"] = ci_mean(z["clean_right"], rng)
    row["sequence_word_recall"] = ci_micro(z["seq_hits"], z["seq_words"], rng)
    row["sequence_exact"] = ci_mean(z["seq_exact"], rng)
    for name in ("clean", "rest_0.5s", "rest_1.5s", "slow_2x", "fast_0.5x", "hold_mid"):
        row[name] = ci_mean(z[f"{name}_right"], rng)
    row["paused_word_recall"] = ci_micro(z["paused_hits"], z["paused_words"], rng)
    row["paused_exact"] = ci_mean(z["paused_exact"], rng)
    hyps = [str(x) for x in z["isign_hyp"]]
    refs = [str(x) for x in z["isign_ref"]]
    print(f"{tag}: corpus intervals", flush=True)
    row["bleu"] = ci_corpus(hyps, refs, "bleu", rng)
    row["chrf"] = ci_corpus(hyps, refs, "chrf", rng)
    return row


def fmt(m: dict, digits: int = 1, scale: float = 100.0) -> str:
    return f"{m['value'] * scale:.{digits}f} [{m['lo'] * scale:.{digits}f}, {m['hi'] * scale:.{digits}f}]"


def write_tables(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    columns = [
        ("isolated_exact", "INCLUDE isolated exact"),
        ("sequence_word_recall", "1-4 word recall"),
        ("sequence_exact", "1-4 sequence exact"),
        ("clean", "clean"),
        ("rest_1.5s", "rest 1.5 s"),
        ("slow_2x", "half speed"),
        ("hold_mid", "held pose"),
        ("paused_word_recall", "paused word recall"),
        ("paused_exact", "paused sequence exact"),
        ("rest_0.5s", "rest 0.5 s"),
        ("fast_0.5x", "double speed"),
        ("bleu", "iSign BLEU"),
        ("chrf", "iSign chrF"),
    ]
    header = ["checkpoint", "ingredient"] + [name for _, name in columns]
    lines = [",".join(header)]
    for row in rows:
        cells = [row["checkpoint"], '"' + row["ingredient"].replace('"', "") + '"']
        for key, _ in columns:
            m = row[key]
            scale = 1.0 if key in ("bleu", "chrf") else 100.0
            cells.append(f"{m['value'] * scale:.4f}")
            cells.append(f"{m['lo'] * scale:.4f}")
            cells.append(f"{m['hi'] * scale:.4f}")
        # header was short; rewrite properly below
        lines.append("")
    # CSV has value, lo, hi for every metric.
    csv_header = ["checkpoint", "ingredient"]
    for key, name in columns:
        csv_header += [f"{key}", f"{key}_lo", f"{key}_hi"]
    csv_lines = [",".join(csv_header)]
    for row in rows:
        cells = [row["checkpoint"], '"' + row["ingredient"] + '"']
        for key, _ in columns:
            m = row[key]
            scale = 1.0 if key in ("bleu", "chrf") else 100.0
            cells += [f"{m['value'] * scale:.6f}", f"{m['lo'] * scale:.6f}", f"{m['hi'] * scale:.6f}"]
        csv_lines.append(",".join(cells))
    (OUT / "task1_ablation.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    def cell(row, key, digits=1):
        scale = 1.0 if key in ("bleu", "chrf") else 100.0
        d = 2 if key in ("bleu", "chrf") else digits
        return fmt(row[key], d, scale)

    md = [
        "# Task 1 — ablation of existing checkpoints",
        "",
        "Percentages except BLEU and chrF, which are corpus scores.",
        "Each cell is the point estimate and the bootstrap 95% interval",
        f"({N_BOOT} resamples, seed {BOOT_SEED}).",
        "Beam width 5. No threshold was changed.",
        "Ingredient names are the labels requested for these checkpoint files.",
        "",
        "| checkpoint | ingredient | isolated exact | 1–4 word recall | 1–4 sequence exact | rest 1.5 s | half speed | held pose | paused word recall | paused exact | iSign BLEU | iSign chrF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md.append(
            "| {checkpoint} | {ingredient} | {a} | {b} | {c} | {d} | {e} | {f} | {g} | {h} | {i} | {j} |".format(
                checkpoint=row["checkpoint"],
                ingredient=row["ingredient"],
                a=cell(row, "isolated_exact"),
                b=cell(row, "sequence_word_recall"),
                c=cell(row, "sequence_exact"),
                d=cell(row, "rest_1.5s"),
                e=cell(row, "slow_2x"),
                f=cell(row, "hold_mid"),
                g=cell(row, "paused_word_recall"),
                h=cell(row, "paused_exact"),
                i=cell(row, "bleu"),
                j=cell(row, "chrf"),
            )
        )
    md += [
        "",
        "Clean isolated accuracy is the same number as `isolated exact`",
        "(both are free decoding of the unmodified INCLUDE test clips).",
        "The CSV also has rest 0.5 s and double speed, which the robustness",
        "script computes and this run did not drop.",
        "",
        "Command: `python training/paper_task1_ablation.py`",
        "Raw per-example arrays: `results/paper/task1_raw/<checkpoint>.npz`",
        "",
    ]
    (OUT / "task1_ablation.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "task1_ablation.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available — refusing to run on CPU.")
    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}", flush=True)
    print("loading INCLUDE word bank (once)", flush=True)
    bank = WordBank(INCLUDE, DATA)
    words, clips, truth = include_test_clips(bank)
    print(f"INCLUDE test clips: {len(clips)}", flush=True)
    seqs = random_sequences(bank, words)
    conditions, paused = robustness_sets(clips, bank, words)
    RAW.mkdir(parents=True, exist_ok=True)
    for tag, filename, _ingredient in CHECKPOINTS:
        evaluate_one(tag, filename, bank, clips, truth, seqs, conditions, paused, device)
    rng = np.random.default_rng(BOOT_SEED)
    rows = [summarise(tag, ingredient, rng) for tag, _fn, ingredient in CHECKPOINTS]
    write_tables(rows)
    print(f"wrote {OUT / 'task1_ablation.md'}", flush=True)


if __name__ == "__main__":
    main()
