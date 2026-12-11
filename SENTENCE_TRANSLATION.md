# Sentence-Level Translation (iSign → English)

This is a **separate track** from the existing word-level LSTM classifier.
The word classifier (`training/model.py`, `training/train.py`) recognises
individual ISL signs from hand landmarks; this track translates **whole
signed sentences** into English text using a Transformer encoder-decoder.

## Architecture

| Component | Detail |
|---|---|
| **Input** | Per-frame MediaPipe landmarks: 33 Pose × 3 + 21 Left-Hand × 3 + 21 Right-Hand × 3 = **225 features/frame** |
| **Encoder** | Transformer encoder (default: 4 layers, 256-dim, 8 heads) |
| **Decoder** | Transformer decoder (auto-regressive, teacher-forced during training) |
| **Output** | Word-level English text |

## Files

| File | Purpose |
|---|---|
| `training/vocab.py` | Word-level vocabulary (encode / decode / save / load) |
| `training/model_seq2seq.py` | Transformer model + `Seq2SeqConfig` dataclass |
| `training/preprocess_isign.py` | iSign videos + CSV → `.npz` features |
| `training/train_seq2seq.py` | Training loop (GPU, teacher forcing, early stopping) |
| `training/evaluate_seq2seq.py` | BLEU + WER evaluation on the test split |
| `training/smoke_test_seq2seq.py` | Synthetic-data sanity check (no dataset needed) |
| `training/retokenize_seq2seq.py` | Rebuild target tokens (SentencePiece or word) without re-extracting landmarks |
| `sentence_demo/app.py`, `index.html` | Standalone demo site: test-clip browser + upload/webcam (port 5055) |

## Quick start

```bash
# 0. Smoke test (no data needed, finishes in seconds)
python training/smoke_test_seq2seq.py

# 1. Inspect the annotation CSV
python training/preprocess_isign.py \
    --annotation-file path/to/iSign_v1.1.csv --inspect-only

# 2. Preprocess a small subset
python training/preprocess_isign.py \
    --zip-parts path/to/iSign-videos_v1.1_part_aa path/to/iSign-videos_v1.1_part_ab \
    --annotation-file path/to/iSign_v1.1.csv \
    --limit 200

# 3. Subword targets (1000-piece SentencePiece, train split only)
python training/retokenize_seq2seq.py --tokenizer spm --vocab-size 1000

# 4. Train (CUDA only) — the current best configuration
python training/train_seq2seq.py --d-model 128 --nhead 4 --layers 2 --ff 512 \
    --dropout 0.3 --frame-stride 2 --noise 0.02 --velocity --input-norm --conv \
    --ctc-weight 0.3 --epochs 80 --patience 12

# 5. Evaluate (CUDA only): BLEU, chrF, WER, input ablation, samples
python training/evaluate_seq2seq.py --samples 15

# 6. Demo site on http://127.0.0.1:5055
python sentence_demo/app.py
```

Landmark extraction uses MediaPipe on the CPU (its Windows build has no GPU
support) and runs in parallel (`--workers`); training, evaluation and the
demo's model inference refuse to run without CUDA.

## Current results (5000-clip medium run)

4996/5000 clips preprocessed (4 had no detections); splits 3804 / 500 / 692.

| Model | BLEU | chrF | WER | Loss rise with another clip's landmarks |
|---|---|---|---|---|
| Word vocab, 9.2M params (first attempt) | 0.10 | 5.9 | 93.2% | ~0 (ignores the video) |
| **Subword + motion + conv + CTC, 1.5M params** | **0.37** | **14.4** | 118.5% | **+0.32** |

The model uses the video, but mainly to recognise the *type* of video
(news vs. textbook lesson) rather than individual signs; outputs are
not yet usable translations. See `results/seq2seq_translations.txt`.

## Data flow

```
iSign MP4 clips + iSign_v1.1.csv
        │  preprocess_isign.py
        ▼
data/sequences_seq2seq/{train,val,test}.npz
models/vocab_seq2seq.json
models/seq2seq_config.json
        │  train_seq2seq.py
        ▼
models/signbridge_seq2seq.pt
        │  evaluate_seq2seq.py
        ▼
results/seq2seq_metrics.json
```

## Dataset

The [iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) dataset
(Joshi et al., ACL 2024 Findings) contains 127 237 ISL video clips paired
with English translations. The videos are stored as split-ZIP parts; see
the dataset README for reassembly instructions.

Splits are made by `video_id` (the prefix of each UID before the last `-`)
so that all segments from the same source video stay in the same split,
preventing data leakage.

## Existing code — untouched

The following files belong to the word-level LSTM pipeline and are **not
modified** by this track:

- `training/model.py`, `training/train.py`, `training/preprocess.py`
- `training/evaluate.py`, `training/features.py`, `training/collect_data.py`
- `models/signbridge_lstm.pt` (when trained)
