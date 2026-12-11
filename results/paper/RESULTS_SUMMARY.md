# Results summary

Numbers below are from Task 1 only. Tasks 2–6 are not in this file yet.

## Task 1 — ablation of existing checkpoints

Command:

```
python training/paper_task1_ablation.py
```

Script: `training/paper_task1_ablation.py`
Table: `results/paper/tables.md` (same text as `results/paper/task1_ablation.md`)
CSV: `results/paper/task1_ablation.csv`
Full intervals: `results/paper/task1_ablation.json`
Per-example arrays: `results/paper/task1_raw/v3.npz`, `v4.npz`, `v5.npz`, `v6.npz`
Run log: `results/paper/task1_run.log`
Exit code 0. Wall time about 3.4 hours, most of it the corpus-score bootstrap.

Checkpoints, loaded as stored, one pass each:

- `models/signbridge_seq2seq_v3.pt`
- `models/signbridge_seq2seq_v4.pt`
- `models/signbridge_seq2seq_v5.pt`
- `models/signbridge_seq2seq_v6.pt`

The ingredient phrases in the table are the labels from the task request. This run did not re-read the training command that wrote each file.

Decoding: beam width 5, the width already used by `training/eval_isl_continuous.py` and `training/eval_robustness.py`. No confidence threshold was applied or changed. Nothing was selected on the test split.

Held-out sets:

- INCLUDE unseen signers: `WordBank` test clips in `training/stitch_data.py`. 1,139 clips.
- Random 1–4 word sequences: numpy seed 7, 1,000 sequences, same construction as `training/eval_isl_continuous.py`. Word recall is the micro average (hits over words). Sequence exact means the hypothesis equals the words joined by spaces.
- Robustness: numpy seed 11, same augmentation order and the same 300 paused sentences as `training/eval_robustness.py`.
- iSign test: `data/sequences_isign_full`, split `test`, 12,694 sentences. BLEU and chrF are sacrebleu corpus scores on text normalised the same way as training.

Bootstrap: 1,000 resamples, seed 20261018, percentiles 2.5 and 97.5. Accuracy resamples clips or sentences. Word recall resamples sentences and recomputes the micro average. BLEU and chrF resample sentences and recompute the corpus score. `isolated exact` and `clean` are the same 1,139 outcomes, resampled separately, so their intervals differ only by that second draw. The point estimates match.

| checkpoint | isolated exact | 1–4 word recall | 1–4 sequence exact | rest 1.5 s | half speed | held pose | paused word recall | paused exact | iSign BLEU | iSign chrF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 4.5 [3.3, 5.6] | 2.8 [2.3, 3.5] | 1.3 [0.7, 2.1] | 0.6 [0.2, 1.1] | 1.3 [0.7, 2.0] | 2.9 [1.9, 3.9] | 2.8 [1.7, 3.9] | 0.0 [0.0, 0.0] | 3.58 [3.41, 3.76] | 21.43 [21.24, 21.62] |
| v4 | 6.1 [4.7, 7.6] | 35.4 [33.9, 37.0] | 0.4 [0.1, 0.8] | 2.3 [1.5, 3.2] | 5.4 [4.1, 6.8] | 5.5 [4.2, 7.0] | 39.6 [36.3, 42.6] | 0.3 [0.0, 1.0] | 3.60 [3.43, 3.76] | 21.79 [21.58, 21.99] |
| v5 | 69.0 [66.2, 71.7] | 70.2 [68.2, 71.9] | 40.7 [37.6, 43.7] | 5.0 [3.9, 6.2] | 63.1 [60.3, 66.0] | 65.4 [62.8, 68.1] | 72.6 [69.2, 75.8] | 23.3 [18.7, 28.0] | 3.67 [3.51, 3.86] | 20.80 [20.61, 20.99] |
| v6 | 67.5 [64.8, 70.4] | 69.6 [67.9, 71.4] | 39.2 [36.2, 42.2] | 67.7 [65.1, 70.4] | 63.8 [61.2, 66.5] | 66.1 [63.3, 68.7] | 70.3 [66.9, 73.6] | 35.7 [30.7, 41.0] | 3.84 [3.65, 4.02] | 21.24 [21.03, 21.43] |

Also in the CSV, not repeated in the main table: rest 0.5 s is 1.9, 7.7, 67.6, 67.3 and double speed is 2.2, 5.7, 61.0, 65.8 for v3, v4, v5, v6. Intervals are in the CSV.

What changes between checkpoints, where the intervals do not overlap:

- v4 against v3: 1–4 word recall and paused word recall rise (about 3% to about 35–40%). Isolated exact and whole-sequence exact stay near the floor. iSign BLEU does not move.
- v5 against v4: isolated exact rises to 69%, 1–4 word recall to 70%, and whole-sequence exact to 41%. Half speed and a held pose rise with the clean number. A 1.5 s rest does not: it stays at 5%.
- v6 against v5: the 1.5 s rest rises from 5.0% to 67.7%. Paused-sequence exact rises from 23.3% to 35.7%. Clean isolated accuracy, 1–4 word recall, and 1–4 sequence exact do not separate (the intervals overlap). iSign BLEU intervals overlap. chrF intervals do not: 20.80 [20.61, 20.99] versus 21.24 [21.03, 21.43].

v3 paused exact is 0 of 300 sentences, so every resample is 0 and the interval is [0.0, 0.0].

The INCLUDE signer split is approximate. Consecutive recording numbers form a run, and the last two runs of a word are held out when that word has at least four runs. Of 262 labels, 45 have seven runs; the count ranges from 1 to 8. Labels with fewer than four runs are not held out.

The saved weights are the epoch with the lowest iSign validation loss. For the robustness fine-tune that is epoch 12 (validation loss 4.482). Epochs 1, 4, 8, and 12 of that fine-tune were also scored on these INCLUDE clips, so the INCLUDE numbers are held-out development results. The iSign test sentences were not used to choose the epoch.

Paired bootstrap of iSign-test BLEU, v6 minus v5, same 12,694 hypotheses, 1,000 resamples, seed 20261018: 0.17 [0.04, 0.29]. Command: `python training/paper_paired_bleu.py`. File: `results/paper/paired_bleu.json`.

Production back-translation intervals, same 300 sentences and seed 3 as `training/eval_text2sign.py`, 1,000 resamples, seed 20261018. Command: `python training/paper_production_ci.py`. File: `results/paper/production_ci.json`.

| condition | top-1 | top-5 | median rank | wrist travel |
|---|---:|---:|---:|---:|
| real clip | 5.3 [3.0, 7.7] | 8.7 [5.7, 12.0] | 80 [64, 93] | 2.07 [1.90, 2.29] |
| mismatched clip | 0.7 [0.0, 1.7] | 2.0 [0.7, 3.7] | 148 [137, 164] | same recordings |
| frame regression | 0.0 [0.0, 0.0] | 2.0 [0.7, 3.7] | 150.5 [137.5, 168.0] | 0.30 [0.30, 0.31] |
| greedy codes | 0.7 [0.0, 1.7] | 3.3 [1.7, 5.3] | 142 [122, 159] | 0.09 [0.08, 0.10] |
| sampled codes | 1.0 [0.0, 2.3] | 3.3 [1.7, 5.7] | 138 [120.5, 146.5] | 0.54 [0.51, 0.56] |

To rebuild the table from the saved arrays, without decoding again:

```
python training/reproduce_tables.py
```

That command recomputes the corpus intervals, which took most of the 3.4 hours. `--rerun` decodes the four checkpoints again.
