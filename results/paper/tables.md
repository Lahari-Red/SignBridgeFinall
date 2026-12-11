# Task 1 — ablation of existing checkpoints

Percentages except BLEU and chrF, which are corpus scores.
Each cell is the point estimate and the bootstrap 95% interval
(1000 resamples, seed 20261018).
Beam width 5. No threshold was changed.
Ingredient names are the labels requested for these checkpoint files.

| checkpoint | ingredient | isolated exact | 1–4 word recall | 1–4 sequence exact | rest 1.5 s | half speed | held pose | paused word recall | paused exact | iSign BLEU | iSign chrF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | iSign only | 4.5 [3.3, 5.6] | 2.8 [2.3, 3.5] | 1.3 [0.7, 2.1] | 0.6 [0.2, 1.1] | 1.3 [0.7, 2.0] | 2.9 [1.9, 3.9] | 2.8 [1.7, 3.9] | 0.0 [0.0, 0.0] | 3.58 [3.41, 3.76] | 21.43 [21.24, 21.62] |
| v4 | +INCLUDE, stitched | 6.1 [4.7, 7.6] | 35.4 [33.9, 37.0] | 0.4 [0.1, 0.8] | 2.3 [1.5, 3.2] | 5.4 [4.1, 6.8] | 5.5 [4.2, 7.0] | 39.6 [36.3, 42.6] | 0.3 [0.0, 1.0] | 3.60 [3.43, 3.76] | 21.79 [21.58, 21.99] |
| v5 | +random-sequence training | 69.0 [66.2, 71.7] | 70.2 [68.2, 71.9] | 40.7 [37.6, 43.7] | 5.0 [3.9, 6.2] | 63.1 [60.3, 66.0] | 65.4 [62.8, 68.1] | 72.6 [69.2, 75.8] | 23.3 [18.7, 28.0] | 3.67 [3.51, 3.86] | 20.80 [20.61, 20.99] |
| v6 | +robustness augmentation | 67.5 [64.8, 70.4] | 69.6 [67.9, 71.4] | 39.2 [36.2, 42.2] | 67.7 [65.1, 70.4] | 63.8 [61.2, 66.5] | 66.1 [63.3, 68.7] | 70.3 [66.9, 73.6] | 35.7 [30.7, 41.0] | 3.84 [3.65, 4.02] | 21.24 [21.03, 21.43] |

Clean isolated accuracy is the same number as `isolated exact`
(both are free decoding of the unmodified INCLUDE test clips).
The CSV also has rest 0.5 s and double speed, which the robustness
script computes and this run did not drop.

Command: `python training/paper_task1_ablation.py`
Raw per-example arrays: `results/paper/task1_raw/<checkpoint>.npz`
