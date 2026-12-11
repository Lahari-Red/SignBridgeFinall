# Handoff brief: English-to-ISL production

For the Introduction, Research Gap, and Literature Review of a short Springer Nature paper. Scope is typed English, or a finished Indian-English (`en-IN`) browser transcript, through recorded-motion retrieval, a Transformer fallback, motion decoding, and avatar playback. Sign-to-text, camera recognition, and bidirectional translation are out of scope.

Labels used below: **Fact** (code, checkpoint, or saved result), **Interpretation** (a reading of those facts), **Unknown** (not established).

## 1. Project overview

**Fact.** The live path accepts a string and returns a sequence of avatar motion items. Typed text and a final speech transcript both call `POST /api/text-to-signs` (`frontend/src/App.tsx`, `submitText`; `frontend/src/hooks/useSpeech.ts`, `useSpeechRecognition("en-IN")`; `backend/app.py`, `api_text_to_signs`).

**Fact.** The handler calls `SentenceTranslator.text_to_tokens` (`backend/sentence.py`). That function plays a stored sign when a recording matches, and calls a text-to-motion Transformer only for a run of words that match nothing.

**Fact.** Output is parent-relative bone quaternions on a VRM avatar, plus a provenance flag. Generated items set `generated: true` and `verified: false` (`_generated_sentence_token`). Four ISLRTC captures are `verified: true` in `avatar/signs/registry.json`. On a stitched recording, `verified` means arm tracks were solved (`_to_definition`), not that a signer approved the label.

**Interpretation.** The use case is English-to-sign production for a hearing person typing or speaking, with the avatar as the display. The research problem is how to prefer recorded ISL motion and still return motion when the lexicon misses, without calling the generated part a verified sign.

**Out of scope.** Speech recognition quality, sign-to-text accuracy, and any claim that the avatar output has been rated by ISL signers.

## 2. Architecture

```mermaid
flowchart LR
  A[Typed English or final en-IN transcript] --> B[normalise_text and function-word list]
  B --> C[Greedy longest span at this index]
  C --> D{Hit?}
  D -->|ISLRTC or reviewed sentence| P[Separate playback token]
  D -->|INCLUDE, iSign word, or spotted slice| E[Landmark clip run]
  E --> F[Three-frame blend inside the run]
  F --> R[Retarget to parent-relative quaternions]
  D -->|No| G[Join consecutive unmatched words]
  G --> H[Text2Motion samples motion codes]
  H --> I[MotionVQ decode]
  I --> J[Denormalise and cap at 240 frames]
  J --> R
  P --> Q[Avatar player, 260 ms between items]
  R --> Q
  Q --> L[Label recorded or generated]
```

**Fact.** Normalisation is `normalise_text` in `training/vocab.py`: lower case, curly apostrophe to straight, most punctuation removed, whitespace collapsed.

**Fact.** `ISL_UNSIGNED` in `backend/sentence.py` drops a, an, the, is, am, are, was, were, be, been, to, of, do, does, did, will, would, shall. The code comment calls this ISL grammar. Treat it as a project heuristic.

**Fact.** At the current index, spans of length at least 2 are tried from longest to shortest (`text_to_tokens`). The first hit is kept. There is no score and no global segmentation. If none hit, one word is tried, including `word_forms` and a rewrite of listed negations to `no`.

**Fact.** `_resolve` returns on the first success, in this order:

1. Verified ISLRTC JSON (`_captured_token`).
2. INCLUDE landmark clip (`_include_clip`).
3. iSign clip whose full text equals a line of `backend/sentences.txt` (`_real_clip_definition`). `"what is your name"` is forced to no clip (`CLIP_OVERRIDES`).
4. iSign clip whose entire text is that one word (`_isign_word_clip`). Only when the span length is 1. A strict pass rejects clips longer than 62 frames or with wrist motion outside (0.06, 0.5]. If that pass fails, the length cap is dropped. `i` and `come` are banned (`WORD_OVERRIDES`).
5. Spotted slice `results/spotted/<word>.npy`. Only when the span length is 1. All `ok` rows play. Score below 0.2 is still played, and the source string says the cut was uncertain (`SPOT_SURE`).

Hits 1 and 3 are playback tokens. They are not stitched. Hits 2, 4, and 5 are 225-d landmark arrays and are concatenated inside a run. `transition(..., 3)` in `training/stitch_data.py` inserts three frames. The live path does not call `stitch()`, which time-warps. Between tokens the player waits 260 ms (`INTER_SIGN_GAP_MS` in `App.tsx`).

**Fact.** A gap of unmatched words is one call to `Text2Motion.generate(..., greedy=False)` (`_generated_sentence_token`). Recorded clips do not enter that call.

**Fact.** `Retargeter` in `training/retarget.py` negates landmark y and z, aims the upper arm from shoulder to elbow and the lower arm from elbow to wrist, builds the palm from wrist and knuckles, and stores parent-relative quaternions (x, y, z, w). Nearly antiparallel directions use a half-turn about a fixed axis.

## 3. Datasets

Counts are from manifests, not from guessing how many samples a folder holds.

| Source | Role | Count | Split rule |
|---|---|---|---|
| iSign v1.1 poses | Trains MotionVQ and Text2Motion. Also supplies sentence clips, single-word clips, and the sentences that were spotted | 127,237 CSV rows. 391 empty texts and 83 poses with no body removed. **126,763 clips, 6,058 videos.** Train 101,141, val 12,928, test 12,694 | By video id, about 10% of clips targeted for val and for test, seed 17. UID overlap across splits: 0. Video-id overlap: 0. Same normalised English text still overlaps: 476 train–val, 439 train–test, 230 val–test |
| INCLUDE local landmarks | Retrieval only. Not used to train MotionVQ or Text2Motion | **4,284 clips, 263 unique normalised labels** | No split at playback. Every row is indexed |
| ISLRTC captures | Highest-priority retrieval. Prebuilt quaternions | **4 verified** (HELLO, YES, NO, THANK_YOU). HELP is unverified | Playback only |
| Sentence list | Keys into iSign clips | **74 lines.** All 74 strings occur at least once in the iSign metas. 38 occur in all three splits | Index searches train, val, and test |
| Single-word iSign clips | Retrieval when the whole clip text is one word | 3,045 train, 410 val, 386 test clips. **2,284 unique strings** across splits | Same three-split index |
| Spotted slices | One window cut from a training sentence | **1,937 words**, each with an `.npy`. **443** have score ≥ 0.2 | Built from the train split only |

**Fact.** `data/sequences_isign_full/data_config.json` names the source “iSign v1.1 pre-extracted poses (MediaPipe Holistic).” `preprocess_report.json` holds the counts above. Frames are 225-d at 12.5 fps, capped at 240 frames during preprocessing (2,578 clips were truncated).

**Fact.** Joshi et al. (2024) state 118,228 video–English pairs. The file read here, `iSign_v1.1.csv`, has 127,237 rows. The pipeline does not invent rows. Why v1.1 is larger than 118,228 is **unknown**. Do not describe 126,763 as a subset of 118,228.

**Fact.** Sridhar et al. (2020) report 4,287 INCLUDE videos and 263 signs. The local meta has 4,284 clips and 263 normalised labels. The three-video gap is **unknown**. Alias rules can map one label onto more than one retrieval key. That expanded count was not computed.

**Fact.** Retrieval of iSign word clips and listed sentences scans train, validation, and test (`_load_sentences`). An evaluation of the full system on iSign test text is not leakage-free unless those test clips are removed from the index. Spotted slices, INCLUDE, and the ISLRTC tracks are not taken from the iSign test split.

**Unknown.** No licence file was found beside the loaders. Cite the dataset papers. Do not invent a licence grant.

## 4. Models

Both checkpoints were opened. Their stored configs match the classes below.

### Text2Motion

**Fact.** Class `Text2Motion` in `training/train_text2motion.py`. Checkpoint `models/text2motion.pt`: epoch **8**, validation negative log-likelihood **5.419308943694982**. History file `models/text2motion_history.json` has 16 epochs. Epoch 8 is the minimum validation NLL. Non-pad code accuracy at that row is **0.07305**. That accuracy is not stored in the checkpoint.

**Fact.** Pre-norm Transformer (`norm_first=True`): 4 encoder layers, 6 decoder layers, width 512, 8 heads, feed-forward 2048, dropout 0.1. Sinusoidal positions, then dropout 0.1. Encoder layer: self-attention then feed-forward. Decoder layer: causal self-attention, cross-attention to the text memory, then feed-forward. The project code does not set the feed-forward activation. Installed PyTorch 2.11 defaults to ReLU. The checkpoint does not store the activation.

**Fact.** Text embedding is 4000 by 512, padding index 0. Motion embedding is 515 by 512, padding index 512. Valid codes are 0–511. Pad, BOS, and EOS are 512, 513, and 514. SentencePiece pad, BOS, EOS, and unknown are 0, 1, 2, and 3. The output linear map is 512 to 515. Embeddings are not tied. Limits are 96 text tokens and 62 codes. Parameter count from constructing the class with this config: **40,411,651**. That count is not a field in the checkpoint.

**Fact.** Training uses iSign train clips only for the weight update, and the val split for the loss that selects the checkpoint. A pair is kept only if the frozen MotionVQ encoder yields at least two codes and SentencePiece yields at least one id. That filtered count is **unknown**. Loss is cross-entropy with `label_smoothing=0.1` and `ignore_index=512`. Decoder input is BOS plus the codes. With probability 0.15 those input codes, not the targets, are replaced by a random valid code. AdamW, learning rate 3e-4, betas (0.9, 0.98), weight decay 0.01, batch 128, gradient clip 1.0, bfloat16, warmup 2,000 steps, then cosine toward 5% of the peak. Optimizer and corruption rate are in the script, not in the checkpoint.

**Fact.** The model predicts a sequence of motion-code ids conditioned on the uncovered span. It does not predict landmark coordinates directly, and it is not called when retrieval succeeded.

### MotionVQ

**Fact.** Class `MotionVQ` in `training/motion_vq.py`. Checkpoint `models/motion_vq.pt`: step **44000**, validation reconstruction **0.43490058183670044**. History `models/motion_vq_history.json` agrees, and continues to step 60,000 with worse validation values. Codes used in that validation estimate: 510 of 512. Parameter count from the class: **18,533,089**.

**Fact.** Input and output are 225-d frames. Two stride-2 stages, so one code is four frames (0.32 s). Encoder: Conv1d 225 to 512, then two stride-2 convolutions each followed by residual blocks with dilations 1, 3, and 9. Decoder reverses that with dilations 9, 3, and 1, nearest upsample by 2, and a final convolution to 225. Codebook: 512 vectors in R^512, nearest by squared Euclidean distance. Training loss is blockwise L1, plus 0.5 times L1 on frame differences, plus 0.02 times commitment. The codebook moves by EMA, decay 0.99, not by a codebook loss. Data are random 64-frame crops from iSign train clips of at least 8 frames. Validation is eight cached val batches, not a full pass. AdamW, learning rate 2e-4, weight decay 0.

**Fact.** At inference, `decode` embeds the ids and runs the decoder. `_generated_sentence_token` then applies stored standard deviation and mean and cuts at 240 frames. Decoding does not check that the pose is an ISL sign.

### What is not this system

**Fact.** `signbridge_seq2seq_v6.pt` is a sign-to-text reader. It is not called by `text_to_tokens`. Do not put its accuracy in this paper’s results. It appears only if you must name the judge inside the back-translation file, and then only as an instrument.

## 5. Evaluation

**Fact.** One production-side test is archived: `results/text2sign_backtranslation_text2motion.json`, protocol `training/eval_text2sign.py`. N = **300** iSign test sentences, 3–12 words, at least 8 frames, seed 3, duplicate normalised texts removed. The judge is `signbridge_seq2seq_full.pt`. It sums token log-probabilities of each of the 300 sentences given the motion. Rank is 1 plus the number of candidates with a strictly higher score. Retrieval, stitching, and the avatar are not in this test.

| Motion | Top-1 | Top-5 | Median rank | Wrist travel per second | Finger variation |
|---|---:|---:|---:|---:|---:|
| Real test clip | 0.05333 | 0.08667 | 80 | 2.0676 | 0.3763 |
| Next sentence’s real clip | 0.00667 | 0.02000 | 148 | 2.0676 | 0.3763 |
| Frame-regression model | 0 | 0.02000 | 150.5 | 0.3045 | 0.1280 |
| Motion codes, greedy | 0.00667 | 0.03333 | 142 | 0.0876 | 0.0333 |
| Motion codes, sampled | 0.01000 | 0.03333 | 138 | 0.5369 | 0.2040 |

**Fact.** Floor and ceiling share wrist-travel and finger numbers because the floor is a rotation of the same 300 clips. The frame-regression model is conditioned with BOS and EOS. The motion-code model is not. Sampled decoding in the script is seeded. Live decoding is not.

**Interpretation.** The judge ranks real motion first only 5.3% of the time. A gap between real and generated ranks is therefore hard to read as “the sign is wrong” or “the sign is right.” Wrist travel is a magnitude, not a linguistic score.

**Fact.** No retrieval-coverage table, latency log, screenshot, or video is in the repository. No expert rating is stored.

**Interpretation, not a result.** A developer has described an informal visual comparison of some retrieved and generated examples with reference signing. No sample size was recorded. Do not convert that into an accuracy.

**Fact.** Validation numbers in section 4 are fit statistics. They are not test-set ISL quality.

## 6. Limitations

**Fact, leakage.** The retrieval index includes iSign train, validation, and test clips for listed sentences and single-word clips. Do not report a full-system score on iSign test text as unseen-clip generalisation unless the test clips are removed from the index first. The 300-sentence generator test does not use that index, so it does not have this leak.

**Fact.** The same English string can appear in more than one split (section 3). Clip ids and video ids do not overlap.

**Fact.** 1,494 of 1,937 spotted slices have score below 0.2 and are still played. They are labelled uncertain in the source string, not excluded.

**Fact.** There is no evaluation by fluent ISL signers in the repository. Animation playback is not evidence that the sign is linguistically correct. `verified: true` on a stitch means arms were solved.

**Fact.** The only automatic comparison uses a weak judge and does not measure the retrieval policy. Coverage of ordinary English is unmeasured. The filtered Text2Motion training-set size is unmeasured. Inference latency is unmeasured.

**Fact.** The generator’s sampled wrist travel (0.54 per second) is below real clips (2.07). That is the strongest quantitative limit on the fallback that the files support. It is not a meaning score.

## 7. Introduction and literature-review brief

### Motivation that the files support

**Interpretation.** Recorded ISL motion should be played when a clip exists, because a copied recording is an actual performance. A text-to-pose network is still needed for words the indexes miss. The network’s motion should be labelled generated, because the stored comparison shows it is smaller than real signing and is not certified.

### Gap that can be argued, not proved unique

**Interpretation.** Published production models generate a pose for the whole utterance (Saunders et al., 2020) or predict discrete body-motion codes from text with no sign-language recording index (Zhang et al., 2023). Pose stitching has been used to pretrain sign-to-text translation (Joshi et al., 2025), which is the opposite direction. A paper can say this system instead retrieves first, under a fixed source order and a longest-span rule, and generates only the gap. It cannot say no one else has done that until a search record says so.

### Contribution candidates that are implemented

1. Longest-span retrieval with a fixed order: ISLRTC, INCLUDE, reviewed iSign sentence, iSign word, spotted slice (`_resolve`).
2. The Transformer is called only on the unmatched span (`flush_gap`), not instead of a found recording.
3. Generated items are marked generated and not verified in the player.
4. Heterogeneous recordings are placed in one sequence, with a three-frame blend only inside a landmark-clip run.
5. A 300-sentence comparison shows the fallback’s rank and wrist travel relative to real clips, under a judge that also fails on real clips.

Items 1–4 are code facts. Item 5 is one saved test of the generators, not of the hybrid policy. None of 1–4 has a published head-to-head against another system in this repository.

### Related-work themes

- ISL resources: iSign (sentence pairs) and INCLUDE (isolated signs). State the local counts separately from the papers’ counts.
- Text-to-pose sign production and back-translation as an evaluation idea, with the ceiling reported.
- Discrete motion codes (VQ-VAE, then a Transformer) as the fallback design, not as a new invention.
- Stitching word clips, and how this use differs from using stitches to train a sign-to-text model.
- Why a copied clip is not the same thing as a linguistically verified sign.

### Citations checked against publisher or paper pages

| Work | Use in the introduction | Record |
|---|---|---|
| Joshi, Mohanty, Kanakanti, Mangla, Choudhary, Barbate, and Modi. iSign: A Benchmark for Indian Sign Language Processing. Findings of ACL 2024, pp. 10827–10844. DOI `10.18653/v1/2024.findings-acl.643` | Sentence-level ISL–English data. The paper states 118,228 pairs. | PDF states 118,228. Local v1.1 CSV is larger. |
| Sridhar, Ganesan, Kumar, and Khapra. INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. ACM MM 2020, pp. 1366–1375. DOI `10.1145/3394171.3413528` | Isolated ISL signs used here only as a retrieval tier. | Paper: 4,287 videos, 263 signs. Local meta: 4,284 clips, 263 labels. |
| Saunders, Camgöz, and Bowden. Progressive Transformers for End-to-End Sign Language Production. ECCV 2020. DOI `10.1007/978-3-030-58621-8_40` | End-to-end text-to-pose production and back-translation. Contrast: they generate every frame. | Publisher page checked. |
| Joshi, Sharma, Singh, and Modi. PoseStitch-SLT. EMNLP 2025. DOI `10.18653/v1/2025.emnlp-main.698` | Stitching word poses. Contrast: their task is sign-to-text pretraining. The local comment in `training/stitch_data.py` points at this line of work. | Anthology page checked. |
| Zhang, Zhang, Cun, Zhang, Zhao, Lu, Shen, and Shan. Generating Human Motion from Textual Descriptions with Discrete Representations. CVPR 2023, pp. 14730–14740. DOI `10.1109/CVPR52729.2023.01415` | VQ-VAE plus code prediction, including input corruption. The training docstring says “As in T2M-GPT.” Contrast: not ISL, and not gated by a recording index. | CVPR Open Access author list. An arXiv version lists a slightly different author set. Use the CVPR list. |
| Kudo and Richardson. SentencePiece. EMNLP 2018 system demonstrations, pp. 66–71. DOI `10.18653/v1/D18-2012` | Text tokeniser. | Anthology page checked. |

**Not re-fetched, so do not attach a DOI yet.** Vaswani et al., Attention Is All You Need, NeurIPS 2017, preprint arXiv:1706.03762. Van den Oord, Vinyals, and Kavukcuoglu, Neural Discrete Representation Learning, NeurIPS 2017. The title and the NeurIPS page `papers.nips.cc/paper/7210-neural-discrete-representation-learning` were seen. The author line was not in the snippet. Confirm on the PDF.

### Claims to avoid

- The system signs arbitrary English correctly, or covers “almost all” sentences.
- Real-time performance, robustness, or state of the art.
- Expert or user-study validation.
- That 126,763 is the paper’s 118,228, or that local INCLUDE is exactly 4,287 videos.
- That retrieval, Transformers, VQ-VAE, or stitching are individually new.
- That back-translation proves the fallback is semantically wrong or right.
- A leakage-free full-system test on iSign test text, unless the index is changed first.
- Recognition accuracies from `signbridge_seq2seq_v6.pt` or the robustness JSON files.

## 8. Evidence index

| Fact | Where |
|---|---|
| Shared HTTP entry for typed text and final transcript | `frontend/src/App.tsx` `submitText`; `useSpeech.ts` `useSpeechRecognition`; `backend/app.py` `api_text_to_signs` |
| Retrieval order and greedy span | `backend/sentence.py` `text_to_tokens`, `_resolve` |
| Function-word list and overrides | `ISL_UNSIGNED`, `CLIP_OVERRIDES`, `WORD_OVERRIDES` |
| Three-frame blend | `training/stitch_data.py` `transition`; called from `_stitched_token` |
| Fallback call, sampling, denormalise, 240-frame cap | `_generated_sentence_token` |
| Transformer class and training | `training/train_text2motion.py` `Text2Motion`, `batches`, `main` |
| Saved Transformer epoch and NLL | `models/text2motion.pt`; agrees with `models/text2motion_history.json` epoch 8 |
| VQ class and loss | `training/motion_vq.py` `MotionVQ`, `Quantizer`, `recon_loss` |
| Saved VQ step and reconstruction | `models/motion_vq.pt`; agrees with `models/motion_vq_history.json` step 44000 |
| 225-d layout, 12.5 fps, 240-frame cap | `training/seqdata.py` |
| iSign counts and split rule | `data/sequences_isign_full/preprocess_report.json`; `training/preprocess_isign_poses.py` |
| INCLUDE clip and label counts | `data/include/include_meta.npz` |
| Spot count and train-only mining | `results/spotted/index.jsonl`; `training/sign_spotting.py` `spot` |
| ISLRTC verified set | `avatar/signs/registry.json` |
| 300-sentence protocol and numbers | `training/eval_text2sign.py`; `results/text2sign_backtranslation_text2motion.json` |
| Index includes test clips | `backend/sentence.py` `_load_sentences` |
| Bone solver | `training/retarget.py` `Retargeter` |

## Unresolved before drafting

1. Why `iSign_v1.1.csv` has 127,237 rows while the 2024 paper states 118,228 pairs. Do not explain it in the paper until the release note or CSV is checked.
2. Why the local INCLUDE meta has 4,284 clips rather than 4,287, and how many retrieval keys aliases add.
3. The Text2Motion pair count after the two-code filter. It is not in the history file.
4. Which recognition checkpoint wrote `results/spotted/`. The index does not name it.
5. Whether the feed-forward activation should be stated. It is ReLU in the current library and is not stored in the checkpoint.
6. A licence statement for iSign and INCLUDE, from the dataset pages, not from this repository.
7. Confirm the VQ-VAE author line on the NeurIPS PDF before that citation is frozen.
