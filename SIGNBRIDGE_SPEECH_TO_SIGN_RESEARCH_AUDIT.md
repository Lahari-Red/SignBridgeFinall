# SignBridge speech-to-sign research audit

Status: read-only audit for a Springer Nature manuscript. Application code, datasets, checkpoints, and existing result files were not modified. No model was trained and no new evaluation was launched.

Proposed title: **SignBridge: Retrieval-Based Indian Sign Language Production with a Transformer Fallback**

Scope of this audit: English text, or a finished `en-IN` browser transcript, to avatar motion. Sign-to-text recognition, camera recognition, and `signbridge_seq2seq_v6.pt` are not contributions. The one place a sign-to-text checkpoint appears is as the judge inside an already saved production evaluation. That use is documented as an evaluation instrument, not as a system claim.

## 1. Executive summary and central research question

**Question.** How can a sign-production system use recorded ISL motion wherever a recording exists, and still produce motion for English spans that have no recording, without presenting that generated motion as a verified ISL sign?

The implemented system answers this with three mechanisms. None of them is individually new.

1. **Hierarchical longest-span retrieval.** `SentenceTranslator.text_to_tokens` and `_resolve` in `backend/sentence.py` walk the normalised word sequence and keep the longest span that hits a recording index. The index order is verified ISLRTC capture, INCLUDE clip, reviewed iSign sentence, isolated iSign word clip, then a spotted slice of an iSign sentence.
2. **Discrete-motion fallback.** A run of words that misses every index is encoded by `Text2Motion` (`models/text2motion.pt`) into motion-code ids. `MotionVQ.decode` (`models/motion_vq.pt`) turns those ids into 225-d frames. This path is implemented and has been exercised on individual sentences in a development session. It is not a controlled coverage experiment.
3. **Provenance.** Generated tokens set `generated: true` and `verified: false`, with a source string that says the motion is not a verified ISL sign (`backend/sentence.py`, `_generated_sentence_token`). The avatar card reads that flag (`frontend/src/components/AvatarBlock.tsx`). Recorded clips are not thereby certified as linguistically correct: several indexes are automatic cuts, and the code itself rejects some of them after manual viewing (`CLIP_OVERRIDES`, `WORD_OVERRIDES`).

What is demonstrated is the pipeline and one offline comparison of generators (`results/text2sign_backtranslation_text2motion.json`). What is not demonstrated is that an arbitrary English sentence is signed correctly, or that the fallback motion is recognisable as the missing word.

## 2. Verified repository map

| Role | Path | Evidence status |
|---|---|---|
| HTTP entry | `backend/app.py`, `POST /api/text-to-signs` | Implemented. Calls only `SENTENCE.text_to_tokens`. |
| Retrieval, stitch, fallback, retarget | `backend/sentence.py` | Implemented. |
| Three-frame blend | `training/stitch_data.py`, `transition` | Implemented. Called with `n=3` from `_stitched_token`. |
| Text-to-motion model | `training/train_text2motion.py`, class `Text2Motion` | Implemented. Checkpoint `models/text2motion.pt`. |
| Training log | `models/text2motion_history.json` | 16 epochs recorded. Lowest validation NLL is epoch 8. |
| VQ-VAE | `training/motion_vq.py`, class `MotionVQ` | Implemented. Checkpoint `models/motion_vq.pt`. |
| VQ log | `models/motion_vq_history.json` | Steps through 60,000. Lowest logged validation reconstruction is step 44,000. |
| Frame-regression baseline | `training/model_text2pose.py` | Used only inside the back-translation script, not on the live request path. |
| Back-translation | `training/eval_text2sign.py`, `results/text2sign_backtranslation_text2motion.json` | One saved run, \(N=300\). |
| Speech input | `frontend/src/hooks/useSpeech.ts`, `frontend/src/App.tsx` | A final transcript is submitted once to the same HTTP endpoint as typed text. |
| Provenance UI | `frontend/src/components/AvatarBlock.tsx` | `generated` changes the card text. |
| ISLRTC captures | `avatar/signs/registry.json` | Four `verified: true` signs: HELLO, YES, NO, THANK_YOU. HELP is `verified: false`. |
| Sentence list | `backend/sentences.txt` | 74 lines. Used as an exact-string index, not as a generative grammar. |

The live production path does not import `signbridge_seq2seq_v6.pt`. The back-translation script loads `signbridge_seq2seq_full.pt` as a judge (`training/eval_text2sign.py`).

## 3. Speech-to-sign system architecture

Executed path, as implemented:

1. Typed text, or `useSpeechRecognition("en-IN")` once `isFinal` is set (`frontend/src/hooks/useSpeech.ts`, `frontend/src/App.tsx` `submitText`).
2. `POST /api/text-to-signs` with `{text}` (`backend/app.py`).
3. `normalise_text` (`training/vocab.py`): lower case, curly apostrophes mapped, punctuation removed except in-word apostrophes and decimal points, whitespace collapsed.
4. Split on spaces. Tokens in `ISL_UNSIGNED` are omitted. This set is `a, an, the, is, am, are, was, were, be, been, to, of, do, does, did, will, would, shall` (`backend/sentence.py`). The source comment states this as an ISL grammar fact. That comment is stronger than the evidence in the repository. For the paper, call it a project-specific omission list.
5. Negations in `NEGATIONS` are rewritten to the single candidate `no`. Other words also try `word_forms` (irregular map, then crude suffix stems and a plural expansion).
6. Longest-span retrieval (`text_to_tokens` / `_resolve`).
7. Recorded hits are stitched. Misses are grouped into contiguous gaps and each gap is one transformer call.
8. `_to_definition` smooths landmarks, solves arm and finger bones (`training/retarget.py`, `Retargeter`), and stores parent-relative quaternions.
9. The browser fetches the JSON and plays it on `vaani.vrm` (`frontend/src/components/avatar/VRMAvatar.tsx`).

Speech recognition is an input device. It is not part of the production model.

## 4. Retrieval and motion-assembly algorithm

### 4.1 Priority

For a candidate string \(s\), `_resolve` returns on the first hit:

| Order | Index | What it is | Linguistic status in this repo |
|---|---|---|---|
| 1 | `_captured_registry` | ISLRTC JSON whose registry entry has `verified: true` | Manually captured from named reference video. Four signs. |
| 2 | `self.include` | INCLUDE landmark take, trimmed, chosen by a hand-and-body visibility score inside the 20th–80th percentile of lengths | Recorded isolated signs. Not re-certified in this audit against the signer video. |
| 3 | `self.clips` | iSign clip whose normalised full text equals a line of `sentences.txt`, then `_pick_clip` | Some uids were overridden after watching (`CLIP_OVERRIDES`). `"what is your name"` is forced to no clip. |
| 4 | `self.word_clips` | iSign clip whose entire text is that one word, then `_isign_word_clip` | Automatic. Strict pass rejects clips longer than 62 frames or with wrist motion outside \((0.06, 0.5]\). If that pass returns nothing, a non-strict pass is used. This is why the 71-frame iSign clip `07285daf5fd0-164`, text `weather`, is now eligible. `WORD_OVERRIDES` sets `i` and `come` to no iSign word clip. |
| 5 | `self.spotted` | `results/spotted/<word>.npy` if `index.jsonl` has `ok: true` and the word is not in `SPOT_REJECT` (`colleges`) | A slice of a longer sentence. If `score < 0.2` and the word is not in `SPOT_ACCEPT` (`college`, `study`), the source string says the spotter was not sure. The slice is still played. |

`_resolve` is called first on every span of length \(\ge 2\), longest first. Only if no multi-word span matches does the algorithm take the single word, skip it if it is in `ISL_UNSIGNED`, and try morphological forms.

A hit at priority 1 or 3 becomes a playable token immediately (already an avatar JSON, or a retargeted sentence clip). A hit at priority 2, 4, or 5 is a landmark array and is held for stitching.

### 4.2 Pseudocode

```
words <- normalise(text).split()
i <- 0
items <- []
while i < len(words):
    matched <- false
    for span = len(words)-i down to 2:
        hit <- resolve(join(words[i:i+span]), single=false)
        if hit is not None:
            items.append(hit); i <- i+span; matched <- true; break
    if not matched:
        w <- words[i]; i <- i+1
        if w in UNSIGNED: continue
        hit <- first resolve(form, single=true) over candidates(w)
        items.append(hit if hit else Uncovered(w))

tokens <- []
run <- []; gap <- []
for item in items + [END]:
    if item is Clip:
        flush gap through Text2Motion; append item to run
    else if item is Uncovered:
        flush run through stitch; append word to gap
    else:
        flush gap; flush run; if item is Token: tokens.append(item)
return tokens
```

`flush run` concatenates landmark clips with a 3-frame blend and retargets once. `flush gap` calls `_generated_sentence_token` on the joined uncovered words. If generation returns nothing, each word is returned as not playable.

### 4.3 Concatenation

Let a clip be \(C \in \mathbb{R}^{T \times 225}\). Blocks are body \([0,99)\), left hand \([99,162)\), right hand \([162,225)\). For the last frame \(a\) of the clip so far and the first frame \(b\) of the next clip, and for each block \(B\) present in both,

\[
u_k^{(B)} = \left(1-\frac{k+1}{4}\right) a^{(B)} + \frac{k+1}{4} b^{(B)}, \quad k=0,1,2.
\]

Blocks absent on either side stay zero. The live path does not time-warp the clips. The training helper `stitch` in `training/stitch_data.py` does resample and uses a random gap; that helper is not what `/api/text-to-signs` calls.

Recorded clips are copied motion. Copying does not prove that the English label is the sign being performed. The spotter scores and the manual overrides exist because that check has already failed for some items.

### 4.4 Retarget

`Retargeter` (`training/retarget.py`) maps MediaPipe axes \((x \text{ right}, y \text{ down}, z \text{ away})\) to VRM axes by negating \(y\) and \(z\). Each arm bone is the shortest rotation taking the VRM rest direction onto the shoulder–elbow or elbow–wrist vector. The hand is a basis from wrist, index, pinky, and middle knuckle. Finger bones follow the MediaPipe chains. World rotations become parent-relative quaternions \((x,y,z,w)\). Frames with no body are skipped. A definition is marked `verified` inside `_to_definition` if any arm bone received keys and the duration is positive. The fallback then forces `verified` back to false. So `verified: true` on a stitched clip means “arms were solved,” not “a person certified the sign.”

## 5. Text2Motion architecture and training

Source: `training/train_text2motion.py`. Weights: `models/text2motion.pt`. History: `models/text2motion_history.json`.

### 5.1 Module

Pre-norm `torch.nn.Transformer`, `batch_first=True`, `norm_first=True`. Counted by constructing `Text2Motion(T2MConfig())` in this audit: **40,411,651** parameters. That count uses the dataclass defaults, which match the architecture described below. The checkpoint config object was read in an earlier session of this project (epoch 8, `val_nll` 5.419308943694982) and was not re-opened during this audit. The history file independently shows epoch 8 as the minimum validation NLL.

| Piece | Value |
|---|---|
| Text embedding | `Embedding(4000, 512)`, `padding_idx=0` |
| Code embedding | `Embedding(515, 512)`, `padding_idx=512` |
| Positions | Sinusoidal, base 10000, then dropout 0.1. Maximum length allocated is \(\max(96,62)+10\) |
| Encoder | 4 layers, \(d=512\), 8 heads, feed-forward 2048, dropout 0.1 |
| Decoder | 6 layers, same widths. Causal upper-triangular boolean mask. Memory and target padding masks |
| Output | `Linear(512, 515)` |
| Text limit | 96 SentencePiece ids |
| Code limit | 62 generated codes |

Each pre-norm layer is LayerNorm, multi-head attention, residual and dropout, then LayerNorm, Linear–ReLU–Linear, residual and dropout. The decoder adds cross-attention to encoder memory. PyTorch’s default activation is ReLU. Head dimension is \(512/8=64\).

### 5.2 Two id spaces

These must not be merged in the paper.

- SentencePiece (`training/vocab.py`, `SubwordVocab`): pad 0, BOS 1, EOS 2, UNK 3. Inference calls `encode(..., add_bos=False, add_eos=False)`. The encoder padding mask is `text == 0`.
- Motion codes: ids \(0,\ldots,511\) are real codes. Pad is 512, BOS is 513, EOS is 514. The code-side padding mask is `codes == 512`. Cross-entropy `ignore_index` is 512.

A text pad of 0 is not a motion code. Motion code 0 is a legal code. Generation sets the logits of ids 512 and 513 to \(-\infty\), and also the logit of 514 until three codes have been produced.

### 5.3 Inference

`_generated_sentence_token` calls `generate(..., greedy=False)`. Defaults in `Text2Motion.generate`: temperature 0.7, top-\(p\) 0.9, minimum 3 codes, maximum 62. Nucleus sampling keeps the smallest prefix of the sorted distribution whose cumulative mass reaches 0.9, then draws one id. No generator seed is passed on the live path, so repeated calls differ. The back-translation script does pass `manual_seed`.

The model is invoked only on a gap: a contiguous sequence of words for which `_resolve` failed. If every word retrieved a clip, `Text2Motion` is not called.

### 5.4 Training objective as implemented

Teacher forcing. Input codes are `[BOS] + z`. With probability 0.15, each position of \(z\) in that input (not the target) is replaced by a uniform draw from \(\{0,\ldots,511\}\). The target is \(z\) followed by EOS, padded with 512.

The loss call is `CrossEntropyLoss(ignore_index=512, label_smoothing=0.1)` on decoder logits, in bfloat16 autocast, then `.float()` before the loss. Optimiser: AdamW, learning rate \(3\times 10^{-4}\), betas \((0.9, 0.98)\), weight decay 0.01, batch 128, gradient clip 1.0. The schedule is linear warmup over 2,000 steps, then a cosine that decays toward 5% of the peak. Early stopping patience is 8. The history runs 16 epochs and the best validation NLL is epoch 8 (5.4193). Epoch 8 code accuracy on non-pad targets is 0.073. Clips that encode to fewer than 2 codes, or whose text encodes to empty, are dropped before training (`train_text2motion.py`).

The paper should not expand label smoothing beyond “PyTorch cross-entropy with `label_smoothing=0.1` and `ignore_index=512`.” The exact distribution of the smoothed mass over the 515 logits is the library’s implementation, and this audit did not re-derive it.

## 6. MotionVQ architecture and decoding

Source: `training/motion_vq.py`. History: `models/motion_vq_history.json`. The history minimum is step 44,000, validation reconstruction 0.43490058183670044, with 510 of 512 codes used in that validation estimate. Training continued to the default 60,000 steps; later logged values are higher, and the script writes the checkpoint only when validation improves. Parameter count of `MotionVQ(VQConfig())`: **18,533,089**.

### 6.1 Representation

A frame is 225 floats at 12.5 fps. Body: 33 joints, centred at the midpoint of the shoulders, divided by shoulder width (`training/seqdata.py`, `norm_body`). Each hand: 21 joints relative to the wrist, divided by the wrist-to-middle-knuckle distance (`norm_hand`). A block that was not detected is all zeros. Before the VQ, each dimension is standardised by the mean and standard deviation of train frames in which that block was present (`feature_stats`). Undetected block entries are set back to 0 after standardisation. Decode inverts the standardisation with the stored mean and standard deviation (`eval_text2sign.py`, `Generators.new`; live path in `_generated_sentence_token`).

### 6.2 Network

Stride \(2^{2}=4\) frames per code (0.32 s).

Encoder: Conv1d \(225 \to 512\), kernel 3, padding 1. Then twice: Conv1d \(512 \to 512\), kernel 4, stride 2, padding 1, followed by three residual blocks with dilations \(3^0, 3^1, 3^2\). Then Conv1d \(512 \to 512\), kernel 3. A residual block is GELU, dilated Conv1d kernel 3, GELU, Conv1d kernel 1, added to the input.

Codebook: 512 vectors in \(\mathbb{R}^{512}\). Index is nearest neighbour under squared Euclidean distance. Training updates are EMA with decay 0.99. A code whose count falls below \(10^{-3}\) of the mean count is copied from a random valid encoder vector in the batch. The commitment term in the loss is the mean squared distance from the encoder vector to the stopped codebook vector, multiplied by \(\beta=0.02\). There is no codebook loss; the codebook moves by EMA. The decoder input uses the straight-through estimator `encoder + (quantised - encoder).detach()`.

Decoder: Conv1d \(512 \to 512\), kernel 3. Then twice, in reverse dilation order: three residual blocks, nearest upsample by 2, Conv1d \(512 \to 512\), kernel 3. Then GELU and Conv1d \(512 \to 225\), kernel 3.

Reconstruction loss, `recon_loss`: L1 on each present block, plus \(0.5\) times L1 on first differences where both frames of the pair are present, summed and divided by the number of present block-frames. Validation reported in the history is this reconstruction term, not the commitment term. Eight validation batches are cached. Crop length is 64 frames. Optimiser AdamW, learning rate \(2\times 10^{-4}\), weight decay 0, clip 1.0, warmup 1,000 steps, cosine toward 10% of the peak.

`decode` at inference embeds the id sequence and runs the decoder. It reconstructs a pose sequence. Nothing in that function checks that the pose is a recognisable ISL sign.

Live output is truncated to `MAX_FRAMES` (240) in `_generated_sentence_token`.

## 7. Mathematical methodology

Let the raw string be \(u\). Normalisation \(N\) is the function `normalise_text`. \(N(u)=(w_1,\ldots,w_n)\). Let \(U\) be `ISL_UNSIGNED`. A candidate form function \(F(w)\) is \(\{w\}\) union `word_forms(w)`, or \(\{\text{no}\}\) if \(w\) is in `NEGATIONS`.

A recording index is a partial function \(R_k\) from strings to motion clips, for \(k \in \{1,\ldots,5\}\) in the priority of section 4.1. Retrieval at position \(i\) is

\[
(s_i^\star, k_i^\star) = \arg\max_{(s,k): s=w_i\cdots w_{i+s-1},\; R_k(s)\neq\emptyset} s
\]

with ties broken by smaller \(k\), and the search restricted to \(s\ge 2\) before \(s=1\). If no \(s\ge 1\) form in \(F(w_i)\) hits, and \(w_i\notin U\), the word is uncovered. Words in \(U\) are deleted rather than uncovered.

Partition the resulting sequence into maximal runs of retrieved clips and maximal runs of uncovered words. A clip run \((C_1,\ldots,C_m)\) becomes

\[
\tilde C = C_1 \oplus B(C_1,C_2) \oplus C_2 \oplus \cdots \oplus B(C_{m-1},C_m) \oplus C_m,
\]

where \(B\) is the three-frame blockwise blend in section 4.3 and \(\oplus\) is concatenation along time. A gap with text \(s\) is not passed through \(R_k\).

The transformer defines

\[
p_\theta(z\mid s)=\prod_{t=1}^{L} p_\theta(z_t\mid z_{<t}, s),
\]

where \(s\) is the SentencePiece id sequence of that gap only, \(z_t\in\{0,\ldots,511\}\), \(L\le 62\), and the product stops at EOS. Sampling is temperature 0.7 and top-\(p\) 0.9, not \(\arg\max\), on the live path.

Training minimises, over iSign clips that yield at least two codes,

\[
\mathcal{L} = \mathrm{CE}_{0.1,\;\mathrm{ignore}=512}\big(\mathrm{Decoder}(z^{\mathrm{in}}, s),\; z^{\mathrm{tgt}}\big),
\]

where \(z^{\mathrm{tgt}}=(z_1,\ldots,z_L,\mathrm{EOS})\), \(z^{\mathrm{in}}\) starts with BOS, and each \(z_t\) is replaced by a uniform code in \(\{0,\ldots,511\}\) with probability 0.15. CE is PyTorch cross-entropy with those two arguments.

Decoding to landmarks: if \(e_j\in\mathbb{R}^{512}\) is codebook row \(j\),

\[
\hat X = D(e_{z_1},\ldots,e_{z_L})\in\mathbb{R}^{(4L)\times 225},
\]

then \(\hat X \leftarrow \hat X \odot \sigma + \mu\) with the stored per-dimension statistics, then truncated to 240 frames.

Retargeting is a per-frame map \(Q=\mathrm{Retarget}(\hat X)\) or \(Q=\mathrm{Retarget}(\tilde C)\) from landmarks to parent-relative bone quaternions. Provenance is the pair \((\text{recorded}, \text{source string})\) or \((\text{generated}, \text{transformer source string})\).

## 8. Experimental setup and verified results

### 8.1 Back-translation

File: `results/text2sign_backtranslation_text2motion.json`. Procedure: `training/eval_text2sign.py`.

Construction: iSign `test` split, RNG seed 3. A sentence is kept if its normalised text has between 3 and 12 words inclusive, length at least 8 frames, and the normalised text has not already been kept. Stop at 300. The file records `"n": 300`.

Judge: `signbridge_seq2seq_full.pt`. For each candidate sentence the judge sums token log-probabilities of that sentence given the motion (teacher-forced, pad positions zeroed). Rank of the true sentence is \(1+\lvert\{j: \mathrm{score}_j>\mathrm{score}_{\mathrm{true}}\}\rvert\). Ties are not counted as strictly greater, so they do not increase the rank. Top-1 is the fraction of ranks equal to 1. Top-5 is the fraction of ranks \(\le 5\). Median rank is the median of those ranks. This judge is a recognition model. It is not part of the production system. Its own sentence-retrieval accuracy on real motion is the ceiling in the table, and that ceiling is low.

Wrist travel: sum of Euclidean steps of the two wrists in \(x,y\), divided by duration in seconds at 12.5 fps. Units are whatever units the 225-d body channels are in after denormalisation. The code comment calls them shoulder widths. Finger variation is the mean over hands, joints, and coordinates of the standard deviation across time.

The five conditions reuse the same 300 texts. “Other sentence’s clip” is `picks[(k+1) mod 300]`, a rotation of the same clip list. The mean wrist travel and finger variation of the floor therefore equal those of the ceiling. That equality is a property of the permutation, not an independent finding that unrelated sentences move the same amount.

Values in the JSON, rounded as in the brief, check out:

| Condition | Top-1 | Top-5 | Median rank | Wrist travel / s | Finger variation |
|---|---:|---:|---:|---:|---:|
| Real clip | 0.05333 (16/300 if the mean is exact) | 0.08667 | 80 | 2.0676 | 0.3763 |
| Other sentence’s real clip | 0.006667 | 0.02000 | 148 | 2.0676 | 0.3763 |
| Frame-regression transformer | 0 | 0.02000 | 150.5 | 0.3045 | 0.1280 |
| Motion-code, greedy | 0.006667 | 0.03333 | 142 | 0.0876 | 0.0333 |
| Motion-code, sampled | 0.01000 | 0.03333 | 138 | 0.5369 | 0.2040 |

Exact fractions were not stored, only means. 16/300, 2/300, 0/300, and 3/300 match the top-1 means to the printed precision. Do not write “16 of 300” unless the ranks are recomputed. Top-5 values 0.02 and 0.03333 are consistent with 6/300 and 10/300 but were not stored as counts.

The frame-regression model is conditioned with `vocab.encode(text)` including BOS and EOS. The motion-code model is conditioned without BOS and EOS. The comparison is not perfectly matched at the text interface.

Sampled generation in that script uses a seeded generator. Live generation does not.

### 8.2 Retrieval examples

These were observed by calling the running `/api/text-to-signs` during development. They are not an archived test set, not stratified, and not a coverage rate. After the 62-frame fallback was added, the responses were:

| Input | Observed output | Branch |
|---|---|---|
| hello | ISLRTC `HELLO`, 2920 ms | Recorded, verified capture |
| what are you doing | `what` from iSign clip of “What?”; `you` from INCLUDE `Pronouns/41. you/MVI_0016.MOV`; `doing` from iSign `pwnPigO4MuM--192` | Recorded. “are” omitted by `ISL_UNSIGNED` |
| the weather is very hot today | one stitched clip: weather = iSign `07285daf5fd0-164`; very = spotted slice, source text reports score −0.01; hot = INCLUDE `Adjectives/87. hot/MVI_9487.MOV`; today = INCLUDE `Days_and_Time/73. Today/MVI_4616.MOV` | Recorded. “the” and “is” omitted. No transformer call |
| please help me | A single playable clip token whose text was the whole content string | Recorded at the time of the call. Per-word source strings were not saved |
| i want water | Playable clip text `i want` plus `water` | Recorded at the time of the call. Per-word files were not saved |

“please help me” and “i want water” previously left `please`, `help`, and `want` unsigned when spotted slices with score below 0.2 were excluded. They became playable after every `ok` spotted file was loaded. That change is visible in `backend/sentence.py` (`_load_spotted`). It was not followed by a saved coverage table.

A single-word call `weather` returned the iSign recording above, duration about 5280 ms, not the transformer.

## 9. Results interpretation and limitations

The back-translation supports only a weak statement. On this 300-sentence draw, real motion is ranked first 5.3% of the time by this judge, and sampled Text2Motion motion is ranked first 1.0% of the time. Sampled motion moves the wrists more than greedy motion (0.54 versus 0.09) and less than real clips (2.07). Greedy motion is the smallest.

This does not prove the generated signs are semantically wrong. The judge fails on most real clips as well. It also does not prove they are semantically right. Wrist travel is not recognisability.

The repository does not contain:

- a fixed English test list with retrieval coverage,
- a count of tokens served by ISLRTC, INCLUDE, clean iSign, uncertain spots, and the transformer,
- an ISL-expert rating of either branch,
- a comparison of retrieval-only versus retrieval plus frame regression versus retrieval plus motion codes on the same sentences,
- latency or continuity measurements of the HTTP path,
- an ablation of priority order or of the 0.2 spotter label.

`verified: true` on a stitched definition means arm bones were produced. It does not mean a signer approved the label. Uncertain spotted slices are still shown as signs, with a weaker source string.

The omission list is a heuristic encoded in a Python set. The comment in `backend/sentence.py` presents it as ISL grammar. The paper must not.

Local INCLUDE may not match the 2020 paper’s 263 signs and 4,287 videos. This audit did not re-count the local files. A prior session in this project listed 4,284 files under `data/include/clips`. Alias splitting (`INCLUDE_ALIASES` in `training/stitch_data.py`) can make the number of retrieval keys differ from the number of published signs. That count is unresolved.

## 10. Research contribution and novelty assessment

Do not claim as new: Transformer sequence models, VQ-VAE, discrete motion codes, SentencePiece, or the idea of stitching recorded signs. PoseStitch-SLT (Joshi et al., EMNLP 2025) stitches word poses to pretrain sign-to-text translation. Progressive Transformers (Saunders et al., ECCV 2020) generate continuous pose from text. T2M-GPT (Zhang et al., CVPR 2023) predicts discrete motion codes with a transformer and a VQ decoder. INCLUDE and iSign are published datasets.

A defensible contribution, if the missing evaluations are added, is the integrated policy: prefer a recorded ISL clip by a documented priority and longest-span rule; generate only the uncovered span; label that span as generated; and report that the generator’s back-translation and motion magnitude are far from real clips under a weak judge. The contribution is the policy and the honesty constraint, not a new network.

As of this audit, that policy is implemented. The evaluation of the policy on a declared test set is not.

## 11. Proposed additional experiments

These are not done. Do not put their outcomes in the paper.

1. Freeze an English sentence list. Report the fraction of content words served by ISLRTC, INCLUDE, exact iSign word clips, reviewed sentences, spotted slices with score \(\ge 0.2\), spotted slices below 0.2, and Text2Motion.
2. For words with no recording, collect ISL-proficient judgments of the generated clip: recognisable as that word, recognisable as some other sign, or not signing. Include a recorded-word control.
3. On sentences that mix both branches, compare retrieval-only (omit uncovered words), retrieval plus frame regression, and retrieval plus sampled motion codes. Same judges.
4. Time `/api/text-to-signs` separately for a fully retrieved sentence and a fully generated sentence, and report the gap duration introduced by the 3-frame blend.
5. Ablate priority order only if the same clip pool and the same judges are used. Otherwise the ablation is not interpretable.

No human study, confidence interval, or significance test exists in the repository for this pipeline. Do not invent one.

## 12. Literature review and reference-verification checklist

Four papers are enough to open the gap. Details below were checked against publisher or anthology pages in this audit, except where a cell says otherwise.

**Saunders, Camgöz, and Bowden (2020)** produce continuous 3D sign pose from text with a progressive transformer, with and without a gloss layer, and evaluate by back-translation on PHOENIX14T. SignBridge does not claim an end-to-end pose generator for every word. It treats generation as a labelled fallback behind retrieval. DOI checked: `10.1007/978-3-030-58621-8_40`.

**Joshi, Sharma, Singh, and Modi (EMNLP 2025)** stitch word-level poses into synthetic sentences to pretrain gloss-free sign-to-text translation, and report gains on How2Sign and iSign. The stitching idea is acknowledged in `training/stitch_data.py`. Their task is translation into text. SignBridge stitches in the opposite direction and only at inference, from English to motion. DOI checked: `10.18653/v1/2025.emnlp-main.698`.

**Sridhar, Ganesan, Kumar, and Khapra (ACM MM 2020)** release INCLUDE: isolated ISL videos, reported by them as 4,287 videos and 263 signs. SignBridge uses landmark copies of INCLUDE as the preferred isolated-word recordings. DOI checked: `10.1145/3394171.3413528`.

**Zhang et al. (CVPR 2023)**, “Generating Human Motion from Textual Descriptions with Discrete Representations,” train a CNN VQ-VAE with EMA and code reset, then a transformer that predicts codes, with input corruption during teacher forcing. `training/train_text2motion.py` cites this pattern in its module docstring (“As in T2M-GPT”). The SignBridge models are trained on iSign landmarks, not HumanML3D, and are not used when a recording exists. DOI checked: `10.1109/CVPR52729.2023.01415`. Author list on the CVPR Open Access page: Jianrong Zhang, Yangsong Zhang, Xiaodong Cun, Yong Zhang, Hongwei Zhao, Hongtao Lu, Xi Shen, Ying Shan. The arXiv record lists a slightly different author set on one version. Use the CVPR page for the camera-ready list.

Supporting references, checked in this audit unless noted:

| Work | Role in the paper | Check |
|---|---|---|
| Vaswani et al., Attention Is All You Need, NeurIPS 2017 | Encoder-decoder used by Text2Motion | Not re-fetched in this audit. Do not add a DOI until the proceedings entry is opened. Preprint arXiv:1706.03762 is the usual pointer. |
| van den Oord, Vinyals, and Kavukcuoglu, Neural Discrete Representation Learning, NeurIPS 2017 | VQ-VAE | Title and NeurIPS page confirmed (`papers.nips.cc/paper/7210-neural-discrete-representation-learning`). Author string was not in the snippet. Confirm authors on the PDF. Do not copy the unrelated DOI that a search summary attached. |
| Kudo and Richardson, SentencePiece, EMNLP 2018 system demonstrations, pp. 66–71 | Text tokenisation | DOI checked: `10.18653/v1/D18-2012`. |
| Joshi et al., iSign: A Benchmark for Indian Sign Language Processing, Findings of ACL 2024, pp. 10827–10844 | Sentence-level ISL–English data | DOI checked: `10.18653/v1/2024.findings-acl.643`. Authors on the anthology page: Abhinav Joshi, Romit Mohanty, Mounika Kanakanti, Andesha Mangla, Sudeep Choudhary, Monali Barbate, Ashutosh Modi. |
| Camgöz, Koller, Hadfield, Bowden, Sign Language Transformers, CVPR 2020 | Joint recognition and translation; cited by Saunders | Not re-fetched here. Do not invent the DOI. |
| Stoll et al., Text2Sign | Spoken text to sign video | Not opened in this audit. Omit until the PDF is checked. |
| Lugaresi et al., MediaPipe | Landmark front end | Not opened in this audit. The code consumes landmarks already stored as 225-d arrays. Cite MediaPipe only after the paper is opened. |

Gap the introduction can actually support: production systems either generate every frame from text, or assume a gloss sequence. They do not, in the papers checked here, define a longest-span retrieval over mixed ISL recording types with an explicit generated-versus-recorded label and a measured motion-magnitude gap. That sentence is an argument, not a proof that no such system has been published. A submission still needs a search record.

## 13. Figure specifications

### Figure 1. Production path

```mermaid
flowchart LR
  A[Typed English or final en-IN transcript] --> B[normalise_text and omission list]
  B --> C[Longest-span retrieval]
  C --> D{Recording found?}
  D -->|yes| E[Copy landmark clip]
  E --> F[3-frame blend and concatenate]
  F --> G[Retarget to VRM quaternions]
  D -->|no, contiguous gap| H[SentencePiece ids]
  H --> I[Text2Motion samples motion codes]
  I --> J[MotionVQ codebook and decoder]
  J --> K[Denormalise to 225-d frames]
  K --> G
  G --> L[Provenance: recorded or generated]
  L --> M[VRM avatar]
```

The recorded branch does not enter Text2Motion or MotionVQ. The generated branch does not replace clips that retrieval already returned.

### Figure 2. Fallback network

```mermaid
flowchart TB
  S[Uncovered English span] --> SP[SentencePiece, no BOS or EOS, max 96]
  SP --> ENC[4-layer pre-norm encoder, d=512, 8 heads, FF 2048]
  ENC --> DEC[6-layer pre-norm decoder, causal mask]
  PREV[Previous code ids, starting at BOS 513] --> DEC
  DEC --> LOG[Linear 512 to 515]
  LOG --> SMP[Temperature 0.7, top-p 0.9, mask pad and BOS]
  SMP --> Z[Code ids 0 to 511, stop at EOS or 62]
  Z --> CB[512 by 512 codebook lookup]
  CB --> UP[Two nearest upsamples by 2, residual blocks]
  UP --> POSE[Conv1d to 225, times 4 frames per code]
  POSE --> DEN[Multiply stored std, add stored mean]
```

Only modules present in `Text2Motion` and `MotionVQ` are drawn. There is no gloss head, no diffusion module, and no recognition encoder.

## 14. Claim–evidence matrix

| Claim | Status | Evidence |
|---|---|---|
| English text and a final speech transcript share one production function | Supported | `App.tsx` `submitText`; `app.py` `api_text_to_signs` |
| Longest span is tried before a single word | Supported | `text_to_tokens` span loop |
| Priority is ISLRTC, INCLUDE, reviewed sentence, iSign word, spotted slice | Supported | `_resolve` order |
| Function words in a fixed list are omitted | Supported | `ISL_UNSIGNED` |
| That list is a universal ISL rule | Unsupported | Code comment only |
| Neighbours are joined by three interpolated frames | Supported | `_stitched_token` calls `transition(..., 3)` |
| Existence of a clip file means a signer verified the label | Unsupported | Spotter scores, `CLIP_OVERRIDES`, `WORD_OVERRIDES`, `verified` flag meaning in `_to_definition` |
| Uncovered spans call Text2Motion and not the retrieval indexes | Supported | `flush_gap` / `_generated_sentence_token` |
| The transformer is a 4/6 pre-norm model, d=512, 8 heads, FF 2048 | Supported | `Text2Motion.__init__`; parameter count measured in this audit |
| Live decoding is nucleus sampling at 0.7 and 0.9 | Supported | `generate` defaults and `greedy=False` at the call site |
| Motion codes are 512 ids, distinct from SentencePiece ids | Supported | `T2MConfig.pad/bos/eos` versus `SubwordVocab` |
| Each code is four frames | Supported | `VQConfig.down=2`, `MotionVQ.stride` |
| VQ checkpoint with best logged reconstruction is step 44000 | Supported by the history file | `motion_vq_history.json`. Checkpoint tensor file not re-read in this audit |
| Text2Motion best logged validation NLL is epoch 8, value 5.4193 | Supported by the history file | `text2motion_history.json`. Checkpoint tensor file not re-read in this audit |
| Back-translation numbers in the brief | Supported | JSON values match after rounding. Counts behind the means were not stored |
| Generated motion is semantically incorrect | Not established | Judge top-1 on real clips is 5.3% |
| Generated motion is semantically correct | Not established | No expert rating |
| “weather” is produced from an iSign recording | Supported as a session observation | Not stored under `results/` |
| The five example sentences are a test set | Unsupported | No protocol, no sample size |
| Retrieval coverage on general English | Not measured | No frozen test list |
| The hybrid policy improves recognisability over generation-only | Not measured | No head-to-head with raters |

## Facts still unverified before submission

1. Re-open `models/text2motion.pt` and `models/motion_vq.pt` and confirm `epoch`, `val_nll`, `step`, and `val_recon` match the history minima. This audit used the history files and an earlier load, not a fresh load.
2. Recompute back-translation ranks if the paper needs integer counts. The JSON stores means only.
3. Count local INCLUDE videos and retrieval keys and reconcile them with Sridhar et al.’s 4,287 videos and 263 signs.
4. Save a scripted dump of the five example sentences, including source strings, so the manuscript does not depend on an interactive session.
5. Confirm VQ-VAE author names on the NeurIPS PDF, and Vaswani’s proceedings record, before the reference list is frozen.
6. Decide whether uncertain spotted slices (score \(< 0.2\)) are “recorded motion” or a third category. The software plays them and labels the source; the paper must pick a term and use it consistently.
7. Run the coverage and expert-judgment experiments in section 11. Until those exist, the manuscript can describe the system and the back-translation, and it cannot claim that almost all sentences are signed correctly.
