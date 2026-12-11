# SignBridge: Bidirectional Indian Sign Language Recognition and Retrieval-First Production

## Abstract

Sign-to-text and text-to-sign are not the same mapping, and SignBridge is built around that difference. A Transformer encoder-decoder reads 225-dimensional body and hand landmarks and writes English. We first train it on iSign, then mix in sentences assembled from INCLUDE signs, then mix in short random word strings, and finally fine-tune it on rest, speed, and held poses. On an approximate INCLUDE development split the last checkpoint matches an isolated word on 67.5% of clips, and on 67.7% after a simulated 1.5 s rest is added. On the 12,694 iSign test sentences, corpus BLEU (word overlap) is 3.84, a paired gain of 0.17 [0.04, 0.29] over the checkpoint from before that fine-tune. For English-to-sign we replay a stored clip when the requested span is in the library; if it is not, a second Transformer emits vector-quantized motion codes (indices in a learned pose codebook). On 300 sentences, translating those generated poses back to text does not set them apart from a mismatched real clip. The INCLUDE split is only an approximation of unseen signers, the recognition figures are not live-camera results, and no fluent signer inspected the generated motion.

## 1. Introduction

Indian Sign Language (ISL) is used by many Deaf people in India. Sridhar et al. treat it as a language with its own grammar and vocabulary rather than a recoding of English [2]. A hearing user who types or speaks, and a signer in front of a camera, therefore need two translations. Inverting one model does not yield the other: a pose must be mapped to English, and English must be mapped to motion. If a recorded sign is available we play it. Generated motion is a fallback, and the player labels it as generated.

No collection we use records a sign for every everyday English word. iSign provides 118,228 ISL-English video-sentence pairs [1]. INCLUDE, as published, contains 4,287 videos covering 263 isolated signs from Deaf signers [2]. ISLTranslate supplies continuous ISL-English sentences [3]. CISLR is a word-level corpus of about 4,700 items, most of them filmed only a few times [4]. Sentence clips tend to be long, and a given sentence rarely appears twice.

On the recognition side, Camgöz et al. train a Transformer that both recognizes continuous sign and translates it, with an auxiliary connectionist temporal classification (CTC) loss [5]. Production work has taken a different route. Saunders et al. map a sentence to a pose sequence with Progressive Transformers, then score the pose by translating it back to text [6]. That score can be computed for any sentence; it still does not tell us whether a fluent signer would accept the pose. Kapoor et al. omit text and predict ISL poses from speech [7]. Bidirectional ISL systems already exist: SignVerse recognizes signs and drives an avatar from text or speech [8]. This paper does not claim to be the first such system, and it does not claim the highest published accuracy.

Two older techniques appear in our production path, but we use them more narrowly. Joshi et al. concatenate word poses into sentences and pretrain a sign-to-text model on those concatenations [9]. In their work the stitch is a training example, not a clip shown to a user. Zhang et al. predict discrete codes and decode them with a quantized autoencoder, for general body motion rather than a sign lexicon [10]. Their generator does not look up a recorded sign, and it does not mark the output as unverified.

We therefore split production on a simple test: is there a recording? If there is, we play it. If there is not, we generate motion and label it as generated.

The INCLUDE numbers in Section 3 are for signers held out of training, under timing conditions the original clips do not contain. We had already used that split while choosing the fine-tune epoch, so they are development results rather than a locked final test.

The system is meant to record, for every output, where the English came from and whether the avatar motion was recorded or generated. Concretely, we wanted INCLUDE signs to remain readable after a simulated rest, at half speed, and with a held pose; we wanted a stored clip whenever the library contains the span; and we wanted the generator reported by rank and wrist travel, not as a verified sign.

The contributions are as follows.

1. A four-stage sign-to-text Transformer on iSign and on stitched INCLUDE sentences, including random short sequences and a robustness fine-tune. Scores on an approximate INCLUDE development split and on the iSign test set include bootstrap confidence intervals (ranges from resampling the evaluation items).
2. A confidence gate and a rest-based segmenter around that recognizer, with browser speech. Section 3 reports the recognizer with the gate off.
3. Retrieval before generation. Five recording sources are searched first, and each playback item is marked recorded or generated.
4. A motion-code generator used only when retrieval fails, compared on 300 sentences against real clips and mismatched clips. That comparison concerns the generator, not the retrieval policy.

Section 2 describes retrieval, generation, assembly, and recognition. Section 3 reports the measurements and their limits. Section 4 concludes.

## 2. Proposed Methodology

Fig. 1 is the two-direction layout. Typed English, or a completed Indian-English speech transcript, enters the retrieval path of Section 2.1. The camera stream enters the recognizer of Section 2.4.

Fig. 1. Bidirectional SignBridge architecture. The left path retrieves recorded ISL motion or, for an unmatched span, generates motion codes and decodes them to a pose. The right path segments a camera stream, recognizes English with the sign-to-text Transformer, and speaks the result. [TODO: insert diagram.]

### 2.1 System Architecture and Retrieval

The production models are trained on iSign v1.1 as published, 118,228 ISL-English video-text pairs [1]. After we remove empty text and clips with no body pose, the local copy has 126,763 clips from 6,058 source videos (101,141 train, 12,928 validation, 12,694 test). Those counts are surviving annotation rows, not the published pair total.

Each pose frame is 225-dimensional: 99 body coordinates and 63 per hand, sampled at 12.5 frames per second. Body coordinates are centred on the shoulder midpoint and scaled by shoulder width. Each hand is centred on its wrist and scaled by the wrist-to-middle-knuckle length. A missing block is stored as zeros.

Only two live English-to-ISL components are learned. A text-to-motion Transformer predicts motion codes for an English span that matches no recording, and MotionVQ decodes those codes to a 225-dimensional pose. Clip lookup is a search over stored files, not a third network. Landmark-to-bone mapping is geometry.

MotionVQ and the text-to-motion Transformer are trained on iSign only. INCLUDE appears later in two other roles: stitched sentence training for the sign-to-text model (Section 2.4) and clip retrieval at playback. The local INCLUDE copy has 4,284 clips and 263 normalised label strings. One of those strings is the leftover Extra-folder label; after those rows are assigned to the parent word, the Section 3 signer split has 262 labels. Sridhar et al. report 4,287 videos and 263 signs [2]. The three-clip difference was not reconciled.

At inference the text is lower-cased, apostrophes and most punctuation are normalised, and whitespace is collapsed. A fixed English function-word list is then dropped. That list is a preprocessing rule, not an ISL grammar.

The remaining words are looked up in a fixed order: four verified Indian Sign Language Research and Training Centre (ISLRTC) tracks (HELLO, YES, NO, THANK_YOU); INCLUDE clips; iSign clips whose text is one of 74 reviewed sentences; then, for a single word, iSign clips whose entire annotation is that word, and slices cut from iSign training sentences. The spotted index holds 1,937 slices, 443 of them with score at least 0.2. Lower-scoring slices may still be played and are marked as uncertain cuts.

At word position i the longest span of at least two words that hits one of the first three indexes is kept. Let R_k be the k-th index and (w_i,\ldots,w_{i+\ell-1}) a candidate span. The chosen length is

\[\ell_i^{*}=\max\{\ell\ge 2: R_k(w_i,\ldots,w_{i+\ell-1})\neq\emptyset\text{ for some }k\in\{1,2,3\}\}. \tag{1}\]

The maximum in (1) is over spans that start at i only. The procedure is greedy and does not re-segment the rest of the sentence. If no multi-word hit exists, a single word is tried, with spelling variants and with negation rewritten as "no". Indexes four and five are used only in that single-word step. An unmatched run is passed to the generator.

### 2.2 Transformer-Based Motion Generation and Reconstruction

An unmatched span is passed to the motion generator, an autoregressive Transformer [12] that predicts motion codes from the leftover English. Input text is tokenized with SentencePiece [11] (vocabulary 4,000, at most 96 tokens). The network uses sinusoidal positional encodings, four pre-norm encoder layers, and six decoder layers, with width 512, eight heads, feed-forward width 2,048, and dropout 0.1. The encoder applies self-attention over the text. The decoder applies causal self-attention over codes already produced and cross-attention into the encoded text. Padding positions are masked.

Let s be the text and (z_1,\ldots,z_L) the code sequence. The model factorizes

\[p_{\theta}(z\mid s)=\prod_{t=1}^{L} p_{\theta}(z_t\mid z_1,\ldots,z_{t-1},s). \tag{2}\]

Valid pose codes are integers 0 through 511. Padding, beginning-of-sequence, and end-of-sequence are separate identifiers and are not SentencePiece ids. Training uses cross-entropy with label smoothing 0.1. At inference, codes are sampled at temperature 0.7 with top-p 0.9 (the smallest set of next-code choices whose probabilities sum to 0.9), up to 62 codes. Beginning-of-sequence and padding cannot be emitted. End-of-sequence is blocked until three codes have been written.

MotionVQ, the decoder, is a convolutional vector-quantized autoencoder. Its encoder starts with a one-dimensional convolution and then two stride-2 stages, each with three residual blocks at dilations 1, 3, and 9. The decoder reverses that, with residual blocks and two nearest-neighbor upsampling stages. The codebook has 512 vectors of dimension 512, and each code covers four frames. From L codes it emits a standardized pose

\[\hat{X}=D(e(z_1),\ldots,e(z_L))\in\mathbb{R}^{4L\times 225}, \tag{3}\]

where e(z_t) is the codebook vector and D is the decoder. We then scale by the training-set standard deviation and add the training-set mean. The loss is an L1 reconstruction term, plus an L1 penalty on frame-to-frame change weighted by 0.5, plus a commitment term weighted by 0.02. Codebook rows are updated with an exponential moving average of decay 0.99. After that rescaling we cut generated sequences at 240 frames, 19.2 s at 12.5 frames per second.

### 2.3 Motion Assembly and Avatar Animation

Recorded landmark clips that belong to the same playback run are concatenated in order. Three blended frames are inserted between consecutive clips a and b. For feature block B and blend index k,

\[u_k^{(B)}=\left(1-\frac{k+1}{4}\right)a^{(B)}+\frac{k+1}{4}b^{(B)},\quad k\in\{0,1,2\}. \tag{4}\]

The blend in (4) is applied only inside a run of recorded landmark clips. It does not cross a playback boundary and does not attach generated motion to a recording. Live playback does not time-warp clips; the browser waits 260 ms between items. Generated motion is a separate item: it is decoded, denormalized, and then retargeted (landmark positions mapped onto the avatar as skeletal rotations).

Upper- and lower-arm directions are taken from the shoulder, elbow, and wrist. The palm basis is taken from the wrist and the finger roots. Finger chains follow the landmark skeleton. Parent-relative quaternions are stored in (x, y, z, w) order after an axis flip that aligns the landmark frame with the avatar. Those rotations drive a VRM avatar (a standard 3D humanoid file format).

Each item stores its source and a generated/recorded flag. Generated items are marked generated and unverified. On a stitched recording, an internal verified flag means only that the arm tracks were solved, not that a signer approved the sign. In the registry, only the four ISLRTC tracks are verified. Retrieved clips, including automatic slices, are not expert-checked translations.

### 2.4 Sign-to-Text Recognition

The other direction reads the camera and speaks English. We use the same 225-dimensional landmarks at 12.5 frames per second. A linear layer, two temporal convolutions of kernel width 5, and frame-to-frame velocity go into a pre-norm Transformer encoder-decoder. All four saved checkpoints have the same shape: width 512, eight heads, six encoder layers and six decoder layers, feed-forward width 2,048, dropout 0.25. The source is capped at 240 frames and the target at 47 SentencePiece tokens, using the same 4,000-word vocabulary as the generator [11]. There is an auxiliary CTC head. We do not use it at decode time. Decode is beam search of width 5.

Section 3 names four training stages. The iSign-only stage uses iSign sentence clips. The + stitched INCLUDE stage adds sentences made by concatenating INCLUDE and iSign word clips. The + random-sequence training stage adds strings of one to four of those words in random order, so the target is just those words, not a sentence template. The + robustness fine-tuning stage continues from the previous checkpoint and adds speed changes from half to double, a held pose, rest before and after a sign, and longer pauses between stitched words. We keep, for each stage, the epoch with the lowest iSign validation loss. For the robustness stage that is epoch 12.

On the live camera, a sentence ends when the hands stay low and still for 1,000 ms. Still means wrist travel below 0.02 shoulder-widths per frame. If the hands disappear entirely we wait 1,600 ms, so a short tracking dropout is less likely to cut the sentence off. Bursts under 500 ms are ignored. We keep 300 ms before the detected start and 240 ms after the end. The text we accept is spoken by the browser synthesizer in Indian English (en-IN).

The live reader also has a confidence gate. Section 3 does not use it. We show an open sentence only if its mean token log-probability is at least -0.068, and a single-word reading only if the score reaches -0.25. Below those cuts the screen can still offer a low-confidence guess. Every number in Section 3 is from ungated beam search.

## 3. Results, Analysis, and Discussion



### 3.1 Results

We decoded each of the four saved checkpoints once, with beam width 5, and we did not apply the confidence gate. Each file is the epoch with the lowest iSign validation loss. Several epochs of the robustness fine-tune had already been scored on the INCLUDE signer split, so those INCLUDE figures are held-out development results. We did not use the iSign test scores to pick a checkpoint. The intervals are bootstrap 95% confidence intervals from 1,000 resamples.

The signer split is approximate. We group consecutive recording numbers into runs and hold out the last two runs of a word when that word has at least four runs. We treat a run as a different signer, but we have not checked that. Words with fewer than four runs contribute no held-out clips, so the 1,139 clips cover 179 of the 262 labels.

TABLE I
Sign-to-text ablation. Isolated exact match and the sequence metrics use the INCLUDE development split. BLEU and chrF, a character-overlap score, use the 12,694-sentence iSign test set. Brackets are 95% bootstrap intervals.


| Checkpoint                 | Isolated exact (%) | 1-4 word recall (%) | 1-4 sequence exact (%) | iSign BLEU        | iSign chrF           |
| -------------------------- | ------------------ | ------------------- | ---------------------- | ----------------- | -------------------- |
| iSign only                 | 4.5 [3.3, 5.6]     | 2.8 [2.3, 3.5]      | 1.3 [0.7, 2.1]         | 3.58 [3.41, 3.76] | 21.43 [21.24, 21.62] |
| + stitched INCLUDE         | 6.1 [4.7, 7.6]     | 35.4 [33.9, 37.0]   | 0.4 [0.1, 0.8]         | 3.60 [3.43, 3.76] | 21.79 [21.58, 21.99] |
| + random-sequence training | 69.0 [66.2, 71.7]  | 70.2 [68.2, 71.9]   | 40.7 [37.6, 43.7]      | 3.67 [3.51, 3.86] | 20.80 [20.61, 20.99] |
| + robustness fine-tuning   | 67.5 [64.8, 70.4]  | 69.6 [67.9, 71.4]   | 39.2 [36.2, 42.2]      | 3.84 [3.65, 4.02] | 21.24 [21.03, 21.43] |


On the same iSign hypotheses, a paired bootstrap puts the BLEU gain from + random-sequence training to + robustness fine-tuning at 0.17 [0.04, 0.29].

TABLE II
Robustness on the same INCLUDE development clips. Half speed, a held pose, and a 1.5 s rest are simulated. Paused sentences are 300 sequences of two or three words. The iSign-only model scores 0 of 300 on paused exact match, so that interval is [0.0, 0.0].


| Checkpoint                 | Rest 1.5 s (%)    | Half speed (%)    | Held pose (%)     | Paused word recall (%) | Paused exact (%)  |
| -------------------------- | ----------------- | ----------------- | ----------------- | ---------------------- | ----------------- |
| iSign only                 | 0.6 [0.2, 1.1]    | 1.3 [0.7, 2.0]    | 2.9 [1.9, 3.9]    | 2.8 [1.7, 3.9]         | 0.0 [0.0, 0.0]    |
| + stitched INCLUDE         | 2.3 [1.5, 3.2]    | 5.4 [4.1, 6.8]    | 5.5 [4.2, 7.0]    | 39.6 [36.3, 42.6]      | 0.3 [0.0, 1.0]    |
| + random-sequence training | 5.0 [3.9, 6.2]    | 63.1 [60.3, 66.0] | 65.4 [62.8, 68.1] | 72.6 [69.2, 75.8]      | 23.3 [18.7, 28.0] |
| + robustness fine-tuning   | 67.7 [65.1, 70.4] | 63.8 [61.2, 66.5] | 66.1 [63.3, 68.7] | 70.3 [66.9, 73.6]      | 35.7 [30.7, 41.0] |


For English-to-sign we tested the motion generator by itself, adapting the back-translation protocol of Saunders et al. [6]. A sign-to-text model ranked each motion against 300 candidate sentences. We did not run a formal viewing study, and no signer rated the motion.

TABLE III
Back-translation of generated motion against 300 sentences. Chance top-1 is 0.33%. Wrist travel is in shoulder-widths per second. Recorded clips, matched or mismatched, share the same wrist-travel value.


| Motion                | Top-1 (%)      | Top-5 (%)       | Median rank          | Wrist travel (shoulder-widths/s) |
| --------------------- | -------------- | --------------- | -------------------- | -------------------------------- |
| Real clip             | 5.3 [3.0, 7.7] | 8.7 [5.7, 12.0] | 80 [64, 93]          | 2.07 [1.90, 2.29]                |
| Mismatched real clip  | 0.7 [0.0, 1.7] | 2.0 [0.7, 3.7]  | 148 [137, 164]       | 2.07 [1.90, 2.29]                |
| Frame regression      | 0.0 [0.0, 0.0] | 2.0 [0.7, 3.7]  | 150.5 [137.5, 168.0] | 0.30 [0.30, 0.31]                |
| Motion codes, greedy  | 0.7 [0.0, 1.7] | 3.3 [1.7, 5.3]  | 142 [122, 159]       | 0.09 [0.08, 0.10]                |
| Motion codes, sampled | 1.0 [0.0, 2.3] | 3.3 [1.7, 5.7]  | 138 [120.5, 146.5]   | 0.54 [0.51, 0.56]                |




### 3.2 Analysis

Tables I and II are easier to read one stage at a time. Adding stitched INCLUDE sentences lifts 1-4 word recall from 2.8% to 35.4%. Exact sequence match stays under 2%, and isolated exact match stays near 6%, with intervals that still overlap the previous stage. Some of the signed words show up in the output. The whole sequence does not. Random-sequence training is what moves isolated exact match to 69.0% and whole-sequence exact match to 40.7%, well clear of the stage before it. Each stage changed more than one training choice, so we credit the stage, not a single switch.

The robustness fine-tune does not pull clean accuracy, sequence word recall, or sequence exact match away from the previous stage. Their intervals overlap. What does move is the 1.5 s rest, from 5.0% [3.9, 6.2] to 67.7% [65.1, 70.4], in line with that model's own clean accuracy of 67.5%. Half speed and a held pose were already close to clean accuracy. Paused exact match moves from 23.3% [18.7, 28.0] to 35.7% [30.7, 41.0]. Those two intervals do not overlap. The paused word-recall intervals do.

Open iSign translation stays near BLEU 4. The separate BLEU intervals overlap, but the paired difference of 0.17 [0.04, 0.29] excludes zero, so the fine-tune does raise corpus BLEU, by a small amount. chrF drops during random-sequence training and comes part of the way back. The last two chrF intervals do not overlap. The big INCLUDE gains are about vocabulary and word order on this development split. They are not a large gain on open sentences.

On the production test, real clips are the top-ranked sentence only 5.3% [3.0, 7.7] of the time, median rank 80 [64, 93]. The judge is a weak reader of continuous signing. Sampled generation overlaps the mismatched clip on top-1, 1.0% [0.0, 2.3] against 0.7% [0.0, 1.7], and on median rank, 138 [120.5, 146.5] against 148 [137, 164]. The real-clip median rank does not overlap the generated ones. Wrist travel is clearer: sampled motion is about a quarter of recorded signing, and those intervals do not overlap. This test is only the generator.

### 3.3 Discussion

What these development measurements actually support is the robustness fine-tune, on approximately held-out signers, under a simulated rest, half-speed signing, and a held pose. Isolated exact match is 67.5%, and 67.7% after a 1.5 s rest. Short sequences reach about 70% word recall and 39.2% exact match. With pauses inserted, exact match is 35.7%. iSign test BLEU is 3.84, paired gain 0.17. That is recognition of this INCLUDE vocabulary under those conditions. We did not measure a live webcam. Calling the model a general sign-to-text translator would go past these intervals.

The English-to-sign result is about retrieval. The generator test does not separate generated motion from a mismatched clip. Real clips themselves are top-1 only 5.3% [3.0, 7.7] of the time, so a better generator could still rank poorly under this judge. In the running system we play a recording whenever the library has the span. Part of that library was cut automatically from iSign sentences and nobody reviewed the cuts. A short hand-written list drops English function words. The generator is called only for a stretch with no recording, and this test does not show that the motion is the intended sign.

One more limit, if we later test the whole production system on iSign test text. The live index still contains iSign training, validation, and test clips. A fair test has to take the test clips out of the index first. A low validation loss, or an avatar that moves, does not mean the generated sequence is correct ISL.

## 4. Conclusion

We built a recognizer that reads ISL landmarks as English, and a player that uses a recorded sign when the library has the span. On this development split the result we can stand behind is the robustness fine-tune: isolated exact match 67.5%, and 67.7% after a simulated 1.5 s rest, with a paired iSign-test BLEU gain of 0.17 [0.04, 0.29]. Open sentences stay near BLEU 4. Under back-translation the motion generator is not separable from a mismatched clip, and its wrists move far less than a recorded signer.

The signer split is approximate. We have not shown that the runs are different people. The recognition numbers are not a webcam test, and no fluent signer judged the generated signs. Next we would repeat the INCLUDE comparison on an official signer split, ask fluent signers to judge both directions, train the generator on word-aligned recordings, and capture more verified reference signs.

## References

[1] A. Joshi et al., "iSign: A benchmark for Indian Sign Language processing," in Findings of the Association for Computational Linguistics: ACL 2024, 2024, pp. 10827-10844, doi: 10.18653/v1/2024.findings-acl.643.

[2] A. Sridhar, R. G. Ganesan, P. Kumar, and M. M. Khapra, "INCLUDE: A large scale dataset for Indian Sign Language recognition," in Proc. 28th ACM Int. Conf. Multimedia, 2020, pp. 1366-1375, doi: 10.1145/3394171.3413528.

[3] A. Joshi, S. Agrawal, and A. Modi, "ISLTranslate: Dataset for translating Indian Sign Language," in Findings of the Association for Computational Linguistics: ACL 2023, 2023, pp. 10466-10475, doi: 10.18653/v1/2023.findings-acl.665.

[4] A. Joshi et al., "CISLR: Corpus for Indian Sign Language recognition," in Proc. 2022 Conf. Empirical Methods Natural Language Processing, 2022, pp. 10357-10366, doi: 10.18653/v1/2022.emnlp-main.707.

[5] N. C. Camgöz, O. Koller, S. Hadfield, and R. Bowden, "Sign language transformers: Joint end-to-end sign language recognition and translation," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2020, pp. 10023-10033, doi: 10.1109/CVPR42600.2020.01004.

[6] B. Saunders, N. C. Camgöz, and R. Bowden, "Progressive transformers for end-to-end sign language production," in Proc. Eur. Conf. Comput. Vis., 2020, pp. 687-705, doi: 10.1007/978-3-030-58621-8_40.

[7] P. Kapoor, R. Mukhopadhyay, S. B. Hegde, V. Namboodiri, and C. V. Jawahar, "Towards automatic speech to sign language generation," in Proc. Interspeech, 2021, doi: 10.21437/Interspeech.2021-1094.

[8] G. D. Upadhye et al., "SignVerse: Bridging communication through a bi-directional sign language translation system," Bull. Electr. Eng. Inform., vol. 15, no. 3, pp. 2832-2841, Jun. 2026, doi: 10.11591/eei.v15i3.11141.

[9] A. Joshi, V. Sharma, S. Singh, and A. Modi, "PoseStitch-SLT: Linguistically inspired pose-stitching for end-to-end sign language translation," in Proc. Conf. Empirical Methods Natural Language Processing, 2025, pp. 13834-13853, doi: 10.18653/v1/2025.emnlp-main.698.

[10] J. Zhang et al., "T2M-GPT: Generating human motion from textual descriptions with discrete representations," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2023, pp. 14730-14740, doi: 10.1109/CVPR52729.2023.01415.

[11] T. Kudo and J. Richardson, "SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing," in Proc. Conf. Empirical Methods Natural Language Processing: System Demonstrations, 2018, pp. 66-71, doi: 10.18653/v1/D18-2012.

[12] A. Vaswani et al., "Attention is all you need," in Adv. Neural Inf. Process. Syst., 2017, arXiv:1706.03762.