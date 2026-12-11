# What is real in SIGNBRIDGE

This file exists so no one has to reverse-engineer which parts of the demo are
genuine. It is kept accurate as capabilities land.

Verify the claims below yourself: `PORT=5001 ./tools/verify.sh`

## Verified working

**Avatar direction (Speech/Text → ISL) — real end to end.**
- Sign motion is captured from ISLRTC reference videos by
  `training/capture_signs.py` (MediaPipe Pose + Hands → VRM humanoid retarget).
  Nothing is hand-animated.
- All four playable signs drive the arm, wrist/palm, thumb and all four fingers.
  Measured peak deviation from rest, per sign:

  | Sign | upper arm | lower arm | wrist | thumb | index | middle | ring | little |
  |---|---|---|---|---|---|---|---|---|
  | HELLO | 66° | 84° | 64° | 38° | 71° | 62° | 67° | 64° |
  | YES | 62° | 80° | 74° | 70° | 88° | 92° | 76° | 71° |
  | NO | 45° | 73° | 99° | 54° | 51° | 56° | 68° | 68° |
  | THANK_YOU | 40° | 80° | 97° | 18° | 32° | 33° | 32° | 34° |

  Motion is continuous (≤22° per ~25 ms step) — it interpolates, it does not teleport.
- Every frame of every capture contains arm data (74/74, 86/86, 77/77, 67/67).
- `/api/status` derives model state from files on disk, never from a constant.
- The browser and the training pipeline run **the same** MediaPipe version
  (0.10.35) on **the same** `hand_landmarker.task`.

## Not real yet — by design

**No model has been trained.** `models/signbridge_lstm.pt` does not exist, so:
- the app reports `mode: "DEMO"` and shows the DEMO MODE badge;
- the recognition panel states that no predictions are being produced;
- the backend emits **zero** prediction events, verified by pushing 60 landmark
  frames and asserting nothing comes back. It does not guess, fall back to
  heuristics, or replay canned output.

Landmark tracking itself is real in DEMO MODE — the camera, MediaPipe and the
Socket.IO stream all work; only the classifier is absent.

**No metrics exist.** `results/` is empty. Any accuracy, precision, recall or F1
figure must come from `training/evaluate.py` on the held-out test split.
`preprocess.py` writes a dataset card recording signer and session counts, and
`evaluate.py` copies its caveat into `metrics.json` — a single-signer development
set is not a generalisation claim.

## Sign correctness — the important caveat

The animation is faithful to the reference video **as retargeted by software**.
That is not the same as being certified correct ISL, and this project does not
claim it is:

- Every sign carries `provenance.human_signoff`, currently `null` for all four.
  It should be set only after a person compares the avatar side by side with the
  ISLRTC video.
- Retargeting is lossy. Hand detection succeeded on roughly half the frames of
  each clip (e.g. 36 of 74 for HELLO); the player interpolates across those gaps.
  Fine handshape detail is the least reliable part of the capture.
- **HELP has no verified reference** and is marked `verified: false`. The UI shows
  "Animation unavailable" and plays nothing. It must not be given an approximated
  animation — inventing a sign is the one thing this project refuses to do.
- Words outside the vocabulary are reported as unsupported and never substituted
  with a different sign.

## Known limitations

- Speech recognition uses the Web Speech API: Chrome only, and it needs a network
  connection. Unsupported browsers are told so explicitly rather than simulated.
- Port 5000 is occupied by AirPlay Receiver on macOS by default; see README.
- The avatar renders only in a **visible** browser tab. Chrome suspends
  `requestAnimationFrame` and `ResizeObserver` in hidden tabs, so React Three
  Fiber cannot initialise or animate there. This affects automated screenshots,
  not real use.
- A composition-based authoring path (handshape × location × movement primitives)
  was evaluated and removed. Hand-picking those parameters would amount to
  inventing sign forms unless each choice were separately sourced.

## Confirmed in a browser

The avatar loads, faces the viewer, and is driven by real clip data. Sign
playback, the HELP "Animation unavailable" state, the per-token queue and the
history log were all exercised through the UI. Playback telemetry (phase,
progress, driven-bone count) was deliberately removed from the interface in the
2026-09-02 redesign — it is instrumentation for a developer, not information for
either person in the conversation. `tools/verify_avatar.ts` still measures it.

**Not confirmed visually:** sustained motion over a full sign. The verification
tab was always backgrounded, so frames only advanced when a screenshot forced a
paint, and the avatar appears to lag its target pose. The motion itself is
verified numerically instead (`tools/verify_avatar.ts`). Watch a sign play in a
foreground window to close this out.

## What still needs a human

1. Watch HELLO / YES / NO / THANK_YOU play in a foreground window and confirm the
   motion looks smooth and human.
2. Camera and microphone capture, and speech-recognition quality, on real hardware.
3. **ISL correctness review** of HELLO / YES / NO / THANK_YOU against the ISLRTC
   videos, then filling in `provenance.human_signoff` in each sign JSON.
4. Sourcing HELP from ISLRTC so it can be captured and flipped to verified.
5. Recording training data to enable REAL ML MODE.
