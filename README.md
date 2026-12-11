# SIGNBRIDGE

Real-time bidirectional communication between hearing users and Deaf/ISL users.

- **Speech/Text → ISL** — speech recognition or typing → canonical sign ID → verified sign definition → 3D signing avatar.
- **ISL → Speech/Text** — webcam → MediaPipe hand landmarks → LSTM → canonical sign ID → text → text-to-speech.

Read **[HONESTY.md](HONESTY.md)** for exactly which capabilities are real today.
Short version: the avatar direction is fully working on ISLRTC-sourced data; the
recognition direction ships as a complete, runnable pipeline with **no trained
model yet**, so the app runs in DEMO MODE and produces **no predictions at all**
rather than fake ones.

## Requirements

Python 3.13 · Node 20+ · a webcam and microphone · Chrome (for speech recognition).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
```

## Run

```bash
./run.sh                 # http://localhost:5000
PORT=5001 ./run.sh       # if 5000 is taken
```

> **macOS:** port 5000 is held by AirPlay Receiver by default. Turn it off in
> *System Settings → General → AirDrop & Handoff → AirPlay Receiver*, or use `PORT=5001`.

## Verify

```bash
PORT=5001 ./tools/verify.sh
```

Checks that every playable sign actually articulates the arm, wrist, thumb and all
four fingers; that unverified signs animate nothing; that the backend emits no
predictions without a model; and that no metrics are claimed without a trained model.

## Training the recogniser

The app runs without this, but recognition stays disabled until you do it.

```bash
# 1. Record. NEUTRAL is required — it is how the model says "no sign".
.venv/bin/python training/collect_data.py \
    --signs HELLO YES NO HELP THANK_YOU NEUTRAL --sequences 40

# 2. Split (stratified, grouped by recording session)
.venv/bin/python training/preprocess.py

# 3. Train (CPU, minutes)
.venv/bin/python training/train.py

# 4. Evaluate on the held-out test split → results/
.venv/bin/python training/evaluate.py
```

Restart the server afterwards; `/api/status` will flip to `REAL_ML` and the
header badge changes from DEMO MODE to REAL ML MODE.

## Adding a sign

Signs are never hand-authored — they are captured from a reference video, so the
animation is traceable to a source:

```bash
.venv/bin/python training/capture_signs.py \
    --video /path/to/REFERENCE.mp4 --id SIGN_ID --source "where this came from"
.venv/bin/python training/build_registry.py
```

A sign with no reference is written with `verified: false` and the UI shows
**"Animation unavailable"** instead of guessing. `HELP` is in that state today.

## Layout

| Path | Purpose |
|---|---|
| `frontend/` | Vite + React 19 + React Three Fiber UI |
| `backend/` | Flask + Socket.IO API, inference, sign mapping |
| `avatar/engine/` | Sign types, quaternion track player, rest pose |
| `avatar/signs/` | Sign definitions + generated `registry.json` |
| `avatar/models/` | `vaani.vrm` — VRM 1.0 humanoid, 54 bones, 30 finger bones |
| `training/` | Capture, feature extraction, model, train, evaluate |
| `models/` | Trained weights, label map, shared MediaPipe `.task` files |
| `data/`, `results/` | Recorded sequences; evaluation output |
| `tools/` | Verification harnesses |

`avatar/` never imports from `models/` or `data/`. Replacing the development
dataset with **iSign** means changing the dataset, `preprocess.py`, the model and
`models/label_map.json` — plus `DATASET_LABEL_MAP` in `backend/sign_mapping.py`
if the new labels are spelled differently. The website and avatar engine are untouched.

## How it works

**Text → avatar.** `POST /api/text-to-signs` returns a per-token plan marking each
word playable or not. The client plays each playable sign's quaternion track through
`avatar/engine/trackPlayer.ts`, easing in and out of a rest pose so signs never pop.

**Avatar data.** `training/capture_signs.py` runs MediaPipe Pose + Hands over a
reference video and retargets each frame onto the VRM humanoid. Bone rest directions
are read from the VRM itself (`training/vrm_rig.py`) rather than assumed, and rotations
are stored as **per-bone sparse quaternion tracks** — euler angles wrap at ±π and made
limbs spin during interpolation.

**Camera → text.** The browser runs MediaPipe HandLandmarker on the same
`hand_landmarker.task` the trainer used, and streams **raw** landmarks over Socket.IO.
Normalisation happens once, server-side (`training/features.py`), so training and
serving cannot drift apart. The server keeps a rolling 30-frame window and only emits
a prediction when confidence ≥ 0.80 on 3 consecutive windows.

## Credit

The VRM avatar and the ISL reference-video set were carried over from the author's
earlier **vaani** project. Sign motion is derived from Indian Sign Language Research
and Training Centre (ISLRTC) reference videos.
