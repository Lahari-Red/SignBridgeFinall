"""Record training sequences from your webcam.

    python training/collect_data.py --signs HELLO YES NO HELP THANK_YOU NEUTRAL \
                                    --sequences 40

Each sequence is 30 frames of MediaPipe hand landmarks saved to
data/raw/<SIGN>/<session>_<n>.npy. Press SPACE to arm a take, ESC to quit.

NEUTRAL (hands at rest / no sign) is not optional: without it the classifier
has no way to say "nothing is being signed" and will label idle hands as
whichever sign is closest.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import mediapipe as mp

from features import SEQUENCE_LENGTH, frame_features

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
HAND_TASK = ROOT / "models" / "mediapipe" / "hand_landmarker.task"


def make_landmarker() -> vision.HandLandmarker:
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(HAND_TASK)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )


def hands_from(result) -> dict[str, np.ndarray]:
    """Webcam feed IS mirrored (we flip it for the user), so MediaPipe's
    selfie-view handedness label is correct here without inversion."""
    out: dict[str, np.ndarray] = {}
    for lms, hd in zip(result.hand_world_landmarks, result.handedness):
        side = hd[0].category_name.lower()  # "left" / "right"
        if side in ("left", "right"):
            out[side] = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--signs", nargs="+", required=True)
    ap.add_argument("--sequences", type=int, default=40)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    landmarker = make_landmarker()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}.")

    ts = 0
    try:
        for sign in args.signs:
            target = RAW / sign
            target.mkdir(parents=True, exist_ok=True)
            existing = len(list(target.glob("*.npy")))
            print(f"\n=== {sign} — {existing} already recorded, adding {args.sequences} ===")
            taken = 0
            while taken < args.sequences:
                buf: list[np.ndarray] = []
                armed = False
                countdown_from = None
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        raise SystemExit("Camera read failed.")
                    frame = cv2.flip(frame, 1)
                    ts += 33
                    res = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                        ts,
                    )
                    hands = hands_from(res)

                    if armed and countdown_from and time.time() - countdown_from >= 1.0:
                        buf.append(frame_features(hands))

                    msg = (f"{sign}  take {taken + 1}/{args.sequences}   "
                           f"{'REC ' + str(len(buf)) + '/' + str(SEQUENCE_LENGTH) if buf else ('GET READY' if armed else 'SPACE = record, ESC = quit')}")
                    colour = (60, 220, 255) if buf else (200, 200, 200)
                    cv2.putText(frame, msg, (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
                    cv2.putText(frame, f"hands: {len(hands)}", (18, 74),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
                    cv2.imshow("SIGNBRIDGE — collect", frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        print("Stopped.")
                        return
                    if key == 32 and not armed:
                        armed = True
                        countdown_from = time.time()

                    if len(buf) >= SEQUENCE_LENGTH:
                        break

                seq = np.stack(buf[:SEQUENCE_LENGTH])
                out = target / f"{session}_{existing + taken:03d}.npy"
                np.save(out, seq)
                taken += 1
                print(f"  saved {out.relative_to(ROOT)}  shape={seq.shape}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
    print("\nDone. Next: python training/preprocess.py && python training/train.py")


if __name__ == "__main__":
    main()
