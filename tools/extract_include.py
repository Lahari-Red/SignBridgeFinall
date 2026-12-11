"""INCLUDE videos -> landmark features in the iSign layout (training/seqdata.py).

    python tools/extract_include.py --videos D:/datasets/INCLUDE/videos --out data/include

Each video is one ISL word (its folder name, e.g. "3. happy" -> "happy").
Frames are sampled at 12.5 fps and run through MediaPipe Pose + Hands, the
same models the live app uses. Features match iSign's preprocessing exactly:
body from pose *world* landmarks with depth zeroed (iSign's body landmarks
carry none), hands from image landmarks in pixel units, each block
normalised by seqdata.norm_body / norm_hand. Hands are assigned to the
signer's left/right by which pose wrist they sit on.

Writes <out>/include_feats.npy (float16, all clips concatenated) and
<out>/include_meta.npz (offsets, uid, text, category), resumable per video.
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from seqdata import BODY_DIM, FEATURE_DIM, HAND_DIM, TARGET_FPS, norm_body, norm_hand  # noqa: E402

MP_DIR = ROOT / "models" / "mediapipe"
VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv"}
P_L_WRIST, P_R_WRIST = 15, 16
_WORKER = {}


def word_of(path: Path, videos: Path) -> tuple[str, str]:
    """(word, category) from '<Category>/<n. word>/<file>'."""
    rel = path.relative_to(videos).parts
    category = rel[0] if len(rel) > 2 else ""
    folder = rel[-2]
    word = re.sub(r"^\s*\d+\s*[.)]?\s*", "", folder).strip().lower()
    return word, category


def _init() -> None:
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    _WORKER["pose"] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    _WORKER["hands"] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    _WORKER["ts"] = 0


def extract(path: str) -> tuple[str, np.ndarray | None, dict]:
    import cv2
    import mediapipe as mp

    pose_lm, hand_lm = _WORKER["pose"], _WORKER["hands"]
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = fps / TARGET_FPS
    frames, stats, i, next_t = [], {"frames": 0, "body": 0, "hands": 0}, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i + 1e-6 < next_t:
            i += 1
            continue
        next_t += step
        i += 1
        h, w = frame.shape[:2]
        if w > 960:  # landmarks are resolution-independent; smaller is faster
            frame = cv2.resize(frame, (960, int(h * 960 / w)))
            h, w = frame.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # Timestamps must strictly increase across every call on a landmarker.
        _WORKER["ts"] += 80
        ts = _WORKER["ts"]
        feat = np.zeros(FEATURE_DIM, np.float32)
        pres = pose_lm.detect_for_video(img, ts)
        pose_img = None
        if pres.pose_world_landmarks:
            world = np.array([[p.x, p.y, p.z] for p in pres.pose_world_landmarks[0]], np.float32)
            v = norm_body(world)
            if v is not None:
                v = v.reshape(33, 3)
                v[:, 2] = 0.0
                feat[:BODY_DIM] = v.reshape(-1)
                stats["body"] += 1
            pose_img = np.array([[p.x, p.y] for p in pres.pose_landmarks[0]], np.float32)
        hres = hand_lm.detect_for_video(img, ts)
        got_hand = False
        for lms in hres.hand_landmarks:
            if pose_img is None:
                continue
            pts = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
            d_l = float(np.linalg.norm(pts[0, :2] - pose_img[P_L_WRIST]))
            d_r = float(np.linalg.norm(pts[0, :2] - pose_img[P_R_WRIST]))
            if min(d_l, d_r) > 0.15:
                continue
            start = BODY_DIM if d_l < d_r else BODY_DIM + HAND_DIM
            v = norm_hand(pts * np.array([w, h, w], np.float32))
            if v is not None:
                feat[start: start + HAND_DIM] = v
                got_hand = True
        stats["hands"] += got_hand
        frames.append(feat)
        stats["frames"] += 1
    cap.release()
    if not frames or stats["body"] < 4:
        return path, None, stats
    return path, np.stack(frames), stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="D:/datasets/INCLUDE/videos")
    ap.add_argument("--out", default=str(ROOT / "data" / "include"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    videos, out = Path(args.videos), Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in videos.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if args.limit:
        files = files[: args.limit]
    todo = [p for p in files if not (out / "clips" / (p.relative_to(videos).as_posix().replace("/", "__") + ".npy")).exists()]
    print(f"{len(files)} videos, {len(todo)} to extract", flush=True)
    failed = 0
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        futs = [pool.submit(extract, str(p)) for p in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            path, feats, stats = fu.result()
            key = Path(path).relative_to(videos).as_posix().replace("/", "__")
            if feats is None:
                failed += 1
                (out / "clips" / (key + ".failed")).write_text(str(stats))
            else:
                np.save(out / "clips" / (key + ".npy"), feats.astype(np.float16))
            if k % 100 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} done, {failed} without a usable body", flush=True)

    # Assemble the flat store from every clip extracted so far.
    feats, offsets, uids, texts, cats = [], [0], [], [], []
    for p in files:
        key = p.relative_to(videos).as_posix().replace("/", "__")
        f = out / "clips" / (key + ".npy")
        if not f.exists():
            continue
        x = np.load(f)
        word, cat = word_of(p, videos)
        feats.append(x)
        offsets.append(offsets[-1] + len(x))
        uids.append(key)
        texts.append(word)
        cats.append(cat)
    if not feats:
        raise SystemExit("no clips extracted")
    np.save(out / "include_feats.npy", np.concatenate(feats).astype(np.float16))
    np.savez(out / "include_meta.npz", offsets=np.array(offsets, np.int64), uid=np.array(uids),
             text=np.array(texts), category=np.array(cats))
    words = sorted(set(texts))
    print(f"saved {len(uids)} clips, {len(words)} words, {offsets[-1]} frames -> {out}")


if __name__ == "__main__":
    main()
