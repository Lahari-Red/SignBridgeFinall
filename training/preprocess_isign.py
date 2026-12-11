"""Preprocess the iSign dataset for sentence-level translation.

    # Inspect CSV columns
    python training/preprocess_isign.py \\
        --annotation-file path/to/iSign_v1.1.csv --inspect-only

    # Small test run (200 clips)
    python training/preprocess_isign.py \\
        --data-dir path/to/video-folder \\
        --annotation-file path/to/iSign_v1.1.csv \\
        --limit 200

    # Full run  (reads video clips from split-ZIP parts directly)
    python training/preprocess_isign.py \\
        --zip-parts iSign-videos_v1.1_part_aa iSign-videos_v1.1_part_ab \\
        --annotation-file path/to/iSign_v1.1.csv

Extracts MediaPipe Pose + Hand landmarks per frame, pairs with the
target English text, splits by video_id, and writes:
    data/sequences_seq2seq/{train,val,test}.npz
    models/vocab_seq2seq.json
    models/seq2seq_config.json
"""
from __future__ import annotations

import argparse
import bisect
import csv
import io
import json
import multiprocessing as mp_ctx
import os
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_seq2seq import Seq2SeqConfig
from vocab import Vocabulary

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
SEQ_DIR = ROOT / "data" / "sequences_seq2seq"
HAND_TASK = MODELS / "mediapipe" / "hand_landmarker.task"
POSE_TASK = MODELS / "mediapipe" / "pose_landmarker_full.task"

NUM_POSE_LM = 33
NUM_HAND_LM = 21
POSE_DIM = NUM_POSE_LM * 3       # 99
HAND_DIM = NUM_HAND_LM * 3       # 63
INPUT_DIM = POSE_DIM + HAND_DIM * 2   # 225

VAL_FRAC = 0.10
TEST_FRAC = 0.10
SEED = 17


# ------------------------------------------------------------------
# Split-ZIP reader
# ------------------------------------------------------------------

class _MultiPartFile(io.RawIOBase):
    """Read-only seekable view over concatenated file parts."""

    def __init__(self, paths: list[str]):
        super().__init__()
        self._fhs = [open(p, "rb") for p in paths]
        self._sizes = [os.path.getsize(p) for p in paths]
        self._starts: list[int] = []
        off = 0
        for s in self._sizes:
            self._starts.append(off)
            off += s
        self._total = off
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        else:
            self._pos = self._total + offset
        return self._pos

    def readinto(self, b):  # type: ignore[override]
        if self._pos >= self._total:
            return 0
        i = bisect.bisect_right(self._starts, self._pos) - 1
        local = self._pos - self._starts[i]
        fh = self._fhs[i]
        fh.seek(local)
        data = fh.read(min(len(b), self._sizes[i] - local))
        n = len(data)
        b[:n] = data
        self._pos += n
        return n

    def close(self) -> None:
        for fh in self._fhs:
            fh.close()
        super().close()


# ------------------------------------------------------------------
# Landmark extraction
# ------------------------------------------------------------------

def _normalise(pts: np.ndarray) -> np.ndarray:
    """Centre on first landmark, scale to unit max-norm, flatten."""
    pts = np.asarray(pts, dtype=np.float32).copy()
    pts -= pts[0]
    scale = float(np.linalg.norm(pts, axis=1).max())
    if scale > 1e-6:
        pts /= scale
    return pts.reshape(-1)


def _make_landmarkers():
    """Create MediaPipe Pose and Hand landmarkers in VIDEO mode."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(POSE_TASK)
            ),
            running_mode=vision.RunningMode.VIDEO,
        )
    )
    hand = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(HAND_TASK)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )
    return pose, hand


def extract_landmarks(video_path: str, max_frames: int,
                      pose_lm, hand_lm, ts_base: int = 0,
                      ) -> tuple[np.ndarray, int, int, int]:
    """Extract Pose + Hand landmarks from a video.

    VIDEO-mode landmarkers require strictly increasing timestamps for the
    lifetime of the landmarker, so callers reusing one landmarker across
    clips must pass the returned *next_ts_base* into the next call.

    Returns (features, actual_frames, detected_frames, next_ts_base).
    *features* has shape ``(max_frames, INPUT_DIM)``, zero-padded beyond
    *actual_frames*; *detected_frames* counts frames where pose or a hand
    was found. MediaPipe errors propagate to the caller.
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[np.ndarray] = []
    detected = 0
    ts_ms = ts_base

    while cap.isOpened() and len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ts_ms = ts_base + int(len(frames) * 1000.0 / fps)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        feat = np.zeros(INPUT_DIM, dtype=np.float32)
        found = False

        pr = pose_lm.detect_for_video(mp_img, ts_ms)
        if pr.pose_world_landmarks:
            lms = pr.pose_world_landmarks[0]
            pts = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)
            feat[:POSE_DIM] = _normalise(pts)
            found = True

        hr = hand_lm.detect_for_video(mp_img, ts_ms)
        for lms, hd in zip(hr.hand_world_landmarks, hr.handedness):
            side = hd[0].category_name.lower()
            pts = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)
            normed = _normalise(pts)
            if side == "left":
                feat[POSE_DIM: POSE_DIM + HAND_DIM] = normed
                found = True
            elif side == "right":
                feat[POSE_DIM + HAND_DIM:] = normed
                found = True

        detected += found
        frames.append(feat)

    cap.release()
    actual = len(frames)

    out = np.zeros((max_frames, INPUT_DIM), dtype=np.float32)
    if actual > 0:
        out[:actual] = np.stack(frames)
    # Leave a 1 s gap before the next clip's first timestamp.
    return out, actual, detected, ts_ms + 1000


# ------------------------------------------------------------------
# Worker pool (one ZIP handle + landmarker pair per process)
# ------------------------------------------------------------------

_W: dict = {}


def _worker_init(zip_parts: list[str] | None, max_frames: int) -> None:
    _W["pose"], _W["hand"] = _make_landmarkers()
    _W["max_frames"] = max_frames
    _W["ts"] = 0
    _W["zf"] = (
        zipfile.ZipFile(io.BufferedReader(_MultiPartFile(zip_parts), 1 << 20))
        if zip_parts else None
    )


def _process_clip(location: str):
    """Returns (features, actual_frames, detected_frames, error_or_None)."""
    zf = _W["zf"]
    video_path = location
    try:
        if zf is not None:
            tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
            tmp.write(zf.read(location))
            tmp.close()
            video_path = tmp.name
        feat, actual, detected, _W["ts"] = extract_landmarks(
            video_path, _W["max_frames"], _W["pose"], _W["hand"], _W["ts"]
        )
        return feat, actual, detected, None
    except Exception as e:  # recorded and reported, never silently dropped
        return None, 0, 0, f"{type(e).__name__}: {e}"
    finally:
        if zf is not None and video_path != location:
            os.unlink(video_path)


# ------------------------------------------------------------------
# UID-to-filename mapping
# ------------------------------------------------------------------

def _build_file_index_dir(data_dir: str) -> dict[str, str]:
    """Stem -> full path for every .mp4 under *data_dir*."""
    idx: dict[str, str] = {}
    for root, _dirs, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".mp4"):
                stem = os.path.splitext(f)[0]
                idx[stem] = os.path.join(root, f)
    return idx


def _build_file_index_zip(zf: zipfile.ZipFile) -> dict[str, str]:
    """Stem -> ZIP entry name for every .mp4 in the archive."""
    idx: dict[str, str] = {}
    for info in zf.infolist():
        if not info.is_dir() and info.filename.lower().endswith(".mp4"):
            stem = os.path.splitext(os.path.basename(info.filename))[0]
            idx[stem] = info.filename
    return idx


def _find_video(uid: str, file_index: dict[str, str]) -> str | None:
    """Resolve a CSV UID to a file-index key.

    In iSign v1.1 every UID is the clip's filename stem; the double-dash
    variant is only a fallback for other exports.
    """
    if uid in file_index:
        return uid
    # Double-dash: replace LAST hyphen with --
    parts = uid.rsplit("-", 1)
    if len(parts) == 2:
        dd = f"{parts[0]}--{parts[1]}"
        if dd in file_index:
            return dd
    return None


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--annotation-file", required=True,
                    help="Path to iSign_v1.1.csv")
    ap.add_argument("--data-dir",
                    help="Directory containing extracted .mp4 files")
    ap.add_argument("--zip-parts", nargs="+",
                    help="Split ZIP part files (reads clips on the fly)")
    ap.add_argument("--video-col", default="uid",
                    help="CSV column for video identifier (default: uid)")
    ap.add_argument("--text-col", default="text",
                    help="CSV column for target text (default: text)")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0,
                    help="Process at most N clips (0 = all)")
    ap.add_argument("--min-freq", type=int, default=2,
                    help="Min word frequency for vocabulary")
    ap.add_argument("--workers", type=int,
                    default=max(1, min(16, (os.cpu_count() or 2) - 2)),
                    help="Parallel landmark-extraction processes")
    ap.add_argument("--inspect-only", action="store_true",
                    help="Just print CSV columns and exit")
    args = ap.parse_args()

    # ── Read CSV ───────────────────────────────────────────────────
    with open(args.annotation_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if args.inspect_only:
        print(f"Annotation file: {args.annotation_file}")
        print(f"Columns: {fieldnames}")
        print(f"Total rows: {len(rows)}")
        print(f"\nFirst 5 rows:")
        for r in rows[:5]:
            print(f"  {dict(r)}")
        # Show video_id distribution
        vid_col = args.video_col
        if vid_col in fieldnames:
            vids = defaultdict(int)
            for r in rows:
                vid_id = r[vid_col].rsplit("-", 1)[0]
                vids[vid_id] += 1
            print(f"\nUnique video_ids (from '{vid_col}' column): {len(vids)}")
            print(f"Clips per video_id: min {min(vids.values())}, "
                  f"max {max(vids.values())}, "
                  f"median {sorted(vids.values())[len(vids)//2]}")
        return

    vid_col = args.video_col
    txt_col = args.text_col
    if vid_col not in fieldnames:
        raise SystemExit(
            f"Column '{vid_col}' not in CSV. Available: {fieldnames}"
        )
    if txt_col not in fieldnames:
        raise SystemExit(
            f"Column '{txt_col}' not in CSV. Available: {fieldnames}"
        )

    # ── Build file index ───────────────────────────────────────────
    zf: zipfile.ZipFile | None = None
    if args.data_dir:
        file_index = _build_file_index_dir(args.data_dir)
        print(f"Found {len(file_index)} .mp4 files in {args.data_dir}")
    elif args.zip_parts:
        for p in args.zip_parts:
            if not os.path.isfile(p):
                raise SystemExit(f"ZIP part not found: {p}")
        mp_file = io.BufferedReader(
            _MultiPartFile(args.zip_parts), buffer_size=1 << 20
        )
        zf = zipfile.ZipFile(mp_file)
        file_index = _build_file_index_zip(zf)
        print(f"Found {len(file_index)} .mp4 entries in split ZIP")
    else:
        raise SystemExit(
            "Provide --data-dir (extracted videos) or --zip-parts (split ZIP)."
        )

    # ── Match UIDs to videos ───────────────────────────────────────
    matched: list[dict] = []
    empty_text = no_video = 0
    for r in rows:
        uid = r[vid_col]
        text = r[txt_col].strip()
        if not text:
            empty_text += 1
            continue
        key = _find_video(uid, file_index)
        if key is None:
            no_video += 1
            continue
        matched.append({"uid": uid, "text": text, "key": key})

    print(f"Matched {len(matched)} / {len(rows)} rows "
          f"({empty_text} empty text, {no_video} with no video)")
    if not matched:
        raise SystemExit("No clips matched. Check --data-dir / --zip-parts.")

    # ── Select subset (--limit) by whole video_ids ─────────────────
    by_video: dict[str, list[dict]] = defaultdict(list)
    for m in matched:
        by_video[m["uid"].rsplit("-", 1)[0]].append(m)

    if 0 < args.limit < len(matched):
        video_ids = sorted(by_video.keys())
        np.random.default_rng(SEED).shuffle(video_ids)
        selected: list[dict] = []
        for vid in video_ids:
            selected.extend(by_video[vid][: args.limit - len(selected)])
            if len(selected) >= args.limit:
                break
        matched = selected
        by_video = defaultdict(list)
        for m in matched:
            by_video[m["uid"].rsplit("-", 1)[0]].append(m)
    print(f"Attempting {len(matched)} clips from {len(by_video)} video_ids")

    # ── Split by video_id, balanced on clip count ──────────────────
    # Videos hold 1-492 clips, so splitting video_ids by count gives
    # lopsided splits; fill test then val up to their clip quotas.
    video_ids = sorted(by_video.keys())
    np.random.default_rng(SEED + 1).shuffle(video_ids)
    quota = {"test": TEST_FRAC * len(matched), "val": VAL_FRAC * len(matched)}
    filled = {"test": 0, "val": 0}
    split_map: dict[str, str] = {}
    for vid in video_ids:
        n = len(by_video[vid])
        for s in ("test", "val"):
            if filled[s] < quota[s] and filled[s] + n <= 1.5 * quota[s]:
                split_map[vid] = s
                filled[s] += n
                break
        else:
            split_map[vid] = "train"

    # ── Extract landmarks (parallel CPU: MediaPipe has no GPU on Windows)
    locations = [file_index[m["key"]] for m in matched]
    print(f"Extracting landmarks with {args.workers} worker processes...")
    results: list = [None] * len(matched)
    t0 = time.time()
    with mp_ctx.Pool(args.workers, initializer=_worker_init,
                     initargs=(args.zip_parts if zf is not None else None,
                               args.max_frames)) as pool:
        for i, res in enumerate(pool.imap(_process_clip, locations,
                                          chunksize=4)):
            results[i] = res
            if (i + 1) % 250 == 0 or i + 1 == len(matched):
                rate = (i + 1) / (time.time() - t0)
                eta = (len(matched) - i - 1) / rate
                print(f"  {i + 1}/{len(matched)}  "
                      f"({rate:.1f} clips/s, ETA {eta / 60:.1f} min)",
                      flush=True)

    # ── Keep clips with real detections ────────────────────────────
    kept: dict[str, list] = {"train": [], "val": [], "test": []}
    errors: list[str] = []
    n_err = n_noframes = n_nodetect = 0
    detect_ratios: list[float] = []
    for m, (feat, actual, detected, err) in zip(matched, results):
        if err is not None:
            n_err += 1
            if len(errors) < 10:
                errors.append(f"{m['uid']}: {err}")
            continue
        if actual == 0:
            n_noframes += 1
            continue
        if detected == 0:
            n_nodetect += 1
            continue
        detect_ratios.append(detected / actual)
        split = split_map[m["uid"].rsplit("-", 1)[0]]
        kept[split].append((m, feat, actual))

    n_kept = sum(len(v) for v in kept.values())
    print(f"\nPreprocessed OK: {n_kept} / {len(matched)} attempted")
    print(f"  errors: {n_err}, unreadable/0 frames: {n_noframes}, "
          f"no pose/hand detected: {n_nodetect}")
    if detect_ratios:
        print(f"  mean fraction of frames with detections: "
              f"{float(np.mean(detect_ratios)):.3f}")
    for e in errors:
        print(f"  ! {e}")
    for s in ("train", "val", "test"):
        print(f"  {s:5} {len(kept[s]):5} clips")
    if not kept["train"] or not kept["val"] or not kept["test"]:
        raise SystemExit("A split is empty; not saving.")

    # ── Vocabulary (train split only) & save ───────────────────────
    vocab = Vocabulary.build([m["text"] for m, _, _ in kept["train"]],
                             min_freq=args.min_freq)
    print(f"Vocabulary: {len(vocab)} tokens (min_freq={args.min_freq})")

    SEQ_DIR.mkdir(parents=True, exist_ok=True)
    max_tgt_overall = 0
    for split_name, items in kept.items():
        tgt_list = [vocab.encode(m["text"]) for m, _, _ in items]
        max_tgt = max(len(t) for t in tgt_list)
        max_tgt_overall = max(max_tgt_overall, max_tgt)
        tgt_arr = np.full((len(items), max_tgt), vocab.pad_idx, dtype=np.int64)
        for j, t in enumerate(tgt_list):
            tgt_arr[j, : len(t)] = t
        np.savez_compressed(
            SEQ_DIR / f"{split_name}.npz",
            src=np.stack([f for _, f, _ in items]),
            src_len=np.array([a for _, _, a in items], dtype=np.int32),
            tgt=tgt_arr,
            tgt_len=np.array([len(t) for t in tgt_list], dtype=np.int32),
            uid=np.array([m["uid"] for m, _, _ in items]),
            text=np.array([m["text"] for m, _, _ in items]),
        )
        print(f"  Saved {split_name}.npz ({len(items)} clips)")

    MODELS.mkdir(parents=True, exist_ok=True)
    vocab.save(MODELS / "vocab_seq2seq.json")
    Seq2SeqConfig(
        input_dim=INPUT_DIM,
        max_src_len=args.max_frames,
        max_tgt_len=max_tgt_overall + 5,
        vocab_size=len(vocab),
    ).save(MODELS / "seq2seq_config.json")

    report = {
        "csv_rows": len(rows), "empty_text": empty_text,
        "no_video": no_video, "attempted": len(matched),
        "video_ids": len(by_video), "preprocessed_ok": n_kept,
        "errors": n_err, "zero_frames": n_noframes,
        "no_detections": n_nodetect,
        "mean_detect_fraction": float(np.mean(detect_ratios)) if detect_ratios else 0.0,
        "splits": {s: len(v) for s, v in kept.items()},
        "vocab_size": len(vocab), "max_frames": args.max_frames,
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "error_examples": errors,
    }
    SEQ_DIR.joinpath("preprocess_report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print("\nDone. Report -> data/sequences_seq2seq/preprocess_report.json")


if __name__ == "__main__":
    main()
