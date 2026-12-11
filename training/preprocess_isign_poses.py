"""Build full-iSign sentence data from the dataset's pre-extracted poses.

    python training/preprocess_isign_poses.py                 # all clips
    python training/preprocess_isign_poses.py --limit 5000    # quick check

Reads iSign-poses_v1.1_part_a{a,b,c,d} (MediaPipe Holistic, published with
the dataset) straight from the split ZIP — no landmark extraction needed —
builds the shared 225-d features (training/seqdata.py), splits by video_id
(balanced on clip count), trains a SentencePiece vocabulary on the train
split, and writes to data/sequences_isign_full/ (or --out):

    {train,val,test}_feats.npy, {train,val,test}_meta.npz
    spm.model, data_config.json, preprocess_report.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing as mp_ctx
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess_isign import _MultiPartFile  # noqa: E402
from seqdata import FEATURE_DIM, MAX_FRAMES, TARGET_FPS, features_from_pose  # noqa: E402
from vocab import SubwordVocab  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ISIGN = (Path.home() / ".cache/huggingface/hub/datasets--Exploration-Lab--iSign"
                 / "snapshots/e4ee6c5f0d9dfcbc74205e3f1388ce94da26c298")
VAL_FRAC = TEST_FRAC = 0.10
SEED = 17

_W: dict = {}


def _init(parts: list[str]) -> None:
    _W["zf"] = zipfile.ZipFile(io.BufferedReader(_MultiPartFile(parts), 1 << 20))


def _work(entry: str):
    from pose_format import Pose
    try:
        feats, stats = features_from_pose(Pose.read(_W["zf"].read(entry)))
        return feats.astype(np.float16), stats, None
    except Exception as e:  # recorded, never silently dropped
        return None, None, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--isign-dir", default=str(DEFAULT_ISIGN))
    ap.add_argument("--out", default=str(ROOT / "data" / "sequences_isign_full"))
    ap.add_argument("--limit", type=int, default=0, help="Use at most N clips")
    ap.add_argument("--vocab-size", type=int, default=4000)
    ap.add_argument("--workers", type=int,
                    default=max(1, min(24, (os.cpu_count() or 2) - 4)))
    args = ap.parse_args()

    isign = Path(args.isign_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = [str(isign / f"iSign-poses_v1.1_part_a{c}") for c in "abcd"]
    for p in parts:
        if not os.path.isfile(p):
            raise SystemExit(f"Missing pose ZIP part: {p}")

    # ── Annotations & pose index ───────────────────────────────────
    with open(isign / "iSign_v1.1.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    zf = zipfile.ZipFile(io.BufferedReader(_MultiPartFile(parts), 1 << 20))
    entries = {Path(i.filename).stem: i.filename for i in zf.infolist() if not i.is_dir()}
    zf.close()

    clips, empty, missing = [], 0, 0
    for r in rows:
        text = r["text"].strip()
        if not text:
            empty += 1
        elif r["uid"] not in entries:
            missing += 1
        else:
            clips.append({"uid": r["uid"], "text": text, "entry": entries[r["uid"]]})
    print(f"{len(clips)} usable clips of {len(rows)} rows "
          f"({empty} empty text, {missing} without a pose file)")

    by_video: dict[str, list[dict]] = defaultdict(list)
    for c in clips:
        by_video[c["uid"].rsplit("-", 1)[0]].append(c)
    if 0 < args.limit < len(clips):
        vids = sorted(by_video)
        np.random.default_rng(SEED).shuffle(vids)
        chosen: list[dict] = []
        for v in vids:
            chosen.extend(by_video[v][: args.limit - len(chosen)])
            if len(chosen) >= args.limit:
                break
        clips = chosen
        by_video = defaultdict(list)
        for c in clips:
            by_video[c["uid"].rsplit("-", 1)[0]].append(c)

    # ── Split by video_id, balanced on clip count ──────────────────
    vids = sorted(by_video)
    np.random.default_rng(SEED + 1).shuffle(vids)
    quota = {"test": TEST_FRAC * len(clips), "val": VAL_FRAC * len(clips)}
    filled = {"test": 0, "val": 0}
    split_of: dict[str, str] = {}
    for v in vids:
        n = len(by_video[v])
        for s in ("test", "val"):
            if filled[s] < quota[s] and filled[s] + n <= 1.5 * quota[s]:
                split_of[v], filled[s] = s, filled[s] + n
                break
        else:
            split_of[v] = "train"
    print(f"{len(clips)} clips from {len(vids)} videos; building features with "
          f"{args.workers} workers...")

    # ── Features (parallel) ────────────────────────────────────────
    t0 = time.time()
    store = {s: {"feats": [], "uid": [], "text": [], "orig": []} for s in ("train", "val", "test")}
    errors, n_err, n_nobody, n_trunc = [], 0, 0, 0
    det = {"body": 0.0, "left": 0.0, "right": 0.0}
    with mp_ctx.Pool(args.workers, initializer=_init, initargs=(parts,)) as pool:
        for i, (feats, stats, err) in enumerate(
                pool.imap(_work, [c["entry"] for c in clips], chunksize=16)):
            c = clips[i]
            if err is not None:
                n_err += 1
                if len(errors) < 10:
                    errors.append(f"{c['uid']}: {err}")
            elif stats["frames"] == 0 or stats["body"] == 0:
                n_nobody += 1
            else:
                s = store[split_of[c["uid"].rsplit("-", 1)[0]]]
                s["feats"].append(feats)
                s["uid"].append(c["uid"])
                s["text"].append(c["text"])
                s["orig"].append(stats["orig_frames"])
                n_trunc += stats["orig_frames"] > stats["frames"] * stats["fps"] / TARGET_FPS + 1
                for k in det:
                    det[k] += stats[k] / stats["frames"]
            if (i + 1) % 5000 == 0 or i + 1 == len(clips):
                rate = (i + 1) / (time.time() - t0)
                print(f"  {i + 1}/{len(clips)}  ({rate:.0f} clips/s, "
                      f"ETA {(len(clips) - i - 1) / rate / 60:.1f} min)", flush=True)

    kept = sum(len(s["uid"]) for s in store.values())
    print(f"\nkept {kept}/{len(clips)}  (errors {n_err}, no body detected {n_nobody}, "
          f"longer than {MAX_FRAMES / TARGET_FPS:.1f}s and truncated {n_trunc})")
    for e in errors:
        print("  !", e)

    # ── Save splits ────────────────────────────────────────────────
    for name, s in store.items():
        lengths = np.array([len(f) for f in s["feats"]], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        np.save(out / f"{name}_feats.npy",
                np.concatenate(s["feats"]) if s["feats"] else
                np.zeros((0, FEATURE_DIM), np.float16))
        np.savez(out / f"{name}_meta.npz", offsets=offsets, uid=np.array(s["uid"]),
                 text=np.array(s["text"]), orig_frames=np.array(s["orig"]))
        print(f"  {name:5} {len(s['uid']):6} clips, {int(offsets[-1]):8} frames")

    vocab = SubwordVocab.train(store["train"]["text"], out / "spm", args.vocab_size)
    print(f"SentencePiece vocabulary: {len(vocab)} pieces (train split only)")

    (out / "data_config.json").write_text(json.dumps({
        "feature_dim": FEATURE_DIM, "target_fps": TARGET_FPS, "max_frames": MAX_FRAMES,
        "vocab_file": "spm.model", "source": "iSign v1.1 pre-extracted poses (MediaPipe Holistic)",
    }, indent=2) + "\n")
    report = {
        "csv_rows": len(rows), "empty_text": empty, "no_pose_file": missing,
        "attempted": len(clips), "videos": len(vids), "kept": kept,
        "errors": n_err, "no_body": n_nobody, "truncated": int(n_trunc),
        "splits": {k: len(v["uid"]) for k, v in store.items()},
        "mean_detect_fraction": {k: v / max(kept, 1) for k, v in det.items()},
        "vocab_size": len(vocab), "elapsed_min": round((time.time() - t0) / 60, 1),
        "error_examples": errors,
    }
    (out / "preprocess_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Done in {report['elapsed_min']} min -> {out}")


if __name__ == "__main__":
    main()
