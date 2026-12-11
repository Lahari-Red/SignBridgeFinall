"""Landmark feature format + storage for the full-iSign sentence models.

One per-frame feature layout (FEATURE_DIM = 225) is shared by:
  * the sign -> text Transformer (input),
  * the text -> sign Transformer (output),
  * the avatar retargeter (training/retarget.py only uses bone *directions*,
    which this normalisation preserves).

Layout per frame:
  [0:99]    body  - 33 pose *world* landmarks, centred on the shoulder
                    midpoint and scaled by shoulder width
  [99:162]  left hand  - 21 landmarks, centred on the wrist, scaled by palm
                         length (wrist -> middle-finger knuckle)
  [162:225] right hand - same
Missing body / hand -> zeros for that block.

Scaling by a fixed body measurement (not the per-frame max) keeps motion
undistorted: an arm stretching out no longer shrinks everything else.

Storage (per split, in a data directory):
  {split}_feats.npy  float16 (total_frames, 225)   all clips concatenated
  {split}_meta.npz   offsets (N+1,), uid (N,), text (N,), orig_frames (N,)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BODY_DIM = 33 * 3
HAND_DIM = 21 * 3
FEATURE_DIM = BODY_DIM + 2 * HAND_DIM    # 225
TARGET_FPS = 12.5
MAX_FRAMES = 240                         # 19.2 s at 12.5 fps

P_L_SHOULDER, P_R_SHOULDER = 11, 12


# ------------------------------------------------------------------
# Normalisation (shared by preprocessing, the live app and the avatar)
# ------------------------------------------------------------------

def norm_body(world: np.ndarray) -> np.ndarray | None:
    """33x3 pose world landmarks -> 99 floats, or None if unusable."""
    centre = (world[P_L_SHOULDER] + world[P_R_SHOULDER]) / 2
    scale = float(np.linalg.norm(world[P_L_SHOULDER] - world[P_R_SHOULDER]))
    if not np.isfinite(scale) or scale < 1e-6:
        return None
    return ((world - centre) / scale).reshape(-1)


def norm_hand(pts: np.ndarray) -> np.ndarray | None:
    """21x3 hand landmarks (any consistent units) -> 63 floats, or None."""
    rel = pts - pts[0]
    scale = float(np.linalg.norm(rel[9]))
    if not np.isfinite(scale) or scale < 1e-6:
        return None
    return (rel / scale).reshape(-1)


def resample_indices(n_frames: int, fps: float,
                     target_fps: float = TARGET_FPS,
                     max_frames: int = MAX_FRAMES) -> np.ndarray:
    """Source frame indices sampled at *target_fps*, capped at *max_frames*."""
    step = fps / target_fps
    idx = np.floor(np.arange(0, n_frames, step)).astype(int)
    return idx[idx < n_frames][:max_frames]


def features_from_pose(pose) -> tuple[np.ndarray, dict]:
    """pose_format.Pose (iSign / MediaPipe Holistic) -> (T, 225) float32.

    Uses POSE_WORLD_LANDMARKS for the body and the image-space hand
    landmarks (z rescaled to pixel units so hand directions are 3-D
    consistent)."""
    header = pose.header
    width = float(header.dimensions.width or 1)
    offs, off = {}, 0
    for c in header.components:
        offs[c.name] = (off, off + len(c.points))
        off += len(c.points)
    data = np.asarray(pose.body.data.filled(0) if hasattr(pose.body.data, "filled")
                      else pose.body.data)[:, 0].astype(np.float32)
    conf = np.asarray(pose.body.confidence)[:, 0]
    fps = float(pose.body.fps or 25)
    idx = resample_indices(data.shape[0], fps)

    out = np.zeros((len(idx), FEATURE_DIM), dtype=np.float32)
    got = {"body": 0, "left": 0, "right": 0}
    for k, i in enumerate(idx):
        a, b = offs["POSE_WORLD_LANDMARKS"]
        if conf[i, a:b].max() > 0:
            v = norm_body(data[i, a:b])
            if v is not None:
                out[k, :BODY_DIM] = v
                got["body"] += 1
        for side, name, start in (("left", "LEFT_HAND_LANDMARKS", BODY_DIM),
                                  ("right", "RIGHT_HAND_LANDMARKS", BODY_DIM + HAND_DIM)):
            a, b = offs[name]
            if conf[i, a:b].max() > 0:
                pts = data[i, a:b].copy()
                pts[:, 2] *= width
                v = norm_hand(pts)
                if v is not None:
                    out[k, start: start + HAND_DIM] = v
                    got[side] += 1
    stats = {"frames": len(idx), "orig_frames": int(data.shape[0]), "fps": fps, **got}
    return out, stats


# ------------------------------------------------------------------
# Storage
# ------------------------------------------------------------------

class SplitData:
    """Memory-mapped access to one stored split."""

    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.feats = np.load(data_dir / f"{split}_feats.npy", mmap_mode="r")
        meta = np.load(data_dir / f"{split}_meta.npz", allow_pickle=False)
        self.offsets = meta["offsets"]
        self.uid = [str(u) for u in meta["uid"]]
        self.text = [str(t) for t in meta["text"]]

    def __len__(self) -> int:
        return len(self.uid)

    def length(self, i: int) -> int:
        return int(self.offsets[i + 1] - self.offsets[i])

    def clip(self, i: int) -> np.ndarray:
        return np.asarray(self.feats[self.offsets[i]: self.offsets[i + 1]],
                          dtype=np.float32)


def is_flat_dir(data_dir: str | Path) -> bool:
    return (Path(data_dir) / "train_meta.npz").is_file()


def load_data_config(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "data_config.json").read_text())
