"""Turn an ISL reference video into a VRM animation track.

    python training/capture_signs.py --video HELLO.mp4 --id HELLO --source "..."

Runs MediaPipe Pose + Hands over the clip, retargets every frame onto the VRM
humanoid rig, and writes avatar/signs/<ID>.json.

This is the ONLY way sign animation data enters the project. Nothing here
invents motion: if a frame has no detection it is dropped, and if a clip yields
no arm data at all the sign is written with verified=false so the UI refuses to
play it.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import mediapipe as mp

from retarget import H_WRIST, P_L_WRIST, P_R_WRIST, Retargeter
from vrm_rig import HUMANOID_PARENT, VrmRig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MP_DIR = ROOT / "models" / "mediapipe"
SIGNS_DIR = ROOT / "avatar" / "signs"
VRM_PATH = ROOT / "avatar" / "models" / "vaani.vrm"


def smooth_quats(quats: list[list[float]], window: int = 5) -> list[list[float]]:
    """Slerp-free quaternion smoothing: hemisphere-align, average, renormalise.

    Fingertip landmarks are noisy, and chaining per-joint rotations amplifies
    that noise into visible jitter. A short symmetric window damps it without
    smearing the sign's actual movement.
    """
    if len(quats) < 3:
        return quats
    arr = np.array(quats, dtype=float)
    half = window // 2
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo, hi = max(0, i - half), min(len(arr), i + half + 1)
        win = arr[lo:hi].copy()
        ref = arr[i]
        # Align every sample to the centre sample's hemisphere before averaging.
        flip = (win @ ref) < 0
        win[flip] *= -1
        m = win.mean(axis=0)
        n = np.linalg.norm(m)
        out[i] = m / n if n > 1e-9 else ref
    return [[round(float(v), 5) for v in q] for q in out]


def assign_side(hand_img_landmarks, pose_img: np.ndarray | None) -> str | None:
    """Which of the signer's hands is this? Decided by image-space proximity to
    the pose wrists, so it is correct whether or not the video is mirrored."""
    if pose_img is None:
        return None
    wrist = np.array([hand_img_landmarks[H_WRIST].x, hand_img_landmarks[H_WRIST].y])
    d_left = float(np.linalg.norm(wrist - pose_img[P_L_WRIST]))
    d_right = float(np.linalg.norm(wrist - pose_img[P_R_WRIST]))
    # A wrist far from both is a spurious detection.
    if min(d_left, d_right) > 0.15:
        return None
    return "left" if d_left < d_right else "right"


def smooth(seq: list[np.ndarray | None], window: int = 3) -> list[np.ndarray | None]:
    """Moving average over present frames — landmark jitter shows up as visible
    shake on a rigged avatar, so it is damped before solving."""
    out: list[np.ndarray | None] = []
    half = window // 2
    for i, cur in enumerate(seq):
        if cur is None:
            out.append(None)
            continue
        stack = [seq[j] for j in range(max(0, i - half), min(len(seq), i + half + 1))
                 if seq[j] is not None]
        out.append(np.mean(stack, axis=0) if stack else cur)
    return out


def capture(video: Path, sign_id: str, source: str, fps_out: float | None = None) -> dict:
    rig = VrmRig(VRM_PATH)
    rt = Retargeter(rig)

    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(MP_DIR / "pose_landmarker_full.task")
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(MP_DIR / "hand_landmarker.task")
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    pose_seq: list[np.ndarray | None] = []
    hand_seq: list[dict[str, np.ndarray]] = []
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = int(n * 1000 / fps)
        rgb = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )

        pres = pose.detect_for_video(rgb, ts)
        pose_img = None
        if pres.pose_world_landmarks:
            pose_seq.append(
                np.array([[p.x, p.y, p.z] for p in pres.pose_world_landmarks[0]])
            )
            pose_img = np.array([[p.x, p.y] for p in pres.pose_landmarks[0]])
        else:
            pose_seq.append(None)

        hres = hands.detect_for_video(rgb, ts)
        per_side: dict[str, np.ndarray] = {}
        for k, lms in enumerate(hres.hand_world_landmarks):
            # MediaPipe's handedness label assumes a mirrored (selfie) image,
            # which these reference videos are not. Rather than depend on that,
            # assign each hand to whichever pose wrist it actually sits on.
            side = assign_side(hres.hand_landmarks[k], pose_img)
            if side is None:
                continue
            per_side[side] = np.array([[p.x, p.y, p.z] for p in lms])
        hand_seq.append(per_side)
        n += 1
    cap.release()
    pose.close()
    hands.close()

    pose_seq = smooth(pose_seq, window=3)
    for side in ("left", "right"):
        col = [h.get(side) for h in hand_seq]
        col = smooth(col, window=5)
        for i, v in enumerate(col):
            if v is not None:
                hand_seq[i][side] = v
            else:
                hand_seq[i].pop(side, None)

    # Per-bone sparse tracks. A bone is keyed only on frames where it was
    # actually detected, so a dropped hand leaves a gap the player interpolates
    # across instead of snapping the fingers back to rest.
    tracks: dict[str, dict[str, list]] = {}
    arm_frames = 0
    n_frames = 0
    for i, pw in enumerate(pose_seq):
        world = {}
        if pw is not None:
            world.update(rt.solve_arms(pw))
            arm_frames += 1
        for side, hw in hand_seq[i].items():
            w_lower = world.get(f"{side}LowerArm")
            if w_lower is None:
                continue
            world.update(rt.solve_hand(side, hw, w_lower))
        if not world:
            continue
        n_frames += 1
        t = round(i / fps, 4)
        for bone, q in Retargeter.localize(world, HUMANOID_PARENT).items():
            tr = tracks.setdefault(bone, {"times": [], "quats": []})
            # Keep consecutive quaternions in the same hemisphere: q and -q are
            # the same rotation, but slerp between opposite signs takes the
            # long way around.
            if tr["quats"]:
                prev = tr["quats"][-1]
                if sum(a * b for a, b in zip(prev, q)) < 0.0:
                    q = [-v for v in q]
            tr["times"].append(t)
            tr["quats"].append(q)

    if not tracks:
        raise SystemExit(f"{sign_id}: no usable frames detected in {video}")

    for bone, tr in tracks.items():
        # Arms are already stable; fingers carry nearly all of the jitter.
        is_finger = any(k in bone for k in ("Thumb", "Index", "Middle", "Ring", "Little"))
        tr["quats"] = smooth_quats(tr["quats"], window=5 if is_finger else 3)

    # Rebase to zero.
    t0 = min(tr["times"][0] for tr in tracks.values())
    end = 0.0
    for tr in tracks.values():
        tr["times"] = [round(t - t0, 4) for t in tr["times"]]
        end = max(end, tr["times"][-1])
    duration_ms = int(round(end * 1000))

    bones_seen = set(tracks)
    has_arms = any(b.endswith(("UpperArm", "LowerArm")) for b in bones_seen)
    fingers = {b for b in bones_seen
               if any(k in b for k in ("Thumb", "Index", "Middle", "Ring", "Little"))}
    frames = list(range(n_frames))

    return {
        "id": sign_id,
        "gloss": sign_id,
        "verified": bool(has_arms and fingers),
        "provenance": {
            "source": source,
            "method": "MediaPipe Pose + Hands (Tasks 1.0.1) → VRM humanoid retarget",
            "video_file": video.name,
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "human_signoff": None,
        },
        "fps": round(fps, 3),
        "durationMs": duration_ms,
        "phases": ["neutral", "transition", "handshape", "movement", "final", "neutral"],
        "coverage": {
            "frames": n_frames,
            "frames_with_arms": arm_frames,
            "bones": len(bones_seen),
            "finger_bones": len(fingers),
            "has_arms": has_arms,
        },
        "track": {"type": "mocap", "format": "quat", "bones": tracks},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--source", required=True, help="Human-readable provenance")
    args = ap.parse_args()

    clip = capture(args.video, args.id, args.source)
    SIGNS_DIR.mkdir(parents=True, exist_ok=True)
    out = SIGNS_DIR / f"{args.id}.json"
    out.write_text(json.dumps(clip, separators=(",", ":")))
    c = clip["coverage"]
    print(
        f"{args.id:10} → {out.name}  frames={c['frames']:3} "
        f"arms={c['frames_with_arms']:3} bones={c['bones']:2} "
        f"fingers={c['finger_bones']:2} verified={clip['verified']} "
        f"dur={clip['durationMs']}ms"
    )


if __name__ == "__main__":
    main()
