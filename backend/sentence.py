"""Sentence-level translation with the iSign-trained Transformers.

sign -> text : the live landmark stream is cut into sentences (a sentence ends
               when the hands leave the signing space) and converted to the
               225-d layout of training/seqdata.py. The open model (trained on
               iSign plus sentences stitched from INCLUDE / iSign word clips)
               reads it freely and is shown only above a calibrated confidence;
               otherwise it is scored against every sentence in sentences.txt
               and returned only when the best clearly beats the runner-up.
text -> sign : a recorded clip when one exists (captured ISLRTC sign,
               INCLUDE word, iSign word, or a slice cut from an iSign sentence).
               Neighbouring clips are stitched. Any stretch of words with no
               clip is signed by the text-to-motion transformer and labelled
               generated, not as a verified sign.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from paths import AVATAR_MODELS_DIR, MODELS_DIR, SIGN_REGISTRY  # noqa: E402
from seqdata import (BODY_DIM, FEATURE_DIM, HAND_DIM, MAX_FRAMES,  # noqa: E402
                     TARGET_FPS, norm_body, norm_hand)

SIGN2TEXT_CKPT = MODELS_DIR / "signbridge_seq2seq_full.pt"
# Free (open-vocabulary) reading: trained on iSign plus sentences stitched from
# INCLUDE / iSign word clips (training/stitch_data.py). Shown only when its
# mean per-token log-probability reaches the cut-off, chosen on held-out data
# (training/calibrate_open.py): it then answers ~10% of unseen-signer INCLUDE
# sequences at 88% exactly right and reviewed sentences at 93%. Below it, the
# closed-set sentence list is tried, then "couldn't understand".
# v6 = v5 fine-tuned for what live learners do (training/train_seq2seq.py
# --robust): half-to-double speed, held poses, hands resting before/after,
# pauses between words. Measured on unseen INCLUDE signers
# (training/eval_robustness.py, results/robustness_*.json): a sign with 1.5 s
# of rest around it went from 5% right (v5) to 68% (v6); clean clips 69% -> 68%;
# paused 2-3 word sentences in the right order 23% -> 36%.
OPEN_CKPT = MODELS_DIR / "signbridge_seq2seq_v6.pt"
# Fills words that have no recorded clip. Output is labelled generated.
T2M_CKPT = MODELS_DIR / "text2motion.pt"
OPEN_CONF_THRESHOLD = -0.068
# Show the transformer's best guess even when it is unsure. Isolated INCLUDE
# words at -1.0 are still right about 73% of the time; below this floor the
# guess is dropped. The confidence bar stays on the stricter cut-off above,
# so a low score is visible.
UNSURE_CONF_THRESHOLD = -1.8
# Isolated INCLUDE words only. On 699 unseen-signer clips the free reader is
# exact 70% of the time. At -0.25 it speaks 65% of them and 86% of those
# answers are the right word. Sentences stay on the stricter gate above.
WORD_CONF_THRESHOLD = -0.25
INCLUDE_DIR = MODELS_DIR.parent / "data" / "include"
# Signs cut out of iSign sentences by sign spotting (training/sign_spotting.py).
# A score of 0.2 or more matched INCLUDE's own clip for 7 of 8 shared words.
# Lower scores are still real slices of a signed sentence, so they are played,
# and the clip's source line says the spotter was not sure of the cut.
SPOTTED_DIR = MODELS_DIR.parent / "results" / "spotted"
SPOT_SURE = 0.2
# After watching 4 signers' best-scoring moment for each: accepted below the
# score when 3+ signers make the same sign, rejected above it when they don't.
SPOT_ACCEPT = {"college", "study"}
SPOT_REJECT = {"colleges"}
VRM_PATH = AVATAR_MODELS_DIR / "vaani.vrm"
SENTENCE_LIST = Path(__file__).resolve().parent / "sentences.txt"
# Manual corrections after watching the actual source video for every listed
# sentence's candidate clips (the automatic coverage score alone picked a
# clip that either barely moved or wasn't signing at all). Value is the uid
# of the correct clip, or None when NONE of iSign's candidates are usable
# and the sentence should be signed word by word instead.
# Rebuild by re-running this check whenever sentences.txt changes.
CLIP_OVERRIDES: dict[str, str | None] = {
    "go": "2b2718e10f2f-115",           # was 1f1bb4e3121b-326: hands barely move
    "let's write": "a008d40f8e85-51",   # was 1f1bb4e3121b-164: hands barely move
    "what is your name": None,          # every candidate is unrelated concert/stage footage
}
ISIGN_DIR = MODELS_DIR.parent / "data" / "sequences_isign_full"
# ISL grammar has no articles and drops forms of "to be"; signing them would
# add signs a Deaf reader would not expect.
ISL_UNSIGNED = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "to", "of",
                "do", "does", "did", "will", "would", "shall"}
# ISL expresses negation with its own sign (NOT / NO), not with "did"/"do".
NEGATIONS = {"not", "never", "didn't", "don't", "doesn't", "isn't", "wasn't", "aren't",
             "weren't", "won't", "wouldn't", "can't", "cannot", "haven't", "hasn't", "didnt",
             "dont", "doesnt", "isnt", "wont", "cant"}
IRREGULAR = {"went": "go", "gone": "go", "goes": "go", "ate": "eat", "eaten": "eat",
             "saw": "see", "seen": "see", "took": "take", "taken": "take", "made": "make",
             "said": "say", "ran": "run", "came": "come", "bought": "buy", "told": "tell",
             "thought": "think", "wrote": "write", "written": "write", "spoke": "speak",
             "sat": "sit", "stood": "stand", "knew": "know", "gave": "give", "given": "give",
             "found": "find", "felt": "feel", "got": "get", "had": "have", "children": "child",
             "men": "man", "women": "woman", "feet": "foot", "teeth": "tooth", "mice": "mouse",
             "people": "person", "better": "good", "best": "good", "worse": "bad", "worst": "bad",
             "i'm": "i", "you're": "you", "he's": "he", "she's": "she", "we're": "we",
             "they're": "they", "it's": "it", "let's": "let's"}


def word_forms(word: str) -> list[str]:
    """Base forms to try when the exact word has no sign: irregular forms,
    then plural / -ing / -ed / possessive endings."""
    out = []
    if word in IRREGULAR:
        out.append(IRREGULAR[word])
    w = word[:-2] if word.endswith("'s") else word
    if w != word:
        out.append(w)
    for suf, reps in (("ies", ["y"]), ("ied", ["y"]), ("ing", ["", "e"]), ("ed", ["", "e"]),
                      ("es", [""]), ("s", [""]), ("er", [""]), ("ly", [""])):
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            stem = w[: -len(suf)]
            for r in reps:
                out.append(stem + r)
            if suf in ("ing", "ed") and len(stem) >= 3 and stem[-1] == stem[-2]:
                out.append(stem[:-1])  # running -> run, stopped -> stop
    # ISL signs a noun the same in singular and plural, so try the plural too.
    out += [w + "s", w + "es"]
    return [x for i, x in enumerate(out) if x and x not in out[:i]]
# Single-word clips rejected after watching the source video (None = no
# usable clip, so the word is shown as not signed rather than signed wrong).
WORD_OVERRIDES: dict[str, str | None] = {
    "i": None,      # the only clean-looking clip is a fingerspelling-lesson letter I, not the pronoun
    "come": None,   # the one clip iSign has shows the hands clasped throughout
}
REJECT_TEXT = "Couldn't understand, please sign again"
# Log-probability lead the best sentence needs over the runner-up before it is
# said out loud. Chosen on held-out iSign clips (training/eval_sentence_list.py):
# 96% of accepted answers correct, under 1% of all clips answered wrongly.
MARGIN_THRESHOLD = 5.0
# Your own recorded takes, matched on the arm path only (elbows + wrists in
# shoulder-width units). Finger shape is ignored, and camera distance is already
# removed by that scaling. A take is accepted when it is closer to one of your
# recordings than to any INCLUDE sign, by at least this margin. Checked on
# INCLUDE's unseen signers: school, fish, book and the real "teacher" sign stay
# on the INCLUDE side, so they are not relabelled as your recording.
PERSONAL_DIR = MODELS_DIR.parent / "data" / "personal"
PERSONAL_CLIPS_DIR = MODELS_DIR.parent / "data" / "personal_clips"   # <word>/<take>.npy
PERSONAL_MARGIN = 0.05
PERSONAL_TOL_MIN = 0.30  # INCLUDE signers repeating a sign land within 0.28 (p90) of their own takes
TEACH_TAKES = 5  # takes recorded in the app before a word becomes "your sign"
# Same arm-path match as the saved Teacher takes, for every INCLUDE word.
# A correct unseen-signer match sits around 0.14. Distance <= 0.22 with a
# small lead over the next word keeps the guess on that scale.
GUESS_DIST = 0.22
GUESS_MARGIN = 0.03
GUESS_MAX_FRAMES = 90

MIN_FRAMES = 6
FRAME_MS = 1000.0 / TARGET_FPS
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")

# Live segmentation.
END_GAP_MS = 1000       # hands visibly resting (low and still) this long ends a sentence
REST_MOVE = 0.02        # wrist travel per frame (shoulder widths) below which low hands count as still
END_GAP_ABSENT_MS = 1600  # no hands seen at all: usually a tracking dropout between
                          # signs, so wait longer before calling the sentence over
MIN_SIGN_MS = 500       # shorter bursts are ignored
PRE_ROLL_MS = 300
TAIL_MS = 240
MAX_SIGN_MS = MAX_FRAMES * FRAME_MS

P_L_SHOULDER, P_R_SHOULDER, P_L_WRIST, P_R_WRIST, P_L_HIP, P_R_HIP = 11, 12, 15, 16, 23, 24


def load_sentence_list(path: Path = SENTENCE_LIST) -> list[str]:
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and line not in out:
            out.append(line)
    return out


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _smooth(seq: np.ndarray, present: np.ndarray, window: int) -> np.ndarray:
    """Moving average over present frames only (missing frames stay zero)."""
    half = window // 2
    out = np.zeros_like(seq)
    for i in np.flatnonzero(present):
        lo, hi = max(0, i - half), i + half + 1
        m = present[lo:hi]
        out[i] = seq[lo:hi][m].mean(0)
    return out


def _boundary_penalty(clip: np.ndarray) -> float:
    """0 when the clip's first and last tracked frames have both wrists down
    near the hips (a clean cut between signs); grows as either wrist starts
    or ends up near shoulder height or above (a cut mid-gesture)."""
    body = clip[:, :BODY_DIM].reshape(-1, 33, 3)
    present = np.flatnonzero(np.abs(body).sum((1, 2)) > 0)
    if len(present) < 2:
        return 1.0

    def raised(frame: np.ndarray) -> float:
        sh_y = (frame[P_L_SHOULDER, 1] + frame[P_R_SHOULDER, 1]) / 2
        hip_y = (frame[P_L_HIP, 1] + frame[P_R_HIP, 1]) / 2
        wrist_y = min(frame[P_L_WRIST, 1], frame[P_R_WRIST, 1])  # smaller = higher
        span = max(hip_y - sh_y, 1e-3)
        return float(np.clip((hip_y - wrist_y) / span - 1.0, 0.0, 1.0))

    return max(raised(body[present[0]]), raised(body[present[-1]]))


def _wrist_motion(clip: np.ndarray) -> float:
    """Mean frame-to-frame wrist displacement, in shoulder-widths.

    iSign clips run 0.07-0.25 for genuine isolated signing. A clip near zero
    is probably a near-static segment where nothing was really signed; a
    clip well above that range (seen at 0.7-1.2) is usually not signing
    footage at all — e.g. a clip boundary that landed on a crowd/stage shot
    spliced into the broadcast, not a person signing to camera.
    """
    body = clip[:, :BODY_DIM].reshape(-1, 33, 3)
    idx = np.flatnonzero(np.abs(body).sum((1, 2)) > 0)
    if len(idx) < 3:
        return 0.0
    wrists = body[idx][:, [P_L_WRIST, P_R_WRIST], :2].reshape(len(idx), -1)
    return float(np.abs(np.diff(wrists, axis=0)).sum(1).mean())


def _active_frames(clip: np.ndarray, reach: float = 0.15) -> np.ndarray:
    """Indices of frames where a wrist has moved more than `reach` shoulder
    widths from where the hands rested at the start of the clip. iSign's
    teaching signers rest with hands clasped at the belly, inside the
    signing space, so position alone cannot tell rest from signing."""
    body = clip[:, :BODY_DIM].reshape(-1, 33, 3)
    idx = np.flatnonzero(np.abs(body).sum((1, 2)) > 0)
    if len(idx) < 3:
        return idx[:0]
    wrists = body[idx][:, [P_L_WRIST, P_R_WRIST], :2]
    rest = wrists[:3].mean(0)
    dist = np.linalg.norm(wrists - rest, axis=-1).max(1)
    return idx[dist > reach]


def _trim_active(clip: np.ndarray, pad: int = 2) -> np.ndarray:
    """Cut a clip to its signing, so words strung into a sentence don't each
    spend a second resting before and after."""
    active = _active_frames(clip)
    if len(active) < MIN_FRAMES:
        return clip
    return clip[max(0, active[0] - pad): active[-1] + pad + 1]


def _lift_arms(body: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Restore arm depth that iSign's flat (z = 0) body landmarks lack.

    Each arm segment's true length is taken as the longest it appears in the
    clip (or a typical proportion of shoulder width, whichever is larger);
    whenever it looks shorter than that, the missing length is depth, placed
    toward the camera, where signing happens.
    """
    out = body.copy()
    if not present.any():
        return out
    for sh, el, wr in ((P_L_SHOULDER, 13, P_L_WRIST), (P_R_SHOULDER, 14, P_R_WRIST)):
        for a, b, prior in ((sh, el, 0.85), (el, wr, 0.80)):
            seg = np.linalg.norm(body[present][:, b, :2] - body[present][:, a, :2], axis=1)
            length = max(float(np.percentile(seg, 95)), prior)
            d2 = np.linalg.norm(body[:, b, :2] - body[:, a, :2], axis=1)
            dz = np.sqrt(np.clip(length ** 2 - d2 ** 2, 0.0, None))
            # MediaPipe z grows away from the camera; forward is negative.
            out[:, b, 2] = out[:, a, 2] - dz
    return out


def _smooth_quats(quats: list[list[float]], window: int) -> list[list[float]]:
    if len(quats) < 3:
        return quats
    arr = np.array(quats, dtype=float)
    half = window // 2
    out = np.empty_like(arr)
    for i in range(len(arr)):
        win = arr[max(0, i - half): i + half + 1].copy()
        win[(win @ arr[i]) < 0] *= -1
        m = win.mean(0)
        n = np.linalg.norm(m)
        out[i] = m / n if n > 1e-9 else arr[i]
    return [[round(float(v), 5) for v in q] for q in out]


# -- diagnostics: set SIGNBRIDGE_DUMP_DIR to record what the model saw -------
# Temporary, for diagnosing the live-vs-INCLUDE recognition gap. Unset (the
# default) writes nothing and costs one comparison per finished sentence.
DUMP_DIR = Path(os.environ["SIGNBRIDGE_DUMP_DIR"]) if os.environ.get("SIGNBRIDGE_DUMP_DIR") else None


def _stack(frames: list[dict], key: str, n: int, d: int) -> np.ndarray:
    out = np.full((len(frames), n, d), np.nan, dtype=np.float32)
    for i, f in enumerate(frames):
        if f[key] is not None:
            out[i] = f[key]
    return out


def _dump_segment(frames: list[dict], feats: np.ndarray, width: float, height: float,
                  res: dict, mode: str) -> None:
    """Record one segment's landmarks, model input and verdict for offline comparison."""
    try:
        DUMP_DIR.mkdir(parents=True, exist_ok=True)
        name = f"seg_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        np.savez_compressed(
            DUMP_DIR / f"{name}.npz",
            features=feats,
            t=np.array([f["t"] for f in frames], dtype=np.float64),
            pose=_stack(frames, "pose", 33, 3),
            left=_stack(frames, "left", 21, 3),
            right=_stack(frames, "right", 21, 3),
            signing=np.array([f["signing"] for f in frames], dtype=bool),
            size=np.array([width, height], dtype=np.float32),
        )
        (DUMP_DIR / f"{name}.json").write_text(json.dumps({
            "mode": mode, "best": res.get("best"), "text": res["text"],
            "score": float(res["margin"]), "accepted": bool(res["accepted"]),
            "top": [[s, float(p)] for s, p in res.get("top", [])],
            "frames_in": len(frames), "frames_model": int(len(feats)),
            "width": width, "height": height,
        }, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[sentence] frame dump failed: {exc}")


def _arm_path(feats: np.ndarray, cap: int = 20) -> np.ndarray | None:
    """Elbow and wrist path, still frames removed. None if there is too little motion."""
    feats = np.asarray(feats, np.float32)
    feats = feats[np.abs(feats[:, :BODY_DIM]).sum(1) > 0]
    if len(feats) < 4:
        return None
    body = feats[:, :BODY_DIM].reshape(len(feats), 33, 3)
    path = np.concatenate([body[:, i, :2] for i in (13, 14, P_L_WRIST, P_R_WRIST)], 1)
    keep = [0]
    for i in range(1, len(path)):
        if float(np.linalg.norm(path[i] - path[keep[-1]])) > 0.03:
            keep.append(i)
    path = path[keep]
    if len(path) < 4:
        return None
    if len(path) > cap:
        path = path[np.linspace(0, len(path) - 1, cap).astype(int)]
    return path


def _arm_dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Length-normalised DTW so a slower signing of the same path still matches."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    prev = np.full(m + 1, 1e6, np.float32)
    prev[0] = 0.0
    for i in range(n):
        cur = np.empty(m + 1, np.float32)
        cur[0] = 1e6
        for j in range(m):
            cur[j + 1] = cost[i, j] + min(prev[j + 1], cur[j], prev[j])
        prev = cur
    return float(prev[-1]) / (n + m)


def _hand_means(feats: np.ndarray) -> np.ndarray:
    """Average finger pose for each hand, NaN when that hand is missing."""
    feats = np.asarray(feats, np.float32)
    out = np.full((2, HAND_DIM), np.nan, np.float32)
    spans = (slice(BODY_DIM, BODY_DIM + HAND_DIM),
             slice(BODY_DIM + HAND_DIM, BODY_DIM + 2 * HAND_DIM))
    for i, sl in enumerate(spans):
        block = feats[:, sl]
        present = np.abs(block).sum(1) > 0
        if int(present.sum()) >= 3:
            out[i] = block[present].mean(0)
    return out


def _hand_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Finger-shape distance. Tries swapped hands, because a mirror mix-up is common."""
    best = 1e6
    for bb in (b, b[::-1]):
        dists = [float(np.linalg.norm(x - y))
                 for x, y in zip(a, bb)
                 if np.isfinite(x).all() and np.isfinite(y).all()]
        if dists:
            best = min(best, float(np.mean(dists)))
    return best


def _valid(pts: Any, n: int, d: int) -> np.ndarray | None:
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float32)
    return arr if arr.shape == (n, d) and np.isfinite(arr).all() else None


def parse_frame(payload: dict, now_ms: float) -> dict:
    """One socket payload -> {t, pose, left, right, signing}.

    Hands are assigned to the signer's left/right by which pose wrist they sit
    on (as training/capture_signs.py does), not by MediaPipe's handedness label.
    """
    pose = _valid(payload.get("pose"), 33, 3)
    pose_img = _valid(payload.get("poseImage"), 33, 2)
    frame: dict[str, Any] = {"t": float(payload.get("t") or now_ms), "pose": pose,
                             "left": None, "right": None, "signing": False, "wrists": None}
    if pose_img is not None:
        sw = float(np.linalg.norm(pose_img[P_L_SHOULDER] - pose_img[P_R_SHOULDER])) or 1.0
        frame["wrists"] = pose_img[[P_L_WRIST, P_R_WRIST]] / sw
    for label, pts in (payload.get("handsImage") or {}).items():
        arr = _valid(pts, 21, 3)
        if arr is None:
            continue
        if pose_img is not None:
            wrist = arr[0, :2]
            d_l = float(np.linalg.norm(wrist - pose_img[P_L_WRIST]))
            d_r = float(np.linalg.norm(wrist - pose_img[P_R_WRIST]))
            if min(d_l, d_r) > 0.15:
                continue
            side = "left" if d_l < d_r else "right"
        else:
            # MediaPipe labels assume a mirrored image; the camera frames are not.
            side = {"left": "right", "right": "left"}.get(str(label).lower())
            if side is None:
                continue
        frame[side] = arr

    hands = [frame[s] for s in ("left", "right") if frame[s] is not None]
    if hands and pose_img is not None:
        # Signing space: wrist above a line 70% of the way from shoulders to hips.
        sh = (pose_img[P_L_SHOULDER, 1] + pose_img[P_R_SHOULDER, 1]) / 2
        hip = (pose_img[P_L_HIP, 1] + pose_img[P_R_HIP, 1]) / 2
        line = sh + 0.7 * (hip - sh)
        frame["signing"] = any(float(h[0, 1]) < line for h in hands)
    else:
        frame["signing"] = bool(hands)
    return frame


class SentenceTranslator:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self.error: str | None = None
        self.device_name: str | None = None
        self._generated: OrderedDict[str, dict] = OrderedDict()
        self._real_cache: dict[str, dict | None] = {}
        self._word_cache: dict[str, tuple[np.ndarray, str] | None] = {}
        self._chunk_cache: dict[str, dict] = {}
        self._splits: dict[str, Any] = {}
        self._streams: dict[str, dict] = {}
        self._captured: dict[str, dict] | None = None
        self.personal: list[tuple[str, np.ndarray]] = []
        self.include_arms: list[tuple[str, np.ndarray, np.ndarray]] = []
        self.personal_tol: dict[str, float] = {}
        self._teaching: dict[str, dict] = {}

    # -- loading ----------------------------------------------------------

    @property
    def available(self) -> bool:
        return SIGN2TEXT_CKPT.is_file() and SENTENCE_LIST.is_file()

    @property
    def ready(self) -> bool:
        return self._loaded

    def describe(self) -> dict[str, Any]:
        return {"available": self.available, "loaded": self._loaded,
                "device": self.device_name, "error": self.error,
                "margin_threshold": MARGIN_THRESHOLD}

    def model_status(self) -> dict[str, Any]:
        """/api/status 'model' block, in the shape the frontend already reads."""
        sentences = load_sentence_list() if SENTENCE_LIST.is_file() else []
        ok = self.available and self.error is None
        return {
            "trained": ok,
            "mode": "REAL_ML" if ok else "DEMO",
            "reason": None if ok else (self.error or "sentence model checkpoints not found in models/"),
            "weights_path": str(SIGN2TEXT_CKPT) if SIGN2TEXT_CKPT.is_file() else None,
            "labels": sentences,
            "num_classes": len(sentences),
            "metrics": None,
        }

    def load(self) -> bool:
        with self._lock:
            if self._loaded:
                return True
            if not self.available:
                self.error = "sentence model checkpoints not found in models/"
                return False
            try:
                self._load_models()
                self._loaded, self.error = True, None
                print(f"[sentence] models loaded on {self.device_name}; "
                      f"{len(self.sentences)} sentences")
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"[sentence] failed to load: {self.error}")
            return self._loaded

    def _load_models(self) -> None:
        import torch
        from model_seq2seq import Seq2SeqConfig, SignTranslationModel
        from retarget import Retargeter
        from vocab import load_vocab
        from vrm_rig import HUMANOID_PARENT, VrmRig

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = (torch.cuda.get_device_name(0)
                            if self.device.type == "cuda" else "cpu")

        ck = torch.load(SIGN2TEXT_CKPT, map_location=self.device, weights_only=False)
        self.s2t_cfg = Seq2SeqConfig(**ck["config"])
        self.vocab = load_vocab(MODELS_DIR, self.s2t_cfg.tokenizer, self.s2t_cfg.vocab_file)
        self.s2t = SignTranslationModel(self.s2t_cfg).to(self.device)
        self.s2t.load_state_dict(ck["model"])
        self.s2t.eval()

        self.open = None
        if OPEN_CKPT.is_file():
            ck = torch.load(OPEN_CKPT, map_location=self.device, weights_only=False)
            self.open_cfg = Seq2SeqConfig(**ck["config"])
            if self.open_cfg.vocab_size == len(self.vocab):
                self.open = SignTranslationModel(self.open_cfg).to(self.device)
                self.open.load_state_dict(ck["model"])
                self.open.eval()
                print(f"[sentence] open reader: {OPEN_CKPT.name} (epoch {ck.get('epoch')})")

        self.retargeter = Retargeter(VrmRig(VRM_PATH))
        self.parents = HUMANOID_PARENT
        self._load_sentences()
        self._load_include()
        self._load_spotted()
        self._load_personal()

        # Continuous word stream (training/train_stream_ctc.py). When present it
        # replaces the wait-for-a-pause sentence reader for live recognition.
        self.stream = None
        try:
            import stream as stream_mod
            if stream_mod.CKPT.is_file():
                self.stream = stream_mod.StreamRecognizer(self.device, self.features)
                print(f"[sentence] live stream recogniser: {self.stream.info['checkpoint']} "
                      f"(step {self.stream.info['step']}, {self.stream.info['vocab']} words)")
        except Exception as exc:  # noqa: BLE001
            print(f"[sentence] stream recogniser unavailable: {type(exc).__name__}: {exc}")
            self.stream = None

    def _load_personal(self) -> None:
        """Recorded arm paths in data/personal/<word>.npz, plus INCLUDE templates for guesses."""
        self.personal = []
        if PERSONAL_DIR.is_dir():
            for f in sorted(PERSONAL_DIR.glob("*.npz")):
                z = np.load(f)
                label = str(z["word"][0]) if "word" in z.files else f.stem
                for key in z.files:
                    if key.startswith("path"):
                        self.personal.append((label, np.asarray(z[key], np.float32)))
        self._refresh_personal_tol()
        self._load_include_arms()
        names = ", ".join(sorted(set(w for w, _ in self.personal))) or "none"
        print(f"[sentence] personal signs: {len(self.personal)} takes ({names}), "
              f"{len(self.include_arms)} INCLUDE templates for a slight-match guess")

    def _refresh_personal_tol(self) -> None:
        """How far a live path may sit from a taught word and still count as it:
        a little wider than the widest gap between that word's own takes."""
        by_word: dict[str, list[np.ndarray]] = {}
        for word, path in self.personal:
            by_word.setdefault(word, []).append(path)
        self.personal_tol = {}
        for word, paths in by_word.items():
            gaps = [_arm_dtw(a, b) for i, a in enumerate(paths) for b in paths[i + 1:]]
            self.personal_tol[word] = max(PERSONAL_TOL_MIN, 1.25 * max(gaps)) if gaps else PERSONAL_TOL_MIN

    def _load_include_arms(self) -> None:
        """Two INCLUDE examples per word: arm path and average finger pose."""
        from stitch_data import WordBank

        self.include_arms = []
        bank = WordBank(INCLUDE_DIR, ISIGN_DIR)
        self.bank = bank  # kept for /api/reference: real recorded clips to copy from
        for word, src in bank.source.items():
            if src != "include":
                continue
            for clip in bank.clips["train"].get(word, [])[:4]:
                path = _arm_path(clip)
                if path is not None:
                    self.include_arms.append((word, path, _hand_means(clip)))

    def _personal_match(self, feats: np.ndarray) -> tuple[str, float, float] | None:
        query = _arm_path(feats)
        if query is None or not self.personal:
            return None
        label, best = None, 1e9
        for word, proto in self.personal:
            dist = _arm_dtw(query, proto)
            if dist < best:
                label, best = word, dist
        if label is None or best > self.personal_tol.get(label, PERSONAL_TOL_MIN):
            return None  # not close enough to any take of the nearest taught word
        other = 1e9
        for word, proto in self.personal:  # the user's other taught words compete too
            if word != label:
                other = min(other, _arm_dtw(query, proto))
        for _word, proto, _hands in self.include_arms:
            other = min(other, _arm_dtw(query, proto))
        return (label, best, other)

    # -- reference clips: how the dataset signs a word ---------------------

    def reference(self, word: str, index: int = 0) -> dict | None:
        """One recorded INCLUDE/iSign clip of *word* as a drawable skeleton.

        Body points are in shoulder-width units centred between the shoulders
        (y down, as the camera sees the signer); hand points are relative to
        the wrist with the wrist-to-middle-knuckle distance as the unit. This
        is the recording the model was trained on, not a generated motion."""
        from vocab import normalise_text

        bank = getattr(self, "bank", None)
        if bank is None:
            return None
        key = normalise_text(word)
        clips = bank.clips["train"].get(key) or []
        if not clips:
            return None
        # Prefer clips where the tracker kept the hands: the point is to copy them.
        def hands_seen(c: np.ndarray) -> float:
            return float((np.abs(c[:, BODY_DIM:]).sum(1) > 0).mean())
        order = sorted(range(len(clips)), key=lambda i: -hands_seen(clips[i]))
        i = order[index % len(order)]
        c = np.asarray(clips[i], np.float64)  # float64 so rounding gives short JSON numbers
        body = c[:, :BODY_DIM].reshape(len(c), 33, 3)[:, :, :2]
        frames = []
        for k in range(len(c)):
            f: dict[str, Any] = {"body": np.round(body[k], 3).tolist() if np.abs(body[k]).sum() > 0 else None}
            for side, start in (("left", BODY_DIM), ("right", BODY_DIM + HAND_DIM)):
                h = c[k, start: start + HAND_DIM]
                f[side] = np.round(h.reshape(21, 3)[:, :2], 3).tolist() if np.abs(h).sum() > 0 else None
            frames.append(f)
        return {
            "word": key, "fps": TARGET_FPS, "frames": frames,
            "clip": index % len(order) + 1, "clips": len(clips),
            "source": "INCLUDE dataset recording" if bank.source.get(key) == "include" else "iSign dataset recording",
        }

    # -- teaching your own signs from the app ------------------------------

    def personal_words(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for word, _ in self.personal:
            counts[word] = counts.get(word, 0) + 1
        return dict(sorted(counts.items()))

    def start_teach(self, client: str, word: str) -> tuple[bool, str]:
        word = re.sub(r"\s+", " ", word.strip())
        if not word or len(word) > 40:
            return False, "Type a word of up to 40 letters first."
        label = word[:1].upper() + word[1:]
        print(f"[teach] start {label!r}", flush=True)
        self._streams.pop(client, None)
        self._teaching[client] = {"word": label, "paths": [], "needed": TEACH_TAKES}
        return True, f"Sign \u201c{label}\u201d once, then rest your hands for a second."

    def cancel_teach(self, client: str) -> None:
        self._teaching.pop(client, None)

    def _teach_take(self, client: str, frames: list[dict], width: float, height: float) -> dict:
        teach = self._teaching[client]
        word, needed = teach["word"], teach["needed"]
        feats = self.features(frames, width, height)
        path = _arm_path(feats)
        if path is not None:
            # Also keep the full landmark clip: training/train_stream_ctc.py --personal
            # fine-tunes the live recogniser on these takes.
            try:
                d = PERSONAL_CLIPS_DIR / (re.sub(r"[^a-z0-9]+", "_", word.lower()).strip("_") or "sign")
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}.npy",
                        feats.astype(np.float32))
            except OSError as exc:
                print(f"[sentence] could not save take: {exc}")
        base = {"type": "teach", "word": word, "needed": needed, "active": True, "done": False}
        n_next = len(teach["paths"]) + 1
        outcome = "too little arm movement" if path is None else f"take {n_next} saved"
        print(f"[teach] {word!r}: segment {len(feats)} frames -> {outcome}", flush=True)
        if path is None:
            return {**base, "count": len(teach["paths"]),
                    "message": "Too little arm movement to record. Sign it again."}
        teach["paths"].append(path)
        n = len(teach["paths"])
        if n < needed:
            return {**base, "count": n, "message": f"Take {n} of {needed} saved. Sign it again."}
        self._save_personal(word, teach["paths"])
        self._teaching.pop(client, None)
        print(f"[sentence] taught {word!r}: {needed} takes saved to {PERSONAL_DIR}")
        return {**base, "count": n, "active": False, "done": True,
                "message": f"\u201c{word}\u201d saved as your sign. It is read as your sign from now on."}

    def _save_personal(self, word: str, paths: list[np.ndarray]) -> None:
        PERSONAL_DIR.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^a-z0-9]+", "_", word.lower()).strip("_") or "sign"
        dest = PERSONAL_DIR / f"{stem}.npz"
        data: dict[str, np.ndarray] = {}
        if dest.is_file():
            old = np.load(dest)
            data = {k: old[k] for k in old.files if k.startswith("path")}
        for p in paths:
            data[f"path{len(data)}"] = np.asarray(p, np.float32)
        np.savez_compressed(dest, word=np.array([word]), **data)
        with self._lock:
            self.personal.extend((word, np.asarray(p, np.float32)) for p in paths)
            self._refresh_personal_tol()

    def _include_guess(self, feats: np.ndarray) -> tuple[str, float, float] | None:
        """Nearest INCLUDE word by the same arm path used for Teacher."""
        arm = _arm_path(feats)
        if arm is None or not self.include_arms or len(feats) > GUESS_MAX_FRAMES:
            return None
        best: dict[str, float] = {}
        for word, path, _hands in self.include_arms:
            dist = _arm_dtw(arm, path)
            if word not in best or dist < best[word]:
                best[word] = dist
        scored = sorted((dist, word) for word, dist in best.items())
        best_d, best_w = scored[0]
        second = next(dist for dist, word in scored if word != best_w)
        return best_w, best_d, second - best_d

    def _load_spotted(self) -> None:
        self.spotted: dict[str, dict] = {}
        index = SPOTTED_DIR / "index.jsonl"
        if not index.is_file():
            return
        for line in index.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line) if line.strip() else {}
            w = rec.get("word")
            if rec.get("ok") and w and w not in SPOT_REJECT and (SPOTTED_DIR / f"{w}.npy").is_file():
                self.spotted[w] = rec

    def _load_include(self) -> None:
        """INCLUDE word clips (isolated ISL signs by Deaf signers), by word."""
        from stitch_data import include_words

        self.include: dict[str, list[tuple[np.ndarray, str]]] = {}
        meta_path = INCLUDE_DIR / "include_meta.npz"
        if not meta_path.is_file():
            return
        meta = np.load(meta_path)
        feats = np.load(INCLUDE_DIR / "include_feats.npy", mmap_mode="r")
        off = meta["offsets"]
        for i, (uid, label) in enumerate(zip(meta["uid"], meta["text"])):
            label, parts = str(label), str(uid).split("__")
            if label == "extra" and len(parts) >= 3:  # "<n. word>/Extra/<file>"
                label = re.sub(r"^\s*\d+\s*[.)]?\s*", "", parts[-3]).strip().lower()
            clip = np.asarray(feats[off[i]: off[i + 1]], np.float32)
            for w in include_words(label):
                self.include.setdefault(w, []).append((clip, str(uid)))

    def _load_sentences(self) -> None:
        """Tokenise the sentence list and find each sentence's real iSign clips."""
        from vocab import normalise_text

        torch = self.torch
        self.sentences = load_sentence_list()
        self.keys = [normalise_text(s) for s in self.sentences]
        ids = [self.vocab.encode(s) for s in self.sentences]
        L = max(len(x) for x in ids)
        tgt = torch.full((len(ids), L), self.vocab.pad_idx, dtype=torch.long)
        for k, x in enumerate(ids):
            tgt[k, : len(x)] = torch.tensor(x)
        self.cand_in = tgt[:, :-1].to(self.device)
        self.cand_out = tgt[:, 1:].to(self.device)
        self.cand_pad = self.cand_in == self.vocab.pad_idx
        self.cand_in = self.cand_in.masked_fill(self.cand_pad, self.vocab.eos_idx)

        # Real clips per sentence, training split first (it is what the text->sign
        # side plays, never what sign->text is scored on).
        # Clips whose whole text is a single word double as the word vocabulary
        # for signing any sentence word by word (letters and digits included).
        self.clips: dict[str, list[tuple[str, int]]] = {k: [] for k in self.keys}
        self.word_clips: dict[str, list[tuple[str, int]]] = {}
        wanted = set(self.keys)
        for split in ("train", "val", "test"):
            meta = ISIGN_DIR / f"{split}_meta.npz"
            if not meta.is_file():
                continue
            for i, t in enumerate(np.load(meta)["text"]):
                k = normalise_text(str(t))
                if k in wanted:
                    self.clips[k].append((split, i))
                if k and " " not in k:
                    self.word_clips.setdefault(k, []).append((split, i))

    # -- closed-set scoring -----------------------------------------------

    def score(self, feats: np.ndarray) -> np.ndarray:
        """log P(sentence | clip) under the seq2seq model, for every listed sentence."""
        from model_seq2seq import _causal_mask

        torch = self.torch
        with torch.no_grad():
            src = torch.from_numpy(np.ascontiguousarray(feats[None], dtype=np.float32)).to(self.device)
            memory = self.s2t.encode(src).expand(len(self.sentences), -1, -1)
            logits = self.s2t.decode(memory, self.cand_in,
                                     tgt_mask=_causal_mask(self.cand_in.size(1), self.device),
                                     tgt_key_padding_mask=self.cand_pad)
            lp = torch.log_softmax(logits.float(), -1).gather(-1, self.cand_out.unsqueeze(-1)).squeeze(-1)
            lp = lp.masked_fill(self.cand_pad, 0.0).sum(-1)
        return lp.cpu().numpy()

    def open_read(self, feats: np.ndarray) -> tuple[str, float]:
        """Free reading of a clip: (text, mean per-token log-probability)."""
        torch = self.torch
        with self._lock, torch.no_grad():
            src = torch.from_numpy(np.ascontiguousarray(feats[None], dtype=np.float32)).to(self.device)
            out, conf = self.open.beam_decode(src, self.vocab.bos_idx, self.vocab.eos_idx, beam=5,
                                              max_len=self.open_cfg.max_tgt_len, return_scores=True)
        return self.vocab.decode(out[0]).strip(), float(conf[0])

    def classify(self, feats: np.ndarray, threshold: float = MARGIN_THRESHOLD) -> dict[str, Any]:
        with self._lock:
            scores = self.score(feats)
        order = np.argsort(-scores)
        best, second = int(order[0]), int(order[1])
        margin = float(scores[best] - scores[second])
        post = np.exp(scores - scores.max())
        post /= post.sum()
        return {
            "accepted": margin >= threshold,
            "text": self.sentences[best] if margin >= threshold else REJECT_TEXT,
            "best": self.sentences[best],
            "margin": margin,
            "top": [(self.sentences[i], float(post[i])) for i in order[:5]],
        }

    # -- sign -> text: live stream -----------------------------------------

    def features(self, frames: list[dict], width: float, height: float) -> np.ndarray:
        """Parsed frames -> (T, 225) at TARGET_FPS, matching preprocessing."""
        if not frames:
            return np.zeros((0, FEATURE_DIM), dtype=np.float32)
        times = np.array([f["t"] for f in frames])
        grid = np.arange(times[0], times[-1] + 1e-6, FRAME_MS)[:MAX_FRAMES]
        picks = np.clip(np.searchsorted(times, grid), 0, len(frames) - 1)
        # Hand landmarks arrive normalised to the image; preprocessing used pixels.
        scale = np.array([width, height, width], dtype=np.float32)

        out = np.zeros((len(picks), FEATURE_DIM), dtype=np.float32)
        for k, i in enumerate(picks):
            f = frames[i]
            if f["pose"] is not None:
                v = norm_body(f["pose"])
                if v is not None:
                    v = v.reshape(33, 3)
                    v[:, 2] = 0.0  # iSign's body landmarks carry no depth
                    out[k, :BODY_DIM] = v.reshape(-1)
            for side, start in (("left", BODY_DIM), ("right", BODY_DIM + HAND_DIM)):
                if f[side] is not None:
                    v = norm_hand(f[side] * scale)
                    if v is not None:
                        out[k, start: start + HAND_DIM] = v
        return out

    def reset(self, client: str) -> None:
        self._streams.pop(client, None)
        self._teaching.pop(client, None)
        if getattr(self, "stream", None) is not None:
            self.stream.reset(client)

    def push(self, client: str, payload: dict, now_ms: float) -> dict | None:
        """Feed one landmark frame; returns a prediction event when a sentence ends."""
        if not self._loaded:
            return None
        st = self._streams.setdefault(client, {
            "pre": deque(), "frames": [], "active": False, "last": 0.0,
            "size": (1.0, 1.0)})
        f = parse_frame(payload, now_ms)
        st["size"] = (float(payload.get("width") or 1), float(payload.get("height") or 1))
        # Continuous streaming only while the user has taught no signs of their own;
        # with taught signs, each sign is cut at a pause and matched to their takes first.
        if (getattr(self, "stream", None) is not None and client not in self._teaching
                and not self.personal):
            with self._lock:
                events = self.stream.push(client, f, st["size"])
            return events or None
        t = f["t"]
        hands_seen = f["left"] is not None or f["right"] is not None
        # Some signs are made low (e.g. "ground"); low hands that are still
        # moving are signing, not resting.
        prev = st.get("wrists")
        if (not f["signing"] and hands_seen and f["wrists"] is not None and prev is not None
                and float(np.abs(f["wrists"] - prev).max()) > REST_MOVE):
            f["signing"] = True
        st["wrists"] = f["wrists"]

        if not st["active"]:
            st["pre"].append(f)
            while st["pre"] and t - st["pre"][0]["t"] > PRE_ROLL_MS:
                st["pre"].popleft()
            if f["signing"]:
                st["active"], st["last"] = True, t
                st["frames"] = list(st["pre"])
                st["pre"].clear()
            return None

        st["frames"].append(f)
        if f["signing"]:
            st["last"] = t
        ended = t - st["last"] > (END_GAP_MS if hands_seen else END_GAP_ABSENT_MS)
        too_long = t - st["frames"][0]["t"] > MAX_SIGN_MS
        if not (ended or too_long):
            return None

        frames = [x for x in st["frames"] if x["t"] <= st["last"] + TAIL_MS]
        st["active"], st["frames"] = False, []
        if frames[-1]["t"] - frames[0]["t"] < MIN_SIGN_MS:
            return None
        if client in self._teaching:
            return self._teach_take(client, frames, *st["size"])
        return self._event(frames, *st["size"])

    def _event(self, frames: list[dict], width: float, height: float) -> dict:
        feats = self.features(frames, width, height)
        body = int((np.abs(feats[:, :BODY_DIM]).sum(1) > 0).sum())
        hands = int((np.abs(feats[:, BODY_DIM:]).sum(1) > 0).sum())
        if len(feats) < MIN_FRAMES or body < MIN_FRAMES or hands == 0:
            res = {"accepted": False, "text": REJECT_TEXT, "margin": 0.0, "top": []}
            conf, thr, mode = 0.0, _sigmoid(MARGIN_THRESHOLD), "too little signing"
        else:
            res, conf, thr, mode = None, 0.0, _sigmoid(MARGIN_THRESHOLD), "list"
            hit = self._personal_match(feats)
            if hit is not None and hit[2] - hit[1] >= PERSONAL_MARGIN:
                word, dist, other = hit
                margin = other - dist
                conf = min(0.95, 0.55 + margin)
                thr = 0.60
                res = {"accepted": True, "text": word, "best": word, "margin": margin, "top": []}
                mode = "yours"
            if res is None and getattr(self, "stream", None) is not None:
                # Not one of the user's taught signs: ask the word model, and if it is
                # unsure say so with its top guesses rather than staying silent.
                top = self.stream.top_words(feats)
                best, p = top[0] if top else ("", 0.0)
                guesses = " / ".join(f"{w} {q:.0%}" for w, q in top[:3])
                ok = bool(best) and p >= self.stream.min_prob
                text = best[:1].upper() + best[1:] if ok else f"Not sure: {guesses}"
                res = {"accepted": ok, "text": text, "best": best, "margin": p, "top": top}
                conf, thr, mode = p, self.stream.min_prob, ("stream" if ok else "unsure")
            if res is None and self.open is not None:
                hyp, score = self.open_read(feats)
                from vocab import normalise_text
                key = normalise_text(hyp) if hyp else ""
                one_word = bool(key) and " " not in key and key in self.include
                if hyp and score >= OPEN_CONF_THRESHOLD:
                    text = (key[:1].upper() + key[1:]) if one_word else (hyp[:1].upper() + hyp[1:])
                    conf, thr, mode = math.exp(score), math.exp(OPEN_CONF_THRESHOLD), "free"
                    res = {"accepted": True, "text": text, "best": key or hyp,
                           "margin": score, "top": []}
                elif one_word and score >= WORD_CONF_THRESHOLD:
                    text = key[:1].upper() + key[1:]
                    conf = min(0.92, math.exp(score - WORD_CONF_THRESHOLD) * 0.75)
                    thr, mode = 0.70, "word"
                    res = {"accepted": True, "text": text, "best": key, "margin": score, "top": []}
                elif hyp and score >= UNSURE_CONF_THRESHOLD:
                    text = (key[:1].upper() + key[1:]) if one_word else (hyp[:1].upper() + hyp[1:])
                    conf, thr, mode = math.exp(score), math.exp(OPEN_CONF_THRESHOLD), "unsure"
                    res = {"accepted": True, "text": text, "best": key or hyp,
                           "margin": score, "top": []}
            if res is None:
                guess = self._include_guess(feats)
                if guess is not None and guess[1] <= GUESS_DIST and guess[2] >= GUESS_MARGIN:
                    word, dist, lead = guess
                    text = word[:1].upper() + word[1:]
                    conf = min(0.90, 0.62 + lead)
                    thr = 0.60
                    res = {"accepted": True, "text": text, "best": word,
                           "margin": lead, "top": []}
                    mode = "guess"
            if res is None:
                res = self.classify(feats)
                # confidence = sigmoid(margin) = P(best | best or runner-up), so the
                # frontend's confidence-vs-threshold bar is exactly the margin test.
                conf, thr, mode = _sigmoid(res["margin"]), _sigmoid(MARGIN_THRESHOLD), "list"
        print(f"[sentence] {len(feats)} frames (body {body}, hands {hands}) -> [{mode}] "
              f"{res.get('best')!r} score {res['margin']:.3f} "
              f"{'ACCEPTED' if res['accepted'] else 'rejected'}")
        if DUMP_DIR is not None:
            _dump_segment(frames, feats, width, height, res, mode)
        return {
            "label": res["text"],
            "mode": mode,
            "confidence": conf,
            "stable": res["accepted"],
            "threshold": thr,
            "probabilities": dict(res["top"]),
            "emit": res["accepted"],
            "sign": None,
            "text": res["text"] if res["accepted"] else None,
        }

    # -- text -> sign -----------------------------------------------------

    def text_to_tokens(self, text: str) -> list[dict[str, Any]]:
        """Text -> tokens in /api/text-to-signs format.

        The longest known piece wins at every position: a captured sign or a
        reviewed sentence first, then single words. Words ISL grammar leaves
        out are skipped; a word with no clean clip is returned as not signed
        (the UI strikes it through with the reason) rather than approximated.
        """
        from vocab import normalise_text

        if not self.load():
            return [{"text": text, "sign": None, "playable": False, "file": None,
                     "durationMs": 0, "reason": f"Sentence model unavailable: {self.error}"}]
        words = normalise_text(text).split()
        items: list[tuple] = []
        i = 0
        while i < len(words):
            for span in range(len(words) - i, 1, -1):
                item = self._resolve(" ".join(words[i: i + span]), single=False)
                if item is not None:
                    items.append(item)
                    i += span
                    break
            else:
                word = words[i]
                i += 1
                if word in ISL_UNSIGNED:
                    continue
                item = None
                for form in (["no"] if word in NEGATIONS else [word] + word_forms(word)):
                    item = self._resolve(form, single=True)
                    if item is not None:
                        break
                if item is None:
                    item = ("token", {"text": word, "sign": None, "playable": False, "file": None,
                                      "durationMs": 0,
                                      "reason": "No clean ISL clip of this word, so it is not signed."})
                elif item[0] == "clip":
                    item = ("clip", word, *item[2:])
                else:
                    item = ("token", {**item[1], "text": word})
                items.append(item)
        # Recorded clips stay recorded. A run of words with no clip is one
        # continuous sequence from the text-to-motion transformer.
        tokens: list[dict[str, Any]] = []
        run: list[tuple] = []
        gap: list[str] = []

        def flush_run() -> None:
            nonlocal run
            if run:
                tokens.append(self._stitched_token(run))
                run = []

        def flush_gap() -> None:
            nonlocal gap
            if not gap:
                return
            generated = self._generated_sentence_token(" ".join(gap))
            if generated is not None:
                tokens.append(generated)
            else:
                for w in gap:
                    tokens.append({"text": w, "sign": None, "playable": False, "file": None,
                                   "durationMs": 0,
                                   "reason": "No recording of this word, and the transformer did not produce motion."})
            gap = []

        for item in items + [("end",)]:
            if item[0] == "clip":
                flush_gap()
                run.append(item)
            elif item[0] == "token" and not item[1].get("playable"):
                flush_run()
                gap.append(str(item[1]["text"]))
            else:
                flush_gap()
                flush_run()
                if item[0] == "token":
                    tokens.append(item[1])
        return tokens

    def _resolve(self, phrase: str, single: bool) -> tuple | None:
        """("token", token) for a whole captured sign / reviewed sentence, or
        ("clip", phrase, frames, source) for a word signed from a clip."""
        captured = self._captured_token(phrase)
        if captured is not None:
            return ("token", {"text": phrase, "reason": None, **captured})
        # INCLUDE's isolated takes by Deaf signers beat a clip cut from iSign.
        if phrase in self.include:
            return ("clip", phrase, *self._include_clip(phrase))
        if phrase in self.keys and self.clips.get(phrase):
            d = self._real_clip_definition(phrase)
            if d is not None:
                return ("token", self._token(phrase, d))
        if single and phrase in self.word_clips:
            got = self._isign_word_clip(phrase)
            if got is not None:
                return ("clip", phrase, *got)
        if single and phrase in self.spotted:
            rec = self.spotted[phrase]
            clip = np.load(SPOTTED_DIR / f"{phrase}.npy").astype(np.float32)
            sure = float(rec.get("score", -1)) >= SPOT_SURE or phrase in SPOT_ACCEPT
            note = "a cut the spotter was confident about" if sure else (
                f"a cut the spotter was not sure about (score {float(rec.get('score', 0)):.2f})")
            return ("clip", phrase, clip,
                    f"iSign sentence slice, {note}, e.g. {rec['uid']}")
        return None

    def _include_clip(self, word: str) -> tuple[np.ndarray, str]:
        """The best-tracked INCLUDE take of a word, trimmed to the signing.
        Takes of unusual length (a slip or a repeat) are passed over."""
        from stitch_data import trim_active

        key = "include:" + word
        if key not in self._word_cache:
            takes = self.include[word]
            lens = np.array([len(c) for c, _ in takes])
            lo, hi = np.percentile(lens, 20), np.percentile(lens, 80)
            best, best_s = takes[0], -1.0
            for c, uid in takes:
                if not lo <= len(c) <= hi:
                    continue
                s = ((np.abs(c[:, :BODY_DIM]).sum(1) > 0).mean()
                     * (np.abs(c[:, BODY_DIM:]).sum(1) > 0).mean())
                if s > best_s:
                    best, best_s = (c, uid), s
            self._word_cache[key] = (trim_active(best[0]), "INCLUDE " + best[1].replace("__", "/"))
        return self._word_cache[key]

    def _stitched_token(self, run: list[tuple]) -> dict[str, Any]:
        """Words signed from clips, joined with short interpolated transitions
        (as in dictionary sign stitching) into one continuous sequence."""
        from stitch_data import transition

        text = " ".join(item[1] for item in run)
        d = self._chunk_cache.get(text)
        if d is None:
            parts: list[np.ndarray] = []
            for item in run:
                if parts:
                    parts.append(transition(parts[-1][-1], item[2][0], 3))
                parts.append(item[2])
            source = ("Signed from real ISL word clips: "
                      + ", ".join(f"{item[1]} ({item[3]})" for item in run) + ".")
            d = self._to_definition(np.concatenate(parts), text, source,
                                    "ISL word clips stitched → VRM humanoid retarget")
            self._chunk_cache[text] = d
        return self._token(text, d)

    def _token(self, text: str, d: dict) -> dict[str, Any]:
        self._generated[d["id"]] = d
        self._generated.move_to_end(d["id"])
        while len(self._generated) > 256:
            self._generated.popitem(last=False)
        return {"text": text, "sign": d["gloss"], "playable": True, "reason": None,
                "file": f"/api/sentence/generated/{d['id']}.json",
                "durationMs": d["durationMs"]}

    def generated(self, sign_id: str) -> dict | None:
        return self._generated.get(sign_id)

    def _load_t2m(self) -> bool:
        if getattr(self, "t2m", None) is not None:
            return True
        if getattr(self, "_t2m_failed", False) or not T2M_CKPT.is_file():
            self._t2m_failed = True
            return False
        from train_text2motion import T2MConfig, Text2Motion, load_vq

        ck = self.torch.load(T2M_CKPT, map_location=self.device, weights_only=False)
        self.t2m = Text2Motion(T2MConfig(**ck["config"])).to(self.device)
        self.t2m.load_state_dict(ck["model"])
        self.t2m.eval()
        vq, mean, std = load_vq(self.t2m.cfg.vq_file, self.device)
        self.t2m_vq = vq
        self.t2m_mean = np.asarray(mean, np.float32)
        self.t2m_std = np.asarray(std, np.float32)
        print(f"[sentence] text-to-motion transformer loaded: {T2M_CKPT.name}")
        return True

    def _generated_sentence_token(self, text: str) -> dict[str, Any] | None:
        """Motion for words with no recording. Labelled generated."""
        if not self._load_t2m():
            return None
        ids = self.vocab.encode(text, add_bos=False, add_eos=False)[: self.t2m.cfg.max_text]
        if not ids:
            return None
        torch = self.torch
        with self._lock, torch.no_grad():
            t = torch.tensor([ids], device=self.device)
            codes = self.t2m.generate(t, t == 0, greedy=False)[0]
            if not codes:
                return None
            out = self.t2m_vq.decode(torch.tensor([codes], device=self.device))[0].float().cpu().numpy()
        frames = (out * self.t2m_std + self.t2m_mean).astype(np.float32)[:MAX_FRAMES]
        if len(frames) < 4:
            return None
        source = ("Generated by the text-to-motion transformer for words with no recording. "
                  "This is not a verified ISL sign.")
        d = self._to_definition(frames, text, source,
                                "text2motion.pt codes → motion_vq.pt decode → VRM retarget")
        d["verified"] = False
        token = self._token(text, d)
        token["generated"] = True
        print(f"[sentence] generated {text!r}: {len(frames)} frames")
        return token

    def _captured_registry(self) -> dict[str, dict]:
        """Normalised gloss -> registry entry, for signs captured from real
        ISLRTC reference video (training/capture_signs.py). These are the only
        signs in the app with a human-verified source, so they always win over
        an iSign clip for the same word."""
        from vocab import normalise_text

        if self._captured is None:
            reg = {}
            if SIGN_REGISTRY.is_file():
                data = json.loads(SIGN_REGISTRY.read_text())
                for sign_id in data.get("canonical_signs", []):
                    entry = data["signs"].get(sign_id, {})
                    if entry.get("verified"):
                        reg[normalise_text(entry["gloss"])] = entry
            self._captured = reg
        return self._captured

    def _captured_token(self, key: str) -> dict[str, Any] | None:
        entry = self._captured_registry().get(key)
        if entry is None:
            return None
        return {"sign": entry["gloss"], "playable": True,
                "file": entry["file"], "durationMs": entry["durationMs"]}

    def _split(self, split: str):
        from seqdata import SplitData

        if split not in self._splits:
            self._splits[split] = SplitData(ISIGN_DIR, split)
        return self._splits[split]

    def _pick_clip(self, candidates: list[tuple[str, int]], strict: bool = False):
        """Best-tracked candidate clip, as (split, index, clip), or None.

        iSign's clips are cut automatically from continuous signing, and the
        boundary is often wrong. A clip that starts and ends with the hands
        down is far more likely to be a clean cut than one that starts or ends
        with the hands already raised, and a clip with wildly erratic motion
        is usually not a person signing to camera at all.
        """
        best, best_score = None, -1e9
        for split, i in candidates[:40]:
            clip = self._split(split).clip(i)
            if len(clip) < MIN_FRAMES or _wrist_motion(clip) > 0.5:
                continue
            if strict and (_wrist_motion(clip) < 0.06 or len(_active_frames(clip)) < MIN_FRAMES):
                continue  # hands never really leave the rest position
            if strict and len(clip) > 62:
                continue  # over ~5 s is several signs, not one word (e.g. the "Names" clip)
            body = (np.abs(clip[:, :BODY_DIM]).sum(1) > 0).mean()
            hands = (np.abs(clip[:, BODY_DIM:]).sum(1) > 0).mean()
            s = body * hands + (0.05 if split == "train" else 0.0)
            s -= 0.5 * _boundary_penalty(clip)
            if s > best_score:
                best, best_score = (split, i, clip), s
        return best

    def _source(self, split: str, i: int) -> str:
        data = self._split(split)
        return f"Real iSign clip {data.uid[i]} (“{data.text[i]}”), retargeted onto the avatar."

    def _real_clip_definition(self, key: str) -> dict | None:
        """A reviewed sentence from sentences.txt, played from its real clip."""
        if key in self._real_cache:
            return self._real_cache[key]
        forced = CLIP_OVERRIDES.get(key, "unset")
        candidates = self.clips[key]
        if forced is None:
            candidates = []  # watched: no candidate is a clean isolated sign
        elif forced != "unset":
            candidates = [(sp, i) for sp, i in candidates
                          if self._split(sp).uid[i] == forced] or candidates
        best = self._pick_clip(candidates)
        d = None
        if best is not None:
            split, i, clip = best
            d = self._to_definition(clip, self.sentences[self.keys.index(key)],
                                    self._source(split, i), "iSign pose → VRM humanoid retarget")
            d = d if d["verified"] else None
        self._real_cache[key] = d
        return d

    def _isign_word_clip(self, word: str) -> tuple[np.ndarray, str] | None:
        """One word from iSign's isolated clip of it, trimmed to the signing."""
        if word in self._word_cache:
            return self._word_cache[word]
        candidates = self.word_clips.get(word, [])
        forced = WORD_OVERRIDES.get(word, "unset")
        if forced is None:
            candidates = []
        elif forced != "unset":
            candidates = [(sp, i) for sp, i in candidates
                          if self._split(sp).uid[i] == forced] or candidates
        # Stricter than reviewed sentences: word clips were not watched one by one.
        # If every candidate is only a little over 5 s, the strict pass drops the
        # word entirely. iSign's only clip labelled "weather" is 71 frames, so
        # that word was never signed. Fall back to the same clip without the cap.
        best = self._pick_clip(candidates, strict=True)
        if best is None:
            best = self._pick_clip(candidates, strict=False)
        got = None
        if best is not None:
            split, i, clip = best
            got = (_trim_active(clip), f"iSign {self._split(split).uid[i]}")
        self._word_cache[word] = got
        return got

    def _to_definition(self, frames: np.ndarray, text: str, source: str,
                       method: str) -> dict[str, Any]:
        from retarget import Retargeter

        present = {
            "body": np.abs(frames[:, :BODY_DIM]).sum(1) > 0,
            "left": np.abs(frames[:, BODY_DIM: BODY_DIM + HAND_DIM]).sum(1) > 0,
            "right": np.abs(frames[:, BODY_DIM + HAND_DIM:]).sum(1) > 0,
        }
        body = _smooth(frames[:, :BODY_DIM].reshape(-1, 33, 3), present["body"], 3)
        body = _lift_arms(body, present["body"])
        hands = {
            "left": _smooth(frames[:, BODY_DIM: BODY_DIM + HAND_DIM].reshape(-1, 21, 3),
                            present["left"], 5),
            "right": _smooth(frames[:, BODY_DIM + HAND_DIM:].reshape(-1, 21, 3),
                             present["right"], 5),
        }
        rt = self.retargeter
        tracks: dict[str, dict[str, list]] = {}
        for i in range(len(frames)):
            if not present["body"][i]:
                continue
            world = rt.solve_arms(body[i])
            for side in ("left", "right"):
                w_lower = world.get(f"{side}LowerArm")
                if w_lower is not None and present[side][i]:
                    world.update(rt.solve_hand(side, hands[side][i], w_lower))
            t = round(i / TARGET_FPS, 4)
            for bone, q in Retargeter.localize(world, self.parents).items():
                tr = tracks.setdefault(bone, {"times": [], "quats": []})
                if tr["quats"] and sum(a * b for a, b in zip(tr["quats"][-1], q)) < 0:
                    q = [-v for v in q]
                tr["times"].append(t)
                tr["quats"].append(q)
        for bone, tr in tracks.items():
            tr["quats"] = _smooth_quats(tr["quats"], 5 if any(k in bone for k in FINGERS) else 3)

        if tracks:
            t0 = min(tr["times"][0] for tr in tracks.values())
            for tr in tracks.values():
                tr["times"] = [round(x - t0, 4) for x in tr["times"]]
        end = max((tr["times"][-1] for tr in tracks.values()), default=0.0)
        fingers = [b for b in tracks if any(k in b for k in FINGERS)]
        has_arms = any(b.endswith(("UpperArm", "LowerArm")) for b in tracks)
        return {
            "id": f"sentence-{uuid.uuid4().hex[:12]}",
            "gloss": text,
            "verified": bool(has_arms and end > 0),
            "provenance": {"source": source, "method": method, "video_file": None,
                           "captured_at": None, "human_signoff": None},
            "fps": TARGET_FPS,
            "durationMs": int(round(end * 1000)),
            "phases": ["neutral", "transition", "handshape", "movement", "final", "neutral"],
            "coverage": {"frames": len(frames), "frames_with_arms": int(present["body"].sum()),
                         "bones": len(tracks), "finger_bones": len(fingers),
                         "has_arms": has_arms},
            "track": {"type": "mocap", "format": "quat", "bones": tracks},
        }


SENTENCE = SentenceTranslator()
