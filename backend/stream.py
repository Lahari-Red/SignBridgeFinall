"""Live continuous sign -> word stream (models/stream_ctc.pt).

Words are emitted while the user keeps signing: every STEP_MS the last
WINDOW_FRAMES of landmarks are run through the CTC recogniser, and a word is
committed once its peak is COMMIT_LAG_MS behind the newest frame (the model
has then seen the end of the sign) and it clears MIN_PROB. No pause or rest
is needed between signs. When the hands rest or leave the frame, anything
still pending is committed at once and the sentence is closed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from seqdata import TARGET_FPS  # noqa: E402

CKPT = Path(__file__).resolve().parent.parent / "models" / "stream_ctc.pt"
# Dataset-only models (training/train_stream_ctc.py --ema 0.999 --arm-aug --seed N).
# Their averaged probabilities read the dataset words; stream_ctc.pt (fine-tuned
# on the user's taught takes) still reads the user's taught words. Set
# SIGNBRIDGE_STREAM_ENSEMBLE=0 to use stream_ctc.pt alone, as before.
ENSEMBLE = sorted((CKPT.parent).glob("stream_ctc_v2_s*.pt"))
FRAME_MS = 1000.0 / TARGET_FPS
WINDOW_FRAMES = 72            # 5.8 s of context
STEP_MS = 320                 # decode about three times a second
COMMIT_LAG_MS = 560           # right context the model needs after a sign's peak
MIN_PROB = 0.45               # CTC peak probability needed to say a word
SAME_WORD_MS = 900            # the same word again within this is the same sign
IDLE_END_MS = 900             # no moving, raised hands this long closes the sentence
STILL_MOVE = 0.012            # wrist travel per frame (shoulder widths) that counts as moving
FREEZE_MS = 1200              # a gap this long in the frames (tab hidden) resets


class StreamRecognizer:
    def __init__(self, device, features: Callable[[list, float, float], np.ndarray]):
        from stream_model import load_stream_model

        self.model, self.cfg, ck = load_stream_model(CKPT, device)
        self.vocab = self.cfg.vocab
        self.device = device
        self.features = features
        self.info = {"checkpoint": CKPT.name, "step": ck.get("step"), "vocab": len(self.vocab),
                     "eval": ck.get("eval")}
        self.state: dict[str, dict] = {}
        self._load_ensemble(load_stream_model, ck)

    def _load_ensemble(self, load_stream_model, ck: dict) -> None:
        import os
        import torch

        self.ensemble: list = []
        if os.environ.get("SIGNBRIDGE_STREAM_ENSEMBLE", "1") == "0":
            return
        index = {w: i + 1 for i, w in enumerate(self.vocab)}
        for path in ENSEMBLE:
            try:
                m, cfg, _ = load_stream_model(path, self.device)
            except Exception as e:  # a broken file must not stop the app
                print(f"[stream] ensemble model {path.name} skipped: {e}", flush=True)
                continue
            m.eval()
            src = [k + 1 for k, w in enumerate(cfg.vocab) if w in index]
            dst = [index[w] for w in cfg.vocab if w in index]
            self.ensemble.append((m, torch.tensor([0] + src, device=self.device),
                                  torch.tensor([0] + dst, device=self.device)))
        if not self.ensemble:
            return
        have = torch.zeros(len(self.vocab) + 1, device=self.device)
        for _, _, dst in self.ensemble:
            have[dst] += 1
        self._have = have
        taught = torch.zeros(len(self.vocab) + 1, dtype=torch.bool, device=self.device)
        for w in (ck.get("personal") or {}):
            if w in index:
                taught[index[w]] = True
        self._taught = taught
        self.info["ensemble"] = [p.name for p in ENSEMBLE][: len(self.ensemble)]
        print(f"[stream] dataset words read by {len(self.ensemble)} averaged models; "
              f"taught words ({int(taught.sum())}) also by {CKPT.name}", flush=True)

    def _logp(self, x) -> np.ndarray:
        """(1, T, D) features -> (T, V+1) log-probabilities.

        Without the ensemble this is stream_ctc.pt alone. With it: every
        dataset word (and blank) is the ensemble's averaged probability; a word
        the user taught takes the larger of stream_ctc.pt and the ensemble, so
        taught signs read as before while the other words gain the ensemble's
        accuracy (stream_ctc.pt's fine-tune on taught takes costs dataset words)."""
        import torch

        with torch.no_grad():
            pp = self.model(x)[0].float().exp()
            self._last_personal = pp
            if not self.ensemble:
                return pp.clamp_min(1e-12).log().cpu().numpy()
            g = torch.zeros_like(pp)
            for m, src, dst in self.ensemble:
                g[:, dst] += m(x)[0].float().exp()[:, src]
            gm = torch.where(self._have > 0, g / self._have.clamp_min(1), pp)
            out = torch.where(self._taught, torch.maximum(pp, gm), gm)
        return out.clamp_min(1e-12).log().cpu().numpy()

    min_prob = MIN_PROB

    def top_words(self, feats: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """One finished segment -> its k most likely words by CTC peak probability."""
        import torch
        from stream_model import reduce_features

        feats = np.asarray(feats, np.float32)[-self.cfg.max_len:]
        if len(feats) < 4:
            return []
        x = torch.from_numpy(reduce_features(feats)[None]).to(self.device)
        lp = self._logp(x)
        peak = np.exp(lp[:, 1:]).max(0)
        order = list(np.argsort(-peak)[:k])
        if self.ensemble:
            # A taught word that stream_ctc.pt is sure of keeps winning, as it did
            # before the ensemble was added.
            own = self._last_personal[:, 1:].max(0).values.cpu().numpy()
            b = int(own.argmax())
            if bool(self._taught[b + 1]) and own[b] >= MIN_PROB:
                peak[b] = max(peak[b], own[b])
                order = [b] + [i for i in order if i != b][: k - 1]
        return [(self.vocab[i], float(peak[i])) for i in order]

    # ------------------------------------------------------------------
    def reset(self, client: str) -> None:
        self.state.pop(client, None)

    def _st(self, client: str) -> dict:
        return self.state.setdefault(client, {
            "frames": [], "last_decode": 0.0, "committed": [], "sentence": [],
            "last_sign": None, "size": (1.0, 1.0)})

    def push(self, client: str, f: dict, size: tuple[float, float]) -> list[dict]:
        st = self._st(client)
        st["size"] = size
        t = f["t"]
        frames = st["frames"]
        if frames and t - frames[-1]["t"] > FREEZE_MS:
            events = self._close(st, final=True)
            frames.clear()
            st["committed"].clear()
        else:
            events = []
        frames.append(f)
        horizon = t - (WINDOW_FRAMES + 4) * FRAME_MS
        while frames and frames[0]["t"] < horizon:
            frames.pop(0)

        hands = f["left"] is not None or f["right"] is not None
        # Active = hands up in signing space AND moving. Hands held still
        # (even raised) for IDLE_END_MS count as a pause, so the sentence closes.
        prev = st.get("wrists")
        moved = (f["wrists"] is not None and prev is not None
                 and float(np.abs(f["wrists"] - prev).max()) > STILL_MOVE)
        if f["wrists"] is not None:
            st["wrists"] = f["wrists"]
        if hands and f["signing"] and (moved or st["last_sign"] is None):
            st["last_sign"] = t
        idle = st["last_sign"] is None or t - st["last_sign"] > IDLE_END_MS
        if idle:
            if st["sentence"] or self._pending(st):
                events += self._close(st, final=True)
            return events
        if t - st["last_decode"] >= STEP_MS:
            st["last_decode"] = t
            events += self._decode(st, t, final=False)
        return events

    # ------------------------------------------------------------------
    def _run(self, st: dict) -> tuple[list, float]:
        import torch
        from stream_model import greedy_ctc, reduce_features

        frames = st["frames"]
        feats = self.features(frames, *st["size"])[-WINDOW_FRAMES:]
        if len(feats) < 6:
            return [], frames[-1]["t"] if frames else 0.0
        t_end = frames[-1]["t"]
        t0 = t_end - (len(feats) - 1) * FRAME_MS
        x = torch.from_numpy(reduce_features(feats)[None]).to(self.device)
        lp = self._logp(x)
        words =[(w, t0 + k * FRAME_MS, p) for w, k, p in greedy_ctc(lp, self.vocab)]
        return words, t_end

    def _pending(self, st: dict) -> bool:
        return bool(st["frames"]) and st["last_sign"] is not None

    def _decode(self, st: dict, now: float, final: bool) -> list[dict]:
        words, t_end = self._run(st)
        out = []
        last_t = st["committed"][-1][1] if st["committed"] else -1e18
        for w, tw, p in words:
            if not final and tw > t_end - COMMIT_LAG_MS:
                continue  # still being signed; wait for more frames
            if tw <= last_t + 200:
                continue  # already handled in an earlier window
            if any(cw == w and abs(ct - tw) < SAME_WORD_MS for cw, ct in st["committed"][-3:]):
                continue
            if p < MIN_PROB:
                continue
            st["committed"].append((w, tw))
            st["committed"] = st["committed"][-8:]
            last_t = tw
            st["sentence"].append(w)
            print(f"[stream] {w!r} p={p:.2f}{' (final)' if final else ''}", flush=True)
            out.append(self._event(w, p, st))
        return out

    def _close(self, st: dict, final: bool) -> list[dict]:
        out = self._decode(st, st["frames"][-1]["t"], final=True) if st["frames"] else []
        if st["sentence"]:
            text = " ".join(st["sentence"])
            out.append({"type": "sentence", "label": text[:1].upper() + text[1:], "mode": "stream",
                        "confidence": 1.0, "stable": True, "threshold": MIN_PROB,
                        "probabilities": {}, "emit": False, "sign": None, "text": None,
                        "sentence": text[:1].upper() + text[1:]})
        st["sentence"] = []
        st["frames"] = st["frames"][-2:]
        st["last_sign"] = None
        return out

    def _event(self, word: str, p: float, st: dict) -> dict[str, Any]:
        text = word[:1].upper() + word[1:]
        so_far = " ".join(st["sentence"])
        return {"type": "word", "label": text, "mode": "stream", "confidence": p,
                "stable": True, "threshold": MIN_PROB, "probabilities": {}, "emit": True,
                "sign": None, "text": text, "sentence": so_far[:1].upper() + so_far[1:]}
