"""SignBridge sentence-translation demo (standalone, CUDA only).

    python sentence_demo/app.py            # http://127.0.0.1:5055

Serves a small web page that:
  * lists every held-out test clip, plays the original iSign video and runs
    the Transformer live on the GPU (reference vs. model output);
  * accepts an uploaded / webcam-recorded video, extracts MediaPipe
    landmarks (CPU - MediaPipe has no GPU build on Windows) and translates
    it on the GPU.

Separate from backend/ (the word-level LSTM app); it only reads the
seq2seq artifacts under models/, data/sequences_seq2seq/ and results/.
Set ISIGN_DIR to the folder holding iSign-videos_v1.1_part_aa/_ab if the
dataset is not in the default Hugging Face cache location.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "training"))

from evaluate_seq2seq import batch_src, load_model  # noqa: E402
from preprocess_isign import (  # noqa: E402
    _MultiPartFile, _make_landmarkers, extract_landmarks,
)
from vocab import normalise_text  # noqa: E402

MODELS = ROOT / "models"
SEQ = ROOT / "data" / "sequences_seq2seq"
RESULTS = ROOT / "results"
ISIGN_DIR = Path(os.environ.get(
    "ISIGN_DIR",
    Path.home() / ".cache/huggingface/hub/datasets--Exploration-Lab--iSign"
    / "snapshots/e4ee6c5f0d9dfcbc74205e3f1388ce94da26c298",
))
VIDEO_CACHE = Path(tempfile.gettempdir()) / "signbridge_demo_videos"
PORT = int(os.environ.get("PORT", 5055))

if not torch.cuda.is_available():
    raise SystemExit("CUDA not available — the demo only runs the model on GPU.")
DEVICE = torch.device("cuda")

# ------------------------------------------------------------------
# Model + test set (loaded once)
# ------------------------------------------------------------------

MODEL, CFG, VOCAB, CKPT = load_model(MODELS / "signbridge_seq2seq.pt", DEVICE)
_test = np.load(SEQ / "test.npz", allow_pickle=False)
T_SRC, T_LEN = _test["src"], _test["src_len"]
T_UID = [str(u) for u in _test["uid"]]
T_REF = [normalise_text(str(t)) for t in _test["text"]]
T_RAW = [str(t) for t in _test["text"]]
UID_INDEX = {u: i for i, u in enumerate(T_UID)}
MODEL_LOCK = threading.Lock()


def translate_features(src, mask) -> list[str]:
    with MODEL_LOCK, torch.no_grad():
        decoded = MODEL.greedy_decode(src, VOCAB.bos_idx, VOCAB.eos_idx,
                                      max_len=CFG.max_tgt_len,
                                      src_key_padding_mask=mask)
    return [VOCAB.decode(ids) for ids in decoded]


def detect_fraction(feat: np.ndarray, n: int) -> float:
    return float((np.abs(feat[:n]).sum(1) > 0).mean()) if n else 0.0


print("Translating the test split once for the clip list...", flush=True)
T_HYP: list[str] = []
for i in range(0, len(T_UID), 64):
    idx = list(range(i, min(i + 64, len(T_UID))))
    T_HYP.extend(translate_features(*batch_src(T_SRC, T_LEN, idx,
                                               CFG.frame_stride, DEVICE)))
T_CHRF = [sacrebleu.sentence_chrf(h, [r]).score for h, r in zip(T_HYP, T_REF)]
T_DET = [detect_fraction(T_SRC[i], int(T_LEN[i])) for i in range(len(T_UID))]

# ------------------------------------------------------------------
# Lazy resources: video ZIP and MediaPipe landmarkers
# ------------------------------------------------------------------

_zip: zipfile.ZipFile | None = None
_zip_lock = threading.Lock()
_lm = {"pose": None, "hand": None, "ts": 0}
_lm_lock = threading.Lock()


def video_zip() -> zipfile.ZipFile:
    global _zip
    if _zip is None:
        parts = [ISIGN_DIR / "iSign-videos_v1.1_part_aa",
                 ISIGN_DIR / "iSign-videos_v1.1_part_ab"]
        if not all(p.is_file() for p in parts):
            abort(503, f"iSign video ZIP parts not found under {ISIGN_DIR}")
        _zip = zipfile.ZipFile(io.BufferedReader(
            _MultiPartFile([str(p) for p in parts]), 1 << 20))
    return _zip


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/api/summary")
def summary():
    metrics = json.loads((RESULTS / "seq2seq_metrics.json").read_text())
    report = json.loads((SEQ / "preprocess_report.json").read_text())
    return jsonify({
        "metrics": {k: metrics.get(k) for k in (
            "bleu", "chrf", "wer", "num_samples", "distinct_outputs",
            "loss_real_input", "loss_zeroed_input", "loss_shuffled_input")},
        "data": report,
        "model": {
            "epoch": CKPT.get("epoch"),
            "params": sum(p.numel() for p in MODEL.parameters()),
            "d_model": CFG.d_model, "layers": CFG.num_encoder_layers,
            "tokenizer": CFG.tokenizer, "vocab_size": CFG.vocab_size,
            "frame_stride": CFG.frame_stride, "max_frames": CFG.max_src_len,
            "gpu": torch.cuda.get_device_name(0),
        },
    })


@app.get("/api/clips")
def clips():
    return jsonify([
        {"uid": u, "ref": r, "hyp": h, "chrf": round(c, 1),
         "frames": int(n), "detect": round(d, 3)}
        for u, r, h, c, n, d in zip(T_UID, T_REF, T_HYP, T_CHRF, T_LEN, T_DET)
    ])


@app.get("/api/translate/<uid>")
def translate_clip(uid: str):
    i = UID_INDEX.get(uid)
    if i is None:
        abort(404)
    t0 = time.perf_counter()
    src, mask = batch_src(T_SRC, T_LEN, [i], CFG.frame_stride, DEVICE)
    hyp = translate_features(src, mask)[0]
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    return jsonify({
        "uid": uid, "reference": T_REF[i], "original_text": T_RAW[i],
        "hypothesis": hyp,
        "chrf": round(sacrebleu.sentence_chrf(hyp, [T_REF[i]]).score, 1),
        "frames": int(T_LEN[i]), "detect": round(T_DET[i], 3),
        "gpu_ms": round(ms, 1), "device": str(DEVICE),
    })


@app.get("/video/<uid>")
def video(uid: str):
    if uid not in UID_INDEX:
        abort(404)
    VIDEO_CACHE.mkdir(exist_ok=True)
    path = VIDEO_CACHE / f"{uid}.mp4"
    if not path.is_file():
        with _zip_lock:
            data = video_zip().read(f"iSign-videos_v1.1/{uid}.mp4")
        path.write_bytes(data)
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.post("/api/upload")
def upload():
    f = request.files.get("video")
    if f is None or not f.filename:
        abort(400, "no video uploaded")
    suffix = Path(f.filename).suffix or ".webm"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    f.save(tmp.name)
    tmp.close()
    try:
        t0 = time.perf_counter()
        with _lm_lock:
            if _lm["pose"] is None:
                _lm["pose"], _lm["hand"] = _make_landmarkers()
            feat, n, detected, _lm["ts"] = extract_landmarks(
                tmp.name, CFG.max_src_len, _lm["pose"], _lm["hand"], _lm["ts"])
        t_extract = (time.perf_counter() - t0) * 1000
    finally:
        os.unlink(tmp.name)
    if n == 0:
        abort(422, "could not read any frames from that video")
    t1 = time.perf_counter()
    src, mask = batch_src(feat[None], np.array([n]), [0], CFG.frame_stride, DEVICE)
    hyp = translate_features(src, mask)[0]
    torch.cuda.synchronize()
    return jsonify({
        "hypothesis": hyp, "frames": int(n),
        "detect": round(detected / n, 3),
        "extract_ms": round(t_extract), "gpu_ms": round((time.perf_counter() - t1) * 1000, 1),
        "truncated": n >= CFG.max_src_len,
    })


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(422)
@app.errorhandler(503)
def json_error(e):
    return jsonify({"error": getattr(e, "description", str(e))}), e.code


if __name__ == "__main__":
    print(f"SignBridge sentence demo on http://127.0.0.1:{PORT}  "
          f"(model epoch {CKPT.get('epoch')}, {torch.cuda.get_device_name(0)})",
          flush=True)
    app.run(host="127.0.0.1", port=PORT, threaded=True)
