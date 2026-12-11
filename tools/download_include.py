"""Download and unpack the INCLUDE ISL word dataset (Zenodo 4010759, CC-BY-4.0).

    python tools/download_include.py --dest D:/datasets/INCLUDE

Resumable: finished, checksum-verified zips are skipped and partial files
continue from where they stopped. Each verified zip is extracted into
<dest>/videos. Progress goes to stdout and <dest>/download.log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/api/records/4010759"
CHUNK = 1 << 20


LOCK = threading.Lock()


def log(dest: Path, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with LOCK:
        print(line, flush=True)
        with open(dest / "download.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, out: Path, size: int) -> None:
    have = out.stat().st_size if out.exists() else 0
    if have >= size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r, open(out, "ab" if have else "wb") as f:
        while True:
            block = r.read(CHUNK)
            if not block:
                break
            f.write(block)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="D:/datasets/INCLUDE")
    ap.add_argument("--workers", type=int, default=4, help="Parallel downloads")
    args = ap.parse_args()
    dest = Path(args.dest)
    (dest / "zips").mkdir(parents=True, exist_ok=True)
    (dest / "videos").mkdir(exist_ok=True)

    with urllib.request.urlopen(RECORD, timeout=60) as r:
        record = json.load(r)
    (dest / "record.json").write_text(json.dumps(record, indent=2))
    files = sorted(record["files"], key=lambda f: f["key"])
    total = sum(f["size"] for f in files)
    log(dest, f"{len(files)} files, {total / 1e9:.1f} GB")

    done = [0]

    def one(k: int, f: dict) -> None:
        name, size = f["key"], f["size"]
        want = f["checksum"].split(":", 1)[1]
        out = dest / "zips" / name
        marker = dest / "zips" / (name + ".ok")
        if not marker.exists():
            for attempt in range(1, 6):
                try:
                    t0 = time.time()
                    fetch(f["links"]["self"], out, size)
                    got = md5(out)
                    if got == want:
                        marker.write_text(got)
                        mb_s = size / 1e6 / max(time.time() - t0, 1e-3)
                        log(dest, f"[{k}/{len(files)}] {name} ok ({size / 1e9:.2f} GB, {mb_s:.1f} MB/s)")
                        break
                    log(dest, f"[{k}/{len(files)}] {name} checksum mismatch, re-downloading")
                    out.unlink()
                except Exception as exc:  # noqa: BLE001 — network errors: retry with resume
                    log(dest, f"[{k}/{len(files)}] {name} attempt {attempt} failed: {exc}")
                    time.sleep(10 * attempt)
            else:
                raise RuntimeError(f"{name} failed after 5 attempts")
        if name.endswith(".zip") and not (dest / "zips" / (name + ".extracted")).exists():
            with zipfile.ZipFile(out) as z:
                z.extractall(dest / "videos")
            (dest / "zips" / (name + ".extracted")).write_text("1")
        elif not name.endswith(".zip"):
            (dest / name).write_bytes(out.read_bytes())
        with LOCK:
            done[0] += size
        log(dest, f"progress {done[0] / total:.0%}")

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(one, k, f) for k, f in enumerate(files, 1)]
        for fu in futures:
            try:
                fu.result()
            except Exception as exc:  # noqa: BLE001
                log(dest, f"FAILED: {exc}")
                raise SystemExit(1)
    log(dest, "DOWNLOAD DONE")


if __name__ == "__main__":
    main()
