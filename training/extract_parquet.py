"""Extract hand landmarks from a Hugging Face image-classification parquet file.

Used for the demo model, trained on the Hugging Face copy of a 35-sign ISL set
(Hemg/Indian_sign_language_dataset: 1-9 and A-Z, 42,745 images, 128x128). That set
names no signers, so rows are put into 5 "blocks" by their order inside each sign.
Training then holds out one block at a time, which keeps neighbouring frames of the
same recording out of the test set better than a random split. It is still the same
person or few people, so the score is a demo score, not one for a resume.

Usage:
    python training/extract_parquet.py --parquet train.parquet --out data/landmarks_demo.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mproc
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

N_BLOCKS = 5
UPSCALE_TO = 256  # small images detect better when enlarged

_tracker = None


def _init(model_path):
    global _tracker
    from src.landmarks import HandTracker
    _tracker = HandTracker(model_path, num_hands=2, min_detection_confidence=0.3, min_presence_confidence=0.3)


def _process(job):
    import cv2
    import numpy as np
    from src.landmarks import raw_record

    key, label, group, data = job
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return key, label, group, None, 0, 1.0
    h, w = img.shape[:2]
    if max(h, w) < UPSCALE_TO:
        s = UPSCALE_TO / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raw, n = raw_record(_tracker.detect(rgb))
    return key, label, group, raw, n, w / h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, type=Path)
    ap.add_argument("--out", default="data/landmarks_demo.csv", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from src.landmarks import RAW_LEN, ensure_hand_model

    pf = pq.ParquetFile(args.parquet)
    names = json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    names = [n.upper() for n in names]

    # First pass: order rows inside each sign by the number in their file name.
    meta = []
    for b in pf.iter_batches(batch_size=2000, columns=["label", "image"]):
        for r in b.to_pylist():
            m = re.search(r"\d+", r["image"].get("path") or "")
            meta.append((r["label"], int(m.group()) if m else len(meta)))
    by_label = defaultdict(list)
    for i, (lab, num) in enumerate(meta):
        by_label[lab].append((num, i))
    group_of = {}
    for lab, items in by_label.items():
        items.sort()
        for rank, (_, i) in enumerate(items):
            group_of[i] = f"block{rank * N_BLOCKS // len(items)}"

    def jobs():
        i = 0
        for b in pf.iter_batches(batch_size=500, columns=["label", "image"]):
            for r in b.to_pylist():
                yield (f"hf:{i}", names[r["label"]], group_of[i], r["image"]["bytes"])
                i += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(Counter)
    with open(args.out, "w", newline="") as f, \
            mproc.get_context("spawn").Pool(args.workers, _init, (str(ensure_hand_model()),)) as pool:
        w = csv.writer(f)
        w.writerow(["path", "label", "group", "sleeve", "n_hands", "aspect"] + [f"r{i}" for i in range(RAW_LEN)])
        for k, (key, label, group, raw, n, aspect) in enumerate(pool.imap(_process, jobs(), chunksize=32), 1):
            stats[label][n] += 1
            if raw is not None:
                w.writerow([key, label, group, "unknown", n, f"{aspect:.4f}"] + [f"{v:.5f}" for v in raw])
            if k % 5000 == 0:
                print(f"  {k}/{len(meta)}", flush=True)
    tot = Counter()
    for c in stats.values():
        tot.update(c)
    n_all = sum(tot.values())
    print(f"Done: no hand {tot[0] / n_all:.1%}, one hand {tot[1] / n_all:.1%}, two hands {tot[2] / n_all:.1%} of {n_all}.")
    for lab in sorted(stats):
        c = stats[lab]
        print(f"  {lab:>2}: {c[0]:5d} / {c[1]:5d} / {c[2]:5d}")


if __name__ == "__main__":
    main()
