"""Run MediaPipe over the ISL alphabet/number images and save hand landmarks.

Usage:
    python training/extract_alphabet.py --data-root path/to/dataset --out data/landmarks_alphabet.csv
    python training/extract_alphabet.py --data-root path/to/dataset --sample 1000   # quick check

Expected layout (Mendeley 7tsw22y96w): Kids|Teenagers|Adults / Full Sleeves|Half Sleeves /
<sign folder> / *.jpeg. Each image's label is the name of its folder (A..Z, 0..9). Other
labels, such as the Hindi vowel folders, are skipped unless --all-labels is set.
The signer group (kids, teens, adults) and sleeve type are read from the folder
path when they appear in it, so training can test on people it has never seen.
The script resumes: images already in the output CSV are skipped.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
import multiprocessing as mproc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_RE = re.compile(r"^[A-Za-z]$|^[0-9]$")
GROUP_WORDS = {
    "kids": ("kid", "child", "children"),
    "teens": ("teen", "teenager", "teenagers"),
    "adults": ("adult", "adults"),
}


def guess_group(parts: list[str]) -> str:
    low = [p.lower() for p in parts]
    for group, words in GROUP_WORDS.items():
        if any(any(w in p for w in words) for p in low):
            return group
    return "unknown"


def guess_sleeve(parts: list[str]) -> str:
    joined = " ".join(p.lower() for p in parts)
    if "half" in joined:
        return "half"
    if "full" in joined:
        return "full"
    return "unknown"


def norm_label(name: str) -> str:
    """Folder name -> label.

    "A", "a", "Letter_A" and "num-7" become A, A, A and 7. The dataset keeps two
    variants of E (folders E1 and E2) and of 9 (9a and 9b); both become one label.
    """
    name = name.strip()
    variant = re.match(r"^([A-Za-z])[0-9]$|^([0-9])[A-Za-z]$", name)
    if variant:
        return (variant.group(1) or variant.group(2)).upper()
    m = re.search(r"(?:^|[\s_\-])([A-Za-z0-9])$", name)
    return (m.group(1) if m else name).upper()


def list_images(root: Path, all_labels: bool):
    items = []
    for dirpath, _, files in os.walk(root):
        d = Path(dirpath)
        label = norm_label(d.name)
        if not all_labels and not LABEL_RE.match(label):
            continue
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXT:
                rel = (d / f).relative_to(root)
                items.append((str(rel), label))
    return items


_tracker = None


def _init_worker(model_path):
    global _tracker
    from src.landmarks import HandTracker
    _tracker = HandTracker(model_path, num_hands=2,
                           min_detection_confidence=0.3, min_presence_confidence=0.3)


def _process(job):
    import cv2
    from src.landmarks import raw_record

    root, rel, label = job
    img = cv2.imread(str(Path(root) / rel))
    if img is None:
        return rel, label, None, 0, 1.0
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    hands = _tracker.detect(rgb)
    raw, n = raw_record(hands)
    return rel, label, raw, n, w / h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", default="data/landmarks_alphabet.csv", type=Path)
    ap.add_argument("--sample", type=int, default=0, help="only process this many random images")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--all-labels", action="store_true", help="keep every folder, not only A-Z and 0-9")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from src.landmarks import RAW_LEN, ensure_hand_model

    model_path = ensure_hand_model()
    items = list_images(args.data_root, args.all_labels)
    if not items:
        sys.exit(f"No images found under {args.data_root} in folders named A-Z or 0-9.")
    random.Random(args.seed).shuffle(items)
    if args.sample:
        items = items[: args.sample]

    done = set()
    new_file = not args.out.exists()
    if not new_file:
        with open(args.out, newline="") as f:
            done = {row["path"] for row in csv.DictReader(f)}
    todo = [(str(args.data_root), rel, lab) for rel, lab in items if rel not in done]
    print(f"{len(items)} images, {len(done)} already done, {len(todo)} to process "
          f"with {args.workers} workers.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = ["path", "label", "group", "sleeve", "n_hands", "aspect"] + [f"r{i}" for i in range(RAW_LEN)]
    stats = defaultdict(Counter)
    t0 = time.time()
    with open(args.out, "a", newline="") as f, mproc.get_context("spawn").Pool(args.workers, _init_worker, (str(model_path),)) as pool:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        for k, (rel, label, raw, n, aspect) in enumerate(pool.imap_unordered(_process, todo, chunksize=16), 1):
            stats[label][n] += 1
            if raw is None:
                continue
            parts = list(Path(rel).parts[:-1])
            writer.writerow([rel, label, guess_group(parts), guess_sleeve(parts), n, f"{aspect:.4f}"]
                            + [f"{v:.5f}" for v in raw])
            if k % 2000 == 0:
                rate = k / (time.time() - t0)
                print(f"  {k}/{len(todo)} images, {rate:.0f}/s, about {(len(todo) - k) / rate / 60:.0f} min left")

    if stats:
        print("\nHands found per label (0 / 1 / 2 hands):")
        tot = Counter()
        for label in sorted(stats):
            c = stats[label]
            tot.update(c)
            print(f"  {label:>3}: {c[0]:6d} / {c[1]:6d} / {c[2]:6d}")
        n_all = sum(tot.values())
        print(f"\nOverall: no hand {tot[0] / n_all:.1%}, one hand {tot[1] / n_all:.1%}, "
              f"two hands {tot[2] / n_all:.1%} of {n_all} images.")
        counts = {lab: sum(c.values()) for lab, c in stats.items()}
        median = sorted(counts.values())[len(counts) // 2]
        big = [lab for lab, v in counts.items() if v > 1.6 * median]
        if big and not args.sample:
            print(f"Labels with far more images than the others: {big}. Two folders may have been "
                  "merged into one label (for example a Hindi vowel folder named like an English "
                  "letter). Check the folder names before training.")
    with open(args.out, newline="") as f:
        groups = Counter(row["group"] for row in csv.DictReader(f))
    print("Signer groups found in folder names:", dict(groups))
    if set(groups) == {"unknown"}:
        print("No kids/teens/adults folders found. Training will fall back to a random split, "
              "which overstates accuracy on new people. Check the folder layout.")


if __name__ == "__main__":
    main()
