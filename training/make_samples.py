"""Pick one sample photo per sign from the Mendeley dataset for the browser demo.

Usage:
    python training/make_samples.py --data-root ~/datasets/isl_static

Writes docs/samples/<sign>.jpg (one clear photo per sign, where MediaPipe finds the hands),
docs/samples/chart.jpg (all of them in one labelled grid) and docs/samples/index.json. The
browser demo then shows the chart and lets visitors test any sample with one tap. The photos
are from a CC BY 4.0 dataset, so the page and index.json credit it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_alphabet import list_images  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CREDIT = ("Singh, A., Singh, S. K., Mittal, A., Gupta, B. B. (2022). Static gestures of Indian Sign Language "
          "(ISL) for English Alphabet, Hindi Vowels and Numerals. Mendeley Data, V1, doi:10.17632/7tsw22y96w.1. "
          "CC BY 4.0. Resized for this demo.")
SIZE = 240


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", default=ROOT / "docs" / "samples", type=Path)
    ap.add_argument("--group", default="adults", help="prefer this signer group's photos")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from src.landmarks import HandTracker

    tracker = HandTracker(num_hands=2, min_detection_confidence=0.5)
    by_label: dict[str, list[str]] = {}
    for rel, label in list_images(args.data_root, all_labels=False):
        by_label.setdefault(label, []).append(rel)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    picked = {}
    for label in sorted(by_label, key=lambda s: (not s.isdigit(), s)):
        paths = by_label[label]
        rng.shuffle(paths)
        paths.sort(key=lambda p: args.group not in p.lower())  # preferred group first, still shuffled
        for rel in paths[:40]:
            img = cv2.imread(str(args.data_root / rel))
            if img is None:
                continue
            if tracker.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)):
                h, w = img.shape[:2]
                s = SIZE / max(h, w)
                small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(args.out / f"{label}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                picked[label] = small
                break
        print(f"{label}: {'ok' if label in picked else 'no clear photo found'}")

    # Chart: 9 columns of labelled tiles
    tiles = []
    for label, img in picked.items():
        tile = np.full((SIZE + 36, SIZE, 3), 255, np.uint8)
        y0, x0 = 36 + (SIZE - img.shape[0]) // 2, (SIZE - img.shape[1]) // 2
        tile[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        cv2.putText(tile, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
        tiles.append(tile)
    cols = 9
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(args.out / "chart.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    json.dump({"credit": CREDIT, "signs": list(picked)}, open(args.out / "index.json", "w"), indent=1)
    tracker.close()
    print(f"Wrote {len(picked)} samples and chart.jpg to {args.out}")


if __name__ == "__main__":
    main()
