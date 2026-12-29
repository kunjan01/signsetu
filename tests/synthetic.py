"""Make a fake landmark CSV, only to smoke-test the training code end to end.

The numbers mean nothing; never report a score from this data.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.landmarks import RAW_LEN  # noqa: E402

LABELS = [str(d) for d in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def make(path: Path, per_group: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    shapes = {lab: (rng.normal(0, 0.05, (2, 21, 3)), 2 if i % 3 == 0 else 1) for i, lab in enumerate(LABELS)}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "group", "sleeve", "n_hands", "aspect"] + [f"r{i}" for i in range(RAW_LEN)])
        for g in ("kids", "teens", "adults"):
            for lab in LABELS:
                base, nh = shapes[lab]
                for k in range(per_group):
                    raw = np.zeros(RAW_LEN, np.float32)
                    for h in range(nh):
                        scale = rng.uniform(0.6, 1.4)
                        centre = rng.uniform(0.3, 0.7, 3) * [1, 1, 0] + [0.2 * h, 0, 0]
                        pts = base[h] * scale + centre + rng.normal(0, 0.003, (21, 3))
                        raw[h * 63:(h + 1) * 63] = pts.reshape(-1)
                    w.writerow([f"{g}/{lab}/{k}.jpg", lab, g, "full", nh, "1.3333"] + [f"{v:.5f}" for v in raw])


if __name__ == "__main__":
    make(Path(sys.argv[1]))
