"""Pack a landmark CSV into a small .npz file, for example to send it to someone else to train.

Usage:
    python training/pack_landmarks.py data/landmarks_alphabet.csv      # writes data/landmarks_alphabet.npz

The .npz keeps only what training needs (labels, signer group, hand count, aspect ratio and
the 126 landmark numbers as float16), so it is several times smaller than the CSV, usually
small enough to attach to a message. train_alphabet.py reads .npz files directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.landmarks import RAW_LEN  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".npz")
    df = pd.read_csv(src, dtype={"label": str})
    df = df[df["n_hands"] > 0]
    np.savez_compressed(
        out,
        label=df["label"].to_numpy(str), group=df["group"].to_numpy(str),
        n_hands=df["n_hands"].to_numpy(np.int8), aspect=df["aspect"].to_numpy(np.float32),
        raw=df[[f"r{i}" for i in range(RAW_LEN)]].to_numpy(np.float16),
    )
    print(f"Wrote {out}: {len(df)} rows, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
