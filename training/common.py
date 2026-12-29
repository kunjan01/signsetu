"""Shared helpers for the training scripts."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.landmarks import RAW_LEN, features, flip_raw  # noqa: E402


def load_landmarks(csv_path: Path):
    df = pd.read_csv(csv_path, dtype={"label": str})
    df = df[df["n_hands"] > 0].reset_index(drop=True)
    raw = df[[f"r{i}" for i in range(RAW_LEN)]].to_numpy(np.float32)
    return df, raw


def build_features(raw: np.ndarray, n_hands: np.ndarray, aspect: np.ndarray, flip: bool = False):
    rows = []
    for r, n, a in zip(raw, n_hands, aspect):
        if flip:
            r = flip_raw(r, int(n))
        rows.append(features(r, int(n), float(a)))
    return np.stack(rows)


def split_plan(groups: pd.Series, seed: int = 0):
    """Leave-one-signer-group-out when groups are known; else one random split."""
    known = sorted(g for g in groups.unique() if g != "unknown")
    if len(known) >= 2:
        return "leave-one-group-out", [(g, (groups != g).to_numpy(), (groups == g).to_numpy()) for g in known]
    rng = np.random.default_rng(seed)
    test = rng.random(len(groups)) < 0.2
    return "random 80/20 (no signer groups found)", [("random", ~test, test)]
