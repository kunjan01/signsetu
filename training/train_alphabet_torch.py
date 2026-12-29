"""Train a small PyTorch MLP on the same landmarks and export it for the app.

Usage:
    pip install torch
    python training/train_alphabet_torch.py --csv data/landmarks_alphabet.csv

Reports the same leave-one-signer-group-out score as train_alphabet.py, then
trains on all data and saves models/isl_alphabet_torch.joblib. The weights are
stored as numpy arrays, so the app (and the Hugging Face Space) does not need
torch. To ship it, copy or rename it to models/isl_alphabet.joblib.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score

from common import ROOT, build_features, load_landmarks, split_plan

from src.landmarks import FEATURE_LEN, FEATURE_VERSION


class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=(256, 128), dropout=0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def augment(x, noise):
    return x + noise * torch.randn_like(x)


def train(X, y, n_classes, epochs, seed, noise=0.02):
    torch.manual_seed(seed)
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    model = MLP(FEATURE_LEN, n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = loss_fn(model(augment(Xt[idx], noise)), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, mean, std


def predict(model, mean, std, X):
    with torch.no_grad():
        return model(torch.tensor((X - mean) / std, dtype=torch.float32)).argmax(1).numpy()


def export(model, mean, std):
    lin = [m for m in model.net if isinstance(m, nn.Linear)]
    return {"kind": "numpy_mlp", "mean": mean.astype(np.float32), "std": std.astype(np.float32),
            "weights": [l.weight.detach().numpy().copy() for l in lin],
            "biases": [l.bias.detach().numpy().copy() for l in lin]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=ROOT / "data" / "landmarks_alphabet.csv", type=Path)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default=ROOT / "models" / "isl_alphabet_torch.joblib", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df, raw = load_landmarks(args.csv)
    n, a = df["n_hands"].to_numpy(), df["aspect"].to_numpy()
    X = np.vstack([build_features(raw, n, a), build_features(raw, n, a, flip=True)])
    labels = sorted(df["label"].unique(), key=lambda s: (not s.isdigit(), s))
    lab_idx = {l: i for i, l in enumerate(labels)}
    y1 = df["label"].map(lab_idx).to_numpy()
    y = np.concatenate([y1, y1])
    groups = df["group"]

    plan, folds = split_plan(groups, args.seed)
    rows = []
    for name, tr, te in folds:
        tr2 = np.concatenate([tr, tr])
        model, mean, std = train(X[tr2], y[tr2], len(labels), args.epochs, args.seed)
        p = predict(model, mean, std, X[: len(df)][te])
        acc, f1 = accuracy_score(y1[te], p), f1_score(y1[te], p, average="macro")
        rows.append({"test_group": name, "n_test": int(te.sum()), "accuracy": acc, "macro_f1": f1})
        print(f"  torch MLP: test on {name}: accuracy {acc:.3f}, macro F1 {f1:.3f}")
    metrics = {"torch_mlp": {"accuracy": float(np.mean([r["accuracy"] for r in rows])),
                             "macro_f1": float(np.mean([r["macro_f1"] for r in rows])), "folds": rows}}
    model, mean, std = train(X, y, len(labels), args.epochs, args.seed)
    bundle = {"model": export(model, mean, std), "labels": labels, "feature_version": FEATURE_VERSION,
              "model_type": "torch_mlp", "split": plan, "metrics": metrics, "trained": str(date.today()),
              "n_images": int(len(df))}
    joblib.dump(bundle, args.out, compress=3)
    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump({"split": plan, "metrics": metrics}, open(ROOT / "reports" / "results_torch.json", "w"), indent=2)
    print(f"Mean accuracy on unseen groups: {metrics['torch_mlp']['accuracy']:.1%}. Saved {args.out}")


if __name__ == "__main__":
    main()
