"""Train the ISL alphabet and number classifier on extracted landmarks.

Usage:
    python training/train_alphabet.py --csv data/landmarks_alphabet.csv

Scores models on signers they have not seen (leave one signer group out:
train on two of kids/teens/adults, test on the third), then trains the shipped
model on all data. Writes models/isl_alphabet.joblib and reports/results.md,
reports/results.json and reports/confusion_matrix.png.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ROOT, build_features, load_landmarks, split_plan

from src.landmarks import FEATURE_VERSION


def make_model(kind: str, seed: int):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=256,
                      learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                      n_iter_no_change=6, random_state=seed),
    )


def fit(kind, X, Xf, y, seed):
    """Train on the features plus their mirror images."""
    m = make_model(kind, seed)
    m.fit(np.vstack([X, Xf]), np.concatenate([y, y]))
    return m


def plot_confusion(cm, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=ROOT / "data" / "landmarks_alphabet.csv", type=Path)
    ap.add_argument("--models", default="rf,mlp", help="comma list of rf, mlp")
    ap.add_argument("--ship", default="best", choices=["best", "rf", "mlp"])
    ap.add_argument("--out", default=ROOT / "models" / "isl_alphabet.joblib", type=Path)
    ap.add_argument("--reports", default=ROOT / "reports", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df, raw = load_landmarks(args.csv)
    n, a = df["n_hands"].to_numpy(), df["aspect"].to_numpy()
    X = build_features(raw, n, a)
    Xf = build_features(raw, n, a, flip=True)
    y = df["label"].to_numpy()
    labels = sorted(np.unique(y), key=lambda s: (not s.isdigit(), s))
    print(f"{len(df)} images with hands, {len(labels)} labels, groups: {df['group'].value_counts().to_dict()}")

    plan, folds = split_plan(df["group"], args.seed)
    if any(str(g).startswith("block") for g in df["group"].unique()):
        plan = "held-out blocks of the same signers (demo only, not unseen signers)"
    elif plan == "leave-one-group-out":
        plan = "leave one signer group out (unseen signers)"
    kinds = [k.strip() for k in args.models.split(",") if k.strip()]
    results = {}
    for kind in kinds:
        fold_rows, y_true, y_pred = [], [], []
        for name, tr, te in folds:
            t0 = time.time()
            m = fit(kind, X[tr], Xf[tr], y[tr], args.seed)
            p = m.predict(X[te])
            acc = accuracy_score(y[te], p)
            f1 = f1_score(y[te], p, average="macro")
            fold_rows.append({"test_group": name, "n_test": int(te.sum()), "accuracy": acc, "macro_f1": f1})
            y_true.append(y[te]); y_pred.append(p)
            print(f"  {kind}: test on {name}: accuracy {acc:.3f}, macro F1 {f1:.3f} ({time.time() - t0:.0f}s)")
        yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
        results[kind] = {
            "folds": fold_rows,
            "accuracy": float(np.mean([r["accuracy"] for r in fold_rows])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in fold_rows])),
            "cm": confusion_matrix(yt, yp, labels=labels),
        }

    ship = args.ship if args.ship != "best" else max(results, key=lambda k: results[k]["accuracy"])
    print(f"Training the shipped {ship} model on all data...")
    final = fit(ship, X, Xf, y, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metrics = {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"], "folds": v["folds"]} for k, v in results.items()}
    bundle = {"model": final, "labels": list(final.classes_), "feature_version": FEATURE_VERSION,
              "model_type": ship, "split": plan, "metrics": metrics, "trained": str(date.today()),
              "n_images": int(len(df))}
    joblib.dump(bundle, args.out, compress=3)
    size_mb = args.out.stat().st_size / 1e6
    print(f"Saved {args.out} ({size_mb:.1f} MB)")
    if size_mb > 90:
        print("That file is too big for GitHub (100 MB limit). Use --ship mlp.")

    # Reports
    args.reports.mkdir(parents=True, exist_ok=True)
    cm = results[ship]["cm"]
    per_class = {lab: float(cm[i, i] / max(cm[i].sum(), 1)) for i, lab in enumerate(labels)}
    plot_confusion(cm, labels, args.reports / "confusion_matrix.png",
                   f"{ship.upper()}: {plan}")
    json.dump({"split": plan, "shipped": ship, "metrics": metrics, "per_class_accuracy": per_class,
               "n_images": int(len(df)), "labels": labels},
              open(args.reports / "results.json", "w"), indent=2)
    lines = [f"# Results ({date.today()})", "", f"Split: {plan}. Images with a hand found: {len(df)}.", "",
             "| Model | Accuracy | Macro F1 |", "|---|---|---|"]
    for k, v in results.items():
        lines.append(f"| {k.upper()}{' (shipped)' if k == ship else ''} | {v['accuracy']:.1%} | {v['macro_f1']:.3f} |")
    lines += ["", "Per test group:", "", "| Model | Test group | Images | Accuracy |", "|---|---|---|---|"]
    for k, v in results.items():
        for r in v["folds"]:
            lines.append(f"| {k.upper()} | {r['test_group']} | {r['n_test']} | {r['accuracy']:.1%} |")
    weakest = sorted(per_class.items(), key=lambda kv: kv[1])[:6]
    lines += ["", "Weakest signs: " + ", ".join(f"{l} ({s:.0%})" for l, s in weakest), "",
              "![Confusion matrix](confusion_matrix.png)", ""]
    (args.reports / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
