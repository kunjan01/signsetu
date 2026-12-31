"""Export the trained model to docs/model.json for the browser version (GitHub Pages).

Also copies data/vocab.json, phrases.json and names.json into docs/.

Usage:
    python training/export_web_model.py                       # models/isl_alphabet.joblib
    python training/export_web_model.py --model models/isl_alphabet_torch.joblib

Works for the scikit-learn MLP and the PyTorch MLP bundles. A Random Forest can't be
exported this way; train with --ship mlp if the forest scored best.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=ROOT / "models" / "isl_alphabet.joblib", type=Path)
    ap.add_argument("--out", default=ROOT / "docs" / "model.json", type=Path)
    ap.add_argument("--note", default="", help="short note shown in model.json, such as the dataset")
    args = ap.parse_args()

    b = joblib.load(args.model)
    m = b["model"]
    if isinstance(m, dict) and m.get("kind") == "numpy_mlp":  # PyTorch export: weights are (out, in)
        mean, scale = np.asarray(m["mean"]), np.asarray(m["std"])
        weights = [np.asarray(w).T for w in m["weights"]]
        biases = [np.asarray(v) for v in m["biases"]]
        labels = list(b["labels"])
    elif hasattr(m, "steps") and type(m.steps[-1][1]).__name__ == "MLPClassifier":
        sc, mlp = m.steps[0][1], m.steps[-1][1]
        if mlp.activation != "relu":
            sys.exit("Only relu MLPs are supported.")
        mean, scale, weights, biases = sc.mean_, sc.scale_, mlp.coefs_, mlp.intercepts_
        labels = [str(c) for c in mlp.classes_]
    else:
        sys.exit(f"Can't export a {b.get('model_type')} model to the browser. Retrain with --ship mlp.")

    out = {"feature_version": b["feature_version"], "labels": labels,
           "mean": np.round(mean, 6).tolist(), "scale": np.round(scale, 6).tolist(),
           "weights": [np.round(w, 6).tolist() for w in weights],
           "biases": [np.round(v, 6).tolist() for v in biases],
           "trained": b.get("trained"), "model_type": b.get("model_type"), "note": args.note}
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"Wrote {args.out} ({args.out.stat().st_size // 1024} KB, {len(labels)} signs).")
    for name in ("vocab.json", "phrases.json", "names.json"):  # keep the browser's word lists in step
        shutil.copyfile(ROOT / "data" / name, args.out.parent / name)


if __name__ == "__main__":
    main()
