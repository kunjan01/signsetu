"""Load a trained SignSetu model bundle and predict letters from features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .landmarks import FEATURE_VERSION

DEFAULT_BUNDLE = Path(__file__).resolve().parent.parent / "models" / "isl_alphabet.joblib"


class NumpyMLP:
    """Forward pass for a PyTorch MLP exported as numpy arrays (no torch needed)."""

    def __init__(self, mean, std, weights, biases):
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.weights = [np.asarray(w) for w in weights]
        self.biases = [np.asarray(b) for b in biases]

    def predict_proba(self, X):
        h = (np.asarray(X, dtype=np.float32) - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(axis=1, keepdims=True)


class SignClassifier:
    def __init__(self, bundle: dict):
        if bundle.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                f"Model was trained with feature version {bundle.get('feature_version')}, "
                f"but this code uses version {FEATURE_VERSION}. Retrain the model."
            )
        self.labels: list[str] = list(bundle["labels"])
        self.model_type: str = bundle.get("model_type", "?")
        self.metrics: dict = bundle.get("metrics", {})
        model = bundle["model"]
        if isinstance(model, dict) and model.get("kind") == "numpy_mlp":
            model = NumpyMLP(model["mean"], model["std"], model["weights"], model["biases"])
        self.model = model

    @classmethod
    def load(cls, path: Path | str = DEFAULT_BUNDLE) -> "SignClassifier":
        return cls(joblib.load(path))

    def predict(self, feat: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        proba = self.model.predict_proba(feat.reshape(1, -1))[0]
        order = np.argsort(proba)[::-1][:top_k]
        return [(self.labels[i], float(proba[i])) for i in order]
