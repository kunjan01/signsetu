"""The browser version (docs/core.js) must match the Python app on the same inputs."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.landmarks import features
from src.smoother import LetterSmoother
from src.translate import apply_suggestion, suggest, translate_text

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _hands(seed, n):
    rng = np.random.default_rng(seed)
    return [rng.uniform(0.1, 0.9, (21, 3)).astype(np.float32) * [1, 1, 0.1] for _ in range(n)]


def test_js_matches_python(tmp_path):
    cases, py_feats = [], []
    for seed in range(12):
        hands = _hands(seed, 1 + seed % 2)
        aspect = [1.0, 4 / 3, 0.6][seed % 3]
        raw = np.zeros(126, np.float32)
        for i, h in enumerate(hands):
            raw[i * 63:(i + 1) * 63] = h.reshape(-1)
        py_feats.append(features(raw, len(hands), aspect))
        cases.append({"aspect": aspect, "hands": [[{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}
                                                    for p in h] for h in hands]})
    texts = ["HELLO KUNJAN 12", "PRIYA", "C8L", "VIKRAM SHARMA", "THANK YOU", "MY NAME IS KUNJAN MAMTORA",
             "RAHUL", "AMBIKA MAMTA", "HELLO TH", "KU", "I AM DEAF", "GOOD MORNING SIR", "ANAND ",
             "MY NAME IS KUNJAN THANK YOU", "WHERE IS HOSPITAL", "WHERE IS THE TOILET", "I NEED WATER AND FOOD",
             "RAJKOT JAMNAGAR", "I LIVE IN VADODARA", "MY NAME IS KUNJAN HELLO", "I NEED", "THE", "I AM HAPPY",
             "CALL MOM", "HELLO MY NAME IS RAJ", "RAJ", "MY NAME IS KUNJAN I AM DEAF", "WHERE IS MY BAG",
             "MY NAME IS THE", "A", "IS", "PLEASE HELP ME", "I LIKE MY MOTHER", "THIS IS MY FRIEND", "5 RUPEES",
             "I NEED A DOCTOR", "MY MOTHER IS SICK", "SU", "RA"]
    rng = np.random.default_rng(3)
    frames = [[[str(rng.choice(["A", "B", "C"])) if rng.random() > 0.15 else None, float(rng.random())]
               for _ in range(60)] for _ in range(5)]
    frames.append([["B", 0.9]] * 5 + [["B", 0.2], ["R", 0.9]] + [["B", 0.9]] * 4 + [[None, 1]] * 4 + [["B", 0.9]] * 9)
    f = tmp_path / "cases.json"
    f.write_text(json.dumps({"hands": cases, "texts": texts, "frames": frames}))
    out = json.loads(subprocess.run(["node", str(ROOT / "tests" / "web_parity.mjs"), str(f)],
                                    capture_output=True, text=True, check=True).stdout)
    assert np.allclose(np.array(out["features"]), np.stack(py_feats), atol=1e-4)
    for t, js, sug, app in zip(texts, out["text"], out["suggest"], out["apply"]):
        py = translate_text(t)
        assert (js["hi"], js["gu"]) == (py["hi"], py["gu"]), t
        assert sug == suggest(t), t
        assert app == apply_suggestion(t, "WORD"), t
    from src.translate import devanagari_to_gujarati
    for js_back, t in zip(out["back"], texts):  # Gujarati -> Devanagari for the Hindi voice round-trips
        assert devanagari_to_gujarati(js_back) == translate_text(t)["gu"], t
    for fr, js in zip(frames, out["smooth"]):
        s = LetterSmoother(need=9, window=12)
        assert js == [s.update(l, c) for l, c in fr]

    for name in ("vocab.json", "names.json", "phrases.json"):
        assert (ROOT / "docs" / name).read_bytes() == (ROOT / "data" / name).read_bytes(), name

    model_path = ROOT / "models" / "isl_alphabet.joblib"
    if model_path.exists():
        from src.classifier import SignClassifier
        clf = SignClassifier.load(model_path)
        for feat, (label, _) in zip(py_feats, out["preds"]):
            assert clf.predict(feat, 1)[0][0] == label
