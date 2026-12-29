# Results (2026-12-29)

Split: held-out blocks of the same signers (demo only, not unseen signers). Images with a hand found: 42153.

| Model | Accuracy | Macro F1 |
|---|---|---|
| RF | 98.7% | 0.986 |
| MLP (shipped) | 98.9% | 0.988 |

Per test group:

| Model | Test group | Images | Accuracy |
|---|---|---|---|
| RF | block0 | 8289 | 98.1% |
| RF | block1 | 8418 | 99.0% |
| RF | block2 | 8503 | 99.9% |
| RF | block3 | 8541 | 99.7% |
| RF | block4 | 8402 | 96.8% |
| MLP | block0 | 8289 | 97.8% |
| MLP | block1 | 8418 | 99.2% |
| MLP | block2 | 8503 | 99.9% |
| MLP | block3 | 8541 | 99.9% |
| MLP | block4 | 8402 | 97.6% |

Weakest signs: 9 (85%), C (94%), V (94%), Q (97%), S (97%), O (98%)

![Confusion matrix](confusion_matrix.png)
