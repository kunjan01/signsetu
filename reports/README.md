- `demo/`: scores for the current demo model (Hugging Face set, held-out blocks of the same
  signer). Demo only, not for a resume.
- `training/train_alphabet.py` writes `results.md`, `results.json` and `confusion_matrix.png`
  here once you train on the Mendeley dataset; those are the scores on unseen signers.
