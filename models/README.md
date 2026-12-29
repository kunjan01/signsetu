# models/

- `isl_alphabet.joblib`: the classifier the app loads (under 1 MB). It is not committed: make it
  with `training/train_alphabet.py` on the Mendeley dataset (see the main README).
- `hand_landmarker.task`: Google MediaPipe's hand model. Downloaded automatically on first run
  and kept out of Git.
