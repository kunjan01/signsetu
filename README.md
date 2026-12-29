---
title: SignSetu
emoji: 🤟
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.13"
app_file: app.py
pinned: false
license: mit
short_description: Indian Sign Language letters and numbers to Hindi and Gujarati
---

# SignSetu: Indian Sign Language to Hindi and Gujarati

Fingerspell Indian Sign Language (ISL) letters and numbers at a webcam and SignSetu
writes them out in English, Hindi and Gujarati, and reads them aloud. *Setu* means bridge.

**Live demo:** [kunjan01.github.io/signsetu](https://kunjan01.github.io/signsetu/), free and
in your browser. No video leaves your device. It currently runs the demo model (see Results).

![SignSetu demo](assets/demo.gif) <!-- TODO: record a 30 to 45 second GIF and save it as assets/demo.gif -->

## Why it matters

India has a large deaf community and very few interpreters, and most sign language tools are
built for American Sign Language. ISL is different: many of its letters use **two hands**, so
one-hand ASL models do not carry over. SignSetu is a small, working step: static ISL letters and
numbers, with output in the languages people around Gujarat actually read.

## How it works

```
webcam frame ─► MediaPipe Hand Landmarker ─► 2 hands × 21 points × (x, y, z)
            ─► normalise (wrist-relative, hand-size scaled, mirror-proof)
            ─► classifier (MLP / Random Forest) ─► smoother (hold ~8 frames)
            ─► word builder ─► Hindi + Gujarati text ─► gTTS speech
```

1. The browser streams webcam frames to the app (Gradio).
2. MediaPipe finds up to two hands and returns 21 3D landmarks per hand.
3. Landmarks become a 132-number feature vector: each hand relative to its wrist and divided
   by its size, hands ordered left to right in the image, plus where the second hand sits relative
   to the first. Training adds a mirrored copy of every sample, so left-handed signers work too.
4. A classifier predicts the sign. A smoother accepts a letter only after it holds steady for
   about 8 frames, so letters do not flicker. To repeat a letter, drop your hands briefly.
5. Letters build up into words; **Space** ends a word.
6. Each word goes to Hindi and Gujarati: numbers as Devanagari / Gujarati digits, common words
   from a hand-checked table (`data/vocab.json`), and anything else (usually a name) by
   rule-based transliteration, so `KUNJAN` becomes कुंजन / કુંજન. gTTS speaks the result.

## Results

Scores are on **signers the model never saw**: train on two of the dataset's age groups
(kids, teenagers, adults), test on the third, and average. A random split would put the same
people in train and test and overstate accuracy.

| Model | Accuracy on unseen signers | Macro F1 |
|---|---|---|
| Random Forest (baseline) | _fill in from reports/results.md_ | |
| MLP (shipped) | _fill in_ | |
| PyTorch MLP | _fill in from reports/results_torch.json_ | |
| Own webcam test (me + friends) | _fill in_ | |

**Demo model (used by the live demo):** before the Mendeley retrain, a demo MLP was trained on a Hugging Face upload of a 35-sign ISL set (1 to 9 and A to Z, 42,745 images at
128 × 128; hands found in 98.6%). That set names no signers, so it was scored by holding out one of
five blocks of each sign's images at a time: **98.9% (MLP) and 98.7% (Random Forest)**, weakest
signs 9 (85%), C, V (94%). Expect much lower on new people, backgrounds and lighting. **This is a
demo score only; do not quote it on a resume.** Details: `reports/demo/`. The demo set has no 0.

Confusion matrix: `reports/confusion_matrix.png` (written by the training script).
Weakest signs: _fill in_; letters where the hands touch or cross are the hard ones, because
MediaPipe loses track of overlapping hands.

## Run it locally

```bash
git clone https://github.com/kunjan01/signsetu && cd signsetu
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && python app.py      # opens http://127.0.0.1:7860
```

The trained model file (`models/isl_alphabet.joblib`) is not in this repo. Train it first (next
section), or the app opens with a note that no model was found. Only the browser version's copy
of the demo model is committed, as `docs/model.json`.

On Linux, MediaPipe also needs `sudo apt install libgl1 libegl1 libgles2` (the Space installs
these from `packages.txt`). The app downloads MediaPipe's hand model (about 8 MB) on first run.

## Train the model yourself

You need Python 3.11 or newer and about 8 GB of free disk.

1. **Get the images.** Open the dataset on [Mendeley Data](https://data.mendeley.com/datasets/7tsw22y96w),
   click **Download All** (about 6.6 GB) and unzip it, for example to `C:\datasets\isl_static`
   or `~/datasets/isl_static`. Inside are `Kids`, `Teenagers` and `Adults` folders.
2. **Install** (in the `signsetu` folder):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
   pip install -r requirements-train.txt
   ```
3. **Extract hand landmarks** (the slow step; it resumes if you stop it, and skips the Hindi vowel folders):
   ```bash
   python training/extract_alphabet.py --data-root C:\datasets\isl_static
   ```
   At the end, check that the signer groups line shows kids, teens and adults.
4. **Train and score:**
   ```bash
   python training/train_alphabet.py
   ```
   This writes `models/isl_alphabet.joblib` (the model the app loads) and `reports/results.md`.
5. **Try it:** `python app.py`, then open http://127.0.0.1:7860.

Optional extras:
- Quick check first: add `--sample 1000 --out data/sample.csv` to step 3 to see how often both hands are found.
- PyTorch version: `pip install torch`, then `python training/train_alphabet_torch.py`. To ship it,
  copy `models/isl_alphabet_torch.joblib` over `models/isl_alphabet.joblib`.
- Tests: `python -m pytest`.

## Browser version (GitHub Pages, free)

`docs/` is a static copy of the app that runs fully in the browser: MediaPipe's JavaScript
hand tracker, the same 132 features and the MLP forward pass (`docs/core.js`, checked against the
Python code by `tests/test_web_parity.py`), the same Hindi and Gujarati rules, and the browser's
own speech voices. GitHub Pages serves it from `main` / `docs`.

After you retrain, update it with:

```bash
python training/export_web_model.py --note "Mendeley ISL static set"
git add docs/model.json && git commit -m "Update browser model" && git push
```

## Deploy to Hugging Face Spaces (optional, paid for new accounts)

Since mid-2026 Hugging Face asks new free accounts to pay for PRO before they can host a Gradio
Space, so the live demo above uses GitHub Pages instead. If you have PRO or an older account:

1. Create a new Space at huggingface.co/new-space: SDK **Gradio**, hardware **CPU basic (free)**.
2. Push this repo to it, and add your trained `models/isl_alphabet.joblib` (under 1 MB) to the
   Space (it is git-ignored here, so use `git add -f` on the Space remote or upload it in the Space's Files tab):
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR_HF_USERNAME/signsetu
   git push space main
   ```
   The YAML block at the top of this README is the Space's config.
3. Free Spaces sleep when unused. Open it a few minutes before a demo.

If the webcam stream lags on the free CPU, the next step is
[FastRTC](https://huggingface.co/blog/fastrtc-cloudflare) with its free Cloudflare TURN relay.

## Project layout

```
signsetu/
├── app.py                      # Gradio app, also the Space entry point
├── requirements.txt            # app dependencies, pinned
├── requirements-train.txt      # + training and test tools
├── packages.txt                # system libraries for the Space
├── src/
│   ├── landmarks.py            # MediaPipe tracking, features, drawing
│   ├── classifier.py           # loads the model bundle
│   ├── smoother.py             # steady-letter filter and word builder
│   ├── translate.py            # lookup table, digits, transliteration
│   ├── indictrans.py           # optional IndicTrans2 (off by default)
│   └── speak.py                # gTTS wrapper
├── training/
│   ├── extract_alphabet.py     # images -> landmark CSV
│   ├── train_alphabet.py       # RF + MLP, unseen-signer scores, reports
│   ├── train_alphabet_torch.py # optional PyTorch MLP
│   ├── extract_parquet.py      # landmarks from the Hugging Face demo set
│   └── export_web_model.py     # model -> docs/model.json for the browser
├── docs/                       # browser version for GitHub Pages
├── models/                     # trained model bundle (hand model downloads here)
├── data/vocab.json             # English, Hindi, Gujarati word list
├── reports/                    # results.md, results.json, confusion_matrix.png
├── notebooks/                  # EDA and error analysis
└── tests/
```

## Datasets and credits

- Singh, A., Singh, S. K., Mittal, A., Gupta, B. B. (2022). *Static gestures of Indian Sign
  Language (ISL) for English Alphabet, Hindi Vowels and Numerals.* Mendeley Data, V1.
  [doi:10.17632/7tsw22y96w.1](https://doi.org/10.17632/7tsw22y96w.1). CC BY 4.0. The authors ask
  that it be used for research, so this project is free and non-commercial.
- Demo model only: [Hemg/Indian_sign_language_dataset](https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset)
  on Hugging Face. The upload states no source or licence, so replace the demo model with the
  Mendeley-trained one before you share the app widely.
- Hand tracking: Google MediaPipe Hand Landmarker (Apache 2.0).
- Speech: [gTTS](https://gtts.readthedocs.io/) (uses Google Translate's voice, so it needs internet).
- Optional translation: [IndicTrans2](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) by AI4Bharat.

The Hindi and Gujarati word list was written by hand and should be checked by a native speaker.

## Limits

- Static letters and numbers only. Signs with motion (such as J, H and Y) are recognised from
  their last frame, as the dataset captured them. Words and sentences are not supported yet.
- Overlapping or touching hands are hard for MediaPipe, so some two-handed letters are weaker.
- The dataset comes from a few regions; signs vary across India.
- This is a student project, not a replacement for a qualified ISL interpreter.

## Roadmap

- Milestone 2: about 50 isolated word signs from INCLUDE-50 with a GRU on landmark sequences.
- Run MediaPipe in the browser and export the model to ONNX for zero server lag.
- More signers, including recordings from the deaf community in Gujarat.

## Licence

Code: MIT (see `LICENSE`). Dataset and trained model: CC BY 4.0, research use, per the dataset.
