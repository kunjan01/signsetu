"""SignSetu: Indian Sign Language letters and numbers -> text, Hindi, Gujarati and speech.

Run locally with `python app.py`; this is also the Hugging Face Space entry point.
"""
from __future__ import annotations

import atexit
import os

import gradio as gr
import numpy as np

from src.classifier import DEFAULT_BUNDLE, SignClassifier
from src.landmarks import HandTracker, draw_hands, features, raw_record
from src.smoother import LetterSmoother, WordBuilder
from src.speak import speak
from src.translate import translate_text

TRACKER = HandTracker(num_hands=2)
atexit.register(TRACKER.close)
try:
    CLF = SignClassifier.load(os.environ.get("SIGNSETU_MODEL", DEFAULT_BUNDLE))
    MODEL_NOTE = ""
except FileNotFoundError:
    CLF = None
    MODEL_NOTE = ("No trained model found in models/. Run training/extract_alphabet.py and "
                  "training/train_alphabet.py first (see README).")


class Session:
    def __init__(self):
        self.smoother = LetterSmoother(window=8, min_conf=0.6)
        self.words = WordBuilder()


def classify_frame(rgb: np.ndarray):
    """Detect hands, draw them, and return (annotated frame, top predictions)."""
    hands = TRACKER.detect(rgb)
    annotated = draw_hands(rgb, hands)
    if not hands or CLF is None:
        return annotated, []
    raw, n = raw_record(hands)
    h, w = rgb.shape[:2]
    return annotated, CLF.predict(features(raw, n, w / h), top_k=3)


def outputs_for(sess: Session, status: str):
    tr = translate_text(sess.words.text)
    return status, sess.words.text, tr["hi"], tr["gu"]


def on_frame(frame, sess: Session, hold: int):
    if sess is None:
        sess = Session()
    if frame is None:
        return None, sess, *outputs_for(sess, "Waiting for the webcam")
    sess.smoother.window = int(hold)
    annotated, preds = classify_frame(frame)
    if CLF is None:
        status = MODEL_NOTE
    elif not preds:
        sess.smoother.update(None)
        status = "No hand in view"
    else:
        label, conf = preds[0]
        accepted = sess.smoother.update(label, conf)
        if accepted:
            sess.words.add(accepted)
        bar = "█" * int(sess.smoother.progress * 10)
        status = f"{label}  {conf:.0%}  {bar:<10}" + ("  ✓ added" if accepted else "")
    return annotated, sess, *outputs_for(sess, status)


def on_photo(image):
    if image is None:
        return None, ""
    if CLF is None:
        return image, MODEL_NOTE
    annotated, preds = classify_frame(image)
    if not preds:
        return annotated, "No hand found in this photo."
    return annotated, "\n".join(f"{lab}: {p:.0%}" for lab, p in preds)


def edit(action):
    def fn(sess: Session):
        sess = sess or Session()
        getattr(sess.words, action)()
        if action == "clear":
            sess.smoother.reset()
        tr = translate_text(sess.words.text)
        return sess, sess.words.text, tr["hi"], tr["gu"]
    return fn


def say(text, lang):
    try:
        return speak(text, lang), ""
    except Exception as e:  # gTTS needs internet
        return None, f"Speech failed: {e}"


INTRO = """# SignSetu: Indian Sign Language to Hindi and Gujarati
Fingerspell ISL letters (A to Z) and numbers (0 to 9) at your webcam. Hold each sign steady until the bar fills.
To repeat a letter, drop your hands for a moment between the two signs. Use **Space** to finish a word.
This is a student project for static letters and numbers only. It is not a replacement for an interpreter."""

with gr.Blocks(title="SignSetu") as demo:
    gr.Markdown(INTRO)
    if MODEL_NOTE:
        gr.Markdown(f"**{MODEL_NOTE}**")
    sess = gr.State(Session)
    with gr.Tab("Live webcam"):
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, label="Webcam", type="numpy")
            view = gr.Image(label="What the model sees", interactive=False)
        status = gr.Textbox(label="Current sign", interactive=False)
        hold = gr.Slider(4, 15, value=8, step=1, label="Frames to hold a sign (higher is steadier, slower)")
        text = gr.Textbox(label="English", interactive=False)
        with gr.Row():
            b_space = gr.Button("Space")
            b_back = gr.Button("Backspace")
            b_clear = gr.Button("Clear", variant="stop")
        with gr.Row():
            hi = gr.Textbox(label="Hindi", interactive=False)
            gu = gr.Textbox(label="Gujarati", interactive=False)
        with gr.Row():
            b_say_hi = gr.Button("Speak Hindi")
            b_say_gu = gr.Button("Speak Gujarati")
        audio = gr.Audio(label="Speech", autoplay=True, interactive=False)
        speech_err = gr.Markdown()

        cam.stream(on_frame, [cam, sess, hold], [view, sess, status, text, hi, gu],
                   stream_every=0.12, concurrency_limit=8)
        for btn, action in ((b_space, "space"), (b_back, "backspace"), (b_clear, "clear")):
            btn.click(edit(action), [sess], [sess, text, hi, gu])
        b_say_hi.click(lambda t: say(t, "hi"), [hi], [audio, speech_err])
        b_say_gu.click(lambda t: say(t, "gu"), [gu], [audio, speech_err])

    with gr.Tab("Try a photo"):
        with gr.Row():
            photo = gr.Image(sources=["upload", "webcam"], label="Photo of one sign", type="numpy")
            photo_view = gr.Image(label="Hands found", interactive=False)
        photo_pred = gr.Textbox(label="Top guesses", lines=3, interactive=False)
        photo.change(on_photo, [photo], [photo_view, photo_pred])

    gr.Markdown("Data: *Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels "
                "and Numerals* (Mendeley Data, CC BY 4.0). Hand tracking: Google MediaPipe. Speech: gTTS.")

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"))
