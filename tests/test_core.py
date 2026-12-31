import numpy as np
import pytest

from src.landmarks import FEATURE_LEN, RAW_LEN, Hand, features, flip_raw, raw_record
from src.smoother import LetterSmoother, WordBuilder
from src.translate import (apply_suggestion, devanagari_to_gujarati, suggest, transliterate_devanagari,
                           translate_text)


def _hand(offset=0.0, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.normal(0, 0.05, (21, 3)).astype(np.float32) * scale
    pts[:, 0] += 0.5 + offset
    pts[:, 1] += 0.5
    return Hand(pts, "Right", 0.9)


def test_features_shape_and_missing_hand():
    raw, n = raw_record([_hand()])
    f = features(raw, n)
    assert raw.shape == (RAW_LEN,) and n == 1 and f.shape == (FEATURE_LEN,)
    assert np.all(f[63:126] == 0) and f[126] == 1 and f[127] == 0


def test_features_ignore_position_and_scale():
    a = features(*raw_record([_hand(0.0, 1.0)]))
    b = features(*raw_record([_hand(0.2, 2.0)]))
    assert np.allclose(a, b, atol=1e-4)


def test_two_hands_order_does_not_matter():
    h1, h2 = _hand(-0.2, seed=1), _hand(0.2, seed=2)
    assert np.allclose(features(*raw_record([h1, h2])), features(*raw_record([h2, h1])))


def test_flip_twice_is_identity():
    raw, n = raw_record([_hand(-0.2, seed=1), _hand(0.2, seed=2)])
    assert np.allclose(flip_raw(flip_raw(raw, n), n), raw)


def test_smoother_majority_and_release():
    s = LetterSmoother(need=3, window=4, min_conf=0.5, release_frames=2)
    got = [s.update("A", 0.9) for _ in range(5)]
    assert got == [None, None, "A", None, None]
    assert s.update("A", 0.9) is None            # still held: no double letter
    s.update(None); s.update(None)                # hands drop
    assert [s.update("A", 0.9) for _ in range(3)][-1] == "A"


def test_smoother_survives_one_bad_frame():
    s = LetterSmoother(need=9, window=12)
    frames = [("B", 0.9)] * 5 + [("B", 0.2)] + [("R", 0.9)] + [("B", 0.9)] * 4
    got = [s.update(l, c) for l, c in frames]
    assert got[-1] == "B" and got.count("B") == 1   # 9 good B frames out of the last 11


def test_word_builder():
    w = WordBuilder()
    for c in "HI":
        w.add(c)
    w.space(); w.space(); w.add("5"); w.backspace()
    assert w.text == "HI "


@pytest.mark.parametrize("word,hi", [("kunjan", "कुंजन"), ("priya", "प्रिया"), ("amit", "अमित"),
                                     ("vikram", "विक्रम"), ("mamtora", "ममतोरा"), ("sampat", "संपत")])
def test_transliteration(word, hi):
    assert transliterate_devanagari(word) == hi


def test_gujarati_shift():
    assert devanagari_to_gujarati("कुंजन") == "કુંજન"


def test_translate_text():
    r = translate_text("HELLO KUNJAN 12")
    assert r["hi"] == "नमस्ते कुंजन १२"
    assert r["gu"] == "નમસ્તે કુંજન ૧૨"
    assert [d["how"] for d in r["details"]] == ["word list", "name list", "number"]


def test_names_and_phrases():
    assert translate_text("RAHUL")["hi"] == "राहुल"
    assert translate_text("MAMTORA")["gu"] == "મમતોરા"
    r = translate_text("THANK YOU")
    assert (r["hi"], r["gu"]) == ("धन्यवाद", "આભાર")
    r = translate_text("MY NAME IS KUNJAN MAMTORA")
    assert (r["hi"], r["gu"]) == ("मेरा नाम कुंजन ममतोरा है", "મારું નામ કુંજન મમતોરા છે")
    assert translate_text("GOOD MORNING")["hi"] == "सुप्रभात"


@pytest.mark.parametrize("text,hi,gu", [
    ("MY NAME IS KUNJAN THANK YOU", "मेरा नाम कुंजन है धन्यवाद", "મારું નામ કુંજન છે આભાર"),
    ("WHERE IS HOSPITAL", "अस्पताल कहाँ है", "હોસ્પિટલ ક્યાં છે"),
    ("WHERE IS THE TOILET", "शौचालय कहाँ है", "શૌચાલય ક્યાં છે"),
    ("I NEED WATER", "मुझे पानी चाहिए", "મને પાણી જોઈએ છે"),
    ("RAJKOT", "राजकोट", "રાજકોટ"),
    ("JAMNAGAR", "जामनगर", "જામનગર"),
    ("I AM HAPPY", "मैं खुश हूँ", "હું ખુશ છું"),
    ("MY NAME IS KUNJAN I AM DEAF", "मेरा नाम कुंजन है मैं बधिर हूँ", "મારું નામ કુંજન છે હું બધિર છું"),
    ("THIS IS MY FRIEND", "यह मेरा दोस्त है", "આ મારો મિત્ર છે"),
    ("PLEASE HELP ME", "कृपया मेरी मदद करें", "કૃપા કરીને મારી મદદ કરો"),
    ("A", "अ", "અ"),
])
def test_sentences(text, hi, gu):
    r = translate_text(text)
    assert (r["hi"], r["gu"]) == (hi, gu)


def test_suggestions():
    assert suggest("HELLO TH")[0] == "THANKS"
    assert "KUNJAN" in suggest("KUN")
    assert suggest("HELLO ") == [] and suggest("") == []
    assert apply_suggestion("HELLO TH", "THANKS") == "HELLO THANKS "


def test_mixed_letters_and_digits():
    r = translate_text("C8L")
    assert r["hi"] == "क८ल" and r["gu"] == "ક૮લ"
