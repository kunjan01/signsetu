"""English text from fingerspelling -> Hindi and Gujarati.

Order of preference for each word:
1. Numbers: written with Devanagari / Gujarati digits.
2. The hand-checked lookup table in data/vocab.json.
3. Optional IndicTrans2 (set SIGNSETU_INDICTRANS=1; needs the model's terms
   accepted on Hugging Face and the extra packages in requirements-indictrans.txt).
4. Rule-based transliteration, which suits names ("KUNJAN" -> कुंजन / કુંજન).
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

VOCAB_PATH = Path(__file__).resolve().parent.parent / "data" / "vocab.json"

# --- Transliteration (Roman -> Devanagari; Gujarati by Unicode block shift) ---
_CONSONANTS = [
    ("ksh", "क्ष"), ("chh", "छ"), ("shr", "श्र"), ("gy", "ज्ञ"),
    ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"), ("th", "थ"),
    ("dh", "ध"), ("ph", "फ"), ("bh", "भ"), ("sh", "श"),
    ("k", "क"), ("g", "ग"), ("c", "क"), ("j", "ज"), ("t", "त"), ("d", "द"),
    ("n", "न"), ("p", "प"), ("f", "फ"), ("b", "ब"), ("m", "म"), ("y", "य"),
    ("r", "र"), ("l", "ल"), ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"),
    ("z", "ज"), ("q", "क"), ("x", "क्स"),
]
# (roman, independent form, vowel sign)
_VOWELS = [
    ("aa", "आ", "ा"), ("ai", "ऐ", "ै"), ("au", "औ", "ौ"), ("ee", "ई", "ी"),
    ("ii", "ई", "ी"), ("oo", "ऊ", "ू"), ("uu", "ऊ", "ू"),
    ("a", "अ", ""), ("i", "इ", "ि"), ("u", "उ", "ु"), ("e", "ए", "े"), ("o", "ओ", "ो"),
]
_VIRAMA = "्"
_ANUSVARA = "ं"


def _match(word: str, i: int, table):
    for item in table:
        if word.startswith(item[0], i):
            return item
    return None


def transliterate_devanagari(word: str) -> str:
    word = re.sub(r"[^a-z]", "", word.lower())
    out, i, prev_consonant = [], 0, False
    while i < len(word):
        v = _match(word, i, _VOWELS)
        if v:
            sign = v[2]
            # a word-final "a" is usually long in romanised names: priya -> प्रिया
            if v[0] == "a" and i == len(word) - 1 and i > 0:
                sign = "ा"
            out.append(sign if prev_consonant else v[1])
            prev_consonant = False
            i += len(v[0])
            continue
        c = _match(word, i, _CONSONANTS)
        nxt = i + len(c[0])
        # n or m before another consonant becomes a nasal dot: kunjan -> कुंजन
        if c[0] in ("n", "m") and out and not prev_consonant and nxt < len(word) \
                and _match(word, nxt, _CONSONANTS) and not _match(word, nxt, _VOWELS):
            out.append(_ANUSVARA)
            i = nxt
            continue
        if prev_consonant:
            out.append(_VIRAMA)
        out.append(c[1])
        prev_consonant = True
        i = nxt
    return "".join(out)  # a final consonant keeps its silent "a", as in Hindi


def devanagari_to_gujarati(text: str) -> str:
    """Gujarati's Unicode block mirrors Devanagari's at an offset of 0x180."""
    out = []
    for ch in text:
        cp = ord(ch)
        out.append(chr(cp + 0x180) if 0x0901 <= cp <= 0x096F else ch)
    return "".join(out)


_DEV_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
_GUJ_DIGITS = str.maketrans("0123456789", "૦૧૨૩૪૫૬૭૮૯")


@lru_cache(maxsize=1)
def load_vocab() -> dict:
    data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    return {k.lower(): v for k, v in data.items() if not k.startswith("_")}


_indictrans = None


def _indictrans_translate(word: str) -> tuple[str, str] | None:
    """Optional model translation. Returns None when it is switched off or fails."""
    global _indictrans
    if os.environ.get("SIGNSETU_INDICTRANS") != "1":
        return None
    try:
        if _indictrans is None:
            from .indictrans import IndicTranslator  # heavy import, only on demand
            _indictrans = IndicTranslator()
        return _indictrans.translate(word)
    except Exception:
        return None


def translate_word(word: str) -> dict:
    w = word.strip().lower()
    if not w:
        return {"en": "", "hi": "", "gu": "", "how": ""}
    if w.isdigit():
        return {"en": w, "hi": w.translate(_DEV_DIGITS), "gu": w.translate(_GUJ_DIGITS), "how": "number"}
    vocab = load_vocab()
    if w in vocab:
        return {"en": w, "hi": vocab[w]["hi"], "gu": vocab[w]["gu"], "how": "word list"}
    model = _indictrans_translate(w)
    if model:
        return {"en": w, "hi": model[0], "gu": model[1], "how": "IndicTrans2"}
    hi = transliterate_devanagari(w)
    return {"en": w, "hi": hi, "gu": devanagari_to_gujarati(hi), "how": "transliterated"}


def _pieces(token: str) -> list[str]:
    """Split a token like "A4B" into letter and digit runs: ["A", "4", "B"]."""
    return re.findall(r"[A-Za-z]+|[0-9]+", token) or [token]


def translate_text(text: str) -> dict:
    """Translate each space-separated word and join the results."""
    parts = []
    for token in text.split():
        pieces = [translate_word(p) for p in _pieces(token)]
        if len(pieces) == 1:
            parts.append(pieces[0])
        else:
            parts.append({"en": token, "hi": "".join(p["hi"] for p in pieces),
                          "gu": "".join(p["gu"] for p in pieces), "how": "mixed"})
    return {
        "hi": " ".join(p["hi"] for p in parts),
        "gu": " ".join(p["gu"] for p in parts),
        "details": parts,
    }
