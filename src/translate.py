"""English text from fingerspelling -> Hindi and Gujarati.

Text is first matched against phrases in data/phrases.json (longest first), so "THANK YOU"
becomes धन्यवाद / આભાર. A phrase can have a slot: "MY NAME IS KUNJAN" becomes मेरा नाम कुंजन है
({name}: names only) and "I NEED WATER" becomes मुझे पानी चाहिए ({}: the words up to the next
phrase). Glue words such as IS and THE are dropped when they stand alone.
Order of preference for each remaining word:
1. Numbers: written with Devanagari / Gujarati digits.
2. The word list in data/vocab.json, then the names in data/names.json.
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

DATA = Path(__file__).resolve().parent.parent / "data"
VOCAB_PATH = DATA / "vocab.json"
PHRASES_PATH = DATA / "phrases.json"
NAMES_PATH = DATA / "names.json"
MAX_PHRASE = 6
_LABIALS = ("p", "b", "m", "f")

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
        before_consonant = nxt < len(word) and _match(word, nxt, _CONSONANTS) and not _match(word, nxt, _VOWELS)
        if c[0] in ("n", "m") and out and not prev_consonant and before_consonant:
            if c[0] == "n" or word.startswith(_LABIALS, nxt):
                # n before a consonant, or m before p/b/m/f, becomes a nasal dot: kunjan -> कुंजन
                out.append(_ANUSVARA)
            else:
                # m before another consonant keeps its own letter: mamta -> ममता, mamtora -> ममतोरा
                out.append(c[1])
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


def _load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k.lower(): v for k, v in data.items() if not k.startswith("_")}


@lru_cache(maxsize=1)
def load_vocab() -> dict:
    return _load(VOCAB_PATH)


@lru_cache(maxsize=1)
def load_names() -> dict:
    return _load(NAMES_PATH)


@lru_cache(maxsize=1)
def load_phrases() -> dict:
    return _load(PHRASES_PATH)


@lru_cache(maxsize=1)
def load_skip() -> frozenset:
    """English words dropped when they stand alone (is, the, ...)."""
    data = json.loads(PHRASES_PATH.read_text(encoding="utf-8"))
    return frozenset(w.lower() for w in data.get("_skip", []))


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
    vocab, names = load_vocab(), load_names()
    if w in vocab:
        return {"en": w, "hi": vocab[w]["hi"], "gu": vocab[w]["gu"], "how": "word list"}
    if w in names:
        return {"en": w, "hi": names[w]["hi"], "gu": names[w]["gu"], "how": "name list"}
    model = _indictrans_translate(w)
    if model:
        return {"en": w, "hi": model[0], "gu": model[1], "how": "IndicTrans2"}
    hi = transliterate_devanagari(w)
    return {"en": w, "hi": hi, "gu": devanagari_to_gujarati(hi), "how": "transliterated"}


def _pieces(token: str) -> list[str]:
    """Split a token like "A4B" into letter and digit runs: ["A", "4", "B"]."""
    return re.findall(r"[A-Za-z]+|[0-9]+", token) or [token]


def _token(token: str) -> dict:
    pieces = [translate_word(p) for p in _pieces(token)]
    if len(pieces) == 1:
        return pieces[0]
    return {"en": token, "hi": "".join(p["hi"] for p in pieces),
            "gu": "".join(p["gu"] for p in pieces), "how": "mixed"}


SLOTS = ("{}", "{name}")


def _match_phrase(low: list[str], i: int):
    """Longest phrase at low[i]: ("exact", key, n) or (slot, key, n), or None."""
    phrases = load_phrases()
    for n in range(min(MAX_PHRASE, len(low) - i), 0, -1):
        key = " ".join(low[i:i + n])
        if n > 1 and key in phrases:
            return "exact", key, n
        if i + n < len(low):
            for slot in SLOTS:
                if f"{key} {slot}" in phrases:
                    return slot, f"{key} {slot}", n
    return None


def _fill(tokens: list[str], low: list[str], j: int, slot: str) -> int:
    """How many tokens from j fill a slot: up to the next phrase (and, for {name}, the next known word)."""
    vocab, skip = load_vocab(), load_skip()
    k = j
    while k < len(tokens):
        if k > j and _match_phrase(low, k):
            break
        if slot == "{name}" and k > j and (low[k] in vocab or low[k] in skip):
            break
        k += 1
    return k - j


def _join(parts: list[dict], lang: str) -> str:
    return " ".join(p[lang] for p in parts if p[lang])


def translate_text(text: str) -> dict:
    """Translate phrases first, then each remaining word, and join the results."""
    tokens = text.split()
    low = [t.lower() for t in tokens]
    phrases, skip = load_phrases(), load_skip()
    parts, i = [], 0
    while i < len(tokens):
        hit = _match_phrase(low, i)
        if hit and hit[0] == "exact":
            parts.append({"en": hit[1], **phrases[hit[1]], "how": "phrase"})
            i += hit[2]
            continue
        if hit:
            slot, key, n = hit
            m = _fill(tokens, low, i + n, slot)
            filler = translate_text(" ".join(t for t in tokens[i + n:i + n + m] if t.lower() not in skip))
            if filler["hi"]:  # an empty slot ("MY NAME IS THE") falls back to word by word
                p = phrases[key]
                parts.append({"en": " ".join(low[i:i + n + m]), "how": "phrase",
                              "hi": p["hi"].replace(slot, filler["hi"]),
                              "gu": p["gu"].replace(slot, filler["gu"])})
                i += n + m
                continue
        if low[i] in skip and len(tokens) > 1:  # a lone "A" is kept: it is probably the letter
            i += 1
        else:
            parts.append(_token(tokens[i]))
            i += 1
    return {"hi": _join(parts, "hi"), "gu": _join(parts, "gu"), "details": parts}


def suggest(text: str, k: int = 5) -> list[str]:
    """Words that complete the word being spelt (the letters after the last space)."""
    if not text or text.endswith(" "):
        return []
    prefix = text.split()[-1].lower()
    if not prefix.isalpha():
        return []
    seen, out = set(), []
    for source in (load_vocab(), load_names()):
        for word in source:
            if word.startswith(prefix) and word != prefix and word.isalpha() and word not in seen:
                seen.add(word)
                out.append(word.upper())
                if len(out) == k:
                    return out
    return out


def apply_suggestion(text: str, word: str) -> str:
    """Replace the word being spelt with `word` and start a new word."""
    head = text[: len(text) - len(text.split()[-1])] if text.split() and not text.endswith(" ") else text
    return head + word.upper() + " "
