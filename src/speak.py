"""Text to speech with gTTS (uses Google's online voice, so it needs internet)."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

CACHE_DIR = Path(tempfile.gettempdir()) / "signsetu_tts"


def speak(text: str, lang: str) -> str | None:
    """Return the path of an mp3 of `text` in `lang` ("hi" or "gu"), or None."""
    text = (text or "").strip()
    if not text:
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{lang}:{text}".encode("utf-8")).hexdigest()[:16]
    path = CACHE_DIR / f"{key}.mp3"
    if not path.exists():
        from gtts import gTTS

        gTTS(text=text, lang=lang).save(str(path))
    return str(path)
