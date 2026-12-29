"""Turn a noisy per-frame prediction stream into steady letters and words."""
from __future__ import annotations


class LetterSmoother:
    """Accept a letter only after it holds steady for `window` frames.

    The same letter is not accepted twice in a row until the hands leave the
    frame (or another letter is accepted). To sign a double letter, such as the
    two L's in "HELLO", drop your hands briefly between them.
    """

    def __init__(self, window: int = 8, min_conf: float = 0.6, release_frames: int = 3):
        self.window = window
        self.min_conf = min_conf
        self.release_frames = release_frames
        self.reset()

    def reset(self):
        self.candidate: str | None = None
        self.count = 0
        self.last_accepted: str | None = None
        self.no_hand_frames = 0

    @property
    def progress(self) -> float:
        """How far the current candidate is towards being accepted (0 to 1)."""
        return min(self.count / self.window, 1.0) if self.candidate else 0.0

    def update(self, label: str | None, conf: float = 1.0) -> str | None:
        if label is None:  # no hand in view
            self.no_hand_frames += 1
            self.candidate, self.count = None, 0
            if self.no_hand_frames >= self.release_frames:
                self.last_accepted = None
            return None
        self.no_hand_frames = 0
        if conf < self.min_conf:
            self.candidate, self.count = None, 0
            return None
        if label == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = label, 1
        if self.count == self.window and label != self.last_accepted:
            self.last_accepted = label
            return label
        return None


class WordBuilder:
    """Holds the text being fingerspelled."""

    def __init__(self, max_len: int = 200):
        self.text = ""
        self.max_len = max_len

    def add(self, letter: str):
        if len(self.text) < self.max_len:
            self.text += letter

    def space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""
