"""Turn a noisy per-frame prediction stream into steady letters and words."""
from __future__ import annotations


class LetterSmoother:
    """Accept a letter when most of the recent frames agree on it.

    Keeps the last `window` frames and accepts a letter once `need` of them agree
    (by default 9 of the last 12), so one shaky or low-confidence frame no longer
    resets the count. The same letter is not accepted twice in a row until the hands
    leave the frame for `release_frames` frames (or another letter is accepted): to
    sign a double letter, such as the two L's in "HELLO", drop your hands briefly.
    """

    def __init__(self, need: int = 9, window: int | None = None, min_conf: float = 0.6,
                 release_frames: int = 3):
        self.min_conf = min_conf
        self.release_frames = release_frames
        self.set_need(need, window)
        self.reset()

    def set_need(self, need: int, window: int | None = None):
        """Frames that must agree; the window defaults to a third more than that."""
        self.need = max(1, int(need))
        self.window = max(self.need, int(window) if window else round(self.need * 4 / 3))

    def reset(self):
        self.recent: list[str | None] = []
        self.last_accepted: str | None = None
        self.no_hand_frames = 0

    def _top(self) -> tuple[str | None, int]:
        counts: dict[str, int] = {}
        for lab in self.recent:
            if lab is not None:
                counts[lab] = counts.get(lab, 0) + 1
        if not counts:
            return None, 0
        lab = max(counts, key=counts.get)
        return lab, counts[lab]

    @property
    def candidate(self) -> str | None:
        return self._top()[0]

    @property
    def progress(self) -> float:
        """How close the leading letter is to being accepted (0 to 1)."""
        lab, n = self._top()
        if lab is None or lab == self.last_accepted:
            return 0.0
        return min(n / self.need, 1.0)

    def update(self, label: str | None, conf: float = 1.0) -> str | None:
        if label is None:  # no hand in view
            self.no_hand_frames += 1
            if self.no_hand_frames >= self.release_frames:
                self.last_accepted = None
                self.recent.clear()
            return None
        self.no_hand_frames = 0
        self.recent.append(label if conf >= self.min_conf else None)
        del self.recent[:-self.window]
        lab, n = self._top()
        if lab is not None and n >= self.need and lab != self.last_accepted:
            self.last_accepted = lab
            self.recent.clear()
            return lab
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
