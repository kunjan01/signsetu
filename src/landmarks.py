"""MediaPipe hand tracking and landmark features for SignSetu.

The raw record for one image is two hand slots of 21 (x, y, z) points each, in
MediaPipe's normalised image coordinates, plus the image aspect ratio. The
classifier never sees raw coordinates: `features()` turns a raw record into a
position-, scale- and mirror-robust vector.
"""
from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_POINTS = 21
RAW_LEN = 2 * N_POINTS * 3  # 126
FEATURE_VERSION = 1
FEATURE_LEN = RAW_LEN + 6  # 132

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Pairs of landmark indices that make up the hand skeleton, for drawing.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def ensure_hand_model(path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download MediaPipe's hand landmarker model once if it is missing."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
        os.replace(tmp, path)
    return path


@dataclass
class Hand:
    points: np.ndarray  # (21, 3) normalised image coords
    handedness: str     # "Left" or "Right" as MediaPipe reports it
    score: float


class HandTracker:
    """Thread-safe wrapper around MediaPipe's HandLandmarker (IMAGE mode)."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, num_hands: int = 2,
                 min_detection_confidence: float = 0.5, min_presence_confidence: float = 0.5):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options

        model_path = ensure_hand_model(Path(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    def detect(self, rgb: np.ndarray) -> list[Hand]:
        """Find up to two hands in an RGB uint8 image."""
        import mediapipe as mp

        rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self._landmarker.detect(image)
        hands = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            cat = handed[0]
            hands.append(Hand(pts, cat.category_name, float(cat.score)))
        return hands

    def close(self):
        self._landmarker.close()


def raw_record(hands: list[Hand]) -> tuple[np.ndarray, int]:
    """Pack up to two hands into a flat (126,) array plus the hand count.

    Hands go in the order MediaPipe returned them; `features()` re-orders them.
    Missing hands are zeros.
    """
    raw = np.zeros(RAW_LEN, dtype=np.float32)
    for i, h in enumerate(hands[:2]):
        raw[i * 63:(i + 1) * 63] = h.points.reshape(-1)
    return raw, min(len(hands), 2)


def _slots(raw: np.ndarray, n_hands: int) -> list[np.ndarray]:
    return [raw[i * 63:(i + 1) * 63].reshape(N_POINTS, 3) for i in range(n_hands)]


def flip_raw(raw: np.ndarray, n_hands: int) -> np.ndarray:
    """Mirror a raw record left-right (x -> 1 - x), for augmentation."""
    out = raw.copy()
    for i in range(n_hands):
        out[i * 63:(i + 1) * 63:3] = 1.0 - raw[i * 63:(i + 1) * 63:3]
    return out


def features(raw: np.ndarray, n_hands: int, aspect: float = 1.0) -> np.ndarray:
    """Turn a raw record into the classifier's feature vector (FEATURE_LEN,).

    - x is scaled by the image aspect ratio so hand shapes are not stretched.
    - Hands are ordered by wrist x (left of the image first), so the result
      does not depend on MediaPipe's handedness guess.
    - Each hand is made relative to its wrist and divided by its size.
    - Extra numbers: two presence flags, the vector from the first wrist to the
      second (in first-hand units) and the size ratio of the two hands.
    """
    hands = []
    for pts in _slots(raw, int(n_hands)):
        p = pts.astype(np.float32).copy()
        p[:, 0] *= aspect
        p[:, 2] *= aspect  # MediaPipe z is on roughly the same scale as x
        hands.append(p)
    hands.sort(key=lambda p: p[0, 0])

    feat = np.zeros(FEATURE_LEN, dtype=np.float32)
    sizes, wrists = [], []
    for i, p in enumerate(hands):
        wrist = p[0]
        rel = p - wrist
        size = float(np.max(np.linalg.norm(rel[:, :2], axis=1))) or 1e-6
        feat[i * 63:(i + 1) * 63] = (rel / size).reshape(-1)
        feat[RAW_LEN + i] = 1.0
        sizes.append(size)
        wrists.append(wrist)
    if len(hands) == 2:
        feat[RAW_LEN + 2:RAW_LEN + 5] = (wrists[1] - wrists[0]) / sizes[0]
        feat[RAW_LEN + 5] = sizes[1] / sizes[0]
    return feat


def draw_hands(rgb: np.ndarray, hands: list[Hand]) -> np.ndarray:
    """Draw the landmark skeleton on a copy of the frame."""
    import cv2

    out = rgb.copy()
    h, w = out.shape[:2]
    for hand in hands:
        pts = [(int(x * w), int(y * h)) for x, y, _ in hand.points]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
            cv2.line(out, pts[a], pts[b], (0, 170, 140), 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(out, (x, y), 4, (255, 120, 0), -1, cv2.LINE_AA)
    return out
