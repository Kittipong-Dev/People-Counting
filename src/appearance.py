"""Lightweight appearance embeddings for optional ReID-assisted matching."""

from __future__ import annotations

import cv2
import numpy as np


def compute_appearance_embedding(frame: np.ndarray, xyxy: tuple[int, int, int, int]) -> np.ndarray | None:
    """Return a normalized HSV histogram embedding for a detected person crop.

    This is intentionally lightweight so the project still runs without a deep ReID model.
    It is used only as supporting evidence after motion/gate checks have passed.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = xyxy
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    embedding = np.concatenate([hist_hs, hist_v]).astype(np.float32)
    norm = float(np.linalg.norm(embedding))
    if norm <= 1e-6:
        return None
    return embedding / norm


def cosine_distance(first: np.ndarray | None, second: np.ndarray | None) -> float | None:
    """Return cosine distance for normalized embeddings, or None if unavailable."""
    if first is None or second is None:
        return None
    return float(max(0.0, min(2.0, 1.0 - float(np.dot(first, second)))))


def update_embedding_ema(
    current: np.ndarray | None,
    new: np.ndarray | None,
    alpha: float = 0.15,
) -> np.ndarray | None:
    """Blend a new embedding into the current embedding with EMA and renormalize."""
    if new is None:
        return current
    if current is None:
        return new.copy()

    blended = ((1.0 - alpha) * current + alpha * new).astype(np.float32)
    norm = float(np.linalg.norm(blended))
    if norm <= 1e-6:
        return current
    return blended / norm
