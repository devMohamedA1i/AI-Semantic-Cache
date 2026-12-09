"""Shared float32 embedding helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def to_normalized_float32(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate a vector and return a unit-length float32 copy.

    Raises ``ValueError`` for empty, non-finite, non-1D, or all-zero vectors.
    """

    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1:
        raise ValueError("embedding must be a one-dimensional vector")
    if vector.size == 0:
        raise ValueError("embedding must not be empty")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding must contain only finite values")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("embedding must not be the zero vector")
    normalized = vector / np.float32(norm)
    return normalized.astype(np.float32, copy=False)


def cosine_similarity(
    left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray
) -> float:
    """Cosine similarity between two vectors, tolerant of unnormalised input."""

    a = to_normalized_float32(left)
    b = to_normalized_float32(right)
    if a.shape != b.shape:
        raise ValueError("embeddings must have the same dimensions")
    return float(np.clip(np.dot(a, b), -1.0, 1.0))
