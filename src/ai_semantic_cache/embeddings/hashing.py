"""Deterministic offline embedding based on feature hashing.

The embedder is intentionally lexical: it maps word unigrams, word bigrams, and
character n-grams into a fixed-size vector with signed hashing. It requires no
network or model download, which keeps local development and tests hermetic.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ai_semantic_cache.vectors import to_normalized_float32

_WORD_RE = re.compile(r"[a-z0-9]+")
_CHAR_NGRAM_SIZES = (3, 4, 5)


class HashingEmbedder:
    """Signed feature-hashing embedder with L2-normalised output."""

    name = "hash"

    def __init__(self, *, dimensions: int = 256) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_one(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        features = self._features(text)
        accumulator = np.zeros(self.dimensions, dtype=np.float32)
        for feature, weight in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimensions
            sign = 1.0 if (value >> 63) & 1 else -1.0
            accumulator[index] += np.float32(weight * sign)
        return to_normalized_float32(accumulator).tolist()

    def _features(self, text: str) -> dict[str, float]:
        normalized = " ".join(_WORD_RE.findall(text.lower()))
        if not normalized:
            raise ValueError("text must contain at least one letter or digit")

        words = normalized.split()
        features: dict[str, float] = defaultdict(float)
        for word in words:
            features[f"w:{word}"] += 1.0
        for left, right in zip(words, words[1:], strict=False):
            features[f"b:{left}_{right}"] += 0.75

        compact = normalized.replace(" ", "")
        for size in _CHAR_NGRAM_SIZES:
            if len(compact) < size:
                continue
            weight = 0.35 / (size - 2)
            for start in range(len(compact) - size + 1):
                features[f"c{size}:{compact[start : start + size]}"] += weight
        return features
