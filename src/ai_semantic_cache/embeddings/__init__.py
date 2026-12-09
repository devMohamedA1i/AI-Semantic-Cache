"""Embedding backends."""

from ai_semantic_cache.embeddings.base import EmbeddingProvider
from ai_semantic_cache.embeddings.factory import build_embedder
from ai_semantic_cache.embeddings.hashing import HashingEmbedder
from ai_semantic_cache.embeddings.openai import OpenAIEmbedder

__all__ = [
    "EmbeddingProvider",
    "HashingEmbedder",
    "OpenAIEmbedder",
    "build_embedder",
]
