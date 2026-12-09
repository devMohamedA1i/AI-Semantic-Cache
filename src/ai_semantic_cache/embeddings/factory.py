"""Embedding provider factory driven by settings."""

from __future__ import annotations

import httpx

from ai_semantic_cache.config import Settings
from ai_semantic_cache.embeddings.base import EmbeddingProvider
from ai_semantic_cache.embeddings.hashing import HashingEmbedder
from ai_semantic_cache.embeddings.openai import OpenAIEmbedder


def build_embedder(
    settings: Settings, *, client: httpx.AsyncClient | None = None
) -> EmbeddingProvider:
    """Construct the configured embedding provider."""

    if settings.embedding_provider == "hash":
        return HashingEmbedder(dimensions=settings.embedding_dimensions)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key or "",
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            timeout=settings.embedding_timeout_seconds,
            client=client,
        )
    raise ValueError(f"unsupported embedding provider: {settings.embedding_provider}")
