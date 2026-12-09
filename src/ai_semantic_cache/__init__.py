"""Local semantic cache proxy for OpenAI-compatible LLM APIs."""

from ai_semantic_cache.config import Settings, get_settings
from ai_semantic_cache.embeddings import (
    EmbeddingProvider,
    HashingEmbedder,
    OpenAIEmbedder,
    build_embedder,
)
from ai_semantic_cache.proxy import create_app
from ai_semantic_cache.store import CacheEntry, CacheStore, LookupResult

__version__ = "0.1.0"

__all__ = [
    "CacheEntry",
    "CacheStore",
    "EmbeddingProvider",
    "HashingEmbedder",
    "LookupResult",
    "OpenAIEmbedder",
    "Settings",
    "build_embedder",
    "create_app",
    "get_settings",
]
