"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings.

    Every field can be overridden with a ``SEMANTIC_CACHE_`` prefixed environment
    variable or with a line in a local ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_prefix="SEMANTIC_CACHE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    cache_db_path: Path = Path("./data/semantic_cache.db")
    default_namespace: str = "default"
    similarity_threshold: float = Field(default=0.93, ge=0.0, le=1.0)
    ttl_seconds: int = Field(default=86400, ge=0)
    max_entries_per_namespace: int = Field(default=10_000, ge=1)

    embedding_provider: Literal["hash", "openai"] = "hash"
    embedding_dimensions: int = Field(default=256, ge=8)
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str | None = None
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)

    upstream_base_url: str = "http://localhost:11434/v1"
    upstream_api_key: str | None = None
    upstream_timeout_seconds: float = Field(default=120.0, gt=0)

    proxy_api_key: str | None = None

    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = "info"


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide settings instance."""

    return Settings()
