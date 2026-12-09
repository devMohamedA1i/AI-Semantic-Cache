"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_semantic_cache.config import Settings
from ai_semantic_cache.proxy import create_app
from ai_semantic_cache.store import CacheStore


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        cache_db_path=tmp_path / "cache.db",
        default_namespace="default",
        similarity_threshold=0.8,
        ttl_seconds=3600,
        max_entries_per_namespace=100,
        embedding_provider="hash",
        embedding_dimensions=128,
        upstream_base_url="http://upstream.test/v1",
        upstream_api_key=None,
        proxy_api_key=None,
    )


@pytest.fixture
def store(tmp_path) -> CacheStore:
    cache = CacheStore(tmp_path / "store.db", max_entries_per_namespace=100)
    yield cache
    cache.close()


@pytest.fixture
def client_factory() -> Callable[..., TestClient]:
    def build(
        config: Settings,
        handler: Callable[[httpx.Request], httpx.Response],
        *,
        cache: CacheStore | None = None,
        embedder: Any = None,
    ) -> TestClient:
        app = create_app(
            config,
            transport=httpx.MockTransport(handler),
            store=cache,
            embedder=embedder,
        )
        return TestClient(app)

    return build


@pytest.fixture
def completion_payload() -> Callable[..., dict[str, Any]]:
    def build(
        content: str = "Cached answer",
        *,
        model: str = "gpt-4o-mini",
        usage: dict[str, int] | None = None,
        response_id: str = "chatcmpl-test",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": response_id,
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }
        if usage is not None:
            payload["usage"] = usage
        return payload

    return build
