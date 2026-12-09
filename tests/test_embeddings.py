"""Embedding provider tests (offline hash embedder and OpenAI client)."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from ai_semantic_cache.config import Settings
from ai_semantic_cache.embeddings import HashingEmbedder, OpenAIEmbedder, build_embedder
from ai_semantic_cache.vectors import cosine_similarity


async def test_identical_text_has_unit_similarity() -> None:
    embedder = HashingEmbedder(dimensions=64)
    vector = await embedder.embed_one("Reset the production database password")
    assert cosine_similarity(vector, vector) == pytest.approx(1.0)


async def test_hash_embedder_is_deterministic_across_instances() -> None:
    first = HashingEmbedder(dimensions=32)
    second = HashingEmbedder(dimensions=32)
    left = await first.embed_one("How do I rotate an API key?")
    right = await second.embed_one("How do I rotate an API key?")
    assert left == right


async def test_hash_embedding_is_l2_normalised() -> None:
    embedder = HashingEmbedder(dimensions=48)
    vector = await embedder.embed_one("a moderately long sentence with repeated words words words")
    assert len(vector) == 48
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0)


async def test_overlapping_text_is_more_similar_than_unrelated_text() -> None:
    embedder = HashingEmbedder(dimensions=128)
    original = await embedder.embed_one("How do I reset my password?")
    near_duplicate = await embedder.embed_one("How can I reset my password?")
    unrelated = await embedder.embed_one("What is the weather forecast for Tokyo?")

    similar_score = cosine_similarity(original, near_duplicate)
    unrelated_score = cosine_similarity(original, unrelated)

    assert similar_score > 0.65
    assert similar_score > unrelated_score + 0.25


async def test_case_and_punctuation_are_normalised() -> None:
    embedder = HashingEmbedder(dimensions=64)
    first = await embedder.embed_one("Explain SQLite WAL mode!")
    second = await embedder.embed_one("explain    sqlite, WAL mode")
    assert first == second


@pytest.mark.parametrize("text", ["", "   ", "!!!---"])
async def test_text_without_tokens_is_rejected(text: str) -> None:
    embedder = HashingEmbedder(dimensions=32)
    with pytest.raises(ValueError):
        await embedder.embed_one(text)


async def test_batch_matches_single_embeddings() -> None:
    embedder = HashingEmbedder(dimensions=32)
    texts = ["first prompt", "second prompt"]
    batch = await embedder.embed(texts)
    singles = [await embedder.embed_one(text) for text in texts]
    assert batch == singles


async def test_openai_embedder_sends_expected_payload_and_normalises() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        assert body == {"model": "text-embedding-test", "input": ["one", "two"], "dimensions": 8}
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 2.0]},
                    {"index": 0, "embedding": [3.0, 4.0]},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbedder(
            base_url="http://embeddings.test/v1/",
            api_key="test-key",
            model="text-embedding-test",
            dimensions=8,
            client=client,
        )
        vectors = await embedder.embed(["one", "two"])

    assert len(requests) == 1
    assert requests[0].url == httpx.URL("http://embeddings.test/v1/embeddings")
    assert requests[0].headers["authorization"] == "Bearer test-key"
    np.testing.assert_allclose(vectors[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(vectors[1], [0.0, 1.0], atol=1e-6)
    assert embedder.dimensions == 2


def test_openai_embedder_requires_api_key() -> None:
    with pytest.raises(ValueError):
        OpenAIEmbedder(base_url="http://x/v1", api_key="", model="m")


async def test_factory_builds_hash_embedder(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        cache_db_path=tmp_path / "x.db",
        embedding_provider="hash",
        embedding_dimensions=24,
    )
    embedder = build_embedder(settings)
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.dimensions == 24


async def test_factory_builds_openai_embedder(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        cache_db_path=tmp_path / "x.db",
        embedding_provider="openai",
        embedding_api_key="key",
        embedding_base_url="http://embeddings.test/v1",
        embedding_model="model",
        embedding_dimensions=16,
    )
    embedder = build_embedder(settings)
    try:
        assert isinstance(embedder, OpenAIEmbedder)
        assert embedder.endpoint == "http://embeddings.test/v1/embeddings"
        assert embedder.dimensions == 16
    finally:
        await embedder.aclose()


def test_factory_rejects_openai_without_key(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        cache_db_path=tmp_path / "x.db",
        embedding_provider="openai",
        embedding_api_key=None,
    )
    with pytest.raises(ValueError):
        build_embedder(settings)
